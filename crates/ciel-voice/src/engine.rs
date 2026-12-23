//! The voice pipeline orchestrator: mic -> VAD -> wake word -> STT -> LLM -> TTS -> speaker.
//!
//! The pipeline runs on its own OS thread (blocking sherpa work); the LLM
//! bridge uses a small single-threaded tokio runtime because `ciel-core`
//! hands back tokio receivers. Events go out via `tokio::sync::broadcast`,
//! commands come in via an std mpsc channel.

use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use ciel_core::engine::Engine;
use ciel_core::types::{ChatMessage, GenEvent, GenerationParams, Role};
use sherpa_onnx::{SileroVadModelConfig, VadModelConfig, VoiceActivityDetector};
use tokio::sync::broadcast;

use crate::audio::{Mic, PlaybackQueue, Speaker};
use crate::avatar::{self, AvatarJob};
use crate::config::VoiceConfig;
use crate::events::{Command, Phase, VoiceEvent};
use crate::stt::Asr;
use crate::text;
use crate::tts::Tts;

/// Cloneable, thread-safe handle for controlling a running pipeline.
#[derive(Clone)]
pub struct VoiceHandle {
    cmd_tx: Sender<Command>,
    events_tx: broadcast::Sender<VoiceEvent>,
}

impl VoiceHandle {
    pub fn send(&self, cmd: Command) -> anyhow::Result<()> {
        self.cmd_tx
            .send(cmd)
            .map_err(|_| anyhow::anyhow!("voice pipeline is gone"))
    }

    pub fn subscribe(&self) -> broadcast::Receiver<VoiceEvent> {
        self.events_tx.subscribe()
    }
}

/// Owns the pipeline thread; drop/shutdown to stop it.
pub struct VoiceEngine {
    handle: VoiceHandle,
    join: Option<std::thread::JoinHandle<()>>,
}

impl VoiceEngine {
    /// Spawn the pipeline thread. `llm` may be `None` (transcripts still work;
    /// spoken answers become an error event).
    pub fn spawn(cfg: VoiceConfig, llm: Option<Engine>) -> anyhow::Result<Self> {
        let (cmd_tx, cmd_rx) = mpsc::channel::<Command>();
        let (events_tx, _) = broadcast::channel::<VoiceEvent>(256);
        let handle_events = events_tx.clone();
        let join = std::thread::Builder::new()
            .name("ciel-voice".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || pipeline_main(cfg, llm, cmd_rx, events_tx))
            .map_err(|e| anyhow::anyhow!("spawn voice pipeline: {e}"))?;
        Ok(Self {
            handle: VoiceHandle {
                cmd_tx,
                events_tx: handle_events,
            },
            join: Some(join),
        })
    }

    pub fn handle(&self) -> &VoiceHandle {
        &self.handle
    }

    /// Ask the pipeline to stop and wait for the thread to exit.
    pub fn shutdown(&mut self) {
        let _ = self.handle.send(Command::Quit);
        if let Some(h) = self.join.take() {
            let _ = h.join();
        }
    }
}

/// Build the Silero VAD from config (used by the pipeline, `listen` and selftest).
pub fn make_vad(cfg: &VoiceConfig) -> anyhow::Result<VoiceActivityDetector> {
    let silero = SileroVadModelConfig {
        model: Some(cfg.models.vad.to_string_lossy().into_owned()),
        threshold: cfg.vad_threshold,
        min_silence_duration: cfg.min_silence_secs,
        min_speech_duration: cfg.min_speech_secs,
        max_speech_duration: cfg.max_speech_secs,
        ..Default::default()
    };
    let vad_config = VadModelConfig {
        silero_vad: silero,
        ten_vad: Default::default(),
        sample_rate: cfg.target_sample_rate as i32,
        num_threads: 1,
        provider: Some("cpu".to_string()),
        debug: false,
    };
    VoiceActivityDetector::create(&vad_config, 30.0)
        .ok_or_else(|| anyhow::anyhow!("failed to create VAD (check models.vad path)"))
}

/// Work item for the TTS worker thread.
enum TtsJob {
    /// One sentence to synthesize; `expression` (when set) is forwarded to
    /// the avatar bridge together with the synthesized audio.
    Sentence {
        text: String,
        expression: Option<String>,
    },
    /// Barrier: once every sentence before it has been synthesized, `done` fires.
    Barrier(Sender<()>),
}

struct State {
    phase: Phase,
    active_deadline: Option<Instant>,
}

fn emit(events: &broadcast::Sender<VoiceEvent>, ev: VoiceEvent) {
    // Dropped when nobody is subscribed — that is fine.
    let _ = events.send(ev);
}

#[allow(clippy::too_many_arguments)]
fn pipeline_main(
    cfg: VoiceConfig,
    llm: Option<Engine>,
    cmd_rx: mpsc::Receiver<Command>,
    events: broadcast::Sender<VoiceEvent>,
) {
    // ---- models & devices -------------------------------------------------
    let vad = match make_vad(&cfg) {
        Ok(v) => v,
        Err(e) => {
            emit(
                &events,
                VoiceEvent::Error {
                    message: e.to_string(),
                },
            );
            return;
        }
    };
    let asr = match Asr::new(&cfg.models.asr_dir, cfg.asr_language.as_deref(), 2) {
        Ok(a) => a,
        Err(e) => {
            emit(
                &events,
                VoiceEvent::Error {
                    message: format!("ASR: {e}"),
                },
            );
            return;
        }
    };
    let tts = match Tts::new(&cfg.models.tts_dir, 2) {
        Ok(t) => t,
        Err(e) => {
            emit(
                &events,
                VoiceEvent::Error {
                    message: format!("TTS: {e}"),
                },
            );
            return;
        }
    };
    let queue = PlaybackQueue::new();
    let speaker = match Speaker::start(
        cfg.speaker_device.as_deref(),
        tts.sample_rate() as u32,
        Arc::clone(&queue),
    ) {
        Ok(s) => s,
        Err(e) => {
            emit(
                &events,
                VoiceEvent::Error {
                    message: format!("speaker: {e}"),
                },
            );
            return;
        }
    };
    let (mic_tx, mic_rx) = mpsc::channel::<Vec<f32>>();
    let mic = match Mic::start(cfg.mic_device.as_deref(), cfg.target_sample_rate, mic_tx) {
        Ok(m) => m,
        Err(e) => {
            emit(
                &events,
                VoiceEvent::Error {
                    message: format!("mic: {e}"),
                },
            );
            return;
        }
    };

    // ---- Avatar bridge (optional) -------------------------------------------
    // Forwards every synthesized sentence to the ciel-avatar parameter relay
    // so a rendered avatar can lip-sync and emote. Disabled when no relay URL
    // is configured; the pipeline never blocks on avatar delivery.
    let avatar_bridge: Option<avatar::Bridge> =
        cfg.avatar_relay.clone().map(|url| avatar::spawn(url));
    let avatar_tx: Option<Sender<AvatarJob>> = avatar_bridge.as_ref().map(|b| b.sender());

    // ---- TTS worker thread --------------------------------------------------
    let (tts_tx, tts_rx) = mpsc::channel::<TtsJob>();
    let tts_queue = Arc::clone(&queue);
    std::thread::Builder::new()
        .name("ciel-tts".into())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            for job in tts_rx {
                match job {
                    TtsJob::Sentence { text, expression } => {
                        match tts.synthesize(&text, cfg.tts_sid, cfg.tts_speed) {
                            Ok((samples, rate)) => {
                                tts_queue.push(&samples);
                                if let Some(tx) = &avatar_tx {
                                    let _ = tx.send(AvatarJob {
                                        samples,
                                        rate,
                                        expression,
                                        // The avatar talks while this sentence plays.
                                        activity: Some("speaking".into()),
                                    });
                                }
                            }
                            Err(e) => tracing::error!(%e, "tts failed"),
                        }
                    }
                    TtsJob::Barrier(done) => {
                        let _ = done.send(());
                    }
                }
            }
        })
        .expect("spawn tts thread");

    // ---- LLM bridge runtime (ciel-core returns tokio receivers) --------------
    let rt = match tokio::runtime::Builder::new_current_thread().build() {
        Ok(rt) => rt,
        Err(e) => {
            emit(
                &events,
                VoiceEvent::Error {
                    message: format!("tokio runtime: {e}"),
                },
            );
            return;
        }
    };

    // ---- main loop -----------------------------------------------------------
    let mut state = State {
        phase: Phase::Idle,
        active_deadline: None,
    };
    emit(&events, VoiceEvent::State { phase: state.phase });
    let mut vad_window: Vec<f32> = Vec::new();

    'main: loop {
        // 1) drain commands
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                Command::Pause => {
                    state.phase = Phase::Paused;
                    emit(&events, VoiceEvent::State { phase: state.phase });
                }
                Command::Resume => {
                    state.phase = Phase::Idle;
                    state.active_deadline = None;
                    emit(&events, VoiceEvent::State { phase: state.phase });
                }
                Command::Say { text } => {
                    emit(&events, VoiceEvent::Assistant { text: text.clone() });
                    let _ = tts_tx.send(TtsJob::Sentence {
                        text,
                        expression: None,
                    });
                }
                Command::Status => {
                    emit(&events, VoiceEvent::State { phase: state.phase });
                }
                Command::Quit => break 'main,
            }
        }

        // 2) phase behavior
        match state.phase {
            Phase::Paused => {
                // keep draining the mic so the channel does not back up
                while mic_rx.try_recv().is_ok() {}
                std::thread::sleep(Duration::from_millis(50));
            }
            Phase::Idle | Phase::Active => {
                if state.phase == Phase::Active
                    && state
                        .active_deadline
                        .map(|d| Instant::now() > d)
                        .unwrap_or(false)
                {
                    state.phase = Phase::Idle;
                    state.active_deadline = None;
                    emit(&events, VoiceEvent::State { phase: state.phase });
                }
                match mic_rx.recv_timeout(Duration::from_millis(100)) {
                    Ok(chunk) => {
                        vad_window.extend_from_slice(&chunk);
                        while vad_window.len() >= 512 {
                            let win: Vec<f32> = vad_window.drain(..512).collect();
                            vad.accept_waveform(&win);
                            while let Some(seg) = vad.front() {
                                let utterance = seg.samples().to_vec();
                                vad.pop();
                                handle_utterance(
                                    &utterance, &cfg, &asr, &mut state, &tts_tx, &rt, &llm, &events,
                                );
                            }
                        }
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => break 'main,
                }
            }
            // Thinking/Speaking are driven synchronously inside handle_utterance,
            // so these arms are only a safety net.
            Phase::Thinking | Phase::Speaking => {
                std::thread::sleep(Duration::from_millis(100));
            }
        }
    }

    drop(mic);
    drop(speaker);
    // tts_tx drops here -> TTS worker exits.
}

/// One VAD-delimited utterance: transcribe, wake-word logic, then think/speak.
#[allow(clippy::too_many_arguments)]
fn handle_utterance(
    utterance: &[f32],
    cfg: &VoiceConfig,
    asr: &Asr,
    state: &mut State,
    tts_tx: &Sender<TtsJob>,
    rt: &tokio::runtime::Runtime,
    llm: &Option<Engine>,
    events: &broadcast::Sender<VoiceEvent>,
) {
    let transcript = asr.transcribe(utterance);
    if transcript.is_empty() {
        return;
    }
    emit(
        events,
        VoiceEvent::Transcript {
            text: transcript.clone(),
            is_final: true,
        },
    );

    let (remainder, matched) = text::strip_wake_words(&transcript, &cfg.wake_words);
    let command = match state.phase {
        Phase::Idle if matched => {
            if remainder.is_empty() {
                // bare wake word: arm the active window
                state.phase = Phase::Active;
                state.active_deadline =
                    Some(Instant::now() + Duration::from_secs(cfg.active_timeout_secs));
                emit(events, VoiceEvent::State { phase: state.phase });
                return;
            }
            remainder
        }
        Phase::Active => {
            if matched && !remainder.is_empty() {
                remainder
            } else {
                transcript.clone()
            }
        }
        _ => return, // Paused / Thinking / Speaking: not listening for commands
    };
    state.active_deadline = None;

    think_and_speak(command, cfg, llm, tts_tx, rt, state, events);
}

/// LLM answer for one command, streamed sentence-by-sentence into TTS.
#[allow(clippy::too_many_arguments)]
fn think_and_speak(
    question: String,
    cfg: &VoiceConfig,
    llm: &Option<Engine>,
    tts_tx: &Sender<TtsJob>,
    rt: &tokio::runtime::Runtime,
    state: &mut State,
    events: &broadcast::Sender<VoiceEvent>,
) {
    let Some(engine) = llm else {
        emit(
            events,
            VoiceEvent::Error {
                message: "no LLM model loaded (start with --model <gguf>)".into(),
            },
        );
        return;
    };
    state.phase = Phase::Thinking;
    emit(events, VoiceEvent::State { phase: state.phase });

    let messages = vec![
        ChatMessage {
            role: Role::System,
            content: cfg.system_prompt.clone(),
        },
        ChatMessage {
            role: Role::User,
            content: question,
        },
    ];
    let params = GenerationParams {
        max_tokens: cfg.max_answer_tokens,
        ..Default::default()
    };
    let mut rx = match engine.generate(messages, params) {
        Ok(rx) => rx,
        Err(e) => {
            emit(
                events,
                VoiceEvent::Error {
                    message: format!("llm: {e}"),
                },
            );
            state.phase = Phase::Idle;
            emit(events, VoiceEvent::State { phase: state.phase });
            return;
        }
    };

    let mut buf = String::new();
    let mut spoken_any = false;
    // Leading `[emotion]` tag from the model: parsed once as soon as the first
    // `]` arrives, stripped from the spoken text, and attached to the first
    // TTS sentence so the avatar bridge can forward it as `expression`.
    let mut emotion: Option<String> = None;
    let mut tag_checked = false;
    rt.block_on(async {
        loop {
            match rx.recv().await {
                Some(GenEvent::Token { piece }) => {
                    buf.push_str(&piece);
                    if !tag_checked && buf.contains(']') {
                        tag_checked = true;
                        let (tag, rest) = text::strip_emotion_tag(&buf);
                        if let Some(tag) = tag {
                            emotion = Some(tag);
                            buf = rest;
                        }
                    }
                    for sentence in text::take_complete(&mut buf, 160) {
                        emit(
                            events,
                            VoiceEvent::Assistant {
                                text: sentence.clone(),
                            },
                        );
                        let _ = tts_tx.send(TtsJob::Sentence {
                            text: sentence,
                            expression: emotion.take(),
                        });
                        spoken_any = true;
                    }
                }
                Some(GenEvent::Done { .. }) | None => break,
                Some(GenEvent::Error { message }) => {
                    emit(events, VoiceEvent::Error { message });
                    break;
                }
            }
        }
    });

    // flush the tail (last sentence without terminator)
    for sentence in text::split_sentences(&buf, 160) {
        emit(
            events,
            VoiceEvent::Assistant {
                text: sentence.clone(),
            },
        );
        let _ = tts_tx.send(TtsJob::Sentence {
            text: sentence,
            expression: emotion.take(),
        });
        spoken_any = true;
    }
    buf.clear();

    if spoken_any {
        state.phase = Phase::Speaking;
        emit(events, VoiceEvent::State { phase: state.phase });
        // Wait for the TTS barrier: everything synthesized => back to Idle.
        let (done_tx, done_rx) = mpsc::channel::<()>();
        if tts_tx.send(TtsJob::Barrier(done_tx)).is_ok() {
            let deadline = Instant::now() + Duration::from_secs(120);
            while Instant::now() < deadline {
                match done_rx.recv_timeout(Duration::from_millis(200)) {
                    Ok(()) => break,
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => break,
                }
            }
        }
    }

    state.phase = Phase::Idle;
    emit(events, VoiceEvent::State { phase: state.phase });
}
