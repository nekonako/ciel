//! The voice pipeline orchestrator: mic -> VAD -> wake word -> STT -> LLM -> TTS -> speaker.
//!
//! The pipeline runs on its own OS thread (blocking sherpa work); the LLM
//! bridge uses a small single-threaded tokio runtime for the HTTP streaming
//! towards `ciel-server`. Events go out via `tokio::sync::broadcast`,
//! commands come in via an std mpsc channel.

use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

use sherpa_onnx::{SileroVadModelConfig, VadModelConfig, VoiceActivityDetector};
use tokio::sync::broadcast;

use crate::audio::{Mic, PlaybackQueue, Speaker};
use crate::avatar::{self, AvatarJob, Outbox};
use crate::config::VoiceConfig;
use crate::events::{Command, Phase, VoiceEvent};
use crate::kws::KwsWake;
use crate::server::ServerBrain;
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
    /// Spawn the pipeline thread. `brain` may be `None` (transcripts still work;
    /// spoken answers become an error event).
    pub fn spawn(cfg: VoiceConfig, brain: Option<ServerBrain>) -> anyhow::Result<Self> {
        let (cmd_tx, cmd_rx) = mpsc::channel::<Command>();
        let (events_tx, _) = broadcast::channel::<VoiceEvent>(256);
        let handle_events = events_tx.clone();
        let join = std::thread::Builder::new()
            .name("ciel-voice".into())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || pipeline_main(cfg, brain, cmd_rx, events_tx))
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
    /// Set when the streaming keyword spotter just fired; consumed by the
    /// next utterance so a wake word and the following command (even in
    /// separate VAD segments) are treated as one exchange.
    kws_hit: Option<Instant>,
}

fn emit(events: &broadcast::Sender<VoiceEvent>, ev: VoiceEvent) {
    // Dropped when nobody is subscribed — that is fine.
    let _ = events.send(ev);
}

#[allow(clippy::too_many_arguments)]
fn pipeline_main(
    cfg: VoiceConfig,
    brain: Option<ServerBrain>,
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
    tracing::info!(
        model = %cfg.models.asr_dir.display(),
        language = cfg.asr_language.as_deref().unwrap_or("auto"),
        "asr model loaded"
    );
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
    // The main loop reads the same queue to know when TTS audio is still on
    // its way to the speakers (echo gate — see below).
    let queue_main = Arc::clone(&queue);
    // Standalone mode plays TTS on the local speakers; backend mode
    // (--no-speaker) hands playback to the avatar page and drains the queue
    // in real time so the echo gate still knows when Ciel is "talking".
    let local_speaker = cfg.speaker;
    let speaker = if local_speaker {
        match Speaker::start(
            cfg.speaker_device.as_deref(),
            tts.sample_rate() as u32,
            Arc::clone(&queue),
        ) {
            Ok(s) => Some(s),
            Err(e) => {
                emit(
                    &events,
                    VoiceEvent::Error {
                        message: format!("speaker: {e}"),
                    },
                );
                return;
            }
        }
    } else {
        // Virtual speaker: consume the queue at real-time rate without
        // playing anything, keeping queue length (echo gate) honest.
        let q = Arc::clone(&queue);
        let rate = tts.sample_rate() as usize;
        std::thread::Builder::new()
            .name("ciel-virtual-speaker".into())
            .spawn(move || {
                let mut buf = Vec::with_capacity(rate / 10);
                loop {
                    std::thread::sleep(Duration::from_millis(20));
                    buf.clear();
                    q.drain_f32(&mut buf, rate / 50); // ~20 ms of audio per tick
                }
            })
            .expect("spawn virtual speaker thread");
        None
    };
    let (mic_tx, mic_rx) = mpsc::channel::<Vec<f32>>();
    let mic = match Mic::start(
        cfg.mic_device.as_deref(),
        cfg.target_sample_rate,
        mic_tx,
        cfg.mic_gain,
    ) {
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
    let avatar_bridge: Option<avatar::Bridge> = cfg
        .avatar_relay
        .clone()
        .map(|url| avatar::spawn(url, local_speaker));
    let avatar_tx: Option<Sender<Outbox>> = avatar_bridge.as_ref().map(|b| b.sender());
    // The worker and the main loop both talk to the bridge (speech from the
    // TTS worker, transcripts/lifecycle from the pipeline itself).
    let avatar_tx_tts = avatar_tx.clone();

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
                                // Backend mode: the page plays the audio, the
                                // queue only feeds the virtual drain/echo gate.
                                if local_speaker {
                                    tts_queue.push(&samples);
                                }
                                if let Some(tx) = &avatar_tx_tts {
                                    let _ = tx.send(Outbox::Speech(AvatarJob {
                                        samples,
                                        rate,
                                        expression,
                                        // The avatar talks while this sentence plays.
                                        activity: Some("speaking".into()),
                                    }));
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

    // ---- Server-bridge runtime (HTTP streaming to ciel-server) --------------
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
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
    // ---- Wake-word keyword spotter (optional) -------------------------------
    // When models/voice/kws is installed, a small streaming KWS model detects
    // the wake word directly from the audio in real time. The whisper-based
    // transcript scan stays as a fallback (and for the command that follows
    // the wake), but it is no longer the primary wake detector: whisper
    // routinely mishears short words, which made wake detection flaky.
    let mut kws = match KwsWake::load(&cfg.models.kws_dir(), &cfg.wake_words, cfg.kws_threshold) {
        Ok(Some(k)) => {
            tracing::info!(
                threshold = cfg.kws_threshold,
                "kws wake-word detector loaded"
            );
            Some(k)
        }
        Ok(None) => {
            tracing::info!(
                "kws model not installed — wake word relies on the whisper transcript scan"
            );
            None
        }
        Err(e) => {
            tracing::error!(%e, "kws failed to load — falling back to the whisper transcript scan");
            None
        }
    };
    let mut kws_stream: Option<sherpa_onnx::OnlineStream> = kws.as_ref().map(|k| k.stream());

    let mut state = State {
        phase: Phase::Idle,
        active_deadline: None,
        kws_hit: None,
    };
    emit(&events, VoiceEvent::State { phase: state.phase });
    let mut vad_window: Vec<f32> = Vec::new();
    // Echo gate: while TTS audio is queued (or within this tail after it
    // empties, covering the speaker buffer and room echo), mic frames are
    // dropped instead of fed to the VAD. Without this the assistant transcribes
    // its own voice ("I will assist you today." -> answer -> loop) and picks
    // up the tail of every answer as a new command.
    let echo_tail = Duration::from_millis(400);
    let mut echo_gate_until = Instant::now();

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
                    if let Some(tx) = &avatar_tx {
                        let _ = tx.send(Outbox::transcript("voice", "assistant", &text));
                    }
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
                // 0) echo gate — discard everything while the assistant is
                // (still) talking, and reset the VAD so a half-heard echo
                // segment can never survive into the next utterance.
                if !queue_main.is_empty() {
                    echo_gate_until = Instant::now() + echo_tail;
                }
                if Instant::now() < echo_gate_until {
                    while mic_rx.try_recv().is_ok() {}
                    vad_window.clear();
                    vad.clear();
                    // Fresh KWS stream: the tail of the assistant's own voice
                    // (or anything buffered before the gate) must not be able
                    // to trigger a false wake.
                    if let Some(k) = &kws {
                        kws_stream = Some(k.stream());
                    }
                    std::thread::sleep(Duration::from_millis(50));
                    continue;
                }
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
                            // Streaming wake detection on the same frames.
                            if let (Some(k), Some(s)) = (&mut kws, kws_stream.as_mut()) {
                                s.accept_waveform(cfg.target_sample_rate as i32, &win);
                                k.decode_ready(s);
                                if let Some(res) = k.poll(s) {
                                    let now = Instant::now();
                                    tracing::info!(
                                        keyword = %res.keyword,
                                        json = %res.json,
                                        "kws wake hit"
                                    );
                                    state.kws_hit = Some(now);
                                    if matches!(state.phase, Phase::Idle | Phase::Active) {
                                        state.phase = Phase::Active;
                                        state.active_deadline = Some(
                                            now + Duration::from_secs(cfg.active_timeout_secs),
                                        );
                                        emit(&events, VoiceEvent::State { phase: state.phase });
                                        tracing::info!(
                                            "wake word detected (kws) — active window armed, speak your command"
                                        );
                                    }
                                }
                            }
                            while let Some(seg) = vad.front() {
                                let utterance = seg.samples().to_vec();
                                vad.pop();
                                handle_utterance(
                                    &utterance,
                                    &cfg,
                                    &asr,
                                    &mut state,
                                    &tts_tx,
                                    &rt,
                                    &brain,
                                    &events,
                                    avatar_tx.as_ref(),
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
    brain: &Option<ServerBrain>,
    events: &broadcast::Sender<VoiceEvent>,
    avatar_tx: Option<&Sender<Outbox>>,
) {
    let transcript = asr.transcribe(utterance);
    if transcript.is_empty() {
        return;
    }
    // Every heard utterance is logged: when "nothing happens" after the wake
    // word, this line (plus the wake scan below) shows what the mic actually
    // delivered and whether ASR spelled the wake word as configured.
    // rms_db/peak tell whether the audio itself is the problem (whisper
    // hallucinates noise tags like "[Buzzing" on very low levels).
    let (mut sumsq, mut peak) = (0f64, 0f32);
    for s in utterance.iter() {
        sumsq += (*s as f64) * (*s as f64);
        peak = peak.max(s.abs());
    }
    let rms = (sumsq / utterance.len().max(1) as f64).sqrt();
    let rms_db = 20.0 * rms.max(1e-9).log10();
    tracing::info!(
        transcript = %transcript,
        rms_db = format!("{rms_db:.1}"),
        peak = format!("{peak:.3}"),
        "heard utterance"
    );
    emit(
        events,
        VoiceEvent::Transcript {
            text: transcript.clone(),
            is_final: true,
        },
    );

    let (mut remainder, mut matched) = text::strip_wake_words(&transcript, &cfg.wake_words);
    // A streaming KWS hit arms the active window the moment the wake word is
    // spoken; this flag means "the hit that armed this window belongs to the
    // utterance we just heard". Consume it either way.
    let kws_recent = state.kws_hit.take().is_some();
    if !matched && kws_recent && !cfg.wake_words.is_empty() {
        // KWS heard the wake word but whisper misheard its spelling ("sell",
        // "zero", "sibel" for "ciel" — beyond the fuzzy matcher's one-edit
        // tolerance). The utterance starts with the wake word: rewrite it
        // canonically and strip again.
        let repaired = text::fix_leading_wake(&transcript, &cfg.wake_words);
        let (rest2, matched2) = text::strip_wake_words(&repaired, &cfg.wake_words);
        if matched2 {
            tracing::info!(%transcript, "whisper misheard wake word; leading token repaired");
            remainder = rest2;
            matched = true;
        }
    }
    let word_count = transcript.split_whitespace().count();
    // A short utterance right after a KWS hit is the wake word itself (the
    // wake phrase and the command usually arrive as separate VAD segments).
    let bare_wake = matched || (kws_recent && word_count <= 2);
    tracing::debug!(matched, kws_recent, remainder = %remainder, "wake scan");
    let command = match state.phase {
        Phase::Idle if matched || kws_recent => {
            if remainder.is_empty() {
                // bare wake word: arm the active window
                state.phase = Phase::Active;
                state.active_deadline =
                    Some(Instant::now() + Duration::from_secs(cfg.active_timeout_secs));
                tracing::info!(
                    timeout_secs = cfg.active_timeout_secs,
                    "wake word detected — active window armed, speak your command"
                );
                emit(events, VoiceEvent::State { phase: state.phase });
                return;
            }
            remainder
        }
        Phase::Active => {
            if !remainder.is_empty() {
                // wake phrase inside this utterance -> everything after it
                remainder
            } else if bare_wake {
                // bare wake word while already active: (re-)arm and wait
                state.active_deadline =
                    Some(Instant::now() + Duration::from_secs(cfg.active_timeout_secs));
                tracing::info!("bare wake word — still listening, speak your command");
                return;
            } else {
                transcript.clone()
            }
        }
        _ => return, // Paused / Thinking / Speaking: not listening for commands
    };
    state.active_deadline = None;

    // The avatar page chat panel shows what the assistant actually heard.
    if let Some(tx) = avatar_tx {
        let _ = tx.send(Outbox::transcript("voice", "user", &command));
    }

    tracing::info!(command = %command, "asking the server for an answer");
    think_and_speak(command, cfg, brain, tts_tx, rt, state, events, avatar_tx);
}

/// LLM answer for one command, streamed sentence-by-sentence into TTS.
/// The answer arrives from `ciel-server` over SSE; the conversation itself is
/// remembered server-side under the shared session id.
#[allow(clippy::too_many_arguments)]
fn think_and_speak(
    question: String,
    cfg: &VoiceConfig,
    brain: &Option<ServerBrain>,
    tts_tx: &Sender<TtsJob>,
    rt: &tokio::runtime::Runtime,
    state: &mut State,
    events: &broadcast::Sender<VoiceEvent>,
    avatar_tx: Option<&Sender<Outbox>>,
) {
    let Some(brain) = brain else {
        emit(
            events,
            VoiceEvent::Error {
                message: "no LLM server (start ciel-server and pass --server-url)".into(),
            },
        );
        return;
    };
    state.phase = Phase::Thinking;
    emit(events, VoiceEvent::State { phase: state.phase });
    if let Some(tx) = avatar_tx {
        let _ = tx.send(Outbox::activity("voice", "thinking"));
    }

    let mut stream =
        match rt.block_on(brain.start_stream(&cfg.system_prompt, &question, cfg.max_answer_tokens))
        {
            Ok(s) => s,
            Err(e) => {
                tracing::error!(error = %e, "chat request to ciel-server failed");
                emit(
                    events,
                    VoiceEvent::Error {
                        message: format!("server: {e}"),
                    },
                );
                state.phase = Phase::Idle;
                emit(events, VoiceEvent::State { phase: state.phase });
                if let Some(tx) = avatar_tx {
                    let _ = tx.send(Outbox::activity("voice", "idle"));
                }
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
    while let Some(res) = stream.next_piece(rt) {
        let piece = match res {
            Ok(p) => p,
            Err(e) => {
                emit(
                    events,
                    VoiceEvent::Error {
                        message: format!("server: {e}"),
                    },
                );
                break;
            }
        };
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
            if let Some(tx) = avatar_tx {
                let _ = tx.send(Outbox::transcript("voice", "assistant", &sentence));
            }
            let _ = tts_tx.send(TtsJob::Sentence {
                text: sentence,
                expression: emotion.take(),
            });
            spoken_any = true;
        }
    }

    // flush the tail (last sentence without terminator)
    for sentence in text::split_sentences(&buf, 160) {
        emit(
            events,
            VoiceEvent::Assistant {
                text: sentence.clone(),
            },
        );
        if let Some(tx) = avatar_tx {
            let _ = tx.send(Outbox::transcript("voice", "assistant", &sentence));
        }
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
    if let Some(tx) = avatar_tx {
        let _ = tx.send(Outbox::activity("voice", "idle"));
    }
}
