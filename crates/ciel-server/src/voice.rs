//! Server-side voice perception behind the `/voice` WebSocket.
//!
//! Architecture: the `ciel-voice` daemon runs as a dumb pipe — it streams
//! raw 16 kHz mono PCM (little-endian f32 binary frames) here and plays back
//! whatever audio comes back. Every stage runs in this module, inside the
//! server process, TTS included — the client needs no models at all:
//!
//!   - Silero VAD delimits utterances (code shared with the daemon crate),
//!   - a streaming keyword-spotter wakes the pipeline on the wake word
//!     (`--voice-wake`; empty list = transcribe everything),
//!   - whisper (offline ASR) transcribes each VAD segment,
//!   - the answer is generated through the SAME shared-session engine path
//!     the HTTP chat uses, so the voice conversation shares memory with the
//!     CLI and the avatar page,
//!   - the answer is synthesized with the VITS TTS model (optional: without
//!     one the endpoint still answers in text).
//!
//! Wire protocol (client = bridge daemon):
//!   client -> server: binary frames of 16 kHz mono f32 LE PCM
//!   server -> client: JSON events + binary speech frames, in order:
//!     {"type":"ready","wake":[...],"wake_gated":bool,"asr":"...","tts":bool}
//!     {"type":"transcript","text":"..."}          (user utterance, wake stripped)
//!     {"type":"reply","text":"..."}               (assistant answer)
//!     {"type":"audio","rate":22050}              (speech frames follow)
//!     <binary frames: f32 LE PCM at `rate`>
//!     {"type":"audio_end"}
//!     {"type":"state","phase":"idle|listening"}
//!     {"type":"error","message":"..."}
//!
//! The heavy work (model loading, VAD loop, whisper, LLM generation) runs on
//! a dedicated OS thread with its own small tokio runtime so the axum worker
//! tasks are never blocked; the socket task only shuttles frames and events.

use std::path::PathBuf;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Extension, State};
use axum::response::Response;
use axum::Router;
use futures_util::{SinkExt, StreamExt};

use ciel_core::types::{ChatMessage, GenEvent, GenerationParams, Role};
use ciel_voice::config::{ModelPaths, VoiceConfig};
use ciel_voice::kws::KwsWake;
use ciel_voice::stt::Asr;
use ciel_voice::text::{
    fix_leading_wake, split_sentences, starts_with_wake, strip_emotion_tag, strip_wake_words,
};
use ciel_voice::tts::Tts;

use crate::api::SharedState;
use crate::sessions::SessionTurn;

/// Tunables for the `/voice` endpoint, set from `ciel-server` CLI flags.
#[derive(Clone)]
pub struct VoiceSettings {
    /// Base models dir: `<dir>/vad/silero_vad.onnx`, `<dir>/asr/<name>`,
    /// `<dir>/kws`. No TTS model is needed here — playback is the daemon's job.
    pub models_dir: PathBuf,
    /// Wake words for streaming keyword spotting; empty = no wake gating
    /// (every VAD utterance is transcribed and answered).
    pub wake_words: Vec<String>,
    /// KWS wake threshold override (0..1; default from the shared config).
    pub kws_threshold: Option<f32>,
    /// ASR language hint (None = auto-detect).
    pub language: Option<String>,
    /// Shared conversation session id (same memory as CLI / avatar page).
    pub session: String,
    /// Overrides the default spoken-answer system prompt when set.
    pub system_prompt: Option<String>,
    /// Cap on answer length (spoken answers should stay short).
    pub max_answer_tokens: usize,
    /// TTS speaker id and speed (VITS defaults; TTS lives here now, not on
    /// the bridge).
    pub tts_sid: i32,
    pub tts_speed: f32,
}

impl Default for VoiceSettings {
    fn default() -> Self {
        Self {
            models_dir: PathBuf::from("models/voice"),
            wake_words: vec!["ciel".into()],
            kws_threshold: None,
            language: None,
            session: "ciel".into(),
            system_prompt: None,
            max_answer_tokens: 256,
            tts_sid: 0,
            tts_speed: 1.05,
        }
    }
}

/// One message from the WebSocket task into the perception pipeline thread.
enum PipelineIn {
    Samples(Vec<f32>),
}

/// One message from the pipeline thread out to the WebSocket client. JSON
/// events and synthesized speech share one channel so their on-wire order is
/// always preserved.
enum Out {
    Event(String),
    Audio(Vec<u8>),
}

/// Build the `/voice` router. Merge it onto the main API router:
/// `api::router(state).merge(voice::voice_router(state, settings))`.
pub fn voice_router(state: SharedState, settings: VoiceSettings) -> Router {
    Router::new()
        .route("/voice", axum::routing::get(voice_ws))
        .layer(Extension(Arc::new(settings)))
        .with_state(state)
}

async fn voice_ws(
    ws: WebSocketUpgrade,
    State(state): State<SharedState>,
    Extension(settings): Extension<Arc<VoiceSettings>>,
) -> Response {
    ws.on_upgrade(move |socket| voice_socket(socket, state, settings))
}

async fn voice_socket(socket: WebSocket, state: SharedState, settings: Arc<VoiceSettings>) {
    let (audio_tx, audio_rx) = mpsc::channel::<PipelineIn>();
    let (event_tx, mut event_rx) = tokio::sync::mpsc::unbounded_channel::<Out>();

    std::thread::Builder::new()
        .name("voice-pipeline".into())
        .spawn(move || run_pipeline(state, settings, audio_rx, event_tx))
        .expect("spawn voice pipeline thread");

    let (mut sink, mut source) = socket.split();
    // Uplink diagnostics: the first chunk and then one line every 5 s, so a
    // client that connects but whose audio never arrives is visible in the log.
    let mut rx_chunks: u64 = 0;
    let mut rx_last_log = std::time::Instant::now();
    loop {
        tokio::select! {
            // Pipeline events (ready/transcript/reply/audio/state/error) -> client.
            ev = event_rx.recv() => match ev {
                Some(Out::Event(json)) => {
                    if sink.send(Message::Text(json.into())).await.is_err() {
                        break;
                    }
                }
                Some(Out::Audio(pcm)) => {
                    if sink.send(Message::Binary(pcm.into())).await.is_err() {
                        break;
                    }
                }
                // Pipeline thread exited: close the socket so the client
                // knows the connection is gone.
                None => break,
            },
            msg = source.next() => match msg {
                Some(Ok(Message::Binary(bytes))) => {
                    rx_chunks += 1;
                    let samples = pcm_to_f32(&bytes);
                    if rx_chunks == 1 || rx_last_log.elapsed() >= Duration::from_secs(5) {
                        rx_last_log = std::time::Instant::now();
                        tracing::info!(
                            chunks = rx_chunks,
                            samples = samples.len(),
                            rms_db = rms_db(&samples),
                            "voice uplink rx"
                        );
                    }
                    let _ = audio_tx.send(PipelineIn::Samples(samples));
                }
                Some(Ok(Message::Text(_))) => {}
                Some(Ok(Message::Close(_))) | Some(Err(_)) | None => break,
                _ => {}
            },
        }
    }
    // Dropping the audio sender makes the pipeline thread exit at its next
    // `recv_timeout`, even while it is still transcribing.
    drop(audio_tx);
}

/// Little-endian f32 PCM bytes -> samples (the daemon sends 16 kHz mono).
pub fn pcm_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Samples -> little-endian f32 PCM bytes.
pub fn f32_to_pcm(samples: &[f32]) -> Vec<u8> {
    samples.iter().flat_map(|s| s.to_le_bytes()).collect()
}

fn run_pipeline(
    state: SharedState,
    settings: Arc<VoiceSettings>,
    audio_rx: mpsc::Receiver<PipelineIn>,
    event_tx: tokio::sync::mpsc::UnboundedSender<Out>,
) {
    let emit = |value: serde_json::Value| {
        let _ = event_tx.send(Out::Event(value.to_string()));
    };
    let emit_audio = |pcm: Vec<u8>| {
        let _ = event_tx.send(Out::Audio(pcm));
    };

    if let Err(err) = pipeline_loop(&state, &settings, audio_rx, &emit, &emit_audio) {
        tracing::error!(%err, "voice pipeline failed");
        emit(serde_json::json!({ "type": "error", "message": err.to_string() }));
    }
}

/// The whole perception loop: audio in -> VAD frames -> KWS wake gate ->
/// whisper -> shared-session LLM -> reply events out. Runs on its own thread.
fn pipeline_loop(
    state: &SharedState,
    settings: &VoiceSettings,
    audio_rx: mpsc::Receiver<PipelineIn>,
    emit: &dyn Fn(serde_json::Value),
    emit_audio: &dyn Fn(Vec<u8>),
) -> anyhow::Result<()> {
    let mut cfg = VoiceConfig::default();
    cfg.models = ModelPaths::standard(&settings.models_dir);
    cfg.wake_words = settings.wake_words.clone();
    cfg.asr_language = settings.language.clone();
    cfg.session_id = settings.session.clone();
    if let Some(prompt) = &settings.system_prompt {
        cfg.system_prompt = prompt.clone();
    }
    if let Some(t) = settings.kws_threshold {
        cfg.kws_threshold = t;
    }
    if !cfg.models.vad.is_file() {
        anyhow::bail!(
            "{} missing — run: make voice-models",
            cfg.models.vad.display()
        );
    }

    let vad = ciel_voice::engine::make_vad(&cfg)?;
    let asr = Asr::new(&cfg.models.asr_dir, cfg.asr_language.as_deref(), 4)?;
    // TTS is optional: without a model under <models_dir>/tts the endpoint
    // still perceives and answers, just text-only.
    let tts = match Tts::new(&cfg.models.tts_dir, 2) {
        Ok(t) => Some(t),
        Err(err) => {
            tracing::warn!(
                %err,
                dir = %cfg.models.tts_dir.display(),
                "no TTS model — voice replies will be text-only"
            );
            None
        }
    };
    let mut kws = if cfg.wake_words.is_empty() {
        None
    } else {
        KwsWake::load(&cfg.models.kws_dir(), &cfg.wake_words, cfg.kws_threshold)?
    };
    let wake_gated = kws.is_some();
    let mut kws_stream = kws.as_ref().map(|k| k.stream());
    // While TTS is speaking, the mic hears the assistant's own voice; wake
    // hits from that echo must not open the gate (self-wake loop).
    let mut tts_busy = false;
    let mut window: Vec<f32> = Vec::new();
    // Freshness of the last wake-word hit: a completed VAD segment is only
    // transcribed when a wake word fired within active_timeout_secs before it.
    // Same design as the standalone daemon (engine.rs) — no buffer clearing,
    // so bursty audio (file injection, fast talkers) can never lose samples.
    let mut wake_recent: Option<Instant> = None;
    let mut was_listening = false;

    tracing::info!(
        wake_words = ?cfg.wake_words,
        wake_gated,
        asr = %cfg.models.asr_dir.display(),
        session = %cfg.session_id,
        "/voice connected"
    );
    emit(serde_json::json!({
        "type": "ready",
        "wake": cfg.wake_words,
        "wake_gated": wake_gated,
        "asr": cfg.models.asr_dir.file_name().map(|n| n.to_string_lossy().into_owned()),
        "tts": tts.is_some(),
        "session": cfg.session_id,
    }));
    if wake_gated {
        emit(serde_json::json!({ "type": "state", "phase": "idle" }));
    }

    // LLM calls need an async context; one thread-local runtime for the whole
    // pipeline (generation is the only async work here).
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()?;

    loop {
        // 1) audio in (50 ms poll so disconnects are noticed quickly)
        let mut disconnect = false;
        match audio_rx.recv_timeout(Duration::from_millis(50)) {
            Ok(PipelineIn::Samples(chunk)) => window.extend_from_slice(&chunk),
            Err(RecvTimeoutError::Disconnected) => {
                // Client closed: flush any in-flight utterance so the last
                // words are not lost (e.g. a disconnect right after speaking).
                vad.flush();
                disconnect = true;
                // One silent frame so the frame loop below drains the flushed
                // segment through the normal transcribe-and-answer path.
                window.extend(std::iter::repeat(0.0f32).take(512));
            }
            Err(RecvTimeoutError::Timeout) => {}
        }

        // 2) 512-sample frames -> VAD + KWS (both always fed)
        while window.len() >= 512 {
            let win: Vec<f32> = window.drain(..512).collect();
            vad.accept_waveform(&win);
            if let (Some(k), Some(s)) = (kws.as_mut(), kws_stream.as_mut()) {
                s.accept_waveform(cfg.target_sample_rate as i32, &win);
                k.decode_ready(s);
                if let Some(res) = k.poll(s) {
                    if tts_busy {
                        tracing::debug!(keyword = %res.keyword, "kws wake ignored (assistant speaking)");
                    } else {
                        let now = Instant::now();
                        tracing::info!(keyword = %res.keyword, json = %res.json, "kws wake hit");
                        wake_recent = Some(now);
                        // Dedupe is per-detection, not per-keyword: sherpa
                        // replays the same (keyword, tokens) result until the
                        // stream is recreated, and KwsWake drops identical
                        // tuples. Without this reset the wake word only ever
                        // fires ONCE per connection.
                        k.reset();
                        kws_stream = Some(k.stream());
                    }
                    if !was_listening {
                        was_listening = true;
                        emit(serde_json::json!({ "type": "state", "phase": "listening" }));
                    }
                }
            }

            // 3) completed VAD segments -> transcribe -> answer
            while let Some(seg) = vad.front() {
                let utterance = seg.samples().to_vec();
                vad.pop();
                // Wake gate: ignore segments not preceded by a fresh wake word.
                let fresh_wake = if wake_gated {
                    wake_recent
                        .map(|t| t.elapsed() < Duration::from_secs(cfg.active_timeout_secs))
                        .unwrap_or(false)
                } else {
                    true
                };
                // Wake decision. The KWS spotter alone proved unreliable
                // for the out-of-vocabulary wake word "ciel": it missed
                // most genuine attempts and fired on noise. Audible
                // segments are therefore transcribed and the wake word is
                // also matched textually with sound-alike folding (whisper
                // hears "ciel" as "seal"/"sell"/"cell"/"siel"...).
                let audible = rms_db(&utterance) > -45.0;
                let transcript = if !fresh_wake && !audible {
                    // Quiet and no wake: nothing to hear, don't spend ASR.
                    String::new()
                } else {
                    asr.transcribe(&utterance)
                };
                let (mut rest, mut had_wake) = strip_wake_words(&transcript, &cfg.wake_words);
                // Text-gate fallback: without a KWS hit, only accept when
                // the transcript *starts* with the wake word, so ordinary
                // sentences that merely contain a sound-alike ("please seal
                // the envelope") can't open the session.
                let text_wake = had_wake || starts_with_wake(&transcript, &cfg.wake_words);
                if wake_gated && !fresh_wake && !text_wake {
                    // No KWS hit and no textual wake match: not for us.
                    tracing::info!(
                        rms_db = rms_db(&utterance),
                        transcript = %transcript,
                        "segment ignored (no wake word)"
                    );
                    if audible && !transcript.is_empty() {
                        emit(serde_json::json!({
                            "type": "ignored",
                            "rms_db": rms_db(&utterance),
                        }));
                    }
                    continue;
                }
                if wake_gated && !fresh_wake && text_wake {
                    // The text gate recovered a wake the KWS missed: keep
                    // the session open so follow-ups don't need KWS again.
                    wake_recent = Some(Instant::now());
                    tracing::info!(%transcript, "wake word matched in transcript (KWS missed it)");
                }
                if !had_wake && wake_gated && fresh_wake {
                    // KWS heard the wake word but whisper misheard its spelling
                    // ("sell", "zero", "sibel" for "ciel" — more than one edit
                    // from the fuzzy matcher's tolerance). The gate just fired,
                    // so the utterance starts with the wake word: rewrite it
                    // canonically and strip again instead of sending the
                    // mishearing to the LLM.
                    let repaired = fix_leading_wake(&transcript, &cfg.wake_words);
                    let (rest2, matched2) = strip_wake_words(&repaired, &cfg.wake_words);
                    if matched2 {
                        tracing::info!(%transcript, "whisper misheard wake word; leading token repaired");
                        rest = rest2;
                        had_wake = true;
                    }
                }
                let text = rest.trim().to_string();
                if text.is_empty() {
                    tracing::info!(
                        %transcript,
                        had_wake,
                        rms_db = rms_db(&utterance),
                        "utterance had no speech left after wake-word strip"
                    );
                    continue;
                }
                tracing::info!(%text, rms_db = rms_db(&utterance), "heard utterance");
                emit(serde_json::json!({ "type": "transcript", "text": text }));

                match generate_answer(&rt, state, settings, &text) {
                    Ok(answer) if !answer.is_empty() => {
                        tracing::info!(%answer, "reply");
                        emit(serde_json::json!({ "type": "reply", "text": answer }));
                        tts_busy = true;
                        if let Some(tts) = &tts {
                            speak(&answer, tts, settings, emit, emit_audio);
                        }
                        tts_busy = false;
                    }
                    Ok(_) => {
                        emit(serde_json::json!({ "type": "error", "message": "empty answer" }));
                    }
                    Err(err) => {
                        tracing::warn!(%err, "generation failed");
                        emit(serde_json::json!({ "type": "error", "message": err.to_string() }));
                    }
                }

                if wake_gated {
                    // One exchange per wake word: the next segment needs a new hit.
                    wake_recent = None;
                    was_listening = false;
                    emit(serde_json::json!({ "type": "state", "phase": "idle" }));
                }
            }
        }
        if disconnect {
            return Ok(());
        }
    }
}

/// One spoken exchange: shared-session history + the user's text -> answer.
fn generate_answer(
    rt: &tokio::runtime::Runtime,
    state: &SharedState,
    settings: &VoiceSettings,
    user_text: &str,
) -> anyhow::Result<String> {
    let status = rt.block_on(state.engine.status())?;
    if !status.loaded {
        anyhow::bail!("no model loaded on the server — POST /api/load or restart with --model");
    }

    let sid = settings.session.clone();
    state
        .sessions
        .set_system(&sid, settings.system_prompt.clone());
    let budget = (state.n_ctx / 2).max(512) as usize;
    let history = state.sessions.history(&sid, budget);
    let mut messages: Vec<ChatMessage> = history
        .into_iter()
        .map(|m| ChatMessage {
            role: match m.role.as_str() {
                "user" => Role::User,
                "assistant" => Role::Assistant,
                _ => Role::System,
            },
            content: m.content,
        })
        .collect();
    messages.push(ChatMessage {
        role: Role::User,
        content: user_text.to_string(),
    });

    let params = GenerationParams {
        // Mild sampling + repeat penalty: greedy decoding makes small models
        // loop forever ("the the the ..."), which is fatal for spoken answers.
        temperature: 0.7,
        top_k: 40,
        top_p: 0.9,
        repeat_penalty: 1.15,
        max_tokens: settings.max_answer_tokens.min(status.n_ctx as usize),
        ..Default::default()
    };
    let mut rx = state.engine.generate(messages, params)?;

    let mut text = String::new();
    rt.block_on(async {
        while let Some(ev) = rx.recv().await {
            match ev {
                GenEvent::Token { piece } => text.push_str(&piece),
                GenEvent::Done { .. } => break,
                GenEvent::Error { message } => anyhow::bail!("engine error: {message}"),
            }
        }
        Ok::<(), anyhow::Error>(())
    })?;

    let answer = text.trim().to_string();
    if !answer.is_empty() {
        SessionTurn {
            store: state.sessions.clone(),
            id: sid,
            user: user_text.to_string(),
            budget,
        }
        .record(&answer);
    }
    Ok(answer)
}

/// Synthesize the answer sentence by sentence and stream the samples to the
/// client as binary f32-LE frames, framed by `audio`/`audio_end` events so the
/// bridge knows the sample rate before the first byte arrives.
fn speak(
    answer: &str,
    tts: &Tts,
    settings: &VoiceSettings,
    emit: &dyn Fn(serde_json::Value),
    emit_audio: &dyn Fn(Vec<u8>),
) {
    let (_, spoken) = strip_emotion_tag(answer);
    let mut announced = false;
    for sentence in split_sentences(&spoken, 200) {
        match tts.synthesize(&sentence, settings.tts_sid, settings.tts_speed) {
            Ok((samples, rate)) => {
                if !announced {
                    emit(serde_json::json!({ "type": "audio", "rate": rate }));
                    announced = true;
                }
                tracing::info!(rate, samples = samples.len(), %sentence, "tts sentence");
                emit_audio(f32_to_pcm(&samples));
            }
            Err(err) => tracing::warn!(%err, %sentence, "tts failed"),
        }
    }
    if announced {
        emit(serde_json::json!({ "type": "audio_end" }));
    }
}

/// Rough level probe for logs (speech should sit above ~-40 dB).
fn rms_db(samples: &[f32]) -> f64 {
    let sum: f64 = samples.iter().map(|s| (*s as f64) * (*s as f64)).sum();
    let rms = (sum / samples.len().max(1) as f64).sqrt();
    20.0 * (rms + f64::EPSILON).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm_round_trip() {
        let samples = vec![0.0f32, -1.5, 0.25, f32::MAX];
        let bytes = f32_to_pcm(&samples);
        assert_eq!(bytes.len(), samples.len() * 4);
        assert_eq!(pcm_to_f32(&bytes), samples);
    }

    #[test]
    fn odd_byte_counts_are_ignored() {
        // Truncated trailing bytes must not panic.
        let bytes = f32_to_pcm(&[1.0f32, 2.0]);
        assert_eq!(pcm_to_f32(&bytes[..bytes.len() - 1]).len(), 1);
    }

    #[test]
    fn voice_settings_default() {
        let s = VoiceSettings::default();
        assert_eq!(s.wake_words, vec!["ciel".to_string()]);
        assert_eq!(s.session, "ciel");
    }
}
