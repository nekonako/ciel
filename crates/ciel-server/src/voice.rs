//! Server-side voice perception behind the `/voice` WebSocket.
//!
//! Architecture: the `ciel-voice` daemon runs as a thin bridge — it streams
//! raw 16 kHz mono PCM (little-endian f32 binary frames) here and plays the
//! text replies with its local TTS model. Every perception stage runs in this
//! module, inside the server process:
//!
//!   - Silero VAD delimits utterances (code shared with the daemon crate),
//!   - a streaming keyword-spotter wakes the pipeline on the wake word
//!     (`--voice-wake`; empty list = transcribe everything),
//!   - whisper (offline ASR) transcribes each VAD segment,
//!   - the answer is generated through the SAME shared-session engine path
//!     the HTTP chat uses, so the voice conversation shares memory with the
//!     CLI and the avatar page.
//!
//! Wire protocol (client = bridge daemon):
//!   client -> server: binary frames of 16 kHz mono f32 LE PCM
//!   server -> client: one JSON object per line/event:
//!     {"type":"ready","wake":[...],"wake_gated":bool,"asr":"whisper-tiny-int8"}
//!     {"type":"transcript","text":"..."}          (user utterance, wake stripped)
//!     {"type":"reply","text":"..."}               (assistant answer)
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
use ciel_voice::text::strip_wake_words;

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
        }
    }
}

/// One message from the WebSocket task into the perception pipeline thread.
enum PipelineIn {
    Samples(Vec<f32>),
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
    let (event_tx, mut event_rx) = tokio::sync::mpsc::unbounded_channel::<String>();

    std::thread::Builder::new()
        .name("voice-pipeline".into())
        .spawn(move || run_pipeline(state, settings, audio_rx, event_tx))
        .expect("spawn voice pipeline thread");

    let (mut sink, mut source) = socket.split();
    loop {
        tokio::select! {
            // Pipeline events (ready/transcript/reply/state/error) -> client.
            ev = event_rx.recv() => match ev {
                Some(json) => {
                    if sink.send(Message::Text(json.into())).await.is_err() {
                        break;
                    }
                }
                // Pipeline thread exited: close the socket so the client
                // knows the connection is gone.
                None => break,
            },
            msg = source.next() => match msg {
                Some(Ok(Message::Binary(bytes))) => {
                    let _ = audio_tx.send(PipelineIn::Samples(pcm_to_f32(&bytes)));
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
    samples
        .iter()
        .flat_map(|s| s.to_le_bytes())
        .collect()
}

fn run_pipeline(
    state: SharedState,
    settings: Arc<VoiceSettings>,
    audio_rx: mpsc::Receiver<PipelineIn>,
    event_tx: tokio::sync::mpsc::UnboundedSender<String>,
) {
    let emit = |value: serde_json::Value| {
        let _ = event_tx.send(value.to_string());
    };

    if let Err(err) = pipeline_loop(&state, &settings, audio_rx, &emit) {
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
    let mut kws = if cfg.wake_words.is_empty() {
        None
    } else {
        KwsWake::load(&cfg.models.kws_dir(), &cfg.wake_words, cfg.kws_threshold)?
    };
    let wake_gated = kws.is_some();
    let mut kws_stream = kws.as_ref().map(|k| k.stream());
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
                    let now = Instant::now();
                    tracing::info!(keyword = %res.keyword, json = %res.json, "kws wake hit");
                    wake_recent = Some(now);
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
                if wake_gated {
                    let fresh = wake_recent
                        .map(|t| t.elapsed() < Duration::from_secs(cfg.active_timeout_secs))
                        .unwrap_or(false);
                    if !fresh {
                        tracing::info!(
                            rms_db = rms_db(&utterance),
                            "segment ignored (no recent wake word)"
                        );
                        continue;
                    }
                }
                let transcript = asr.transcribe(&utterance);
                let (rest, had_wake) = strip_wake_words(&transcript, &cfg.wake_words);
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
    state.sessions.set_system(&sid, settings.system_prompt.clone());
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
