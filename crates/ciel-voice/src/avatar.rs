//! Avatar bridge: forwards synthesized speech (and the optional emotion tag)
//! to the ciel-avatar parameter relay so a rendered avatar can lip-sync and
//! emote while the voice pipeline talks — plus transcript/lifecycle events
//! that feed the avatar page's chat panel.
//!
//! Wire protocol (controller side of the relay; one JSON message per job):
//!   speech:   {"expression": "joy", "activity": "speaking", "playback": "local",
//!              "tts": {"data": "<base64 wav>"}}
//! `playback` tells the page who owns the audible output: "local" (voice
//! daemon plays on its speakers — page stays a silent lip-sync analyser)
//! or "remote" (backend mode `--no-speaker` — the page must play the wav).
//!   event:    {"event": {"channel": "voice", "role": "user", "text": "..."}}
//!             {"event": {"channel": "voice", "activity": "thinking"}}
//! `expression` is omitted when the LLM emitted no emotion tag; `activity`
//! is omitted when the caller has no lifecycle event to report.
//!
//! The bridge runs on its own thread with a small single-threaded tokio
//! runtime (same pattern as the LLM bridge in `engine`). It connects lazily,
//! reconnects on demand, and silently no-ops while the relay is down so the
//! voice pipeline never blocks on avatar delivery.

use futures_util::SinkExt;
use std::sync::mpsc::{self, RecvTimeoutError, Sender};
use std::time::Duration;

use base64::prelude::{Engine as _, BASE64_STANDARD};
use tokio_tungstenite::tungstenite::Message;

/// One synthesized sentence waiting to be sent to the avatar.
pub struct AvatarJob {
    pub samples: Vec<f32>,
    pub rate: i32,
    /// Emotion tag parsed from the LLM answer (sent as `expression`).
    pub expression: Option<String>,
    /// Agent lifecycle event (sent as `activity`, e.g. "speaking"); drives
    /// renderer presets like the plexus avatar. Omitted when unknown.
    pub activity: Option<String>,
}

/// One thing to hand to the avatar relay: a synthesized sentence (speech)
/// or a transcript/lifecycle event for the page chat panel.
pub enum Outbox {
    Speech(AvatarJob),
    Event(serde_json::Value),
}

impl Outbox {
    /// A transcript line from one channel ("voice", "cli", "page").
    pub fn transcript(channel: &str, role: &str, text: &str) -> Outbox {
        Outbox::Event(serde_json::json!({
            "event": { "channel": channel, "role": role, "text": text },
        }))
    }

    /// A lifecycle event without text ("thinking" | "idle").
    pub fn activity(channel: &str, activity: &str) -> Outbox {
        Outbox::Event(serde_json::json!({
            "event": { "channel": channel, "activity": activity },
        }))
    }
}

/// Owns the bridge thread; keep it alive while the pipeline runs, then call
/// [`Bridge::finish`] to flush pending jobs and wait for the thread to exit.
pub struct Bridge {
    tx: Sender<Outbox>,
    join: Option<std::thread::JoinHandle<()>>,
}

impl Bridge {
    /// Sender used by the pipeline to hand over jobs.
    pub fn sender(&self) -> Sender<Outbox> {
        self.tx.clone()
    }

    /// Wait for the bridge thread to drain its channel and exit. The caller
    /// must have dropped all sender clones beforehand (the thread exits once
    /// the last sender is gone); otherwise this blocks until they are.
    pub fn finish(self) {
        let Self { tx, join } = self;
        drop(tx);
        if let Some(h) = join {
            let _ = h.join();
        }
    }
}

/// Spawn the bridge thread. Dropping every sender makes the thread drain its
/// channel and exit.
pub fn spawn(relay_url: String, local_speaker: bool) -> Bridge {
    let (tx, rx) = mpsc::channel::<Outbox>();
    let join = std::thread::Builder::new()
        .name("ciel-avatar-bridge".into())
        .spawn(move || bridge_main(relay_url, local_speaker, rx))
        .expect("spawn avatar bridge thread");
    Bridge {
        tx,
        join: Some(join),
    }
}

fn bridge_main(relay_url: String, local_speaker: bool, rx: mpsc::Receiver<Outbox>) {
    let rt = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(rt) => rt,
        Err(e) => {
            tracing::warn!(%e, "avatar bridge: tokio runtime failed, bridge disabled");
            return;
        }
    };
    let mut state = RelayState::new();
    loop {
        // Wait for work without burning CPU.
        let job = match rx.recv_timeout(Duration::from_millis(250)) {
            Ok(job) => job,
            Err(RecvTimeoutError::Timeout) => continue,
            Err(RecvTimeoutError::Disconnected) => {
                // Drain whatever is still queued so the last sentence lands.
                while let Ok(job) = rx.try_recv() {
                    deliver(&rt, &relay_url, local_speaker, &mut state, &job);
                }
                break;
            }
        };
        deliver(&rt, &relay_url, local_speaker, &mut state, &job);
    }
}

/// Connection state shared across jobs: the stream plus an exponential
/// backoff so a permanently-down relay logs once and then stays quiet,
/// instead of failing once per TTS job.
struct RelayState {
    stream: Option<
        tokio_tungstenite::WebSocketStream<
            tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>,
        >,
    >,
    failures: u32,
    next_attempt: Option<std::time::Instant>,
}

impl RelayState {
    fn new() -> Self {
        Self {
            stream: None,
            failures: 0,
            next_attempt: None,
        }
    }

    /// True when we should try (re)connecting now; false while backing off.
    fn may_connect(&mut self) -> bool {
        match self.next_attempt {
            Some(t) if std::time::Instant::now() < t => false,
            _ => true,
        }
    }

    fn note_failure(&mut self, e: &anyhow::Error) {
        self.failures = self.failures.saturating_add(1).min(6);
        let backoff = std::time::Duration::from_secs(1u64 << self.failures); // 2s .. 64s
        self.next_attempt = Some(std::time::Instant::now() + backoff);
        tracing::info!(
            "avatar bridge: relay unreachable ({e}); retrying in {backoff:?}, staying quiet until then"
        );
    }

    fn note_success(&mut self) {
        self.failures = 0;
        self.next_attempt = None;
    }
}

/// Deliver one job, (re)connecting as needed (with backoff while the relay
/// is down). Gives up on this job when the relay is unreachable.
fn deliver(
    rt: &tokio::runtime::Runtime,
    relay_url: &str,
    local_speaker: bool,
    state: &mut RelayState,
    job: &Outbox,
) {
    let Some(msg) = build_outbox(job, local_speaker) else {
        return;
    }; // empty audio: nothing to send
    let mut sent = false;
    while !sent {
        if state.stream.is_none() {
            if !state.may_connect() {
                tracing::debug!("avatar bridge: relay down (backing off), job dropped");
                return;
            }
            match rt.block_on(connect(relay_url)) {
                Ok(ws) => {
                    tracing::info!("avatar bridge: connected to {relay_url}");
                    state.stream = Some(ws);
                    state.note_success();
                }
                Err(e) => {
                    state.note_failure(&e);
                    return;
                }
            }
        }
        let Some(ws) = state.stream.as_mut() else {
            return;
        };
        match rt.block_on(ws.send(Message::text(msg.clone()))) {
            Ok(()) => sent = true,
            Err(e) => {
                tracing::debug!("avatar bridge: send failed ({e}), reconnecting");
                state.stream = None;
            }
        }
    }
}

async fn connect(
    url: &str,
) -> anyhow::Result<
    tokio_tungstenite::WebSocketStream<tokio_tungstenite::MaybeTlsStream<tokio::net::TcpStream>>,
> {
    let (ws, _) = tokio_tungstenite::connect_async(url).await?;
    Ok(ws)
}

/// Build the relay JSON for one outbox item.
fn build_outbox(job: &Outbox, local_speaker: bool) -> Option<String> {
    match job {
        Outbox::Speech(job) => build_message(job, local_speaker),
        Outbox::Event(v) => serde_json::to_string(v).ok(),
    }
}

/// Build the relay JSON for one speech job:
/// `{"expression"?, "activity"?, "playback": "local"|"remote", "tts": {"data"}}`.
fn build_message(job: &AvatarJob, local_speaker: bool) -> Option<String> {
    if job.samples.is_empty() {
        return None;
    }
    let wav = encode_wav(&job.samples, job.rate);
    let mut map = serde_json::Map::new();
    if let Some(expression) = &job.expression {
        map.insert(
            "expression".into(),
            serde_json::Value::String(expression.clone()),
        );
    }
    if let Some(activity) = &job.activity {
        map.insert(
            "activity".into(),
            serde_json::Value::String(activity.clone()),
        );
    }
    map.insert(
        "playback".into(),
        serde_json::Value::String(if local_speaker { "local" } else { "remote" }.into()),
    );
    map.insert(
        "tts".into(),
        serde_json::json!({ "data": BASE64_STANDARD.encode(wav) }),
    );
    serde_json::to_string(&serde_json::Value::Object(map)).ok()
}

/// Encode mono f32 samples as a 16-bit PCM WAV (RIFF/PCM, little-endian).
fn encode_wav(samples: &[f32], rate: i32) -> Vec<u8> {
    let rate = rate.max(1) as u32;
    let data_size = (samples.len() as u32) * 2;
    let mut out = Vec::with_capacity(44 + data_size as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_size).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes()); // fmt chunk size
    out.extend_from_slice(&1u16.to_le_bytes()); // format: PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // channels: mono
    out.extend_from_slice(&rate.to_le_bytes()); // sample rate
    out.extend_from_slice(&(rate * 2).to_le_bytes()); // byte rate
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_size.to_le_bytes());
    for s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wav_header_and_payload() {
        let samples = vec![0.0, 1.0, -1.0, 0.5];
        let wav = encode_wav(&samples, 22050);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(wav.len(), 44 + 8);
        // Samples start at byte 44: 0.0, 1.0, -1.0, 0.5
        assert_eq!(&wav[44..46], &[0, 0]); // 0.0
        assert_eq!(&wav[46..48], &[255, 127]); // 1.0 -> 32767 LE
        assert_eq!(&wav[48..50], &[1, 128]); // -1.0 -> -32767 LE
        assert_eq!(&wav[50..52], &[0, 64]); // 0.5 -> 16384 LE
    }

    #[test]
    fn wav_clamps_out_of_range_samples() {
        let wav = encode_wav(&[2.0, -2.0], 16000);
        assert_eq!(&wav[44..46], &[255, 127]); // 2.0 clamped to +1 -> 32767
        assert_eq!(&wav[46..48], &[1, 128]); // -2.0 clamped to -1 -> -32767
    }

    #[test]
    fn message_carries_expression_and_wav() {
        let job = AvatarJob {
            samples: vec![0.25; 100],
            rate: 22050,
            expression: Some("joy".into()),
            activity: Some("speaking".into()),
        };
        let msg = build_message(&job, true).unwrap();
        let v: serde_json::Value = serde_json::from_str(&msg).unwrap();
        assert_eq!(v["expression"], "joy");
        assert_eq!(v["activity"], "speaking");
        assert_eq!(v["playback"], "local");
        // Backend mode flips the flag so the page takes over playback.
        let v2: serde_json::Value =
            serde_json::from_str(&build_message(&job, false).unwrap()).unwrap();
        assert_eq!(v2["playback"], "remote");
        let data = v["tts"]["data"].as_str().unwrap();
        let wav = BASE64_STANDARD.decode(data).unwrap();
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(wav.len(), 44 + 200);
    }

    #[test]
    fn message_omits_expression_when_absent() {
        let job = AvatarJob {
            samples: vec![0.0; 10],
            rate: 22050,
            expression: None,
            activity: None,
        };
        let v: serde_json::Value =
            serde_json::from_str(&build_message(&job, true).unwrap()).unwrap();
        assert!(v.get("expression").is_none());
        assert!(v.get("activity").is_none());
        assert_eq!(v["playback"], "local");
        assert!(v["tts"]["data"].is_string());
    }

    #[test]
    fn empty_audio_builds_no_message() {
        let job = AvatarJob {
            samples: vec![],
            rate: 22050,
            expression: None,
            activity: None,
        };
        assert!(build_message(&job, false).is_none());
    }
}
