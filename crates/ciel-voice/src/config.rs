//! Configuration for the voice pipeline.

use std::path::{Path, PathBuf};

/// Where the voice models live.
#[derive(Debug, Clone)]
pub struct ModelPaths {
    /// Base directory holding vad/, asr/, tts/ and kws/.
    pub base: PathBuf,
    /// Silero VAD onnx model.
    pub vad: PathBuf,
    /// Offline ASR model directory (e.g. whisper int8): needs encoder/decoder/tokens.
    pub asr_dir: PathBuf,
    /// TTS model directory (VITS/Piper style): needs model.onnx, tokens.txt, ...
    pub tts_dir: PathBuf,
}

impl ModelPaths {
    /// Optional streaming wake-word (keyword spotting) model directory.
    pub fn kws_dir(&self) -> PathBuf {
        self.base.join("kws")
    }
}

/// Pick the ASR model directory under `<base>/asr/`:
/// `CIEL_VOICE_ASR` (a directory name, set by `make voice-run ASR_SIZE=...`)
/// wins; otherwise the first directory that actually contains a model
/// (tokens.txt), preferring int8 variants. Falls back to the historical
/// `whisper-tiny-int8` path so errors stay informative.
fn resolve_asr_dir(base: &Path) -> PathBuf {
    let asr_root = base.join("asr");
    let ready = |p: &Path| p.join("tokens.txt").is_file();
    if let Ok(name) = std::env::var("CIEL_VOICE_ASR") {
        if !name.is_empty() {
            return asr_root.join(name);
        }
    }
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(&asr_root)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.is_dir() && ready(p))
                .collect()
        })
        .unwrap_or_default();
    // Quality first, then int8: alphabetical order does NOT track model size
    // ("whisper-tiny" sorts before "whisper-turbo"), so rank by name instead.
    // Unknown names rank below the known ones and tie-break alphabetically.
    fn rank(p: &std::path::Path) -> (u8, bool, String) {
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let quality: u8 = if name.contains("large") {
            0
        } else if name.contains("turbo") {
            1
        } else if name.contains("medium") {
            2
        } else if name.contains("small") {
            3
        } else if name.contains("base") {
            4
        } else {
            5 // tiny and anything unrecognized
        };
        (quality, !name.contains("int8"), name)
    }
    candidates.sort_by_key(|p| rank(p));
    candidates
        .first()
        .cloned()
        .unwrap_or_else(|| asr_root.join("whisper-tiny-int8"))
}

/// Pick the TTS model directory under `<base>/tts/`: `CIEL_VOICE_TTS`
/// (a directory name) wins; otherwise the best model available, preferring
/// Kokoro (natural prosody) over the VITS `default`, then any other
/// complete model. Falls back to `tts/default` so errors stay informative.
fn resolve_tts_dir(base: &Path) -> PathBuf {
    let tts_root = base.join("tts");
    let ready = |p: &Path| {
        p.join("tokens.txt").is_file()
            && (p.join("model.onnx").is_file()
                || std::fs::read_dir(p)
                    .map(|rd| {
                        rd.filter_map(|e| e.ok())
                            .any(|e| e.path().extension().map(|x| x == "onnx").unwrap_or(false))
                    })
                    .unwrap_or(false))
    };
    if let Ok(name) = std::env::var("CIEL_VOICE_TTS") {
        if !name.is_empty() {
            return tts_root.join(name);
        }
    }
    // Quality first: kokoro beats the legacy VITS default.
    fn rank(p: &Path) -> (u8, String) {
        let name = p
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        let quality: u8 = if name.contains("kokoro") {
            0
        } else if name == "default" {
            1
        } else {
            2
        };
        (quality, name)
    }
    let mut candidates: Vec<PathBuf> = std::fs::read_dir(&tts_root)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .map(|e| e.path())
                .filter(|p| p.is_dir() && ready(p))
                .collect()
        })
        .unwrap_or_default();
    candidates.sort_by_key(|p| rank(p));
    candidates
        .first()
        .cloned()
        .unwrap_or_else(|| tts_root.join("default"))
}

impl ModelPaths {
    /// Default layout under a base models directory:
    /// `<base>/vad/silero_vad.onnx`, `<base>/asr/<name>/*`, `<base>/tts/<name>/*`.
    pub fn standard(base: impl AsRef<Path>) -> Self {
        let base = base.as_ref();
        Self {
            base: base.to_path_buf(),
            vad: base.join("vad").join("silero_vad.onnx"),
            asr_dir: resolve_asr_dir(base),
            tts_dir: resolve_tts_dir(base),
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        let missing = |p: &Path| format!("missing model path: {}", p.display());
        if !self.vad.exists() {
            return Err(missing(&self.vad));
        }
        if !self.tts_dir.join("tokens.txt").exists() {
            return Err(missing(&self.tts_dir.join("tokens.txt")));
        }
        if !self.tts_dir.join("voices.bin").exists() {
            // VITS-style models need an onnx model on disk; kokoro models
            // are fine as long as tokens.txt is there (checked above).
            let has_onnx = std::fs::read_dir(&self.tts_dir)
                .map(|rd| {
                    rd.filter_map(|e| e.ok())
                        .any(|e| e.path().extension().map(|x| x == "onnx").unwrap_or(false))
                })
                .unwrap_or(false);
            if !has_onnx {
                return Err(missing(&self.tts_dir.join("model.onnx")));
            }
        }
        Ok(())
    }
}

/// Full runtime configuration.
#[derive(Debug, Clone)]
pub struct VoiceConfig {
    pub models: ModelPaths,
    /// Words that wake the assistant, e.g. ["ciel", "ciel"].
    pub wake_words: Vec<String>,
    /// If an utterance is only the wake word(s), stay active for this long (s).
    pub active_timeout_secs: u64,
    /// VAD thresholds.
    pub vad_threshold: f32,
    pub min_silence_secs: f32,
    pub min_speech_secs: f32,
    pub max_speech_secs: f32,
    /// Sample rate fed to VAD/ASR (resampled from the device rate).
    pub target_sample_rate: u32,
    /// LLM generation params for spoken answers (short by default).
    pub max_answer_tokens: usize,
    /// System prompt for spoken answers.
    pub system_prompt: String,
    /// Optional ASR language hint (None = auto-detect, multilingual whisper).
    pub asr_language: Option<String>,
    /// Optional device name substrings (default devices when None).
    pub mic_device: Option<String>,
    pub speaker_device: Option<String>,
    pub speaker: bool,
    /// Local speaker playback. `true` (default, "standalone") plays TTS on
    /// this machine; `false` ("backend", `--no-speaker`) keeps the local
    /// speaker off and lets the avatar page be the audible output (requires
    /// `avatar_relay`).
    /// TTS voice id (multi-speaker models) and speed.
    pub tts_sid: i32,
    pub tts_speed: f32,
    /// When set, synthesized speech (plus the parsed emotion tag) is forwarded
    /// to this ciel-avatar parameter relay URL (e.g. ws://127.0.0.1:8790/),
    /// so the rendered avatar lip-syncs and emotes while Ciel talks.
    pub avatar_relay: Option<String>,
    /// URL of the running ciel-server that provides the LLM brain
    /// (e.g. http://127.0.0.1:8080). The voice pipeline no longer embeds an
    /// engine — one shared model serves voice, CLI and the avatar page.
    pub server_url: Option<String>,
    /// Conversation session id shared with the CLI and the avatar page, so
    /// every channel sees the same memory (server-side session storage).
    pub session_id: String,
    /// Digital mic pre-amplification (1.0 = unchanged). Raise it when the
    /// input level is too low and whisper hallucinates noise tags.
    pub mic_gain: f32,
    /// Minimum score for a streaming keyword-spotter wake hit (0..1).
    /// Only used when the optional kws model is installed.
    pub kws_threshold: f32,
}

impl Default for VoiceConfig {
    fn default() -> Self {
        Self {
            models: ModelPaths::standard("models/voice"),
            wake_words: vec!["ciel".into(), "ciel".into()],
            active_timeout_secs: 10,
            vad_threshold: 0.5,
            min_silence_secs: 0.35,
            min_speech_secs: 0.2,
            max_speech_secs: 15.0,
            target_sample_rate: 16000,
            max_answer_tokens: 256,
            // The LLM must answer in the user's language; the prompt itself stays
            // English (project-wide docs language) but instructs short spoken answers.
            system_prompt: "You are Ciel, a local voice assistant. Answer briefly and clearly in 1-3 sentences, in the same language the user speaks, because your answer will be spoken aloud. Start every answer with exactly one bracketed mood tag for the avatar: [joy], [sad], [angry], [surprised], [smug], [shy] or [neutral].".to_string(),
            asr_language: None,
            mic_device: None,
            speaker_device: None,
            speaker: true,
            tts_sid: 0,
            tts_speed: 1.05,
            avatar_relay: None,
            server_url: None,
            session_id: "ciel".into(),
            mic_gain: 1.0,
            kws_threshold: crate::kws::DEFAULT_THRESHOLD,
        }
    }
}
