//! The ONE config file for the whole setup: `ciel.toml`.
//!
//! Search order (first hit wins):
//!   1. the path given with `--config`,
//!   2. `./ciel.toml` (project directory),
//!   3. `~/.config/ciel/config.toml`,
//!   4. `~/.ciel.toml`.
//!
//! Every key is optional — missing keys fall back to built-in defaults, and
//! command-line flags (when present) override the file. Both binaries read
//! the same file: `ciel-server` uses the `[server]` section, `ciel-voice`
//! uses `[voice]`.

use std::path::{Path, PathBuf};

use serde::Deserialize;

/// Default avatar relay URL used when the config says `avatar = true`.
pub const DEFAULT_AVATAR_URL: &str = "ws://127.0.0.1:8790/";

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct FileConfig {
    pub server: ServerSection,
    pub voice: VoiceSection,
}

/// `[server]` — read by the `ciel-server` binary.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ServerSection {
    pub model: Option<PathBuf>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub ctx_size: Option<u32>,
    pub n_gpu_layers: Option<u32>,
    pub threads: Option<i32>,
    pub mlock: Option<bool>,
    /// Force CPU-only (hide the CUDA backend entirely).
    pub no_gpu: Option<bool>,
    pub models_dir: Option<PathBuf>,
    pub voice_models: Option<PathBuf>,
    pub voice_wake: Vec<String>,
    pub no_voice_wake: Option<bool>,
    pub voice_lang: Option<String>,
    pub voice_session: Option<String>,
    /// Wake-word (KWS) sensitivity for /voice. Lower = more sensitive
    /// (0.05 default; try 0.02 for quiet mics, 0.15+ against noise).
    pub kws_threshold: Option<f32>,
}

/// `[voice]` — read by the `ciel-voice` binary (every subcommand).
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct VoiceSection {
    pub server_url: Option<String>,
    pub ws_url: Option<String>,
    pub session: Option<String>,
    pub ws_port: Option<u16>,
    pub models_dir: Option<PathBuf>,
    pub device: Option<String>,
    pub speaker_device: Option<String>,
    pub mic_gain: Option<f32>,
    pub no_speaker: Option<bool>,
    pub system_prompt: Option<String>,
    pub language: Option<String>,
    pub kws_threshold: Option<f32>,
    pub wake_words: Vec<String>,
    /// `avatar = true` -> default relay URL, `avatar = "ws://..."` -> explicit.
    pub avatar: Option<AvatarSetting>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
pub enum AvatarSetting {
    Url(String),
    On(bool),
}

impl VoiceSection {
    /// Resolve `avatar` the same way the bare CLI flag does: `true` means the
    /// default relay URL. `None` = not configured at all.
    pub fn avatar_url(&self) -> Option<String> {
        match &self.avatar {
            Some(AvatarSetting::Url(url)) => Some(url.clone()),
            Some(AvatarSetting::On(true)) => Some(DEFAULT_AVATAR_URL.to_string()),
            _ => None,
        }
    }
}

/// Candidate file locations, in priority order. `explicit` (from --config)
/// short-circuits the search.
pub fn candidates(explicit: Option<&Path>) -> Vec<PathBuf> {
    if let Some(p) = explicit {
        return vec![p.to_path_buf()];
    }
    let mut out = vec![PathBuf::from("ciel.toml")];
    if let Ok(home) = std::env::var("HOME") {
        let home = PathBuf::from(home);
        out.push(home.join(".config/ciel/config.toml"));
        out.push(home.join(".ciel.toml"));
    }
    out
}

/// Load the config. An explicit `--config` that is missing or broken is a
/// hard error (the user asked for that file); implicit candidates are skipped
/// silently, and a broken one is reported and exits.
pub fn load(explicit: Option<&Path>) -> FileConfig {
    for cand in candidates(explicit) {
        let text = match std::fs::read_to_string(&cand) {
            Ok(t) => t,
            Err(_) if explicit.is_none() => continue,
            Err(err) => fail(&cand, &err.to_string()),
        };
        match toml::from_str::<FileConfig>(&text) {
            Ok(cfg) => {
                eprintln!("[ciel] config: {}", cand.display());
                return cfg;
            }
            Err(err) => fail(&cand, &err.to_string()),
        }
    }
    FileConfig::default()
}

fn fail(path: &Path, err: &str) -> ! {
    eprintln!("[ciel] bad config {}:\n{err}", path.display());
    std::process::exit(2);
}
