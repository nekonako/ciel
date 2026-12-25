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

/// `server.moe_cache_mib`: either a fixed size in MiB or the string
/// `"auto"` (llama-server `--moe-cache-mib auto`, what Unsloth Studio runs
/// with), which sizes the MoE expert cache from the VRAM free when the
/// model is loaded.
#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(untagged)]
pub enum MoeCacheMib {
    /// `"auto"` / `"-1"`: size from free VRAM at load time.
    Auto(String),
    /// A fixed size in MiB (0 = disabled).
    Size(u32),
}

impl MoeCacheMib {
    /// Parse a CLI/config value: `"auto"`/`"-1"` or a non-negative MiB size.
    pub fn parse(s: &str) -> Option<Self> {
        let t = s.trim();
        if t == "auto" || t == "-1" {
            Some(Self::Auto(t.to_string()))
        } else {
            t.parse::<u32>().ok().map(Self::Size)
        }
    }

    /// True for a valid `"auto"`/`"-1"` value.
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto(s) if s == "auto" || s == "-1")
    }

    /// Fixed size in MiB (0 when auto — the engine sizes that at load).
    pub fn size_mib(&self) -> u32 {
        match self {
            Self::Size(m) => *m,
            Self::Auto(_) => 0,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct FileConfig {
    pub server: ServerSection,
    pub voice: VoiceSection,
    pub provider: ProviderSection,
    /// `[web_search]` — search provider for the agent's web_search tool.
    #[serde(default)]
    pub web_search: WebSearchSection,
    /// `[providers.<name>]` — named remote backends, e.g.
    /// `[providers.studio]`. Chat requests whose `model` resolves to one are
    /// forwarded there instead of running on the local engine.
    pub providers: std::collections::HashMap<String, RemoteProvider>,
}

/// `[web_search]` — where the agent's web_search tool looks things up.
/// Defaults to keyless DuckDuckGo scraping; set `endpoint` to a
/// SearXNG-compatible JSON search when DDG blocks the server's IP.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct WebSearchSection {
    /// SearXNG base URL, queried as `{endpoint}?q=<query>&format=json`.
    /// Example: `"http://127.0.0.1:8081/search"` for a local SearXNG.
    pub endpoint: Option<String>,
    /// Optional bearer token (SearXNG ignores it; some frontends want one).
    pub api_key: Option<String>,
}

/// `[provider]` — routing defaults for the remote backends in `[providers]`.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ProviderSection {
    /// Provider used when a request names no model and the local engine is
    /// idle (a loaded local model always wins).
    pub default: Option<String>,
}

/// One remote OpenAI-compatible backend.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct RemoteProvider {
    /// API root, e.g. `http://127.0.0.1:8888/v1`.
    pub base_url: String,
    /// Inline API key — avoid committing secrets; prefer `api_key_env`.
    pub api_key: Option<String>,
    /// Environment variable holding the API key.
    pub api_key_env: Option<String>,
    /// Model served when the provider is selected without a model id.
    pub model: Option<String>,
}

/// `[server]` — read by the `ciel-server` binary.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub struct ServerSection {
    pub model: Option<PathBuf>,
    /// Optional multimodal vision projector (`mmproj*.gguf`) for the startup model.
    pub mmproj: Option<PathBuf>,
    pub host: Option<String>,
    pub port: Option<u16>,
    pub ctx_size: Option<u32>,
    pub n_gpu_layers: Option<u32>,
    /// Unsloth MoE strategy: expert FFNs -> CPU, everything else -> GPU
    /// (llama.cpp `--n-cpu-moe`; forces full layer offload).
    pub cpu_moe: Option<bool>,
    /// Force flash attention on (llama.cpp `--flash-attn on`).
    pub flash_attn: Option<bool>,
    pub threads: Option<i32>,
    pub mlock: Option<bool>,
    /// Quantize the KV cache to q8_0 (llama-server `--cache-type-k/v q8_0`).
    pub kv_cache_q8: Option<bool>,
    /// MoE expert cache (llama-server `--moe-cache-mib`): a size in MiB,
    /// `0`/absent = disabled, `"auto"` = sized from the VRAM free at load
    /// (what Unsloth Studio runs with).
    pub moe_cache_mib: Option<MoeCacheMib>,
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
    /// Directory where conversation sessions persist across restarts
    /// (one JSON file per session id). Default:
    /// ~/.local/share/ciel/sessions. An empty string disables disk
    /// persistence (memory only).
    pub sessions_dir: Option<PathBuf>,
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

#[cfg(test)]
mod moe_cache_tests {
    use super::*;

    #[test]
    fn parses_cli_values() {
        assert!(matches!(MoeCacheMib::parse("auto"), Some(MoeCacheMib::Auto(_))));
        assert!(matches!(MoeCacheMib::parse("-1"), Some(MoeCacheMib::Auto(_))));
        assert_eq!(MoeCacheMib::parse(" 2048 "), Some(MoeCacheMib::Size(2048)));
        assert_eq!(MoeCacheMib::parse("banana"), None);
        assert_eq!(MoeCacheMib::parse("-5"), None);
    }

    #[test]
    fn deserializes_toml_values() {
        let s: ServerSection = toml::from_str("moe_cache_mib = \"auto\"").unwrap();
        assert!(s.moe_cache_mib.as_ref().unwrap().is_auto());
        let s: ServerSection = toml::from_str("moe_cache_mib = 2048").unwrap();
        let m = s.moe_cache_mib.unwrap();
        assert!(!m.is_auto());
        assert_eq!(m.size_mib(), 2048);
        let s: ServerSection = toml::from_str("").unwrap();
        assert!(s.moe_cache_mib.is_none());
    }
}

#[cfg(test)]
mod provider_config_tests {
    use super::*;

    #[test]
    fn parses_provider_section() {
        let text = r#"
[server]
port = 8090

[provider]
default = "studio"

[providers.studio]
base_url = "http://127.0.0.1:8888/v1"
api_key_env = "UNSLOTH_API_KEY"
model = "unsloth/Qwen4-35B-A3B-GGUF"
"#;
        let cfg: FileConfig = toml::from_str(text).expect("provider config must parse");
        assert_eq!(cfg.provider.default.as_deref(), Some("studio"));
        let p = cfg.providers.get("studio").expect("studio provider");
        assert_eq!(p.base_url, "http://127.0.0.1:8888/v1");
        assert_eq!(p.api_key_env.as_deref(), Some("UNSLOTH_API_KEY"));
        assert_eq!(p.model.as_deref(), Some("unsloth/Qwen4-35B-A3B-GGUF"));
    }
}
