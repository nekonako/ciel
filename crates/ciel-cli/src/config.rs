//! Persistent CLI configuration.
//!
//! Stored as TOML in `$CIEL_CONFIG`, else `$XDG_CONFIG_HOME/ciel/config.toml`,
//! else `~/.config/ciel/config.toml`. Every field can also be overridden by
//! the `CIEL_*` environment variable or a command-line flag; precedence is
//! flag > env > config file > built-in default.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::colors;

pub const DEFAULT_URL: &str = "http://127.0.0.1:8080";

#[derive(Serialize, Deserialize, Default, Clone, Debug)]
#[serde(default)]
pub struct Config {
    /// ciel-server base URL, e.g. `http://127.0.0.1:8080`.
    pub url: Option<String>,
    /// Preferred model file (path relative to the server's models dir);
    /// loaded automatically at chat start when nothing is loaded yet.
    pub model: Option<String>,
    /// System prompt prepended to every conversation.
    pub system: Option<String>,
    /// Default sampling temperature.
    pub temperature: Option<f32>,
    /// Default max tokens per reply.
    pub max_tokens: Option<u32>,
    /// Shared conversation session id (voice daemon + avatar page use the
    /// same one, so every channel remembers the same conversation).
    pub session: Option<String>,
}

/// Known config keys for `ciel config set/unset`.
pub const KEYS: [&str; 6] = [
    "url",
    "model",
    "system",
    "temperature",
    "max_tokens",
    "session",
];

impl Config {
    pub fn path() -> PathBuf {
        if let Some(p) = std::env::var_os("CIEL_CONFIG") {
            return PathBuf::from(p);
        }
        let base = std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(std::env::var_os("HOME").unwrap_or_else(|| ".".into()))
                    .join(".config")
            });
        base.join("ciel").join("config.toml")
    }

    /// Load the config file; a missing file is not an error.
    pub fn load() -> Result<Config> {
        let path = Config::path();
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Config::default()),
            Err(e) => return Err(e).with_context(|| format!("reading {}", path.display())),
        };
        toml::from_str(&text).with_context(|| format!("parsing {}", path.display()))
    }

    pub fn save(&self) -> Result<()> {
        let path = Config::path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let text = toml::to_string_pretty(self)?;
        std::fs::write(&path, text).with_context(|| format!("writing {}", path.display()))
    }

    /// Effective server URL: env `CIEL_URL` > config > default, trailing slashes trimmed.
    pub fn resolve_url(&self, flag: Option<&str>) -> String {
        let raw = flag
            .map(str::to_string)
            .or_else(|| std::env::var("CIEL_URL").ok())
            .or_else(|| self.url.clone())
            .unwrap_or_else(|| DEFAULT_URL.to_string());
        raw.trim_end_matches('/').to_string()
    }

    /// Where a value came from, for `ciel config` display.
    pub fn source(flag: Option<&str>, key: &str) -> &'static str {
        if flag.is_some() {
            "--flag"
        } else if std::env::var_os(format!("CIEL_{}", key.to_uppercase())).is_some() {
            "env"
        } else {
            "config/default"
        }
    }
}

/// Render the config for `ciel config` (no action): effective values + path.
pub fn show(cfg: &Config, url_flag: Option<&str>) {
    let path = Config::path();
    println!("{}", colors::strong("ciel config"));
    println!(
        "  {} {}",
        colors::kv("path", &path.display().to_string()),
        colors::faint(if path.exists() {
            "(exists)"
        } else {
            "(not created yet)"
        })
    );
    let url = cfg.resolve_url(url_flag);
    println!(
        "  {} {}",
        colors::kv("url", &url),
        colors::faint(&format!("({})", Config::source(url_flag, "url")))
    );
    println!(
        "  {}",
        colors::kv("model", cfg.model.as_deref().unwrap_or("(none)"))
    );
    println!(
        "  {}",
        colors::kv(
            "system",
            cfg.system.as_deref().unwrap_or("(built-in default)")
        )
    );
    println!(
        "  {}",
        colors::kv(
            "temperature",
            &cfg.temperature
                .map(|t| t.to_string())
                .unwrap_or_else(|| "(server default)".into())
        )
    );
    println!(
        "  {}",
        colors::kv(
            "max_tokens",
            &cfg.max_tokens
                .map(|t| t.to_string())
                .unwrap_or_else(|| "(server default)".into())
        )
    );
    println!(
        "  {}",
        colors::kv(
            "session",
            cfg.session.as_deref().unwrap_or("(none; interactive defaults to 'ciel')")
        )
    );
    println!();
    println!(
        "{}",
        colors::faint("set with: ciel config set <key> <value>")
    );
    let keys: Vec<String> = KEYS.iter().map(|k| colors::primary(k)).collect();
    println!("  {} {}", colors::faint("keys:"), keys.join(", "));
    println!(
        "  {}",
        colors::faint(
            "env overrides: CIEL_URL, CIEL_MODEL, CIEL_SYSTEM, CIEL_TEMPERATURE, CIEL_MAX_TOKENS, CIEL_SESSION"
        )
    );
}

/// `ciel config set <key> <value>` — validate and persist.
pub fn set(cfg: &mut Config, key: &str, value: &str) -> Result<()> {
    let value = value.trim();
    match key {
        "url" => cfg.url = Some(value.trim_end_matches('/').to_string()),
        "model" => cfg.model = Some(value.to_string()),
        "system" => cfg.system = Some(value.to_string()),
        "temperature" => {
            let t: f32 = value.parse().context("temperature must be a number")?;
            anyhow::ensure!(
                (0.0..=2.0).contains(&t),
                "temperature should be within 0..2"
            );
            cfg.temperature = Some(t);
        }
        "max_tokens" => {
            let n: u32 = value
                .parse()
                .context("max_tokens must be a positive integer")?;
            anyhow::ensure!(n > 0, "max_tokens must be positive");
            cfg.max_tokens = Some(n);
        }
        "session" => cfg.session = Some(value.to_string()),
        other => anyhow::bail!(
            "unknown key '{other}' — expected one of: {}",
            KEYS.join(", ")
        ),
    }
    cfg.save()?;
    Ok(())
}

/// `ciel config unset <key>` — clear one field and persist.
pub fn unset(cfg: &mut Config, key: &str) -> Result<()> {
    match key {
        "url" => cfg.url = None,
        "model" => cfg.model = None,
        "system" => cfg.system = None,
        "temperature" => cfg.temperature = None,
        "max_tokens" => cfg.max_tokens = None,
        "session" => cfg.session = None,
        other => anyhow::bail!("unknown key '{other}'"),
    }
    cfg.save()?;
    Ok(())
}

/// Path of a key's value as stored (for `ciel config get <key>`), if any.
pub fn get(cfg: &Config, key: &str) -> Option<String> {
    match key {
        "url" => cfg.resolve_url(None).into(),
        "model" => cfg.model.clone(),
        "system" => cfg.system.clone(),
        "temperature" => cfg.temperature.map(|t| t.to_string()),
        "max_tokens" => cfg.max_tokens.map(|t| t.to_string()),
        "session" => cfg.session.clone(),
        _ => None,
    }
}

/// Convenience for tests/other modules: is `p` inside the config home?
#[allow(dead_code)]
pub fn config_home() -> PathBuf {
    Path::new(&Config::path())
        .parent()
        .map(|p| p.to_path_buf())
        .unwrap_or_default()
}
