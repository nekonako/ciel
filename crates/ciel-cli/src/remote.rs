//! Remote-provider discovery for the CLI.
//!
//! Reads `[providers.<name>]` from the repo's `ciel.toml` and asks each
//! backend which models it serve — the same list the server merges into
//! `GET /v1/models`. The model picker uses this *before* a server is
//! running (boot flow), where it cannot ask the server itself.
//!
//! Everything here is best-effort: a provider that is down, misconfigured,
//! or missing its API key is skipped with a faint note on stderr, never an
//! error — local models must stay pickable either way.

use std::path::Path;
use std::time::Duration;

use crate::colors;
use crate::picker::RemoteModel;

/// One `[providers.<name>]` table from `ciel.toml`.
#[derive(Debug, Default)]
struct ProviderCfg {
    base_url: String,
    api_key: Option<String>,
    api_key_env: Option<String>,
}

/// Parse the `[providers]` tables out of a parsed `ciel.toml`. Entries
/// without a `base_url` are skipped with a note. Sorted by name so the
/// menu order is stable.
fn parse_providers(doc: &toml::Value) -> Vec<(String, ProviderCfg)> {
    let mut out = Vec::new();
    let Some(providers) = doc.get("providers").and_then(|p| p.as_table()) else {
        return out;
    };
    for (name, p) in providers {
        let Some(base_url) = p.get("base_url").and_then(|v| v.as_str()) else {
            eprintln!(
                "{} provider '{name}' has no base_url — skipped",
                colors::faint("remote:")
            );
            continue;
        };
        out.push((
            name.clone(),
            ProviderCfg {
                base_url: base_url.to_string(),
                api_key: p.get("api_key").and_then(|v| v.as_str()).map(str::to_string),
                api_key_env: p
                    .get("api_key_env")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
            },
        ));
    }
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

/// Resolve a provider's API key: the inline value, else the named env var.
fn resolve_key(p: &ProviderCfg) -> Option<String> {
    p.api_key.clone().or_else(|| {
        p.api_key_env
            .as_deref()
            .and_then(|v| std::env::var(v).ok())
            .filter(|s| !s.is_empty())
    })
}

/// Ask every configured provider for its model list. Ids come back fully
/// qualified (`provider/model-id`) — the shape the server routes by.
pub async fn fetch_all(root: &Path) -> Vec<RemoteModel> {
    let toml_path = root.join("ciel.toml");
    // No config file at all: nothing configured, nothing to say.
    let Ok(text) = std::fs::read_to_string(&toml_path) else {
        return Vec::new();
    };
    let Ok(doc) = text.parse::<toml::Value>() else {
        eprintln!(
            "{} could not parse {} — remote models skipped",
            colors::faint("remote:"),
            toml_path.display()
        );
        return Vec::new();
    };
    let providers = parse_providers(&doc);
    if providers.is_empty() {
        return Vec::new();
    }

    let Ok(client) = reqwest::Client::builder()
        .timeout(Duration::from_secs(3))
        .build()
    else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for (name, cfg) in providers {
        // A provider that names an env var we don't have can't answer
        // anyway — say so instead of sending a keyless request and
        // reporting a confusing 401.
        let key = resolve_key(&cfg);
        if key.is_none() && cfg.api_key_env.is_some() {
            eprintln!(
                "{} provider '{name}': {} is not set — skipped",
                colors::faint("remote:"),
                cfg.api_key_env.as_deref().unwrap_or_default()
            );
            continue;
        }

        let url = format!("{}/models", cfg.base_url.trim_end_matches('/'));
        let mut req = client.get(&url);
        if let Some(key) = key {
            req = req.bearer_auth(key);
        }
        match req.send().await {
            Ok(resp) if resp.status().is_success() => {
                match resp.json::<serde_json::Value>().await {
                    Ok(v) => {
                        for m in v
                            .get("data")
                            .and_then(|d| d.as_array())
                            .into_iter()
                            .flatten()
                        {
                            if let Some(id) = m.get("id").and_then(|v| v.as_str()) {
                                out.push(RemoteModel {
                                    id: format!("{name}/{id}"),
                                });
                            }
                        }
                    }
                    Err(e) => eprintln!(
                        "{} provider '{name}': bad response — skipped ({e})",
                        colors::faint("remote:")
                    ),
                }
            }
            Ok(resp) => eprintln!(
                "{} provider '{name}': HTTP {} — skipped",
                colors::faint("remote:"),
                resp.status()
            ),
            Err(e) => eprintln!(
                "{} provider '{name}': unreachable — skipped ({e})",
                colors::faint("remote:")
            ),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg_of(toml_src: &str, name: &str) -> Option<ProviderCfg> {
        let doc: toml::Value = toml_src.parse().unwrap();
        parse_providers(&doc)
            .into_iter()
            .find(|(n, _)| n == name)
            .map(|(_, p)| p)
    }

    #[test]
    fn parses_provider_tables() {
        let src = r#"
[provider]
default = "studio"

[providers.studio]
base_url = "http://127.0.0.1:8888/v1"
api_key_env = "UNSLOTH_API_KEY"

[providers.other]
base_url = "http://127.0.0.1:9999/v1"
api_key = "inline-key"
"#;
        let doc: toml::Value = src.parse().unwrap();
        let parsed = parse_providers(&doc);
        assert_eq!(parsed.len(), 2);
        // sorted by name
        assert_eq!(parsed[0].0, "other");
        assert_eq!(parsed[1].0, "studio");

        let studio = cfg_of(src, "studio").unwrap();
        assert_eq!(studio.base_url, "http://127.0.0.1:8888/v1");
        assert_eq!(studio.api_key_env.as_deref(), Some("UNSLOTH_API_KEY"));
        assert_eq!(studio.api_key, None);

        let other = cfg_of(src, "other").unwrap();
        assert_eq!(other.api_key.as_deref(), Some("inline-key"));
    }

    #[test]
    fn entries_without_base_url_are_skipped() {
        let src = r#"
[providers.broken]
api_key_env = "NOPE"
"#;
        let doc: toml::Value = src.parse().unwrap();
        assert!(parse_providers(&doc).is_empty());
    }

    #[test]
    fn no_providers_table_is_fine() {
        let doc: toml::Value = "[voice]\nwake_word = \"jarvis\"".parse().unwrap();
        assert!(parse_providers(&doc).is_empty());
    }

    #[test]
    fn resolve_key_prefers_inline_then_env() {
        let p = ProviderCfg {
            base_url: String::new(),
            api_key: Some("inline".into()),
            api_key_env: Some("CIEL_TEST_ABSENT_KEY".into()),
        };
        assert_eq!(resolve_key(&p).as_deref(), Some("inline"));

        // no inline key and the env var is unset -> nothing
        let p = ProviderCfg {
            api_key: None,
            api_key_env: Some("CIEL_TEST_ABSENT_KEY".into()),
            ..p
        };
        assert_eq!(resolve_key(&p), None);
    }
}
