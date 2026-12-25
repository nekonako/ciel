//! Remote OpenAI-compatible providers — e.g. an Unsloth Studio that already
//! holds a model in RAM. Configured via `[provider]` / `[providers.*]` in
//! ciel.toml; chat requests whose `model` resolves to one of them are
//! forwarded there instead of running on the local engine.
//!
//! Routing rules (first match wins):
//!   1. the model string equals a provider's model id as listed by its
//!      `/models` endpoint (so Studio's `unsloth/Qwen4-...` works verbatim)
//!   2. the model string starts with `<provider>/` — the remainder is the
//!      remote model id, trusted as given (reaches models whose listing is
//!      not cached yet)
//!
//! A request that names no model goes to the local engine, except when the
//! local engine is idle and `[provider] default` names a provider with a
//! model — then that provider serves it. Model strings without a `/` are
//! never routed remotely and never touch the network.

use std::collections::HashMap;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use ciel_voice::file_config::{ProviderSection, RemoteProvider};

/// How long a provider's model listing stays cached.
const LIST_TTL: Duration = Duration::from_secs(30);
/// Timeout for fetching a provider's model listing.
const LIST_TIMEOUT: Duration = Duration::from_secs(5);

/// A resolved remote target: which provider serves which model id.
#[derive(Debug, Clone)]
pub struct Resolved {
    pub provider: String,
    pub model_id: String,
    pub base_url: String,
    pub api_key: String,
}

/// Model metadata advertised by a remote provider's `/models` endpoint.
#[derive(Debug, Clone)]
struct RemoteModelMeta {
    id: String,
    /// `Some(false)` when `/models` explicitly declares text-only / no vision;
    /// `Some(true)` when vision is declared; `None` when unknown.
    vision: Option<bool>,
}

/// One configured provider, with a short-lived cache of its model ids.
struct Entry {
    base_url: String,
    api_key: String,
    /// Environment variable the key was read from (for startup warnings).
    key_env: Option<String>,
    /// Model served when the provider is selected without a model id.
    model: Option<String>,
    cache: Mutex<Option<(Instant, Vec<RemoteModelMeta>)>>,
}

/// The provider registry. Empty (and inert) unless ciel.toml configures one.
#[derive(Default)]
pub struct Providers {
    default: Option<String>,
    entries: HashMap<String, Entry>,
    pub http: reqwest::Client,
}

impl Providers {
    /// Build the registry from `[provider]` (routing defaults) and
    /// `[providers.<name>]` (the backends). Keys named by `api_key_env`
    /// that are not set in the environment resolve to an empty key — such
    /// providers answer 401 (main.rs warns at startup).
    pub fn new(
        section: &ProviderSection,
        providers: &HashMap<String, RemoteProvider>,
    ) -> Self {
        let http = reqwest::Client::builder()
            .build()
            .unwrap_or_else(|_| reqwest::Client::new());
        let entries = providers
            .iter()
            .filter(|(_, p)| !p.base_url.trim().is_empty())
            .map(|(name, p)| {
                let key_env = p
                    .api_key_env
                    .as_deref()
                    .map(str::to_string)
                    .filter(|v| !v.is_empty());
                let api_key = p
                    .api_key
                    .clone()
                    .filter(|k| !k.trim().is_empty())
                    .or_else(|| {
                        key_env
                            .as_deref()
                            .and_then(|var| std::env::var(var).ok())
                            .filter(|k| !k.trim().is_empty())
                    })
                    .unwrap_or_default();
                (
                    name.clone(),
                    Entry {
                        base_url: p.base_url.trim_end_matches('/').to_string(),
                        api_key,
                        key_env,
                        model: p.model.clone().filter(|m| !m.trim().is_empty()),
                        cache: Mutex::new(None),
                    },
                )
            })
            .collect();
        Self {
            default: section.default.clone().filter(|s| !s.trim().is_empty()),
            entries,
            http,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Configured provider names, sorted (for the startup log line).
    pub fn names(&self) -> Vec<String> {
        let mut out: Vec<String> = self.entries.keys().cloned().collect();
        out.sort();
        out
    }

    /// `(provider, env-var)` pairs whose `api_key_env` is unset — main.rs
    /// warns about these at startup instead of letting requests fail with a
    /// bare 401.
    pub fn missing_keys(&self) -> Vec<(String, String)> {
        let mut out: Vec<(String, String)> = self
            .entries
            .iter()
            .filter(|(_, e)| {
                e.api_key.is_empty()
                    && e.key_env
                        .as_deref()
                        .is_some_and(|var| std::env::var(var).is_err())
            })
            .map(|(name, e)| (name.clone(), e.key_env.clone().unwrap_or_default()))
            .collect();
        out.sort();
        out
    }

    /// Resolve an explicit model string against the registry (rules 1+2
    /// above). `None` when no provider claims it — the caller then uses the
    /// local engine.
    pub async fn resolve(&self, model: &str) -> Option<Resolved> {
        // Remote ids always contain a '/'; local model names never do, so
        // this gate keeps plain local chats free of any network round-trip.
        if self.entries.is_empty() || !model.contains('/') {
            return None;
        }
        // Rule 1: exact match against a provider's live listing (deterministic
        // provider order so two providers listing the same id resolve alike).
        let mut names: Vec<&String> = self.entries.keys().collect();
        names.sort();
        for name in names {
            let entry = &self.entries[name];
            if self.ids(entry).await.iter().any(|id| id == model) {
                return Some(self.mk(name, entry, model.to_string()));
            }
        }
        // Rule 2: `<provider>/<model-id>` — the provider must be configured;
        // the id itself is trusted (it may simply not be listed yet).
        if let Some((provider, rest)) = model.split_once('/') {
            if !rest.is_empty() {
                if let Some(entry) = self.entries.get(provider) {
                    return Some(self.mk(provider, entry, rest.to_string()));
                }
            }
        }
        None
    }

    /// The model served by `[provider] default` — used when a request names
    /// no model and the local engine is idle.
    pub async fn resolve_default(&self) -> Option<Resolved> {
        let name = self.default.as_deref()?;
        let entry = self.entries.get(name)?;
        let model_id = match &entry.model {
            Some(m) => m.clone(),
            None => self.ids(entry).await.first().cloned()?,
        };
        Some(self.mk(name, entry, model_id))
    }

    /// `(provider, model_id)` for every listed model — merged into
    /// `GET /v1/models` so clients can discover remote models.
    pub async fn list(&self) -> Vec<(String, String)> {
        let mut names: Vec<&String> = self.entries.keys().collect();
        names.sort();
        let mut out = Vec::new();
        for name in names {
            for m in self.models(&self.entries[name]).await {
                out.push((name.clone(), m.id));
            }
        }
        out
    }

    /// Best-effort capability check from the provider's `/models` metadata.
    /// Returns `Some(false)` only when the provider explicitly advertised that
    /// the model lacks vision; `None` means unknown (let the provider decide).
    pub async fn vision_support(&self, resolved: &Resolved) -> Option<bool> {
        let entry = self.entries.get(&resolved.provider)?;
        self.models(entry)
            .await
            .into_iter()
            .find(|m| m.id == resolved.model_id)
            .and_then(|m| m.vision)
    }

    async fn ids(&self, entry: &Entry) -> Vec<String> {
        self.models(entry).await.into_iter().map(|m| m.id).collect()
    }

    /// Cached model metadata of one provider (30 s TTL; a failed refresh falls
    /// back to the stale cache, then to empty — a listing being unreachable
    /// must never fail a chat request).
    async fn models(&self, entry: &Entry) -> Vec<RemoteModelMeta> {
        {
            let cache = entry.cache.lock().expect("provider cache poisoned");
            if let Some((at, models)) = cache.as_ref() {
                if at.elapsed() < LIST_TTL {
                    return models.clone();
                }
            }
        }
        let url = format!("{}/models", entry.base_url);
        let models = match self
            .http
            .get(url)
            .bearer_auth(&entry.api_key)
            .timeout(LIST_TIMEOUT)
            .send()
            .await
        {
            Ok(resp) if resp.status().is_success() => {
                let v: serde_json::Value = resp.json().await.unwrap_or_default();
                v.get("data")
                    .and_then(|d| d.as_array())
                    .map(|arr| {
                        arr.iter()
                            .filter_map(|m| {
                                let id = m.get("id").and_then(|id| id.as_str())?.to_string();
                                Some(RemoteModelMeta {
                                    id,
                                    vision: parse_model_vision(m),
                                })
                            })
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default()
            }
            _ => {
                let cache = entry.cache.lock().expect("provider cache poisoned");
                return cache.as_ref().map(|(_, models)| models.clone()).unwrap_or_default();
            }
        };
        *entry.cache.lock().expect("provider cache poisoned") =
            Some((Instant::now(), models.clone()));
        models
    }

    fn mk(&self, provider: &str, entry: &Entry, model_id: String) -> Resolved {
        Resolved {
            provider: provider.to_string(),
            model_id,
            base_url: entry.base_url.clone(),
            api_key: entry.api_key.clone(),
        }
    }
}

/// Inspect optional capability/modality fields from `/models` entries.
/// Returns `None` when no recognized vision metadata is present.
fn parse_model_vision(m: &serde_json::Value) -> Option<bool> {
    if let Some(b) = m.pointer("/capabilities/vision").and_then(serde_json::Value::as_bool) {
        return Some(b);
    }
    if let Some(b) = m.get("vision").and_then(serde_json::Value::as_bool) {
        return Some(b);
    }
    for key in ["/capabilities/input_modalities", "/input_modalities", "/modalities"] {
        if let Some(arr) = m.pointer(key).and_then(serde_json::Value::as_array) {
            let has_img = arr
                .iter()
                .filter_map(serde_json::Value::as_str)
                .any(|s| s.eq_ignore_ascii_case("image") || s.eq_ignore_ascii_case("vision"));
            return Some(has_img);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `[providers]` map for the unit tests.
    fn providers() -> HashMap<String, RemoteProvider> {
        let mut map = HashMap::new();
        map.insert(
            "studio".to_string(),
            RemoteProvider {
                // Unroutable on purpose: rule 2 must not need the network.
                base_url: "http://127.0.0.1:1/v1".to_string(),
                api_key: Some("k".into()),
                api_key_env: None,
                model: Some("unsloth/Qwen4-35B-A3B-GGUF".into()),
            },
        );
        map
    }

    fn section() -> ProviderSection {
        ProviderSection {
            default: Some("studio".into()),
        }
    }

    #[tokio::test]
    async fn empty_registry_resolves_nothing() {
        let p = Providers::default();
        assert!(p.is_empty());
        assert!(p.resolve("studio/x").await.is_none());
        assert!(p.resolve_default().await.is_none());
        assert!(p.list().await.is_empty());
    }

    #[tokio::test]
    async fn provider_prefix_routes_with_rest_as_model_id() {
        let p = Providers::new(&section(), &providers());
        let r = p
            .resolve("studio/unsloth/Qwen4-35B-A3B-GGUF")
            .await
            .expect("prefix must route");
        assert_eq!(r.provider, "studio");
        assert_eq!(r.model_id, "unsloth/Qwen4-35B-A3B-GGUF");
    }

    #[tokio::test]
    async fn local_names_are_never_routed() {
        let p = Providers::new(&section(), &providers());
        // No '/' in the name: no provider claims it, no listing fetch.
        assert!(p.resolve("SmolLM2-135M-Instruct-IQ4_XS").await.is_none());
    }

    #[tokio::test]
    async fn unknown_provider_prefix_falls_through() {
        let p = Providers::new(&section(), &providers());
        assert!(p.resolve("ollama/llama3").await.is_none());
    }

    #[tokio::test]
    async fn default_resolves_to_the_configured_model() {
        let p = Providers::new(&section(), &providers());
        let r = p.resolve_default().await.expect("default must resolve");
        assert_eq!(r.provider, "studio");
        assert_eq!(r.model_id, "unsloth/Qwen4-35B-A3B-GGUF");
    }

    #[test]
    fn missing_keys_reports_unset_env_vars() {
        let mut map = providers();
        map.insert(
            "other".to_string(),
            RemoteProvider {
                base_url: "http://127.0.0.1:1/v1".to_string(),
                api_key: None,
                api_key_env: Some("CIEL_TEST_DEFINITELY_UNSET_KEY".into()),
                model: None,
            },
        );
        let p = Providers::new(&section(), &map);
        let missing = p.missing_keys();
        assert_eq!(missing, vec![("other".to_string(), "CIEL_TEST_DEFINITELY_UNSET_KEY".to_string())]);
    }
}
