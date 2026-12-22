//! Lightweight UI-state persistence.
//!
//! Three keys are stored: chats, settings and stats. On web the backend is
//! browser `localStorage`; on native targets it is one JSON file per key
//! under the per-user data directory. Values are serde-JSON encoded.

/// Chat history (Vec<Chat>), sorted client-side by `updated`.
pub const KEY_CHATS: &str = "ciel.chats";
/// SavedSettings { server_url }.
pub const KEY_SETTINGS: &str = "ciel.settings";
/// Stats { total_messages, total_tokens }.
pub const KEY_STATS: &str = "ciel.stats";

#[cfg(target_arch = "wasm32")]
mod platform {
    use web_sys::{window, Storage};

    pub fn load(key: &str) -> Option<String> {
        let win = window()?;
        let store: Storage = win.local_storage().ok()??;
        store.get_item(key).ok()?
    }

    pub fn save(key: &str, value: &str) {
        if let Some(win) = window() {
            if let Ok(Some(store)) = win.local_storage() {
                let _ = store.set_item(key, value);
            }
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod platform {
    use std::path::PathBuf;

    /// Per-user data directory, following each platform's convention.
    fn dir() -> PathBuf {
        #[cfg(target_os = "macos")]
        let base = std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join("Library/Application Support"));
        #[cfg(target_os = "windows")]
        let base = std::env::var_os("APPDATA").map(PathBuf::from);
        #[cfg(all(unix, not(target_os = "macos")))]
        let base = std::env::var_os("HOME")
            .map(|h| PathBuf::from(h).join(".local/share"));
        base.unwrap_or_else(|| PathBuf::from("."))
            .join("ciel")
    }

    pub fn load(key: &str) -> Option<String> {
        std::fs::read_to_string(dir().join(format!("{key}.json"))).ok()
    }

    pub fn save(key: &str, value: &str) {
        let d = dir();
        if std::fs::create_dir_all(&d).is_ok() {
            let _ = std::fs::write(d.join(format!("{key}.json")), value);
        }
    }
}

/// Deserialize a stored JSON value; returns None when absent or corrupt.
pub fn load_json<T: serde::de::DeserializeOwned>(key: &str) -> Option<T> {
    serde_json::from_str(&platform::load(key)?).ok()
}

/// Serialize and store a JSON value; silently ignores failures.
pub fn save_json<T: serde::Serialize>(key: &str, value: &T) {
    if let Ok(s) = serde_json::to_string(value) {
        platform::save(key, &s);
    }
}
