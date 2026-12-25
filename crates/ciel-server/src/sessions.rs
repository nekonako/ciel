//! Conversation sessions shared across clients, persisted to disk.
//!
//! A session is a named conversation history (system prompt + message turns)
//! that any client can read/write through `POST /v1/chat/completions` with the
//! `session` field set, or through the `/api/sessions` REST surface. This is
//! what lets the voice daemon, the terminal CLI and the avatar page share one
//! assistant memory instead of fragmenting into isolated conversations.
//!
//! When the store has a persistence directory (see
//! [`SessionStore::persisted`]), every session is one JSON file inside it and
//! is rewritten on each change, so a server restart resumes exactly where it
//! stopped: `ciel chat --session <id>` picks the history back up. History is
//! still trimmed to a token budget (rough chars/4 estimate) so a long-running
//! conversation can never overflow the model context.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::openai::{ChatMessageReq, MessageContent};

/// One stored conversation. `system` is the most recently sent system prompt
/// (last channel wins); `messages` are plain user/assistant turns.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Session {
    #[serde(skip_serializing_if = "Option::is_none", default)]
    pub system: Option<String>,
    #[serde(default)]
    pub messages: Vec<ChatMessageReq>,
    /// Unix seconds of the last change; 0 when unknown. Used to order the
    /// `ciel sessions` listing by most recent activity.
    #[serde(default)]
    pub updated: u64,
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Map a session id to a safe file name: only `[A-Za-z0-9_-]` survive, so a
/// crafted id can never escape the sessions directory or collide with paths.
fn sanitize_id(id: &str) -> String {
    let cleaned: String = id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "session".to_string()
    } else {
        cleaned
    }
}

/// A completed exchange waiting to be recorded: the chat handlers move one of
/// these into the generation path and call [`SessionTurn::record`] when the
/// answer is finished.
#[derive(Clone)]
pub struct SessionTurn {
    pub store: SessionStore,
    pub id: String,
    pub user: String,
    pub budget: usize,
}

impl SessionTurn {
    /// Append the finished exchange to the shared session.
    pub fn record(&self, assistant: &str) {
        if !assistant.trim().is_empty() {
            self.store
                .append_turn(&self.id, &self.user, assistant, self.budget);
        }
    }
}

/// Rough token estimate: 1 token per ~4 text chars (+ ~512 per image).
fn est_total(messages: &[ChatMessageReq]) -> usize {
    messages.iter().map(|m| m.content.est_tokens()).sum()
}

/// The shared session registry. Cheap to clone (Arc inside); the REST
/// handlers and the chat endpoint share one instance via `ApiState`.
///
/// With no persistence directory the store is purely in-memory (tests and
/// `--no-persist` style setups); with one, every mutation is mirrored to a
/// JSON file and the directory is loaded back at startup.
pub struct SessionStore {
    inner: Arc<Mutex<HashMap<String, Session>>>,
    dir: Option<PathBuf>,
}

impl Clone for SessionStore {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
            dir: self.dir.clone(),
        }
    }
}

impl Default for SessionStore {
    fn default() -> Self {
        Self {
            inner: Arc::new(Mutex::new(HashMap::new())),
            dir: None,
        }
    }
}

impl SessionStore {
    /// In-memory store (no disk persistence).
    #[allow(clippy::new_without_default)]
    pub fn new() -> Self {
        Self::default()
    }

    /// Store backed by `dir`: loads every `*.json` session file found there
    /// and persists each mutation back to disk. Missing/broken files are
    /// skipped with a warning rather than killing startup.
    pub fn persisted(dir: PathBuf) -> std::io::Result<Self> {
        std::fs::create_dir_all(&dir)?;
        let mut map = HashMap::new();
        let entries = std::fs::read_dir(&dir)?;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let bytes = match std::fs::read(&path) {
                Ok(b) => b,
                Err(e) => {
                    eprintln!("[ciel] warning: cannot read session file {}: {e}", path.display());
                    continue;
                }
            };
            let session: Session = match serde_json::from_slice(&bytes) {
                Ok(s) => s,
                Err(e) => {
                    eprintln!("[ciel] warning: skipping malformed session file {}: {e}", path.display());
                    continue;
                }
            };
            // The file name stem is the sanitized id; prefer the id stored
            // inside when present so odd stems still round-trip.
            let id = path
                .file_stem()
                .map(|s| s.to_string_lossy().to_string())
                .unwrap_or_else(|| "session".to_string());
            map.insert(id, session);
        }
        Ok(Self {
            inner: Arc::new(Mutex::new(map)),
            dir: Some(dir),
        })
    }

    /// File name for a session id inside the persistence directory.
    fn file_for(&self, id: &str) -> Option<PathBuf> {
        let dir = self.dir.as_ref()?;
        Some(dir.join(format!("{}.json", sanitize_id(id))))
    }

    /// Write one session to disk (caller holds the map lock). Failures are
    /// reported once and never crash the server — the in-memory copy stays
    /// authoritative for the rest of the run.
    fn save_locked(&self, map: &HashMap<String, Session>, id: &str) {
        let Some(path) = self.file_for(id) else { return };
        let Some(session) = map.get(id) else { return };
        let Ok(bytes) = serde_json::to_vec_pretty(session) else { return };
        let tmp = path.with_extension("json.tmp");
        // Write-then-rename keeps the file whole even if we die mid-write.
        if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, &path).is_ok() {
            return;
        }
        eprintln!("[ciel] warning: cannot persist session '{id}' to {}", path.display());
    }

    fn remove_file(&self, id: &str) {
        if let Some(path) = self.file_for(id) {
            let _ = std::fs::remove_file(path);
        }
    }

    /// Conversation history for `id`, trimmed so it fits `budget` tokens.
    /// Returns an empty history for unknown ids (they are created lazily).
    pub fn history(&self, id: &str, budget: usize) -> Vec<ChatMessageReq> {
        let map = self.inner.lock().unwrap();
        match map.get(id) {
            Some(s) => trim(s.messages.clone(), budget),
            None => Vec::new(),
        }
    }

    /// Set (or clear, when `None`) the session's system prompt. Only touches
    /// disk when the value actually changes.
    pub fn set_system(&self, id: &str, system: Option<String>) {
        let mut map = self.inner.lock().unwrap();
        let s = map.entry(id.to_string()).or_default();
        if s.system == system {
            return;
        }
        s.system = system;
        s.updated = now_unix();
        self.save_locked(&map, id);
    }

    /// Append one user+assistant exchange, trimming oldest turns to budget.
    pub fn append_turn(&self, id: &str, user: &str, assistant: &str, budget: usize) {
        let mut map = self.inner.lock().unwrap();
        let s = map.entry(id.to_string()).or_default();
        s.messages.push(ChatMessageReq {
            role: "user".into(),
            content: MessageContent::Text(user.to_string()),
        });
        s.messages.push(ChatMessageReq {
            role: "assistant".into(),
            content: MessageContent::Text(assistant.to_string()),
        });
        s.messages = trim(std::mem::take(&mut s.messages), budget);
        s.updated = now_unix();
        self.save_locked(&map, id);
    }

    /// Drop every stored turn but keep the system prompt. `true` when the
    /// session existed.
    pub fn clear(&self, id: &str) -> bool {
        let mut map = self.inner.lock().unwrap();
        match map.get_mut(id) {
            Some(s) => {
                s.messages.clear();
                s.updated = now_unix();
                let id = id.to_string();
                self.save_locked(&map, &id);
                true
            }
            None => false,
        }
    }

    /// Remove a session entirely (memory + disk). `true` when it existed.
    pub fn delete(&self, id: &str) -> bool {
        let existed = self.inner.lock().unwrap().remove(id).is_some();
        if existed {
            self.remove_file(id);
        }
        existed
    }

    /// (id, turn count, last-updated unix seconds) for every stored session,
    /// most recently updated first.
    pub fn list(&self) -> Vec<(String, usize, u64)> {
        let map = self.inner.lock().unwrap();
        let mut out: Vec<(String, usize, u64)> = map
            .iter()
            .map(|(k, v)| (k.clone(), v.messages.len() / 2, v.updated))
            .collect();
        out.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
        out
    }

    /// Full snapshot of one session (for `GET /api/sessions/{id}`).
    pub fn get(&self, id: &str) -> Option<Session> {
        self.inner.lock().unwrap().get(id).cloned()
    }
}

/// Keep the newest turns that fit `budget` tokens; always drop from the front.
fn trim(mut messages: Vec<ChatMessageReq>, budget: usize) -> Vec<ChatMessageReq> {
    while messages.len() > 2 && est_total(&messages) > budget {
        messages.drain(..2);
    }
    messages
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    /// Unique temp directory per test (parallel-safe).
    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "ciel-sessions-test-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn unknown_session_has_empty_history() {
        let s = SessionStore::default();
        assert!(s.history("nope", 1000).is_empty());
        assert_eq!(s.list(), vec![]);
    }

    #[test]
    fn append_and_read_back() {
        let s = SessionStore::default();
        s.append_turn("main", "hi", "hello", 10_000);
        s.append_turn("main", "how are you", "fine", 10_000);
        let h = s.history("main", 10_000);
        assert_eq!(h.len(), 4);
        assert_eq!(h[0].role, "user");
        assert_eq!(h[1].content.as_text(), "hello");
        assert_eq!(h[3].content.as_text(), "fine");
        let l = s.list();
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].0, "main");
        assert_eq!(l[0].1, 2);
    }

    #[test]
    fn persisted_store_survives_a_restart() {
        let dir = temp_dir("restart");
        {
            let s = SessionStore::persisted(dir.clone()).unwrap();
            s.set_system("ciel", Some("be brief".into()));
            s.append_turn("ciel", "hi", "hello", 10_000);
        }
        // A fresh store over the same directory sees the old conversation.
        let s = SessionStore::persisted(dir.clone()).unwrap();
        let h = s.history("ciel", 10_000);
        assert_eq!(h.len(), 2);
        assert_eq!(h[1].content.as_text(), "hello");
        assert_eq!(s.get("ciel").unwrap().system.as_deref(), Some("be brief"));
        assert_eq!(s.list().len(), 1);
        // Deletes reach the disk too, so the file does not come back.
        assert!(s.delete("ciel"));
        drop(s);
        let s2 = SessionStore::persisted(dir.clone()).unwrap();
        assert!(s2.history("ciel", 10_000).is_empty());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn persisted_store_sanitizes_ids() {
        let dir = temp_dir("sanitize");
        let s = SessionStore::persisted(dir.clone()).unwrap();
        s.append_turn("../evil", "hi", "hello", 10_000);
        // The file landed inside the directory under a safe name: every
        // non `[A-Za-z0-9_-]` character (dots and slashes included) became
        // an underscore, so `../evil` cannot escape the directory.
        assert!(dir.join("___evil.json").exists());
        assert!(!Path::new("../evil.json").exists());
        let s2 = SessionStore::persisted(dir.clone()).unwrap();
        // Reloaded sessions are keyed by the sanitized file stem.
        assert_eq!(s2.history("___evil", 10_000).len(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn persisted_store_skips_broken_files() {
        let dir = temp_dir("broken");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("junk.json"), b"not json").unwrap();
        std::fs::write(dir.join("notes.txt"), b"ignored").unwrap();
        let s = SessionStore::persisted(dir.clone()).unwrap();
        assert!(s.list().is_empty());
        s.append_turn("ok", "hi", "hey", 10_000);
        assert_eq!(s.history("ok", 10_000).len(), 2);
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn system_prompt_is_kept_separately() {
        let s = SessionStore::default();
        s.set_system("main", Some("be brief".into()));
        s.append_turn("main", "hi", "hey", 10_000);
        s.set_system("main", None);
        s.append_turn("main", "again", "again", 10_000);
        let snap = s.get("main").unwrap();
        assert_eq!(snap.system.as_deref(), None);
        assert_eq!(snap.messages.len(), 4);
    }

    #[test]
    fn trimming_drops_oldest_turns() {
        let s = SessionStore::default();
        // budget ~3 tokens: each message below is >= 1 token.
        for i in 0..10 {
            s.append_turn("main", &format!("u{i}"), &format!("a{i}"), 3);
        }
        let h = s.history("main", 3);
        assert!(h.len() <= 4);
        // The newest exchange always survives.
        assert_eq!(h.last().unwrap().content.as_text(), "a9");
    }

    #[test]
    fn clear_keeps_session_but_drops_turns() {
        let s = SessionStore::default();
        s.set_system("main", Some("sys".into()));
        s.append_turn("main", "hi", "hello", 10_000);
        assert!(s.clear("main"));
        assert!(s.history("main", 10_000).is_empty());
        assert!(s.get("main").unwrap().system.is_some());
        assert!(!s.clear("ghost"));
        assert!(s.delete("main"));
        assert!(!s.delete("main"));
    }
}
