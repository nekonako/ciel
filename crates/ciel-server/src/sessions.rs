//! In-memory conversation sessions shared across clients.
//!
//! A session is a named conversation history (system prompt + message turns)
//! that any client can read/write through `POST /v1/chat/completions` with the
//! `session` field set, or through the `/api/sessions` REST surface. This is
//! what lets the voice daemon, the terminal CLI and the avatar page share one
//! assistant memory instead of fragmenting into isolated conversations.
//!
//! Sessions live in memory only: restarting the server starts fresh. History
//! is trimmed to a token budget (rough chars/4 estimate) so a long-running
//! conversation can never overflow the model context.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use serde::Serialize;

use crate::openai::ChatMessageReq;

/// One stored conversation. `system` is the most recently sent system prompt
/// (last channel wins); `messages` are plain user/assistant turns.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Session {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    pub messages: Vec<ChatMessageReq>,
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

/// Rough token estimate: 1 token per ~4 characters (good enough for a budget).
fn est_tokens(s: &str) -> usize {
    s.len().div_ceil(4)
}

fn est_total(messages: &[ChatMessageReq]) -> usize {
    messages.iter().map(|m| est_tokens(&m.content)).sum()
}

/// The shared session registry. Cheap to clone (Arc inside); the REST
/// handlers and the chat endpoint share one instance via `ApiState`.
#[derive(Clone, Default)]
pub struct SessionStore(Arc<Mutex<HashMap<String, Session>>>);

impl SessionStore {
    /// Conversation history for `id`, trimmed so it fits `budget` tokens.
    /// Returns an empty history for unknown ids (they are created lazily).
    pub fn history(&self, id: &str, budget: usize) -> Vec<ChatMessageReq> {
        let map = self.0.lock().unwrap();
        match map.get(id) {
            Some(s) => trim(s.messages.clone(), budget),
            None => Vec::new(),
        }
    }

    /// Set (or clear, when `None`) the session's system prompt.
    pub fn set_system(&self, id: &str, system: Option<String>) {
        let mut map = self.0.lock().unwrap();
        map.entry(id.to_string()).or_default().system = system;
    }

    /// Append one user+assistant exchange, trimming oldest turns to budget.
    pub fn append_turn(&self, id: &str, user: &str, assistant: &str, budget: usize) {
        let mut map = self.0.lock().unwrap();
        let s = map.entry(id.to_string()).or_default();
        s.messages.push(ChatMessageReq {
            role: "user".into(),
            content: user.to_string(),
        });
        s.messages.push(ChatMessageReq {
            role: "assistant".into(),
            content: assistant.to_string(),
        });
        s.messages = trim(std::mem::take(&mut s.messages), budget);
    }

    /// Drop every stored turn but keep the system prompt. `true` when the
    /// session existed.
    pub fn clear(&self, id: &str) -> bool {
        let mut map = self.0.lock().unwrap();
        match map.get_mut(id) {
            Some(s) => {
                s.messages.clear();
                true
            }
            None => false,
        }
    }

    /// Remove a session entirely. `true` when it existed.
    pub fn delete(&self, id: &str) -> bool {
        self.0.lock().unwrap().remove(id).is_some()
    }

    /// (id, turn count) for every stored session, sorted by id.
    pub fn list(&self) -> Vec<(String, usize)> {
        let map = self.0.lock().unwrap();
        let mut out: Vec<(String, usize)> = map
            .iter()
            .map(|(k, v)| (k.clone(), v.messages.len() / 2))
            .collect();
        out.sort();
        out
    }

    /// Full snapshot of one session (for `GET /api/sessions/{id}`).
    pub fn get(&self, id: &str) -> Option<Session> {
        self.0.lock().unwrap().get(id).cloned()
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
        assert_eq!(h[1].content, "hello");
        assert_eq!(h[3].content, "fine");
        assert_eq!(s.list(), vec![("main".to_string(), 2)]);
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
        assert_eq!(h.last().unwrap().content, "a9");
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
