//! Cross-session persistent memory: short facts and preferences that
//! survive into *new* conversations.
//!
//! Session transcripts (see [`crate::sessions`]) keep one conversation
//! alive across restarts; the memory store is different — it is a small
//! curated list of durable facts ("the user prefers English replies",
//! "this project uses PostgreSQL") that gets injected into the system
//! prompt of every future session and is editable through the `recall`,
//! `remember` and `forget` agent tools plus the `/api/memory` REST
//! surface. Entries live in one JSON file (`memory.json`) next to the
//! session files, rewritten atomically on every change.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

/// Hard ceiling on stored entries; the oldest one is dropped when full so
/// the injected prompt section can never grow without bound.
const MEMORY_MAX_ENTRIES: usize = 500;

/// One stored fact. `id` is short and stable (`m1`, `m2`, …) so the model
/// can cite it back to the user when asking for a deletion.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MemoryEntry {
    pub id: String,
    pub content: String,
    /// Unix seconds when the fact was stored.
    pub created: u64,
}

#[derive(Serialize, Deserialize)]
struct MemoryFile {
    entries: Vec<MemoryEntry>,
}

fn now_unix() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// The shared memory store. Cheap to clone (Arc inside).
#[derive(Default, Clone)]
pub struct MemoryStore {
    inner: Arc<Mutex<Inner>>,
}

struct Inner {
    /// `Some` when persisted; every mutation is mirrored to this file.
    path: Option<PathBuf>,
    entries: Vec<MemoryEntry>,
    next_id: u64,
}

impl Default for Inner {
    fn default() -> Self {
        Self { path: None, entries: Vec::new(), next_id: 1 }
    }
}

impl MemoryStore {
    /// A store with no disk backing (tests, `--no-session-store` setups).
    pub fn memory_only() -> Self {
        Self { inner: Arc::new(Mutex::new(Inner { path: None, entries: vec![], next_id: 1 })) }
    }

    /// Load (or start) the memory in `dir/memory.json`. A missing file is
    /// an empty memory, not an error; a corrupt file is reported so the
    /// caller can decide whether to fall back to memory-only.
    pub fn persisted(dir: impl Into<PathBuf>) -> Result<Self, String> {
        let dir = dir.into();
        std::fs::create_dir_all(&dir)
            .map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
        let path = dir.join("memory.json");
        let entries = match std::fs::read_to_string(&path) {
            Ok(raw) if raw.trim().is_empty() => vec![],
            Ok(raw) => serde_json::from_str::<MemoryFile>(&raw)
                .map(|f| f.entries)
                .map_err(|e| format!("{} is corrupt: {e}", path.display()))?,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => vec![],
            Err(e) => return Err(format!("cannot read {}: {e}", path.display())),
        };
        let next_id = entries
            .iter()
            .filter_map(|e| e.id.strip_prefix('m')?.parse::<u64>().ok())
            .max()
            .map(|m| m + 1)
            .unwrap_or(1);
        Ok(Self { inner: Arc::new(Mutex::new(Inner { path: Some(path), entries, next_id })) })
    }

    /// Store a new fact. Trims, rejects empties and exact duplicates, and
    /// enforces the entry ceiling by evicting the oldest entry.
    pub fn remember(&self, content: &str) -> Result<MemoryEntry, String> {
        let content = content.trim();
        if content.is_empty() {
            return Err("empty memory entry".to_string());
        }
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = inner.entries.iter().find(|e| e.content == content) {
            return Err(format!("already remembered as [{}]", existing.id));
        }
        while inner.entries.len() >= MEMORY_MAX_ENTRIES {
            inner.entries.remove(0);
        }
        let entry = MemoryEntry {
            id: format!("m{}", inner.next_id),
            content: content.to_string(),
            created: now_unix(),
        };
        inner.next_id += 1;
        inner.entries.push(entry.clone());
        Self::save(&inner)?;
        Ok(entry)
    }

    /// All entries, oldest first.
    pub fn recall(&self) -> Vec<MemoryEntry> {
        let inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        inner.entries.clone()
    }

    /// Delete one entry by id.
    pub fn forget(&self, id: &str) -> Result<(), String> {
        let id = id.trim();
        let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        match inner.entries.iter().position(|e| e.id == id) {
            Some(pos) => {
                inner.entries.remove(pos);
                Self::save(&inner)?;
                Ok(())
            }
            None => Err(format!("no memory entry with id '{id}'")),
        }
    }

    /// The system-prompt section listing every stored fact, or an empty
    /// string when the memory is empty (nothing to inject).
    pub fn prompt_section(&self) -> String {
        let entries = self.recall();
        if entries.is_empty() {
            return String::new();
        }
        let mut out = String::from(
            "\n\n## Persistent memory\n\
Facts the user (or you, in an earlier session) stored on purpose. They apply \
 to every session; trust them over assumptions, but a fact may be stale — if \
 it conflicts with what the user says now, the user wins, and you should \
 offer to update it with remember/forget.\n",
        );
        for e in &entries {
            out.push_str(&format!("- [{}] {}\n", e.id, e.content));
        }
        out.push_str(
            "Use recall to list them, remember to store a new durable fact, and \
 forget to remove one. Keep entries short, self-contained, and never store \
 secrets.\n",
        );
        out
    }

    /// Write the store atomically: temp file first, then rename, so a crash
    /// mid-write can never leave a half-written memory behind. No-op for
    /// memory-only stores.
    fn save(inner: &Inner) -> Result<(), String> {
        let Some(path) = &inner.path else { return Ok(()) };
        let raw = serde_json::to_string_pretty(&MemoryFile { entries: inner.entries.clone() })
            .map_err(|e| e.to_string())?;
        let tmp = path.with_extension("json.tmp");
        std::fs::write(&tmp, raw).map_err(|e| format!("cannot write {}: {e}", tmp.display()))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("cannot replace {}: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unique_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir()
            .join("ciel-memory-tests")
            .join(format!("{}-{}", name, std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn memory_only_crud() {
        let store = MemoryStore::memory_only();
        assert_eq!(store.prompt_section(), "");

        let e = store.remember("prefers English replies").unwrap();
        assert_eq!(e.id, "m1");
        assert_eq!(store.recall().len(), 1);

        // Exact duplicates are rejected with the existing id.
        let dup = store.remember("  prefers English replies  ");
        assert!(dup.unwrap_err().contains("m1"));
        assert!(store.remember("   ").is_err());

        store.remember("project uses PostgreSQL").unwrap();
        assert_eq!(store.recall()[1].id, "m2");

        store.forget("m1").unwrap();
        assert_eq!(store.recall().len(), 1);
        assert!(store.forget("m1").is_err());
    }

    #[test]
    fn persisted_store_round_trips() {
        let dir = unique_dir("roundtrip");
        {
            let store = MemoryStore::persisted(&dir).unwrap();
            store.remember("fact one").unwrap();
            store.remember("fact two").unwrap();
            store.forget("m1").unwrap();
        }
        // A fresh store over the same directory sees exactly what was saved.
        let store = MemoryStore::persisted(&dir).unwrap();
        let entries = store.recall();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].id, "m2"); // ids keep counting up, never reused
        assert_eq!(entries[0].content, "fact two");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn persisted_store_survives_a_corrupt_file() {
        let dir = unique_dir("corrupt");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("memory.json"), "not json{{{").unwrap();
        assert!(MemoryStore::persisted(&dir).is_err());
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn prompt_section_lists_entries() {
        let store = MemoryStore::memory_only();
        store.remember("likes terse answers").unwrap();
        let section = store.prompt_section();
        assert!(section.contains("Persistent memory"));
        assert!(section.contains("[m1] likes terse answers"));
    }
}
