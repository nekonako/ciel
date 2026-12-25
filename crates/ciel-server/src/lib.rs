//! ciel-server library surface (so integration tests can reuse the router).
//!
//! The binary in `src/main.rs` is a thin CLI wrapper around [`api::router`].
pub mod agent;
pub mod api;
pub mod memory;
pub mod openai;
pub mod providers;
pub mod sessions;
pub mod vision;
pub mod voice;
