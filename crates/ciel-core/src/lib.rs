//! # ciel-core
//!
//! Local model inference engine for Ciel, built on top of llama.cpp.
//!
//! The engine runs llama.cpp on a **dedicated OS thread** that owns the
//! `LlamaModel` and a persistent `LlamaContext` (its KV cache is reused
//! across turns). All interaction happens over channels:
//!
//! * commands go in via `std::sync::mpsc` (Load / Unload / Generate / Status)
//! * generation events come out via `tokio::sync::mpsc` (`GenEvent` stream)
//!
//! This actor design sidesteps `LlamaContext`\'s lifetime/borrow constraints
//! and makes the engine safely shareable across async tasks and threads —
//! the same API is used by every client (the `ciel-cli` terminal app, and
//! anything else that can reach the server).
//!
//! ```no_run
//! use ciel_core::{engine::{Engine, ModelConfig}, types::{ChatMessage, Role}};
//!
//! # async fn demo() -> ciel_core::error::Result<()> {
//! let mut engine = Engine::spawn()?;
//! engine.load(ModelConfig { path: "model.gguf".into(), ..Default::default() }).await?;
//!
//! let mut rx = engine.generate(
//!     vec![ChatMessage { role: Role::User, content: "Hello!".into() }],
//!     Default::default(),
//! )?;
//! while let Some(ev) = rx.recv().await {
//!     println!("{:?}", ev);
//! }
//! engine.shutdown();
//! # Ok(())
//! # }
//!```
pub mod engine;
pub mod error;
pub mod grammar;
pub mod template;
pub mod types;

pub use engine::{Engine, EngineStatus, ModelConfig};
pub use error::{CielError, Result};
pub use types::{ChatMessage, FinishReason, GenEvent, GenerationParams, GenerationStats, Role};
