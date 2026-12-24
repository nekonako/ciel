//! ciel-voice: local voice assistant pipeline.
//!
//! mic -> VAD -> wake word -> STT -> ciel-core LLM -> TTS -> speaker,
//! plus a daemon mode exposing a WebSocket control/event protocol.

pub mod audio;
pub mod avatar;
pub mod config;
pub mod daemon;
pub mod engine;
pub mod events;
pub mod file_config;
pub mod kws;
pub mod server;
pub mod stt;
pub mod text;
pub mod tts;
