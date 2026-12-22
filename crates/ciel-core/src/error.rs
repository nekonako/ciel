use thiserror::Error;

#[derive(Debug, Error)]
pub enum CielError {
    /// An error coming from llama.cpp itself (message already stringified).
    #[error("llama.cpp error: {0}")]
    Llama(String),

    /// The llama.cpp backend failed to initialize.
    #[error("llama.cpp backend could not be initialized")]
    Backend,

    /// No model is currently loaded into the engine.
    #[error("no model loaded")]
    ModelNotLoaded,

    /// The engine thread died or stopped accepting commands.
    #[error("engine thread unavailable")]
    EngineGone,

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, CielError>;
