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

    /// The loaded model does not support the requested capability (e.g. vision).
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// Caller-supplied input could not be processed (e.g. corrupt image).
    #[error("invalid input: {0}")]
    InvalidInput(String),

    /// The engine thread died or stopped accepting commands.
    #[error("engine thread unavailable")]
    EngineGone,

    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, CielError>;
