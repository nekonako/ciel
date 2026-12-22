use serde::{Deserialize, Serialize};

/// Chat message role (OpenAI-compatible).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
        }
    }

    pub fn parse(s: &str) -> Option<Role> {
        match s.to_ascii_lowercase().as_str() {
            "system" => Some(Role::System),
            "user" => Some(Role::User),
            "assistant" => Some(Role::Assistant),
            _ => None,
        }
    }
}

/// A single chat message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
}

/// Sampling / generation parameters (superset of the OpenAI fields).
#[derive(Debug, Clone)]
pub struct GenerationParams {
    /// `<= 0.0` switches to greedy decoding.
    pub temperature: f32,
    /// `<= 0` disables top-k.
    pub top_k: i32,
    /// `>= 1.0` disables nucleus sampling.
    pub top_p: f32,
    /// RNG seed for `dist` sampling.
    pub seed: u32,
    pub max_tokens: usize,
    /// Generation stops when the accumulated text ends with any of these.
    pub stop: Vec<String>,
    /// When false, the prompt is fed to the model verbatim (no chat template).
    /// Used by the legacy `/v1/completions` endpoint.
    pub use_template: bool,
}

impl Default for GenerationParams {
    fn default() -> Self {
        Self {
            temperature: 0.7,
            top_k: 40,
            top_p: 0.95,
            seed: 0,
            max_tokens: 512,
            stop: Vec::new(),
            use_template: true,
        }
    }
}

/// Why generation stopped.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// A stop sequence was hit.
    Stop,
    /// `max_tokens` (or the context window) was reached.
    Length,
    /// The model emitted its end-of-generation token.
    Eos,
}

/// Statistics for a finished generation.
#[derive(Debug, Clone)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub elapsed_ms: u64,
    pub tokens_per_second: f32,
}

/// Events emitted by the engine while generating.
#[derive(Debug, Clone)]
pub enum GenEvent {
    /// A decoded text piece (token).
    Token { piece: String },
    /// Generation finished normally.
    Done {
        stats: GenerationStats,
        finish_reason: FinishReason,
    },
    /// Generation failed; the stream ends here.
    Error { message: String },
}
