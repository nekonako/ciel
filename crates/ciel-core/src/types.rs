use serde::{Deserialize, Serialize};

/// Chat message role (OpenAI-compatible).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    /// Tool result message (OpenAI `role: "tool"`). Rendered verbatim by the
    /// model's chat template; templates that do not know the role fall back
    /// to the hand-rolled templates in [`crate::template`].
    Tool,
}

impl Role {
    pub fn as_str(&self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }

    pub fn parse(s: &str) -> Option<Role> {
        match s.to_ascii_lowercase().as_str() {
            "system" => Some(Role::System),
            "user" => Some(Role::User),
            "assistant" => Some(Role::Assistant),
            "tool" => Some(Role::Tool),
            _ => None,
        }
    }
}

/// A single chat message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: String,
    /// Optional raw image bytes (PNG, JPEG, BMP, GIF, etc.) attached to this
    /// message. Processed via llama.cpp's multimodal context when vision is
    /// available; rejected with [`crate::CielError::Unsupported`] otherwise.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<Vec<u8>>,
}

impl ChatMessage {
    /// Create a plain text chat message with no image attachments.
    pub fn new(role: Role, content: impl Into<String>) -> Self {
        Self {
            role,
            content: content.into(),
            images: Vec::new(),
        }
    }

    /// Create a chat message carrying one or more raw encoded images.
    pub fn with_images(role: Role, content: impl Into<String>, images: Vec<Vec<u8>>) -> Self {
        Self {
            role,
            content: content.into(),
            images,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_roundtrip() {
        for role in [Role::System, Role::User, Role::Assistant, Role::Tool] {
            // serde roundtrip (note: JSON enum strings are quoted)
            let json = serde_json::to_string(&role).unwrap();
            assert_eq!(json, format!("\"{}\"", role.as_str()));
            let back: Role = serde_json::from_str(&json).unwrap();
            assert_eq!(back, role);
        }
        assert_eq!(Role::parse("USER"), Some(Role::User));
        assert_eq!(Role::parse("tool"), Some(Role::Tool));
        assert_eq!(Role::parse("developer"), None);
    }

    #[test]
    fn penalties_detection() {
        assert!(!GenerationParams::default().has_penalties());
        assert!(GenerationParams {
            frequency_penalty: 0.5,
            ..Default::default()
        }
        .has_penalties());
        assert!(GenerationParams {
            repeat_penalty: 1.2,
            ..Default::default()
        }
        .has_penalties());
    }
}

/// A constrained-decoding grammar (GBNF) applied during generation.
///
/// Built by the server from OpenAI `response_format` fields (see
/// [`crate::grammar`]); the engine adds it as the first sampler in the chain,
/// so every sampled token is masked to the grammar.
#[derive(Debug, Clone)]
pub struct GrammarSpec {
    /// The GBNF grammar body.
    pub gbnf: String,
    /// Name of the grammar's root rule (usually `"root"`).
    pub root: String,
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
    /// Generation stops when the accumulated text contains any of these.
    /// The stop sequence itself is trimmed from the output (OpenAI semantics).
    pub stop: Vec<String>,
    /// OpenAI `frequency_penalty` (llama.cpp repeat-frequency).
    pub frequency_penalty: f32,
    /// OpenAI `presence_penalty` (llama.cpp presence penalty).
    pub presence_penalty: f32,
    /// Ollama-style `repeat_penalty` (1.0 = disabled).
    pub repeat_penalty: f32,
    /// When false, the prompt is fed to the model verbatim (no chat template).
    /// Used by the legacy `/v1/completions` endpoint.
    pub use_template: bool,
    /// Constrained-decoding grammar (`None` = free generation).
    pub grammar: Option<GrammarSpec>,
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
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            repeat_penalty: 1.0,
            use_template: true,
            grammar: None,
        }
    }
}

impl GenerationParams {
    /// True when any sampling penalty is active.
    pub fn has_penalties(&self) -> bool {
        self.frequency_penalty != 0.0
            || self.presence_penalty != 0.0
            || (self.repeat_penalty - 1.0).abs() > f32::EPSILON
    }
}

/// One embedded text: vector + token count (for usage reporting).
#[derive(Debug, Clone)]
pub struct EmbeddingResult {
    pub embedding: Vec<f32>,
    pub tokens: usize,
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
    /// Prompt tokens served from the reused KV cache (0 = full prefill).
    pub cached_tokens: usize,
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
