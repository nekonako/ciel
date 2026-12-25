//! OpenAI API wire types (request/response structs).

use serde::{Deserialize, Serialize};

/// `POST /v1/chat/completions` request body.
#[derive(Debug, Clone, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    pub messages: Vec<ChatMessageReq>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    /// Ciel extension (not standard OpenAI).
    #[serde(default)]
    pub top_k: Option<i32>,
    /// Ciel extension: conversation session id. When set, the server keeps
    /// (and extends) the conversation history for this session instead of
    /// relying on the client to resend it: the request contributes its system
    /// prompt (if any) and its last user message as the new turn.
    #[serde(default)]
    pub session: Option<String>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Newer OpenAI alias for `max_tokens` (takes precedence when both set).
    #[serde(default)]
    pub max_completion_tokens: Option<usize>,
    #[serde(default)]
    pub seed: Option<u32>,
    /// String or array of strings. The matched sequence is trimmed from output.
    #[serde(default)]
    pub stop: Option<StopField>,
    #[serde(default)]
    pub frequency_penalty: Option<f32>,
    #[serde(default)]
    pub presence_penalty: Option<f32>,
    /// Ciel/Ollama extension.
    #[serde(default)]
    pub repeat_penalty: Option<f32>,
    #[serde(default)]
    pub stream: Option<bool>,
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,
    /// Structured output mode: `text` (default), `json_object`, or `json_schema`.
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    /// Tool definitions for function calling (OpenAI-compatible).
    #[serde(default)]
    pub tools: Option<Vec<ToolDef>>,
    /// Tool choice: `"none"`, `"auto"`, `"required"`, or
    /// `{"function": {"name": "..."}}` to force a specific tool.
    #[serde(default)]
    pub tool_choice: Option<ToolChoice>,
    /// Ciel extension: run this chat turn through the agent loop — the model
    /// gets the built-in repo tools and may call them mid-conversation. Prose
    /// still arrives as ordinary OpenAI chunks; tool activity rides the same
    /// stream as frames tagged `"ciel": "agent"` (see `agent::agent_chat`).
    #[serde(default)]
    pub agent: Option<bool>,
    /// Ciel extension: working root for the agent tools (default: server cwd).
    #[serde(default)]
    pub cwd: Option<String>,
}

impl ChatCompletionRequest {
    /// Effective max_tokens (newer field wins), `None` = server default.
    pub fn effective_max_tokens(&self) -> Option<usize> {
        self.max_completion_tokens.or(self.max_tokens)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatMessageReq {
    pub role: String,
    /// String content only for now (multimodal arrays are a TODO).
    pub content: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum StopField {
    One(String),
    Many(Vec<String>),
}

impl StopField {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            StopField::One(s) => vec![s],
            StopField::Many(v) => v,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct StreamOptions {
    #[serde(default)]
    pub include_usage: Option<bool>,
}

// ---------- response_format / tools (function calling) ----------

/// `response_format` field: plain text (default), any JSON, or a specific JSON schema.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonObject,
    JsonSchema { json_schema: JsonSchemaDef },
}

/// The `json_schema` payload of `response_format` (OpenAI `structured outputs`).
#[derive(Debug, Clone, Deserialize)]
pub struct JsonSchemaDef {
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub strict: Option<bool>,
    pub schema: serde_json::Value,
}

/// One tool definition. Only `type: "function"` is supported.
#[derive(Debug, Clone, Deserialize)]
pub struct ToolDef {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolFunctionDef,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolFunctionDef {
    pub name: String,
    #[serde(default)]
    pub description: Option<String>,
    /// JSON Schema for the arguments object.
    #[serde(default)]
    pub parameters: Option<serde_json::Value>,
}

/// `tool_choice`: either a named mode (`none`/`auto`/`required`) or a forced function.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum ToolChoice {
    Named(String),
    Function(ToolFunctionChoice),
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolFunctionChoice {
    pub function: ToolFunctionRef,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolFunctionRef {
    pub name: String,
}

/// `POST /v1/completions` (legacy) request body.
#[derive(Debug, Clone, Deserialize)]
pub struct CompletionRequest {
    pub model: Option<String>,
    /// Single prompt string (arrays not supported yet).
    pub prompt: String,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub top_p: Option<f32>,
    #[serde(default)]
    pub top_k: Option<i32>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub seed: Option<u32>,
    #[serde(default)]
    pub stop: Option<StopField>,
    #[serde(default)]
    pub stream: Option<bool>,
}

// ---------- responses ----------

#[derive(Debug, Serialize)]
pub struct ModelsResponse {
    pub object: &'static str,
    pub data: Vec<ModelCard>,
}

#[derive(Debug, Serialize)]
pub struct ModelCard {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub root: Option<String>,
    /// Set for remote-provider models: the configured provider name (the id
    /// then carries the `provider/` prefix the chat router expects).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provider: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChatChoice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct ChatChoice {
    pub index: u32,
    pub message: ChatMessageResp,
    pub finish_reason: &'static str,
}

#[derive(Debug, Serialize)]
pub struct ChatMessageResp {
    pub role: &'static str,
    /// `null` when the message carries `tool_calls` instead of text.
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallOut>>,
}

/// A tool call inside a non-streaming chat completion message.
#[derive(Debug, Serialize)]
pub struct ToolCallOut {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub function: ToolCallFunction,
}

#[derive(Debug, Serialize)]
pub struct ToolCallFunction {
    pub name: String,
    /// JSON-encoded arguments object (a string on the wire, per OpenAI).
    pub arguments: String,
}

#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: &'static str,
    pub created: i64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: u32,
    pub delta: ChunkDelta,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<&'static str>,
}

#[derive(Debug, Serialize)]
pub struct ChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCallDelta>>,
}

/// One tool-call delta inside a streaming chunk.
#[derive(Debug, Serialize)]
pub struct ToolCallDelta {
    pub index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub kind: Option<&'static str>,
    pub function: ToolCallFunctionDelta,
}

#[derive(Debug, Serialize)]
pub struct ToolCallFunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arguments: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: u32,
    pub completion_tokens: u32,
    pub total_tokens: u32,
}

/// OpenAI-style error envelope.
#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorBody,
}

#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub code: Option<&'static str>,
}

// ---------- embeddings ----------

/// `POST /v1/embeddings` request body.
#[derive(Debug, Clone, Deserialize)]
pub struct EmbeddingsRequest {
    pub model: Option<String>,
    pub input: EmbeddingsInput,
    /// Only `float` (default) is supported.
    #[serde(default)]
    pub encoding_format: Option<String>,
    /// Not supported yet; rejected explicitly if present.
    #[serde(default)]
    pub dimensions: Option<u32>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub enum EmbeddingsInput {
    One(String),
    Many(Vec<String>),
}

impl EmbeddingsInput {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            EmbeddingsInput::One(s) => vec![s],
            EmbeddingsInput::Many(v) => v,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct EmbeddingsResponse {
    pub object: &'static str,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct EmbeddingData {
    pub object: &'static str,
    pub index: u32,
    pub embedding: Vec<f32>,
}
