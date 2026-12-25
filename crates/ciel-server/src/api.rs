//! HTTP handlers: OpenAI-compatible endpoints.

use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    body::Body,
    extract::{Path, State},
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json, Router,
};
use ciel_core::engine::{Engine, ModelConfig};
use ciel_core::grammar;
use ciel_core::types::{
    ChatMessage, FinishReason, GenEvent, GenerationParams, GenerationStats, Role,
};
use futures_util::{stream, StreamExt};
use serde::{Deserialize, Serialize};
use tokio::io::AsyncWriteExt;
use tokio_stream::wrappers::ReceiverStream;

use crate::agent;
use crate::memory::MemoryStore;
use crate::openai::*;
use crate::providers::{Providers, Resolved};
use crate::sessions::{SessionStore, SessionTurn};

pub type SharedState = Arc<ApiState>;

pub struct ApiState {
    pub engine: Engine,
    /// Directory downloaded models are written to (default: ./models).
    pub models_dir: std::path::PathBuf,
    /// Serializes downloads — one file at a time (compare-and-swap flag).
    pub download_busy: Arc<std::sync::atomic::AtomicBool>,
    /// Conversation sessions shared by every client (voice, CLI, avatar page).
    pub sessions: SessionStore,
    /// Remote OpenAI-compatible providers (ciel.toml `[providers.*]`);
    /// empty = local engine only.
    pub providers: Providers,
    /// Live agent chat runs (approval slots, cancellation handles).
    pub runs: crate::agent::AgentRegistry,
    /// Background shell jobs (bash_start/bash_output/bash_status/bash_kill).
    /// Server-wide, so a job outlives the chat turn that started it.
    pub bg_jobs: crate::agent::JobRegistry,
    /// Cross-session persistent memory (recall/remember/forget tools),
    /// injected into every agent system prompt.
    pub memory: MemoryStore,
    /// Runtime model settings applied by `POST /api/load` for models that
    /// were not given at startup (defaults match the server's CLI flags).
    pub n_ctx: u32,
    pub n_gpu_layers: u32,
    /// Unsloth MoE strategy applied by `POST /api/load` (server.cpu_moe).
    pub cpu_moe: bool,
    /// Flash attention applied by `POST /api/load` (server.flash_attn).
    pub flash_attn: bool,
    pub n_threads: Option<i32>,
    pub use_mlock: bool,
    pub kv_q8: bool,
    /// MoE expert cache MiB (server.moe_cache_mib); 0 = disabled.
    pub moe_cache_mib: u32,
    /// `server.moe_cache_mib = "auto"`: size the cache from the free VRAM
    /// at load time instead of a fixed MiB.
    pub moe_cache_auto: bool,
    /// Avatar relay bridge (ciel.toml `[voice] avatar`): the agent loop
    /// pushes activity cues here so the avatar face watches agent work
    /// from any channel. `None` = no relay configured (or bridge dead).
    pub avatar_tx: Option<std::sync::mpsc::Sender<ciel_voice::avatar::Outbox>>,
}

impl ApiState {
    pub fn new(engine: Engine, models_dir: impl Into<std::path::PathBuf>) -> Self {
        Self {
            engine,
            models_dir: models_dir.into(),
            download_busy: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            sessions: SessionStore::default(),
            providers: Providers::default(),
            runs: crate::agent::AgentRegistry::default(),
            bg_jobs: crate::agent::JobRegistry::default(),
            memory: MemoryStore::memory_only(),
            n_ctx: 2048,
            n_gpu_layers: 0,
            cpu_moe: false,
            flash_attn: false,
            n_threads: None,
            use_mlock: false,
            kv_q8: false,
            moe_cache_mib: 0,
            moe_cache_auto: false,
            avatar_tx: None,
        }
    }

    /// Push a lifecycle cue to the avatar relay (Phase D): "thinking" |
    /// "writing" | "using_tool" | "debugging" | "error" | "idle". No-op
    /// when no relay is configured; never blocks (unbounded channel, and
    /// the bridge thread drops jobs silently while the relay is down).
    pub fn relay_activity(&self, activity: &str) {
        if let Some(tx) = &self.avatar_tx {
            let _ = tx.send(ciel_voice::avatar::Outbox::activity("ciel", activity));
        }
    }
}

// ---------- helpers ----------

pub(crate) fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64
}

pub(crate) fn request_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("chatcmpl-ciel-{nanos:x}")
}

fn map_finish(reason: FinishReason) -> &'static str {
    match reason {
        FinishReason::Stop | FinishReason::Eos => "stop",
        FinishReason::Length => "length",
    }
}

fn usage_from(stats: Option<&GenerationStats>) -> Usage {
    match stats {
        Some(s) => Usage {
            prompt_tokens: s.prompt_tokens as u32,
            completion_tokens: s.completion_tokens as u32,
            total_tokens: (s.prompt_tokens + s.completion_tokens) as u32,
        },
        None => Usage {
            prompt_tokens: 0,
            completion_tokens: 0,
            total_tokens: 0,
        },
    }
}

pub(crate) fn error_response(status: StatusCode, message: &str, kind: &'static str) -> Response {
    let body = ErrorResponse {
        error: ErrorBody {
            message: message.to_string(),
            kind,
            code: None,
        },
    };
    (status, Json(body)).into_response()
}

pub(crate) fn sse(data: &str) -> String {
    format!("data: {data}\n\n")
}

/// Parse a JSON request body, mapping failures to an OpenAI-style 400 envelope.
pub(crate) fn parse_json<T: serde::de::DeserializeOwned>(
    bytes: axum::body::Bytes,
) -> std::result::Result<T, Response> {
    serde_json::from_slice::<T>(&bytes).map_err(|e| {
        error_response(
            StatusCode::BAD_REQUEST,
            &format!("invalid JSON body: {e}", e = e),
            "invalid_request_error",
        )
    })
}

/// Clamp a client-supplied max_tokens to what the context window can hold.
pub(crate) fn clamp_max_tokens(requested: Option<usize>, n_ctx: u32) -> usize {
    requested.unwrap_or(512).min(n_ctx.max(1) as usize)
}

fn stop_vec(field: Option<StopField>) -> Vec<String> {
    field.map(StopField::into_vec).unwrap_or_default()
}

/// How tool calls are handled for one request.
#[derive(Debug, Clone)]
enum ToolMode {
    /// No tools (or `tool_choice: "none"`): plain completion.
    Off,
    /// Tools available, the model decides; the output is post-parsed as a
    /// `{"name": ..., "arguments": {...}}` envelope.
    Auto,
    /// `tool_choice: {"function": ...}`: a grammar forces the call envelope.
    Forced(String),
}

/// Everything the response paths need to know about tool calling.
#[derive(Debug, Clone)]
struct ToolCtx {
    mode: ToolMode,
    names: Vec<String>,
}

/// Deterministic tool manifest injected into the system prompt for `auto`
/// tool choice. Determinism matters: an identical manifest across turns keeps
/// the engine's KV-cache prefix reusable.
pub(crate) fn tool_manifest(tools: &[ToolDef]) -> String {
    let mut out = String::from(
        "# Tools\n\
You have access to the functions listed below. To call one, reply with ONLY a \
single JSON object in this exact shape, with no other text and no code fences:\n\
{\"name\": \"<function_name>\", \"arguments\": <arguments_object>}\n\
If no function call is needed, reply normally.\n\n\
Available functions:\n",
    );
    for t in tools {
        out.push_str(&format!(
            "- {}: {}",
            t.function.name,
            t.function
                .description
                .as_deref()
                .unwrap_or("(no description)")
        ));
        if let Some(p) = &t.function.parameters {
            out.push_str(&format!("\n  parameters: {p}"));
        }
        out.push('\n');
    }
    out
}

/// Try to interpret `text` as the tool-call envelope
/// `{"name": ..., "arguments": {...}}`. Surrounding markdown fences and
/// stray whitespace are tolerated. Returns `(name, arguments_json)`.
pub(crate) fn parse_tool_call(text: &str, names: &[String], forced: Option<&str>) -> Option<(String, String)> {
    let body = strip_fence(text.trim());
    let value: serde_json::Value = serde_json::from_str(body).ok()?;
    let obj = value.as_object()?;
    let name = obj.get("name")?.as_str()?.to_string();
    match forced {
        Some(f) if name != f => return None,
        _ => {
            if !names.is_empty() && !names.iter().any(|n| n == &name) {
                return None;
            }
        }
    }
    let arguments = obj.get("arguments")?;
    if !arguments.is_object() {
        return None;
    }
    Some((name, arguments.to_string()))
}

/// Strip one surrounding markdown code fence, if present.
fn strip_fence(s: &str) -> &str {
    let s = s
        .strip_prefix("```json")
        .or_else(|| s.strip_prefix("```"))
        .unwrap_or(s);
    let s = s.strip_suffix("```").unwrap_or(s);
    s.trim()
}

pub(crate) fn tool_call_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("call_{nanos:x}")
}

fn make_tool_call(name: String, arguments: String) -> ToolCallOut {
    ToolCallOut {
        id: tool_call_id(),
        kind: "function",
        function: ToolCallFunction { name, arguments },
    }
}

/// One complete tool-call delta (id + name + arguments in a single chunk).
fn tool_call_delta(name: &str, arguments: &str) -> ToolCallDelta {
    ToolCallDelta {
        index: 0,
        id: Some(tool_call_id()),
        kind: Some("function"),
        function: ToolCallFunctionDelta {
            name: Some(name.to_string()),
            arguments: Some(arguments.to_string()),
        },
    }
}

// ---------- handlers ----------

/// GET /health
///
/// Besides liveness, reports the loaded model id, context window, and vision
/// capability so clients can adapt without parsing /v1/models.
pub async fn health(State(state): State<SharedState>) -> impl IntoResponse {
    let status = state.engine.status().await.ok();
    Json(serde_json::json!({
        "status": "ok",
        "model": status.as_ref().and_then(|s| s.model_name.clone()),
        "n_ctx": status.as_ref().map(|s| s.n_ctx).unwrap_or(0),
        "vision": status.as_ref().is_some_and(|s| s.vision),
    }))
}

/// GET /v1/models
pub async fn list_models(State(state): State<SharedState>) -> Response {
    let status = match state.engine.status().await {
        Ok(s) => s,
        Err(e) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &e.to_string(),
                "server_error",
            )
        }
    };
    let mut data = if status.loaded {
        vec![ModelCard {
            id: status
                .model_name
                .clone()
                .unwrap_or_else(|| "ciel-local".into()),
            object: "model",
            created: now(),
            root: None,
            provider: None,
        }]
    } else {
        vec![]
    };
    // Remote providers join the listing so clients can discover them; ids
    // carry the `provider/` prefix the chat router expects.
    for (provider, model_id) in state.providers.list().await {
        data.push(ModelCard {
            id: format!("{provider}/{model_id}"),
            object: "model",
            created: now(),
            root: None,
            provider: Some(provider),
        });
    }
    Json(ModelsResponse {
        object: "list",
        data,
    })
    .into_response()
}

/// POST /v1/chat/completions
pub async fn chat_completions(
    State(state): State<SharedState>,
    bytes: axum::body::Bytes,
) -> Response {
    let req: ChatCompletionRequest = match parse_json(bytes.clone()) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    // Validate the request first (4xx before 503): bad input is the caller's fault.
    if req.messages.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "`messages` must not be empty",
            "invalid_request_error",
        );
    }
    // Ciel extension: `agent: true` runs the turn through the agent loop —
    // the assistant answers directly or works in the repo with its tools,
    // all on one stream (see `agent::agent_chat`).
    if req.agent.unwrap_or(false) {
        return crate::agent::agent_chat(state, req).await;
    }
    for m in &req.messages {
        if Role::parse(&m.role).is_none() {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid role: '{}'", m.role),
                "invalid_request_error",
            );
        }
    }

    // ---- shared conversation session (Ciel extension) ----------------
    // When `session` is set the stored history — not the messages the client
    // sent — provides the conversation: every channel (voice, CLI, avatar
    // page) writes to and reads from the same assistant memory. The request
    // contributes its system prompt (if any, last writer wins) and its last
    // user message as the new turn.
    let mut effective_req_msgs: Vec<ChatMessageReq> = req.messages.clone();
    let mut session_user_content: Option<MessageContent> = None;
    let session = {
        let id = req
            .session
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
        match id {
            None => None,
            Some(id) => {
                let system = req
                    .messages
                    .iter()
                    .rev()
                    .find(|m| m.role == "system")
                    .map(|m| m.content.as_text())
                    .filter(|s| !s.trim().is_empty());
                state.sessions.set_system(id, system);
                let Some(user) = req.messages.iter().rev().find(|m| m.role == "user") else {
                    return error_response(
                        StatusCode::BAD_REQUEST,
                        "a session request must contain a user message",
                        "invalid_request_error",
                    );
                };
                let user_content = user.content.clone();
                let user_summary = {
                    let t = user_content.as_text();
                    if t.trim().is_empty() && user_content.has_images() {
                        "[image]".to_string()
                    } else {
                        t
                    }
                };
                let budget = (state.n_ctx / 2).max(512) as usize;
                let history = state.sessions.history(id, budget);
                let mut msgs: Vec<ChatMessageReq> = Vec::new();
                if let Some(sys) = state.sessions.get(id).and_then(|s| s.system) {
                    msgs.push(ChatMessageReq {
                        role: "system".to_string(),
                        content: MessageContent::Text(sys),
                    });
                }
                msgs.extend(history);
                msgs.push(ChatMessageReq {
                    role: "user".to_string(),
                    content: user_content.clone(),
                });
                effective_req_msgs = msgs;
                session_user_content = Some(user_content);
                Some(SessionTurn {
                    store: state.sessions.clone(),
                    id: id.to_string(),
                    user: user_summary,
                    budget,
                })
            }
        }
    };

    let has_images = effective_req_msgs.iter().any(|m| m.content.has_images());

    // ---- tools / response_format ------------------------------------
    // Validation happens before the model check: bad input is a 4xx
    // regardless of engine state.
    let tools = req.tools.clone().unwrap_or_default();
    let mut tool_names: Vec<String> = Vec::new();
    for t in &tools {
        if t.kind != "function" {
            return error_response(
                StatusCode::BAD_REQUEST,
                "only tools with `type: \"function\"` are supported",
                "invalid_request_error",
            );
        }
        let name = t.function.name.trim().to_string();
        if name.is_empty() {
            return error_response(
                StatusCode::BAD_REQUEST,
                "`tools[].function.name` must not be empty",
                "invalid_request_error",
            );
        }
        if tool_names.contains(&name) {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("duplicate tool name: '{name}'"),
                "invalid_request_error",
            );
        }
        tool_names.push(name);
    }

    let tool_mode = if tools.is_empty() {
        ToolMode::Off
    } else {
        match &req.tool_choice {
            Some(ToolChoice::Named(n)) if n == "none" => ToolMode::Off,
            Some(ToolChoice::Function(f)) => {
                let name = f.function.name.trim().to_string();
                if !tool_names.contains(&name) {
                    return error_response(
                        StatusCode::BAD_REQUEST,
                        &format!("`tool_choice` references unknown tool: '{name}'"),
                        "invalid_request_error",
                    );
                }
                ToolMode::Forced(name)
            }
            _ => ToolMode::Auto,
        }
    };

    // ---- remote provider routing ------------------------------------
    // A model string that resolves to a configured provider is served by
    // that provider instead of the local engine. With no model named, the
    // `[provider] default` takes over only while the local engine is idle.
    let remote = match req
        .model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
    {
        Some(m) => state.providers.resolve(m).await,
        None if !state.providers.is_empty() => match state.engine.status().await {
            Ok(s) if !s.loaded => state.providers.resolve_default().await,
            _ => None,
        },
        None => None,
    };
    if let Some(res) = remote {
        if has_images && state.providers.vision_support(&res).await == Some(false) {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!(
                    "model '{}/{}' does not support image inputs",
                    res.provider, res.model_id
                ),
                "invalid_request_error",
            );
        }
        return remote_chat(
            state,
            bytes,
            &req,
            res,
            session,
            session_user_content,
            tool_mode,
            has_images,
        )
        .await;
    }

    let mut grammar_spec = match req.response_format {
        Some(ResponseFormat::JsonObject) => Some(grammar::json_object_grammar()),
        Some(ResponseFormat::JsonSchema { ref json_schema }) => {
            match grammar::json_schema_grammar(&json_schema.schema.to_string()) {
                Ok(g) => Some(g),
                Err(e) => {
                    return error_response(
                        StatusCode::BAD_REQUEST,
                        &format!("invalid `response_format.json_schema`: {e}"),
                        "invalid_request_error",
                    )
                }
            }
        }
        _ => None,
    };
    // A forced tool call constrains the output to the call envelope and takes
    // precedence over `response_format`.
    if let ToolMode::Forced(name) = &tool_mode {
        let parameters = tools
            .iter()
            .find(|t| t.function.name.trim() == *name)
            .and_then(|t| t.function.parameters.clone())
            .unwrap_or_else(|| serde_json::json!({ "type": "object" }));
        let envelope = serde_json::json!({
            "type": "object",
            "properties": {
                "name": { "type": "string", "enum": [name.as_str()] },
                "arguments": parameters,
            },
            "required": ["name", "arguments"],
            "additionalProperties": false,
        });
        match grammar::json_schema_grammar(&envelope.to_string()) {
            Ok(g) => grammar_spec = Some(g),
            Err(e) => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    &format!("tool `parameters` schema is not usable as a grammar: {e}"),
                    "invalid_request_error",
                )
            }
        }
    }

    let status = match state.engine.status().await {
        Ok(s) => s,
        Err(e) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &e.to_string(),
                "server_error",
            )
        }
    };
    if !status.loaded {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "no model loaded",
            "server_error",
        );
    }
    if has_images && !status.vision {
        let model_name = status.model_name.as_deref().unwrap_or("current model");
        return error_response(
            StatusCode::BAD_REQUEST,
            &format!(
                "model '{model_name}' does not support image inputs (no multimodal projector / mmproj loaded)"
            ),
            "invalid_request_error",
        );
    }

    let mut messages = Vec::with_capacity(effective_req_msgs.len());
    for m in &effective_req_msgs {
        match crate::vision::to_local_message(&state.providers.http, m).await {
            Ok(msg) => messages.push(msg),
            Err(e) => return error_response(StatusCode::BAD_REQUEST, &e, "invalid_request_error"),
        }
    }
    if matches!(tool_mode, ToolMode::Auto) {
        let manifest = tool_manifest(&tools);
        if messages.first().map(|m| m.role == Role::System) == Some(true) {
            messages[0].content = format!("{manifest}\n\n{}", messages[0].content);
        } else {
            messages.insert(0, ChatMessage::new(Role::System, manifest));
        }
    }
    let tool_ctx = ToolCtx {
        mode: tool_mode,
        names: tool_names,
    };
    let params = GenerationParams {
        temperature: req.temperature.unwrap_or(0.7),
        top_k: req.top_k.unwrap_or(40),
        top_p: req.top_p.unwrap_or(0.95),
        seed: req.seed.unwrap_or(0),
        max_tokens: clamp_max_tokens(req.effective_max_tokens(), status.n_ctx),
        stop: stop_vec(req.stop),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        repeat_penalty: req.repeat_penalty.unwrap_or(1.0),
        use_template: true,
        grammar: grammar_spec,
    };
    let name = req.model.unwrap_or_else(|| {
        status
            .model_name
            .clone()
            .unwrap_or_else(|| "ciel-local".into())
    });

    if req.stream.unwrap_or(false) {
        stream_chat(
            state,
            name,
            messages,
            params,
            req.stream_options,
            tool_ctx,
            session,
        )
    } else {
        one_shot_chat(state, name, messages, params, tool_ctx, session).await
    }
}

/// Forward a chat request to a remote OpenAI-compatible provider and relay
/// the answer back. The shared session works exactly as for the local
/// engine: stored history replaces the client's messages, and the finished
/// turn is recorded back into the store. Tool calls pass through natively
/// (remote backends speak OpenAI `tool_calls`); like the local path, turns
/// made with tools enabled are not recorded.
#[allow(clippy::too_many_arguments)]
async fn remote_chat(
    state: SharedState,
    bytes: axum::body::Bytes,
    req: &ChatCompletionRequest,
    res: Resolved,
    session: Option<SessionTurn>,
    session_user_content: Option<MessageContent>,
    tool_mode: ToolMode,
    has_images: bool,
) -> Response {
    // Forward the client's JSON with three edits: the remote model id, the
    // session history (when a session is set), and no `session` key.
    let mut fwd: serde_json::Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("invalid request body: {e}"),
                "invalid_request_error",
            )
        }
    };
    fwd["model"] = serde_json::json!(res.model_id);
    if let Some(sess) = &session {
        let mut msgs: Vec<serde_json::Value> = Vec::new();
        if let Some(sys) = state.sessions.get(&sess.id).and_then(|s| s.system) {
            msgs.push(serde_json::json!({ "role": "system", "content": sys }));
        }
        for m in state.sessions.history(&sess.id, sess.budget) {
            msgs.push(serde_json::json!({ "role": m.role, "content": m.content }));
        }
        let user_val = session_user_content
            .as_ref()
            .and_then(|c| serde_json::to_value(c).ok())
            .unwrap_or_else(|| serde_json::json!(sess.user));
        msgs.push(serde_json::json!({ "role": "user", "content": user_val }));
        fwd["messages"] = serde_json::Value::Array(msgs);
    }
    if let Some(obj) = fwd.as_object_mut() {
        obj.remove("session");
    }

    let url = format!("{}/chat/completions", res.base_url);
    let resp = state
        .providers
        .http
        .post(&url)
        .bearer_auth(&res.api_key)
        .json(&fwd)
        .send()
        .await;
    let resp = match resp {
        Ok(r) => r,
        Err(e) => {
            return error_response(
                StatusCode::BAD_GATEWAY,
                &format!("provider '{}' unreachable: {e}", res.provider),
                "server_error",
            )
        }
    };
    let status =
        StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::BAD_GATEWAY);
    // Turns made with tools are not recorded (mirrors the local path); plain
    // answers are, so voice/avatar/CLI keep sharing one memory.
    let record = session.filter(|_| matches!(tool_mode, ToolMode::Off));

    if req.stream.unwrap_or(false) && status.is_success() {
        // Relay the provider's SSE stream verbatim, accumulating content
        // deltas so the finished turn can be recorded into the session.
        let recorder = Arc::new(Mutex::new(TurnRecorder {
            buf: String::new(),
            full: String::new(),
            done: false,
            turn: record,
        }));
        let tap = {
            let recorder = recorder.clone();
            resp.bytes_stream().map(move |chunk| {
                if let Ok(b) = &chunk {
                    if let Ok(mut r) = recorder.lock() {
                        r.feed(b);
                    }
                }
                chunk
            })
        };
        return (
            status,
            [(header::CONTENT_TYPE, "text/event-stream")],
            Body::from_stream(tap),
        )
            .into_response();
    }

    // Non-streaming (or failed stream handshake): relay the JSON answer and record the turn.
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| axum::http::HeaderValue::from_static("application/json"));
    let body = resp.bytes().await.unwrap_or_default();
    if has_images && !status.is_success() {
        let body_str = String::from_utf8_lossy(&body);
        if crate::vision::remote_rejects_vision(status, &body_str) {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!(
                    "model '{}/{}' rejected image input: {}",
                    res.provider,
                    res.model_id,
                    body_str.chars().take(300).collect::<String>()
                ),
                "invalid_request_error",
            );
        }
    }
    if let Some(sess) = &record {
        if let Ok(v) = serde_json::from_slice::<serde_json::Value>(&body) {
            if let Some(text) = v["choices"][0]["message"]["content"].as_str() {
                sess.record(text);
            }
        }
    }
    (status, [(header::CONTENT_TYPE, content_type)], body).into_response()
}

/// Accumulates the assistant text of a streamed remote answer so the
/// finished turn can be recorded into the shared session. SSE lines may
/// split across chunks, hence the line buffer; recording is idempotent and
/// fires at `finish_reason` or `[DONE]`.
struct TurnRecorder {
    buf: String,
    full: String,
    done: bool,
    turn: Option<SessionTurn>,
}

impl TurnRecorder {
    fn feed(&mut self, bytes: &[u8]) {
        self.buf.push_str(&String::from_utf8_lossy(bytes));
        while let Some(nl) = self.buf.find('\n') {
            let line = self.buf[..nl].trim_end().to_string();
            self.buf.drain(..=nl);
            let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if data == "[DONE]" {
                self.finish();
                continue;
            }
            if self.done {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(data) {
                if let Some(text) = v["choices"][0]["delta"]["content"].as_str() {
                    self.full.push_str(text);
                }
                if v["choices"][0]["finish_reason"].is_string() {
                    self.finish();
                }
            }
        }
    }

    fn finish(&mut self) {
        if self.done {
            return;
        }
        self.done = true;
        if let Some(turn) = &self.turn {
            turn.record(&self.full);
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn one_shot_chat(
    state: SharedState,
    name: String,
    messages: Vec<ChatMessage>,
    params: GenerationParams,
    tool_ctx: ToolCtx,
    session: Option<SessionTurn>,
) -> Response {
    let id = request_id();
    let created = now();
    let mut rx = match state.engine.generate(messages, params) {
        Ok(rx) => rx,
        Err(e) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &e.to_string(),
                "server_error",
            )
        }
    };

    let mut text = String::new();
    let mut stats: Option<GenerationStats> = None;
    let mut finish = FinishReason::Length;

    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Token { piece } => text.push_str(&piece),
            GenEvent::Done {
                stats: s,
                finish_reason,
            } => {
                stats = Some(s);
                finish = finish_reason;
            }
            GenEvent::Error { message } => {
                return error_response(StatusCode::INTERNAL_SERVER_ERROR, &message, "server_error")
            }
        }
    }

    // Tool-call post-processing: in `auto` mode the model may or may not
    // have produced a call envelope; in `forced` mode the grammar
    // guarantees one, so a parse failure is a server error.
    let (content, tool_calls, finish_reason) = match &tool_ctx.mode {
        ToolMode::Off => (Some(text), None, map_finish(finish)),
        ToolMode::Auto => match parse_tool_call(&text, &tool_ctx.names, None) {
            Some((name, args)) => (None, Some(vec![make_tool_call(name, args)]), "tool_calls"),
            None => (Some(text), None, map_finish(finish)),
        },
        ToolMode::Forced(f) => match parse_tool_call(&text, &tool_ctx.names, Some(f)) {
            Some((name, args)) => (None, Some(vec![make_tool_call(name, args)]), "tool_calls"),
            None => {
                return error_response(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "model did not produce a valid tool call",
                    "server_error",
                )
            }
        },
    };

    // Record the exchange in the shared session (plain-text answers only:
    // a tool-call envelope is not conversation text).
    if let (Some(sess), Some(text)) = (&session, content.as_deref()) {
        sess.record(text);
    }

    let resp = ChatCompletionResponse {
        id,
        object: "chat.completion",
        created,
        model: name,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessageResp {
                role: "assistant",
                content,
                tool_calls,
            },
            finish_reason,
        }],
        usage: usage_from(stats.as_ref()),
    };
    Json(resp).into_response()
}

#[allow(clippy::too_many_arguments)]
fn stream_chat(
    state: SharedState,
    name: String,
    messages: Vec<ChatMessage>,
    params: GenerationParams,
    stream_options: Option<StreamOptions>,
    tool_ctx: ToolCtx,
    session: Option<SessionTurn>,
) -> Response {
    let id = request_id();
    let created = now();
    let include_usage = stream_options
        .and_then(|o| o.include_usage)
        .unwrap_or(false);

    let rx = match state.engine.generate(messages, params) {
        Ok(rx) => rx,
        Err(e) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &e.to_string(),
                "server_error",
            )
        }
    };

    // With tools enabled the completion is buffered and delivered as a
    // single final delta (a tool call is only complete once its whole
    // envelope has arrived). Without tools, tokens stream as usual.
    let buffer_tools = !matches!(tool_ctx.mode, ToolMode::Off);
    let mut buf = String::new();
    // Full answer text, for recording the exchange in a shared session.
    let mut full = String::new();

    let mut first = true;
    let stream = ReceiverStream::new(rx).flat_map(move |ev| {
        let mut out: Vec<Result<String, axum::BoxError>> = Vec::new();
        match ev {
            GenEvent::Token { piece } => {
                full.push_str(&piece);
                if buffer_tools {
                    buf.push_str(&piece);
                    return stream::iter(out);
                }
                let delta_role = if first { Some("assistant") } else { None };
                first = false;
                let chunk = ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: name.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: ChunkDelta {
                            role: delta_role,
                            content: Some(piece),
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                };
                out.push(Ok(sse(&serde_json::to_string(&chunk).unwrap())));
            }
            GenEvent::Done {
                stats,
                finish_reason,
            } => {
                // Record the exchange in the shared session (plain-text
                // answers only — see one_shot_chat).
                if let Some(sess) = &session {
                    if matches!(tool_ctx.mode, ToolMode::Off) {
                        sess.record(&full);
                    }
                }
                let usage = if include_usage {
                    Some(usage_from(Some(&stats)))
                } else {
                    None
                };
                if buffer_tools {
                    let (content, tool_calls, finish_str, err) = match &tool_ctx.mode {
                        ToolMode::Auto => match parse_tool_call(&buf, &tool_ctx.names, None) {
                            Some((name, args)) => (
                                None,
                                Some(vec![tool_call_delta(&name, &args)]),
                                "tool_calls",
                                None,
                            ),
                            None => (
                                Some(std::mem::take(&mut buf)),
                                None,
                                map_finish(finish_reason),
                                None,
                            ),
                        },
                        ToolMode::Forced(f) => {
                            match parse_tool_call(&buf, &tool_ctx.names, Some(f)) {
                                Some((name, args)) => (
                                    None,
                                    Some(vec![tool_call_delta(&name, &args)]),
                                    "tool_calls",
                                    None,
                                ),
                                None => (
                                    None,
                                    None,
                                    "stop",
                                    Some("model did not produce a valid tool call"),
                                ),
                            }
                        }
                        ToolMode::Off => (
                            Some(std::mem::take(&mut buf)),
                            None,
                            map_finish(finish_reason),
                            None,
                        ),
                    };
                    if let Some(msg) = err {
                        let body = ErrorResponse {
                            error: ErrorBody {
                                message: msg.to_string(),
                                kind: "server_error",
                                code: None,
                            },
                        };
                        out.push(Ok(sse(&serde_json::to_string(&body).unwrap())));
                        out.push(Ok("data: [DONE]\n\n".to_string()));
                        return stream::iter(out);
                    }
                    let chunk = ChatCompletionChunk {
                        id: id.clone(),
                        object: "chat.completion.chunk",
                        created,
                        model: name.clone(),
                        choices: vec![ChunkChoice {
                            index: 0,
                            delta: ChunkDelta {
                                role: Some("assistant"),
                                content,
                                tool_calls,
                            },
                            finish_reason: Some(finish_str),
                        }],
                        usage,
                    };
                    out.push(Ok(sse(&serde_json::to_string(&chunk).unwrap())));
                    out.push(Ok("data: [DONE]\n\n".to_string()));
                    return stream::iter(out);
                }
                let chunk = ChatCompletionChunk {
                    id: id.clone(),
                    object: "chat.completion.chunk",
                    created,
                    model: name.clone(),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: ChunkDelta {
                            role: None,
                            content: None,
                            tool_calls: None,
                        },
                        finish_reason: Some(map_finish(finish_reason)),
                    }],
                    usage,
                };
                out.push(Ok(sse(&serde_json::to_string(&chunk).unwrap())));
                out.push(Ok("data: [DONE]\n\n".to_string()));
            }
            GenEvent::Error { message } => {
                let body = ErrorResponse {
                    error: ErrorBody {
                        message,
                        kind: "server_error",
                        code: None,
                    },
                };
                out.push(Ok(sse(&serde_json::to_string(&body).unwrap())));
            }
        }
        stream::iter(out)
    });

    (
        [
            (header::CONTENT_TYPE, "text/event-stream"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        Body::from_stream(stream),
    )
        .into_response()
}

// ---------- legacy /v1/completions ----------

#[derive(serde::Serialize)]
struct LegacyCompletionResponse {
    id: String,
    object: &'static str,
    created: i64,
    model: String,
    choices: Vec<LegacyChoice>,
    usage: Usage,
}

#[derive(serde::Serialize)]
struct LegacyChoice {
    index: u32,
    text: String,
    finish_reason: &'static str,
}

#[derive(serde::Serialize)]
struct LegacyChunk {
    id: String,
    object: &'static str,
    created: i64,
    model: String,
    choices: Vec<LegacyChunkChoice>,
}

#[derive(serde::Serialize)]
struct LegacyChunkChoice {
    index: u32,
    text: String,
    finish_reason: Option<&'static str>,
}

/// POST /v1/completions — raw (non-chat) completion.
pub async fn legacy_completions(
    State(state): State<SharedState>,
    bytes: axum::body::Bytes,
) -> Response {
    let req: CompletionRequest = match parse_json(bytes) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let status = match state.engine.status().await {
        Ok(s) => s,
        Err(e) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &e.to_string(),
                "server_error",
            )
        }
    };
    if !status.loaded {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "no model loaded",
            "server_error",
        );
    }
    let params = GenerationParams {
        temperature: req.temperature.unwrap_or(0.7),
        top_k: req.top_k.unwrap_or(40),
        top_p: req.top_p.unwrap_or(0.95),
        seed: req.seed.unwrap_or(0),
        max_tokens: req
            .max_tokens
            .unwrap_or(256)
            .min(status.n_ctx.max(1) as usize),
        stop: stop_vec(req.stop),
        use_template: false,
        ..Default::default()
    };
    let name = req.model.unwrap_or_else(|| {
        status
            .model_name
            .clone()
            .unwrap_or_else(|| "ciel-local".into())
    });
    let messages = vec![ChatMessage::new(Role::User, req.prompt)];

    let id = request_id();
    let created = now();
    let mut rx = match state.engine.generate(messages, params) {
        Ok(rx) => rx,
        Err(e) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &e.to_string(),
                "server_error",
            )
        }
    };

    if req.stream.unwrap_or(false) {
        let stream = ReceiverStream::new(rx).flat_map(move |ev| {
            let mut out: Vec<Result<String, axum::BoxError>> = Vec::new();
            match ev {
                GenEvent::Token { piece } => {
                    let chunk = LegacyChunk {
                        id: id.clone(),
                        object: "text_completion",
                        created,
                        model: name.clone(),
                        choices: vec![LegacyChunkChoice {
                            index: 0,
                            text: piece,
                            finish_reason: None,
                        }],
                    };
                    out.push(Ok(sse(&serde_json::to_string(&chunk).unwrap())));
                }
                GenEvent::Done { finish_reason, .. } => {
                    let chunk = LegacyChunk {
                        id: id.clone(),
                        object: "text_completion",
                        created,
                        model: name.clone(),
                        choices: vec![LegacyChunkChoice {
                            index: 0,
                            text: String::new(),
                            finish_reason: Some(map_finish(finish_reason)),
                        }],
                    };
                    out.push(Ok(sse(&serde_json::to_string(&chunk).unwrap())));
                    out.push(Ok("data: [DONE]\n\n".to_string()));
                }
                GenEvent::Error { message } => {
                    let body = ErrorResponse {
                        error: ErrorBody {
                            message,
                            kind: "server_error",
                            code: None,
                        },
                    };
                    out.push(Ok(sse(&serde_json::to_string(&body).unwrap())));
                }
            }
            stream::iter(out)
        });
        return (
            [
                (header::CONTENT_TYPE, "text/event-stream"),
                (header::CACHE_CONTROL, "no-cache"),
            ],
            Body::from_stream(stream),
        )
            .into_response();
    }

    let mut text = String::new();
    let mut stats: Option<GenerationStats> = None;
    let mut finish = FinishReason::Length;
    while let Some(ev) = rx.recv().await {
        match ev {
            GenEvent::Token { piece } => text.push_str(&piece),
            GenEvent::Done {
                stats: s,
                finish_reason,
            } => {
                stats = Some(s);
                finish = finish_reason;
            }
            GenEvent::Error { message } => {
                return error_response(StatusCode::INTERNAL_SERVER_ERROR, &message, "server_error")
            }
        }
    }

    Json(LegacyCompletionResponse {
        id,
        object: "text_completion",
        created,
        model: name,
        choices: vec![LegacyChoice {
            index: 0,
            text,
            finish_reason: map_finish(finish),
        }],
        usage: usage_from(stats.as_ref()),
    })
    .into_response()
}

// ---------- embeddings ----------

const MAX_EMBEDDING_INPUTS: usize = 64;

/// POST /v1/embeddings
pub async fn embeddings(State(state): State<SharedState>, bytes: axum::body::Bytes) -> Response {
    let req: EmbeddingsRequest = match parse_json(bytes) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    // Validate the request first (4xx before 503).
    if let Some(fmt) = &req.encoding_format {
        if fmt != "float" {
            return error_response(
                StatusCode::BAD_REQUEST,
                &format!("unsupported encoding_format '{fmt}'; only 'float' is supported"),
                "invalid_request_error",
            );
        }
    }
    if req.dimensions.is_some() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "`dimensions` is not supported yet",
            "invalid_request_error",
        );
    }
    let texts = req.input.into_vec();
    if texts.is_empty() || texts.iter().any(|t| t.is_empty()) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "`input` must contain non-empty strings",
            "invalid_request_error",
        );
    }
    if texts.len() > MAX_EMBEDDING_INPUTS {
        return error_response(
            StatusCode::BAD_REQUEST,
            &format!(
                "too many inputs ({}/max {MAX_EMBEDDING_INPUTS})",
                texts.len()
            ),
            "invalid_request_error",
        );
    }
    let status = match state.engine.status().await {
        Ok(s) => s,
        Err(e) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &e.to_string(),
                "server_error",
            )
        }
    };
    if !status.loaded {
        return error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "no model loaded",
            "server_error",
        );
    }

    let name = req.model.unwrap_or_else(|| {
        status
            .model_name
            .clone()
            .unwrap_or_else(|| "ciel-local".into())
    });
    let results = match state.engine.embeddings(texts).await {
        Ok(r) => r,
        Err(e) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &e.to_string(),
                "server_error",
            )
        }
    };

    let prompt_tokens: u32 = results.iter().map(|r| r.tokens as u32).sum();
    let resp = EmbeddingsResponse {
        object: "list",
        data: results
            .into_iter()
            .enumerate()
            .map(|(i, r)| EmbeddingData {
                object: "embedding",
                index: i as u32,
                embedding: r.embedding,
            })
            .collect(),
        model: name,
        usage: Usage {
            prompt_tokens,
            completion_tokens: 0,
            total_tokens: prompt_tokens,
        },
    };
    Json(resp).into_response()
}

// ---------- model load / unload ----------

/// Body of `POST /api/load`.
#[derive(Deserialize)]
pub struct LoadRequest {
    /// Path relative to the models directory, e.g. `org/repo/file.gguf`.
    pub file: String,
    /// Optional multimodal projector GGUF path relative to the models directory.
    #[serde(default)]
    pub mmproj: Option<String>,
}

/// POST /api/load — load a model from the models directory into the engine.
///
/// Replaces whatever model is currently loaded (the engine drops the old
/// context first). Returns the same JSON shape as a startup load.
pub async fn load_model(State(state): State<SharedState>, bytes: axum::body::Bytes) -> Response {
    let req: LoadRequest = match parse_json(bytes) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    if !valid_model_file(&req.file) {
        return error_response(
            StatusCode::BAD_REQUEST,
            "`file` must be a relative .gguf path inside the models directory",
            "invalid_request_error",
        );
    }
    // Resolve the request against what is actually on disk: the exact path,
    // a `models/`-prefixed copy of it, an owner-omitted suffix, or a bare
    // file name all work, so any path `ciel ls` or `ciel pull` prints loads.
    let candidates: Vec<String> = collect_local_files(&state.models_dir)
        .into_iter()
        .map(|f| f.path)
        .collect();
    let rel = match match_rel_path(&candidates, &req.file) {
        PathMatch::Exact(rel) | PathMatch::Unique(rel) => rel,
        PathMatch::Ambiguous(mut cands) => {
            cands.sort();
            let list: Vec<String> = cands.iter().map(|c| format!("`{c}`")).collect();
            return error_response(
                StatusCode::CONFLICT,
                &format!(
                    "`{}` matches several files — be more specific: {}",
                    req.file,
                    list.join(", ")
                ),
                "invalid_request_error",
            );
        }
        PathMatch::NotFound => {
            let mut msg = format!(
                "{} is not in the models directory — download it from the Model hub first",
                req.file
            );
            if !candidates.is_empty() {
                let mut near: Vec<&str> = candidates.iter().map(String::as_str).collect();
                near.sort();
                near.truncate(5);
                msg.push_str(&format!("\nyou have: {}", near.join(", ")));
            }
            return error_response(StatusCode::NOT_FOUND, &msg, "invalid_request_error");
        }
    };
    let path = state.models_dir.join(rel);
    let mmproj = match req.mmproj.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        None => None,
        Some(m) => {
            if !valid_model_file(m) {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    "`mmproj` must be a relative .gguf path inside the models directory",
                    "invalid_request_error",
                );
            }
            match match_rel_path(&candidates, m) {
                PathMatch::Exact(rel) | PathMatch::Unique(rel) => Some(state.models_dir.join(rel)),
                PathMatch::Ambiguous(mut cands) => {
                    cands.sort();
                    let list: Vec<String> = cands.iter().map(|c| format!("`{c}`")).collect();
                    return error_response(
                        StatusCode::CONFLICT,
                        &format!(
                            "`{m}` matches several mmproj files — be more specific: {}",
                            list.join(", ")
                        ),
                        "invalid_request_error",
                    );
                }
                PathMatch::NotFound => {
                    return error_response(
                        StatusCode::NOT_FOUND,
                        &format!("mmproj file `{m}` not found in the models directory"),
                        "invalid_request_error",
                    );
                }
            }
        }
    };
    let cfg = ModelConfig {
        path,
        mmproj,
        n_ctx: state.n_ctx,
        n_gpu_layers: state.n_gpu_layers,
        cpu_moe: state.cpu_moe,
        flash_attn: state.flash_attn,
        n_threads: state.n_threads,
        use_mlock: state.use_mlock,
        kv_q8: state.kv_q8,
        moe_cache_mib: state.moe_cache_mib,
        moe_cache_auto: state.moe_cache_auto,
    };
    match state.engine.load(cfg).await {
        Ok(status) => Json(serde_json::json!({
            "status": "ok",
            "model": status.model_name,
            "n_ctx": status.n_ctx,
            "vision": status.vision,
        }))
        .into_response(),
        Err(e) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &e.to_string(),
            "server_error",
        ),
    }
}

/// POST /api/unload — free the currently loaded model.
pub async fn unload_model(State(state): State<SharedState>) -> Response {
    match state.engine.unload().await {
        Ok(()) => Json(serde_json::json!({ "status": "ok" })).into_response(),
        Err(e) => error_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &e.to_string(),
            "server_error",
        ),
    }
}

/// One GGUF file present in the models directory.
#[derive(Serialize)]
struct LocalFileCard {
    /// Path relative to the models directory, '/'-separated.
    path: String,
    size: u64,
    /// Last-modified time as epoch seconds.
    modified: i64,
}

/// Recursively collect `.gguf` files under `root`, skipping hidden entries.
fn walk_gguf(root: &std::path::Path, dir: &std::path::Path, out: &mut Vec<LocalFileCard>) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().to_string();
        if name.starts_with('.') {
            continue;
        }
        // Follow symlinks: model files may link into the HF cache; `fs::metadata`
        // resolves the target, so sizes are real and broken links are skipped.
        let Ok(meta) = std::fs::metadata(&path) else { continue };
        if path.is_dir() {
            walk_gguf(root, &path, out);
        } else if path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            let rel = path
                .strip_prefix(root)
                .unwrap_or(&path)
                .components()
                .map(|c| c.as_os_str().to_string_lossy().to_string())
                .collect::<Vec<_>>()
                .join("/");
            out.push(LocalFileCard {
                path: rel,
                size: meta.len(),
                modified: meta
                    .modified()
                    .map(|t| {
                        t.duration_since(std::time::UNIX_EPOCH)
                            .map(|d| d.as_secs() as i64)
                            .unwrap_or(0)
                    })
                    .unwrap_or(0),
            });
        }
    }
}

/// Every GGUF file under `models_dir`, with paths relative to it.
fn collect_local_files(models_dir: &std::path::Path) -> Vec<LocalFileCard> {
    let mut out: Vec<LocalFileCard> = Vec::new();
    if models_dir.is_dir() {
        walk_gguf(models_dir, models_dir, &mut out);
    }
    out
}

/// Outcome of matching a user-typed model path against the files present.
#[derive(Debug)]
enum PathMatch {
    /// The request matched a candidate exactly.
    Exact(String),
    /// A partial path or bare file name matched exactly one candidate.
    Unique(String),
    /// The input matched several candidates — the user must narrow it down.
    Ambiguous(Vec<String>),
    /// Nothing matched.
    NotFound,
}

/// Match `requested` (a path the user typed, possibly partial) against
/// `candidates` (relative paths as reported by `/api/files`). Tolerant, in
/// order: exact relative path, component-aligned suffix (owner omitted),
/// then unique bare file name. A leading `models/` is ignored so copy-pasted
/// hints and absolute-looking listings work too.
fn match_rel_path(candidates: &[String], requested: &str) -> PathMatch {
    let mut want = requested.trim().trim_start_matches("./").to_string();
    while let Some(rest) = want.strip_prefix("models/") {
        want = rest.to_string();
    }
    if want.is_empty() {
        return PathMatch::NotFound;
    }
    if let Some(c) = candidates.iter().find(|c| **c == want) {
        return PathMatch::Exact(c.clone());
    }
    let want_segs: Vec<&str> = want.split('/').collect();
    // Component-aligned suffix: `repo/file.gguf` matches `org/repo/file.gguf`.
    let suffixes: Vec<&String> = candidates
        .iter()
        .filter(|c| {
            let c_segs: Vec<&str> = c.split('/').collect();
            c_segs.len() >= want_segs.len()
                && c_segs[c_segs.len() - want_segs.len()..] == want_segs[..]
        })
        .collect();
    if suffixes.len() == 1 {
        return PathMatch::Unique(suffixes[0].clone());
    }
    if suffixes.len() > 1 {
        return PathMatch::Ambiguous(suffixes.into_iter().cloned().collect());
    }
    // Bare file name, unique across the whole tree.
    let name = want_segs[want_segs.len() - 1];
    let by_name: Vec<&String> = candidates
        .iter()
        .filter(|c| {
            let c_segs: Vec<&str> = c.split('/').collect();
            c_segs[c_segs.len() - 1] == name
        })
        .collect();
    if by_name.len() == 1 {
        return PathMatch::Unique(by_name[0].clone());
    }
    if by_name.len() > 1 {
        return PathMatch::Ambiguous(by_name.into_iter().cloned().collect());
    }
    PathMatch::NotFound
}

/// GET /api/files — every GGUF file downloaded into the models directory.
pub async fn list_files(State(state): State<SharedState>) -> Response {
    let mut out = collect_local_files(&state.models_dir);
    out.sort_by_key(|f| std::cmp::Reverse(f.modified));
    Json(serde_json::json!({ "files": out })).into_response()
}

// ---------- model download ----------

/// Body of `POST /api/download`.
#[derive(Deserialize)]
pub struct DownloadRequest {
    /// Hugging Face repo id, e.g. `bartowski/Qwen2.5-0.5B-Instruct-GGUF`.
    pub repo: String,
    /// File name inside the repo, e.g. `Qwen2.5-0.5B-Instruct-Q4_K_M.gguf`.
    pub file: String,
}

/// True when a file name is safe to join onto the models directory.
fn valid_model_file(file: &str) -> bool {
    !file.is_empty()
        && file.to_ascii_lowercase().ends_with(".gguf")
        && !file.starts_with('/')
        && !file.contains('\\')
        && !file.contains('\0')
        && !file
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == "..")
}

/// Releases the single-download flag when dropped (even on panic).
struct DownloadGuard(Arc<std::sync::atomic::AtomicBool>);

impl Drop for DownloadGuard {
    fn drop(&mut self) {
        self.0.store(false, std::sync::atomic::Ordering::SeqCst);
    }
}

/// Stream one GGUF file from Hugging Face into `dir`, sending SSE events
/// (`progress`, `done`, `error`) on `tx`. The download guard is owned by
/// this task, so the single-download lock is held for its duration.
async fn run_download(
    repo: String,
    file: String,
    dir: std::path::PathBuf,
    guard: DownloadGuard,
    tx: tokio::sync::mpsc::Sender<String>,
) {
    let _guard = guard;
    let result: Result<(), String> = async {
        let repo = repo
            .trim_start_matches("https://huggingface.co/")
            .trim_matches('/');
        let url = format!("https://huggingface.co/{}/resolve/main/{}", repo, file);
        // One subdirectory per repo so identical file names from different
        // repos never overwrite each other.
        let out_dir = dir.join(repo);
        std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
        let out = out_dir.join(&file);
        let resp = reqwest::get(&url)
            .await
            .map_err(|e| e.to_string())?
            .error_for_status()
            .map_err(|e| e.to_string())?;
        let total = resp.content_length().unwrap_or(0);
        let mut f = tokio::fs::File::create(&out)
            .await
            .map_err(|e| e.to_string())?;
        let mut downloaded: u64 = 0;
        let mut last_sent: u64 = 0;
        let mut bytes = resp.bytes_stream();
        while let Some(chunk) = bytes.next().await {
            let chunk = chunk.map_err(|e| e.to_string())?;
            f.write_all(&chunk).await.map_err(|e| e.to_string())?;
            downloaded += chunk.len() as u64;
            // Emit on every whole percent (when size is known) or every 4 MiB.
            let step = (total / 100).max(1);
            let due = (total > 0 && downloaded / step > last_sent / step)
                || downloaded - last_sent >= 4 << 20;
            if due {
                let pct = (downloaded * 100)
                    .checked_div(total)
                    .map_or(0, |v| v.min(100));
                let event =
                    serde_json::json!({ "downloaded": downloaded, "total": total, "pct": pct });
                let _ = tx.send(format!("event: progress\ndata: {event}\n\n")).await;
                last_sent = downloaded;
            }
        }
        f.flush().await.map_err(|e| e.to_string())?;
        drop(f);
        // Report the path relative to the models directory so it matches
        // what `/api/files` (and `ciel ls`) prints and `/api/load` expects.
        let rel = out
            .strip_prefix(&dir)
            .map(|p| {
                p.components()
                    .map(|c| c.as_os_str().to_string_lossy().to_string())
                    .collect::<Vec<_>>()
                    .join("/")
            })
            .unwrap_or_else(|_| out.display().to_string());
        let event = serde_json::json!({ "path": rel, "bytes": downloaded });
        let _ = tx.send(format!("event: done\ndata: {event}\n\n")).await;
        Ok(())
    }
    .await;
    if let Err(e) = result {
        let event = serde_json::json!({ "error": e });
        let _ = tx.send(format!("event: error\ndata: {event}\n\n")).await;
    }
}

/// POST /api/download — fetch a GGUF file from Hugging Face into the
/// server's models directory, reporting progress over SSE.
///
/// Responds 409 while another download is in flight. The download keeps
/// running server-side even if the client disconnects.
pub async fn download_model(
    State(state): State<SharedState>,
    Json(req): Json<DownloadRequest>,
) -> Response {
    let repo = req.repo.trim().to_string();
    let file = req.file.trim().to_string();
    if repo.is_empty() || repo.starts_with('/') || repo.contains("..") || !valid_model_file(&file) {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({ "error": "repo required; file must be a .gguf file name" })),
        )
            .into_response();
    }
    use std::sync::atomic::Ordering::SeqCst;
    if state
        .download_busy
        .compare_exchange(false, true, SeqCst, SeqCst)
        .is_err()
    {
        return (
            StatusCode::CONFLICT,
            Json(serde_json::json!({ "error": "a download is already in progress" })),
        )
            .into_response();
    }
    let guard = DownloadGuard(state.download_busy.clone());
    let (tx, rx) = tokio::sync::mpsc::channel::<String>(64);
    let dir = state.models_dir.clone();
    tokio::spawn(run_download(repo, file, dir, guard, tx));
    let body = Body::from_stream(
        ReceiverStream::new(rx).map(|line| Ok::<_, std::io::Error>(axum::body::Bytes::from(line))),
    );
    (
        [
            (header::CONTENT_TYPE, "text/event-stream"),
            (header::CACHE_CONTROL, "no-cache"),
        ],
        body,
    )
        .into_response()
}

// ---------- shared sessions ----------

/// GET /api/sessions — list stored conversations with their turn counts,
/// newest activity first.
async fn list_sessions(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let sessions: Vec<serde_json::Value> = state
        .sessions
        .list()
        .into_iter()
        .map(|(id, turns, updated)| {
            serde_json::json!({ "id": id, "turns": turns, "updated": updated })
        })
        .collect();
    Json(serde_json::json!({ "sessions": sessions }))
}

/// GET /api/sessions/{id} — full history of one session.
async fn get_session(State(state): State<SharedState>, Path(id): Path<String>) -> Response {
    match state.sessions.get(&id) {
        Some(s) => Json(serde_json::json!({
            "id": id,
            "system": s.system,
            "messages": s.messages,
        }))
        .into_response(),
        None => error_response(
            StatusCode::NOT_FOUND,
            &format!("no session '{id}'"),
            "invalid_request_error",
        ),
    }
}

/// DELETE /api/sessions/{id} — drop a session entirely.
async fn delete_session(State(state): State<SharedState>, Path(id): Path<String>) -> Response {
    if state.sessions.delete(&id) {
        Json(serde_json::json!({ "ok": true })).into_response()
    } else {
        error_response(
            StatusCode::NOT_FOUND,
            &format!("no session '{id}'"),
            "invalid_request_error",
        )
    }
}

/// POST /api/sessions/{id}/clear — empty the history, keep the session.
async fn clear_session(State(state): State<SharedState>, Path(id): Path<String>) -> Response {
    if state.sessions.clear(&id) {
        Json(serde_json::json!({ "ok": true })).into_response()
    } else {
        error_response(
            StatusCode::NOT_FOUND,
            &format!("no session '{id}'"),
            "invalid_request_error",
        )
    }
}

// ---------- cross-session memory ----------

/// GET /api/memory — list the persistent memory entries.
async fn list_memory(State(state): State<SharedState>) -> Json<serde_json::Value> {
    let entries = state.memory.recall();
    Json(serde_json::json!({ "entries": entries }))
}

/// POST /api/memory — store a new fact outside of a chat turn.
async fn add_memory(
    State(state): State<SharedState>,
    Json(req): Json<serde_json::Value>,
) -> Response {
    let content = req.get("content").and_then(serde_json::Value::as_str).unwrap_or("");
    match state.memory.remember(content) {
        Ok(entry) => (
            StatusCode::CREATED,
            Json(serde_json::json!({ "entry": entry })),
        )
            .into_response(),
        Err(e) => error_response(StatusCode::BAD_REQUEST, &e, "invalid_request_error"),
    }
}

/// DELETE /api/memory/{id} — forget one entry.
async fn delete_memory(State(state): State<SharedState>, Path(id): Path<String>) -> Response {
    match state.memory.forget(&id) {
        Ok(()) => Json(serde_json::json!({ "ok": true })).into_response(),
        Err(e) => error_response(StatusCode::NOT_FOUND, &e, "invalid_request_error"),
    }
}

// ---------- router ----------

/// Build the full API router. Shared by `main` and integration tests.
pub fn router(state: SharedState) -> Router {
    use axum::routing::{get, post};
    use tower_http::trace::TraceLayer;

    Router::new()
        .route("/health", get(health))
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/completions", post(legacy_completions))
        .route("/v1/embeddings", post(embeddings))
        .route("/api/files", get(list_files))
        .route("/api/download", post(download_model))
        .route("/api/load", post(load_model))
        .route("/api/unload", post(unload_model))
        .route("/api/sessions", get(list_sessions))
        .route(
            "/api/sessions/{id}",
            get(get_session).delete(delete_session),
        )
        .route("/api/sessions/{id}/clear", post(clear_session))
        .route("/api/memory", get(list_memory).post(add_memory))
        .route("/api/memory/{id}", axum::routing::delete(delete_memory))
        .route("/v1/agent/runs/{id}/approve", post(agent::approve_run))
        .route("/v1/agent/runs/{id}", axum::routing::delete(agent::cancel_run))
        .layer(tower_http::cors::CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names() -> Vec<String> {
        vec!["get_weather".to_string(), "set_alarm".to_string()]
    }

    #[test]
    fn parse_tool_call_plain_envelope() {
        let text = r#"{"name": "get_weather", "arguments": {"location": "Paris", "days": 3}}"#;
        let (name, args) = parse_tool_call(text, &names(), None).expect("should parse");
        assert_eq!(name, "get_weather");
        let v: serde_json::Value = serde_json::from_str(&args).unwrap();
        assert_eq!(v["location"], "Paris");
        assert_eq!(v["days"], 3);
    }

    #[test]
    fn parse_tool_call_with_code_fence() {
        // Models often wrap the envelope in a code fence.
        let text = "```json\n{\"name\": \"set_alarm\", \"arguments\": {\"time\": \"07:00\"}}\n```";
        let (name, args) = parse_tool_call(text, &names(), None).expect("should parse");
        assert_eq!(name, "set_alarm");
        let v: serde_json::Value = serde_json::from_str(&args).unwrap();
        assert_eq!(v["time"], "07:00");
    }

    #[test]
    fn parse_tool_call_rejects_unknown_name_in_auto() {
        let text = r#"{"name": "launch_missiles", "arguments": {}}"#;
        assert!(parse_tool_call(text, &names(), None).is_none());
    }

    #[test]
    fn parse_tool_call_forced_requires_exact_name() {
        let text = r#"{"name": "set_alarm", "arguments": {}}"#;
        assert!(parse_tool_call(text, &names(), Some("get_weather")).is_none());
        assert!(parse_tool_call(text, &names(), Some("set_alarm")).is_some());
    }

    #[test]
    fn parse_tool_call_rejects_non_object_arguments() {
        let text = r#"{"name": "get_weather", "arguments": "Paris"}"#;
        assert!(parse_tool_call(text, &names(), None).is_none());
    }

    #[test]
    fn parse_tool_call_rejects_prose() {
        assert!(parse_tool_call("I cannot call tools right now.", &names(), None).is_none());
    }

    #[test]
    fn tool_manifest_is_deterministic_and_complete() {
        let tools = vec![
            ToolDef {
                kind: "function".into(),
                function: ToolFunctionDef {
                    name: "get_weather".into(),
                    description: Some("Get the weather".into()),
                    parameters: Some(serde_json::json!({"type": "object"})),
                },
            },
            ToolDef {
                kind: "function".into(),
                function: ToolFunctionDef {
                    name: "set_alarm".into(),
                    description: None,
                    parameters: None,
                },
            },
        ];
        let m1 = tool_manifest(&tools);
        let m2 = tool_manifest(&tools);
        assert_eq!(
            m1, m2,
            "manifest must be deterministic (KV-cache prefix stability)"
        );
        assert!(m1.contains("get_weather"));
        assert!(m1.contains("set_alarm"));
        assert!(m1.contains("Get the weather"));
    }

    #[test]
    fn match_rel_path_resolves_forgivingly() {
        let cands: Vec<String> = vec![
            "LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-Q4_K_M.gguf".to_string(),
            "SmolLM2-135M-Instruct-Q4_K_M.gguf".to_string(),
        ];
        // exact
        assert!(matches!(
            match_rel_path(&cands, "LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-Q4_K_M.gguf"),
            PathMatch::Exact(p) if p == cands[0]
        ));
        // `models/` prefix from copy-pasted hints is tolerated
        assert!(matches!(
            match_rel_path(
                &cands,
                "models/LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-Q4_K_M.gguf"
            ),
            PathMatch::Exact(_)
        ));
        // owner segment omitted
        assert!(matches!(
            match_rel_path(&cands, "LFM3-1.7B-GGUF/LFM3-1.7B-Q4_K_M.gguf"),
            PathMatch::Unique(p) if p == cands[0]
        ));
        // bare file name
        assert!(matches!(
            match_rel_path(&cands, "SmolLM2-135M-Instruct-Q4_K_M.gguf"),
            PathMatch::Exact(_)
        ));
        // nothing
        assert!(matches!(
            match_rel_path(&cands, "nope.gguf"),
            PathMatch::NotFound
        ));
        assert!(matches!(match_rel_path(&cands, ""), PathMatch::NotFound));
    }

    #[test]
    fn match_rel_path_reports_ambiguity() {
        let cands: Vec<String> = vec![
            "org-a/repo/file.gguf".to_string(),
            "org-b/repo/file.gguf".to_string(),
        ];
        match match_rel_path(&cands, "repo/file.gguf") {
            PathMatch::Ambiguous(mut c) => {
                c.sort();
                assert_eq!(c, cands);
            }
            other => panic!("expected Ambiguous, got {other:?}"),
        }
        // same bare name in two places is ambiguous too
        assert!(matches!(
            match_rel_path(&cands, "file.gguf"),
            PathMatch::Ambiguous(_)
        ));
    }

    /// Minimal stand-in for the avatar param relay: accepts ws connections
    /// and collects every text frame a controller (the bridge) pushes.
    async fn fake_relay() -> (std::net::SocketAddr, tokio::sync::broadcast::Receiver<String>) {
        let (tx, _rx) = tokio::sync::broadcast::channel::<String>(16);
        let tx = Arc::new(tx);
        let relay_tx = tx.clone();
        let app = axum::Router::new().fallback(move |ws: axum::extract::ws::WebSocketUpgrade| {
            let tx = relay_tx.clone();
            async move {
                ws.on_upgrade(move |mut socket| async move {
                    while let Some(Ok(msg)) = socket.recv().await {
                        if let axum::extract::ws::Message::Text(t) = msg {
                            let _ = tx.send(t.to_string());
                        }
                    }
                })
            }
        });
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        let rx = tx.subscribe();
        (addr, rx)
    }

    /// Phase D: a configured avatar relay receives the agent loop's
    /// activity cues through the shared voice-crate bridge.
    #[tokio::test]
    async fn relay_activity_pushes_cues_through_the_bridge() {
        let (addr, mut rx) = fake_relay().await;
        let mut state = ApiState::new(Engine::spawn().unwrap(), std::env::temp_dir());

        // Without a relay configured the cue is a silent no-op.
        state.relay_activity("thinking");
        assert!(matches!(
            rx.try_recv(),
            Err(tokio::sync::broadcast::error::TryRecvError::Empty)
        ));

        // Wire the bridge to the fake relay, exactly like main.rs does.
        let bridge = ciel_voice::avatar::spawn(format!("ws://{addr}/"), true);
        state.avatar_tx = Some(bridge.sender());

        state.relay_activity("using_tool");
        let msg = tokio::time::timeout(std::time::Duration::from_secs(5), rx.recv())
            .await
            .expect("bridge must deliver within 5s")
            .expect("relay sender is alive");
        let v: serde_json::Value = serde_json::from_str(&msg).unwrap();
        assert_eq!(
            v,
            serde_json::json!({ "event": { "channel": "ciel", "activity": "using_tool" } })
        );

        // Dropping every sender lets the bridge thread drain and exit.
        state.avatar_tx = None;
        drop(bridge);
    }
}
