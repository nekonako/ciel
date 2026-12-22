//! HTTP handlers: OpenAI-compatible endpoints.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    body::Body,
    extract::State,
    http::{header, StatusCode},
    response::{IntoResponse, Response},
    Json, Router,
};
use ciel_core::engine::Engine;
use ciel_core::types::{
    ChatMessage, FinishReason, GenEvent, GenerationParams, GenerationStats, Role,
};
use futures_util::{stream, StreamExt};
use tokio_stream::wrappers::ReceiverStream;

use crate::openai::*;

pub type SharedState = Arc<ApiState>;

pub struct ApiState {
    pub engine: Engine,
}

// ---------- helpers ----------

fn now() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0) as i64
}

fn request_id() -> String {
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

fn error_response(status: StatusCode, message: &str, kind: &'static str) -> Response {
    let body = ErrorResponse {
        error: ErrorBody {
            message: message.to_string(),
            kind,
            code: None,
        },
    };
    (status, Json(body)).into_response()
}

fn sse(data: &str) -> String {
    format!("data: {data}\n\n")
}

/// Parse a JSON request body, mapping failures to an OpenAI-style 400 envelope.
fn parse_json<T: serde::de::DeserializeOwned>(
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
fn clamp_max_tokens(requested: Option<usize>, n_ctx: u32) -> usize {
    requested.unwrap_or(512).min(n_ctx.max(1) as usize)
}

fn build_messages(req: &[ChatMessageReq]) -> std::result::Result<Vec<ChatMessage>, String> {
    req.iter()
        .map(|m| {
            Role::parse(&m.role)
                .map(|role| ChatMessage {
                    role,
                    content: m.content.clone(),
                })
                .ok_or_else(|| format!("invalid role: '{}'", m.role))
        })
        .collect()
}

fn stop_vec(field: Option<StopField>) -> Vec<String> {
    field.map(StopField::into_vec).unwrap_or_default()
}

// ---------- handlers ----------

/// GET /health
pub async fn health() -> impl IntoResponse {
    Json(serde_json::json!({ "status": "ok" }))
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
    let data = if status.loaded {
        vec![ModelCard {
            id: status
                .model_name
                .clone()
                .unwrap_or_else(|| "ciel-local".into()),
            object: "model",
            created: now(),
            root: None,
        }]
    } else {
        vec![]
    };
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
    let req: ChatCompletionRequest = match parse_json(bytes) {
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
    let messages = match build_messages(&req.messages) {
        Ok(m) => m,
        Err(msg) => return error_response(StatusCode::BAD_REQUEST, &msg, "invalid_request_error"),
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
        max_tokens: clamp_max_tokens(req.effective_max_tokens(), status.n_ctx),
        stop: stop_vec(req.stop),
        frequency_penalty: req.frequency_penalty.unwrap_or(0.0),
        presence_penalty: req.presence_penalty.unwrap_or(0.0),
        repeat_penalty: req.repeat_penalty.unwrap_or(1.0),
        use_template: true,
    };
    let name = req.model.unwrap_or_else(|| {
        status
            .model_name
            .clone()
            .unwrap_or_else(|| "ciel-local".into())
    });

    if req.stream.unwrap_or(false) {
        stream_chat(state, name, messages, params, req.stream_options)
    } else {
        one_shot_chat(state, name, messages, params).await
    }
}

async fn one_shot_chat(
    state: SharedState,
    name: String,
    messages: Vec<ChatMessage>,
    params: GenerationParams,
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

    let resp = ChatCompletionResponse {
        id,
        object: "chat.completion",
        created,
        model: name,
        choices: vec![ChatChoice {
            index: 0,
            message: ChatMessageResp {
                role: "assistant",
                content: text,
            },
            finish_reason: map_finish(finish),
        }],
        usage: usage_from(stats.as_ref()),
    };
    Json(resp).into_response()
}

fn stream_chat(
    state: SharedState,
    name: String,
    messages: Vec<ChatMessage>,
    params: GenerationParams,
    stream_options: Option<StreamOptions>,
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

    let mut first = true;
    let stream = ReceiverStream::new(rx).flat_map(move |ev| {
        let mut out: Vec<Result<String, axum::BoxError>> = Vec::new();
        match ev {
            GenEvent::Token { piece } => {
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
                let usage = if include_usage {
                    Some(usage_from(Some(&stats)))
                } else {
                    None
                };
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
    let messages = vec![ChatMessage {
        role: Role::User,
        content: req.prompt,
    }];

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
        .layer(tower_http::cors::CorsLayer::permissive())
        .layer(TraceLayer::new_for_http())
        .with_state(state)
}
