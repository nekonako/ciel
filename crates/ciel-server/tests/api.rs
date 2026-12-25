//! HTTP-level tests for the OpenAI-compatible API.
//!
//! Validation tests run without a model. Generation tests are gated behind
//! `CIEL_TEST_MODEL` (a GGUF path); otherwise skipped.

use std::sync::Arc;

use ciel_core::engine::{Engine, ModelConfig};
use ciel_server::api::{self, ApiState};

/// Boot the router on an ephemeral port; returns the base URL.
async fn spawn_server(engine: Engine) -> String {
    let state = Arc::new(ApiState::new(engine, "models"));
    let app = api::router(state);
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    format!("http://{addr}")
}

async fn spawn_unloaded() -> String {
    let engine = Engine::spawn().unwrap();
    spawn_server(engine).await
}

// ---------- no-model validation tests ----------

#[tokio::test]
async fn health_ok() {
    let base = spawn_unloaded().await;
    let resp = reqwest::get(format!("{base}/health")).await.unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["status"], "ok");
}

#[tokio::test]
async fn models_empty_without_model() {
    let base = spawn_unloaded().await;
    let resp = reqwest::get(format!("{base}/v1/models")).await.unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "list");
    assert_eq!(body["data"].as_array().unwrap().len(), 0);
}

#[tokio::test]
async fn load_rejects_non_gguf_names() {
    let base = spawn_unloaded().await;
    let resp = reqwest::Client::new()
        .post(format!("{base}/api/load"))
        .json(&serde_json::json!({ "file": "evil.sh" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
}

#[tokio::test]
async fn load_unknown_file_returns_404() {
    let base = spawn_unloaded().await;
    let resp = reqwest::Client::new()
        .post(format!("{base}/api/load"))
        .json(&serde_json::json!({ "file": "missing.gguf" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 404);
}

#[tokio::test]
async fn unload_without_model_is_ok() {
    let base = spawn_unloaded().await;
    let resp = reqwest::Client::new()
        .post(format!("{base}/api/unload"))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
}

#[tokio::test]
async fn chat_without_model_returns_503_envelope() {
    let base = spawn_unloaded().await;
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({ "messages": [{ "role": "user", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 503);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "server_error");
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("no model"));
}

#[tokio::test]
async fn chat_invalid_json_returns_400_envelope() {
    let base = spawn_unloaded().await;
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body("{not json")
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn chat_empty_messages_returns_400() {
    let base = spawn_unloaded().await;
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({ "messages": [] }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["error"]["type"], "invalid_request_error");
}

#[tokio::test]
async fn chat_invalid_role_returns_400() {
    let base = spawn_unloaded().await;
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({ "messages": [{ "role": "wizard", "content": "hi" }] }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("wizard"));
}

#[tokio::test]
async fn embeddings_without_model_returns_503() {
    let base = spawn_unloaded().await;
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/embeddings"))
        .json(&serde_json::json!({ "input": "hi" }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 503);
}

// ---------- gated model tests ----------

#[tokio::test]
async fn chat_completion_end_to_end() {
    let path = match std::env::var("CIEL_TEST_MODEL") {
        Ok(p) if std::path::Path::new(&p).exists() => p,
        _ => {
            eprintln!("SKIPPED (set CIEL_TEST_MODEL)");
            return;
        }
    };
    let base = {
        let engine = Engine::spawn().unwrap();
        engine
            .load(ModelConfig::new(path).with_defaults())
            .await
            .unwrap();
        spawn_server(engine).await
    };

    // non-streaming
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "messages": [{ "role": "user", "content": "Say ok" }],
            "max_tokens": 16,
            "temperature": 0,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(body["object"], "chat.completion");
    let content = body["choices"][0]["message"]["content"].as_str().unwrap();
    assert!(!content.trim().is_empty());
    assert!(body["usage"]["completion_tokens"].as_u64().unwrap() > 0);

    // streaming
    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&serde_json::json!({
            "messages": [{ "role": "user", "content": "Say ok" }],
            "max_tokens": 8,
            "temperature": 0,
            "stream": true,
        }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let text = resp.text().await.unwrap();
    assert!(
        text.contains("data:"),
        "expected SSE data frames, got: {text}"
    );
    assert!(text.contains("[DONE]"), "expected [DONE] sentinel");
}

#[tokio::test]
async fn embeddings_end_to_end() {
    let path = match std::env::var("CIEL_TEST_MODEL") {
        Ok(p) if std::path::Path::new(&p).exists() => p,
        _ => {
            eprintln!("SKIPPED (set CIEL_TEST_MODEL)");
            return;
        }
    };
    let engine = Engine::spawn().unwrap();
    engine
        .load(ModelConfig::new(path).with_defaults())
        .await
        .unwrap();
    let base = spawn_server(engine).await;

    let resp = reqwest::Client::new()
        .post(format!("{base}/v1/embeddings"))
        .json(&serde_json::json!({ "input": ["hello", "world"] }))
        .send()
        .await
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    let data = body["data"].as_array().unwrap();
    assert_eq!(data.len(), 2);
    for d in data {
        assert_eq!(d["object"], "embedding");
        assert!(!d["embedding"].as_array().unwrap().is_empty());
    }
    assert!(body["usage"]["prompt_tokens"].as_u64().unwrap() > 0);
}

// ---------- tools / response_format validation (no model needed) ----------

async fn post_chat(base: &str, body: serde_json::Value) -> reqwest::Response {
    reqwest::Client::new()
        .post(format!("{base}/v1/chat/completions"))
        .json(&body)
        .send()
        .await
        .unwrap()
}

#[tokio::test]
async fn invalid_tool_type_returns_400() {
    let base = spawn_unloaded().await;
    let resp = post_chat(
        &base,
        serde_json::json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [{ "type": "plugin", "function": { "name": "x" } }],
        }),
    )
    .await;
    assert_eq!(resp.status(), 400);
}

#[tokio::test]
async fn empty_tool_name_returns_400() {
    let base = spawn_unloaded().await;
    let resp = post_chat(
        &base,
        serde_json::json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [{ "type": "function", "function": { "name": "  " } }],
        }),
    )
    .await;
    assert_eq!(resp.status(), 400);
}

#[tokio::test]
async fn duplicate_tool_name_returns_400() {
    let base = spawn_unloaded().await;
    let resp = post_chat(
        &base,
        serde_json::json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [
                { "type": "function", "function": { "name": "f" } },
                { "type": "function", "function": { "name": "f" } },
            ],
        }),
    )
    .await;
    assert_eq!(resp.status(), 400);
}

#[tokio::test]
async fn unknown_tool_choice_returns_400() {
    let base = spawn_unloaded().await;
    let resp = post_chat(
        &base,
        serde_json::json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "tools": [{ "type": "function", "function": { "name": "get_weather" } }],
            "tool_choice": { "function": { "name": "no_such_tool" } },
        }),
    )
    .await;
    assert_eq!(resp.status(), 400);
}

#[tokio::test]
async fn invalid_json_schema_returns_400() {
    let base = spawn_unloaded().await;
    // A bare number is not a usable JSON Schema document.
    let resp = post_chat(
        &base,
        serde_json::json!({
            "messages": [{ "role": "user", "content": "hi" }],
            "response_format": {
                "type": "json_schema",
                "json_schema": { "schema": 42 },
            },
        }),
    )
    .await;
    assert_eq!(resp.status(), 400);
}

// ---------- gated tools / structured-output tests ----------

/// Boot a server with the test model loaded; skip the test when unset.
async fn spawn_loaded() -> Option<String> {
    let path = std::env::var("CIEL_TEST_MODEL").ok()?;
    if !std::path::Path::new(&path).exists() {
        return None;
    }
    let engine = Engine::spawn().unwrap();
    engine
        .load(ModelConfig::new(path).with_defaults())
        .await
        .unwrap();
    Some(spawn_server(engine).await)
}

#[tokio::test]
async fn json_object_mode_end_to_end() {
    let Some(base) = spawn_loaded().await else {
        eprintln!("SKIPPED (set CIEL_TEST_MODEL)");
        return;
    };
    let resp = post_chat(
        &base,
        serde_json::json!({
            "messages": [{ "role": "user", "content": "Return the JSON object {\"ok\": true} and nothing else." }],
            "response_format": { "type": "json_object" },
            "temperature": 0,
            "max_tokens": 64,
        }),
    )
    .await;
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    let content = body["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or_default();
    let parsed: serde_json::Value =
        serde_json::from_str(content.trim()).expect("content must be valid JSON");
    assert!(parsed.is_object(), "expected a JSON object, got {parsed}");
}

#[tokio::test]
async fn forced_tool_call_end_to_end() {
    let Some(base) = spawn_loaded().await else {
        eprintln!("SKIPPED (set CIEL_TEST_MODEL)");
        return;
    };
    let resp = post_chat(
        &base,
        serde_json::json!({
            "messages": [{ "role": "user", "content": "What is the weather like in Paris?" }],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": { "type": "string", "description": "City name" },
                        },
                        "required": ["location"],
                    },
                },
            }],
            "tool_choice": { "function": { "name": "get_weather" } },
            "temperature": 0,
            "max_tokens": 128,
        }),
    )
    .await;
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    let choice = &body["choices"][0];
    assert_eq!(choice["finish_reason"].as_str().unwrap(), "tool_calls");
    assert!(choice["message"]["content"].is_null());
    let calls = choice["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["type"].as_str().unwrap(), "function");
    assert_eq!(
        calls[0]["function"]["name"].as_str().unwrap(),
        "get_weather"
    );
    let args: serde_json::Value =
        serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap())
            .expect("arguments must be a JSON object string");
    assert!(args.is_object());
    assert!(
        args.get("location").is_some(),
        "arguments must include location"
    );
}

#[tokio::test]
async fn auto_tool_call_end_to_end() {
    let Some(base) = spawn_loaded().await else {
        eprintln!("SKIPPED (set CIEL_TEST_MODEL)");
        return;
    };
    // The 0.5B model is not guaranteed to pick the tool; the contract is
    // only that the response is well-formed: either plain content or a
    // parsed tool call — never a half-parsed envelope leaking as text.
    let resp = post_chat(
        &base,
        serde_json::json!({
            "messages": [{ "role": "user", "content": "What is the weather like in Tokyo?" }],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather for a city.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": { "type": "string" },
                        },
                        "required": ["location"],
                    },
                },
            }],
            "temperature": 0,
            "max_tokens": 128,
        }),
    )
    .await;
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    let choice = &body["choices"][0];
    let finish = choice["finish_reason"].as_str().unwrap();
    assert!(finish == "tool_calls" || finish == "stop" || finish == "length");
    if finish == "tool_calls" {
        let calls = choice["message"]["tool_calls"].as_array().unwrap();
        assert_eq!(
            calls[0]["function"]["name"].as_str().unwrap(),
            "get_weather"
        );
        let args: serde_json::Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert!(args.is_object());
    } else {
        assert!(
            choice["message"]["content"].is_string()
                || choice["message"].get("tool_calls").is_none(),
            "expected plain content or no tool_calls, got {choice}"
        );
    }
}

// ---------- multimodal / vision tests ----------

#[tokio::test]
async fn multimodal_payload_is_accepted_and_rejected_when_no_model_or_vision() {
    let base = spawn_unloaded().await;
    // Valid OpenAI multimodal payload parses cleanly (503 because no model
    // is loaded — NOT 400 "invalid JSON body").
    let resp = post_chat(
        &base,
        serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "describe this" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBORw0KGgo=" } }
                ]
            }]
        }),
    )
    .await;
    assert_eq!(resp.status(), 503);
}

#[tokio::test]
async fn remote_provider_vision_routing_and_smart_rejection() {
    use axum::{routing::{get, post}, Json, Router};
    use std::collections::HashMap;
    use std::sync::Mutex;

    let seen_requests: Arc<Mutex<Vec<serde_json::Value>>> = Arc::new(Mutex::new(Vec::new()));
    let seen_clone = seen_requests.clone();

    let mock_app = Router::new()
        .route(
            "/v1/models",
            get(|| async {
                Json(serde_json::json!({
                    "object": "list",
                    "data": [
                        { "id": "vision-model", "capabilities": { "vision": true } },
                        { "id": "text-only-model", "capabilities": { "vision": false } }
                    ]
                }))
            }),
        )
        .route(
            "/v1/chat/completions",
            post(move |Json(body): Json<serde_json::Value>| {
                let seen = seen_clone.clone();
                async move {
                    let step = {
                        let mut g = seen.lock().unwrap();
                        g.push(body.clone());
                        g.len()
                    };
                    // When invoked by the agent loop, step 1 calls read_image on
                    // Cargo.toml? No, on a temp png inside the agent root; step 2
                    // verifies the attached image arrived and returns prose.
                    if body.get("tools").is_some() && step == 1 {
                        return Json(serde_json::json!({
                            "id": "mock-1",
                            "object": "chat.completion",
                            "created": 0,
                            "model": "vision-model",
                            "choices": [{
                                "index": 0,
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [{
                                        "id": "tc_img_1",
                                        "type": "function",
                                        "function": {
                                            "name": "read_image",
                                            "arguments": "{\"path\":\"shot.png\"}"
                                        }
                                    }]
                                },
                                "finish_reason": "tool_calls"
                            }],
                            "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
                        }));
                    }
                    Json(serde_json::json!({
                        "id": "mock-2",
                        "object": "chat.completion",
                        "created": 0,
                        "model": "vision-model",
                        "choices": [{
                            "index": 0,
                            "message": { "role": "assistant", "content": "I see the PNG image." },
                            "finish_reason": "stop"
                        }],
                        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
                    }))
                }
            }),
        );

    let mock_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mock_addr = mock_listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(mock_listener, mock_app).await.unwrap();
    });

    let mut providers_map = HashMap::new();
    providers_map.insert(
        "mock".to_string(),
        ciel_voice::file_config::RemoteProvider {
            base_url: format!("http://{mock_addr}/v1"),
            api_key: Some("test-key".into()),
            api_key_env: None,
            model: Some("vision-model".into()),
        },
    );
    let providers = ciel_server::providers::Providers::new(
        &ciel_voice::file_config::ProviderSection {
            default: Some("mock".into()),
        },
        &providers_map,
    );

    let engine = Engine::spawn().unwrap();
    let mut state = ApiState::new(engine, "models");
    state.providers = providers;
    let app = api::router(Arc::new(state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });

    // 1. Smart rejection: text-only remote model rejects image_url with 400.
    let resp = post_chat(
        &base,
        serde_json::json!({
            "model": "mock/text-only-model",
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "what is this?" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBORw0KGgo=" } }
                ]
            }]
        }),
    )
    .await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("does not support image"));

    // 2. Agent loop + read_image tool attaches the image as an OpenAI image_url part.
    let tmp_dir = std::env::temp_dir().join(format!("ciel-api-vision-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).unwrap();
    std::fs::write(tmp_dir.join("shot.png"), b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").unwrap();

    let resp = post_chat(
        &base,
        serde_json::json!({
            "model": "mock/vision-model",
            "agent": true,
            "stream": false,
            "cwd": tmp_dir.to_string_lossy(),
            "messages": [{ "role": "user", "content": "Inspect shot.png" }]
        }),
    )
    .await;
    assert_eq!(resp.status(), 200);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert_eq!(
        body["choices"][0]["message"]["content"].as_str().unwrap(),
        "I see the PNG image."
    );

    let reqs = seen_requests.lock().unwrap();
    assert_eq!(reqs.len(), 2);
    let last_msgs = reqs[1]["messages"].as_array().unwrap();
    let attached = last_msgs.last().unwrap();
    assert_eq!(attached["role"], "user");
    let parts = attached["content"].as_array().unwrap();
    assert_eq!(parts[1]["type"], "image_url");
    assert!(parts[1]["image_url"]["url"]
        .as_str()
        .unwrap()
        .starts_with("data:image/png;base64,"));

    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[tokio::test]
async fn local_model_without_mmproj_rejects_images_with_400() {
    let Some(base) = spawn_loaded().await else {
        eprintln!("SKIPPED (set CIEL_TEST_MODEL)");
        return;
    };
    let resp = post_chat(
        &base,
        serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [
                    { "type": "text", "text": "what is this?" },
                    { "type": "image_url", "image_url": { "url": "data:image/png;base64,iVBORw0KGgo=" } }
                ]
            }]
        }),
    )
    .await;
    assert_eq!(resp.status(), 400);
    let body: serde_json::Value = resp.json().await.unwrap();
    assert!(body["error"]["message"]
        .as_str()
        .unwrap()
        .contains("does not support image"));
}
