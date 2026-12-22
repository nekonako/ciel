//! Minimal OpenAI-compatible HTTP client for the ciel-server API.
//!
//! Endpoints used by the chat UI:
//! * `GET  /v1/models`            — list served model ids
//! * `GET  /health`               — server status + context size (token meter)
//! * `POST /v1/chat/completions`  — streaming chat over SSE
//!
//! Plus the public Hugging Face API for the model hub dropdown:
//! * `GET https://huggingface.co/api/models?search=…`            — model search
//! * `GET https://huggingface.co/api/models/{id}/tree/main`      — file list

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};

/// A chat message as understood by the OpenAI-compatible API.
#[derive(Clone, Debug, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

/// Sampling / generation knobs mirrored from the configuration panel.
/// Every field is optional — `None` leaves the server default in place.
#[derive(Default, Clone, Copy)]
pub struct GenParams {
    pub temperature: Option<f32>,
    pub top_k: Option<i32>,
    pub top_p: Option<f32>,
    pub max_tokens: Option<usize>,
    pub repeat_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    /// Sent for forward compatibility; the server ignores it until wired.
    pub min_p: Option<f32>,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
    stream_options: Option<StreamOptions>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    repeat_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    min_p: Option<f32>,
}

#[derive(Serialize)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Deserialize)]
struct ModelsResponse {
    data: Vec<ModelEntry>,
}

#[derive(Deserialize)]
struct ModelEntry {
    id: String,
}

#[derive(Deserialize)]
struct HealthResponse {
    #[serde(default)]
    model: Option<String>,
    #[serde(default)]
    n_ctx: u32,
}

#[derive(Deserialize)]
struct StreamChunk {
    #[serde(default)]
    choices: Vec<Choice>,
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct Choice {
    delta: Delta,
}

#[derive(Deserialize)]
struct Delta {
    content: Option<String>,
}

/// Token accounting for one generation (sent in the final SSE chunk when
/// `stream_options.include_usage` is set).
#[derive(Clone, Copy, Debug)]
pub struct UsageInfo {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
}

#[derive(Deserialize)]
struct Usage {
    #[serde(default)]
    prompt_tokens: usize,
    #[serde(default)]
    completion_tokens: usize,
}

/// A model hit from the Hugging Face search API.
#[derive(Clone, Debug, Deserialize)]
pub struct HubModel {
    pub id: String,
    #[serde(default)]
    pub downloads: u64,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// One file in a Hugging Face repo tree (used to list GGUF quants).
#[derive(Clone, Debug, Deserialize)]
pub struct HubFile {
    pub path: String,
    #[serde(default)]
    pub size: Option<u64>,
}

/// Fetch the list of model ids the server currently serves.
pub async fn list_models(client: &reqwest::Client, base_url: &str) -> Result<Vec<String>, String> {
    let url = format!("{}/v1/models", base_url.trim_end_matches('/'));
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("{url}: {e}"))?;
    let status = resp.status();
    let body = resp.text().await.map_err(|e| e.to_string())?;
    if !status.is_success() {
        return Err(format!("GET {url} -> HTTP {status}: {body}"));
    }
    let parsed: ModelsResponse =
        serde_json::from_str(&body).map_err(|e| format!("bad /v1/models payload: {e}"))?;
    Ok(parsed.data.into_iter().map(|m| m.id).collect())
}

/// Fetch server health: served model name + context window size.
/// A missing/failed payload degrades to `(None, 0)` — the meter just shows 0.
pub async fn health(
    client: &reqwest::Client,
    base_url: &str,
) -> Result<(Option<String>, usize), String> {
    let url = format!("{}/health", base_url.trim_end_matches('/'));
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("{url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("GET {url} -> HTTP {}", resp.status()));
    }
    let parsed: HealthResponse = resp
        .json()
        .await
        .map_err(|e| format!("bad /health payload: {e}"))?;
    Ok((parsed.model, parsed.n_ctx as usize))
}

/// One GGUF file downloaded into the server's models directory.
#[derive(Clone, Debug, Deserialize)]
pub struct LocalFile {
    /// Path relative to the models directory, '/'-separated.
    pub path: String,
    pub size: u64,
    pub modified: i64,
}

/// Fetch the GGUF files present in the server's models directory.
pub async fn list_local_files(
    client: &reqwest::Client,
    base_url: &str,
) -> Result<Vec<LocalFile>, String> {
    let url = format!("{}/api/files", base_url.trim_end_matches('/'));
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("{url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("GET {url} -> HTTP {}", resp.status()));
    }
    #[derive(Deserialize)]
    struct Resp {
        files: Vec<LocalFile>,
    }
    let parsed: Resp = resp
        .json()
        .await
        .map_err(|e| format!("bad /api/files payload: {e}"))?;
    Ok(parsed.files)
}

/// POST /api/unload — free the model the server currently serves.
pub async fn unload(client: &reqwest::Client, base_url: &str) -> Result<(), String> {
    let url = format!("{}/api/unload", base_url.trim_end_matches('/'));
    let resp = client
        .post(&url)
        .send()
        .await
        .map_err(|e| format!("{url}: {e}"))?;
    if resp.status().is_success() {
        Ok(())
    } else {
        Err(format!("POST {url} -> HTTP {}", resp.status()))
    }
}

/// Stream a chat completion, invoking `on_delta` for every content chunk and
/// `on_usage` once the server reports token usage. Returns the full assistant
/// text once the stream ends.
pub async fn stream_chat(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    messages: &[ChatMessage],
    params: &GenParams,
    mut on_delta: impl FnMut(String),
    mut on_usage: impl FnMut(UsageInfo),
) -> Result<String, String> {
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let req = ChatRequest {
        model,
        messages,
        stream: true,
        stream_options: Some(StreamOptions { include_usage: true }),
        temperature: params.temperature,
        top_k: params.top_k,
        top_p: params.top_p,
        max_tokens: params.max_tokens,
        repeat_penalty: params.repeat_penalty,
        presence_penalty: params.presence_penalty,
        min_p: params.min_p,
    };
    let resp = client
        .post(&url)
        .json(&req)
        .send()
        .await
        .map_err(|e| format!("{url}: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(format!("POST {url} -> HTTP {status}: {body}"));
    }

    let mut stream = resp.bytes_stream();
    let mut buf: Vec<u8> = Vec::new();
    let mut full = String::new();

    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| e.to_string())?;
        buf.extend_from_slice(&chunk);

        // Process every complete SSE event ("\n\n"-delimited). Buffering on
        // bytes (not chars) keeps multi-byte UTF-8 safe across chunk borders.
        while let Some(pos) = buf.windows(2).position(|w| w == b"\n\n") {
            let event = String::from_utf8_lossy(&buf[..pos]).into_owned();
            buf.drain(..pos + 2);

            for line in event.lines() {
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                if data.trim() == "[DONE]" {
                    return Ok(full);
                }
                // Ignore keep-alive comments and anything that is not a chunk.
                let Ok(chunk) = serde_json::from_str::<StreamChunk>(data) else {
                    continue;
                };
                if let Some(content) = chunk.choices.first().and_then(|c| c.delta.content.as_ref())
                {
                    full.push_str(content);
                    on_delta(content.clone());
                }
                if let Some(u) = chunk.usage {
                    on_usage(UsageInfo {
                        prompt_tokens: u.prompt_tokens,
                        completion_tokens: u.completion_tokens,
                    });
                }
            }
        }
    }
    Ok(full)
}

/// Results returned per Hugging Face hub page (prev/next paging via `skip`).
pub const HUB_PAGE_SIZE: usize = 18;

/// Search Hugging Face for GGUF model repos (public API, CORS-friendly).
/// An empty query returns trending GGUF repos sorted by downloads;
/// `page` selects which HUB_PAGE_SIZE-sized page to fetch.
pub async fn hf_search(
    client: &reqwest::Client,
    query: &str,
    page: usize,
) -> Result<Vec<HubModel>, String> {
    let q = urlencoding::encode(query.trim());
    let skip = page * HUB_PAGE_SIZE;
    let url = if q.is_empty() {
        format!(
            "https://huggingface.co/api/models?library=gguf&sort=downloads&limit={HUB_PAGE_SIZE}&skip={skip}"
        )
    } else {
        format!(
            "https://huggingface.co/api/models?search={q}&library=gguf&sort=downloads&limit={HUB_PAGE_SIZE}&skip={skip}"
        )
    };
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("{url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("GET {url} -> HTTP {}", resp.status()));
    }
    resp.json().await.map_err(|e| format!("bad HF payload: {e}"))
}

/// List files in a Hugging Face repo's `main` branch (recursive).
pub async fn hf_files(client: &reqwest::Client, repo_id: &str) -> Result<Vec<HubFile>, String> {
    let url = format!("https://huggingface.co/api/models/{repo_id}/tree/main?recursive=true");
    let resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("{url}: {e}"))?;
    if !resp.status().is_success() {
        return Err(format!("GET {url} -> HTTP {}", resp.status()));
    }
    resp.json().await.map_err(|e| format!("bad HF tree payload: {e}"))
}
