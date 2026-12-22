//! Minimal OpenAI-compatible HTTP client for the ciel-server API.
//!
//! Only the endpoints the chat UI needs are implemented:
//! * `GET  /v1/models`           — list served model ids
//! * `POST /v1/chat/completions` — streaming chat over SSE

use futures_util::StreamExt;
use serde::{Deserialize, Serialize};

/// A chat message as understood by the OpenAI-compatible API.
#[derive(Clone, Debug, Serialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
}

#[derive(Serialize)]
struct ChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    stream: bool,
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
struct StreamChunk {
    #[serde(default)]
    choices: Vec<Choice>,
}

#[derive(Deserialize)]
struct Choice {
    delta: Delta,
}

#[derive(Deserialize)]
struct Delta {
    content: Option<String>,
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

/// Stream a chat completion, invoking `on_delta` for every content chunk.
/// Returns the full assistant text once the stream ends.
pub async fn stream_chat(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    messages: &[ChatMessage],
    mut on_delta: impl FnMut(String),
) -> Result<String, String> {
    let url = format!("{}/v1/chat/completions", base_url.trim_end_matches('/'));
    let resp = client
        .post(&url)
        .json(&ChatRequest { model, messages, stream: true })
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
            }
        }
    }
    Ok(full)
}
