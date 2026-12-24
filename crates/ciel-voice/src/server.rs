//! The LLM brain: a running **ciel-server** reached over its OpenAI-compatible
//! HTTP API. The voice pipeline no longer embeds an engine: one model instance
//! on the server is shared by voice, CLI and the avatar page, and every
//! channel carries the same conversation through server-side sessions
//! (`"session"` on `/v1/chat/completions`).
//!
//! Streaming works like this: [`ServerBrain::start_stream`] issues the
//! chat request (called from the pipeline thread via its tokio runtime),
//! and [`SseStream::next_piece`] pulls one answer fragment at a time, also
//! through the same runtime. Never call these from inside an async context —
//! they block on the caller's thread.

use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use futures_util::{Stream, StreamExt};
use serde_json::{json, Value};

/// Connection to the LLM server plus the conversation session every
/// channel shares.
#[derive(Clone)]
pub struct ServerBrain {
    http: reqwest::Client,
    url: String,
    session: String,
}

impl ServerBrain {
    /// `base_url` is the server root, e.g. `http://127.0.0.1:8080`.
    /// `session` is the shared conversation id (see ciel-server sessions).
    pub fn new(base_url: &str, session: &str) -> Result<Self> {
        let url = base_url.trim().trim_end_matches('/').to_string();
        if url.is_empty() {
            return Err(anyhow!("empty server URL"));
        }
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            // A stalled tunnel (SSH forward that silently dies mid-stream)
            // must not wedge the pipeline thread forever: fail the request
            // when no bytes arrive for this long. Long gaps *between* SSE
            // chunks are fine — the timeout resets on every read.
            .read_timeout(Duration::from_secs(120))
            .build()
            .context("building HTTP client")?;
        Ok(Self {
            http,
            url,
            session: session.to_string(),
        })
    }

    pub fn url(&self) -> &str {
        &self.url
    }

    pub fn session(&self) -> &str {
        &self.session
    }

    /// `GET /health` — `Some(model name)` when a model is loaded, `None`
    /// when the server is reachable but idle.
    pub async fn health(&self) -> Result<Option<String>> {
        let resp = self
            .http
            .get(format!("{}/health", self.url))
            .send()
            .await
            .with_context(|| format!("cannot reach ciel-server at {}", self.url))?;
        let v: Value = resp.json().await.context("reading /health")?;
        Ok(v.get("model")
            .and_then(Value::as_str)
            .map(str::to_string)
            .filter(|m| !m.is_empty()))
    }

    /// Open a streaming chat. Returns an [`SseStream`] whose `next_piece`
    /// yields answer fragments. `stream` is boxed because the concrete
    /// `reqwest::Response` stream type is not nameable.
    pub async fn start_stream(
        &self,
        system: &str,
        question: &str,
        max_tokens: usize,
    ) -> Result<SseStream> {
        let body = json!({
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": question },
            ],
            "session": self.session,
            "stream": true,
            "max_tokens": max_tokens,
        });
        let resp = self
            .http
            .post(format!("{}/v1/chat/completions", self.url))
            .json(&body)
            .send()
            .await
            .with_context(|| format!("chat request to {} failed", self.url))?;
        let status = resp.status();
        if !status.is_success() {
            let text = resp.text().await.unwrap_or_default();
            return Err(anyhow!("server returned {status}: {}", text.trim()));
        }
        let stream: BoxStream = Box::pin(resp.bytes_stream());
        Ok(SseStream {
            stream: Some(stream),
            buf: Vec::new(),
            done: false,
        })
    }

    /// One-shot question (no streaming) — used by `ciel-voice selftest`.
    pub async fn ask(&self, system: &str, question: &str, max_tokens: usize) -> Result<String> {
        let body = json!({
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": question },
            ],
            "session": self.session,
            "max_tokens": max_tokens,
        });
        let resp = self
            .http
            .post(format!("{}/v1/chat/completions", self.url))
            .json(&body)
            .send()
            .await
            .with_context(|| format!("chat request to {} failed", self.url))?;
        let status = resp.status();
        let v: Value = resp.json().await.context("reading chat response")?;
        if !status.is_success() {
            return Err(anyhow!(
                "server returned {status}: {}",
                v.pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("?")
            ));
        }
        v.pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .map(str::to_string)
            .ok_or_else(|| anyhow!("response had no message content"))
    }
}

type BoxStream =
    std::pin::Pin<Box<dyn Stream<Item = Result<bytes::Bytes, reqwest::Error>> + Unpin + Send>>;

/// Incremental SSE reader over a streaming chat response.
pub struct SseStream {
    stream: Option<BoxStream>,
    /// Raw bytes received but not yet split into complete events.
    buf: Vec<u8>,
    done: bool,
}

impl SseStream {
    /// Next answer fragment, blocking on `rt` until one arrives or the
    /// stream ends (`None`). Network/protocol errors surface as `Err`.
    pub fn next_piece(&mut self, rt: &tokio::runtime::Runtime) -> Option<Result<String>> {
        if self.done {
            return None;
        }
        let stream = self.stream.as_mut()?;
        let buf = &mut self.buf;
        let done = &mut self.done;
        rt.block_on(async {
            loop {
                if let Some(ev) = pop_event(buf) {
                    if ev.trim() == "[DONE]" {
                        *done = true;
                        return None;
                    }
                    if let Some(piece) = event_content(&ev) {
                        if !piece.is_empty() {
                            return Some(Ok(piece));
                        }
                    }
                    continue;
                }
                match stream.next().await {
                    Some(Ok(chunk)) => buf.extend_from_slice(&chunk),
                    Some(Err(e)) => {
                        *done = true;
                        return Some(Err(anyhow!(e)));
                    }
                    None => {
                        // Server closed without a trailing blank line: make
                        // sure a final event still in the buffer is parsed.
                        if !buf.is_empty() {
                            let rest = std::mem::take(buf);
                            if let Some(piece) = flush_content(&rest) {
                                *done = true;
                                return Some(Ok(piece));
                            }
                        }
                        *done = true;
                        return None;
                    }
                }
            }
        })
    }
}

/// Remove one complete SSE event (terminated by a blank line) and return its
/// joined `data:` payload.
fn pop_event(buf: &mut Vec<u8>) -> Option<String> {
    let pos = buf.windows(2).position(|w| w == b"\n\n")?;
    let event: Vec<u8> = buf.drain(..=pos + 1).collect();
    Some(data_lines(&String::from_utf8_lossy(&event)))
}

/// Same as [`pop_event`] for a trailing event without its closing blank line.
fn flush_content(buf: &[u8]) -> Option<String> {
    let ev = data_lines(&String::from_utf8_lossy(buf));
    if ev.trim() == "[DONE]" || ev.trim().is_empty() {
        return None;
    }
    event_content(&ev)
}

fn data_lines(event: &str) -> String {
    event
        .lines()
        .filter_map(|l| l.strip_prefix("data:"))
        .map(str::trim)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Extract `choices[0].delta.content` from one event payload.
fn event_content(ev: &str) -> Option<String> {
    let v: Value = serde_json::from_str(ev.trim()).ok()?;
    v.pointer("/choices/0/delta/content")
        .and_then(Value::as_str)
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pop_event_splits_on_blank_line() {
        let mut buf = b"data: {\"a\": 1}\n\ndata: {\"b\": 2}\n\npartial".to_vec();
        assert_eq!(pop_event(&mut buf).unwrap(), "{\"a\": 1}");
        assert_eq!(pop_event(&mut buf).unwrap(), "{\"b\": 2}");
        assert_eq!(buf, b"partial");
        assert_eq!(pop_event(&mut buf), None);
    }

    #[test]
    fn event_content_reads_delta() {
        let ev = "{\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}";
        assert_eq!(event_content(ev).unwrap(), "hello");
        assert_eq!(event_content("{\"choices\":[]}"), None);
        assert_eq!(event_content("not json"), None);
    }

    #[test]
    fn flush_handles_trailing_event() {
        // A complete JSON event still buffered when the stream closed without
        // its trailing blank line still yields its content piece.
        let ev = b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"}}]}";
        assert_eq!(flush_content(ev).unwrap(), "hi");
        // [DONE] and empty payloads just end the stream.
        assert_eq!(flush_content(b"data: [DONE]"), None);
        assert_eq!(flush_content(b""), None);
        // A truncated (mid-JSON) event is dropped, never passed through raw:
        // next_piece flushes on stream close, and echoing garbage to the TTS
        // would be worse than losing the tail of a cut-off response.
        assert_eq!(
            flush_content(b"data: {\"choices\":[{\"delta\":{\"cont"),
            None
        );
    }
}
