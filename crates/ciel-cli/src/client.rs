//! Thin HTTP client for the ciel-server API (OpenAI-compatible + /api/*).
//!
//! SSE streams are parsed byte-wise so a chunk boundary can never split a
//! multi-byte UTF-8 character: only complete `\n`-terminated lines are
//! converted to strings.

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use tokio::sync::mpsc;

pub struct Client {
    http: reqwest::Client,
    base: String,
}

/// One decoded SSE `data:` payload from the server.
pub enum ServerEvent {
    /// Parsed JSON object (chat chunk, download progress, ...).
    Data(Value),
    /// The stream ended with `data: [DONE]`.
    Done,
}

/// Progress of a `ciel pull` download (SSE `progress` event).
#[derive(Debug)]
pub struct DownloadProgress {
    pub downloaded: u64,
    pub total: u64,
    pub pct: u64,
}

/// Completion of a `ciel pull` download (SSE `done` event).
#[derive(Debug)]
pub struct DownloadDone {
    pub path: String,
    pub bytes: u64,
}

/// Server-reported failure of a download (SSE `error` event).
#[derive(Debug)]
pub struct DownloadError {
    pub message: String,
}

/// One event of a download stream.
#[derive(Debug)]
pub enum DownloadEvent {
    Progress(DownloadProgress),
    Done(DownloadDone),
    Error(DownloadError),
}

/// A loaded-model summary from `GET /health`.
#[derive(Debug)]
pub struct Health {
    pub model: Option<String>,
    pub n_ctx: u64,
}

/// One GGUF file from `GET /api/files`.
#[derive(Debug)]
pub struct LocalFile {
    pub path: String,
    pub size: u64,
    pub modified: i64,
}

/// One stored conversation from `GET /api/sessions`.
#[derive(Debug)]
pub struct SessionInfo {
    pub id: String,
    pub turns: u64,
    pub updated: u64,
}

impl Client {
    pub fn new(base: &str) -> Result<Client> {
        let http = reqwest::Client::builder()
            .user_agent(concat!("ciel-cli/", env!("CARGO_PKG_VERSION")))
            .connect_timeout(std::time::Duration::from_secs(5))
            .build()
            .context("building HTTP client")?;
        Ok(Client {
            http,
            base: base.trim_end_matches('/').to_string(),
        })
    }

    pub fn base(&self) -> &str {
        &self.base
    }

    /// GET /health — liveness + currently loaded model.
    pub async fn health(&self) -> Result<Health> {
        let resp = self.get("/health").await?;
        let v: Value = self.json_ok(resp).await?;
        Ok(Health {
            model: v.get("model").and_then(Value::as_str).map(str::to_string),
            n_ctx: v.get("n_ctx").and_then(Value::as_u64).unwrap_or(0),
        })
    }

    /// GET /api/files — GGUF files in the server's models directory.
    pub async fn files(&self) -> Result<Vec<LocalFile>> {
        let resp = self.get("/api/files").await?;
        let v: Value = self.json_ok(resp).await?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("files").and_then(Value::as_array) {
            for f in arr {
                let path = f.get("path").and_then(Value::as_str).unwrap_or_default();
                out.push(LocalFile {
                    path: path.to_string(),
                    size: f.get("size").and_then(Value::as_u64).unwrap_or(0),
                    modified: f.get("modified").and_then(Value::as_i64).unwrap_or(0),
                });
            }
        }
        Ok(out)
    }

    /// GET /api/sessions — stored conversations, newest activity first.
    pub async fn sessions(&self) -> Result<Vec<SessionInfo>> {
        let resp = self.get("/api/sessions").await?;
        let v: Value = self.json_ok(resp).await?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("sessions").and_then(Value::as_array) {
            for s in arr {
                out.push(SessionInfo {
                    id: s.get("id").and_then(Value::as_str).unwrap_or_default().to_string(),
                    turns: s.get("turns").and_then(Value::as_u64).unwrap_or(0),
                    updated: s.get("updated").and_then(Value::as_u64).unwrap_or(0),
                });
            }
        }
        Ok(out)
    }

    /// DELETE /api/sessions/{id} — drop one stored conversation.
    pub async fn delete_session(&self, id: &str) -> Result<()> {
        let resp = self.delete(&format!("/api/sessions/{id}")).await?;
        self.json_ok(resp).await?;
        Ok(())
    }

    /// GET /v1/models — every model the server can serve. Remote-provider
    /// models carry their provider name in `provider`; their id starts with
    /// the `provider/` prefix the chat router expects.
    pub async fn models(&self) -> Result<Vec<(String, Option<String>)>> {
        let resp = self.get("/v1/models").await?;
        let v: Value = self.json_ok(resp).await?;
        let mut out = Vec::new();
        if let Some(arr) = v.get("data").and_then(Value::as_array) {
            for m in arr {
                if let Some(id) = m.get("id").and_then(Value::as_str) {
                    out.push((
                        id.to_string(),
                        m.get("provider").and_then(Value::as_str).map(str::to_string),
                    ));
                }
            }
        }
        Ok(out)
    }

    /// POST /api/load {file} — load a model file into the engine.
    pub async fn load(&self, file: &str) -> Result<Value> {
        self.load_model(file, None).await
    }

    /// POST /api/load {file, mmproj?} — load a model file, optionally
    /// activating its multimodal projector in the same step.
    pub async fn load_model(&self, file: &str, mmproj: Option<&str>) -> Result<Value> {
        let mut body = json!({ "file": file });
        if let Some(m) = mmproj {
            body["mmproj"] = json!(m);
        }
        let resp = self.post("/api/load", &body).await?;
        self.json_ok(resp).await
    }

    /// POST /api/unload — free the loaded model.
    pub async fn unload(&self) -> Result<()> {
        let resp = self.post("/api/unload", &json!({})).await?;
        self.json_ok(resp).await?;
        Ok(())
    }

    /// POST /v1/chat/completions — returns the SSE receiver of chat chunks.
    pub async fn chat_stream(&self, body: Value) -> Result<mpsc::Receiver<ServerEvent>> {
        let resp = self.post("/v1/chat/completions", &body).await?;
        if !resp.status().is_success() {
            return Err(self.error_response(resp).await);
        }
        Ok(sse_receiver(resp).await)
    }

    /// POST /v1/chat/completions (stream: false) — full reply as one string.
    pub async fn chat_oneshot(&self, body: Value) -> Result<String> {
        let mut body = body;
        body["stream"] = json!(false);
        let resp = self.post("/v1/chat/completions", &body).await?;
        if !resp.status().is_success() {
            return Err(self.error_response(resp).await);
        }
        let v: Value = resp.json().await.context("decoding chat response")?;
        Ok(v.pointer("/choices/0/message/content")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string())
    }

    /// POST /v1/agent/runs/{id}/approve — answer a pending approval gate.
    pub async fn agent_approve(&self, id: &str, approve: bool) -> Result<()> {
        let resp = self
            .post(
                &format!("/v1/agent/runs/{id}/approve"),
                &json!({ "approve": approve }),
            )
            .await?;
        self.json_ok(resp).await?;
        Ok(())
    }

    /// DELETE /v1/agent/runs/{id} — cancel an in-flight agent run.
    pub async fn agent_cancel(&self, id: &str) -> Result<()> {
        let resp = self.delete(&format!("/v1/agent/runs/{id}")).await?;
        self.json_ok(resp).await?;
        Ok(())
    }

    /// POST /api/download {repo, file} — SSE stream of download events.
    pub async fn download(&self, repo: &str, file: &str) -> Result<mpsc::Receiver<DownloadEvent>> {
        let resp = self
            .post("/api/download", &json!({ "repo": repo, "file": file }))
            .await?;
        if !resp.status().is_success() {
            return Err(self.error_response(resp).await);
        }
        let (tx, rx) = mpsc::channel::<DownloadEvent>(64);
        tokio::spawn(async move {
            let mut lines = line_reader(resp).await;
            let mut event = String::new();
            while let Some(line) = lines.recv().await {
                if let Some(ev) = line.strip_prefix("event: ") {
                    event = ev.trim().to_string();
                    continue;
                }
                let Some(data) = line.strip_prefix("data: ") else {
                    continue;
                };
                let Ok(v) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                let ev = match event.as_str() {
                    "progress" => DownloadEvent::Progress(DownloadProgress {
                        downloaded: v.get("downloaded").and_then(Value::as_u64).unwrap_or(0),
                        total: v.get("total").and_then(Value::as_u64).unwrap_or(0),
                        pct: v.get("pct").and_then(Value::as_u64).unwrap_or(0),
                    }),
                    "done" => DownloadEvent::Done(DownloadDone {
                        path: v
                            .get("path")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                        bytes: v.get("bytes").and_then(Value::as_u64).unwrap_or(0),
                    }),
                    _ => DownloadEvent::Error(DownloadError {
                        message: v
                            .get("error")
                            .and_then(Value::as_str)
                            .unwrap_or("unknown error")
                            .to_string(),
                    }),
                };
                if tx.send(ev).await.is_err() {
                    break;
                }
            }
        });
        Ok(rx)
    }

    // ---- helpers ----

    async fn get(&self, path: &str) -> Result<reqwest::Response> {
        let url = format!("{}{}", self.base, path);
        self.http
            .get(&url)
            .send()
            .await
            .map_err(|e| self.transport_error(e))
    }

    async fn post(&self, path: &str, body: &Value) -> Result<reqwest::Response> {
        let url = format!("{}{}", self.base, path);
        self.http
            .post(&url)
            .json(body)
            .send()
            .await
            .map_err(|e| self.transport_error(e))
    }

    async fn delete(&self, path: &str) -> Result<reqwest::Response> {
        let url = format!("{}{}", self.base, path);
        self.http
            .delete(&url)
            .send()
            .await
            .map_err(|e| self.transport_error(e))
    }

    /// Read a JSON body, turning non-2xx into the server's error envelope.
    async fn json_ok(&self, resp: reqwest::Response) -> Result<Value> {
        let status = resp.status();
        if !status.is_success() {
            return Err(self.error_response(resp).await);
        }
        resp.json().await.context("decoding server response")
    }

    /// Best-effort error from a failed response: OpenAI envelope when present.
    async fn error_response(&self, resp: reqwest::Response) -> anyhow::Error {
        let status = resp.status();
        let text = resp.text().await.unwrap_or_default();
        let msg = serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|v| {
                v.pointer("/error/message")
                    .and_then(Value::as_str)
                    .map(str::to_string)
                    .or_else(|| v.get("error").and_then(Value::as_str).map(str::to_string))
            })
            .unwrap_or_else(|| {
                if text.trim().is_empty() {
                    format!("HTTP {status}")
                } else {
                    text.trim().chars().take(300).collect()
                }
            });
        anyhow!("server returned {status}: {msg}")
    }

    /// Friendly message for connection-level failures.
    fn transport_error(&self, e: reqwest::Error) -> anyhow::Error {
        if e.is_connect() {
            anyhow!(
                "cannot reach the ciel server at {} — \n  \
                 start it with `ciel start` (full stack with voice + avatar: `ciel assistant`), \n  \
                 or point this CLI elsewhere: `ciel config set url <URL>` / CIEL_URL",
                self.base
            )
        } else if e.is_timeout() {
            anyhow!("timed out talking to the server at {}", self.base)
        } else {
            anyhow!("request to {} failed: {e}", self.base)
        }
    }
}

/// Read a response body into a channel of complete SSE lines.
///
/// Only `\n`-terminated lines are turned into strings, so multi-byte UTF-8
/// characters split across TCP chunks stay intact (a line is ASCII delimited,
/// so it never cuts a character in half).
async fn line_reader(resp: reqwest::Response) -> mpsc::Receiver<String> {
    use futures_util::StreamExt;
    let (tx, rx) = mpsc::channel::<String>(128);
    tokio::spawn(async move {
        let mut buf: Vec<u8> = Vec::new();
        let mut stream = std::pin::pin!(resp.bytes_stream());
        loop {
            // Drain complete lines already buffered.
            while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=nl).collect();
                let s = String::from_utf8_lossy(&line).trim_end().to_string();
                if !s.is_empty() && tx.send(s).await.is_err() {
                    return; // consumer went away
                }
            }
            match stream.as_mut().next().await {
                Some(Ok(chunk)) => buf.extend_from_slice(&chunk),
                // Stream ended or broke: flush a final unterminated line, stop.
                _ => {
                    if !buf.is_empty() {
                        let s = String::from_utf8_lossy(&buf).trim_end().to_string();
                        if !s.is_empty() && tx.send(s).await.is_err() {
                            return;
                        }
                    }
                    return;
                }
            }
        }
    });
    rx
}

/// Turn a response body into a channel of SSE data payloads.
async fn sse_receiver(resp: reqwest::Response) -> mpsc::Receiver<ServerEvent> {
    let (tx, rx) = mpsc::channel::<ServerEvent>(64);
    tokio::spawn(async move {
        let mut lines = line_reader(resp).await;
        while let Some(line) = lines.recv().await {
            // Keep-alive comments and other SSE fields are ignored.
            let Some(data) = line.strip_prefix("data: ") else {
                continue;
            };
            if data.trim() == "[DONE]" {
                let _ = tx.send(ServerEvent::Done).await;
                break;
            }
            if let Ok(v) = serde_json::from_str::<Value>(data) {
                if tx.send(ServerEvent::Data(v)).await.is_err() {
                    break;
                }
            }
        }
    });
    rx
}
