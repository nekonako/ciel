//! The autonomous agent loop behind `POST /v1/agent/run`.
//!
//! A chat completion answers once and hands `tool_calls` back to the caller.
//! An agent needs the full cycle — model → tool → observe → model — to run
//! without a client in the loop. Following the "one brain" architecture the
//! loop lives **server-side**: tools execute where the repo is (the agent
//! root, the server's cwd unless the request overrides it), and every client
//! (CLI, voice, avatar page) consumes the same run through one SSE stream of
//! typed [`AgentEvent`]s.
//!
//! # Flow
//!
//! 1. `POST /v1/agent/run { task, cwd?, model?, max_steps?, ... }` registers
//!    a run in [`AgentRegistry`] and returns an SSE stream.
//! 2. Each step generates one assistant turn — streamed token-by-token when
//!    the local engine drives it, whole when a remote provider does — and
//!    parses a `{"name": ..., "arguments": {...}}` envelope out of it
//!    (tolerant: fences and stray text are stripped, see
//!    [`crate::api::parse_tool_call`]).
//! 3. An envelope becomes a [`ToolCallRec`]; unless `auto_approve` is on, the
//!    run pauses on `awaiting_approval` until the client answers
//!    `POST /v1/agent/runs/{id}/approve`.
//! 4. The tool executes inside the agent root (paths that escape it are
//!    rejected), and its output is fed back as a `role: "tool"` message.
//! 5. Plain prose with no envelope ends the run (`done`); the step budget,
//!    cancellation (`DELETE /v1/agent/runs/{id}` or a dropped stream) and
//!    generation errors also end it.
//!
//! # Model routing
//!
//! The loop is model-agnostic. An explicit (or configured-default) remote
//! model from `ciel.toml [providers.*]` drives the steps with native
//! OpenAI `tools` — with an envelope-in-content fallback for providers that
//! cannot call tools natively. Otherwise the local engine runs the loop and
//! the envelope protocol from [`crate::api::tool_manifest`] is injected into
//! the system prompt. Small local models are honest about it: the grammar
//! and manifest machinery mitigates bad JSON, but a 0.5B model will still
//! wander — that is a model problem, not a loop problem.
//!
//! Phase A tools are strictly **read-only** (`read_file`, `list_dir`,
//! `search`, `git_status`, `git_diff`), so `auto_approve` defaults to true.
//! Write tools and the approval-by-default policy land with Phase C.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::{
    body::Body,
    extract::{Path as AxumPath, State},
    http::{StatusCode, header},
    response::{IntoResponse, Response},
};
use ciel_core::types::{ChatMessage, GenEvent, GenerationParams, Role};
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::{mpsc, oneshot, watch};
use tokio_stream::wrappers::ReceiverStream;

use crate::api::{
    SharedState, clamp_max_tokens, error_response, now, parse_json, parse_tool_call, request_id,
    sse, tool_call_id, tool_manifest,
};
use crate::openai::{
    ChatChoice, ChatCompletionChunk, ChatCompletionRequest, ChatCompletionResponse, ChatMessageResp,
    ChunkChoice, ChunkDelta, ToolDef, ToolFunctionDef, Usage,
};
use crate::providers::Resolved;
use crate::sessions::SessionTurn;

/// Assistant turns generated per run before it gives up.
const DEFAULT_MAX_STEPS: usize = 16;
const MAX_STEPS_CAP: usize = 64;

/// Per-tool output ceilings — the context window is a shared resource.
const READ_BYTE_CAP: usize = 64 * 1024;
const READ_LINE_DEFAULT: usize = 400;
const SEARCH_MATCH_CAP: usize = 200;
const SEARCH_BYTE_CAP: usize = 32 * 1024;
const GIT_BYTE_CAP: usize = 32 * 1024;
const LIST_CAP: usize = 500;
/// Tool output is echoed to the SSE stream capped; the model gets the full
/// (tool-capped) output either way.
const EVENT_TEXT_CAP: usize = 4096;
/// Files larger than this are never content-searched.
const SEARCH_FILE_CAP: usize = 2 * 1024 * 1024;

const AGENT_SYSTEM_PROMPT: &str = "\
You are Ciel, a coding agent working in the user's repository.
Investigate before answering: use the tools to read files, list directories and search the codebase instead of guessing.
Call one tool at a time and keep arguments precise.
When you have the final answer, reply in plain prose — no JSON envelope.";

/// Chat turns that run through the agent loop get an assistant-first persona:
/// the repo tools are there when the question needs them, invisible otherwise.
const CHAT_SYSTEM_PROMPT: &str = "\
You are Ciel, the user's assistant.
You have tools to inspect the user's repository — read files, list directories, search the codebase, check git state.
Use them whenever a question involves files or code; answer directly otherwise and never invent file contents.
Call one tool at a time and keep arguments precise.
Narrate briefly: before starting and between tool batches, say in one short sentence what you are doing and why — the user watches your activity live and should never be left guessing.
Work efficiently: you have a limited step budget, so prefer targeted reads over broad exploration, skip obviously irrelevant files, and always keep the last step for the final answer. If you are warned that steps are running low, stop exploring and answer with what you have.
When you have the answer, reply in plain prose — no JSON envelope.";

// ---------- request ----------

#[derive(Debug, Deserialize)]
pub struct AgentRunRequest {
    /// What the agent should accomplish (the user message that starts it).
    pub task: String,
    /// Extra system instructions appended to the agent prompt.
    #[serde(default)]
    pub system: Option<String>,
    /// Remote model (`provider/model-id` or a configured default); absent =
    /// the local engine must have a model loaded.
    #[serde(default)]
    pub model: Option<String>,
    /// Working root for the file tools (default: the server's cwd).
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub max_steps: Option<usize>,
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Phase A: every tool is read-only, so runs auto-approve by default.
    /// Phase C flips this once write tools exist.
    #[serde(default)]
    pub auto_approve: Option<bool>,
    /// Shared session to read history from and record the final answer into.
    #[serde(default)]
    pub session: Option<String>,
}

#[derive(Debug)]
struct RunConfig {
    task: String,
    system: Option<String>,
    cwd: PathBuf,
    n_ctx: u32,
    max_steps: usize,
    temperature: f32,
    auto_approve: bool,
    /// `(session id, history budget)` — recorded on a final answer.
    session: Option<(String, usize)>,
    /// Chat turns (`agent: true` on a chat completion) get the assistant
    /// persona instead of the coding-agent prompt.
    chat_mode: bool,
}

fn clamp_steps(n: Option<usize>) -> usize {
    n.unwrap_or(DEFAULT_MAX_STEPS).clamp(1, MAX_STEPS_CAP)
}

// ---------- events ----------

/// One SSE frame of a run. Clients render these; the avatar relay will too
/// (Phase D: activity events drive the face).
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    RunStart {
        id: String,
        model: String,
        cwd: String,
        tools: Vec<String>,
        max_steps: usize,
        auto_approve: bool,
    },
    /// An assistant turn is being generated.
    Step {
        n: usize,
    },
    /// Assistant prose delta (final answer, or the model thinking out loud).
    Text {
        text: String,
    },
    ToolCall {
        name: String,
        arguments: serde_json::Value,
    },
    AwaitingApproval {
        name: String,
        arguments: serde_json::Value,
    },
    Approval {
        approved: bool,
    },
    ToolResult {
        name: String,
        ok: bool,
        content: String,
        truncated: bool,
        duration_ms: u64,
    },
    Done {
        steps: usize,
        /// `"answer" | "max_steps" | "canceled" | "error"`.
        finish: &'static str,
    },
    Error {
        message: String,
    },
}

// ---------- conversation plumbing ----------

/// A tool call on an assistant turn. `arguments` is the JSON object as a
/// string (the envelope wire format).
#[derive(Debug, Clone)]
struct ToolCallRec {
    id: String,
    name: String,
    arguments: String,
}

/// One message of the loop's working conversation. The remote backend needs
/// OpenAI-shaped `tool_calls`/`tool_call_id`; the local engine gets them
/// flattened into envelope text (see [`local_messages`]).
#[derive(Debug, Clone)]
struct AgentMsg {
    role: Role,
    content: String,
    tool_call_id: Option<String>,
    tool_calls: Vec<ToolCallRec>,
}

impl AgentMsg {
    fn system(content: String) -> Self {
        Self { role: Role::System, content, tool_call_id: None, tool_calls: vec![] }
    }
    fn user(content: String) -> Self {
        Self { role: Role::User, content, tool_call_id: None, tool_calls: vec![] }
    }
    fn assistant(content: String, tool_calls: Vec<ToolCallRec>) -> Self {
        Self { role: Role::Assistant, content, tool_call_id: None, tool_calls }
    }
    fn tool(call_id: String, content: String) -> Self {
        Self { role: Role::Tool, content, tool_call_id: Some(call_id), tool_calls: vec![] }
    }
}

/// Render the conversation for the local engine: an assistant turn that
/// carries a call becomes the envelope text the model was trained to emit,
/// so history stays consistent with what the model just produced.
fn local_messages(msgs: &[AgentMsg]) -> Vec<ChatMessage> {
    msgs.iter()
        .map(|m| {
            let content = if m.tool_calls.is_empty() {
                m.content.clone()
            } else {
                let c = &m.tool_calls[0];
                serde_json::json!({
                    "name": c.name,
                    "arguments": serde_json::from_str::<serde_json::Value>(&c.arguments)
                        .unwrap_or(serde_json::json!({})),
                })
                .to_string()
            };
            ChatMessage { role: m.role, content }
        })
        .collect()
}

/// Render the conversation for a remote OpenAI-compatible provider: native
/// `tool_calls` on the assistant turn, `tool_call_id` on tool results.
fn remote_messages(msgs: &[AgentMsg]) -> Vec<serde_json::Value> {
    msgs.iter()
        .map(|m| {
            let mut o = serde_json::json!({ "role": m.role.as_str(), "content": m.content });
            if !m.tool_calls.is_empty() {
                o["tool_calls"] = serde_json::Value::Array(
                    m.tool_calls
                        .iter()
                        .map(|c| {
                            serde_json::json!({
                                "id": c.id,
                                "type": "function",
                                "function": { "name": c.name, "arguments": c.arguments },
                            })
                        })
                        .collect(),
                );
            }
            if let Some(id) = &m.tool_call_id {
                o["tool_call_id"] = serde_json::json!(id);
            }
            o
        })
        .collect()
}

// ---------- built-in tools (phase A: read-only) ----------

pub struct BuiltinTool {
    pub name: &'static str,
    pub description: &'static str,
    pub parameters: serde_json::Value,
}

pub fn builtin_tools() -> Vec<BuiltinTool> {
    vec![
        BuiltinTool {
            name: "read_file",
            description: "Read a text file inside the agent root. Returns at most 400 lines \
                (default) and 64 KiB; use `offset` and `limit_lines` for larger files.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "file path relative to the agent root" },
                    "offset": { "type": "integer", "description": "0-based line offset to start from" },
                    "limit_lines": { "type": "integer", "description": "maximum number of lines to return" },
                },
                "required": ["path"],
            }),
        },
        BuiltinTool {
            name: "list_dir",
            description: "List the entries of a directory inside the agent root \
                (directories end with '/'). At most 500 entries.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "directory path (default: the agent root)" },
                },
            }),
        },
        BuiltinTool {
            name: "search",
            description: "Search file contents under a directory for a substring \
                (case-insensitive by default). Skips .git/target/node_modules and binary files. \
                Returns `path:line: snippet` matches, at most 200.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string" },
                    "path": { "type": "string", "description": "directory to search (default: the agent root)" },
                    "ignore_case": { "type": "boolean" },
                },
                "required": ["query"],
            }),
        },
        BuiltinTool {
            name: "git_status",
            description: "Show the git status of the agent root (branch, staged, unstaged, untracked).",
            parameters: serde_json::json!({ "type": "object", "properties": {} }),
        },
        BuiltinTool {
            name: "git_diff",
            description: "Show the git diff of the agent root. Set `cached` for staged \
                changes, `path` to limit to one file.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "cached": { "type": "boolean" },
                    "path": { "type": "string" },
                },
            }),
        },
    ]
}

fn tool_defs() -> Vec<ToolDef> {
    builtin_tools()
        .into_iter()
        .map(|t| ToolDef {
            kind: "function".to_string(),
            function: ToolFunctionDef {
                name: t.name.to_string(),
                description: Some(t.description.to_string()),
                parameters: Some(t.parameters),
            },
        })
        .collect()
}

/// Outcome of one tool execution. `content` goes to the model in full (the
/// tool enforces its own cap); `truncated` flags that the cap bit.
#[derive(Debug, Clone)]
pub struct ToolExec {
    pub ok: bool,
    pub content: String,
    pub truncated: bool,
}

fn err(msg: &str) -> ToolExec {
    ToolExec { ok: false, content: msg.to_string(), truncated: false }
}

/// Join a tool-supplied path to the agent root and make sure it stays inside.
/// Canonicalization resolves symlinks, so a link pointing outside the root
/// is rejected like any other escape.
fn resolve_within(root: &Path, arg: &str) -> Result<PathBuf, String> {
    let arg = arg.trim();
    if arg.is_empty() {
        return Err("empty path".to_string());
    }
    let joined = if Path::new(arg).is_absolute() {
        PathBuf::from(arg)
    } else {
        root.join(arg)
    };
    let canon = joined.canonicalize().map_err(|_| format!("path not found: {arg}"))?;
    if !canon.starts_with(root) {
        return Err(format!("path escapes the agent root ({}): {arg}", root.display()));
    }
    Ok(canon)
}

/// Dispatch one tool call. The caller checks `name` against the registry;
/// anything unknown gets an error result rather than a panic.
pub(crate) async fn execute_builtin(root: &Path, name: &str, args: &serde_json::Value) -> ToolExec {
    // The file tools are synchronous walkers; run them on the blocking pool
    // so a slow tree never stalls a tokio worker — and `duration_ms` reflects
    // the tool's own work, not runtime queue wait.
    match name {
        "read_file" => blocking_tool(root, args, read_file).await,
        "list_dir" => blocking_tool(root, args, list_dir).await,
        "search" => blocking_tool(root, args, search).await,
        "git_status" => git(root, &["status", "--porcelain=v1", "--branch"]).await,
        "git_diff" => git_diff(root, args).await,
        other => err(&format!("unknown tool: {other}")),
    }
}

/// Run a sync builtin on the blocking pool, mapping JoinError to a tool error.
async fn blocking_tool(
    root: &Path,
    args: &serde_json::Value,
    f: fn(&Path, &serde_json::Value) -> ToolExec,
) -> ToolExec {
    let root = root.to_path_buf();
    let args = args.clone();
    tokio::task::spawn_blocking(move || f(&root, &args))
        .await
        .unwrap_or_else(|e| err(&format!("tool task failed: {e}")))
}

fn read_file(root: &Path, args: &serde_json::Value) -> ToolExec {
    let path = match args.get("path").and_then(serde_json::Value::as_str) {
        Some(p) => p,
        None => return err("missing `path`"),
    };
    let path = match resolve_within(root, path) {
        Ok(p) => p,
        Err(e) => return err(&e),
    };
    let meta = match std::fs::metadata(&path) {
        Ok(m) => m,
        Err(e) => return err(&format!("cannot stat: {e}")),
    };
    if !meta.is_file() {
        return err("not a regular file");
    }
    let raw = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) => return err(&format!("cannot read: {e}")),
    };
    if raw.iter().take(8192).any(|b| *b == 0) {
        return err("binary file");
    }
    let text = String::from_utf8_lossy(&raw);
    let offset = args.get("offset").and_then(serde_json::Value::as_u64).unwrap_or(0) as usize;
    let limit = args
        .get("limit_lines")
        .and_then(serde_json::Value::as_u64)
        .filter(|n| *n > 0)
        .unwrap_or(READ_LINE_DEFAULT as u64) as usize;

    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let slice = &lines[offset.min(total)..];
    let take = &slice[..limit.min(slice.len())];

    let mut out = String::new();
    let mut truncated = false;
    for line in take {
        if out.len() + line.len() + 1 > READ_BYTE_CAP {
            truncated = true;
            break;
        }
        out.push_str(line);
        out.push('\n');
    }
    if offset + take.len() < total {
        truncated = true;
    }
    if out.trim().is_empty() && !truncated {
        return ToolExec { ok: true, content: "(empty file)".to_string(), truncated: false };
    }
    ToolExec { ok: true, content: out, truncated }
}

fn list_dir(root: &Path, args: &serde_json::Value) -> ToolExec {
    let arg = args.get("path").and_then(serde_json::Value::as_str).unwrap_or(".");
    let path = match resolve_within(root, arg) {
        Ok(p) => p,
        Err(e) => return err(&e),
    };
    let rd = match std::fs::read_dir(&path) {
        Ok(r) => r,
        Err(e) => return err(&format!("cannot read: {e}")),
    };
    let mut entries: Vec<String> = rd
        .filter_map(|e| e.ok())
        .map(|e| {
            let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
            format!("{}{}", e.file_name().to_string_lossy(), if is_dir { "/" } else { "" })
        })
        .collect();
    entries.sort();
    let truncated = entries.len() > LIST_CAP;
    entries.truncate(LIST_CAP);
    if entries.is_empty() {
        return ToolExec { ok: true, content: "(empty directory)".to_string(), truncated: false };
    }
    ToolExec { ok: true, content: entries.join("\n"), truncated }
}

/// Directories never walked into by `search` (build output and VCS metadata
/// drown real hits).
const SEARCH_SKIP_DIRS: &[&str] = &[".git", "target", "node_modules", ".venv", "models", "dist"];

/// Hard wall-clock budget for one `search` call. A pathological tree (huge
/// vendored data dirs, slow mounts) must never stall an agent step forever;
/// past the deadline the partial result is returned as truncated.
const SEARCH_TIME_BUDGET: Duration = Duration::from_secs(8);

fn search(root: &Path, args: &serde_json::Value) -> ToolExec {
    let query = match args.get("query").and_then(serde_json::Value::as_str).map(str::trim) {
        Some(q) if !q.is_empty() => q.to_string(),
        _ => return err("missing `query`"),
    };
    let base =
        match resolve_within(root, args.get("path").and_then(serde_json::Value::as_str).unwrap_or(".")) {
            Ok(p) => p,
            Err(e) => return err(&e),
        };
    let ignore_case = args.get("ignore_case").and_then(serde_json::Value::as_bool).unwrap_or(true);
    let needle = if ignore_case { query.to_lowercase() } else { query.clone() };

    let mut stack = vec![base];
    let mut hits: Vec<String> = Vec::new();
    let mut bytes = 0usize;
    let mut truncated = false;
    let started = Instant::now();

    'outer: while let Some(dir) = stack.pop() {
        if started.elapsed() > SEARCH_TIME_BUDGET {
            truncated = true;
            break 'outer;
        }
        let rd = match std::fs::read_dir(&dir) {
            Ok(r) => r,
            Err(_) => continue,
        };
        let mut subdirs = Vec::new();
        for e in rd.filter_map(|e| e.ok()) {
            let name = e.file_name().to_string_lossy().to_string();
            let path = e.path();
            let is_dir = e.file_type().map(|t| t.is_dir()).unwrap_or(false);
            if is_dir {
                if !SEARCH_SKIP_DIRS.contains(&name.as_str()) {
                    subdirs.push(path);
                }
                continue;
            }
            let meta = match e.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            if meta.len() > SEARCH_FILE_CAP as u64 {
                continue;
            }
            let raw = match std::fs::read(&path) {
                Ok(b) => b,
                Err(_) => continue,
            };
            if raw.iter().take(8192).any(|b| *b == 0) {
                continue;
            }
            let text = String::from_utf8_lossy(&raw);
            let rel = path.strip_prefix(root).unwrap_or(&path).to_string_lossy().to_string();
            for (i, line) in text.lines().enumerate() {
                let hay = if ignore_case { line.to_lowercase() } else { line.to_string() };
                if hay.contains(&needle) {
                    let snippet: String = line.chars().take(200).collect();
                    let entry = format!("{rel}:{}: {snippet}", i + 1);
                    bytes += entry.len();
                    hits.push(entry);
                    if hits.len() >= SEARCH_MATCH_CAP || bytes >= SEARCH_BYTE_CAP {
                        truncated = true;
                        break 'outer;
                    }
                }
            }
        }
        stack.extend(subdirs);
    }

    if hits.is_empty() && !truncated {
        return ToolExec {
            ok: true,
            content: format!("no matches for '{query}'"),
            truncated: false,
        };
    }
    ToolExec { ok: true, content: hits.join("\n"), truncated }
}

async fn git(root: &Path, args: &[&str]) -> ToolExec {
    let out = tokio::process::Command::new("git")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .await;
    let out = match out {
        Ok(o) => o,
        Err(e) => return err(&format!("git is not available: {e}")),
    };
    let mut text = String::from_utf8_lossy(&out.stdout).to_string();
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        let msg = format!("git failed ({}): {stderr}", out.status.code().unwrap_or(-1));
        return if text.trim().is_empty() {
            err(&msg)
        } else {
            ToolExec { ok: false, content: format!("{msg}\n{text}"), truncated: false }
        };
    }
    let truncated = text.len() > GIT_BYTE_CAP;
    let mut end = GIT_BYTE_CAP.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text.truncate(end);
    if text.trim().is_empty() {
        text = "(clean)".to_string();
    }
    ToolExec { ok: true, content: text, truncated }
}

async fn git_diff(root: &Path, args: &serde_json::Value) -> ToolExec {
    let mut argv: Vec<String> = vec!["diff".to_string()];
    if args.get("cached").and_then(serde_json::Value::as_bool).unwrap_or(false) {
        argv.push("--cached".to_string());
    }
    if let Some(p) =
        args.get("path").and_then(serde_json::Value::as_str).map(str::trim).filter(|s| !s.is_empty())
    {
        match resolve_within(root, p) {
            Ok(abs) => argv.push(abs.to_string_lossy().into_owned()),
            Err(e) => return err(&e),
        }
    }
    let argv: Vec<&str> = argv.iter().map(String::as_str).collect();
    git(root, &argv).await
}

// ---------- run registry ----------

/// Live runs: cancellation flags and pending approval slots, keyed by run id.
#[derive(Clone, Default)]
pub struct AgentRegistry {
    runs: Arc<Mutex<HashMap<String, RunHandle>>>,
}

struct RunHandle {
    cancel: watch::Sender<bool>,
    approval: Mutex<Option<(String, oneshot::Sender<bool>)>>,
}

impl AgentRegistry {
    /// Register a run and hand back its cancellation receiver. Called by the
    /// HTTP handler *before* the task spawns, so `DELETE` never races the
    /// task's startup.
    pub fn start(&self, id: &str) -> watch::Receiver<bool> {
        let (tx, rx) = watch::channel(false);
        self.lock()
            .insert(id.to_string(), RunHandle { cancel: tx, approval: Mutex::new(None) });
        rx
    }

    /// Forget a finished run.
    pub fn finish(&self, id: &str) {
        self.lock().remove(id);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, RunHandle>> {
        self.runs.lock().unwrap()
    }

    /// Park a pending approval for `name`; `None` = the run is already gone.
    pub fn await_approval(&self, id: &str, name: &str) -> Option<oneshot::Receiver<bool>> {
        let (tx, rx) = oneshot::channel();
        let guard = self.lock();
        let handle = guard.get(id)?;
        *handle.approval.lock().unwrap() = Some((name.to_string(), tx));
        Some(rx)
    }

    /// Resolve a pending approval. `Err(())` = no pending approval (or no
    /// such run) — the client should refresh its view of the run.
    pub fn resolve_approval(&self, id: &str, approve: bool) -> Result<(), ()> {
        let slot = {
            let guard = self.lock();
            let handle = guard.get(id).ok_or(())?;
            let taken = handle.approval.lock().unwrap().take();
            taken
        };
        let (_, tx) = slot.ok_or(())?;
        let _ = tx.send(approve);
        Ok(())
    }

    /// Signal a known run to stop. Returns whether the run existed.
    pub fn cancel(&self, id: &str) -> bool {
        if let Some(handle) = self.lock().get(id) {
            let _ = handle.cancel.send(true);
            return true;
        }
        false
    }
}

/// Removes the registry entry when the task ends — however it ends.
struct RunGuard {
    state: SharedState,
    id: String,
}

impl Drop for RunGuard {
    fn drop(&mut self) {
        self.state.runs.finish(&self.id);
    }
}

// ---------- HTTP handlers ----------

/// `POST /v1/agent/run` — start a run, stream its events as SSE.
pub async fn agent_run(State(state): State<SharedState>, bytes: axum::body::Bytes) -> Response {
    let req: AgentRunRequest = match parse_json(bytes) {
        Ok(r) => r,
        Err(resp) => return resp,
    };
    let task = req.task.trim().to_string();
    if task.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "`task` must not be empty",
            "invalid_request_error",
        );
    }

    // Working root for the file tools.
    let cwd = match req.cwd.as_deref().map(str::trim).filter(|c| !c.is_empty()) {
        Some(c) => match Path::new(c).canonicalize() {
            Ok(p) if p.is_dir() => p,
            _ => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    &format!("`cwd` is not an existing directory: {c}"),
                    "invalid_request_error",
                )
            }
        },
        None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };

    let max_steps = clamp_steps(req.max_steps);
    let temperature = req.temperature.unwrap_or(0.2).clamp(0.0, 2.0);
    let auto_approve = req.auto_approve.unwrap_or(true);

    // Model routing: an explicit (or configured-default) remote model drives
    // the loop; otherwise the local engine must have a model loaded.
    let status = state.engine.status().await;
    let model_req = req.model.as_deref().map(str::trim).filter(|m| !m.is_empty());
    let remote = match model_req {
        Some(m) => state.providers.resolve(m).await,
        None if !state.providers.is_empty() => match &status {
            Ok(s) if !s.loaded => state.providers.resolve_default().await,
            _ => None,
        },
        None => None,
    };
    let (model_label, n_ctx) = match (&remote, &status) {
        (Some(res), _) => (format!("{}/{}", res.provider, res.model_id), 8192),
        (None, Ok(s)) if s.loaded => (
            s.model_name.clone().unwrap_or_else(|| "ciel-local".to_string()),
            s.n_ctx,
        ),
        (None, Ok(_)) => {
            return error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "no model loaded",
                "server_error",
            )
        }
        (None, Err(e)) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &e.to_string(),
                "server_error",
            )
        }
    };

    let session = req
        .session
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|id| (id.to_string(), (n_ctx / 2).max(512) as usize));

    let cfg = RunConfig {
        task,
        system: req.system,
        cwd,
        n_ctx,
        max_steps,
        temperature,
        auto_approve,
        session,
        chat_mode: false,
    };
    let id = request_id();
    let cancel_rx = state.runs.start(&id);

    let (ev_tx, ev_rx) = mpsc::channel::<AgentEvent>(256);
    let task_state = state.clone();
    tokio::spawn(run_agent(
        task_state,
        id.clone(),
        model_label,
        cfg,
        remote,
        cancel_rx,
        ev_tx,
    ));

    let stream = ReceiverStream::new(ev_rx)
        .map(|ev| {
            Ok::<String, axum::BoxError>(sse(
                &serde_json::to_string(&ev).unwrap_or_else(|_| "{\"type\":\"error\"}".to_string()),
            ))
        })
        .chain(futures_util::stream::iter(vec![Ok::<String, axum::BoxError>(
            "data: [DONE]\n\n".to_string(),
        )]));
    (
        [(header::CONTENT_TYPE, "text/event-stream"), (header::CACHE_CONTROL, "no-cache")],
        Body::from_stream(stream),
    )
        .into_response()
}

#[derive(Deserialize)]
struct ApproveBody {
    /// Omitted or false = deny. Approvals are always explicit.
    #[serde(default)]
    approve: bool,
}

/// `POST /v1/agent/runs/{id}/approve` — answer a pending `awaiting_approval`.
pub async fn approve_run(
    State(state): State<SharedState>,
    AxumPath(id): AxumPath<String>,
    bytes: axum::body::Bytes,
) -> Response {
    let body: ApproveBody = match parse_json(bytes) {
        Ok(b) => b,
        Err(resp) => return resp,
    };
    match state.runs.resolve_approval(&id, body.approve) {
        Ok(()) => axum::Json(serde_json::json!({ "ok": true })).into_response(),
        Err(()) => error_response(
            StatusCode::NOT_FOUND,
            &format!("no pending approval for run '{id}'"),
            "invalid_request_error",
        ),
    }
}

/// `DELETE /v1/agent/runs/{id}` — stop a run (an in-flight engine generation
/// aborts with the task).
pub async fn cancel_run(
    State(state): State<SharedState>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let was_running = state.runs.cancel(&id);
    axum::Json(serde_json::json!({ "ok": true, "was_running": was_running })).into_response()
}

// ---------- chat-as-agent ----------

/// One SSE frame for an agent chat turn: activity events keep their agent
/// shape plus the `"ciel": "agent"` tag so clients can tell them apart from
/// chat chunks riding the same stream.
fn agent_frame_sse(ev: &AgentEvent) -> String {
    let mut v = serde_json::to_value(ev).unwrap_or_else(|_| serde_json::json!({"type": "error"}));
    if let Some(obj) = v.as_object_mut() {
        obj.insert("ciel".to_string(), serde_json::json!("agent"));
    }
    sse(&v.to_string())
}

/// One SSE frame carrying a text delta as an ordinary OpenAI chunk, so
/// existing chat clients render agent replies without any changes.
fn text_chunk_sse(
    id: &str,
    created: i64,
    model: &str,
    role: Option<&'static str>,
    text: &str,
) -> String {
    let chunk = ChatCompletionChunk {
        id: id.to_string(),
        object: "chat.completion.chunk",
        created,
        model: model.to_string(),
        choices: vec![ChunkChoice {
            index: 0,
            delta: ChunkDelta {
                role,
                content: Some(text.to_string()),
                tool_calls: None,
            },
            finish_reason: None,
        }],
        usage: None,
    };
    sse(&serde_json::to_string(&chunk).unwrap())
}

/// `POST /v1/chat/completions` with the Ciel `agent: true` extension: the
/// turn runs through the agent loop, so the assistant can inspect the repo
/// (and, with Phase C write tools, edit it) instead of handing tool calls
/// back to the client. One conversation, Claude-style — no separate agent
/// command to remember.
///
/// The wire format stays a chat completion: prose arrives as ordinary OpenAI
/// chunks, and tool activity rides the same stream as frames tagged
/// `"ciel": "agent"`. Ciel clients (CLI, avatar page) render those inline.
/// Approvals and cancellation reuse the run machinery
/// (`/v1/agent/runs/*`), and a non-empty `session` records the exchange like
/// any other chat turn.
pub async fn agent_chat(state: SharedState, req: ChatCompletionRequest) -> Response {
    // The task is the last user message; earlier messages are history the
    // session store (when present) or the client already owns.
    let task = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(|m| m.content.trim().to_string())
        .filter(|t| !t.is_empty());
    let Some(task) = task else {
        return error_response(
            StatusCode::BAD_REQUEST,
            "`messages` must contain a user message",
            "invalid_request_error",
        );
    };
    let system = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "system")
        .map(|m| m.content.trim().to_string())
        .filter(|s| !s.is_empty());

    // Working root for the file tools — same rules as a dedicated run.
    let cwd = match req.cwd.as_deref().map(str::trim).filter(|c| !c.is_empty()) {
        Some(c) => match Path::new(c).canonicalize() {
            Ok(p) if p.is_dir() => p,
            _ => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    &format!("`cwd` is not an existing directory: {c}"),
                    "invalid_request_error",
                )
            }
        },
        None => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
    };

    // Model routing — identical to `agent_run`: an explicit (or configured
    // default) remote model drives the loop, otherwise the local engine.
    let status = state.engine.status().await;
    let model_req = req.model.as_deref().map(str::trim).filter(|m| !m.is_empty());
    let remote = match model_req {
        Some(m) => state.providers.resolve(m).await,
        None if !state.providers.is_empty() => match &status {
            Ok(s) if !s.loaded => state.providers.resolve_default().await,
            _ => None,
        },
        None => None,
    };
    let (model_label, n_ctx) = match (&remote, &status) {
        (Some(res), _) => (format!("{}/{}", res.provider, res.model_id), 8192),
        (None, Ok(s)) if s.loaded => (
            s.model_name.clone().unwrap_or_else(|| "ciel-local".to_string()),
            s.n_ctx,
        ),
        (None, Ok(_)) => {
            return error_response(
                StatusCode::SERVICE_UNAVAILABLE,
                "no model loaded",
                "server_error",
            )
        }
        (None, Err(e)) => {
            return error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                &e.to_string(),
                "server_error",
            )
        }
    };

    let session = req
        .session
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|id| (id.to_string(), (n_ctx / 2).max(512) as usize));

    let cfg = RunConfig {
        task,
        system,
        cwd,
        n_ctx,
        max_steps: clamp_steps(None),
        temperature: req.temperature.unwrap_or(0.3).clamp(0.0, 2.0),
        // Phase A tools are read-only; Phase C flips the approval policy for
        // write tools without touching any client.
        auto_approve: true,
        session,
        chat_mode: true,
    };

    let id = request_id();
    let cancel_rx = state.runs.start(&id);
    let (ev_tx, mut ev_rx) = mpsc::channel::<AgentEvent>(256);
    tokio::spawn(run_agent(
        state.clone(),
        id.clone(),
        model_label.clone(),
        cfg,
        remote,
        cancel_rx,
        ev_tx,
    ));

    let created = now();

    // Non-streaming: buffer the whole answer into one completion.
    if req.stream == Some(false) {
        let mut text = String::new();
        let mut err: Option<String> = None;
        while let Some(ev) = ev_rx.recv().await {
            match ev {
                AgentEvent::Text { text: t } => text.push_str(&t),
                AgentEvent::Error { message } => err = Some(message),
                _ => {}
            }
        }
        if let Some(m) = err {
            return error_response(StatusCode::INTERNAL_SERVER_ERROR, &m, "server_error");
        }
        return axum::Json(ChatCompletionResponse {
            id: request_id(),
            object: "chat.completion",
            created,
            model: model_label,
            choices: vec![ChatChoice {
                index: 0,
                message: ChatMessageResp {
                    role: "assistant",
                    content: Some(text),
                    tool_calls: None,
                },
                finish_reason: "stop",
            }],
            usage: Usage {
                prompt_tokens: 0,
                completion_tokens: 0,
                total_tokens: 0,
            },
        })
        .into_response();
    }

    // Streaming: text deltas become ordinary OpenAI chunks; activity frames
    // keep the agent-event shape plus the `ciel` tag.
    let chunk_id = request_id();
    let mut first = true;
    let stream = ReceiverStream::new(ev_rx)
        .map(move |ev| {
            let frame = match ev {
                AgentEvent::Text { text } => {
                    let role = if first { Some("assistant") } else { None };
                    first = false;
                    text_chunk_sse(&chunk_id, created, &model_label, role, &text)
                }
                other => agent_frame_sse(&other),
            };
            Ok::<String, axum::BoxError>(frame)
        })
        .chain(futures_util::stream::iter(vec![Ok::<String, axum::BoxError>(
            "data: [DONE]\n\n".to_string(),
        )]));
    (
        [(header::CONTENT_TYPE, "text/event-stream"), (header::CACHE_CONTROL, "no-cache")],
        Body::from_stream(stream),
    )
        .into_response()
}

// ---------- the loop ----------

async fn run_agent(
    state: SharedState,
    id: String,
    model_label: String,
    cfg: RunConfig,
    remote: Option<Resolved>,
    mut cancel_rx: watch::Receiver<bool>,
    ev_tx: mpsc::Sender<AgentEvent>,
) {
    let _guard = RunGuard { state: state.clone(), id: id.clone() };

    let tools = tool_defs();
    let names: Vec<String> = tools.iter().map(|t| t.function.name.clone()).collect();

    // The first frame tells the client everything it needs to drive the run:
    // the id (for approve/cancel), the brain, the root, the tool list.
    if !send(
        &ev_tx,
        AgentEvent::RunStart {
            id: id.clone(),
            model: model_label,
            cwd: cfg.cwd.display().to_string(),
            tools: names.clone(),
            max_steps: cfg.max_steps,
            auto_approve: cfg.auto_approve,
        },
    )
    .await
    {
        return; // client already gone; the guard cleans the registry
    }

    // ---- initial conversation ----
    let mut system = String::from(if cfg.chat_mode {
        CHAT_SYSTEM_PROMPT
    } else {
        AGENT_SYSTEM_PROMPT
    });
    if let Some(extra) = cfg.system.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        system.push_str("\n\nAdditional instructions:\n");
        system.push_str(extra);
    }
    if remote.is_none() {
        // Local models need the envelope protocol spelled out; remote
        // providers get native `tools` instead (see below).
        system.push_str("\n\n");
        system.push_str(&tool_manifest(&tools));
    }
    let mut msgs = vec![AgentMsg::system(system)];
    if let Some((sid, budget)) = &cfg.session {
        for m in state.sessions.history(sid, *budget) {
            msgs.push(AgentMsg {
                role: if m.role == "assistant" { Role::Assistant } else { Role::User },
                content: m.content,
                tool_call_id: None,
                tool_calls: vec![],
            });
        }
    }
    msgs.push(AgentMsg::user(cfg.task.clone()));

    let session: Option<SessionTurn> = cfg.session.map(|(sid, budget)| SessionTurn {
        store: state.sessions.clone(),
        id: sid,
        user: cfg.task.clone(),
        budget,
    });

    let native_tools: Vec<serde_json::Value> = tools
        .iter()
        .map(|t| {
            let mut f = serde_json::json!({
                "name": t.function.name,
                "description": t.function.description,
            });
            if let Some(p) = &t.function.parameters {
                f["parameters"] = p.clone();
            }
            serde_json::json!({ "type": "function", "function": f })
        })
        .collect();

    let mut steps = 0usize;
    let mut finish = "max_steps";
    let mut client_gone = false;

    'steps: for step in 1..=cfg.max_steps {
        if *cancel_rx.borrow_and_update() {
            finish = "canceled";
            break;
        }
        steps = step;
        if !send(&ev_tx, AgentEvent::Step { n: step }).await {
            client_gone = true;
            break;
        }

        // Transient budget warning — shown to the model for this turn only,
        // never recorded in history, so it stops burning steps on exploration.
        let remaining = cfg.max_steps.saturating_sub(step);
        let mut req_msgs = msgs.clone();
        if remaining <= 2 && step > 1 {
            let note = if remaining == 0 {
                "[ciel] This is your last step. Stop exploring and write your final answer now with what you have.".to_string()
            } else {
                format!("[ciel] Step budget: {remaining} step(s) left. Stop exploring and write your final answer now with what you have.")
            };
            req_msgs.push(AgentMsg::user(note));
        }

        // ---- one assistant turn ----
        let (content, calls): (String, Vec<ToolCallRec>) = match &remote {
            None => {
                let params = GenerationParams {
                    temperature: cfg.temperature,
                    max_tokens: clamp_max_tokens(Some(2048), cfg.n_ctx),
                    ..Default::default()
                };
                let mut rx = match state.engine.generate(local_messages(&req_msgs), params) {
                    Ok(rx) => rx,
                    Err(e) => {
                        let _ = send(&ev_tx, AgentEvent::Error { message: format!("engine: {e}") })
                            .await;
                        finish = "error";
                        break 'steps;
                    }
                };
                let mut text = String::new();
                let mut gen_err: Option<String> = None;
                loop {
                    tokio::select! {
                        ev = rx.recv() => match ev {
                            Some(GenEvent::Token { piece }) => {
                                text.push_str(&piece);
                                if !send(&ev_tx, AgentEvent::Text { text: piece }).await {
                                    client_gone = true;
                                    break 'steps;
                                }
                            }
                            Some(GenEvent::Done { .. }) => break,
                            Some(GenEvent::Error { message }) => {
                                gen_err = Some(message);
                                break;
                            }
                            None => {
                                gen_err = Some("engine closed the stream".to_string());
                                break;
                            }
                        },
                        _ = cancel_rx.changed() => {
                            if *cancel_rx.borrow_and_update() {
                                finish = "canceled";
                                break 'steps;
                            }
                        }
                    }
                }
                if let Some(m) = gen_err {
                    let _ = send(&ev_tx, AgentEvent::Error { message: m }).await;
                    finish = "error";
                    break 'steps;
                }
                match parse_tool_call(&text, &names, None) {
                    Some((name, arguments)) => (
                        String::new(),
                        vec![ToolCallRec { id: tool_call_id(), name, arguments }],
                    ),
                    None => (text, vec![]),
                }
            }
            Some(res) => {
                let body = serde_json::json!({
                    "model": res.model_id,
                    "messages": remote_messages(&req_msgs),
                    "tools": native_tools,
                    "tool_choice": "auto",
                    "stream": false,
                    "temperature": cfg.temperature,
                });
                let url = format!("{}/chat/completions", res.base_url);
                let sent = state
                    .providers
                    .http
                    .post(&url)
                    .bearer_auth(&res.api_key)
                    .json(&body)
                    .send()
                    .await;
                let resp = match sent {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = send(
                            &ev_tx,
                            AgentEvent::Error {
                                message: format!("provider '{}' unreachable: {e}", res.provider),
                            },
                        )
                        .await;
                        finish = "error";
                        break 'steps;
                    }
                };
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    let excerpt: String = body.chars().take(300).collect();
                    let _ = send(
                        &ev_tx,
                        AgentEvent::Error {
                            message: format!(
                                "provider '{}' returned {status}: {excerpt}",
                                res.provider
                            ),
                        },
                    )
                    .await;
                    finish = "error";
                    break 'steps;
                }
                let v: serde_json::Value = match serde_json::from_str(&body) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = send(
                            &ev_tx,
                            AgentEvent::Error {
                                message: format!("provider returned malformed JSON: {e}"),
                            },
                        )
                        .await;
                        finish = "error";
                        break 'steps;
                    }
                };
                // Cancelled while the provider call was in flight? Honor it
                // now — the next step boundary (or the end of the run) would
                // otherwise swallow it.
                if *cancel_rx.borrow_and_update() {
                    finish = "canceled";
                    break 'steps;
                }
                let msg = &v["choices"][0]["message"];
                let content = msg["content"].as_str().unwrap_or("").to_string();
                let mut calls: Vec<ToolCallRec> = Vec::new();
                if let Some(arr) = msg["tool_calls"].as_array() {
                    for tc in arr {
                        let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                        if name.is_empty() || !names.contains(&name) {
                            continue;
                        }
                        let arguments =
                            tc["function"]["arguments"].as_str().unwrap_or("{}").to_string();
                        let arguments = if serde_json::from_str::<serde_json::Value>(&arguments)
                            .map(|x| x.is_object())
                            .unwrap_or(false)
                        {
                            arguments
                        } else {
                            "{}".to_string()
                        };
                        let id = tc["id"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .unwrap_or(&tool_call_id())
                            .to_string();
                        calls.push(ToolCallRec { id, name, arguments });
                    }
                }
                if calls.is_empty() && !content.is_empty() {
                    // Fallback: a provider that emits the envelope as plain
                    // text instead of native tool_calls.
                    if let Some((name, arguments)) = parse_tool_call(&content, &names, None) {
                        calls.push(ToolCallRec { id: tool_call_id(), name, arguments });
                    }
                }

                // The remote path is non-streaming, so the whole answer
                // arrives at once — emit it as a single text delta so every
                // client renders it like a local generation.
                if !content.is_empty()
                    && !send(&ev_tx, AgentEvent::Text { text: content.clone() }).await
                {
                    client_gone = true;
                    break 'steps;
                }

                (content, calls)
            }
        };

        msgs.push(AgentMsg::assistant(content.clone(), calls.clone()));

        // ---- no call: the run is over ----
        if calls.is_empty() {
            if let Some(sess) = &session {
                sess.record(&content);
            }
            finish = "answer";
            break;
        }

        // ---- execute the calls ----
        for call in &calls {
            if *cancel_rx.borrow_and_update() {
                finish = "canceled";
                break 'steps;
            }
            let arg_value = serde_json::from_str::<serde_json::Value>(&call.arguments)
                .unwrap_or_else(|_| serde_json::json!({}));
            if !send(
                &ev_tx,
                AgentEvent::ToolCall { name: call.name.clone(), arguments: arg_value.clone() },
            )
            .await
            {
                client_gone = true;
                break 'steps;
            }

            // Approval gate. Phase A tools are read-only (auto-approve
            // default); Phase C write tools flip the default.
            if !cfg.auto_approve {
                if !send(
                    &ev_tx,
                    AgentEvent::AwaitingApproval {
                        name: call.name.clone(),
                        arguments: arg_value.clone(),
                    },
                )
                .await
                {
                    client_gone = true;
                    break 'steps;
                }
                let approved = match state.runs.await_approval(&id, &call.name) {
                    Some(mut rx) => tokio::select! {
                        d = &mut rx => d.unwrap_or(false),
                        _ = cancel_rx.changed() => false,
                    },
                    None => false,
                };
                if !send(&ev_tx, AgentEvent::Approval { approved }).await {
                    client_gone = true;
                    break 'steps;
                }
                if !approved {
                    msgs.push(AgentMsg::tool(
                        call.id.clone(),
                        "Tool call denied by the user. Ask the user what to do instead."
                            .to_string(),
                    ));
                    continue;
                }
            }

            let started = Instant::now();
            let exec = execute_builtin(&cfg.cwd, &call.name, &arg_value).await;
            let duration_ms = started.elapsed().as_millis() as u64;
            let event_content = cap_text(&exec.content, EVENT_TEXT_CAP);
            if !send(
                &ev_tx,
                AgentEvent::ToolResult {
                    name: call.name.clone(),
                    ok: exec.ok,
                    content: event_content,
                    truncated: exec.truncated,
                    duration_ms,
                },
            )
            .await
            {
                client_gone = true;
                break 'steps;
            }
            let mut fed = exec.content;
            if exec.truncated {
                fed.push_str("\n[output truncated]");
            }
            msgs.push(AgentMsg::tool(call.id.clone(), fed));
        }
    }

    // ---- budget exhausted without an answer: force one wrap-up turn ----
    // The user must always get a report, even if the model spent every step
    // exploring. This turn carries no tools, so no further calls are possible.
    if finish == "max_steps" && !client_gone {
        let mut req_msgs = msgs.clone();
        req_msgs.push(AgentMsg::user(
            "[ciel] Step budget exhausted. Based on everything you have gathered, write the final answer for the user now — plain prose, no tool calls."
                .to_string(),
        ));
        let mut forced = String::new();
        let mut failed = false;
        match &remote {
            None => {
                let params = GenerationParams {
                    temperature: cfg.temperature,
                    max_tokens: clamp_max_tokens(Some(1024), cfg.n_ctx),
                    ..Default::default()
                };
                match state.engine.generate(local_messages(&req_msgs), params) {
                    Ok(mut rx) => loop {
                        tokio::select! {
                            ev = rx.recv() => match ev {
                                Some(GenEvent::Token { piece }) => {
                                    forced.push_str(&piece);
                                    if !send(&ev_tx, AgentEvent::Text { text: piece }).await {
                                        client_gone = true;
                                        break;
                                    }
                                }
                                Some(GenEvent::Done { .. }) => break,
                                Some(GenEvent::Error { message }) => {
                                    let _ = send(&ev_tx, AgentEvent::Error { message }).await;
                                    failed = true;
                                    break;
                                }
                                None => break,
                            },
                            _ = cancel_rx.changed() => {
                                if *cancel_rx.borrow_and_update() {
                                    break;
                                }
                            }
                        }
                    },
                    Err(_) => failed = true,
                }
            }
            Some(res) => {
                let body = serde_json::json!({
                    "model": res.model_id,
                    "messages": remote_messages(&req_msgs),
                    "stream": false,
                    "temperature": cfg.temperature,
                });
                let url = format!("{}/chat/completions", res.base_url);
                let sent = state
                    .providers
                    .http
                    .post(&url)
                    .bearer_auth(&res.api_key)
                    .json(&body)
                    .send()
                    .await;
                match sent {
                    Ok(resp) => {
                        if !resp.status().is_success() {
                            failed = true;
                        } else {
                            let text = resp.text().await.unwrap_or_default();
                            match serde_json::from_str::<serde_json::Value>(&text) {
                                Ok(v) => {
                                    forced = v["choices"][0]["message"]["content"]
                                        .as_str()
                                        .unwrap_or("")
                                        .to_string()
                                }
                                Err(_) => failed = true,
                            }
                        }
                    }
                    Err(_) => failed = true,
                }
                if !failed
                    && !forced.is_empty()
                    && !send(&ev_tx, AgentEvent::Text { text: forced.clone() }).await
                {
                    client_gone = true;
                }
            }
        }
        if !failed && !client_gone && !forced.trim().is_empty() {
            if let Some(sess) = &session {
                sess.record(&forced);
            }
            finish = "answer";
        }
    }

    if !client_gone {
        let _ = send(&ev_tx, AgentEvent::Done { steps, finish }).await;
    }
    // ev_tx drops here: the HTTP stream ends with `data: [DONE]`, and any
    // in-flight engine generation aborts with the dropped rx.
}

/// Send one event; `false` means the client went away — stop everything.
async fn send(ev_tx: &mpsc::Sender<AgentEvent>, ev: AgentEvent) -> bool {
    ev_tx.send(ev).await.is_ok()
}

/// Cap text at a char boundary for SSE display.
fn cap_text(s: &str, cap: usize) -> String {
    if s.len() <= cap {
        return s.to_string();
    }
    let mut end = cap;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}\n…[{} more bytes]", &s[..end], s.len() - end)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("ciel-agent-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    // ---- path sandbox ----

    #[test]
    fn resolve_within_accepts_inner_paths() {
        let root = tmp("resolve-ok");
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("sub/f.txt"), "x").unwrap();
        let p = resolve_within(&root, "sub/f.txt").unwrap();
        assert_eq!(p, root.canonicalize().unwrap().join("sub/f.txt"));
        assert!(resolve_within(&root, ".").is_ok());
    }

    #[test]
    fn resolve_within_rejects_escapes_and_missing() {
        let root = tmp("resolve-esc");
        let outside =
            root.parent().unwrap().join(format!("ciel-agent-resolve-out-{}", std::process::id()));
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(outside.join("secret.txt"), "s").unwrap();

        let escape = resolve_within(
            &root,
            &format!("../ciel-agent-resolve-out-{}/secret.txt", std::process::id()),
        );
        assert!(escape.is_err(), "{:?}", escape);
        assert!(resolve_within(&root, "missing.txt").is_err());
        assert!(resolve_within(&root, "").is_err());
        assert!(resolve_within(&root, "  ").is_err());
        std::fs::remove_dir_all(&outside).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn resolve_within_rejects_symlink_escape() {
        let root = tmp("resolve-symlink");
        std::os::unix::fs::symlink("/etc", root.join("link")).unwrap();
        assert!(resolve_within(&root, "link/passwd").is_err());
    }

    // ---- read_file ----

    #[test]
    fn read_file_limits_lines_and_flags_truncation() {
        let root = tmp("read");
        let text = (0..600).map(|i| format!("line {i}")).collect::<Vec<_>>().join("\n");
        std::fs::write(root.join("f.txt"), text).unwrap();

        let exec = execute_block(
            &root,
            "read_file",
            serde_json::json!({ "path": "f.txt" }),
        );
        assert!(exec.ok);
        assert!(exec.truncated, "600 lines must trip the 400-line default");
        assert!(exec.content.contains("line 399"));
        assert!(!exec.content.contains("line 400\n"));

        let exec = execute_block(
            &root,
            "read_file",
            serde_json::json!({ "path": "f.txt", "offset": 590, "limit_lines": 100 }),
        );
        assert!(exec.ok && !exec.truncated);
        assert!(exec.content.contains("line 599"));

        let exec = execute_block(&root, "read_file", serde_json::json!({ "path": "nope" }));
        assert!(!exec.ok);
    }

    #[test]
    fn read_file_rejects_binary_and_missing_path_arg() {
        let root = tmp("read-bin");
        std::fs::write(root.join("b.bin"), [0u8, 1, 0, 2]).unwrap();
        let exec = execute_block(&root, "read_file", serde_json::json!({ "path": "b.bin" }));
        assert!(!exec.ok && exec.content.contains("binary"));

        let exec = execute_block(&root, "read_file", serde_json::json!({}));
        assert!(!exec.ok);
    }

    // ---- list_dir / search ----

    #[test]
    fn list_dir_marks_dirs_and_handles_empty() {
        let root = tmp("list");
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("a.txt"), "").unwrap();
        let exec = execute_block(&root, "list_dir", serde_json::json!({}));
        assert_eq!(exec.content, "a.txt\nsub/");

        let empty = tmp("list-empty");
        let exec = execute_block(&empty, "list_dir", serde_json::json!({}));
        assert_eq!(exec.content, "(empty directory)");
    }

    #[test]
    fn search_real_repo_stays_within_budget() {
        // Regression guard: the workspace holds multi-GB model artifacts and
        // build trees; search must skip heavy dirs and stay fast.
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(|p| p.parent())
            .expect("workspace root");
        let t = Instant::now();
        let out = search(root, &serde_json::json!({ "query": "#[test]" }));
        let took = t.elapsed();
        eprintln!("search over the real repo: {took:?}, truncated={}", out.truncated);
        assert!(out.ok);
        assert!(took < Duration::from_secs(10), "search took {took:?}");
    }

    #[test]
    fn search_finds_matches_case_insensitively() {
        let root = tmp("search");
        std::fs::create_dir_all(root.join("nested")).unwrap();
        std::fs::write(root.join("f.txt"), "hello world\nHELLO again\nbye\n").unwrap();
        std::fs::write(root.join("nested/g.rs"), "fn hello() {}\n").unwrap();

        let exec = execute_block(&root, "search", serde_json::json!({ "query": "hello" }));
        assert!(exec.ok);
        assert!(exec.content.contains("f.txt:1:"));
        assert!(exec.content.contains("f.txt:2:"));
        assert!(exec.content.contains("nested/g.rs:1:"));

        let exec = execute_block(
            &root,
            "search",
            serde_json::json!({ "query": "hello", "ignore_case": false }),
        );
        assert!(exec.content.contains("f.txt:1:"));
        assert!(!exec.content.contains("f.txt:2:"));

        let exec = execute_block(&root, "search", serde_json::json!({ "query": "zzz" }));
        assert_eq!(exec.content, "no matches for 'zzz'");
    }

    #[test]
    fn search_skips_vcs_and_build_dirs() {
        let root = tmp("search-skip");
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::write(root.join(".git/config"), "needle here\n").unwrap();
        std::fs::write(root.join("f.txt"), "needle here\n").unwrap();
        let exec = execute_block(&root, "search", serde_json::json!({ "query": "needle" }));
        assert_eq!(exec.content.matches("needle").count(), 1);
    }

    // ---- git tools ----

    #[tokio::test]
    async fn git_tools_fail_gracefully_outside_a_repo() {
        let root = tmp("git-norepo");
        let exec = execute_builtin(&root, "git_status", &serde_json::json!({})).await;
        assert!(!exec.ok && exec.content.contains("git failed"));
        let exec = execute_builtin(&root, "git_diff", &serde_json::json!({})).await;
        assert!(!exec.ok);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn git_tools_report_a_real_repo() {
        let root = tmp("git-repo");
        let run = |argv: &[&str]| {
            tokio::process::Command::new("git")
                .arg("-C")
                .arg(&root)
                .args(argv)
                .output()
        };
        run(&["init", "-q", "-b", "main"]).await.unwrap();
        run(&["config", "user.email", "t@t"]).await.unwrap();
        run(&["config", "user.name", "t"]).await.unwrap();
        std::fs::write(root.join("a.txt"), "one\n").unwrap();
        run(&["add", "a.txt"]).await.unwrap();
        run(&["commit", "-qm", "init"]).await.unwrap();
        std::fs::write(root.join("a.txt"), "one\ntwo\n").unwrap();

        let exec = execute_builtin(&root, "git_status", &serde_json::json!({})).await;
        assert!(exec.ok, "{}", exec.content);
        assert!(exec.content.contains("a.txt"));

        let exec = execute_builtin(&root, "git_diff", &serde_json::json!({})).await;
        assert!(exec.ok);
        assert!(exec.content.contains("+two"));
    }

    // ---- conversation rendering ----

    #[test]
    fn local_messages_flattens_calls_into_envelopes() {
        let msgs = vec![
            AgentMsg::user("do it".into()),
            AgentMsg::assistant(
                String::new(),
                vec![ToolCallRec {
                    id: "c1".into(),
                    name: "read_file".into(),
                    arguments: r#"{"path":"a.rs"}"#.into(),
                }],
            ),
            AgentMsg::tool("c1".into(), "fn main() {}".into()),
        ];
        let rendered = local_messages(&msgs);
        assert_eq!(rendered.len(), 3);
        assert_eq!(rendered[1].role, Role::Assistant);
        let v: serde_json::Value = serde_json::from_str(&rendered[1].content).unwrap();
        assert_eq!(v["name"], "read_file");
        assert_eq!(v["arguments"]["path"], "a.rs");
        assert_eq!(rendered[2].role, Role::Tool);
    }

    #[test]
    fn remote_messages_use_native_tool_fields() {
        let msgs = vec![
            AgentMsg::assistant(
                String::new(),
                vec![ToolCallRec {
                    id: "c1".into(),
                    name: "search".into(),
                    arguments: r#"{"query":"x"}"#.into(),
                }],
            ),
            AgentMsg::tool("c1".into(), "hits".into()),
        ];
        let rendered = remote_messages(&msgs);
        assert_eq!(rendered[0]["tool_calls"][0]["function"]["name"], "search");
        assert_eq!(rendered[0]["tool_calls"][0]["type"], "function");
        assert_eq!(rendered[1]["role"], "tool");
        assert_eq!(rendered[1]["tool_call_id"], "c1");
    }

    // ---- registry ----

    #[test]
    fn registry_cancel_and_approval_lifecycle() {
        let reg = AgentRegistry::default();
        let mut rx = reg.start("r1");
        assert!(!*rx.borrow());
        assert!(reg.cancel("r1"));
        assert!(*rx.borrow_and_update());
        assert!(!reg.cancel("ghost"));
        assert!(reg.cancel("r1")); // cancel twice is harmless

        let slot = reg.await_approval("r1", "read_file");
        assert!(slot.is_some());
        assert!(reg.resolve_approval("r1", true).is_ok());
        // second resolve: nothing pending anymore
        assert!(reg.resolve_approval("r1", true).is_err());
        assert!(reg.resolve_approval("ghost", true).is_err());

        reg.finish("r1");
        assert!(reg.await_approval("r1", "x").is_none());
    }

    #[tokio::test]
    async fn approval_slot_resolves_the_waiter() {
        let reg = AgentRegistry::default();
        let _rx = reg.start("r2");
        let waiter = reg.await_approval("r2", "git_diff").unwrap();
        let reg2 = reg.clone();
        tokio::spawn(async move {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            reg2.resolve_approval("r2", false).unwrap();
        });
        assert!(!waiter.await.unwrap());
    }

    // ---- misc ----

    #[test]
    fn clamp_steps_bounds() {
        assert_eq!(clamp_steps(None), DEFAULT_MAX_STEPS);
        assert_eq!(clamp_steps(Some(0)), 1);
        assert_eq!(clamp_steps(Some(5)), 5);
        assert_eq!(clamp_steps(Some(9999)), MAX_STEPS_CAP);
    }

    #[test]
    fn builtin_tool_names_match_the_manifest() {
        let defs = tool_defs();
        let names: Vec<&str> = defs.iter().map(|d| d.function.name.as_str()).collect();
        assert_eq!(names, vec!["read_file", "list_dir", "search", "git_status", "git_diff"]);
        let manifest = tool_manifest(&defs);
        for n in names {
            assert!(manifest.contains(n), "manifest must mention {n}");
        }
    }

    #[test]
    fn events_carry_a_type_tag() {
        let v = serde_json::to_value(AgentEvent::ToolResult {
            name: "read_file".into(),
            ok: true,
            content: "hi".into(),
            truncated: false,
            duration_ms: 3,
        })
        .unwrap();
        assert_eq!(v["type"], "tool_result");
        assert_eq!(v["duration_ms"], 3);

        let v = serde_json::to_value(AgentEvent::Done { steps: 2, finish: "answer" }).unwrap();
        assert_eq!(v, serde_json::json!({ "type": "done", "steps": 2, "finish": "answer" }));
    }

    #[test]
    fn cap_text_respects_char_boundaries() {
        let s = "aé".repeat(50); // 3 bytes per char
        let capped = cap_text(&s, 10);
        assert!(capped.contains("more bytes"));
        // still valid UTF-8 and no partial char
        assert!(std::str::from_utf8(capped.as_bytes()).is_ok());
    }

    #[test]
    fn request_defaults_parse() {
        let req: AgentRunRequest = serde_json::from_str(r#"{"task":"fix the tests"}"#).unwrap();
        assert_eq!(req.task, "fix the tests");
        assert_eq!(req.max_steps, None);
        assert_eq!(req.auto_approve, None);

        let bad = serde_json::from_str::<AgentRunRequest>(r#"{"nope":1}"#);
        assert!(bad.is_err());
    }

    #[test]
    fn agent_frame_tags_ciel_and_keeps_type() {
        let ev = AgentEvent::ToolCall {
            name: "read_file".into(),
            arguments: serde_json::json!({"path": "Cargo.toml"}),
        };
        let frame = agent_frame_sse(&ev);
        assert!(frame.starts_with("data: "));
        let v: serde_json::Value =
            serde_json::from_str(frame.trim_start_matches("data: ").trim()).unwrap();
        assert_eq!(v["ciel"], "agent");
        assert_eq!(v["type"], "tool_call");
        assert_eq!(v["name"], "read_file");
    }

    #[test]
    fn text_chunk_is_plain_openai_delta() {
        let frame = text_chunk_sse("chatcmpl-1", 0, "test/model", Some("assistant"), "hi");
        let v: serde_json::Value =
            serde_json::from_str(frame.trim_start_matches("data: ").trim()).unwrap();
        assert_eq!(v["object"], "chat.completion.chunk");
        assert_eq!(v["choices"][0]["delta"]["content"], "hi");
        assert_eq!(v["choices"][0]["delta"]["role"], "assistant");
        // No `ciel` tag: chat clients read this as ordinary prose.
        assert!(v.get("ciel").is_none());
    }

    /// Synchronous dispatch for the read-only fs tools (the git ones stay
    /// async). Keeps the fs tests free of a runtime.
    fn execute_block(root: &Path, name: &str, args: serde_json::Value) -> ToolExec {
        match name {
            "read_file" => read_file(root, &args),
            "list_dir" => list_dir(root, &args),
            "search" => search(root, &args),
            other => unreachable!("test used async tool {other}"),
        }
    }
}
