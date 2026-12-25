//! The server-side tool loop behind chat (`agent: true` on a chat completion).
//!
//! A chat completion answers once and hands `tool_calls` back to the caller.
//! A chat turn that runs through the loop gets the full cycle — model → tool
//! → observe → model — so the assistant can discuss *and* code in the user's
//! repository without a client in the loop. Following the "one brain"
//! architecture the loop lives **server-side**: tools execute where the repo
//! is (the agent root, the server's cwd unless the request overrides it),
//! and every client (CLI, voice, avatar page) consumes the same run through
//! one SSE stream of typed [`AgentEvent`]s.
//!
//! # Flow
//!
//! 1. `POST /v1/chat/completions` with `agent: true` registers a run in
//!    [`AgentRegistry`] and answers on the same stream: prose as ordinary
//!    OpenAI chunks, tool activity as frames tagged `"ciel": "agent"`.
//! 2. Each step generates one assistant turn — streamed token-by-token when
//!    the local engine drives it, whole when a remote provider does — and
//!    parses a `{"name": ..., "arguments": {...}}` envelope out of it
//!    (tolerant: fences and stray text are stripped, see
//!    [`crate::api::parse_tool_call`]).
//! 3. An envelope becomes a [`ToolCallRec`]. Read-only tools execute at
//!    once; write tools (`write_file`, `edit_file`, `run_bash`) pause on
//!    `awaiting_approval` until the client answers
//!    `POST /v1/agent/runs/{id}/approve`.
//! 4. The tool executes inside the agent root (paths that escape it are
//!    rejected), and its output is fed back as a `role: "tool"` message.
//! 5. Plain prose with no envelope ends the turn (`done`). There is no step
//!    budget — a run lasts as long as the task needs; cancellation
//!    (`DELETE /v1/agent/runs/{id}` or a dropped stream) and generation
//!    errors also end it.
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
//! Read-only tools (`read_file`, `list_dir`, `search`, `git_status`,
//! `git_diff`, `git_log`, `git_branch`, `fetch_url`, `web_search`, `recall`)
//! run automatically; write tools (`write_file`, `edit_file`, `run_bash`,
//! `git_commit`, `git_checkout`, `remember`, `forget`) always pause for the
//! user's approval.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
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
use crate::memory::MemoryStore;
use crate::providers::Resolved;
use crate::sessions::SessionTurn;
use crate::vision::{self, ImageAttachment};

/// Per-tool output ceilings — the context window is a shared resource.
const READ_BYTE_CAP: usize = 64 * 1024;
const READ_LINE_DEFAULT: usize = 400;
const SEARCH_MATCH_CAP: usize = 200;
const SEARCH_BYTE_CAP: usize = 32 * 1024;
const GIT_BYTE_CAP: usize = 32 * 1024;
/// Write tools refuse content larger than this.
const WRITE_BYTE_CAP: usize = 1024 * 1024;
/// `run_bash` output cap and wall-clock timeout bounds (seconds): the
/// default is generous enough for a build, the clamp keeps a hung command
/// from pinning the loop forever.
const BASH_BYTE_CAP: usize = 32 * 1024;
const RUN_BASH_TIMEOUT_DEFAULT: u64 = 120;
const RUN_BASH_TIMEOUT_MAX: u64 = 600;
const LIST_CAP: usize = 500;
/// Tool output is echoed to the SSE stream capped; the model gets the full
/// (tool-capped) output either way.
const EVENT_TEXT_CAP: usize = 4096;
/// Files larger than this are never content-searched.
const SEARCH_FILE_CAP: usize = 2 * 1024 * 1024;

/// `fetch_url` limits: 30 s per request, at most 1 MiB downloaded, and at
/// most 64 KiB of extracted text handed back to the model.
const FETCH_TIMEOUT: Duration = Duration::from_secs(30);
const FETCH_BODY_CAP: usize = 1024 * 1024;
const FETCH_TEXT_CAP: usize = 64 * 1024;
const FETCH_REDIRECTS: usize = 5;
const FETCH_USER_AGENT: &str = "ciel-agent/1.0 (+local assistant tool)";

/// `web_search` limits: DuckDuckGo's JavaScript-free HTML endpoint (a plain
/// form POST, no API key) with the lightweight endpoint as fallback.
const WEB_SEARCH_TIMEOUT: Duration = Duration::from_secs(20);
const WEB_SEARCH_BODY_CAP: usize = 512 * 1024;
const WEB_SEARCH_DEFAULT_RESULTS: usize = 5;
const WEB_SEARCH_MAX_RESULTS: usize = 10;
const WEB_SEARCH_TEXT_CAP: usize = 24 * 1024;
const DDG_HTML_ENDPOINT: &str = "https://html.duckduckgo.com/html/";
const DDG_LITE_ENDPOINT: &str = "https://lite.duckduckgo.com/lite/";

/// A configured search provider (ciel.toml `[web_search]`). When set, the
/// web_search tool queries its JSON endpoint instead of scraping
/// DuckDuckGo — for datacenter IPs DDG answers with a bot challenge.
#[derive(Debug, Clone)]
pub struct WebSearchProvider {
    /// SearXNG-compatible base URL, queried as `{endpoint}?q=..&format=json`.
    pub endpoint: String,
    /// Optional bearer token for providers that want one.
    pub api_key: Option<String>,
}

/// Provider override, set once at startup from ciel.toml. `None` = default
/// DuckDuckGo scraping.
static WEB_SEARCH_PROVIDER: OnceLock<WebSearchProvider> = OnceLock::new();

/// Background-job ceilings: per-stream capture, default/returned tail, and
/// wall-clock bounds in seconds (a background job is unattended, so it gets
/// a longer leash than run_bash's 600 s max).
const BG_JOB_BYTE_CAP: usize = 256 * 1024;
const BG_JOB_TAIL_DEFAULT: usize = 16 * 1024;
const BG_JOB_TIMEOUT_DEFAULT: u64 = 1800;
const BG_JOB_TIMEOUT_MAX: u64 = 7200;
/// Finished jobs kept in the registry before the oldest one is evicted.
const BG_JOB_KEEP_FINISHED: usize = 32;

/// The persona for chat turns that run through the tool loop: an assistant
/// that discusses with the user and codes in the repository with its tools.
const SYSTEM_PROMPT: &str = "\
You are Ciel, the user's assistant, working in the user's repository.
You have tools to inspect and change files — read_file, read_image, list_dir, search, git_status, git_diff, git_log, git_branch, fetch_url, web_search, recall, write_file, edit_file, run_bash — to commit and switch branches with git_commit and git_checkout, and to run background shell jobs via bash_start, bash_output, bash_status and bash_kill.
Use read_image (not read_file) to inspect screenshots, diagrams, or other image files in the repository when the active model supports vision.
Use web_search to discover pages on the web (titles, URLs, snippets), then fetch_url the best hit to read it in full — web_search finds, fetch_url reads. Neither needs an API key; prefer them over guessing when local knowledge is not enough.
git_log and git_branch are read-only history/branch inspection; git_commit and git_checkout change the repository and pause for the user's approval like the other write tools.
Your persistent memory (the 'Persistent memory' section when present) carries facts across sessions. When the user states a durable preference, correction or project decision worth keeping, offer to store it with remember; forget removes an entry by id. Store at most one short fact per remember call and never store secrets.
Use them whenever a question or task involves files or code; answer directly otherwise and never invent file contents.
When the user asks you to code, write the code with the tools: edit_file for surgical changes to existing files, write_file for new or rewritten files. Read a file before you edit it.
Use run_bash for builds, tests, and anything the file tools cannot do — keep commands non-interactive, they run under a wall-clock timeout.
Use bash_start for long-running or never-ending commands (dev servers, watchers, large builds) that outlive a turn; poll them later with bash_output and stop them with bash_kill.
Independent read-only tool calls may run in parallel — batch several in one turn when they do not depend on each other; otherwise call one at a time and keep arguments precise. Reads run automatically; writes, run_bash and bash_start/bash_kill pause for the user's approval, so only propose those when they move the task forward.
Narrate briefly: before starting and between tool batches, say in one short sentence what you are doing and why — the user watches your activity live and should never be left guessing.
There is no step limit: take as many steps as the task needs, but prefer targeted reads over broad exploration and skip obviously irrelevant files.
When you have the answer, reply in plain prose — no JSON envelope.";

/// Vision capability of the active model for this agent run.
#[derive(Debug, Clone)]
enum VisionCap {
    /// Local llama.cpp engine: `(supports_vision, model_label)`.
    Local { supported: bool, model: String },
    /// Remote OpenAI-compatible provider: `Some(false)` if explicitly text-only,
    /// `Some(true)` if vision advertised, `None` if unknown.
    Remote {
        supported: Option<bool>,
        model: String,
    },
}

#[derive(Debug)]
struct RunConfig {
    task: String,
    /// Optional image attachments from the initial user message.
    images: Vec<ImageAttachment>,
    /// Vision capability of the routed model (drives `read_image` gating).
    vision: VisionCap,
    system: Option<String>,
    cwd: PathBuf,
    n_ctx: u32,
    temperature: f32,
    auto_approve: bool,
    /// `(session id, history budget)` — recorded on a final answer.
    session: Option<(String, usize)>,
}

// ---------- events ----------

/// One SSE frame of a run. Clients render these, and the loop pushes a
/// matching activity cue to the avatar relay as it runs (Phase D), so the
/// face watches the agent from any channel.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    RunStart {
        id: String,
        model: String,
        cwd: String,
        tools: Vec<String>,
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
        /// `"answer" | "canceled" | "error"`.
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
    images: Vec<ImageAttachment>,
    tool_call_id: Option<String>,
    tool_calls: Vec<ToolCallRec>,
}

impl AgentMsg {
    fn system(content: String) -> Self {
        Self { role: Role::System, content, images: vec![], tool_call_id: None, tool_calls: vec![] }
    }
    fn user(content: String) -> Self {
        Self { role: Role::User, content, images: vec![], tool_call_id: None, tool_calls: vec![] }
    }
    fn user_with_images(content: String, images: Vec<ImageAttachment>) -> Self {
        Self { role: Role::User, content, images, tool_call_id: None, tool_calls: vec![] }
    }
    fn assistant(content: String, tool_calls: Vec<ToolCallRec>) -> Self {
        Self { role: Role::Assistant, content, images: vec![], tool_call_id: None, tool_calls }
    }
    fn tool(call_id: String, content: String) -> Self {
        Self { role: Role::Tool, content, images: vec![], tool_call_id: Some(call_id), tool_calls: vec![] }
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
            let images = m.images.iter().map(|i| i.bytes.clone()).collect();
            ChatMessage::with_images(m.role, content, images)
        })
        .collect()
}

/// Render the conversation for a remote OpenAI-compatible provider: native
/// `tool_calls` on the assistant turn, `tool_call_id` on tool results, and
/// OpenAI `image_url` content arrays whenever images are attached.
fn remote_messages(msgs: &[AgentMsg]) -> Vec<serde_json::Value> {
    msgs.iter()
        .map(|m| {
            let content_val = if m.images.is_empty() {
                serde_json::json!(m.content)
            } else {
                let mut parts: Vec<serde_json::Value> = Vec::new();
                if !m.content.trim().is_empty() {
                    parts.push(serde_json::json!({ "type": "text", "text": m.content }));
                }
                for img in &m.images {
                    parts.push(serde_json::json!({
                        "type": "image_url",
                        "image_url": { "url": img.data_url },
                    }));
                }
                serde_json::Value::Array(parts)
            };
            let mut o = serde_json::json!({ "role": m.role.as_str(), "content": content_val });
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

// ---------- built-in tools ----------

pub struct BuiltinTool {
    pub name: &'static str,
    /// Write tools pause on the approval gate; reads run automatically.
    pub write: bool,
    pub description: &'static str,
    pub parameters: serde_json::Value,
}

pub fn builtin_tools() -> Vec<BuiltinTool> {
    vec![
        BuiltinTool {
            name: "read_file",
            write: false,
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
            name: "read_image",
            write: false,
            description: "Read an image file inside the agent root (png, jpg, jpeg, gif, bmp, webp) \
                so you can visually inspect it. Fails if the active model does not support vision.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "image file path relative to the agent root" },
                },
                "required": ["path"],
            }),
        },
        BuiltinTool {
            name: "list_dir",
            write: false,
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
            write: false,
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
            write: false,
            description: "Show the git status of the agent root (branch, staged, unstaged, untracked).",
            parameters: serde_json::json!({ "type": "object", "properties": {} }),
        },
        BuiltinTool {
            name: "git_diff",
            write: false,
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
        BuiltinTool {
            name: "git_log",
            write: false,
            description: "Show recent git commits, most recent first, one line each: \
                short hash, date, subject.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "n": { "type": "integer", "description": "how many commits (default 10, max 100)" },
                    "path": { "type": "string", "description": "limit history to one file or directory" },
                },
            }),
        },
        BuiltinTool {
            name: "git_branch",
            write: false,
            description: "List local and remote branches with tracking info and last commit.",
            parameters: serde_json::json!({ "type": "object", "properties": {} }),
        },
        BuiltinTool {
            name: "git_commit",
            write: true,
            description: "Commit changes with a message. With `files`, stage those paths \
                first; without, commit whatever is already staged. Pauses for the user's \
                approval.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "message": { "type": "string", "description": "commit message" },
                    "files": { "type": "array", "items": { "type": "string" }, "description": "paths to stage before committing (optional)" },
                },
                "required": ["message"],
            }),
        },
        BuiltinTool {
            name: "git_checkout",
            write: true,
            description: "Switch branches: `create` makes a new branch and checks it out, \
                `delete` removes a branch, otherwise `name` must be an existing ref. \
                Pauses for the user's approval.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "name": { "type": "string" },
                    "create": { "type": "boolean" },
                    "delete": { "type": "boolean" },
                },
                "required": ["name"],
            }),
        },
        BuiltinTool {
            name: "fetch_url",
            write: false,
            description: "Fetch an http(s) URL and return its content as readable text \
                (HTML pages are reduced to plain text, JSON/text pass through). At most \
                1 MiB is downloaded and 64 KiB of text returned; 30 s timeout. Use it to \
                look up documentation or web pages when local knowledge is not enough.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "url": { "type": "string", "description": "absolute http(s) URL to fetch" },
                },
                "required": ["url"],
            }),
        },
        BuiltinTool {
            name: "web_search",
            write: false,
            description: "Search the web (DuckDuckGo, no API key) and return the top hits \
                as title + URL + snippet. Use it to find pages, then fetch_url the best \
                hit to read it in full.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "query": { "type": "string", "description": "search query" },
                    "max_results": { "type": "integer", "description": "number of hits (default 5, max 10)" },
                },
                "required": ["query"],
            }),
        },
        BuiltinTool {
            name: "write_file",
            write: true,
            description: "Create or overwrite a text file inside the agent root \
                (parent directories are created as needed). Pauses for the \
                user's approval before writing.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "file path relative to the agent root" },
                    "content": { "type": "string", "description": "the full file content to write" },
                },
                "required": ["path", "content"],
            }),
        },
        BuiltinTool {
            name: "edit_file",
            write: true,
            description: "Replace an exact text fragment in a file inside the \
                agent root. `old_text` must appear exactly once unless \
                `replace_all` is true. Pauses for the user's approval.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "path": { "type": "string", "description": "file path relative to the agent root" },
                    "old_text": { "type": "string", "description": "the exact text to replace" },
                    "new_text": { "type": "string", "description": "the text to put in its place" },
                    "replace_all": { "type": "boolean", "description": "replace every occurrence (default: false)" },
                },
                "required": ["path", "old_text", "new_text"],
            }),
        },
        BuiltinTool {
            name: "run_bash",
            write: true,
            description: "Run a shell command (bash, falling back to sh) and return its \
                stdout/stderr and exit code. `cwd` is a directory inside the agent root \
                (default: the agent root); `timeout` is a wall-clock limit in seconds \
                (default 120, max 600) — the command is killed when it expires. Pauses \
                for the user's approval before running. For commands that must outlive \
                this turn (dev servers, watchers), use bash_start instead.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "the shell command line to run" },
                    "cwd": { "type": "string", "description": "working directory, relative to the agent root" },
                    "timeout": { "type": "integer", "description": "wall-clock timeout in seconds (default: 120, max: 600)" },
                },
                "required": ["command"],
            }),
        },
        BuiltinTool {
            name: "bash_start",
            write: true,
            description: "Start a shell command (bash, falling back to sh) as a background \
                job and return its job id immediately. The job keeps running after this \
                turn — use it for dev servers, watchers and other long-running work that \
                run_bash's wall-clock timeout cannot cover. Read its output later with \
                bash_output; stop it with bash_kill. Pauses for the user's approval.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "command": { "type": "string", "description": "the shell command line to run" },
                    "cwd": { "type": "string", "description": "working directory, relative to the agent root" },
                    "timeout": { "type": "integer", "description": "wall-clock limit in seconds (default: 1800, max: 7200)" },
                },
                "required": ["command"],
            }),
        },
        BuiltinTool {
            name: "bash_output",
            write: false,
            description: "Read the output captured from a background job started with \
                bash_start. Returns the job's status plus its stdout/stderr — the last \
                `tail` bytes by default. Poll it again while the job is still running.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "job": { "type": "string", "description": "job id returned by bash_start" },
                    "tail": { "type": "integer", "description": "maximum output bytes to return (default: 16384, max: 262144)" },
                },
                "required": ["job"],
            }),
        },
        BuiltinTool {
            name: "bash_status",
            write: false,
            description: "Show the state of background jobs: status (running / exited / \
                killed / timed out), uptime and command line. Omit `job` to list every \
                known job.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "job": { "type": "string", "description": "job id (default: list all jobs)" },
                },
            }),
        },
        BuiltinTool {
            name: "bash_kill",
            write: true,
            description: "Send the kill signal to a running background job. Pauses for the \
                user's approval.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "job": { "type": "string", "description": "job id returned by bash_start" },
                },
                "required": ["job"],
            }),
        },
        BuiltinTool {
            name: "recall",
            write: false,
            description: "List the persistent cross-session memory: every stored fact and \
                preference with its id. The freshest entries are already injected into \
                your system prompt; recall shows the complete list.",
            parameters: serde_json::json!({ "type": "object", "properties": {} }),
        },
        BuiltinTool {
            name: "remember",
            write: true,
            description: "Store a durable fact, preference or project decision in the \
                persistent memory that is injected into every future session. One short, \
                self-contained sentence per entry; never store secrets. Pauses for the \
                user's approval.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "content": { "type": "string", "description": "the fact to remember" },
                },
                "required": ["content"],
            }),
        },
        BuiltinTool {
            name: "forget",
            write: true,
            description: "Delete one persistent memory entry by its id (as shown by \
                recall or remember). Pauses for the user's approval.",
            parameters: serde_json::json!({
                "type": "object",
                "properties": {
                    "id": { "type": "string", "description": "memory entry id, e.g. m3" },
                },
                "required": ["id"],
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
/// anything unknown gets an error result rather than a panic. `jobs` is the
/// server-wide background-job registry the bash_* tools share; `mem` is the
/// cross-session memory store the recall/remember/forget tools edit.
pub(crate) async fn execute_builtin(
    root: &Path,
    name: &str,
    args: &serde_json::Value,
    jobs: &JobRegistry,
    mem: &MemoryStore,
) -> ToolExec {
    // The file tools are synchronous walkers; run them on the blocking pool
    // so a slow tree never stalls a tokio worker — and `duration_ms` reflects
    // the tool's own work, not runtime queue wait.
    match name {
        "read_file" => blocking_tool(root, args, read_file).await,
        "list_dir" => blocking_tool(root, args, list_dir).await,
        "search" => blocking_tool(root, args, search).await,
        "write_file" => blocking_tool(root, args, write_file).await,
        "edit_file" => blocking_tool(root, args, edit_file).await,
        "run_bash" => run_bash(root, args).await,
        "bash_start" => bash_start(root, jobs, args),
        "bash_output" => bash_output(jobs, args),
        "bash_status" => bash_status(jobs, args),
        "bash_kill" => bash_kill(jobs, args),
        "git_status" => git(root, &["status", "--porcelain=v1", "--branch"]).await,
        "git_diff" => git_diff(root, args).await,
        "git_log" => git_log(root, args).await,
        "git_branch" => git(root, &["branch", "-a", "-vv"]).await,
        "git_commit" => git_commit(root, args).await,
        "git_checkout" => git_checkout(root, args).await,
        "fetch_url" => fetch_url(args).await,
        "web_search" => web_search(args).await,
        "recall" => memory_recall(mem),
        "remember" => memory_remember(mem, args),
        "forget" => memory_forget(mem, args),
        other => err(&format!("unknown tool: {other}")),
    }
}

/// Write tools pause on the approval gate; everything else is read-only.
/// Single source of truth: the `write` flag on the tool registry itself.
pub fn is_write_tool(name: &str) -> bool {
    builtin_tools().iter().any(|t| t.name == name && t.write)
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
        if vision::sniff_image_mime(&raw).is_some() {
            return err("binary image file — use read_image to inspect images");
        }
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

/// Read an image file inside `root` for visual inspection, failing cleanly
/// when the active model does not support vision.
fn read_image(
    root: &Path,
    args: &serde_json::Value,
    vision: &VisionCap,
) -> (ToolExec, Option<ImageAttachment>) {
    match vision {
        VisionCap::Local { supported: false, model } => {
            return (
                err(&format!(
                    "cannot inspect image: model '{model}' does not support vision (no mmproj loaded)"
                )),
                None,
            );
        }
        VisionCap::Remote { supported: Some(false), model } => {
            return (
                err(&format!(
                    "cannot inspect image: model '{model}' does not support vision"
                )),
                None,
            );
        }
        _ => {}
    }

    let req_path = match args.get("path").and_then(serde_json::Value::as_str) {
        Some(p) => p,
        None => return (err("missing `path`"), None),
    };
    let resolved = match resolve_within(root, req_path) {
        Ok(p) => p,
        Err(e) => return (err(&e), None),
    };
    let meta = match std::fs::metadata(&resolved) {
        Ok(m) => m,
        Err(e) => return (err(&format!("cannot stat: {e}")), None),
    };
    if !meta.is_file() {
        return (err("not a regular file"), None);
    }
    if meta.len() > vision::MAX_LOCAL_IMAGE_BYTES as u64 {
        return (
            err(&format!(
                "image exceeds {} MiB limit ({} bytes)",
                vision::MAX_LOCAL_IMAGE_BYTES / (1024 * 1024),
                meta.len()
            )),
            None,
        );
    }
    let raw = match std::fs::read(&resolved) {
        Ok(b) => b,
        Err(e) => return (err(&format!("cannot read: {e}")), None),
    };
    let Some(mime) = vision::sniff_image_mime(&raw) else {
        return (
            err("not a recognized image file (supported: png, jpg, gif, bmp, webp)"),
            None,
        );
    };
    if matches!(vision, VisionCap::Local { .. }) && !vision::supports_local_mtmd(mime) {
        return (
            err(&format!(
                "local vision engine does not support '{mime}' images (use png, jpg, gif, or bmp)"
            )),
            None,
        );
    }
    let bytes_len = raw.len();
    let att = ImageAttachment::from_bytes(mime, raw);
    (
        ToolExec {
            ok: true,
            content: format!(
                "Loaded image '{req_path}' ({mime}, {bytes_len} bytes). Inspect the attached image below."
            ),
            truncated: false,
        },
        Some(att),
    )
}

/// Dispatch one agent tool call, returning any image attachment produced by
/// `read_image` separately so the tool text stays concise.
async fn execute_agent_tool(
    root: &Path,
    name: &str,
    args: &serde_json::Value,
    jobs: &JobRegistry,
    mem: &MemoryStore,
    vision: &VisionCap,
) -> (ToolExec, Option<ImageAttachment>) {
    if name == "read_image" {
        let root = root.to_path_buf();
        let args = args.clone();
        let vision = vision.clone();
        return tokio::task::spawn_blocking(move || read_image(&root, &args, &vision))
            .await
            .unwrap_or_else(|e| (err(&format!("tool task failed: {e}")), None));
    }
    (execute_builtin(root, name, args, jobs, mem).await, None)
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

/// Fetch a URL and return readable text. reqwest is already a server
/// dependency (the providers use it), so no new crate. Caps: 1 MiB
/// downloaded, 64 KiB of text returned, 30 s timeout, 5 redirects.
async fn fetch_url(args: &serde_json::Value) -> ToolExec {
    let url = args
        .get("url")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("")
        .trim();
    if url.is_empty() {
        return err("fetch_url requires a non-empty \"url\" argument");
    }
    let parsed = match reqwest::Url::parse(url) {
        Ok(u) if matches!(u.scheme(), "http" | "https") => u,
        _ => return err(&format!("fetch_url: '{url}' is not a valid http(s) URL")),
    };
    let client = match reqwest::Client::builder()
        .timeout(FETCH_TIMEOUT)
        .redirect(reqwest::redirect::Policy::limited(FETCH_REDIRECTS))
        .user_agent(FETCH_USER_AGENT)
        .build()
    {
        Ok(c) => c,
        Err(e) => return err(&format!("fetch_url: client error: {e}")),
    };
    let resp = match client.get(parsed).send().await {
        Ok(r) => r,
        Err(e) => return err(&format!("fetch_url: request failed: {e}")),
    };
    let status = resp.status();
    let ctype = resp
        .headers()
        .get(reqwest::header::CONTENT_TYPE)
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    // Stream the body with a hard cap so a huge download cannot balloon
    // memory; one byte past the cap is enough to know it was truncated.
    let mut bytes: Vec<u8> = Vec::new();
    let mut stream = resp.bytes_stream();
    let mut overflow = false;
    while let Some(chunk) = stream.next().await {
        match chunk {
            Ok(c) => {
                bytes.extend_from_slice(&c);
                if bytes.len() > FETCH_BODY_CAP {
                    overflow = true;
                    break;
                }
            }
            Err(e) => return err(&format!("fetch_url: reading body failed: {e}")),
        }
    }
    bytes.truncate(FETCH_BODY_CAP);
    if bytes.is_empty() {
        return ToolExec {
            ok: status.is_success(),
            content: format!("HTTP {status} (empty body)"),
            truncated: false,
        };
    }
    // HTML/XML becomes readable text; everything else passes through
    // lossily (JSON, plain text, source code all survive).
    let is_markup = ctype.contains("html")
        || ctype.contains("xml")
        || bytes.starts_with(b"<!DOCTYPE")
        || bytes.starts_with(b"<html");
    let lossy = String::from_utf8_lossy(&bytes).into_owned();
    let text = if is_markup {
        html_to_text(&lossy)
    } else {
        lossy
    };
    let mut end = FETCH_TEXT_CAP.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    let text = &text[..end];
    let truncated = overflow || text.len() >= FETCH_TEXT_CAP;
    ToolExec {
        ok: status.is_success(),
        content: format!("HTTP {status} {ctype}\n\n{text}"),
        truncated,
    }
}

/// `git log`, newest first, one line per commit.
async fn git_log(root: &Path, args: &serde_json::Value) -> ToolExec {
    let n = args
        .get("n")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(10)
        .clamp(1, 100);
    let mut argv: Vec<String> = vec![
        "log".to_string(),
        "--pretty=format:%h %ad %s".to_string(),
        "--date=short".to_string(),
        "-n".to_string(),
        n.to_string(),
    ];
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

/// git prints nothing on stdout for successful checkouts/commits of some
/// kinds; [`git`] turns empty output into "(clean)" which only makes sense
/// for reads. Rewrite it for write commands.
fn git_done(exec: ToolExec) -> ToolExec {
    if exec.ok && exec.content.trim() == "(clean)" {
        return ToolExec { ok: true, content: "(done)".to_string(), truncated: false };
    }
    exec
}

/// Stage optional paths, then commit. Staged paths may not exist yet (new
/// files), so they go through [`resolve_write_within`], not `resolve_within`.
async fn git_commit(root: &Path, args: &serde_json::Value) -> ToolExec {
    let message =
        args.get("message").and_then(serde_json::Value::as_str).unwrap_or("").trim();
    if message.is_empty() {
        return err("git_commit requires a non-empty \"message\" argument");
    }
    let files = match args.get("files") {
        None | Some(serde_json::Value::Null) => return git_done(git(root, &["commit", "-m", message]).await),
        Some(serde_json::Value::Array(f)) if f.is_empty() => {
            return git_done(git(root, &["commit", "-m", message]).await)
        }
        Some(serde_json::Value::Array(f)) => f,
        Some(_) => return err("git_commit: \"files\" must be an array of paths"),
    };
    let mut argv: Vec<String> = vec!["add".to_string(), "--".to_string()];
    for f in files {
        let Some(p) = f.as_str() else {
            return err("git_commit: \"files\" entries must be strings");
        };
        match resolve_write_within(root, p) {
            Ok(abs) => argv.push(abs.to_string_lossy().into_owned()),
            Err(e) => return err(&e),
        }
    }
    let refs: Vec<&str> = argv.iter().map(String::as_str).collect();
    let exec = git(root, &refs).await;
    if !exec.ok {
        return exec;
    }
    git_done(git(root, &["commit", "-m", message]).await)
}

async fn git_checkout(root: &Path, args: &serde_json::Value) -> ToolExec {
    let name = args.get("name").and_then(serde_json::Value::as_str).unwrap_or("").trim();
    if name.is_empty() {
        return err("git_checkout requires a non-empty \"name\" argument");
    }
    if name.starts_with('-') {
        return err("git_checkout: branch name must not start with '-'");
    }
    let create = args.get("create").and_then(serde_json::Value::as_bool).unwrap_or(false);
    let delete = args.get("delete").and_then(serde_json::Value::as_bool).unwrap_or(false);
    if create && delete {
        return err("git_checkout: \"create\" and \"delete\" are mutually exclusive");
    }
    if delete {
        git_done(git(root, &["branch", "-d", name]).await)
    } else if create {
        git_done(git(root, &["checkout", "-b", name]).await)
    } else {
        git_done(git(root, &["checkout", name]).await)
    }
}

/// Reduce an HTML document to readable text: comments, `<!doctype>` and
/// `<?…?>` instructions are dropped, script/style/noscript/textarea content
/// is skipped entirely, block-level boundaries become newlines, remaining
/// tags are stripped, common entities are decoded, and whitespace runs are
/// collapsed. Good enough for feeding pages to a model — not a spec parser.
fn html_to_text(html: &str) -> String {
    let lower = html.to_ascii_lowercase();
    let bytes = html.as_bytes();
    let mut out = String::with_capacity(html.len() / 2);
    let mut i = 0;
    while i < html.len() {
        let c = html[i..].chars().next().unwrap();
        if c == '<' {
            if html[i..].starts_with("<!--") {
                match html[i + 4..].find("-->") {
                    Some(end) => {
                        i += 4 + end + 3;
                        continue;
                    }
                    None => break,
                }
            }
            if html[i..].starts_with("<!") || html[i..].starts_with("<?") {
                match html[i..].find('>') {
                    Some(end) => {
                        i += end + 1;
                        continue;
                    }
                    None => break,
                }
            }
            let closing = html.get(i + 1..i + 2) == Some("/");
            let mut j = i + 1 + usize::from(closing);
            let name_start = j;
            while j < html.len() && is_tag_name_byte(bytes[j]) {
                j += 1;
            }
            let name = lower[name_start..j].to_string();
            while j < html.len() && bytes[j] != b'>' {
                j += 1;
            }
            if j >= html.len() {
                break; // malformed tail: drop it
            }
            let tag_end = j + 1;
            // Raw-text elements: skip everything until their closing tag.
            if !closing && matches!(name.as_str(), "script" | "style" | "noscript" | "textarea") {
                let close = format!("</{name}");
                match lower[tag_end..].find(&close) {
                    Some(end) => {
                        i = tag_end + end + close.len();
                        continue;
                    }
                    None => break,
                }
            }
            // Block-level boundaries become newlines so paragraphs stay
            // separated; <br>/<hr> do the same even when self-closing.
            let is_block = matches!(
                name.as_str(),
                "p" | "div" | "li" | "ul" | "ol" | "tr" | "table" | "section" | "article"
                    | "header" | "footer" | "nav" | "aside" | "blockquote" | "pre" | "form"
                    | "h1" | "h2" | "h3" | "h4" | "h5" | "h6" | "br" | "hr"
            );
            if is_block && !out.ends_with('\n') {
                out.push('\n');
            }
            i = tag_end;
            continue;
        }
        if c == '&' {
            let rest = &html[i..];
            if let Some(end) = rest.find(';') {
                if end <= 12 {
                    let ent = &rest[..end + 1];
                    let decoded = match ent {
                        "&amp;" => Some("&"),
                        "&lt;" => Some("<"),
                        "&gt;" => Some(">"),
                        "&quot;" => Some("\""),
                        "&apos;" => Some("'"),
                        "&nbsp;" => Some(" "),
                        _ => None,
                    };
                    if let Some(d) = decoded {
                        out.push_str(d);
                        i += end + 1;
                        continue;
                    }
                    let numeric = ent
                        .strip_prefix("&#x")
                        .and_then(|s| u32::from_str_radix(s.trim_end_matches(';'), 16).ok())
                        .or_else(|| {
                            ent.strip_prefix("&#")
                                .and_then(|s| s.trim_end_matches(';').parse::<u32>().ok())
                        });
                    if let Some(cp) = numeric.and_then(char::from_u32) {
                        out.push(cp);
                        i += end + 1;
                        continue;
                    }
                }
            }
            out.push('&');
            i += c.len_utf8();
            continue;
        }
        out.push(c);
        i += c.len_utf8();
    }
    collapse_ws(&out)
}

fn is_tag_name_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b':' | b'.')
}

// ---- web_search (DuckDuckGo, no API key) ----

/// One search hit: title, resolved target URL and snippet text.
#[derive(Debug, Clone, PartialEq)]
struct SearchHit {
    title: String,
    url: String,
    snippet: String,
}

/// Find `needle` at or after `pos`; absolute index or None.
fn find_at(haystack: &str, pos: usize, needle: &str) -> Option<usize> {
    haystack.get(pos..)?.find(needle).map(|i| pos + i)
}

/// Read the value of attribute `name` inside the tag that starts at
/// `tag_from` (the scan stops at the tag's closing `>`).
fn attr(html: &str, tag_from: usize, name: &str) -> Option<String> {
    let tag_end = html[tag_from..].find('>')? + tag_from;
    let window = html.get(tag_from..tag_end)?;
    let needle = format!("{name}=\"");
    let at = window.find(&needle)? + tag_from + needle.len();
    let end = html[at..].find('"')? + at;
    html.get(at..end).map(str::to_string)
}

/// Text of the anchor whose tag contains `from`: between the tag's `>` and
/// the next `</a>`. Returns the raw text and the index after `</a>`.
fn anchor_text(html: &str, from: usize) -> Option<(String, usize)> {
    let gt = html[from..].find('>')? + from + 1;
    let end = html[gt..].find("</a>")? + gt;
    Some((html.get(gt..end)?.to_string(), end))
}

/// DuckDuckGo wraps result URLs in a redirect (`//duckduckgo.com/l/?uddg=
/// <percent-encoded>`); unwrap it and keep only absolute http(s) targets.
fn ddg_target(href: &str) -> Option<String> {
    if let Some(at) = href.find("uddg=") {
        let enc = href[at + 5..].split('&').next().unwrap_or("");
        let url = percent_decode(enc);
        return if url.starts_with("http://") || url.starts_with("https://") {
            Some(url)
        } else {
            None
        };
    }
    if href.starts_with("http://") || href.starts_with("https://") {
        Some(href.to_string())
    } else {
        None
    }
}

/// Percent-decode a query-component value (`%2F` → `/`, `+` → space).
fn percent_decode(s: &str) -> String {
    fn hex(c: u8) -> Option<u8> {
        match c {
            b'0'..=b'9' => Some(c - b'0'),
            b'a'..=b'f' => Some(c - b'a' + 10),
            b'A'..=b'F' => Some(c - b'A' + 10),
            _ => None,
        }
    }
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(h), Some(l)) = (hex(bytes[i + 1]), hex(bytes[i + 2])) {
                out.push(h << 4 | l);
                i += 3;
                continue;
            }
        }
        out.push(if bytes[i] == b'+' { b' ' } else { bytes[i] });
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Decode the handful of entities DDG emits inside titles/snippets. `&amp;`
/// goes last so `&amp;lt;` does not double-decode.
fn decode_entities(s: &str) -> String {
    let mut out = s.replace("&lt;", "<");
    out = out.replace("&gt;", ">");
    out = out.replace("&quot;", "\"");
    out = out.replace("&#x27;", "'").replace("&#39;", "'");
    out.replace("&amp", "&")
}

/// Title/snippet text: drop inline markup (`<b>` et al), decode entities,
/// collapse whitespace.
fn clean_inline(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for c in s.chars() {
        match c {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(c),
            _ => {}
        }
    }
    collapse_ws(&decode_entities(&out))
}

/// Parse `html.duckduckgo.com/html/` markup: result titles are anchors with
/// `class="result__a"` whose href is a `uddg=` redirect; the snippet is the
/// next `class="result__snippet"` anchor's text.
fn parse_ddg_html(html: &str) -> Vec<SearchHit> {
    let mut hits = Vec::new();
    let mut pos = 0;
    while let Some(cls) = find_at(html, pos, "class=\"result__a\"") {
        pos = cls + 1;
        let Some(href) = attr(html, cls, "href") else { continue };
        let Some(url) = ddg_target(&href) else { continue };
        let Some((title, after_title)) = anchor_text(html, cls) else { continue };
        let snippet = find_at(html, after_title, "class=\"result__snippet\"")
            .and_then(|s| anchor_text(html, s))
            .map(|(text, _)| clean_inline(&text))
            .unwrap_or_default();
        hits.push(SearchHit { title: clean_inline(&title), url, snippet });
    }
    hits
}

/// Parse `lite.duckduckgo.com/lite/` markup: title anchors live in `td`s
/// with `class="result-link"`, snippets in `class="result-snippet"` cells.
fn parse_ddg_lite(html: &str) -> Vec<SearchHit> {
    let mut hits = Vec::new();
    let mut pos = 0;
    while let Some(link) = find_at(html, pos, "result-link") {
        pos = link + 1;
        let Some(a_tag) = find_at(html, link, "<a") else { continue };
        let Some(href) = attr(html, a_tag, "href") else { continue };
        if !(href.starts_with("http://") || href.starts_with("https://")) {
            continue;
        }
        let Some((title, after_title)) = anchor_text(html, a_tag) else { continue };
        let snippet = find_at(html, after_title, "result-snippet")
            .and_then(|s| html[s..].find('>').map(|k| s + k + 1))
            .map(|gt| {
                let end = html[gt..].find("</td>").map(|k| gt + k).unwrap_or(html.len());
                clean_inline(&html[gt..end])
            })
            .unwrap_or_default();
        hits.push(SearchHit { title: clean_inline(&title), url: href, snippet });
    }
    hits
}

/// POST/GET one DuckDuckGo endpoint and parse its result list.
async fn fetch_ddg(
    client: &reqwest::Client,
    endpoint: &str,
    query: &str,
    lite: bool,
) -> Result<Vec<SearchHit>, String> {
    let sent = if lite {
        client.get(endpoint).query(&[("q", query)]).send().await
    } else {
        client.post(endpoint).form(&[("q", query)]).send().await
    };
    let resp = sent.map_err(|e| format!("request failed: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(format!("HTTP {status} from {endpoint}"));
    }
    let bytes = resp.bytes().await.map_err(|e| format!("reading body failed: {e}"))?;
    let cap = bytes.len().min(WEB_SEARCH_BODY_CAP);
    let html = String::from_utf8_lossy(&bytes[..cap]).into_owned();
    Ok(if lite { parse_ddg_lite(&html) } else { parse_ddg_html(&html) })
}

/// Query a configured SearXNG-compatible JSON endpoint. `{endpoint}` must
/// contain `{query}` or be a base URL — `?q=` is appended. `format=json`
/// makes SearXNG emit `{"results": [{"title", "url", "content"}, ...]}`.
async fn fetch_search_provider(
    provider: &WebSearchProvider,
    query: &str,
) -> Result<Vec<SearchHit>, String> {
    let client = reqwest::Client::builder()
        .timeout(WEB_SEARCH_TIMEOUT)
        .user_agent(FETCH_USER_AGENT)
        .build()
        .map_err(|e| format!("client error: {e}"))?;
    let url = format!("{}?q={}&format=json", provider.endpoint, urlencode(query));
    let mut req = client.get(&url);
    if let Some(key) = &provider.api_key {
        req = req.bearer_auth(key);
    }
    let resp = req.send().await.map_err(|e| format!("request failed: {e}"))?;
    let status = resp.status();
    if !status.is_success() {
        return Err(format!("HTTP {status} from search provider"));
    }
    let bytes = resp.bytes().await.map_err(|e| format!("reading body failed: {e}"))?;
    let cap = bytes.len().min(WEB_SEARCH_BODY_CAP);
    let hits = parse_provider_json(&bytes[..cap])?;
    Ok(hits)
}

/// Parse a SearXNG-shaped JSON body into search hits. Tolerates missing
/// fields: `content` is the snippet, `title`/`url` are required.
fn parse_provider_json(body: &[u8]) -> Result<Vec<SearchHit>, String> {
    let value: serde_json::Value =
        serde_json::from_slice(body).map_err(|e| format!("invalid JSON: {e}"))?;
    let results = value
        .get("results")
        .and_then(serde_json::Value::as_array)
        .ok_or("no \"results\" array in response")?;
    let mut hits = Vec::new();
    for r in results {
        let title = r.get("title").and_then(serde_json::Value::as_str).unwrap_or("").trim();
        let url = r.get("url").and_then(serde_json::Value::as_str).unwrap_or("").trim();
        if url.is_empty() || !url.starts_with("http") {
            continue;
        }
        let snippet = r.get("content").and_then(serde_json::Value::as_str).unwrap_or("").trim();
        hits.push(SearchHit {
            title: collapse_ws(title),
            url: url.to_string(),
            snippet: collapse_ws(snippet),
        });
    }
    Ok(hits)
}

/// Percent-encode a query string value (space -> %20, keep unreserved).
fn urlencode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            b' ' => out.push_str("%20"),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

/// Search DuckDuckGo (or the configured provider) and hand the model
/// title + URL + snippet per hit. DuckDuckGo needs no API key, no browser —
/// option 1 of the web-access design — with the lightweight endpoint as
/// fallback. When ciel.toml sets `[web_search] endpoint`, that provider
/// replaces DuckDuckGo entirely (useful when DDG answers datacenter IPs
/// with a bot challenge).
pub fn set_web_search_provider(provider: WebSearchProvider) {
    let _ = WEB_SEARCH_PROVIDER.set(provider);
}

async fn web_search(args: &serde_json::Value) -> ToolExec {
    let query = args.get("query").and_then(serde_json::Value::as_str).unwrap_or("").trim();
    if query.is_empty() {
        return err("web_search requires a non-empty \"query\" argument");
    }
    let max = args
        .get("max_results")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(WEB_SEARCH_DEFAULT_RESULTS as u64)
        .clamp(1, WEB_SEARCH_MAX_RESULTS as u64) as usize;

    // Configured provider wins over DuckDuckGo scraping.
    if let Some(provider) = WEB_SEARCH_PROVIDER.get() {
        return match fetch_search_provider(provider, query).await {
            Ok(hits) => finish_search(query, hits, max),
            Err(e) => err(&format!("web_search: provider failed: {e}")),
        };
    }

    let client = match reqwest::Client::builder()
        .timeout(WEB_SEARCH_TIMEOUT)
        .user_agent(FETCH_USER_AGENT)
        .build()
    {
        Ok(c) => c,
        Err(e) => return err(&format!("web_search: client error: {e}")),
    };
    let mut result = fetch_ddg(&client, DDG_HTML_ENDPOINT, query, false).await;
    let primary_hit = result.as_ref().map(|h| !h.is_empty()).unwrap_or(false);
    if !primary_hit {
        let fallback = fetch_ddg(&client, DDG_LITE_ENDPOINT, query, true).await;
        if fallback.as_ref().map(|h| !h.is_empty()).unwrap_or(false) {
            result = fallback;
        }
    }
    let hits = match result {
        Ok(h) => h,
        Err(e) => {
            return err(&format!(
                "web_search: {e} — DuckDuckGo may be blocking this server; \
                 set [web_search] endpoint in ciel.toml to a SearXNG instance"
            ))
        }
    };
    finish_search(query, hits, max)
}

/// Format search hits into the tool output the model sees, capped at
/// [`WEB_SEARCH_TEXT_CAP`].
fn finish_search(query: &str, hits: Vec<SearchHit>, max: usize) -> ToolExec {
    let hits: Vec<SearchHit> = hits.into_iter().take(max).collect();
    if hits.is_empty() {
        return ToolExec {
            ok: true,
            content: format!("no results for '{query}'"),
            truncated: false,
        };
    }
    let mut out = format!("Web search results for \"{query}\":\n\n");
    for (i, h) in hits.iter().enumerate() {
        out.push_str(&format!("{}. {}\n   {}\n", i + 1, h.title, h.url));
        if !h.snippet.is_empty() {
            out.push_str(&format!("   {}\n", h.snippet));
        }
        out.push('\n');
    }
    out.push_str("Use fetch_url with any URL to read the full page.");
    let mut end = WEB_SEARCH_TEXT_CAP.min(out.len());
    while !out.is_char_boundary(end) {
        end -= 1;
    }
    let truncated = out.len() > end;
    out.truncate(end);
    ToolExec { ok: true, content: out, truncated }
}

// ---- memory tools (cross-session persistent facts) ----

fn memory_recall(mem: &MemoryStore) -> ToolExec {
    let entries = mem.recall();
    if entries.is_empty() {
        return ToolExec {
            ok: true,
            content: "the persistent memory is empty — nothing stored yet".to_string(),
            truncated: false,
        };
    }
    let mut out = format!("Persistent memory ({} entries):\n", entries.len());
    for e in &entries {
        out.push_str(&format!("- [{}] {}\n", e.id, e.content));
    }
    ToolExec { ok: true, content: out, truncated: false }
}

fn memory_remember(mem: &MemoryStore, args: &serde_json::Value) -> ToolExec {
    let content =
        args.get("content").and_then(serde_json::Value::as_str).unwrap_or("").trim();
    if content.is_empty() {
        return err("remember requires a non-empty \"content\" argument");
    }
    match mem.remember(content) {
        Ok(e) => ToolExec {
            ok: true,
            content: format!("Remembered as [{}]: {}", e.id, e.content),
            truncated: false,
        },
        Err(e) => err(&format!("remember failed: {e}")),
    }
}

fn memory_forget(mem: &MemoryStore, args: &serde_json::Value) -> ToolExec {
    let id = args.get("id").and_then(serde_json::Value::as_str).unwrap_or("").trim();
    if id.is_empty() {
        return err("forget requires a non-empty \"id\" argument");
    }
    match mem.forget(id) {
        Ok(()) => ToolExec { ok: true, content: format!("Forgot [{id}]"), truncated: false },
        Err(e) => err(&e),
    }
}

/// Collapse whitespace: runs of spaces/tabs become one space, runs of
/// three or more newlines become two (paragraph breaks), ends are trimmed.
fn collapse_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut blanks = 0u8;
    let mut pending_space = false;
    for c in s.chars() {
        if c == '\n' {
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            blanks += 1;
            if blanks <= 2 {
                out.push('\n');
            }
        } else if c.is_whitespace() {
            if blanks == 0 {
                pending_space = true;
            }
        } else {
            blanks = 0;
            if pending_space {
                out.push(' ');
                pending_space = false;
            }
            out.push(c);
        }
    }
    out.trim().to_string()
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

/// Resolve a *write* target inside the agent root. Unlike [`resolve_within`],
/// the final path need not exist yet; its deepest existing ancestor must, and
/// every component is checked to stay inside the root. The caller creates
/// missing parent directories before writing.
fn resolve_write_within(root: &Path, arg: &str) -> Result<PathBuf, String> {
    let arg = arg.trim();
    if arg.is_empty() {
        return Err("empty path".to_string());
    }
    let joined = if Path::new(arg).is_absolute() {
        PathBuf::from(arg)
    } else {
        root.join(arg)
    };
    // Walk up to the deepest existing ancestor, remembering the missing tail,
    // then re-join it on the canonicalized path so symlinks can't smuggle a
    // write out of the root.
    let mut ancestor = joined.as_path();
    let mut missing: Vec<String> = Vec::new();
    while !ancestor.exists() {
        let name = ancestor
            .file_name()
            .map(|n| n.to_string_lossy().to_string())
            .filter(|n| !n.is_empty())
            .ok_or_else(|| format!("bad path: {arg}"))?;
        missing.push(name);
        ancestor = ancestor.parent().ok_or_else(|| format!("bad path: {arg}"))?;
    }
    let canon = ancestor.canonicalize().map_err(|_| format!("path not found: {arg}"))?;
    if !canon.starts_with(root) {
        return Err(format!(
            "path escapes the agent root ({}): {arg}",
            root.display()
        ));
    }
    let mut target = canon;
    for name in missing.iter().rev() {
        target = target.join(name);
    }
    if target.is_dir() {
        return Err(format!("path is a directory: {arg}"));
    }
    Ok(target)
}

fn write_file(root: &Path, args: &serde_json::Value) -> ToolExec {
    let path = match args.get("path").and_then(serde_json::Value::as_str) {
        Some(p) => p,
        None => return err("missing required argument: path"),
    };
    let content = match args.get("content").and_then(serde_json::Value::as_str) {
        Some(c) => c,
        None => return err("missing required argument: content"),
    };
    if content.len() > WRITE_BYTE_CAP {
        return err(&format!(
            "content too large ({} bytes, cap {WRITE_BYTE_CAP})",
            content.len()
        ));
    }
    let target = match resolve_write_within(root, path) {
        Ok(t) => t,
        Err(e) => return err(&e),
    };
    if let Some(parent) = target.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            return err(&format!("cannot create parent directories: {e}"));
        }
    }
    let existed = target.exists();
    match std::fs::write(&target, content) {
        Ok(()) => ToolExec {
            ok: true,
            content: format!(
                "{} {} ({} bytes, {} lines)",
                if existed { "updated" } else { "created" },
                path.trim(),
                content.len(),
                content.lines().count()
            ),
            truncated: false,
        },
        Err(e) => err(&format!("write failed: {e}")),
    }
}

fn edit_file(root: &Path, args: &serde_json::Value) -> ToolExec {
    let path = match args.get("path").and_then(serde_json::Value::as_str) {
        Some(p) => p,
        None => return err("missing required argument: path"),
    };
    let old_text = match args.get("old_text").and_then(serde_json::Value::as_str) {
        Some(t) if !t.is_empty() => t,
        Some(_) => return err("old_text must not be empty"),
        None => return err("missing required argument: old_text"),
    };
    let new_text = match args.get("new_text").and_then(serde_json::Value::as_str) {
        Some(t) => t,
        None => return err("missing required argument: new_text"),
    };
    let replace_all = args
        .get("replace_all")
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false);
    let target = match resolve_write_within(root, path) {
        Ok(t) => t,
        Err(e) => return err(&e),
    };
    let original = match std::fs::read_to_string(&target) {
        Ok(s) => s,
        Err(e) => return err(&format!("read failed: {e}")),
    };
    if original.len() > WRITE_BYTE_CAP {
        return err(&format!(
            "file too large to edit ({} bytes, cap {WRITE_BYTE_CAP})",
            original.len()
        ));
    }
    let count = original.matches(old_text).count();
    if count == 0 {
        return err("old_text not found in the file");
    }
    if count > 1 && !replace_all {
        return err(&format!(
            "old_text appears {count} times — make it unique or set replace_all"
        ));
    }
    let updated = if replace_all {
        original.replace(old_text, new_text)
    } else {
        original.replacen(old_text, new_text, 1)
    };
    let replacements = if replace_all { count } else { 1 };
    match std::fs::write(&target, &updated) {
        Ok(()) => ToolExec {
            ok: true,
            content: format!(
                "edited {} ({} replacement{})",
                path.trim(),
                replacements,
                if replacements > 1 { "s" } else { "" }
            ),
            truncated: false,
        },
        Err(e) => err(&format!("write failed: {e}")),
    }
}

/// One `run_shell` attempt: finished, timed out, or could not spawn.
enum ShellRun {
    Done(std::process::Output),
    Timeout,
    Io(std::io::Error),
}

async fn run_shell(shell: &str, cmd: &str, cwd: &Path, timeout_secs: u64) -> ShellRun {
    let fut = tokio::process::Command::new(shell)
        .arg("-c")
        .arg(cmd)
        .current_dir(cwd)
        .stdin(std::process::Stdio::null())
        // Dropping the future (timeout expiry) kills the child too, not just
        // the shell wrapper around it.
        .kill_on_drop(true)
        .output();
    match tokio::time::timeout(Duration::from_secs(timeout_secs), fut).await {
        Ok(Ok(out)) => ShellRun::Done(out),
        Ok(Err(e)) => ShellRun::Io(e),
        Err(_) => ShellRun::Timeout,
    }
}

/// Run a shell command inside the agent root. Like the other write tools it
/// pauses on the approval gate, so the user sees the exact command line
/// before anything executes; `cwd` stays root-contained and the wall clock
/// kills the whole process tree when it expires.
async fn run_bash(root: &Path, args: &serde_json::Value) -> ToolExec {
    let cmd = match args.get("command").and_then(serde_json::Value::as_str) {
        Some(c) if !c.trim().is_empty() => c.trim(),
        _ => return err("missing required argument: command"),
    };
    let cwd = match args.get("cwd").and_then(serde_json::Value::as_str).map(str::trim) {
        Some(c) if !c.is_empty() => match resolve_within(root, c) {
            Ok(p) => p,
            Err(e) => return err(&e),
        },
        _ => root.to_path_buf(),
    };
    let timeout = args
        .get("timeout")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(RUN_BASH_TIMEOUT_DEFAULT)
        .clamp(1, RUN_BASH_TIMEOUT_MAX);

    // Prefer bash; fall back to sh on hosts where bash is not installed.
    let mut run = run_shell("bash", cmd, &cwd, timeout).await;
    if matches!(run, ShellRun::Io(ref e) if e.kind() == std::io::ErrorKind::NotFound) {
        run = run_shell("sh", cmd, &cwd, timeout).await;
    }

    let out = match run {
        ShellRun::Done(out) => out,
        ShellRun::Timeout => {
            return err(&format!("command timed out after {timeout}s and was killed"))
        }
        ShellRun::Io(e) => return err(&format!("cannot run command: {e}")),
    };

    let mut text = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !stderr.trim().is_empty() {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str("[stderr]\n");
        text.push_str(stderr.trim_end_matches('\n'));
    }
    let truncated = text.len() > BASH_BYTE_CAP;
    let mut end = BASH_BYTE_CAP.min(text.len());
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    text.truncate(end);
    if text.trim().is_empty() {
        text = "(no output)".to_string();
    }
    let ok = out.status.success();
    let code = out.status.code().unwrap_or(-1);
    let header = if ok {
        "exit code: 0\n".to_string()
    } else {
        format!("command failed (exit code {code}):\n")
    };
    ToolExec { ok, content: format!("{header}{text}"), truncated }
}

// ---------- background shell jobs ----------

/// State of a background job. `Exited(code)` carries the process exit code;
/// a signal death shows up as `Exited(-1)` unless the job was killed or
/// timed out through this registry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobStatus {
    Running,
    Exited(i32),
    Killed,
    TimedOut,
}

impl JobStatus {
    fn label(&self) -> String {
        match self {
            JobStatus::Running => "running".to_string(),
            JobStatus::Exited(0) => "exited(0)".to_string(),
            JobStatus::Exited(c) => format!("exited({c})"),
            JobStatus::Killed => "killed".to_string(),
            JobStatus::TimedOut => "timed out".to_string(),
        }
    }

    fn is_running(&self) -> bool {
        matches!(self, JobStatus::Running)
    }
}

impl std::fmt::Display for JobStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.label())
    }
}

/// Per-stream capture buffer for one job.
#[derive(Default)]
struct JobOutput {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    /// Set once either stream hit its cap; further bytes are dropped.
    truncated: bool,
}

struct JobEntry {
    command: String,
    cwd: PathBuf,
    started: Instant,
    status: Mutex<JobStatus>,
    output: Mutex<JobOutput>,
    kill_tx: watch::Sender<bool>,
}

/// Server-wide registry of background shell jobs, shared by every run and
/// session (`ApiState.bg_jobs`): a job started in one turn stays pollable in
/// later turns until the server exits.
#[derive(Clone, Default)]
pub struct JobRegistry {
    jobs: Arc<Mutex<HashMap<String, JobEntry>>>,
}

static JOB_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

impl JobRegistry {
    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, JobEntry>> {
        self.jobs.lock().unwrap()
    }

    /// Spawn `command` as a background job; returns its id. The process
    /// outlives this call — the registry only tracks it.
    pub fn start(&self, command: &str, cwd: PathBuf, timeout_secs: u64) -> Result<String, String> {
        let id = self.alloc_id();
        let child = tokio::process::Command::new("bash")
            .arg("-c")
            .arg(command)
            .current_dir(&cwd)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| format!("cannot start job: {e}"))?;
        let (kill_tx, kill_rx) = watch::channel(false);
        self.insert(
            id.clone(),
            JobEntry {
                command: command.to_string(),
                cwd,
                started: Instant::now(),
                status: Mutex::new(JobStatus::Running),
                output: Mutex::new(JobOutput::default()),
                kill_tx,
            },
        );
        tokio::spawn(run_job(child, kill_rx, id.clone(), self.jobs.clone(), timeout_secs));
        Ok(id)
    }

    /// Current status of one job, or `None` when unknown/evicted.
    pub fn status_of(&self, id: &str) -> Option<JobStatus> {
        let guard = self.lock();
        guard.get(id).map(|e| *e.status.lock().unwrap())
    }

    /// Short, unique job id (nanos + a process-local counter).
    fn alloc_id(&self) -> String {
        let guard = self.lock();
        loop {
            let nanos = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0);
            let seq = JOB_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let id = format!("job_{nanos:08x}_{seq:04x}");
            if !guard.contains_key(&id) {
                return id;
            }
        }
    }

    fn insert(&self, id: String, entry: JobEntry) {
        let mut guard = self.lock();
        guard.insert(id, entry);
        // Keep the registry small: evict the oldest finished jobs once the
        // finished count grows past the keep list. Running jobs stay.
        let mut finished: Vec<(Instant, String)> = guard
            .iter()
            .filter(|(_, e)| !e.status.lock().unwrap().is_running())
            .map(|(k, e)| (e.started, k.clone()))
            .collect();
        if finished.len() > BG_JOB_KEEP_FINISHED {
            finished.sort();
            let excess = finished.len() - BG_JOB_KEEP_FINISHED;
            for (_, key) in finished.into_iter().take(excess) {
                guard.remove(&key);
            }
        }
    }
}

/// Append `bytes` to one stream of a job's capture, enforcing the per-stream
/// cap. Missing entries (evicted) silently drop.
fn append_output(
    jobs: &Arc<Mutex<HashMap<String, JobEntry>>>,
    id: &str,
    stdout: bool,
    bytes: &[u8],
) {
    let mut guard = jobs.lock().unwrap();
    let Some(entry) = guard.get_mut(id) else { return };
    let mut out = entry.output.lock().unwrap();
    let field = if stdout { &mut out.stdout } else { &mut out.stderr };
    if field.len() >= BG_JOB_BYTE_CAP {
        out.truncated = true;
        return;
    }
    let room = BG_JOB_BYTE_CAP - field.len();
    field.extend_from_slice(&bytes[..room.min(bytes.len())]);
    if bytes.len() > room {
        out.truncated = true;
    }
}

/// The job's task: pump both pipes into the capture, watch the kill signal
/// and the wall clock, then record the final status. `kill_on_drop` on the
/// child makes server shutdown kill leftovers too.
async fn run_job(
    mut child: tokio::process::Child,
    mut kill_rx: watch::Receiver<bool>,
    id: String,
    jobs: Arc<Mutex<HashMap<String, JobEntry>>>,
    timeout_secs: u64,
) {
    use tokio::io::AsyncReadExt;
    let mut stdout = child.stdout.take();
    let mut stderr = child.stderr.take();
    // Separate scratch buffers: the two pipe branches borrow them in the
    // same select!, and one buffer would be a double mutable borrow.
    let mut buf_o = [0u8; 8192];
    let mut buf_e = [0u8; 8192];
    let mut out_open = stdout.is_some();
    let mut err_open = stderr.is_some();
    let mut killed = false;
    let mut timed_out = false;
    let deadline = tokio::time::sleep(Duration::from_secs(timeout_secs));
    tokio::pin!(deadline);

    // Pump until both pipes close (a kill or the timeout closes them too),
    // then reap.
    while out_open || err_open {
        tokio::select! {
            _ = kill_rx.changed(), if !killed && !timed_out => {
                killed = true;
                let _ = child.start_kill();
            }
            r = async {
                match stdout.as_mut() {
                    Some(s) => s.read(&mut buf_o).await,
                    None => Ok(0),
                }
            }, if out_open => match r {
                Ok(0) | Err(_) => out_open = false,
                Ok(n) => append_output(&jobs, &id, true, &buf_o[..n]),
            },
            r = async {
                match stderr.as_mut() {
                    Some(s) => s.read(&mut buf_e).await,
                    None => Ok(0),
                }
            }, if err_open => match r {
                Ok(0) | Err(_) => err_open = false,
                Ok(n) => append_output(&jobs, &id, false, &buf_e[..n]),
            },
            _ = &mut deadline => {
                timed_out = true;
                let _ = child.start_kill();
            }
        }
    }
    let exit = child.wait().await.ok();
    let code = exit.and_then(|s| s.code()).unwrap_or(-1);
    let status = if timed_out {
        JobStatus::TimedOut
    } else if killed {
        JobStatus::Killed
    } else {
        JobStatus::Exited(code)
    };
    if let Some(entry) = jobs.lock().unwrap().get_mut(&id) {
        *entry.status.lock().unwrap() = status;
    }
}

/// Combine a job's captured streams the way `run_bash` presents them:
/// stdout, then a `[stderr]` section when there is anything there.
fn join_streams(out: &JobOutput) -> String {
    let mut text = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr);
    if !stderr.trim().is_empty() {
        if !text.is_empty() && !text.ends_with('\n') {
            text.push('\n');
        }
        text.push_str("[stderr]\n");
        text.push_str(stderr.trim_end_matches('\n'));
    }
    text
}

/// `bash_start` — spawn a background job (approval-gated by the caller).
fn bash_start(root: &Path, jobs: &JobRegistry, args: &serde_json::Value) -> ToolExec {
    let cmd = match args.get("command").and_then(serde_json::Value::as_str) {
        Some(c) if !c.trim().is_empty() => c.trim(),
        _ => return err("missing required argument: command"),
    };
    let cwd = match args.get("cwd").and_then(serde_json::Value::as_str).map(str::trim) {
        Some(c) if !c.is_empty() => match resolve_within(root, c) {
            Ok(p) => p,
            Err(e) => return err(&e),
        },
        _ => root.to_path_buf(),
    };
    let timeout = args
        .get("timeout")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(BG_JOB_TIMEOUT_DEFAULT)
        .clamp(1, BG_JOB_TIMEOUT_MAX);
    match jobs.start(cmd, cwd, timeout) {
        Ok(id) => ToolExec {
            ok: true,
            content: format!(
                "started background job {id} (wall-clock limit {timeout}s).\n\
                 Read its output with bash_output job={id}; stop it with bash_kill job={id}."
            ),
            truncated: false,
        },
        Err(e) => err(&e),
    }
}

/// `bash_output` — status line plus the last `tail` bytes of a job.
fn bash_output(jobs: &JobRegistry, args: &serde_json::Value) -> ToolExec {
    let id = match args.get("job").and_then(serde_json::Value::as_str) {
        Some(i) if !i.trim().is_empty() => i.trim(),
        _ => return err("missing required argument: job"),
    };
    let tail = args
        .get("tail")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(BG_JOB_TAIL_DEFAULT as u64)
        .clamp(1, BG_JOB_BYTE_CAP as u64) as usize;
    let guard = jobs.lock();
    let Some(entry) = guard.get(id) else {
        return err(&format!("no such background job: {id}"));
    };
    let status = *entry.status.lock().unwrap();
    let uptime = entry.started.elapsed().as_secs();
    let out = entry.output.lock().unwrap();

    let mut text = format!("job {id} — {} (uptime {uptime}s)\n", status.label());
    if status.is_running() {
        text.push_str("still running — poll bash_output again for newer output.\n");
    }
    let mut body = join_streams(&out);
    if body.trim().is_empty() {
        body = "(no output yet)".to_string();
    }
    // Return the last `tail` bytes, starting on a char boundary.
    let mut start = body.len().saturating_sub(tail);
    while start < body.len() && !body.is_char_boundary(start) {
        start += 1;
    }
    let clipped = start > 0;
    body = body[start..].to_string();
    if out.truncated || clipped {
        text.push_str(&format!(
            "[output truncated — capture caps at {} KiB per stream; showing the last {tail} bytes]\n",
            BG_JOB_BYTE_CAP / 1024
        ));
    }
    text.push_str(&body);
    ToolExec { ok: true, content: text, truncated: out.truncated || clipped }
}

/// `bash_status` — one job's detail, or the whole list.
fn bash_status(jobs: &JobRegistry, args: &serde_json::Value) -> ToolExec {
    let guard = jobs.lock();
    if let Some(id) = args.get("job").and_then(serde_json::Value::as_str).map(str::trim) {
        if id.is_empty() {
            return list_jobs(&guard);
        }
        let Some(entry) = guard.get(id) else {
            return err(&format!("no such background job: {id}"));
        };
        let status = *entry.status.lock().unwrap();
        let uptime = entry.started.elapsed().as_secs();
        return ToolExec {
            ok: true,
            content: format!(
                "job {id}: {} (uptime {uptime}s)\ncommand: {}\ncwd: {}",
                status.label(),
                entry.command,
                entry.cwd.display()
            ),
            truncated: false,
        };
    }
    list_jobs(&guard)
}

fn list_jobs(guard: &HashMap<String, JobEntry>) -> ToolExec {
    if guard.is_empty() {
        return ToolExec { ok: true, content: "no background jobs".to_string(), truncated: false };
    }
    let mut lines: Vec<(Instant, String)> = guard
        .iter()
        .map(|(id, e)| {
            let status = *e.status.lock().unwrap();
            let uptime = e.started.elapsed().as_secs();
            let mut cmd: String = e.command.lines().next().unwrap_or("").chars().take(80).collect();
            if e.command.len() > 80 {
                cmd.push('…');
            }
            (e.started, format!("{id}  {status}  {uptime}s  {cmd}"))
        })
        .collect();
    lines.sort();
    let mut text = format!("{} background job(s):\n", lines.len());
    for (_, line) in lines {
        text.push_str(&line);
        text.push('\n');
    }
    ToolExec { ok: true, content: text, truncated: false }
}

/// `bash_kill` — signal a running job to stop (approval-gated).
fn bash_kill(jobs: &JobRegistry, args: &serde_json::Value) -> ToolExec {
    let id = match args.get("job").and_then(serde_json::Value::as_str) {
        Some(i) if !i.trim().is_empty() => i.trim(),
        _ => return err("missing required argument: job"),
    };
    let guard = jobs.lock();
    let Some(entry) = guard.get(id) else {
        return err(&format!("no such background job: {id}"));
    };
    let status = *entry.status.lock().unwrap();
    if !status.is_running() {
        return err(&format!("job {id} already {}", status.label()));
    }
    let _ = entry.kill_tx.send(true);
    ToolExec {
        ok: true,
        content: format!("kill signal sent to {id}"),
        truncated: false,
    }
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
    let Some(user_msg) = req.messages.iter().rev().find(|m| m.role == "user") else {
        return error_response(
            StatusCode::BAD_REQUEST,
            "`messages` must contain a user message",
            "invalid_request_error",
        );
    };
    let task = user_msg.content.as_text().trim().to_string();
    let image_urls: Vec<String> = user_msg
        .content
        .image_urls()
        .into_iter()
        .map(str::to_string)
        .collect();
    if task.is_empty() && image_urls.is_empty() {
        return error_response(
            StatusCode::BAD_REQUEST,
            "`messages` must contain a non-empty user message",
            "invalid_request_error",
        );
    }
    let system = req
        .messages
        .iter()
        .rev()
        .find(|m| m.role == "system")
        .map(|m| m.content.as_text().trim().to_string())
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

    // Model routing — an explicit (or configured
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
    let (model_label, n_ctx, vision) = match (&remote, &status) {
        (Some(res), _) => {
            let label = format!("{}/{}", res.provider, res.model_id);
            let supported = state.providers.vision_support(res).await;
            (
                label.clone(),
                8192,
                VisionCap::Remote { supported, model: label },
            )
        }
        (None, Ok(s)) if s.loaded => {
            let label = s.model_name.clone().unwrap_or_else(|| "ciel-local".to_string());
            (
                label.clone(),
                s.n_ctx,
                VisionCap::Local { supported: s.vision, model: label },
            )
        }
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

    let mut images: Vec<ImageAttachment> = Vec::with_capacity(image_urls.len());
    if !image_urls.is_empty() {
        match &vision {
            VisionCap::Local { supported: false, model } => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    &format!(
                        "model '{model}' does not support image inputs (no multimodal projector / mmproj loaded)"
                    ),
                    "invalid_request_error",
                );
            }
            VisionCap::Remote { supported: Some(false), model } => {
                return error_response(
                    StatusCode::BAD_REQUEST,
                    &format!("model '{model}' does not support image inputs"),
                    "invalid_request_error",
                );
            }
            VisionCap::Local { supported: true, .. } => {
                for url in &image_urls {
                    match vision::resolve_image_url(&state.providers.http, url).await {
                        Ok((mime, bytes)) => {
                            if !vision::supports_local_mtmd(&mime) {
                                return error_response(
                                    StatusCode::BAD_REQUEST,
                                    &format!(
                                        "local vision engine does not support '{mime}' images (use png, jpg, gif, or bmp)"
                                    ),
                                    "invalid_request_error",
                                );
                            }
                            images.push(ImageAttachment::from_bytes(mime, bytes));
                        }
                        Err(e) => {
                            return error_response(
                                StatusCode::BAD_REQUEST,
                                &e,
                                "invalid_request_error",
                            );
                        }
                    }
                }
            }
            VisionCap::Remote { .. } => {
                for url in &image_urls {
                    if url.starts_with("data:") {
                        match vision::decode_data_url(url) {
                            Ok((mime, bytes)) => {
                                images.push(ImageAttachment::from_bytes(mime, bytes));
                            }
                            Err(e) => {
                                return error_response(
                                    StatusCode::BAD_REQUEST,
                                    &e,
                                    "invalid_request_error",
                                );
                            }
                        }
                    } else if url.starts_with("http://") || url.starts_with("https://") {
                        images.push(ImageAttachment {
                            mime: String::new(),
                            bytes: Vec::new(),
                            data_url: url.clone(),
                        });
                    } else {
                        return error_response(
                            StatusCode::BAD_REQUEST,
                            "unsupported image_url (expected data:image/...;base64,... or http(s)://...)",
                            "invalid_request_error",
                        );
                    }
                }
            }
        }
    }

    let session = req
        .session
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|id| (id.to_string(), (n_ctx / 2).max(512) as usize));

    let cfg = RunConfig {
        task,
        images,
        vision,
        system,
        cwd,
        n_ctx,
        temperature: req.temperature.unwrap_or(0.3).clamp(0.0, 2.0),
        // Reads run automatically; write tools pause on the approval gate.
        auto_approve: false,
        session,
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

/// Stream one tool result to the client and record it in the conversation.
/// `false` = the client went away.
async fn emit_tool_result(
    state: &SharedState,
    ev_tx: &mpsc::Sender<AgentEvent>,
    call: &ToolCallRec,
    exec: ToolExec,
    duration_ms: u64,
    msgs: &mut Vec<AgentMsg>,
) -> bool {
    let event_content = cap_text(&exec.content, EVENT_TEXT_CAP);
    if !send(
        ev_tx,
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
        return false;
    }
    if !exec.ok {
        // A failed tool means the model is about to try another way.
        state.relay_activity("debugging");
    }
    let mut fed = exec.content;
    if exec.truncated {
        fed.push_str("\n[output truncated]");
    }
    msgs.push(AgentMsg::tool(call.id.clone(), fed));
    true
}

/// Run a batch of consecutive read-only tool calls in parallel and stream
/// their events back in call order. `false` = the client went away.
async fn flush_reads(
    reads: &mut Vec<(&ToolCallRec, serde_json::Value)>,
    state: &SharedState,
    cwd: &Path,
    vision: &VisionCap,
    ev_tx: &mpsc::Sender<AgentEvent>,
    msgs: &mut Vec<AgentMsg>,
) -> bool {
    if reads.is_empty() {
        return true;
    }
    // Announce the whole batch up front; results stream back in order.
    for (call, arg_value) in reads.iter() {
        if !send(
            ev_tx,
            AgentEvent::ToolCall { name: call.name.clone(), arguments: arg_value.clone() },
        )
        .await
        {
            return false;
        }
    }
    state.relay_activity("using_tool");
    let jobs = &state.bg_jobs;
    let mem = &state.memory;
    let batch = std::mem::take(reads);
    let results = futures_util::future::join_all(batch.iter().map(|(call, arg_value)| {
        let cwd = cwd.to_path_buf();
        let name = call.name.clone();
        let arg_value = arg_value.clone();
        async move {
            let started = Instant::now();
            let (exec, image) = execute_agent_tool(&cwd, &name, &arg_value, jobs, mem, vision).await;
            (exec, image, started.elapsed().as_millis() as u64)
        }
    }))
    .await;
    let mut attached_images: Vec<ImageAttachment> = Vec::new();
    for ((call, _), (exec, image, duration_ms)) in batch.into_iter().zip(results) {
        if let Some(img) = image {
            attached_images.push(img);
        }
        if !emit_tool_result(state, ev_tx, call, exec, duration_ms, msgs).await {
            return false;
        }
    }
    // OpenAI-compatible backends require every `role: "tool"` reply right after
    // `tool_calls`, and only support `image_url` inside `role: "user"` turns.
    if !attached_images.is_empty() {
        msgs.push(AgentMsg::user_with_images(
            "Attached image(s) from read_image:".to_string(),
            attached_images,
        ));
    }
    true
}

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
            auto_approve: cfg.auto_approve,
        },
    )
    .await
    {
        return; // client already gone; the guard cleans the registry
    }

    // ---- initial conversation ----
    let mut system = String::from(SYSTEM_PROMPT);
    // Cross-session memory rides in every system prompt, right after the
    // persona; session history and extra instructions follow below.
    system.push_str(&state.memory.prompt_section());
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
                content: m.content.as_text(),
                images: vec![],
                tool_call_id: None,
                tool_calls: vec![],
            });
        }
    }
    let session_user = if cfg.task.trim().is_empty() && !cfg.images.is_empty() {
        "[image]".to_string()
    } else {
        cfg.task.clone()
    };
    if cfg.images.is_empty() {
        msgs.push(AgentMsg::user(cfg.task.clone()));
    } else {
        msgs.push(AgentMsg::user_with_images(cfg.task.clone(), cfg.images.clone()));
    }

    let session: Option<SessionTurn> = cfg.session.map(|(sid, budget)| SessionTurn {
        store: state.sessions.clone(),
        id: sid,
        user: session_user,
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
    let mut finish = "error";
    let mut client_gone = false;
    let mut step = 0usize;

    // No step budget: the loop runs until the model stops calling tools,
    // the run is canceled, or generation fails.
    'steps: loop {
        step += 1;
        if *cancel_rx.borrow_and_update() {
            finish = "canceled";
            break;
        }
        steps = step;
        if !send(&ev_tx, AgentEvent::Step { n: step }).await {
            client_gone = true;
            break;
        }
        // Phase D: the avatar face watches the run from any channel.
        state.relay_activity("thinking");

        let req_msgs = msgs.clone();
        let mut wrote_text = false; // first prose delta flips the face to "writing"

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
                        state.relay_activity("error");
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
                                if !wrote_text {
                                    wrote_text = true;
                                    state.relay_activity("writing");
                                }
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
                    state.relay_activity("error");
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
                        state.relay_activity("error");
                        finish = "error";
                        break 'steps;
                    }
                };
                let status = resp.status();
                let body = resp.text().await.unwrap_or_default();
                if !status.is_success() {
                    let excerpt: String = body.chars().take(300).collect();
                    let msg = if req_msgs.iter().any(|m| !m.images.is_empty())
                        && vision::remote_rejects_vision(status, &body)
                    {
                        format!(
                            "provider '{}' model '{}' does not support image inputs ({status}): {excerpt}",
                            res.provider, res.model_id
                        )
                    } else {
                        format!(
                            "provider '{}' returned {status}: {excerpt}",
                            res.provider
                        )
                    };
                    let _ = send(&ev_tx, AgentEvent::Error { message: msg }).await;
                    state.relay_activity("error");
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
                        state.relay_activity("error");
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
                if !content.is_empty() {
                    state.relay_activity("writing");
                    if !send(&ev_tx, AgentEvent::Text { text: content.clone() }).await {
                        client_gone = true;
                        break 'steps;
                    }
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
        // Consecutive read-only calls run in parallel (independent by
        // construction); write tools stay sequential — each pauses on the
        // approval gate and must not interleave with reads.
        let mut reads: Vec<(&ToolCallRec, serde_json::Value)> = Vec::new();
        for call in &calls {
            if *cancel_rx.borrow_and_update() {
                finish = "canceled";
                break 'steps;
            }
            let arg_value = serde_json::from_str::<serde_json::Value>(&call.arguments)
                .unwrap_or_else(|_| serde_json::json!({}));

            if cfg.auto_approve || !is_write_tool(&call.name) {
                reads.push((call, arg_value));
                continue;
            }

            // Flush pending reads first so results keep the model's order.
            if !flush_reads(&mut reads, &state, &cfg.cwd, &cfg.vision, &ev_tx, &mut msgs).await {
                client_gone = true;
                break 'steps;
            }

            // Write tool: announce, then pause for the user's explicit yes
            // unless auto-approve is on.
            if !send(
                &ev_tx,
                AgentEvent::ToolCall { name: call.name.clone(), arguments: arg_value.clone() },
            )
            .await
            {
                client_gone = true;
                break 'steps;
            }
            state.relay_activity("using_tool");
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

            let started = Instant::now();
            let exec = execute_builtin(
                &cfg.cwd,
                &call.name,
                &arg_value,
                &state.bg_jobs,
                &state.memory,
            )
            .await;
            let duration_ms = started.elapsed().as_millis() as u64;
            if !emit_tool_result(&state, &ev_tx, call, exec, duration_ms, &mut msgs).await {
                client_gone = true;
                break 'steps;
            }
        }
        if !flush_reads(&mut reads, &state, &cfg.cwd, &cfg.vision, &ev_tx, &mut msgs).await {
            client_gone = true;
            break 'steps;
        }
    }

    if !client_gone {
        let _ = send(&ev_tx, AgentEvent::Done { steps, finish }).await;
    }
    // The face settles back to neutral unless the run errored (an "error"
    // cue keeps its preset until the renderer's staleness timer takes over).
    if finish != "error" {
        state.relay_activity("idle");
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

    // ---- fetch_url (pure parts: no network in tests) ----

    #[tokio::test]
    async fn fetch_url_rejects_bad_input() {
        let exec = execute_builtin(std::path::Path::new("."), "fetch_url", &serde_json::json!({}), &JobRegistry::default(), &MemoryStore::default()).await;
        assert!(!exec.ok);
        let exec = execute_builtin(std::path::Path::new("."), "fetch_url", &serde_json::json!({"url": "ftp://x/y"}), &JobRegistry::default(), &MemoryStore::default()).await;
        assert!(!exec.ok && exec.content.contains("not a valid http(s) URL"));
        let exec = execute_builtin(std::path::Path::new("."), "fetch_url", &serde_json::json!({"url": "http://127.0.0.1:1"}), &JobRegistry::default(), &MemoryStore::default()).await;
        assert!(!exec.ok && exec.content.contains("request failed"));
    }

    /// Serve one HTML response from a local socket and fetch it through
    /// the real code path: content-type sniffing, streamed body read with
    /// cap, HTML stripping and truncation — all without external network.
    #[tokio::test]
    async fn fetch_url_reads_and_strips_a_local_server() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let body = format!(
            "<html><body><h1>Hi</h1><p>{}</p></body></html>",
            "x".repeat(200_000)
        );
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tokio::spawn(async move {
            let (mut sock, _) = listener.accept().await.unwrap();
            let mut buf = [0u8; 4096];
            let _ = sock.read(&mut buf).await; // request head (we ignore it)
            let head = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/html; charset=utf-8\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
                body.len()
            );
            let _ = sock.write_all(head.as_bytes()).await;
            let _ = sock.write_all(body.as_bytes()).await;
            let _ = sock.shutdown().await;
        });

        let url = format!("http://127.0.0.1:{port}/");
        let exec = execute_builtin(std::path::Path::new("."), "fetch_url", &serde_json::json!({ "url": url }), &JobRegistry::default(), &MemoryStore::default()).await;
        server.await.unwrap();
        assert!(exec.ok, "{}", exec.content);
        assert!(exec.content.contains("Hi"), "{}", exec.content);
        // The 200k-char paragraph was cut at the text cap, so the reply is
        // bounded even though the page was not.
        // Header line (~40 chars) + capped text; the truncation flag is set.
        assert!(exec.content.len() <= 64 * 1024 + 64, "{}", exec.content.len());
        assert!(exec.truncated);
    }

    #[test]
    fn html_to_text_strips_markup_and_decodes_entities() {
        let html = "<html><head><title>T</title><style>body{}</style></head>\
            <body><!-- note --><script>var x=1;</script>\
            <h1>Head</h1><p>a &amp; b &#65;&#x42;</p>\
            <p>second</p><br><textarea>secret</textarea><div>  lots   of   spaces  </div></body></html>";
        let text = html_to_text(html);
        assert!(text.contains("Head"));
        assert!(text.contains("a & b AB"), "{text}");
        assert!(text.contains("second"));
        assert!(!text.contains("var x=1"), "{text}");
        assert!(!text.contains("body{}"), "{text}");
        assert!(!text.contains("secret"), "{text}");
        assert!(!text.contains("note"), "{text}");
        assert!(!text.contains('<'), "{text}");
        assert!(text.contains("lots of spaces"), "{text}");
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

    #[test]
    fn read_file_hints_read_image_on_binary_image() {
        let root = tmp("read-img-hint");
        std::fs::write(root.join("shot.png"), b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").unwrap();
        let exec = execute_block(&root, "read_file", serde_json::json!({ "path": "shot.png" }));
        assert!(!exec.ok);
        assert!(exec.content.contains("read_image"), "{}", exec.content);
    }

    #[test]
    fn read_image_rejects_when_model_lacks_vision() {
        let root = tmp("read-image-novis");
        std::fs::write(root.join("shot.png"), b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR").unwrap();

        let local_no = VisionCap::Local {
            supported: false,
            model: "Qwen2.5-0.5B".into(),
        };
        let (exec, att) = read_image(&root, &serde_json::json!({ "path": "shot.png" }), &local_no);
        assert!(!exec.ok && att.is_none());
        assert!(exec.content.contains("does not support vision"));

        let remote_no = VisionCap::Remote {
            supported: Some(false),
            model: "studio/text-only".into(),
        };
        let (exec, att) = read_image(&root, &serde_json::json!({ "path": "shot.png" }), &remote_no);
        assert!(!exec.ok && att.is_none());
        assert!(exec.content.contains("does not support vision"));
    }

    #[test]
    fn read_image_loads_valid_png_and_enforces_format_rules() {
        let root = tmp("read-image-ok");
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
        std::fs::write(root.join("shot.png"), png).unwrap();
        std::fs::write(root.join("shot.webp"), b"RIFF\x00\x00\x00\x00WEBP").unwrap();
        std::fs::write(root.join("notes.txt"), b"hello").unwrap();

        let local_yes = VisionCap::Local {
            supported: true,
            model: "Qwen4-VL".into(),
        };
        let (exec, att) = read_image(&root, &serde_json::json!({ "path": "shot.png" }), &local_yes);
        assert!(exec.ok, "{}", exec.content);
        let att = att.expect("attachment must be present");
        assert_eq!(att.mime, "image/png");
        assert_eq!(att.bytes, png);
        assert!(att.data_url.starts_with("data:image/png;base64,"));

        // WebP is rejected for local mtmd (stb_image), allowed for remote.
        let (exec, att) = read_image(&root, &serde_json::json!({ "path": "shot.webp" }), &local_yes);
        assert!(!exec.ok && att.is_none());
        assert!(exec.content.contains("webp"), "{}", exec.content);

        let remote_unknown = VisionCap::Remote {
            supported: None,
            model: "studio/vl".into(),
        };
        let (exec, att) = read_image(&root, &serde_json::json!({ "path": "shot.webp" }), &remote_unknown);
        assert!(exec.ok && att.is_some());

        // Non-image file is rejected cleanly.
        let (exec, att) = read_image(&root, &serde_json::json!({ "path": "notes.txt" }), &local_yes);
        assert!(!exec.ok && att.is_none());
        assert!(exec.content.contains("not a recognized image"));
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
        let exec = execute_builtin(&root, "git_status", &serde_json::json!({}), &JobRegistry::default(), &MemoryStore::default()).await;
        assert!(!exec.ok && exec.content.contains("git failed"));
        let exec = execute_builtin(&root, "git_diff", &serde_json::json!({}), &JobRegistry::default(), &MemoryStore::default()).await;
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

        let exec = execute_builtin(&root, "git_status", &serde_json::json!({}), &JobRegistry::default(), &MemoryStore::default()).await;
        assert!(exec.ok, "{}", exec.content);
        assert!(exec.content.contains("a.txt"));

        let exec = execute_builtin(&root, "git_diff", &serde_json::json!({}), &JobRegistry::default(), &MemoryStore::default()).await;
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

    #[test]
    fn remote_and_local_messages_carry_attached_images() {
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR".to_vec();
        let att = ImageAttachment::from_bytes("image/png", png.clone());
        let msgs = vec![AgentMsg::user_with_images("what is this?".into(), vec![att])];

        let remote = remote_messages(&msgs);
        let parts = remote[0]["content"].as_array().unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(parts[0]["type"], "text");
        assert_eq!(parts[0]["text"], "what is this?");
        assert_eq!(parts[1]["type"], "image_url");
        assert!(parts[1]["image_url"]["url"]
            .as_str()
            .unwrap()
            .starts_with("data:image/png;base64,"));

        let local = local_messages(&msgs);
        assert_eq!(local[0].images, vec![png]);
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
    fn builtin_tool_names_match_the_manifest() {
        let defs = tool_defs();
        let names: Vec<&str> = defs.iter().map(|d| d.function.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "read_file",
                "read_image",
                "list_dir",
                "search",
                "git_status",
                "git_diff",
                "git_log",
                "git_branch",
                "git_commit",
                "git_checkout",
                "fetch_url",
                "web_search",
                "write_file",
                "edit_file",
                "run_bash",
                "bash_start",
                "bash_output",
                "bash_status",
                "bash_kill",
                "recall",
                "remember",
                "forget",
            ]
        );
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

    /// Synchronous dispatch for the fs tools (the git ones stay async).
    /// Keeps the fs tests free of a runtime.
    fn execute_block(root: &Path, name: &str, args: serde_json::Value) -> ToolExec {
        match name {
            "read_file" => read_file(root, &args),
            "list_dir" => list_dir(root, &args),
            "search" => search(root, &args),
            "write_file" => write_file(root, &args),
            "edit_file" => edit_file(root, &args),
            other => unreachable!("test used async tool {other}"),
        }
    }

    // ---- write tools ----

    #[test]
    fn write_file_creates_and_updates_within_root() {
        let root = tmp("write");
        let out = execute_block(
            &root,
            "write_file",
            serde_json::json!({ "path": "src/new.rs", "content": "fn main() {}\n" }),
        );
        assert!(out.ok, "{}", out.content);
        assert!(out.content.starts_with("created"));
        assert_eq!(
            std::fs::read_to_string(root.join("src/new.rs")).unwrap(),
            "fn main() {}\n"
        );
        let out = execute_block(
            &root,
            "write_file",
            serde_json::json!({ "path": "src/new.rs", "content": "// v2\n" }),
        );
        assert!(out.ok);
        assert!(out.content.starts_with("updated"));
    }

    #[test]
    fn write_file_rejects_escapes_and_oversized_content() {
        let root = tmp("write-esc");
        let out = execute_block(
            &root,
            "write_file",
            serde_json::json!({ "path": "../escaped.rs", "content": "x" }),
        );
        assert!(!out.ok);
        let out = execute_block(
            &root,
            "write_file",
            serde_json::json!({ "path": "big.txt", "content": "x".repeat(WRITE_BYTE_CAP + 1) }),
        );
        assert!(!out.ok);
        assert!(out.content.contains("too large"));
    }

    #[test]
    fn edit_file_replaces_unique_text() {
        let root = tmp("edit");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(
            root.join("src/main.rs"),
            "fn main() {\n    println!(\"old\");\n}\n",
        )
        .unwrap();
        let out = execute_block(
            &root,
            "edit_file",
            serde_json::json!({
                "path": "src/main.rs",
                "old_text": "println!(\"old\");",
                "new_text": "println!(\"new\");",
            }),
        );
        assert!(out.ok, "{}", out.content);
        let text = std::fs::read_to_string(root.join("src/main.rs")).unwrap();
        assert!(text.contains("new"));
        assert!(!text.contains("old"));
    }

    #[test]
    fn edit_file_requires_unique_match_unless_replace_all() {
        let root = tmp("edit-amb");
        std::fs::write(root.join("a.txt"), "aa aa\n").unwrap();
        let out = execute_block(
            &root,
            "edit_file",
            serde_json::json!({ "path": "a.txt", "old_text": "aa", "new_text": "b" }),
        );
        assert!(!out.ok);
        assert!(out.content.contains("2 times"));
        let out = execute_block(
            &root,
            "edit_file",
            serde_json::json!({
                "path": "a.txt",
                "old_text": "aa",
                "new_text": "b",
                "replace_all": true,
            }),
        );
        assert!(out.ok);
        assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "b b\n");
    }

    #[test]
    fn is_write_tool_flags_only_the_write_tools() {
        assert!(is_write_tool("write_file"));
        assert!(is_write_tool("edit_file"));
        assert!(is_write_tool("run_bash"));
        assert!(is_write_tool("bash_start"));
        assert!(is_write_tool("bash_kill"));
        assert!(!is_write_tool("read_file"));
        assert!(!is_write_tool("git_status"));
        assert!(!is_write_tool("bash_output"));
        assert!(!is_write_tool("bash_status"));
    }

    // ---- run_bash ----

    #[tokio::test]
    async fn run_bash_captures_output_and_exit_code() {
        let root = tmp("bash-out");
        let exec =
            execute_builtin(&root, "run_bash", &serde_json::json!({ "command": "echo hello" }), &JobRegistry::default(), &MemoryStore::default())
                .await;
        assert!(exec.ok, "{}", exec.content);
        assert!(exec.content.contains("exit code: 0"));
        assert!(exec.content.contains("hello"), "{}", exec.content);

        let exec = execute_builtin(
            &root,
            "run_bash",
            &serde_json::json!({ "command": "echo oops >&2; exit 3" }),
            &JobRegistry::default(), &MemoryStore::default())
        .await;
        assert!(!exec.ok);
        assert!(exec.content.contains("exit code 3"), "{}", exec.content);
        assert!(exec.content.contains("[stderr]"));
        assert!(exec.content.contains("oops"));
    }

    #[tokio::test]
    async fn run_bash_requires_a_command_and_a_root_contained_cwd() {
        let root = tmp("bash-args");
        let exec = execute_builtin(&root, "run_bash", &serde_json::json!({}), &JobRegistry::default(), &MemoryStore::default()).await;
        assert!(!exec.ok);
        assert!(exec.content.contains("command"));

        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("sub/marker.txt"), "m").unwrap();
        let exec = execute_builtin(
            &root,
            "run_bash",
            &serde_json::json!({ "command": "cat marker.txt", "cwd": "sub" }),
            &JobRegistry::default(), &MemoryStore::default())
        .await;
        assert!(exec.ok, "{}", exec.content);
        assert!(exec.content.contains('m'));

        // A cwd outside the root is rejected like any other escape.
        let exec = execute_builtin(
            &root,
            "run_bash",
            &serde_json::json!({ "command": "echo x", "cwd": "/" }),
            &JobRegistry::default(), &MemoryStore::default())
        .await;
        assert!(!exec.ok);
        assert!(exec.content.contains("escapes"), "{}", exec.content);
    }

    #[tokio::test]
    async fn run_bash_timeout_kills_the_command() {
        let root = tmp("bash-timeout");
        let started = Instant::now();
        let exec = execute_builtin(
            &root,
            "run_bash",
            &serde_json::json!({ "command": "sleep 30", "timeout": 1 }),
            &JobRegistry::default(), &MemoryStore::default())
        .await;
        assert!(!exec.ok);
        assert!(exec.content.contains("timed out"), "{}", exec.content);
        assert!(started.elapsed() < Duration::from_secs(10), "timeout took too long to bite");
    }
    // ---- parallel read batches ----

    #[tokio::test]
    async fn flush_reads_streams_tool_events_in_call_order() {
        let root = tmp("flush-reads");
        std::fs::write(root.join("a.txt"), "alpha").unwrap();
        std::fs::write(root.join("b.txt"), "beta").unwrap();
        let state: crate::api::SharedState = std::sync::Arc::new(crate::api::ApiState::new(
            ciel_core::engine::Engine::spawn().unwrap(),
            std::env::temp_dir(),
        ));
        let call0 = ToolCallRec { id: "call_0".into(), name: "read_file".into(), arguments: "{}".into() };
        let call1 = ToolCallRec { id: "call_1".into(), name: "list_dir".into(), arguments: "{}".into() };
        let call2 = ToolCallRec { id: "call_2".into(), name: "search".into(), arguments: "{}".into() };
        let mut reads = vec![
            (&call0, serde_json::json!({ "path": "a.txt" })),
            (&call1, serde_json::json!({})),
            (&call2, serde_json::json!({ "query": "beta" })),
        ];
        let (ev_tx, mut ev_rx) = mpsc::channel(32);
        let mut msgs = Vec::new();
        let vision = VisionCap::Local { supported: false, model: "test".into() };
        assert!(flush_reads(&mut reads, &state, &root, &vision, &ev_tx, &mut msgs).await);
        assert!(reads.is_empty());

        // All three calls are announced first, then results stream back in
        // the model's original order — never interleaved.
        let mut announced = 0;
        let mut results = Vec::new();
        while results.len() < 3 {
            let ev = tokio::time::timeout(Duration::from_secs(10), ev_rx.recv())
                .await
                .expect("event timed out")
                .expect("channel closed");
            match ev {
                AgentEvent::ToolCall { .. } => announced += 1,
                AgentEvent::ToolResult { name, ok, .. } => results.push((name, ok)),
                _ => {}
            }
        }
        assert_eq!(announced, 3);
        assert_eq!(
            results,
            vec![
                ("read_file".to_string(), true),
                ("list_dir".to_string(), true),
                ("search".to_string(), true),
            ]
        );
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0].tool_call_id.as_deref(), Some("call_0"));
        assert!(msgs[0].content.contains("alpha"));
        assert!(msgs[2].content.contains("b.txt"));
    }

    // ---- background shell jobs ----

    /// Pull the job id out of a bash_start result.
    fn job_id_from(exec: &ToolExec) -> String {
        exec.content
            .split_whitespace()
            .find(|w| w.starts_with("job_"))
            .expect("job id in bash_start result")
            .to_string()
    }

    /// Poll until the job leaves the running state (panic after ~10 s).
    async fn wait_until_done(jobs: &JobRegistry, id: &str) -> JobStatus {
        for _ in 0..200 {
            let status = jobs.status_of(id).expect("job vanished");
            if !status.is_running() {
                return status;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        panic!("job {id} still running after 10 s");
    }

    // ---- web_search ----

    #[test]
    fn provider_json_parses_searxng_shape() {
        let body = br#"{"results": [
            {"title": "Tokio - Rust", "url": "https://docs.rs/tokio", "content": "A runtime."},
            {"title": "No url", "content": "skipped"},
            {"title": "Bad", "url": "javascript:alert(1)", "content": "skipped"}
        ]}"#;
        let hits = parse_provider_json(body).expect("parses");
        assert_eq!(hits.len(), 1, "url-less and non-http hits are skipped");
        assert_eq!(hits[0].url, "https://docs.rs/tokio");
        assert_eq!(hits[0].snippet, "A runtime.");
        // Missing "results" array is an error, not a panic.
        assert!(parse_provider_json(b"{}").is_err());
        assert!(parse_provider_json(b"not json").is_err());
    }

    #[test]
    fn urlencode_escapes_query_values() {
        assert_eq!(urlencode("rust tokio"), "rust%20tokio");
        assert_eq!(urlencode("a&b=c"), "a%26b%3Dc");
        assert_eq!(urlencode("safe-_.~1"), "safe-_.~1");
    }

    #[test]
    fn finish_search_formats_and_caps() {
        let hits = vec![SearchHit {
            title: "T".into(),
            url: "https://x.dev".into(),
            snippet: "s".into(),
        }];
        let out = finish_search("q", hits, 5);
        assert!(out.ok);
        assert!(out.content.contains("1. T"));
        assert!(out.content.contains("https://x.dev"));
        // No hits at all -> friendly empty result, not an error.
        let empty = finish_search("q", vec![], 5);
        assert!(empty.ok && empty.content.contains("no results"));
    }

    #[tokio::test]
    async fn web_search_requires_a_query() {
        let exec = execute_builtin(
            std::path::Path::new("."),
            "web_search",
            &serde_json::json!({}),
            &JobRegistry::default(),
            &MemoryStore::default(),
        )
        .await;
        assert!(!exec.ok);
        assert!(exec.content.contains("requires"), "{}", exec.content);
    }

    #[tokio::test]
    async fn web_search_parses_ddg_html_format() {
        // Test the parser directly with mock HTML
        let html = r#"<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fpage">Example Title</a>
        <a class="result__snippet">This is a test snippet</a>"#;
        let hits = parse_ddg_html(html);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].title, "Example Title");
        assert_eq!(hits[0].url, "https://example.com/page");
        assert_eq!(hits[0].snippet, "This is a test snippet");
    }

    #[tokio::test]
    async fn git_commit_and_log_tools() {
        let root = tmp("git-commit-test");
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

        // git_commit
        let exec = execute_builtin(
            &root,
            "git_commit",
            &serde_json::json!({ "message": "first commit" }),
            &JobRegistry::default(),
            &MemoryStore::default(),
        )
        .await;
        assert!(exec.ok, "{}", exec.content);

        // git_log
        let exec = execute_builtin(
            &root,
            "git_log",
            &serde_json::json!({ "n": 5 }),
            &JobRegistry::default(),
            &MemoryStore::default(),
        )
        .await;
        assert!(exec.ok, "{}", exec.content);
        assert!(exec.content.contains("first commit"), "{}", exec.content);

        // git_branch
        let exec = execute_builtin(
            &root,
            "git_branch",
            &serde_json::json!({}),
            &JobRegistry::default(),
            &MemoryStore::default(),
        )
        .await;
        assert!(exec.ok, "{}", exec.content);
        assert!(exec.content.contains("main"), "{}", exec.content);
    }

    // ---- persistent memory ----

    #[tokio::test]
    async fn memory_tools_remember_recall_forget() {
        let mem = MemoryStore::memory_only();

        // remember
        let exec = execute_builtin(
            std::path::Path::new("."),
            "remember",
            &serde_json::json!({ "content": "user prefers tabs over spaces" }),
            &JobRegistry::default(),
            &mem,
        )
        .await;
        assert!(exec.ok, "{}", exec.content);
        assert!(exec.content.contains("m1"), "{}", exec.content);

        // recall
        let exec = execute_builtin(
            std::path::Path::new("."),
            "recall",
            &serde_json::json!({}),
            &JobRegistry::default(),
            &mem,
        )
        .await;
        assert!(exec.ok, "{}", exec.content);
        assert!(exec.content.contains("tabs over spaces"), "{}", exec.content);

        // forget
        let exec = execute_builtin(
            std::path::Path::new("."),
            "forget",
            &serde_json::json!({ "id": "m1" }),
            &JobRegistry::default(),
            &mem,
        )
        .await;
        assert!(exec.ok, "{}", exec.content);

        // recall again — should be empty
        let exec = execute_builtin(
            std::path::Path::new("."),
            "recall",
            &serde_json::json!({}),
            &JobRegistry::default(),
            &mem,
        )
        .await;
        assert!(exec.ok, "{}", exec.content);
        assert!(exec.content.contains("empty"), "{}", exec.content);
    }

    #[tokio::test]
    async fn memory_deduplicates_identical_content() {
        let mem = MemoryStore::memory_only();
        mem.remember("same fact").unwrap();
        let err = mem.remember("same fact").unwrap_err();
        assert!(err.contains("already remembered"), "{err}");
    }

    #[tokio::test]
    async fn bash_start_captures_output_and_exit_code() {
        let root = tmp("bg-out");
        let jobs = JobRegistry::default();
        let exec = execute_builtin(
            &root,
            "bash_start",
            &serde_json::json!({ "command": "echo hi; echo oops >&2; exit 3" }),
            &jobs, &MemoryStore::default())
        .await;
        assert!(exec.ok, "{}", exec.content);
        let id = job_id_from(&exec);
        assert_eq!(wait_until_done(&jobs, &id).await, JobStatus::Exited(3));

        let out =
            execute_builtin(&root, "bash_output", &serde_json::json!({ "job": id }), &jobs, &MemoryStore::default()).await;
        assert!(out.ok, "{}", out.content);
        assert!(out.content.contains("hi"));
        assert!(out.content.contains("[stderr]"));
        assert!(out.content.contains("oops"));
        assert!(out.content.contains("exited(3)"));

        // A finished job stays readable, and the list shows it with its command.
        let list = execute_builtin(&root, "bash_status", &serde_json::json!({}), &jobs, &MemoryStore::default()).await;
        assert!(list.ok);
        assert!(list.content.contains(&id), "{}", list.content);
        assert!(list.content.contains("echo hi"));

        // Unknown ids error instead of panicking.
        let missing =
            execute_builtin(&root, "bash_output", &serde_json::json!({ "job": "job_nope" }), &jobs, &MemoryStore::default())
                .await;
        assert!(!missing.ok);
        assert!(missing.content.contains("no such background job"));
    }

    #[tokio::test]
    async fn bash_kill_stops_a_running_job() {
        let root = tmp("bg-kill");
        let jobs = JobRegistry::default();
        let exec = execute_builtin(
            &root,
            "bash_start",
            &serde_json::json!({ "command": "sleep 30" }),
            &jobs, &MemoryStore::default())
        .await;
        let id = job_id_from(&exec);
        assert_eq!(jobs.status_of(&id), Some(JobStatus::Running));

        let kill = execute_builtin(&root, "bash_kill", &serde_json::json!({ "job": id }), &jobs, &MemoryStore::default())
            .await;
        assert!(kill.ok, "{}", kill.content);
        assert_eq!(wait_until_done(&jobs, &id).await, JobStatus::Killed);

        // Killing an already-finished job errors.
        let again = execute_builtin(&root, "bash_kill", &serde_json::json!({ "job": id }), &jobs, &MemoryStore::default())
            .await;
        assert!(!again.ok);
    }

    #[tokio::test]
    async fn bash_start_wall_clock_timeout_kills_the_job() {
        let jobs = JobRegistry::default();
        let exec = execute_builtin(
            std::path::Path::new("."),
            "bash_start",
            &serde_json::json!({ "command": "sleep 30", "timeout": 1 }),
            &jobs, &MemoryStore::default())
        .await;
        let id = job_id_from(&exec);
        assert_eq!(wait_until_done(&jobs, &id).await, JobStatus::TimedOut);
    }

    #[tokio::test]
    async fn bash_output_caps_capture_and_tail() {
        let jobs = JobRegistry::default();
        // 400 KB of output exceeds the 256 KiB per-stream capture cap.
        let exec = execute_builtin(
            std::path::Path::new("."),
            "bash_start",
            &serde_json::json!({ "command": "yes | head -c 400000" }),
            &jobs, &MemoryStore::default())
        .await;
        let id = job_id_from(&exec);
        wait_until_done(&jobs, &id).await;

        let out = execute_builtin(
            std::path::Path::new("."),
            "bash_output",
            &serde_json::json!({ "job": id, "tail": 4096 }),
            &jobs, &MemoryStore::default())
        .await;
        assert!(out.ok, "{}", out.content);
        assert!(out.truncated, "capture should report truncation");
        assert!(out.content.contains("[output truncated"), "{}", out.content);
        // The body after the truncation note is at most `tail` bytes.
        let body = out.content.split_once("]\n").map(|(_, b)| b).unwrap_or("");
        assert!(body.len() <= 4096);
    }
}
