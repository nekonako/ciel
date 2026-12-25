//! Claude-Code-style rendering of agent runs against `/v1/agent/run`.
//!
//! The server drives the loop and emits typed SSE events; this module turns
//! them into terminal output: activity lines for tool calls, y/n prompts at
//! approval gates, streamed Markdown for prose, and a Ctrl-C that cancels the
//! *run* (not the caller).

use std::io::{IsTerminal, Write};
use std::time::Instant;

use anyhow::Result;
use serde_json::{json, Value};

use crate::{
    client::{Client, ServerEvent},
    colors, render,
};

/// Per-invocation agent settings, resolved from flags + config + defaults.
pub struct AgentOptions {
    /// Working directory for the file tools (default: the server's cwd).
    pub cwd: Option<String>,
    /// Model override — typically a `provider/model-id` remote preference.
    pub model: Option<String>,
    /// Step budget for the loop (server clamps to its own cap).
    pub max_steps: Option<usize>,
    /// Shared session the final answer is recorded into.
    pub session: Option<String>,
    /// Skip approval prompts (used by `--yes` and piped stdin).
    pub auto_approve: bool,
}

/// Run one agent task to completion, rendering activity to stdout.
/// Returns the final answer text ("" when the run ended without one).
pub async fn run_task(client: &Client, opts: &AgentOptions, task: &str) -> Result<String> {
    let mut body = json!({ "task": task, "auto_approve": opts.auto_approve });
    if let Some(m) = opts.model.as_deref().map(str::trim).filter(|m| !m.is_empty()) {
        body["model"] = json!(m);
    }
    if let Some(c) = opts.cwd.as_deref().map(str::trim).filter(|c| !c.is_empty()) {
        body["cwd"] = json!(c);
    }
    if let Some(s) = opts.max_steps {
        body["max_steps"] = json!(s);
    }
    if let Some(s) = opts.session.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        body["session"] = json!(s);
    }

    let mut rx = client.agent_run_stream(body).await?;
    let started = Instant::now();
    let pretty = std::io::stdout().is_terminal();

    // Live run state.
    let mut run_id: Option<String> = None;
    let mut segment = String::new(); // text of the current prose segment
    let mut stream = None; // per-segment Markdown renderer (tty only)
    let mut spinner = render::Spinner::new();
    let mut waiting_model = false; // spin while the model generates
    let mut cancelled = false;
    let mut last_tool: Option<String> = None; // tool_call name most recently drawn
    let mut answer = String::new();
    // Activity decoration goes to stderr when piped, so scripts reading
    // stdout get the answer alone; a tty sees everything on stdout.
    let act = |line: String| {
        if pretty {
            println!("{line}");
        } else {
            eprintln!("{line}");
        }
    };
    let mut tick = tokio::time::interval(std::time::Duration::from_millis(80));
    tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        let event = tokio::select! {
            maybe = rx.recv() => match maybe {
                Some(ev) => ev,
                None => break,
            },
            _ = tick.tick(), if pretty && waiting_model && stream.is_none() => {
                spinner.tick();
                continue;
            }
            _ = tokio::signal::ctrl_c() => {
                cancelled = true;
                break;
            }
        };
        let ServerEvent::Data(v) = event else {
            break; // [DONE]
        };
        match v.get("type").and_then(Value::as_str).unwrap_or_default() {
            "run_start" => {
                run_id = v.get("id").and_then(Value::as_str).map(str::to_string);
                let model = v.get("model").and_then(Value::as_str).unwrap_or("?");
                let cwd = v.get("cwd").and_then(Value::as_str).unwrap_or("?");
                act(format!(
                    "  {} {} {}",
                    colors::primary("\u{2726}"),
                    colors::strong("agent run"),
                    colors::muted(&format!("{model} \u{b7} {cwd}"))
                ));
            }
            "step" => {
                let n = v.get("n").and_then(Value::as_u64).unwrap_or(0);
                if pretty {
                    println!("  {}", colors::faint(&format!("step {n}")));
                }
                waiting_model = true;
            }
            "text" => {
                spinner.stop();
                waiting_model = false;
                let Some(piece) = v.get("text").and_then(Value::as_str) else {
                    continue;
                };
                segment.push_str(piece);
                if pretty {
                    // A fresh renderer per segment: interrupted segments and
                    // the final answer each redraw only their own tail, so
                    // tool lines below never collide with a stale cursor.
                    let s = stream.get_or_insert_with(render::Stream::new);
                    s.update(&segment)?;
                } else {
                    print!("{piece}");
                    let _ = std::io::stdout().flush();
                }
            }
            "tool_call" | "awaiting_approval" => {
                spinner.stop();
                waiting_model = false;
                // Prose before a tool call is the model thinking out loud.
                flush_segment(&mut segment, stream.as_mut(), pretty).await?;
                stream = None;
                let name = v.get("name").and_then(Value::as_str).unwrap_or("?");
                let args = v.get("arguments").cloned().unwrap_or(json!({}));
                let gate = v.get("type").and_then(Value::as_str) == Some("awaiting_approval");
                // The server emits `tool_call` immediately before a gated
                // `awaiting_approval`; only the first one draws the line.
                let drawn = if gate {
                    last_tool.as_deref() == Some(name)
                } else {
                    false
                };
                if !drawn {
                    act(format!(
                        "  {} {} {}",
                        colors::primary("\u{2699}"),
                        colors::strong(name),
                        colors::faint(&compact_args(&args))
                    ));
                }
                last_tool = Some(name.to_string());
                if gate && !opts.auto_approve {
                    if let Some(id) = run_id.clone() {
                        // The answer reaches the server through the approve
                        // API; a denial is recorded there and the loop moves on.
                        match prompt_approval(&id, client, pretty).await? {
                            GateAnswer::Interrupted => {
                                cancelled = true;
                                break;
                            }
                            GateAnswer::Decided => {}
                        }
                    }
                }
            }
            "approval" => {
                let approved = v.get("approved").and_then(Value::as_bool).unwrap_or(false);
                if !approved {
                    act(format!("  {}", colors::danger("\u{2717} denied")));
                }
            }
            "tool_result" => {
                let ok = v.get("ok").and_then(Value::as_bool).unwrap_or(false);
                let ms = v.get("duration_ms").and_then(Value::as_u64).unwrap_or(0);
                let content = v.get("content").and_then(Value::as_str).unwrap_or("");
                let truncated = v.get("truncated").and_then(Value::as_bool).unwrap_or(false);
                if ok {
                    act(format!(
                        "  {} {}{}",
                        colors::success("\u{2713}"),
                        colors::muted(&one_line(content, 100)),
                        if truncated {
                            colors::faint(" (truncated)")
                        } else {
                            colors::faint(&format!(" \u{b7} {ms}ms"))
                        }
                    ));
                } else {
                    act(format!(
                        "  {} {} {}",
                        colors::danger("\u{2717}"),
                        colors::muted(&one_line(content, 100)),
                        colors::faint(&format!("{ms}ms"))
                    ));
                }
            }
            "error" => {
                spinner.stop();
                let msg = v.get("message").and_then(Value::as_str).unwrap_or("unknown error");
                act(format!("  {} {msg}", colors::danger("\u{2717}")));
            }
            "done" => {
                spinner.stop();
                let steps = v.get("steps").and_then(Value::as_u64).unwrap_or(0);
                let finish = v.get("finish").and_then(Value::as_str).unwrap_or("");
                // Whatever prose remains is the final answer.
                answer = segment.clone();
                flush_segment(&mut segment, stream.as_mut(), pretty).await?;
                if !pretty && !answer.trim().is_empty() {
                    println!(); // the streamed text had no trailing newline
                }
                let note = match finish {
                    "answer" => String::new(),
                    "max_steps" => format!("  {}", colors::danger("step budget reached")),
                    "canceled" => format!("  {}", colors::danger("canceled")),
                    _ => String::new(),
                };
                act(format!(
                    "{} {} steps \u{b7} {:.1}s{note}",
                    colors::faint("\u{2014}"),
                    steps,
                    started.elapsed().as_secs_f64().max(0.001),
                ));
                break;
            }
            _ => {} // forward-compatible: ignore unknown event types
        }
    }

    let _ = std::io::stdout().flush();
    if cancelled {
        if let Some(id) = run_id {
            let _ = client.agent_cancel(&id).await; // best-effort
        }
        println!("{}", colors::danger("(cancelled)"));
        return Ok(String::new());
    }
    Ok(answer)
}

/// End the current prose segment: finish its renderer (tty) or just newline.
pub(crate) async fn flush_segment(
    segment: &mut String,
    stream: Option<&mut render::Stream>,
    pretty: bool,
) -> Result<()> {
    if segment.trim().is_empty() {
        segment.clear();
        return Ok(());
    }
    match stream {
        Some(s) if pretty => s.finish(segment)?,
        _ => {
            if pretty {
                println!();
            }
        }
    }
    segment.clear();
    Ok(())
}

/// Outcome of an approval prompt.
pub(crate) enum GateAnswer {
    /// The user answered the gate.
    Decided,
    /// Ctrl-C arrived while the prompt was open: cancel the whole run.
    Interrupted,
}

/// Ask the user about a pending approval gate; answers via the approve API.
/// Ctrl-C cancels the run instead of answering.
pub(crate) async fn prompt_approval(
    id: &str,
    client: &Client,
    pretty: bool,
) -> Result<GateAnswer> {
    if !pretty {
        // Piped stdin cannot ask: deny so the loop can wrap up cleanly.
        let _ = client.agent_approve(id, false).await;
        return Ok(GateAnswer::Decided);
    }
    print!("  {} ", colors::primary("?"));
    let _ = std::io::stdout().flush();
    // A plain detached thread, not spawn_blocking: if Ctrl-C wins the race
    // the thread may stay parked on stdin forever, and a runtime only drops
    // cleanly once its blocking-pool tasks finish — that would hang the exit.
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<bool>();
    std::thread::spawn(move || {
        let mut line = String::new();
        let answer = match std::io::stdin().read_line(&mut line) {
            Ok(0) => false, // EOF = deny
            Ok(_) => matches!(line.trim(), "y" | "Y" | "yes" | "Yes"),
            Err(_) => false,
        };
        let _ = tx.send(answer);
    });
    tokio::select! {
        answer = rx.recv() => {
            let answer = answer.unwrap_or(false);
            let _ = client.agent_approve(id, answer).await;
            Ok(GateAnswer::Decided)
        }
        _ = tokio::signal::ctrl_c() => {
            // Deny so the server's parked gate resolves, then the caller
            // cancels the run through the registry.
            let _ = client.agent_approve(id, false).await;
            Ok(GateAnswer::Interrupted)
        }
    }
}

/// `key=value` pairs, values shortened to one line — what Claude Code shows
/// next to a tool name.
pub(crate) fn compact_args(args: &Value) -> String {
    let Some(obj) = args.as_object() else {
        return args.to_string();
    };
    let mut parts: Vec<String> = Vec::new();
    for (k, v) in obj {
        let s = match v {
            Value::String(s) => s.clone(),
            other => other.to_string(),
        };
        let s = one_line(&s, 60);
        parts.push(format!("{k}={s}"));
    }
    parts.join(" ")
}

/// First non-empty line of `s`, cut to `cap` chars with an ellipsis.
pub(crate) fn one_line(s: &str, cap: usize) -> String {
    let first = s.lines().map(str::trim).find(|l| !l.is_empty()).unwrap_or("");
    if first.chars().count() <= cap {
        return first.to_string();
    }
    let cut: String = first.chars().take(cap.saturating_sub(1)).collect();
    format!("{cut}\u{2026}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_args_renders_key_equals_value() {
        let v = json!({ "path": "Cargo.toml", "offset": 3 });
        // serde_json maps iterate sorted, so keys come out alphabetized.
        assert_eq!(compact_args(&v), "offset=3 path=Cargo.toml");
    }

    #[test]
    fn compact_args_truncates_long_values() {
        let long = "x".repeat(200);
        let v = json!({ "query": long });
        let out = compact_args(&v);
        assert!(out.starts_with("query="));
        assert!(out.ends_with('\u{2026}'));
        assert!(out.chars().count() < 70);
    }

    #[test]
    fn one_line_takes_first_line_and_caps() {
        assert_eq!(one_line("hello\nworld", 100), "hello");
        let out = one_line(&"y".repeat(50), 10);
        assert_eq!(out.chars().count(), 10);
        assert!(out.ends_with('\u{2026}'));
    }

    #[test]
    fn one_line_handles_empty() {
        assert_eq!(one_line("", 10), "");
        assert_eq!(one_line("  \n  x", 10), "x");
    }
}
