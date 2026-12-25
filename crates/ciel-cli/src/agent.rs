//! Claude-Code-style rendering pieces for the chat-as-agent stream.
//!
//! The server drives the tool loop and emits typed SSE events; `chat.rs`
//! renders them into terminal output: activity lines for tool calls, y/n
//! prompts at approval gates, and per-segment Markdown for prose.

use std::io::Write;

use anyhow::Result;
use serde_json::Value;
#[cfg(test)]
use serde_json::json;

use crate::{client::Client, colors, render};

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
