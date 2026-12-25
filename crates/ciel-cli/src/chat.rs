//! Interactive and one-shot chat against the server's OpenAI-compatible API.
//!
//! The REPL keeps the conversation in memory, streams tokens as they arrive,
//! and understands a few slash commands. Piped stdin and `ciel chat "prompt"`
//! both take the one-shot path with no decoration.

use std::io::{IsTerminal, Write};
use std::time::Instant;

use anyhow::{Context, Result};
use serde_json::{json, Value};

use crate::{
    client::{Client, ServerEvent},
    colors::{self, paint},
    relay, render,
};

/// Per-invocation chat settings, resolved from flags + config + defaults.
pub struct ChatOptions {
    pub system: Option<String>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub stream: bool,
    /// Shared conversation session id. When set, the server keeps the
    /// history for this session (voice daemon + avatar page share it), and
    /// only the newest user message is sent per turn.
    pub session: Option<String>,
}

impl ChatOptions {
    /// True when a non-empty session id is configured.
    pub fn session_enabled(&self) -> bool {
        self.session
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
    }
}

impl Default for ChatOptions {
    fn default() -> Self {
        Self {
            system: None,
            temperature: None,
            max_tokens: None,
            stream: true,
            session: None,
        }
    }
}

const DEFAULT_SYSTEM: &str = "You are a helpful local assistant. \
     Answer clearly and concisely; use plain text unless asked for markup.";

/// One-shot: send `prompt`, stream the reply to stdout, return the full text.
///
/// `quiet` only suppresses the model/ctx header (meant for pipes); the reply
/// itself is always printed.
pub async fn one_shot(
    client: &Client,
    opts: &ChatOptions,
    prompt: &str,
    quiet: bool,
) -> Result<String> {
    let messages = build_messages(opts, prompt);
    let health = client.health().await.ok();
    let mut model = health.as_ref().and_then(|h| h.model.clone());
    // Preferred model from config (mirrors the REPL): a `provider/id`
    // preference routes to a remote provider, a plain name is loaded first.
    if model.is_none() {
        if let Some(preferred) = crate::config::Config::load().ok().and_then(|c| c.model) {
            if preferred.contains('/') {
                model = Some(preferred);
            } else if let Ok(v) = client.load(&preferred).await {
                model = v.get("model").and_then(Value::as_str).map(str::to_string);
            }
        }
    }
    if !quiet {
        eprintln!(
            "  {} {} {}",
            paint(colors::FAINT, "model"),
            paint(colors::STRONG, model.as_deref().unwrap_or("(unknown)")),
            paint(
                colors::FAINT,
                &format!("· ctx {}", health.as_ref().map(|h| h.n_ctx).unwrap_or_default())
            )
        );
    }
    // Mirror the turn to the avatar relay so the face shows typed chats too
    // (best-effort; CIEL_RELAY=off disables).
    relay::emit_turn("user", prompt).await;
    let reply = stream_reply(client, opts, model.as_deref(), &messages).await?;
    if !reply.trim().is_empty() {
        relay::emit_turn("assistant", &reply).await;
    }
    Ok(reply)
}

/// Build the messages array for a fresh conversation.
fn build_messages(opts: &ChatOptions, user_text: &str) -> Vec<Value> {
    let mut messages = Vec::new();
    let system = opts.system.as_deref().unwrap_or(DEFAULT_SYSTEM);
    if !system.trim().is_empty() {
        messages.push(json!({ "role": "system", "content": system }));
    }
    messages.push(json!({ "role": "user", "content": user_text }));
    messages
}
/// Send `messages` and render the streamed reply to stdout. Returns the full
/// reply text. Decoration (the model/ctx header) is the caller's business —
/// `one_shot` prints it to stderr when not quiet.
///
/// Chat turns run through the agent loop (`agent: true`): the assistant
/// answers directly or works in the repo with its tools — tool activity
/// renders inline in the same stream, Claude-style. No separate command.
async fn stream_reply(
    client: &Client,
    opts: &ChatOptions,
    model: Option<&str>,
    messages: &[Value],
) -> Result<String> {
    // The agent persona lives server-side; don't mix the plain-chat default
    // system prompt into it. An explicit --system still applies.
    let msgs: Vec<Value> = if opts.system.is_none() {
        messages
            .iter()
            .filter(|m| m.get("role").and_then(Value::as_str) != Some("system"))
            .cloned()
            .collect()
    } else {
        messages.to_vec()
    };

    let mut body = json!({
        "messages": msgs,
        "stream": opts.stream,
        "stream_options": { "include_usage": true },
        // Chat = agent: the model may inspect (and later edit) the repo
        // mid-conversation; activity frames render inline below.
        "agent": true,
    });
    // The agent works in whatever directory the user is chatting from.
    if let Ok(dir) = std::env::current_dir() {
        body["cwd"] = json!(dir.to_string_lossy());
    }
    // A `provider/model-id` model routes the request to a remote provider;
    // plain local names are ignored by the server's router.
    if let Some(m) = model {
        body["model"] = json!(m);
    }
    if opts.session_enabled() {
        body["session"] = json!(opts.session.as_deref().unwrap_or_default().trim());
    }
    if let Some(t) = opts.temperature {
        body["temperature"] = json!(t);
    }
    if let Some(m) = opts.max_tokens {
        body["max_tokens"] = json!(m);
    }

    if !opts.stream {
        let reply = client.chat_oneshot(body).await?;
        if std::io::stdout().is_terminal() && colors::wants_color() {
            // Same Markdown treatment as the REPL, just without the spinner.
            let mut stream = render::Stream::new();
            stream.finish(&reply)?;
        } else {
            println!("{reply}");
        }
        std::io::stdout().flush()?;
        return Ok(reply);
    }

    let mut rx = client.chat_stream(body).await?;
    let mut reply = String::new();
    let mut usage: Option<u64> = None;
    let started = Instant::now();
    let mut cancelled = false;

    // Production rendering when attached to a terminal: a spinner while the
    // first token is in flight, then live Markdown redraw. Piped output keeps
    // the plain streaming path so scripts never see escape codes.
    let pretty = std::io::stdout().is_terminal();
    // Prose arrives in segments — the model may think out loud between tool
    // calls — and each segment gets its own renderer so activity lines below
    // never collide with a stale cursor (same treatment as `ciel agent`).
    let mut segment = String::new();
    let mut seg_render: Option<render::Stream> = None;
    let mut spinner = pretty.then(render::Spinner::new);
    let mut first_token = false;
    // Run id from the agent's `run_start` frame, for Ctrl-C cancellation.
    let mut run_id: Option<String> = None;
    let mut steps = 0u64;
    let mut finish = String::new();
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
            _ = tick.tick(), if !first_token => {
                if let Some(sp) = &mut spinner {
                    sp.tick();
                }
                continue;
            }
            _ = tokio::signal::ctrl_c() => {
                cancelled = true;
                break;
            }
        };
        let ServerEvent::Data(v) = event else { break };

        // Agent activity frames ride the same stream as the text chunks.
        if v.get("ciel").and_then(Value::as_str) == Some("agent") {
            match v.get("type").and_then(Value::as_str).unwrap_or_default() {
                "run_start" => {
                    run_id = v.get("id").and_then(Value::as_str).map(str::to_string);
                }
                "tool_call" | "awaiting_approval" => {
                    if let Some(sp) = &mut spinner {
                        sp.stop();
                    }
                    first_token = true;
                    // Prose before a tool call is the model thinking out loud.
                    crate::agent::flush_segment(&mut segment, seg_render.as_mut(), pretty).await?;
                    seg_render = None;
                    let name = v.get("name").and_then(Value::as_str).unwrap_or("?");
                    let args = v.get("arguments").cloned().unwrap_or(json!({}));
                    act(format!(
                        "  {} {} {}",
                        colors::primary("\u{2699}"),
                        colors::strong(name),
                        colors::faint(&crate::agent::compact_args(&args))
                    ));
                    if v.get("type").and_then(Value::as_str) == Some("awaiting_approval") {
                        if let Some(id) = run_id.clone() {
                            match crate::agent::prompt_approval(&id, client, pretty).await? {
                                crate::agent::GateAnswer::Interrupted => {
                                    cancelled = true;
                                    break;
                                }
                                crate::agent::GateAnswer::Decided => {}
                            }
                        }
                    }
                }
                "approval" => {
                    let approved = v.get("approved").and_then(Value::as_bool).unwrap_or(false);
                    if !approved {
                        act(format!("  {} {}", colors::danger("\u{2717}"), "denied"));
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
                            colors::muted(&crate::agent::one_line(content, 100)),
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
                            colors::muted(&crate::agent::one_line(content, 100)),
                            colors::faint(&format!("{ms}ms"))
                        ));
                    }
                }
                "error" => {
                    if let Some(sp) = &mut spinner {
                        sp.stop();
                    }
                    let msg = v.get("message").and_then(Value::as_str).unwrap_or("unknown error");
                    act(format!("  {} {msg}", colors::danger("\u{2717}")));
                }
                "done" => {
                    steps = v.get("steps").and_then(Value::as_u64).unwrap_or(0);
                    finish = v.get("finish").and_then(Value::as_str).unwrap_or("").to_string();
                }
                _ => {} // forward-compatible: ignore unknown agent events
            }
            continue;
        }

        // Ordinary chat chunk: prose (the first segment, or a later one).
        if let Some(text) = v.pointer("/choices/0/delta/content").and_then(Value::as_str) {
            if !first_token {
                first_token = true;
                if let Some(sp) = &mut spinner {
                    sp.stop();
                }
            }
            reply.push_str(text);
            segment.push_str(text);
            if let Some(r) = &mut seg_render {
                r.update(&segment)?;
            } else if pretty {
                let mut s = render::Stream::new();
                s.update(&segment)?;
                seg_render = Some(s);
            } else {
                print!("{text}");
                std::io::stdout().flush()?;
            }
        }
        if let Some(tokens) = v
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
        {
            usage = Some(tokens);
        }
    }

    // End the last prose segment (the final answer when tools were used).
    crate::agent::flush_segment(&mut segment, seg_render.as_mut(), pretty).await?;
    std::io::stdout().flush()?;
    if cancelled {
        // Stop the server-side run too, not just our own view of it.
        if let Some(id) = run_id {
            let _ = client.agent_cancel(&id).await; // best-effort
        }
        println!("\n{}", paint(colors::DANGER, "(cancelled)"));
        return Ok(reply);
    }
    if !pretty && !reply.trim().is_empty() {
        println!(); // the streamed text had no trailing newline
    }
    let elapsed = started.elapsed().as_secs_f64().max(0.001);
    let note = match finish.as_str() {
        "max_steps" => format!("  {}", paint(colors::DANGER, "step budget reached")),
        "canceled" => format!("  {}", paint(colors::DANGER, "canceled")),
        _ => String::new(),
    };
    let stats = if steps > 0 {
        format!(
            "{} {} steps · {:.1}s{note}",
            paint(colors::FAINT, "—"),
            steps,
            elapsed
        )
    } else {
        match usage {
            Some(tokens) => format!(
                "{} {:.1}s · {:.0} tok/s",
                paint(colors::FAINT, "—"),
                elapsed,
                tokens as f64 / elapsed
            ),
            None => format!("{} {:.1}s", paint(colors::FAINT, "—"), elapsed),
        }
    };
    eprintln!("{stats}");
    Ok(reply)
}
/// Interactive chat session.
pub async fn repl(client: &Client, opts: &mut ChatOptions) -> Result<()> {
    use rustyline::error::ReadlineError;
    use rustyline::DefaultEditor;

    let mut rl = DefaultEditor::new().context("starting the line editor")?;
    let history_path = history_path();
    let _ = rl.load_history(&history_path);

    let health = client.health().await.ok();
    let mut model = health.as_ref().and_then(|h| h.model.clone());
    print_banner(
        client.base(),
        model.as_deref(),
        health.as_ref().map(|h| h.n_ctx),
    );

    // Preferred model from config: load it when nothing is served yet.
    if model.is_none() {
        if let Some(preferred) = crate::config::Config::load().ok().and_then(|c| c.model) {
            if preferred.contains('/') {
                // A `provider/model-id` preference — remote, nothing to
                // load; the server routes chat requests carrying it.
                model = Some(preferred);
                println!(
                    "  {} {}",
                    colors::success("using"),
                    colors::strong(&format!("remote model {}", model.clone().unwrap_or_default()))
                );
            } else {
                match client.load(&preferred).await {
                    Ok(v) => {
                        model = v.get("model").and_then(Value::as_str).map(str::to_string);
                        println!(
                            "  {} {}",
                            colors::success("loaded"),
                            colors::strong(&model.clone().unwrap_or_default())
                        );
                    }
                    Err(e) => eprintln!(
                        "  {} could not auto-load '{}': {e}",
                        colors::danger("warn"),
                        preferred
                    ),
                }
            }
        }
    }

    if opts.session_enabled() {
        println!(
            "  {} shared session '{}': the server holds this conversation and it is also visible to the voice daemon and the avatar page",
            colors::success("note"),
            opts.session.as_deref().unwrap_or_default().trim()
        );
    }

    let mut messages: Vec<Value> = Vec::new();
    let mut turn_count = 0usize;

    loop {
        let prompt = match model.as_deref() {
            Some(m) => {
                let short = m.rsplit('/').next().unwrap_or(m);
                format!(
                    "{}{}",
                    colors::faint(&format!("[{short}] ")),
                    paint(colors::PRIMARY, "❯ ")
                )
            }
            None => paint(colors::PRIMARY, "❯ "),
        };
        let mut line = match rl.readline(&prompt) {
            Ok(l) => l,
            Err(ReadlineError::Interrupted) => continue,
            Err(ReadlineError::Eof) => break,
            Err(e) => {
                eprintln!("{} {e}", colors::danger("input error:"));
                break;
            }
        };
        let trimmed = line.trim().to_string();
        if trimmed.is_empty() {
            continue;
        }

        // Multi-line input: a trailing backslash continues the message.
        if trimmed.ends_with('\\') {
            let mut text = trimmed.trim_end_matches('\\').to_string();
            while let Ok(more) = rl.readline(&paint(colors::FAINT, "  … ")) {
                if !text.is_empty() {
                    text.push('\n');
                }
                text.push_str(&more);
                if !more.trim_end().ends_with('\\') {
                    break;
                }
                text = text.trim_end().trim_end_matches('\\').to_string();
            }
            line = text;
        }

        if line.starts_with('/') {
            match handle_slash(client, &mut messages, &line, turn_count, model.as_deref(), opts).await {
                Ok(SlashAction::Continue) => {}
                Ok(SlashAction::Model(m)) => model = Some(m),
                Ok(SlashAction::Quit) => break,
                Err(e) => eprintln!("{} {e:#}", colors::danger("error:")),
            }
            continue;
        }

        let _ = rl.add_history_entry(&line);
        relay::emit_turn("user", &line).await;
        messages.push(json!({ "role": "user", "content": line }));
        turn_count += 1;

        // With a shared session the server already holds the history, so only
        // the newest user message is sent (it takes precedence over the local
        // copy, which merely drives the local echo).
        let to_send: &[Value] = if opts.session_enabled() {
            &messages[messages.len() - 1..]
        } else {
            &messages
        };
        match stream_reply(client, opts, model.as_deref(), to_send).await {
            Ok(reply) => {
                if !reply.trim().is_empty() {
                    relay::emit_turn("assistant", &reply).await;
                    messages.push(json!({ "role": "assistant", "content": reply }));
                }
            }
            Err(e) => {
                eprintln!("{} {e:#}", colors::danger("error:"));
                messages.pop(); // drop the unanswered user turn
            }
        }
    }

    let _ = rl.save_history(&history_path);
    println!("{}", colors::text("bye ✦"));
    Ok(())
}

/// Execute a slash command. Returns how the REPL should proceed.
enum SlashAction {
    Continue,
    Model(String),
    Quit,
}

async fn handle_slash(
    client: &Client,
    messages: &mut Vec<Value>,
    line: &str,
    turn_count: usize,
    current_model: Option<&str>,
    opts: &ChatOptions,
) -> Result<SlashAction> {
    let mut parts = line.split_whitespace();
    let cmd = parts.next().unwrap_or("");
    let rest: Vec<&str> = parts.collect();
    match cmd {
        "/help" => {
            println!("  {}", colors::strong("commands"));
            for (cmd, desc) in [
                ("/help", "show this help"),
                ("/clear", "reset the conversation and clear the screen"),
                ("/model [model]", "show, load, or select a remote model"),
                ("/agent <task>", "run a longer coding-agent task (chat already has repo tools)"),
                ("/save [path]", "save the transcript as Markdown"),
                ("/stats", "conversation statistics"),
                ("/quit", "leave (also Ctrl-D)"),
            ] {
                let pad = " ".repeat(19usize.saturating_sub(cmd.chars().count()));
                println!("    {}{}{}", colors::primary(cmd), pad, colors::muted(desc));
            }
            println!();
            println!(
                "  {}",
                colors::faint("messages are remembered by the shared \"ciel\" session — voice and the avatar page see the same conversation")
            );
            Ok(SlashAction::Continue)
        }
        "/clear" => {
            messages.clear();
            // Wipe the screen too, like every production chat client does.
            if std::io::stdout().is_terminal() {
                print!("\x1b[2J\x1b[3J\x1b[H");
                let _ = std::io::stdout().flush();
            }
            println!("  {}", colors::success("conversation cleared"));
            Ok(SlashAction::Continue)
        }
        "/stats" => {
            let chars: usize = messages
                .iter()
                .filter_map(|m| m.get("content").and_then(Value::as_str).map(str::len))
                .sum();
            println!(
                "  {} turns · {} messages · {} chars sent",
                turn_count,
                messages.len(),
                chars
            );
            Ok(SlashAction::Continue)
        }
        "/save" => {
            let path = match rest.first() {
                Some(p) => std::path::PathBuf::from(*p),
                None => {
                    let secs = std::time::SystemTime::now()
                        .duration_since(std::time::UNIX_EPOCH)
                        .map(|d| d.as_secs())
                        .unwrap_or(0);
                    std::path::PathBuf::from(format!("ciel-chat-{secs}.md"))
                }
            };
            match render_markdown(messages, &path) {
                Ok(()) => println!("  {} saved to {}", colors::success("✓"), path.display()),
                Err(e) => println!("  {} {}", colors::danger("✗"), e),
            }
            Ok(SlashAction::Continue)
        }
        "/model" => match rest.first() {
            // No args: show the current model, then open the interactive
            // picker (numbered list, active model highlighted) and load
            // whatever is chosen — same picker as `ciel pick-model`.
            None => {
                match client.health().await {
                    Ok(h) => match &h.model {
                        Some(m) => println!(
                            "  {} {} (ctx {})",
                            colors::muted("current model"),
                            colors::strong(m),
                            h.n_ctx
                        ),
                        None => println!(
                            "  {} nothing loaded",
                            colors::muted("current model")
                        ),
                    },
                    Err(e) => {
                        println!("  {} {e}", colors::danger("✗"));
                        return Ok(SlashAction::Continue);
                    }
                }
                // Remote-provider models join the same numbered list —
                // the server already merges them into /v1/models.
                let remote: Vec<crate::picker::RemoteModel> = client
                    .models()
                    .await
                    .unwrap_or_default()
                    .into_iter()
                    .filter(|(_, provider)| provider.is_some())
                    .map(|(id, _)| crate::picker::RemoteModel { id })
                    .collect();
                // The session model routes to a provider when it carries a
                // `provider/` prefix — highlight that entry as current.
                let current_remote = current_model.filter(|m| m.contains('/'));
                let dir = crate::assistant::repo_root()
                    .map(|r| r.join("models"))
                    .unwrap_or_else(|_| std::path::PathBuf::from("models"));
                let current = client.health().await.ok().and_then(|h| h.model);
                match crate::picker::pick(
                    &dir,
                    current.as_deref().map(std::path::Path::new),
                    current_remote,
                    &remote,
                    crate::picker::Mode::Auto,
                ) {
                    Ok(crate::picker::Choice::Remote(id)) => {
                        // Nothing to load — the server routes chat requests
                        // whose model resolves to the provider.
                        println!(
                            "  {} using remote model {}",
                            colors::success("✓"),
                            colors::strong(&id)
                        );
                        return Ok(SlashAction::Model(id));
                    }
                    Ok(crate::picker::Choice::Local(path)) => {
                        // The picker hands back absolute on-disk paths; the
                        // server API only accepts paths relative to the models
                        // directory (a bare file name for top-level models).
                        let rel = path.strip_prefix(&dir).unwrap_or(&path);
                        let name = rel.display().to_string();
                        match client.load(&name).await {
                            Ok(v) => {
                                let loaded = v
                                    .get("model")
                                    .and_then(Value::as_str)
                                    .unwrap_or(&name)
                                    .to_string();
                                println!(
                                    "  {} loaded {}",
                                    colors::success("✓"),
                                    colors::strong(&loaded)
                                );
                                return Ok(SlashAction::Model(loaded));
                            }
                            Err(e) => println!("  {} {e}", colors::danger("✗")),
                        }
                    }
                    Err(e) => println!("  {} {e:#}", colors::danger("✗")),
                }
                Ok(SlashAction::Continue)
            }
            Some(arg) => {
                // A `provider/model-id` the server lists is a remote model:
                // select it without any local load — the server routes chat
                // requests whose model resolves to a configured provider.
                if arg.contains('/') {
                    let listed = client.models().await.ok();
                    let is_remote = listed.as_ref().is_some_and(|list| {
                        list.iter().any(|(id, _)| id == arg)
                            || list.iter().any(|(_, p)| {
                                p.as_deref()
                                    .is_some_and(|p| arg.starts_with(&format!("{p}/")))
                            })
                    });
                    if is_remote {
                        println!(
                            "  {} using remote model {}",
                            colors::success("✓"),
                            colors::strong(arg)
                        );
                        return Ok(SlashAction::Model(arg.to_string()));
                    }
                }
                match client.load(arg).await {
                    Ok(v) => {
                        let name = v
                            .get("model")
                            .and_then(Value::as_str)
                            .unwrap_or(arg)
                            .to_string();
                        println!(
                            "  {} loaded {}",
                            colors::success("✓"),
                            colors::strong(&name)
                        );
                        Ok(SlashAction::Model(name))
                    }
                    Err(e) => {
                        println!("  {} {e}", colors::danger("✗"));
                        Ok(SlashAction::Continue)
                    }
                }
            }
        },
        "/agent" => {
            // A full agent run right inside chat: same renderer as the
            // `ciel agent` subcommand. The task is the rest of the line.
            let task = line.trim_end().trim_start_matches("/agent").trim().to_string();
            if task.is_empty() {
                println!(
                    "  {}",
                    colors::muted("usage: /agent <task> — e.g. /agent what does the engine module do?")
                );
                return Ok(SlashAction::Continue);
            }
            let agent_opts = crate::agent::AgentOptions {
                cwd: None, // the server's cwd — same repo `ciel start` launched in
                // A `provider/model-id` session model drives the agent
                // remotely; otherwise the loaded local model does.
                model: current_model.filter(|m| m.contains('/')).map(str::to_string),
                max_steps: None,
                session: opts.session.clone(),
                // Prompts in chat, just like `ciel agent` on a tty.
                auto_approve: false,
            };
            match crate::agent::run_task(client, &agent_opts, &task).await {
                Ok(answer) => {
                    if !answer.trim().is_empty() {
                        // The agent's answer joins the conversation, so
                        // follow-up chat has its context.
                        messages.push(json!({ "role": "assistant", "content": answer }));
                        relay::emit_turn("assistant", &answer).await;
                    }
                }
                Err(e) => eprintln!("  {} {e:#}", colors::danger("error:")),
            }
            Ok(SlashAction::Continue)
        }
        "/quit" | "/exit" | "/q" => Ok(SlashAction::Quit),
        other => {
            println!("  {} unknown command '{}'", colors::danger("✗"), other);
            Ok(SlashAction::Continue)
        }
    }
}

/// Print the welcome banner of an interactive session: one status line for
/// the server and the loaded model, plus the next actions when nothing is
/// loaded yet. The shared-session note sells the app's best feature.
fn print_banner(url: &str, model: Option<&str>, n_ctx: Option<u64>) {
    println!();
    println!(
        "  {}  {} — terminal chat for local models",
        colors::primary("✦"),
        colors::strong("ciel")
    );
    println!(
        "  {} {} {}",
        colors::faint("server"),
        colors::success("✓"),
        colors::muted(url)
    );
    match model {
        Some(m) => match n_ctx {
            Some(ctx) => println!(
                "  {} {} {}",
                colors::faint("model "),
                colors::strong(m),
                colors::muted(&format!("(ctx {ctx})"))
            ),
            None => println!("  {} {}", colors::faint("model "), colors::strong(m)),
        },
        None => println!(
            "  {} {} — {}",
            colors::faint("model "),
            colors::danger("nothing loaded"),
            colors::muted("`/model` to pick one · `ciel pull` to download one")
        ),
    }
    println!(
        "  {}",
        colors::faint("this session is shared with voice + the avatar page")
    );
    println!("  {}", colors::faint("/help for commands · Ctrl-D to quit"));
    println!();
}

/// Write the conversation to `path` as a simple Markdown document.
fn render_markdown(messages: &[Value], path: &std::path::Path) -> Result<()> {
    use std::io::Write as _;
    let mut doc = String::new();
    doc.push_str("# ciel conversation\n\n");
    for m in messages {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("?");
        let content = m.get("content").and_then(Value::as_str).unwrap_or("");
        let title = match role {
            "user" => "you",
            "system" => "system",
            _ => "ciel",
        };
        doc.push_str(&format!("## {title}\n\n{content}\n\n"));
    }
    let mut f =
        std::fs::File::create(path).with_context(|| format!("creating {}", path.display()))?;
    f.write_all(doc.as_bytes())
        .with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

/// Where the REPL keeps its input history.
fn history_path() -> std::path::PathBuf {
    crate::config::config_home().join("history")
}
