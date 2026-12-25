//! Interactive and one-shot chat against the server's OpenAI-compatible API.
//!
//! The REPL keeps the conversation in memory, streams tokens as they arrive,
//! and understands a few slash commands. Piped stdin and `ciel chat "prompt"`
//! both take the one-shot path with no decoration.

use std::io::{IsTerminal, Write};

use anyhow::{Context, Result};
use serde_json::{json, Value};

use base64::Engine as _;


use crate::{
    clip::{self, ClipImage},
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
        // Chat = agent: the model may inspect and (with approval) edit the
        // repo mid-conversation; activity frames render inline below.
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
    let mut cancelled = false;

    // Production rendering when attached to a terminal: a spinner while the
    // first token is in flight, then live Markdown redraw. Piped output keeps
    // the plain streaming path so scripts never see escape codes.
    let pretty = std::io::stdout().is_terminal();
    // Prose arrives in segments — the model may think out loud between tool
    // calls — and each segment gets its own renderer so activity lines below
    // never collide with a stale cursor.
    let mut segment = String::new();
    let mut seg_render: Option<render::Stream> = None;
    let mut spinner = pretty.then(render::Spinner::new);
    let mut first_token = false;
    // Run id from the agent's `run_start` frame, for Ctrl-C cancellation.
    let mut run_id: Option<String> = None;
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
                "done" => {}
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
    Ok(reply)
}
/// Interactive chat session.
pub async fn repl(client: &Client, opts: &mut ChatOptions) -> Result<()> {
    use rustyline::error::ReadlineError;
    use rustyline::DefaultEditor;

    let mut rl = DefaultEditor::new().context("starting the line editor")?;
    let history_path = history_path();
    let _ = rl.load_history(&history_path);

    let mut health = client.health().await.ok();
    let mut model = health.as_ref().and_then(|h| h.model.clone());
    let mut n_ctx = health.as_ref().map(|h| h.n_ctx);

    // Preferred model from config: load it when nothing is served yet —
    // resolved before the startup screen so the banner shows the truth.
    let mut load_error = None;
    if model.is_none() {
        if let Some(preferred) = crate::config::Config::load().ok().and_then(|c| c.model) {
            if preferred.contains('/') {
                // A `provider/model-id` preference — remote, nothing to
                // load; the server routes chat requests carrying it.
                model = Some(preferred);
            } else {
                match client.load(&preferred).await {
                    Ok(v) => {
                        model = v.get("model").and_then(Value::as_str).map(str::to_string);
                    }
                    Err(e) => {
                        load_error = Some(format!("could not auto-load '{preferred}': {e}"))
                    }
                }
            }
        }
        if model.is_some() {
            // Refresh so the banner (and status strip) know the real ctx.
            health = client.health().await.ok();
            n_ctx = health.as_ref().map(|h| h.n_ctx);
        }
    }

    let session_label = opts
        .session_enabled()
        .then(|| opts.session.as_deref().unwrap_or("").trim().to_string());
    startup_screen(
        client.base(),
        health.is_some(),
        model.as_deref(),
        n_ctx,
        session_label.clone(),
        load_error.as_deref(),
    );

    let mut messages: Vec<Value> = Vec::new();
    let mut turn_count = 0usize;
    // Images queued for the next user message (`/image`, dragged paths, @mentions).
    let mut pending: Vec<Attachment> = Vec::new();

    loop {
        // Clean input: the prompt on its own, no rules, no status strip —
        // context lives in the startup screen. The single blank line after
        // each reply (Stream::finish) is the only separator.
        let prompt = paint(colors::PRIMARY, "> ");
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

        // A line that is only a path to an image file (drag & drop, copied
        // file location) attaches instead of being sent as literal text.
        // Checked before slash commands so absolute paths like /tmp/x.png
        // are recognized; real commands are never existing image files.
        if let Some(path) = clip::lone_image_path(&line) {
            match clip::load_file(&path) {
                Ok(img) => {
                    push_attachment(&mut pending, img, path.to_string_lossy().to_string());
                }
                Err(e) => eprintln!("  {} {e:#}", colors::danger("error:")),
            }
            continue;
        }

        if line.starts_with('/') {
            match handle_slash(client, &mut messages, &mut pending, &line, turn_count, model.as_deref(), opts).await {
                Ok(SlashAction::Continue) => {}
                Ok(SlashAction::Model(m)) => {
                    model = Some(m);
                }
                Ok(SlashAction::Quit) => break,
                Err(e) => eprintln!("{} {e:#}", colors::danger("error:")),
            }
            continue;
        }

        // `@path` mentions of image files are pulled out and attached; the
        // rest of the message goes as typed.
        let line = extract_image_mentions(&line, &mut pending);
        if !line.is_empty() {
            let _ = rl.add_history_entry(&line);
        }
        // The relay carries text only — note attachments so the avatar/voice
        // side still sees something happened.
        let attach_note = if pending.is_empty() {
            String::new()
        } else {
            format!(
                "[{} image{} attached]",
                pending.len(),
                if pending.len() > 1 { "s" } else { "" }
            )
        };
        let display = match (line.is_empty(), attach_note.is_empty()) {
            (true, false) => attach_note,
            (false, true) => line.clone(),
            (false, false) => format!("{line}  {attach_note}"),
            (true, true) => String::new(),
        };
        relay::emit_turn("user", &display).await;
        messages.push(json!({
            "role": "user",
            "content": user_content(&line, &pending),
        }));
        pending.clear();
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

/// Most images attached to a single message — more just bloats the context.
const MAX_ATTACHMENTS: usize = 4;

/// An image riding along with the next user message, already encoded as an
/// OpenAI `image_url` data URL.
struct Attachment {
    data_url: String,
}

fn attachment_from(img: ClipImage) -> Attachment {
    Attachment {
        data_url: format!(
            "data:{};base64,{}",
            img.format.mime(),
            base64::engine::general_purpose::STANDARD.encode(&img.bytes)
        ),
    }
}

/// Announce + queue a captured image, enforcing the per-message cap.
/// Returns whether the image was actually queued.
fn push_attachment(pending: &mut Vec<Attachment>, img: ClipImage, label: impl Into<String>) -> bool {
    if pending.len() >= MAX_ATTACHMENTS {
        println!(
            "  {} at most {MAX_ATTACHMENTS} images per message",
            colors::danger("✗")
        );
        return false;
    }
    let label = label.into();
    println!(
        "  {} attached {} ({} · {})",
        colors::success("📎"),
        colors::strong(&label),
        img.format.ext().to_uppercase(),
        img.human_size()
    );
    pending.push(attachment_from(img));
    true
}

/// Build the wire `content` for a user message: a plain string when nothing
/// is attached, an OpenAI multimodal array (`text` + `image_url` parts)
/// otherwise — exactly what the server's vision path consumes.
fn user_content(text: &str, images: &[Attachment]) -> Value {
    if images.is_empty() {
        return json!(text);
    }
    let mut parts = vec![json!({ "type": "text", "text": text })];
    for img in images {
        parts.push(json!({
            "type": "image_url",
            "image_url": { "url": img.data_url },
        }));
    }
    json!(parts)
}

/// Pull `@path` image-file mentions out of a message: each one that resolves
/// to a real image is attached and removed from the text; anything else
/// (emails, prose, code) stays exactly as typed.
fn extract_image_mentions(line: &str, pending: &mut Vec<Attachment>) -> String {
    if !line.contains('@') {
        return line.to_string();
    }
    let chars: Vec<char> = line.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        // Not an @-token start: pass the character through untouched.
        if chars[i] != '@' || i + 1 >= chars.len() || chars[i + 1].is_whitespace() {
            out.push(chars[i]);
            i += 1;
            continue;
        }
        // Scan the mentioned token: runs to the next whitespace, honouring
        // backslash-escaped spaces inside it (the shape a terminal leaves
        // behind when a path containing spaces is dropped).
        let mut token = String::new();
        let mut j = i + 1;
        while j < chars.len() && !chars[j].is_whitespace() {
            if chars[j] == '\\' && j + 1 < chars.len() && chars[j + 1] == ' ' {
                token.push(' ');
                j += 2;
            } else {
                token.push(chars[j]);
                j += 1;
            }
        }
        // Drop one pair of enclosing quotes, if present.
        let cleaned = if token.len() >= 2 && token.starts_with('"') && token.ends_with('"') {
            token[1..token.len() - 1].to_string()
        } else {
            token.clone()
        };
        // A readable image → attach it and drop the token from the text.
        // Anything else (unresolvable path, cap reached) stays as typed.
        let attached = match clip::load_file(&clip::expand_home(&cleaned)) {
            Ok(img) => push_attachment(pending, img, cleaned.clone()),
            Err(_) => false,
        };
        if !attached {
            out.push('@');
            out.push_str(&cleaned);
        }
        i = j;
    }
    out
}

async fn handle_slash(
    client: &Client,
    messages: &mut Vec<Value>,
    pending: &mut Vec<Attachment>,
    line: &str,
    turn_count: usize,
    current_model: Option<&str>,
    _opts: &ChatOptions,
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
                ("/image [path]", "attach an image — no path: capture the clipboard; path: attach that file"),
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
                .map(|m| {
                    content_to_markdown(m.get("content").unwrap_or(&Value::Null))
                        .chars()
                        .count()
                })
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
        "/image" => {
            // The whole remainder of the line is the path — it may contain
            // spaces (drag & drop leaves quotes or "\\ " escapes behind).
            let arg = line[cmd.len()..].trim();
            if arg.is_empty() {
                // No argument: capture whatever image sits on the system
                // clipboard (wl-paste / xclip / osascript / powershell).
                match clip::from_clipboard().await {
                    Ok(Some(img)) => {
                        push_attachment(pending, img, "clipboard");
                    }
                    Ok(None) => println!(
                        "  {} nothing image-like on the clipboard — copy an image first, or use `/image <path>`",
                        colors::muted("·")
                    ),
                    Err(e) => println!("  {} {e:#}", colors::danger("✗")),
                }
            } else {
                let cleaned = arg
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .unwrap_or(arg)
                    .replace("\\ ", " ");
                let path = clip::expand_home(&cleaned);
                match clip::load_file(&path) {
                    Ok(img) => {
                        push_attachment(pending, img, path.to_string_lossy().to_string());
                    }
                    Err(e) => println!("  {} {e:#}", colors::danger("✗")),
                }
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

/// The startup screen: one compact block — version + server, the loaded
/// model + ctx + session, and a single dim tip line. Nothing repeats in the
/// REPL; each prompt is just `> `.
fn startup_screen(
    url: &str,
    server_ok: bool,
    model: Option<&str>,
    n_ctx: Option<u64>,
    session: Option<String>,
    load_error: Option<&str>,
) {
    println!();
    let server = if server_ok {
        format!("{} {}", colors::success("server ✓"), colors::muted(url))
    } else {
        format!("{} {}", colors::danger("server ✗"), colors::muted(url))
    };
    println!(
        "  {}  {}",
        colors::strong(&format!("ciel CLI {}", env!("CARGO_PKG_VERSION"))),
        server
    );
    match model {
        Some(m) => {
            let mut line = colors::muted(short_model(m)).to_string();
            if let Some(ctx) = n_ctx.filter(|c| *c > 0) {
                line.push_str(&format!(
                    "  {}",
                    colors::faint(&format!("ctx {}", human_ctx(ctx)))
                ));
            }
            if let Some(s) = &session {
                line.push_str(&colors::faint(&format!("  session \"{s}\"")));
            }
            println!("  {line}");
        }
        None => println!(
            "  {}  {}",
            colors::muted("no model loaded"),
            colors::text("`/model` to pick one")
        ),
    }
    if let Some(err) = load_error {
        println!("  {} {err}", colors::danger("auto-load failed:"));
    }
    println!(
        "  {}",
        colors::faint("/image clipboard · drop files or @mention paths — /help for commands")
    );
}

/// Model name without any `provider/` or folder prefix.
fn short_model(m: &str) -> &str {
    m.rsplit('/').next().unwrap_or(m)
}

/// Context window as a compact label: 32768 → "32k".
fn human_ctx(n: u64) -> String {
    if n >= 1024 {
        format!("{}k", n / 1024)
    } else {
        n.to_string()
    }
}

/// Message content as plain Markdown text: strings pass through; multimodal
/// arrays become their text parts plus a note about the attached images.
fn content_to_markdown(content: &Value) -> String {
    match content {
        Value::String(s) => s.clone(),
        Value::Array(parts) => {
            let mut text = String::new();
            let mut images = 0usize;
            for p in parts {
                match p.get("type").and_then(Value::as_str) {
                    Some("text") => {
                        if let Some(t) = p.get("text").and_then(Value::as_str) {
                            if !text.is_empty() {
                                text.push(' ');
                            }
                            text.push_str(t);
                        }
                    }
                    Some("image_url") => images += 1,
                    _ => {}
                }
            }
            if images > 0 {
                if !text.is_empty() {
                    text.push_str("\n\n");
                }
                text.push_str(&format!(
                    "> 📎 {images} image{} attached",
                    if images > 1 { "s" } else { "" }
                ));
            }
            text
        }
        _ => String::new(),
    }
}

/// Write the conversation to `path` as a simple Markdown document.
fn render_markdown(messages: &[Value], path: &std::path::Path) -> Result<()> {
    use std::io::Write as _;
    let mut doc = String::new();
    doc.push_str("# ciel conversation\n\n");
    for m in messages {
        let role = m.get("role").and_then(Value::as_str).unwrap_or("?");
        let content = content_to_markdown(m.get("content").unwrap_or(&Value::Null));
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
