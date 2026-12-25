//! ciel — terminal chat client for the local LLM server.
//!
//! A single binary that talks to a running `ciel-server` over its
//! OpenAI-compatible API and the small `/api/*` surface the server exposes
//! for model management and downloads.

use std::ffi::OsString;
use std::io::IsTerminal;

use anyhow::Result;
use clap::{Parser, Subcommand};

mod agent;
mod assistant;
mod chat;
mod client;
mod colors;
mod config;
mod hub;
mod picker;
mod relay;
mod remote;
mod render;
mod server;
mod setup;

use chat::ChatOptions;
use client::Client;
use config::Config;

/// Subcommand names, for the bare-prompt shorthand (`ciel "hello"`).
const SUBCOMMANDS: &[&str] = &[
    "chat", "agent", "models", "test", "ls", "load", "unload", "hub", "files", "pull",
    "config", "assistant", "pick-model", "start", "stop", "status", "setup", "help",
];

#[derive(Parser)]
#[command(
    name = "ciel",
    version,
    about = "Terminal chat client for the local LLM server",
    subcommand_negates_reqs = true
)]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,

    /// Server URL (overrides config file and CIEL_URL)
    #[arg(short = 'u', long, global = true)]
    url: Option<String>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Interactive chat; with a prompt argument, one-shot instead
    Chat {
        /// Prompt text; omit for an interactive session
        prompt: Vec<String>,

        /// System prompt (defaults to config or the built-in one)
        #[arg(short, long)]
        system: Option<String>,

        /// Sampling temperature
        #[arg(short, long)]
        temperature: Option<f32>,

        /// Maximum tokens to generate
        #[arg(long)]
        max_tokens: Option<u32>,

        /// Wait for the full reply instead of streaming
        #[arg(long)]
        no_stream: bool,

        /// Shared conversation session id (default for interactive chat:
        /// "ciel", matching the voice daemon and the avatar page)
        #[arg(long)]
        session: Option<String>,
    },

    /// Run a coding-agent task: the server plans, calls tools, and reports
    /// back with Claude-Code-style activity rendering
    Agent {
        /// What the agent should accomplish, e.g. `ciel agent "fix the failing test"`
        task: Vec<String>,

        /// Working directory for the file tools (default: the server's cwd)
        #[arg(long)]
        cwd: Option<String>,

        /// Model override — usually a `provider/model-id` remote preference;
        /// defaults to whatever the server routes (loaded model or provider default)
        #[arg(short, long)]
        model: Option<String>,

        /// Step budget for the agent loop
        #[arg(long)]
        max_steps: Option<usize>,

        /// Shared session the final answer is recorded into
        #[arg(long)]
        session: Option<String>,

        /// Approve every tool call without prompting
        #[arg(short = 'y', long)]
        yes: bool,
    },

    /// Show the model currently loaded in the server
    Models,

    /// Check server connectivity, models, and library size
    Test,

    /// List GGUF files in the server's models directory
    Ls,

    /// Load a downloaded GGUF file into the engine
    Load {
        /// Model file — anything `ciel ls` shows, a bare file name, or
        /// separate path segments: `ciel load LiquidAI/repo model.gguf`
        #[arg(required = true)]
        file: Vec<String>,
    },

    /// Free the loaded model
    Unload,

    /// Search Hugging Face for GGUF models
    Hub {
        /// Search words
        query: Vec<String>,
        /// Result page (0-based)
        #[arg(long, default_value_t = 0)]
        page: u32,
    },

    /// List the GGUF files of a Hugging Face repository
    Files {
        /// Repository, e.g. `ggml-org/Qwen2.5-0.5B-Instruct-GGUF`
        repo: String,
    },

    /// Download a GGUF model; with no arguments, opens the guided funnel
    /// (search -> pick repo -> pick file -> download -> load)
    Pull {
        /// Repository (`owner/name`), a full `owner/name/file.gguf` path,
        /// or a search query (omit entirely for the guided funnel)
        repo: Option<String>,
        /// File name inside the repository (omit to pick interactively)
        file: Option<String>,
    },

    /// Show or change CLI settings
    Config {
        #[command(subcommand)]
        action: Option<ConfigAction>,
    },

    /// Boot the unified assistant stack: server + voice bridge + avatar
    /// relay + page (`ciel assistant status|stop` inspects or stops it)
    Assistant {
        #[command(subcommand)]
        action: Option<AssistantAction>,
        #[command(flatten)]
        opts: assistant::StartArgs,
    },

    /// Pick a model interactively — local GGUF files plus any remote
    /// provider models configured in ciel.toml. Prints the chosen path
    /// (local) or `provider/model-id` (remote) on stdout
    PickModel {
        /// Current/default model (pre-focused; non-tty fallback)
        current: Option<String>,
        /// "explicit" (use current as-is when it exists) or "auto" (picker)
        mode: Option<String>,
    },

    /// Build if needed and start the server (detached); opens the model
    /// picker when no model is pinned
    Start {
        #[command(flatten)]
        opts: server::ServeArgs,
    },

    /// Stop the server started by `ciel start`
    Stop,

    /// Show server state: pid, model, ctx, VRAM, log location
    Status,

    /// Guided setup wizards
    Setup {
        #[command(subcommand)]
        what: SetupWhat,
    },
}

#[derive(Subcommand)]
enum SetupWhat {
    /// Download and verify the voice models (VAD + ASR + TTS)
    Voice,
}

#[derive(Subcommand)]
enum AssistantAction {
    /// Show what is running
    Status,
    /// Stop the whole stack
    Stop,
}

#[derive(Subcommand)]
enum ConfigAction {
    /// Show the effective configuration
    Show,
    /// Set a key: url, model, system, temperature, max_tokens
    Set { key: String, value: String },
    /// Print a single value
    Get { key: String },
    /// Remove a key
    Unset { key: String },
}

fn main() {
    let mut args: Vec<OsString> = std::env::args_os().collect();
    if args.len() > 1 && needs_chat_shorthand(&args) {
        args.insert(1, OsString::from("chat"));
    }
    let cli = Cli::parse_from(args);
    let result = match tokio::runtime::Runtime::new() {
        Ok(rt) => rt.block_on(run(cli)),
        Err(e) => Err(anyhow::anyhow!(e)),
    };
    let code = match result {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("{} {e:#}", colors::danger("error:"));
            1
        }
    };
    std::process::exit(code);
}

/// Truncate `s` to `max` characters, marking the cut with an ellipsis.
fn ellipsis(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    let cut: String = s.chars().take(max.saturating_sub(1)).collect();
    format!("{cut}\u{2026}")
}

/// Human-friendly age of a Unix timestamp: "just now", "5m ago", "3d ago",
/// then `YYYY-MM-DD` once it stops being recent.
fn rel_time(epoch: i64) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(epoch);
    let delta = (now - epoch).max(0);
    if delta < 60 {
        "just now".to_string()
    } else if delta < 3_600 {
        format!("{}m ago", delta / 60)
    } else if delta < 86_400 {
        format!("{}h ago", delta / 3_600)
    } else if delta < 7 * 86_400 {
        format!("{}d ago", delta / 86_400)
    } else {
        civil_date(epoch)
    }
}

/// `YYYY-MM-DD` for a Unix timestamp (Howard Hinnant's civil-from-days).
fn civil_date(epoch: i64) -> String {
    let days = epoch.div_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}-{:02}-{:02}", if m <= 2 { y + 1 } else { y }, m, d)
}

/// True when the first meaningful argument is not a known subcommand, so
/// the bare-prompt shorthand (`ciel "hello"`) should kick in.
fn needs_chat_shorthand(args: &[OsString]) -> bool {
    let mut it = args.iter().skip(1).peekable();
    while let Some(a) = it.next() {
        let s = a.to_string_lossy();
        if s == "--" {
            return false; // everything after `--` belongs to clap
        }
        if s.starts_with('-') {
            // Skip the value of a value-taking flag (`-u URL`, `--url URL`).
            // Without this, `ciel -u http://host test` would see the URL as
            // the first non-flag argument and route to the chat shorthand.
            if s == "-u" || s == "--url" {
                it.next();
            }
            continue;
        }
        return !SUBCOMMANDS.contains(&s.as_ref());
    }
    false // only flags: let clap handle help/version/etc.
}

async fn run(cli: Cli) -> Result<()> {
    colors::init(colors::wants_color());
    let cfg = Config::load().unwrap_or_default();
    let url = cfg.resolve_url(cli.url.as_deref());
    let client = Client::new(&url)?;

    let cmd = cli.cmd.unwrap_or(Cmd::Chat {
        prompt: Vec::new(),
        system: None,
        temperature: None,
        max_tokens: None,
        no_stream: false,
        session: None,
    });

    match cmd {
        Cmd::Chat {
            prompt,
            system,
            temperature,
            max_tokens,
            no_stream,
            session,
        } => {
            let mut opts = ChatOptions {
                system: system.or_else(|| cfg.system.clone()),
                temperature: temperature.or(cfg.temperature),
                max_tokens: max_tokens.or(cfg.max_tokens),
                stream: !no_stream,
                // One-shot (prompt arg / pipe) stays stateless unless a
                // session is explicitly configured; interactive chat joins
                // the shared "ciel" session by default.
                session: session.or_else(|| cfg.session.clone()),
            };
            if !prompt.is_empty() {
                let text = prompt.join(" ");
                chat::one_shot(&client, &opts, &text, false).await?;
                return Ok(());
            }
            if std::io::stdin().is_terminal() {
                // Interactive chat joins the shared session by default.
                // opts.session already holds `session.or(cfg.session)`; only
                // fill in the default when it is still None (get_or_insert_with
                // leaves Some("")/Some(" ") untouched, same as before).
                if !opts.session_enabled() {
                    opts.session.get_or_insert_with(|| "ciel".into());
                }
                // First-run wiring: an unreachable server becomes an offer to
                // start one instead of a dead end.
                server::ensure_reachable(&client).await?;
                chat::repl(&client, &mut opts).await?;
            } else {
                // Piped stdin: read it all and answer once, no decoration.
                use tokio::io::AsyncReadExt as _;
                let mut input = String::new();
                tokio::io::stdin().read_to_string(&mut input).await?;
                let input = input.trim().to_string();
                if input.is_empty() {
                    eprintln!("ciel: no prompt on stdin");
                    return Ok(());
                }
                chat::one_shot(&client, &opts, &input, true).await?;
            }
            Ok(())
        }

        Cmd::Agent { task, cwd, model, max_steps, session, yes } => {
            let task = task.join(" ");
            let task = task.trim().to_string();
            if task.is_empty() {
                anyhow::bail!(
                    "a task is required — try: ciel agent \"summarise what this repository does\""
                );
            }
            let opts = agent::AgentOptions {
                cwd,
                // A `provider/model-id` config preference drives the agent
                // remotely; a plain local name is what the engine serves.
                model: model.or_else(|| {
                    cfg.model.clone().filter(|m| m.contains('/'))
                }),
                max_steps,
                session: session.or_else(|| cfg.session.clone()),
                // Piped stdin cannot answer prompts: approve everything.
                auto_approve: yes || !std::io::stdin().is_terminal(),
            };
            agent::run_task(&client, &opts, &task).await?;
            Ok(())
        }

        Cmd::Models => {
            let health = client.health().await?;
            match health.model {
                Some(m) => println!(
                    "{} {} (ctx {})",
                    colors::success("loaded"),
                    colors::strong(&m),
                    health.n_ctx
                ),
                None => println!("{}", colors::muted("nothing loaded")),
            }
            Ok(())
        }

        Cmd::Test => {
            println!(
                "{} {}",
                colors::faint("server"),
                colors::muted(client.base())
            );
            match client.health().await {
                Ok(h) => match h.model {
                    Some(m) => println!(
                        "  {} {} (ctx {})",
                        colors::success("✓"),
                        colors::strong(&m),
                        h.n_ctx
                    ),
                    None => println!("  {} reachable, nothing loaded", colors::success("✓")),
                },
                Err(e) => println!("  {} {e}", colors::danger("✗")),
            }
            match client.files().await {
                Ok(files) => {
                    let total: u64 = files.iter().map(|f| f.size).sum();
                    println!(
                        "  {} {} model file(s), {}",
                        colors::success("✓"),
                        files.len(),
                        colors::human_bytes(total)
                    );
                }
                Err(e) => println!("  {} {e}", colors::danger("✗")),
            }
            Ok(())
        }

        Cmd::Ls => {
            let files = client.files().await?;
            if files.is_empty() {
                println!(
                    "{}",
                    colors::muted("no GGUF files yet — try `ciel pull` or `ciel hub`")
                );
                return Ok(());
            }
            let loaded = client.health().await.ok().and_then(|h| h.model);
            // Column width follows the longest path so rows stay aligned.
            let wfile = files
                .iter()
                .map(|f| f.path.chars().count())
                .max()
                .unwrap_or(4)
                .min(64);
            // Cells go through colors::left/right so padding always
            // happens before the color wrap — headers and rows align
            // whether or not ANSI colors are on.
            println!(
                "  {} {} {}",
                colors::faint(&colors::left("SIZE", 10)),
                colors::faint(&colors::left("FILE", wfile)),
                colors::faint("MODIFIED")
            );
            for f in files {
                let mark = match &loaded {
                    Some(m) if f.path.ends_with(m.as_str()) => colors::primary("→"),
                    _ => " ".to_string(),
                };
                let size_cell = colors::left(&colors::human_bytes(f.size), 10);
                let path_cell = colors::left(&ellipsis(&f.path, wfile), wfile);
                println!(
                    "{} {} {} {}",
                    mark,
                    colors::muted(&size_cell),
                    colors::strong(&path_cell),
                    colors::faint(&rel_time(f.modified))
                );
            }
            Ok(())
        }

        Cmd::Load { file } => {
            // Accept `ciel load org/repo model.gguf` as well as one full path.
            let path = file.join("/");
            match client.load(&path).await {
                Ok(v) => {
                    let name = v
                        .get("model")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or(&path);
                    let ctx = v
                        .get("n_ctx")
                        .and_then(serde_json::Value::as_u64)
                        .unwrap_or(0);
                    println!(
                        "  {} {} (ctx {})",
                        colors::success("loaded"),
                        colors::strong(name),
                        ctx
                    );
                    Ok(())
                }
                Err(e) => {
                    // `main` prints the error once; fold the hint into it so
                    // it is not duplicated.
                    let msg = e.to_string();
                    if msg.contains("404") || msg.to_lowercase().contains("not found") {
                        Err(anyhow::anyhow!(
                            "{e}\nhint: run `ciel ls` to see what the server has downloaded"
                        ))
                    } else {
                        Err(e)
                    }
                }
            }
        }

        Cmd::Unload => {
            client.unload().await?;
            println!("{}", colors::success("model unloaded"));
            Ok(())
        }

        Cmd::Hub { query, page } => {
            let q = if query.is_empty() {
                None
            } else {
                Some(query.join(" "))
            };
            hub::search(q.as_deref(), page).await
        }

        Cmd::Files { repo } => hub::files(&repo).await,

        Cmd::Pull { repo, file } => {
            match repo.as_deref() {
                Some(r) => hub::pull(&client, r, file.as_deref()).await,
                None => hub::funnel(&client).await,
            }
        }

        Cmd::Start { opts } => server::start(&opts).await,

        Cmd::Stop => server::stop(),

        Cmd::Status => server::status(&url).await,

        Cmd::Setup { what } => match what {
            SetupWhat::Voice => setup::voice(),
        },

        Cmd::Assistant { action, opts } => match action {
            None => assistant::start(&opts).await,
            Some(AssistantAction::Status) => assistant::status(),
            Some(AssistantAction::Stop) => assistant::stop(),
        },

        Cmd::PickModel { current, mode } => {
            let root = assistant::repo_root()?;
            let mode = match mode.as_deref() {
                Some("explicit") => picker::Mode::Explicit,
                _ => picker::Mode::Auto,
            };
            // No server is necessarily running here — ask the configured
            // providers directly so their models join the list.
            let remote = remote::fetch_all(&root).await;
            // A `current` of `provider/model-id` is remote; anything else is
            // a local path/name.
            let current_remote = current.as_deref().filter(|m| m.contains('/'));
            let current_local = current
                .as_deref()
                .filter(|m| !m.contains('/'))
                .map(std::path::Path::new);
            let choice = picker::pick(
                &root.join("models"),
                current_local,
                current_remote,
                &remote,
                mode,
            )?;
            match choice {
                picker::Choice::Local(path) => println!("{}", path.display()),
                picker::Choice::Remote(id) => println!("{id}"),
            }
            Ok(())
        }

        Cmd::Config { action } => {
            let mut cfg = Config::load().unwrap_or_default();
            match action {
                None | Some(ConfigAction::Show) => {
                    config::show(&cfg, cli.url.as_deref());
                    Ok(())
                }
                Some(ConfigAction::Get { key }) => {
                    match config::get(&cfg, &key) {
                        Some(v) => println!("{v}"),
                        None => anyhow::bail!("`{key}` is not set"),
                    }
                    Ok(())
                }
                Some(ConfigAction::Set { key, value }) => {
                    config::set(&mut cfg, &key, &value)?;
                    cfg.save()?;
                    println!("  {} {} = {}", colors::success("✓"), key, value);
                    println!(
                        "  {}",
                        colors::faint(&format!("saved to {}", Config::path().display()))
                    );
                    Ok(())
                }
                Some(ConfigAction::Unset { key }) => {
                    config::unset(&mut cfg, &key)?;
                    cfg.save()?;
                    println!("  {} removed {}", colors::success("✓"), key);
                    Ok(())
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rel_time_buckets() {
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs() as i64;
        assert_eq!(rel_time(now), "just now");
        assert_eq!(rel_time(now - 300), "5m ago");
        assert_eq!(rel_time(now - 2 * 3600), "2h ago");
        assert_eq!(rel_time(now - 3 * 86_400), "3d ago");
        // older than a week: falls back to a plain date
        assert!(rel_time(now - 30 * 86_400).contains('-'));
    }

    #[test]
    fn civil_date_known_values() {
        assert_eq!(civil_date(0), "1970-01-01");
        assert_eq!(civil_date(1_767_225_600), "2026-01-01");
        assert_eq!(civil_date(1_797_984_000), "2026-12-23");
    }

    #[test]
    fn ellipsis_truncates_long_paths() {
        assert_eq!(ellipsis("short.gguf", 10), "short.gguf");
        assert_eq!(ellipsis("0123456789", 5), "0123…");
    }
}
