//! ciel — terminal chat client for the local LLM server.
//!
//! A single binary that talks to a running `ciel-server` over its
//! OpenAI-compatible API and the small `/api/*` surface the server exposes
//! for model management and downloads.

use std::ffi::OsString;
use std::io::IsTerminal;

use anyhow::Result;
use clap::{Parser, Subcommand};

mod chat;
mod client;
mod colors;
mod config;
mod hub;

use chat::ChatOptions;
use client::Client;
use config::Config;

/// Subcommand names, for the bare-prompt shorthand (`ciel "hello"`).
const SUBCOMMANDS: &[&str] = &[
    "chat",
    "models",
    "test",
    "ls",
    "load",
    "unload",
    "hub",
    "files",
    "pull",
    "config",
    "help",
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
    },

    /// Show the model currently loaded in the server
    Models,

    /// Check server connectivity, models, and library size
    Test,

    /// List GGUF files in the server's models directory
    Ls,

    /// Load a downloaded GGUF file into the engine
    Load {
        /// Model file (name inside the server's models dir)
        file: String,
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

    /// Download a GGUF file through the server
    Pull {
        /// Repository, e.g. `ggml-org/Qwen2.5-0.5B-Instruct-GGUF`
        repo: String,
        /// File name inside the repository
        file: String,
    },

    /// Show or change CLI settings
    Config {
        #[command(subcommand)]
        action: Option<ConfigAction>,
    },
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

/// True when the first meaningful argument is not a known subcommand, so
/// the bare-prompt shorthand (`ciel "hello"`) should kick in.
fn needs_chat_shorthand(args: &[OsString]) -> bool {
    let Some(first) = args.iter().skip(1).find(|a| {
        let s = a.to_string_lossy();
        s != "--" && !s.starts_with('-')
    }) else {
        return false; // only flags: let clap handle help/version/etc.
    };
    !SUBCOMMANDS.contains(&first.to_string_lossy().as_ref())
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
    });

    match cmd {
        Cmd::Chat {
            prompt,
            system,
            temperature,
            max_tokens,
            no_stream,
        } => {
            let mut opts = ChatOptions {
                system: system.or_else(|| cfg.system.clone()),
                temperature: temperature.or(cfg.temperature),
                max_tokens: max_tokens.or(cfg.max_tokens),
                stream: !no_stream,
            };
            if !prompt.is_empty() {
                let text = prompt.join(" ");
                chat::one_shot(&client, &opts, &text, false).await?;
                return Ok(());
            }
            if std::io::stdin().is_terminal() {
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
            println!("{} {}", colors::faint("server"), colors::muted(client.base()));
            match client.health().await {
                Ok(h) => match h.model {
                    Some(m) => println!(
                        "  {} {} (ctx {})",
                        colors::success("✓"),
                        colors::strong(&m),
                        h.n_ctx
                    ),
                    None => println!(
                        "  {} reachable, nothing loaded",
                        colors::success("✓")
                    ),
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
                println!("{}", colors::muted("no GGUF files yet — try `ciel pull` or `ciel hub`"));
                return Ok(());
            }
            let loaded = client.health().await.ok().and_then(|h| h.model);
            println!(
                "  {:<10} {:<48} {}",
                colors::faint("SIZE"),
                colors::faint("FILE"),
                colors::faint("MODIFIED")
            );
            for f in files {
                let mark = match &loaded {
                    Some(m) if f.path.ends_with(m.as_str()) => colors::primary("→"),
                    _ => " ".to_string(),
                };
                println!(
                    "{} {:<10} {:<48} {}",
                    mark,
                    colors::muted(&colors::human_bytes(f.size)),
                    colors::strong(&f.path),
                    colors::faint(&format!("{}", f.modified))
                );
            }
            Ok(())
        }

        Cmd::Load { file } => match client.load(&file).await {
            Ok(v) => {
                let name = v.get("model").and_then(serde_json::Value::as_str).unwrap_or(&file);
                let ctx = v.get("n_ctx").and_then(serde_json::Value::as_u64).unwrap_or(0);
                println!("  {} {} (ctx {})", colors::success("loaded"), colors::strong(name), ctx);
                Ok(())
            }
            Err(e) => {
                eprintln!("{} {e}", colors::danger("error:"));
                if e.to_string().contains("404") || e.to_string().to_lowercase().contains("not found") {
                    eprintln!("hint: run `ciel ls` to see what the server has downloaded");
                }
                Err(e)
            }
        },

        Cmd::Unload => {
            client.unload().await?;
            println!("{}", colors::success("model unloaded"));
            Ok(())
        }

        Cmd::Hub { query, page } => {
            let q = if query.is_empty() { None } else { Some(query.join(" ")) };
            hub::search(q.as_deref(), page).await
        }

        Cmd::Files { repo } => hub::files(&repo).await,

        Cmd::Pull { repo, file } => hub::pull(&client, &repo, &file).await,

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
                    println!("  {}", colors::faint(&format!("saved to {}", Config::path().display())));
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
