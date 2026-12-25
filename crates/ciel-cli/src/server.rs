//! `ciel start|stop|status` — the server-only lifecycle: build if needed,
//! spawn detached (pidfile + log under `run/assistant/`, same bookkeeping as
//! `ciel assistant`), wait for /health, and report what is actually running.
//!
//! The shared pidfile means `ciel start` and `ciel assistant` recognise each
//! other's server: starting the stack when the server already runs leaves it
//! as-is, and `ciel stop` stops exactly the server `ciel start` spawned.

use std::io::IsTerminal as _;
use std::time::Duration;

use anyhow::{bail, Result};

use crate::assistant;
use crate::colors;
use crate::picker;
use crate::remote;

#[derive(clap::Args)]
pub struct ServeArgs {
    /// Model GGUF to load; without it, the interactive picker runs
    #[arg(long)]
    pub model: Option<String>,

    /// ciel-server port
    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Voice-asset root passed to the server
    #[arg(long, default_value = "models/voice")]
    pub voice_models: String,

    /// Shared conversation session id (voice + CLI + avatar page)
    #[arg(long, default_value = "ciel")]
    pub session: String,

    /// GPU policy: auto (default) hides the GPU when free VRAM is below
    /// --gpu-min-free-mb; 0 = CPU-only; 1 = force GPU visible
    #[arg(long, default_value = "auto")]
    pub gpu: String,

    /// Free-VRAM threshold (MiB) for the auto policy
    #[arg(long, default_value_t = 2048)]
    pub gpu_min_free_mb: u64,

    /// Don't run cargo builds; fail if the server binary is missing
    #[arg(long)]
    pub no_build: bool,

    /// Build the server without the CUDA feature (CPU-only binary)
    #[arg(long)]
    pub cpu_build: bool,
}

impl Default for ServeArgs {
    /// Mirrors the clap `default_value`s — used for the interactive
    /// "start the server now?" offer, aimed at the CLI's configured URL.
    fn default() -> Self {
        ServeArgs {
            model: None,
            port: 8080,
            voice_models: "models/voice".to_string(),
            session: "ciel".to_string(),
            gpu: "auto".to_string(),
            gpu_min_free_mb: 2048,
            no_build: false,
            cpu_build: false,
        }
    }
}

impl ServeArgs {
    pub fn from_url(base: &str) -> Self {
        let port = base
            .rsplit_once(':')
            .and_then(|(_, p)| p.trim_end_matches('/').parse::<u16>().ok())
            .unwrap_or(8080);
        ServeArgs {
            port,
            ..ServeArgs::default()
        }
    }
}

/// When the server cannot be reached and a terminal is attached, turn the
/// dead end into an action: offer to `ciel start` right here. Non-interactive
/// callers just get the original error (its message already names the fix).
pub async fn ensure_reachable(client: &crate::client::Client) -> Result<()> {
    match client.health().await {
        Ok(_) => Ok(()),
        Err(e) => {
            if !std::io::stdin().is_terminal() || !std::io::stdout().is_terminal() {
                return Err(e);
            }
            eprintln!("{} {e:#}", colors::danger("error:"));
            print!("  {} [Y/n] ", colors::faint("start the server now?"));
            use std::io::Write as _;
            let _ = std::io::stdout().flush();
            let mut line = String::new();
            std::io::stdin().read_line(&mut line)?;
            let answer = line.trim().to_ascii_lowercase();
            if answer.is_empty() || answer.starts_with('y') {
                let opts = ServeArgs::from_url(client.base());
                start(&opts).await?;
                if client.health().await.is_ok() {
                    return Ok(());
                }
                bail!("server still unreachable after start — check run/assistant/server.log");
            }
            bail!("continuing without a server — start one later with `ciel start`");
        }
    }
}

/// `ciel start` — spawn the server if it is not already running.
pub async fn start(opts: &ServeArgs) -> Result<()> {
    let root = assistant::repo_root()?;

    if let Some(pid) = assistant::member_pid(&root, "server").filter(|p| assistant::alive(*p)) {
        println!(
            "{} {} — http://127.0.0.1:{}",
            colors::success("server already running"),
            colors::muted(&format!("(pid {pid}, leaving it as-is)")),
            opts.port
        );
        println!(
            "  {}",
            colors::faint("stop it with `ciel stop` · full stack: `ciel assistant`")
        );
        return Ok(());
    }
    // A stale pidfile from a dead process: clear it so start_member rewrites.
    let _ = std::fs::remove_file(assistant::pid_file(&root, "server"));

    // Model: --model when given, else the picker (default fallback when the
    // picker has no terminal and no usable default). Remote provider models
    // (ciel.toml `[providers.*]`) join the list — no server is running yet,
    // so they are fetched straight from the providers themselves.
    let default = std::path::Path::new(assistant::DEFAULT_MODEL);
    let mode = if opts.model.is_some() {
        picker::Mode::Explicit
    } else {
        picker::Mode::Auto
    };
    let remote = remote::fetch_all(&root).await;
    let choice = match &opts.model {
        // `--model provider/model-id` pins a remote model directly.
        Some(m) if m.contains('/') => picker::Choice::Remote(m.clone()),
        _ => picker::pick(&root.join("models"), Some(default), None, &remote, mode)?,
    };

    assistant::ensure_server_built(&root, opts.no_build, opts.cpu_build)?;

    let gpu_ok = assistant::gpu_visible(&opts.gpu, opts.gpu_min_free_mb);
    if !gpu_ok {
        assistant::log(&format!(
            "GPU hidden -> brain runs CPU-only (free VRAM below {} MiB or no NVIDIA GPU; override with --gpu 1)",
            opts.gpu_min_free_mb
        ));
    }

    let server_bin = root.join("target/release/ciel-server");
    let port_s = opts.port.to_string();
    let mut args: Vec<String> = Vec::new();
    let model_label = match choice {
        picker::Choice::Local(path) => {
            let model_str = path.display().to_string();
            assistant::log(&format!("model: {model_str}"));
            args.push("--model".to_string());
            args.push(model_str.clone());
            model_str
        }
        picker::Choice::Remote(id) => {
            // Keep the brain empty: without this the server would still
            // load `model` from ciel.toml and shadow the remote choice.
            args.push("--no-model".to_string());
            assistant::log(&format!(
                "model: remote {id} — the server starts without a local model"
            ));
            // Remember the choice: `ciel chat` prefers the configured model
            // when the server is not serving anything yet.
            let mut cfg = crate::config::Config::load().unwrap_or_default();
            crate::config::set(&mut cfg, "model", &id)?;
            cfg.save()?;
            println!(
                "  {} preferred model set to {} — `ciel chat` will use it",
                colors::success("✓"),
                colors::strong(&id)
            );
            format!("remote {id}")
        }
    };
    args.push("--port".to_string());
    args.push(port_s);
    args.push("--voice-models".to_string());
    args.push(opts.voice_models.clone());
    args.push("--voice-session".to_string());
    args.push(opts.session.clone());
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    let envs: Vec<(&str, &str)> =
        if gpu_ok { vec![] } else { vec![("CUDA_VISIBLE_DEVICES", "")] };
    assistant::start_member(&root, "server", &server_bin.to_string_lossy(), &args, &envs)?;
    assistant::log(&format!(
        "waiting for the brain on http://127.0.0.1:{} (model load can take minutes)...",
        opts.port
    ));
    let healthy = assistant::wait_health(opts.port, Duration::from_secs(600)).await;
    if !healthy {
        assistant::tail_log(&root, "server", 20);
        assistant::stop_member(&root, "server");
        bail!("server did not become healthy on :{}", opts.port);
    }

    let gpu_note = if gpu_ok { "visible" } else { "hidden" };
    println!();
    println!(
        "  {} {} — {}",
        colors::success("server up"),
        colors::strong(&format!("http://127.0.0.1:{}", opts.port)),
        colors::muted(&format!("{model_label} (GPU {gpu_note})"))
    );
    println!(
        "  {} {} · {} · {}",
        colors::faint("next:"),
        colors::text("ciel chat"),
        colors::text("ciel assistant (full stack)"),
        colors::text("ciel stop")
    );
    Ok(())
}

/// `ciel stop` — stop the server (the one `ciel start`/`ciel assistant` spawned).
pub fn stop() -> Result<()> {
    let root = assistant::repo_root()?;
    match assistant::member_pid(&root, "server") {
        Some(pid) if assistant::alive(pid) => {
            assistant::stop_member(&root, "server");
            println!("{}", colors::success("server stopped"));
            Ok(())
        }
        _ => {
            let _ = std::fs::remove_file(assistant::pid_file(&root, "server"));
            println!("{}", colors::muted("server is not running"));
            Ok(())
        }
    }
}

/// `ciel status` — what is actually running: pid, model, ctx, port, VRAM,
/// log location. `base` is the configured server URL.
pub async fn status(base: &str) -> Result<()> {
    let root = assistant::repo_root().ok();
    let pid = root
        .as_ref()
        .and_then(|r| assistant::member_pid(r, "server"))
        .filter(|p| assistant::alive(*p));

    // Probe the configured URL even without a pidfile: someone may run the
    // server by hand (make serve, systemd, another checkout).
    let health = match crate::client::Client::new(base) {
        Ok(c) => c.health().await.ok(),
        Err(_) => None,
    };

    match (&pid, &health) {
        (Some(pid), Some(h)) => {
            println!("  {} {}", colors::strong("server "), colors::success("running"));
            println!("  {} {pid}", colors::faint("  pid  "));
            match &h.model {
                Some(m) => println!(
                    "  {} {} (ctx {})",
                    colors::faint("  model"),
                    colors::strong(m),
                    h.n_ctx
                ),
                None => println!(
                    "  {} {}",
                    colors::faint("  model"),
                    colors::muted("nothing loaded — `/model` in chat, or `ciel start`")
                ),
            }
            if let Some(vram) = assistant::gpu_vram_used_mib() {
                println!("  {} {vram} MiB", colors::faint("  vram "));
            }
            if let Some(r) = &root {
                println!(
                    "  {} {}",
                    colors::faint("  log  "),
                    colors::faint(&assistant::log_file(r, "server").display().to_string())
                );
            }
            println!(
                "  {}",
                colors::faint("stop with `ciel stop` · full stack: `ciel assistant status`")
            );
            Ok(())
        }
        (Some(pid), None) => {
            println!(
                "  {} {} (pid {})",
                colors::strong("server "),
                colors::success("running"),
                pid
            );
            println!(
                "  {} {}",
                colors::muted("not answering /health yet — still loading a model?"),
                colors::faint(&format!(
                    "log: {}",
                    root.as_ref()
                        .map(|r| assistant::log_file(r, "server").display().to_string())
                        .unwrap_or_default()
                ))
            );
            Ok(())
        }
        (None, Some(_)) => {
            println!(
                "  {} {} (not started by ciel — pidfile missing)",
                colors::strong("server "),
                colors::success("running")
            );
            println!("  {}", colors::faint("stop it wherever you started it"));
            Ok(())
        }
        (None, None) => {
            println!("  {} {}", colors::strong("server "), colors::muted("stopped"));
            println!(
                "  {}",
                colors::faint("start one with `ciel start` (or `ciel assistant` for the full stack)")
            );
            Ok(())
        }
    }
}
