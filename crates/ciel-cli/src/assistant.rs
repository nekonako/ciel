//! `ciel assistant` — the unified stack launcher, the native Rust
//! replacement for the old `scripts/assistant.sh` + `scripts/assistant-stop.sh`.
//!
//! Four members, each a detached process group with a pid file and a log in
//! `<repo>/run/assistant/`:
//!
//!   server  ciel-server (release)     — the brain, shared "ciel" session
//!   voice   ciel-voice bridge (debug) — mic -> server /voice, TTS -> speaker
//!   relay   avatar param/transcript hub (npm ws server, :8790)
//!   page    avatar + chat panel (vite dev server, :5173)
//!
//! Everything the bash script did lives here: builds on demand, voice-asset
//! check, GPU auto-detection, model picker, health/port waits, status/stop.

use std::fs::OpenOptions;
use std::os::unix::process::CommandExt as _;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use crate::colors;
use crate::picker;
use crate::remote;

/// Stack member names, in launch order.
const MEMBERS: [&str; 4] = ["server", "voice", "relay", "page"];

/// Fallback model when nothing is pinned and there is no terminal to pick.
pub(crate) const DEFAULT_MODEL: &str = "models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf";

#[derive(clap::Args)]
pub struct StartArgs {
    /// Model GGUF to load; without it, the interactive picker runs
    #[arg(long)]
    pub model: Option<String>,

    /// ciel-server port
    #[arg(long, default_value_t = 8080)]
    pub port: u16,

    /// Avatar relay port (WebSocket)
    #[arg(long, default_value_t = 8790)]
    pub relay_port: u16,

    /// Avatar page port (vite dev server)
    #[arg(long, default_value_t = 5173)]
    pub page_port: u16,

    /// Voice-asset root (server-side VAD/ASR/TTS models)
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

    /// Don't run cargo/npm builds; fail if a binary is missing
    #[arg(long)]
    pub no_build: bool,

    /// Build the server without the CUDA feature (CPU-only binary)
    #[arg(long)]
    pub cpu_build: bool,
}

/// Repo root: `$CIEL_HOME`, else the nearest ancestor of the cwd holding the
/// workspace + avatar package, else the compile-time crate location.
pub fn repo_root() -> Result<PathBuf> {
    if let Some(h) = std::env::var_os("CIEL_HOME") {
        return Ok(PathBuf::from(h));
    }
    let looks_like_root = |d: &Path| {
        d.join("Cargo.toml").is_file() && d.join("packages/ciel-avatar").is_dir()
    };
    if let Ok(mut dir) = std::env::current_dir() {
        loop {
            if looks_like_root(&dir) {
                return Ok(dir);
            }
            if !dir.pop() {
                break;
            }
        }
    }
    let baked = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../..");
    if looks_like_root(&baked) {
        return Ok(baked.canonicalize().unwrap_or(baked));
    }
    bail!("cannot locate the ciel repo root (run from a checkout, or set CIEL_HOME)");
}

// ---------- run-dir bookkeeping ----------

pub(crate) fn run_dir(root: &Path) -> PathBuf {
    root.join("run/assistant")
}
pub(crate) fn pid_file(root: &Path, name: &str) -> PathBuf {
    run_dir(root).join(format!("{name}.pid"))
}
pub(crate) fn log_file(root: &Path, name: &str) -> PathBuf {
    run_dir(root).join(format!("{name}.log"))
}

/// True when `pid` exists (stale pidfiles read as not-alive; a recycled pid
/// is indistinguishable without /proc start-time bookkeeping — fine here).
pub(crate) fn alive(pid: i32) -> bool {
    // kill(pid, 0) probes liveness without touching the process. EPERM means
    // it exists but belongs to another user — still alive.
    // SAFETY: a signal probe only asks the kernel about the pid; no memory
    // of the target is dereferenced.
    let rc = unsafe { libc::kill(pid, 0) };
    rc == 0 || std::io::Error::last_os_error().raw_os_error() == Some(libc::EPERM)
}

/// Send `sig` to the whole process group of `pid` — the way the old
/// script's setsid + `kill -- -pid` worked (spawn uses process_group(0),
/// so pgid == pid).
fn signal_group(pid: i32, sig: libc::c_int) {
    // SAFETY: negative pid addresses the process group; no dereferences.
    unsafe {
        libc::kill(-pid, sig);
    }
}

pub(crate) fn member_pid(root: &Path, name: &str) -> Option<i32> {
    std::fs::read_to_string(pid_file(root, name))
        .ok()?
        .trim()
        .parse()
        .ok()
}

/// TERM the member's process group, wait up to 5s, KILL it, drop the pidfile.
pub(crate) fn stop_member(root: &Path, name: &str) {
    let Some(pid) = member_pid(root, name) else {
        let _ = std::fs::remove_file(pid_file(root, name));
        return;
    };
    if !alive(pid) {
        let _ = std::fs::remove_file(pid_file(root, name));
        return;
    }
    eprintln!("{} stopping {name} (pid {pid})", colors::faint("[assistant]"));
    signal_group(pid, libc::SIGTERM);
    for _ in 0..20 {
        if !alive(pid) {
            break;
        }
        std::thread::sleep(Duration::from_millis(250));
    }
    signal_group(pid, libc::SIGKILL);
    let _ = std::fs::remove_file(pid_file(root, name));
}

pub(crate) fn start_member(
    root: &Path,
    name: &str,
    prog: &str,
    args: &[&str],
    envs: &[(&str, &str)],
) -> Result<i32> {
    std::fs::create_dir_all(run_dir(root))
        .with_context(|| format!("creating {}", run_dir(root).display()))?;
    let log = OpenOptions::new()
        .create(true)
        .append(true)
        .open(log_file(root, name))
        .with_context(|| format!("opening log for {name}"))?;
    let mut cmd = Command::new(prog);
    cmd.args(args)
        .current_dir(root)
        // Own process group: immune to Ctrl-C/SIGHUP on this terminal, and
        // killable as a group via the pidfile (pgid == pid).
        .process_group(0)
        .stdin(Stdio::null())
        .stdout(Stdio::from(log.try_clone()?))
        .stderr(Stdio::from(log));
    for (k, v) in envs {
        cmd.env(k, v);
    }
    let child = cmd
        .spawn()
        .with_context(|| format!("spawning {name} ({prog})"))?;
    let pid = child.id() as i32;
    std::fs::write(pid_file(root, name), pid.to_string())
        .with_context(|| format!("writing pidfile for {name}"))?;
    Ok(pid)
}

pub(crate) fn tail_log(root: &Path, name: &str, n: usize) {
    let Ok(text) = std::fs::read_to_string(log_file(root, name)) else {
        return;
    };
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(n);
    eprintln!(
        "{} last {} lines of {}:",
        colors::danger("[assistant]"),
        n,
        log_file(root, name).display()
    );
    for l in &lines[start..] {
        eprintln!("  {l}");
    }
}

pub(crate) fn log(msg: &str) {
    eprintln!("{} {msg}", colors::faint("[assistant]"));
}

/// Free VRAM in MiB, if an NVIDIA GPU reports one.
pub(crate) fn gpu_vram_used_mib() -> Option<u64> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.used", "--format=csv,noheader,nounits"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    String::from_utf8(out.stdout)
        .ok()?
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

// ---------- GPU policy ----------

fn gpu_free_mib() -> Option<u64> {
    let out = Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    String::from_utf8(out.stdout)
        .ok()?
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

/// True when the GPU should stay visible to the server. llama.cpp grabs a
/// CUDA scratch buffer even at n_gpu_layers=0, so a crowded GPU fails
/// context creation — the auto policy hides the GPU below the threshold.
pub(crate) fn gpu_visible(policy: &str, min_free_mib: u64) -> bool {
    match policy {
        "0" => false,
        "1" => true,
        _ => gpu_free_mib().map(|f| f >= min_free_mib).unwrap_or(false),
    }
}

// ---------- preflight ----------

fn check_voice_assets(root: &Path, voice_models: &str) -> Result<()> {
    let v = root.join(voice_models);
    let mut missing: Vec<String> = Vec::new();
    if !v.join("vad/silero_vad.onnx").is_file() {
        missing.push("vad/silero_vad.onnx".into());
    }
    let has_asr = std::fs::read_dir(v.join("asr"))
        .map(|rd| {
            rd.flatten()
                .any(|e| e.path().join("encoder-int8.onnx").is_file())
        })
        .unwrap_or(false);
    if !has_asr {
        missing.push("asr/whisper-*-int8/".into());
    }
    for f in [
        "tts/default/vits-ljs.onnx",
        "tts/default/tokens.txt",
        "tts/default/lexicon.txt",
    ] {
        if !v.join(f).is_file() {
            missing.push(f.into());
        }
    }
    if !missing.is_empty() {
        bail!(
            "missing voice assets: {} (run: make voice-models)",
            missing.join(", ")
        );
    }
    Ok(())
}

/// Build the server release binary if missing (shared by `ciel assistant`
/// and `ciel start`).
pub(crate) fn ensure_server_built(root: &Path, no_build: bool, cpu_build: bool) -> Result<()> {
    let server = root.join("target/release/ciel-server");
    if server.exists() {
        return Ok(());
    }
    if no_build {
        bail!(
            "{} missing — run `make release` or drop --no-build",
            server.display()
        );
    }
    let mut cmd = Command::new("cargo");
    cmd.args(["build", "--release", "-p", "ciel-server"]);
    if !cpu_build {
        cmd.args(["--features", "ciel-core/cuda"]);
    }
    log("building ciel-server (release) — this can take a while...");
    let st = cmd
        .current_dir(root)
        .status()
        .context("spawning cargo (server build)")?;
    if !st.success() {
        bail!("cargo build failed for ciel-server");
    }
    Ok(())
}

/// Build whatever is missing (server release binary, voice debug binary,
/// avatar node_modules). Prints progress; inherits cargo/npm output so a
/// long first build stays visible.
fn ensure_built(root: &Path, no_build: bool, cpu_build: bool) -> Result<()> {
    ensure_server_built(root, no_build, cpu_build)?;
    let voice = root.join("target/debug/ciel-voice");

    if !voice.exists() {
        if no_build {
            bail!(
                "{} missing — run `make voice` or drop --no-build",
                voice.display()
            );
        }
        log("building ciel-voice (debug)...");
        let st = Command::new("cargo")
            .args(["build", "-p", "ciel-voice"])
            .current_dir(root)
            .status()
            .context("spawning cargo (voice build)")?;
        if !st.success() {
            bail!("cargo build failed for ciel-voice");
        }
    }

    let avatar = root.join("packages/ciel-avatar");
    if !avatar.join("node_modules").is_dir() {
        if no_build {
            bail!(
                "{} missing — run `make avatar-install` or drop --no-build",
                avatar.join("node_modules").display()
            );
        }
        log("installing avatar npm dependencies...");
        let mut cmd = Command::new("npm");
        if avatar.join("package-lock.json").is_file() {
            cmd.arg("ci");
        } else {
            cmd.args(["install"]);
        }
        let st = cmd
            .current_dir(&avatar)
            .status()
            .context("spawning npm install")?;
        if !st.success() {
            bail!("npm install failed in packages/ciel-avatar");
        }
    }
    Ok(())
}

// ---------- waits ----------

pub(crate) async fn wait_health(port: u16, timeout: Duration) -> bool {
    let client = crate::client::Client::new(&format!("http://127.0.0.1:{port}")).ok();
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if let Some(c) = &client {
            if c.health().await.is_ok() {
                return true;
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
    false
}

async fn wait_port(port: u16, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if std::net::TcpStream::connect_timeout(
            &std::net::SocketAddr::from(([127, 0, 0, 1], port)),
            Duration::from_millis(250),
        )
        .is_ok()
        {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(250)).await;
    }
    false
}

// ---------- actions ----------

/// `ciel assistant` — boot the whole stack.
pub async fn start(opts: &StartArgs) -> Result<()> {
    let root = repo_root()?;

    // 1) model: pinned via --model, else the picker (default fallback).
    //    Remote provider models (ciel.toml `[providers.*]`) join the list —
    //    fetched straight from the providers, since no server is up yet.
    let default = std::path::Path::new(DEFAULT_MODEL);
    let current: Option<&Path> = match &opts.model {
        Some(m) => Some(Path::new(m)),
        None => Some(default),
    };
    let mode = if opts.model.is_some() {
        picker::Mode::Explicit
    } else {
        picker::Mode::Auto
    };
    let remote = remote::fetch_all(&root).await;
    let choice = match &opts.model {
        // `--model provider/model-id` pins a remote model directly.
        Some(m) if m.contains('/') => picker::Choice::Remote(m.clone()),
        _ => picker::pick(&root.join("models"), current, None, &remote, mode)?,
    };

    // 2) builds + voice assets.
    ensure_built(&root, opts.no_build, opts.cpu_build)?;
    check_voice_assets(&root, &opts.voice_models)?;

    // 3) GPU policy (same rationale as the old script).
    let gpu_ok = gpu_visible(&opts.gpu, opts.gpu_min_free_mb);
    if !gpu_ok {
        log(&format!(
            "GPU hidden -> brain runs CPU-only (free VRAM below {} MiB or no NVIDIA GPU; override with --gpu 1)",
            opts.gpu_min_free_mb
        ));
    }

    // 4) server — the single brain for every channel.
    let server_bin = root.join("target/release/ciel-server");
    let port_s = opts.port.to_string();
    let mut args: Vec<String> = Vec::new();
    match choice {
        picker::Choice::Local(path) => {
            let model_str = path.display().to_string();
            log(&format!("model: {model_str}"));
            args.push("--model".to_string());
            args.push(model_str);
        }
        picker::Choice::Remote(id) => {
            // Keep the brain empty: without this the server would still
            // load `model` from ciel.toml and shadow the remote choice.
            args.push("--no-model".to_string());
            log(&format!(
                "model: remote {id} — the server starts without a local model"
            ));
            // Remember the choice: `ciel chat` prefers the configured model
            // when the server is not serving anything yet.
            let mut cfg = crate::config::Config::load().unwrap_or_default();
            crate::config::set(&mut cfg, "model", &id)?;
            cfg.save()?;
            log(&format!("preferred model set to {id} — `ciel chat` will use it"));
        }
    }
    args.push("--port".to_string());
    args.push(port_s);
    args.push("--voice-models".to_string());
    args.push(opts.voice_models.clone());
    args.push("--voice-session".to_string());
    args.push(opts.session.clone());
    let args: Vec<&str> = args.iter().map(String::as_str).collect();
    if member_pid(&root, "server").filter(|p| alive(*p)).is_none() {
        let envs: Vec<(&str, &str)> = if gpu_ok { vec![] } else { vec![("CUDA_VISIBLE_DEVICES", "")] };
        start_member(&root, "server", &server_bin.to_string_lossy(), &args, &envs)?;
        log(&format!(
            "waiting for the brain on http://127.0.0.1:{} (model load can take minutes)...",
            opts.port
        ));
        if !wait_health(opts.port, Duration::from_secs(360)).await {
            tail_log(&root, "server", 20);
            stop_member(&root, "server");
            bail!("server did not become healthy on :{}", opts.port);
        }
        log(&format!("server healthy on http://127.0.0.1:{}", opts.port));
    } else {
        log("server already running — leaving it as-is");
    }

    // 5) voice bridge — thin daemon: mic -> server /voice, server text ->
    // local TTS -> speaker. Needs no models of its own.
    let relay_url = format!("ws://127.0.0.1:{}/", opts.relay_port);
    if member_pid(&root, "voice").filter(|p| alive(*p)).is_none() {
        let voice_bin = root.join("target/debug/ciel-voice");
        let server_url = format!("http://127.0.0.1:{}", opts.port);
        start_member(
            &root,
            "voice",
            &voice_bin.to_string_lossy(),
            &[
                "bridge",
                "--server-url",
                &server_url,
                &format!("--avatar={relay_url}"),
            ],
            &[],
        )?;
        tokio::time::sleep(Duration::from_millis(1500)).await;
        let up = member_pid(&root, "voice")
            .map(alive)
            .unwrap_or(false);
        if !up {
            // Headless box (no mic/speaker): the bridge cannot run here, but
            // the brain, relay and page still serve remote clients. Warn.
            tail_log(&root, "voice", 5);
            stop_member(&root, "voice");
            log("WARN: no local bridge (no audio device?). Run 'ciel-voice bridge --server-url http://<this-host>:<port>' on a machine with a mic.");
        } else {
            log(&format!("voice bridge up (server /voice on :{})", opts.port));
        }
    } else {
        log("voice bridge already running");
    }

    // 6) avatar relay — param + transcript event hub.
    if Command::new("npm").arg("--version").output().is_err() {
        bail!("npm not found — install Node.js to run the avatar relay/page");
    }
    if member_pid(&root, "relay").filter(|p| alive(*p)).is_none() {
        let relay_port = opts.relay_port.to_string();
        start_member(
            &root,
            "relay",
            "npm",
            &["--prefix", "packages/ciel-avatar", "run", "server"],
            &[("PORT", relay_port.as_str())],
        )?;
        if !wait_port(opts.relay_port, Duration::from_secs(30)).await {
            tail_log(&root, "relay", 20);
            stop_member(&root, "relay");
            bail!("avatar relay did not open on :{}", opts.relay_port);
        }
        log(&format!("avatar relay up (ws://127.0.0.1:{})", opts.relay_port));
    } else {
        log("avatar relay already running");
    }

    // 7) avatar page — vite dev server; chat panel included.
    if member_pid(&root, "page").filter(|p| alive(*p)).is_none() {
        let page = opts.page_port.to_string();
        start_member(
            &root,
            "page",
            "npm",
            &[
                "--prefix",
                "packages/ciel-avatar",
                "run",
                "dev",
                "--",
                "--host",
                "127.0.0.1",
                "--port",
                &page,
                "--strictPort",
            ],
            &[],
        )?;
        if !wait_port(opts.page_port, Duration::from_secs(60)).await {
            tail_log(&root, "page", 20);
            stop_member(&root, "page");
            bail!("avatar page did not open on :{}", opts.page_port);
        }
        log(&format!(
            "avatar page up at http://localhost:{}/",
            opts.page_port
        ));
    } else {
        log("avatar page already running");
    }

    // 8) summary.
    let gpu_note = if gpu_ok { "visible" } else { "hidden" };
    println!();
    println!("{}", colors::strong("[assistant] stack is up:"));
    println!(
        "  {}  http://127.0.0.1:{}          (brain, shared session \"{}\", GPU {})",
        colors::strong("server  "), opts.port, opts.session, gpu_note
    );
    println!(
        "  {}  (bridge daemon: mic -> server /voice, wake word \"ciel\")",
        colors::strong("voice   ")
    );
    println!(
        "  {}  ws://127.0.0.1:{}",
        colors::strong("relay   "), opts.relay_port
    );
    println!(
        "  {}  http://localhost:{}/    (avatar + chat panel)",
        colors::strong("page    "), opts.page_port
    );
    println!();
    println!(
        "  {} {}",
        colors::faint("logs:  "),
        colors::faint(&run_dir(&root).join("*.log").display().to_string())
    );
    println!(
        "  {} {}",
        colors::faint("stop:  "),
        colors::text("ciel assistant stop")
    );
    println!(
        "  {} {}",
        colors::faint("status:"),
        colors::text("ciel assistant status")
    );
    Ok(())
}

/// `ciel assistant status` — running/stopped per member.
pub fn status() -> Result<()> {
    let root = repo_root()?;
    let mut any = false;
    for name in MEMBERS {
        match member_pid(&root, name) {
            Some(pid) if alive(pid) => {
                println!(
                    "  {} {} (pid {})",
                    colors::strong(&format!("{name:<7}")),
                    colors::success("running"),
                    pid
                );
                any = true;
            }
            _ => println!(
                "  {} {}",
                colors::strong(&format!("{name:<7}")),
                colors::muted("stopped")
            ),
        }
    }
    if !any {
        println!(
            "\n{}",
            colors::faint("start with: ciel assistant   (or make assistant)")
        );
    }
    Ok(())
}

/// `ciel assistant stop` — page, relay, voice first, then the brain.
pub fn stop() -> Result<()> {
    let root = repo_root()?;
    if !run_dir(&root).is_dir() {
        println!("{}", colors::muted("nothing to stop"));
        return Ok(());
    }
    for name in ["page", "relay", "voice", "server"] {
        stop_member(&root, name);
    }
    println!("{}", colors::success("stack stopped"));
    Ok(())
}
