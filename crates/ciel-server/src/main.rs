//! ciel-server — OpenAI-compatible HTTP server for local GGUF models.

use std::path::PathBuf;
use std::sync::Arc;

use ciel_core::engine::{Engine, ModelConfig};
use ciel_server::api::{self, ApiState, SharedState};
use clap::Parser;

#[derive(Parser, Debug)]
#[command(
    name = "ciel-server",
    version,
    about = "Ciel — OpenAI-compatible local model server (llama.cpp)"
)]
struct Args {
    /// Path to the config file (default: ./ciel.toml, then
    /// ~/.config/ciel/config.toml). Flags override file values.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Path to a GGUF model file to load at startup.
    ///
    /// Optional: the server also starts empty and models can be loaded
    /// later at runtime via `POST /api/load` (or the app's Model hub).
    #[arg(long)]
    model: Option<PathBuf>,

    /// Bind address (0.0.0.0 listens on all interfaces, e.g. for LAN/Tailscale access).
    /// Default: server.host in ciel.toml, else "0.0.0.0".
    #[arg(long)]
    host: Option<String>,

    /// Bind port. Default: server.port in ciel.toml, else 8080.
    #[arg(long)]
    port: Option<u16>,

    /// Context window size (tokens). Default: server.ctx_size, else 2048.
    #[arg(long)]
    ctx_size: Option<u32>,

    /// Layers to offload to GPU (0 = CPU only). Default: server.n_gpu_layers, else 0.
    #[arg(long)]
    n_gpu_layers: Option<u32>,

    /// CPU threads for inference (default: llama.cpp choice)
    #[arg(long)]
    threads: Option<i32>,

    /// Lock the model in RAM (server.mlock in ciel.toml also works)
    #[arg(long)]
    mlock: bool,

    /// Force CPU-only: hide the CUDA backend entirely. Unlike
    /// --n-gpu-layers 0 (which still initialises CUDA and reserves VRAM
    /// for backend buffers), this makes llama.cpp see no GPU at all —
    /// the fix for "failed to create context" on a nearly-full GPU.
    /// Default: server.no_gpu in ciel.toml, else false.
    #[arg(long)]
    no_gpu: bool,

    /// Directory that /api/download writes fetched models into.
    /// Default: server.models_dir in ciel.toml, else "models".
    #[arg(long)]
    models_dir: Option<PathBuf>,

    /// Directory with voice perception models (vad/, asr/, kws/) used by the
    /// /voice bridge endpoint. The daemon (`ciel-voice bridge`) streams raw
    /// mic PCM here; whisper/VAD/wake-word all run server-side.
    /// Default: server.voice_models in ciel.toml, else "models/voice".
    #[arg(long)]
    voice_models: Option<PathBuf>,

    /// Wake word(s) for the /voice endpoint, repeatable. Empty via
    /// --no-voice-wake = every utterance is transcribed (no wake gating).
    /// Default: server.voice_wake in ciel.toml, else ["ciel"].
    #[arg(long = "voice-wake", value_name = "WORD")]
    voice_wake: Vec<String>,

    /// Disable wake-word gating on /voice: transcribe every utterance.
    #[arg(long)]
    no_voice_wake: bool,

    /// Wake-word (KWS) sensitivity for /voice (0..1). Lower = more
    /// sensitive: 0.02 for quiet mics, 0.15+ against background noise.
    /// Default: server.kws_threshold in ciel.toml, else 0.05.
    #[arg(long, value_name = "T")]
    kws_threshold: Option<f32>,

    /// ASR language hint for /voice (e.g. en, id; default auto-detect).
    #[arg(long, value_name = "LANG")]
    voice_lang: Option<String>,

    /// Session id for /voice conversations — shared with the CLI and page
    /// when the same id is used there.
    /// Default: server.voice_session in ciel.toml, else "ciel".
    #[arg(long)]
    voice_session: Option<String>,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,ciel=debug".into()),
        )
        .init();

    let args = Args::parse();

    // One config file for the whole setup; flags win over it, file over defaults.
    let file = ciel_voice::file_config::load(args.config.as_deref());
    let fs = &file.server;
    let model = args.model.or_else(|| fs.model.clone());
    let host = args
        .host
        .or_else(|| fs.host.clone())
        .unwrap_or_else(|| "0.0.0.0".to_string());
    let port = args.port.or(fs.port).unwrap_or(8080);
    let ctx_size = args.ctx_size.or(fs.ctx_size).unwrap_or(2048);
    let n_gpu_layers = args.n_gpu_layers.or(fs.n_gpu_layers).unwrap_or(0);
    let threads = args.threads.or(fs.threads);
    let mlock = args.mlock || fs.mlock.unwrap_or(false);
    let models_dir = args
        .models_dir
        .or_else(|| fs.models_dir.clone())
        .unwrap_or_else(|| "models".into());
    let voice_models = args
        .voice_models
        .or_else(|| fs.voice_models.clone())
        .unwrap_or_else(|| "models/voice".into());
    let no_voice_wake = args.no_voice_wake || fs.no_voice_wake.unwrap_or(false);
    let voice_wake = if args.voice_wake.is_empty() && !fs.voice_wake.is_empty() {
        fs.voice_wake.clone()
    } else {
        args.voice_wake.clone()
    };
    let voice_wake = if voice_wake.is_empty() {
        vec!["ciel".to_string()]
    } else {
        voice_wake
    };
    let voice_lang = args.voice_lang.or_else(|| fs.voice_lang.clone());
    let voice_session = args
        .voice_session
        .or_else(|| fs.voice_session.clone())
        .unwrap_or_else(|| "ciel".to_string());

    // --no-gpu / server.no_gpu: hide CUDA before the engine (and its
    // backend init) starts, so llama.cpp cannot touch the GPU at all.
    let no_gpu = args.no_gpu || fs.no_gpu.unwrap_or(false);
    if no_gpu {
        // SAFETY: no other threads exist yet; engine threads spawn below.
        unsafe {
            std::env::set_var("CUDA_VISIBLE_DEVICES", "");
        }
        println!("[ciel] --no-gpu: CUDA hidden, inference is CPU-only");
    }
    let engine = Engine::spawn()?;

    // Startup model is optional — an empty server can still serve /health,
    // list downloads and load models later through POST /api/load.
    if let Some(path) = model {
        let cfg = ModelConfig {
            path,
            n_ctx: ctx_size,
            n_gpu_layers,
            n_threads: threads,
            use_mlock: mlock,
        };
        println!("[ciel] loading model {} ...", cfg.path.display());
        let status = engine.load(cfg).await?;
        println!(
            "[ciel] model '{}' loaded (ctx={})",
            status.model_name.as_deref().unwrap_or("?"),
            status.n_ctx
        );
    } else {
        println!("[ciel] no startup model — load one with POST /api/load or the app's Model hub");
    }

    let mut state = ApiState::new(engine, models_dir);
    // Runtime settings reused by POST /api/load for models fetched later.
    state.n_ctx = ctx_size;
    state.n_gpu_layers = n_gpu_layers;
    state.n_threads = threads;
    state.use_mlock = mlock;
    let state: SharedState = Arc::new(state);
    let kws_threshold = args.kws_threshold.or(fs.kws_threshold);
    let voice_settings = ciel_server::voice::VoiceSettings {
        models_dir: voice_models,
        wake_words: if no_voice_wake {
            Vec::new()
        } else {
            voice_wake.clone()
        },
        kws_threshold,
        language: voice_lang,
        session: voice_session,
        ..Default::default()
    };
    let addr = format!("{host}:{port}");
    let app =
        api::router(state.clone()).merge(ciel_server::voice::voice_router(state, voice_settings));

    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("[ciel] OpenAI-compatible API ready at http://{addr}/v1");
    println!(
        "[ciel] voice bridge: ws://{addr}/voice (wake: {})",
        if no_voice_wake {
            "disabled — every utterance transcribed".to_string()
        } else {
            voice_wake.join(", ")
        }
    );
    println!("[ciel] see README.md for curl examples");

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            tokio::signal::ctrl_c().await.ok();
            println!("[ciel] shutdown signal received");
        })
        .await?;

    Ok(())
}
