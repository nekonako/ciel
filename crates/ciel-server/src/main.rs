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
    /// Path to a GGUF model file to load at startup.
    ///
    /// Optional: the server also starts empty and models can be loaded
    /// later at runtime via `POST /api/load` (or the app's Model hub).
    #[arg(long)]
    model: Option<PathBuf>,

    /// Bind address (0.0.0.0 listens on all interfaces, e.g. for LAN/Tailscale access)
    #[arg(long, default_value = "0.0.0.0")]
    host: String,

    /// Bind port
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// Context window size (tokens)
    #[arg(long, default_value_t = 2048)]
    ctx_size: u32,

    /// Layers to offload to GPU (0 = CPU only)
    #[arg(long, default_value_t = 0)]
    n_gpu_layers: u32,

    /// CPU threads for inference (default: llama.cpp choice)
    #[arg(long)]
    threads: Option<i32>,

    /// Lock the model in RAM
    #[arg(long, default_value_t = false)]
    mlock: bool,

    /// Directory that /api/download writes fetched models into
    #[arg(long, default_value = "models")]
    models_dir: PathBuf,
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

    let engine = Engine::spawn()?;

    // Startup model is optional — an empty server can still serve /health,
    // list downloads and load models later through POST /api/load.
    if let Some(path) = args.model.clone() {
        let cfg = ModelConfig {
            path,
            n_ctx: args.ctx_size,
            n_gpu_layers: args.n_gpu_layers,
            n_threads: args.threads,
            use_mlock: args.mlock,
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

    let mut state = ApiState::new(engine, args.models_dir);
    // Runtime settings reused by POST /api/load for models fetched later.
    state.n_ctx = args.ctx_size;
    state.n_gpu_layers = args.n_gpu_layers;
    state.n_threads = args.threads;
    state.use_mlock = args.mlock;
    let state: SharedState = Arc::new(state);
    let app = api::router(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("[ciel] OpenAI-compatible API ready at http://{addr}/v1");
    println!("[ciel] see README.md for curl examples");

    axum::serve(listener, app)
        .with_graceful_shutdown(async {
            tokio::signal::ctrl_c().await.ok();
            println!("[ciel] shutdown signal received");
        })
        .await?;

    Ok(())
}
