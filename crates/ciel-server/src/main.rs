//! ciel-server — OpenAI-compatible HTTP server for local GGUF models.

use std::path::PathBuf;
use std::sync::Arc;

use axum::routing::{get, post};
use ciel_core::engine::{Engine, ModelConfig};
use clap::Parser;

mod api;
mod openai;

use api::{ApiState, SharedState};

#[derive(Parser, Debug)]
#[command(name = "ciel-server", version, about = "Ciel — OpenAI-compatible local model server (llama.cpp)")]
struct Args {
    /// Path to a GGUF model file
    #[arg(long)]
    model: PathBuf,

    /// Bind address
    #[arg(long, default_value = "127.0.0.1")]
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
    let cfg = ModelConfig {
        path: args.model.clone(),
        n_ctx: args.ctx_size,
        n_gpu_layers: args.n_gpu_layers,
        n_threads: args.threads,
        use_mlock: args.mlock,
    };

    println!("[ciel] loading model {} ...", args.model.display());
    let status = engine.load(cfg).await?;
    println!(
        "[ciel] model '{}' loaded (ctx={})",
        status.model_name.as_deref().unwrap_or("?"),
        status.n_ctx
    );

    let state: SharedState = Arc::new(ApiState { engine });

    let app = axum::Router::new()
        .route("/health", get(api::health))
        .route("/v1/models", get(api::list_models))
        .route("/v1/chat/completions", post(api::chat_completions))
        .route("/v1/completions", post(api::legacy_completions))
        .layer(tower_http::cors::CorsLayer::permissive())
        .with_state(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await?;
    println!("[ciel] OpenAI-compatible API ready at http://{addr}/v1");
    println!("[ciel] try: curl http://{addr}/v1/chat/completions -H 'Content-Type: application/json' -d '{{\"messages\":[{{\"role\":\"user\",\"content\":\"Hello\"}}]}}'");

    axum::serve(listener, app).await?;
    Ok(())
}
