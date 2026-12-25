//! ciel-server — OpenAI-compatible HTTP server for local GGUF models.

use std::path::{Path, PathBuf};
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

    /// Path to a multimodal vision projector GGUF (`mmproj*.gguf`) for the
    /// startup model. Optional: when omitted, the model's directory is
    /// checked for an unambiguous matching `mmproj*.gguf`.
    #[arg(long)]
    mmproj: Option<PathBuf>,

    /// Start with no local model at all — overrides `model` in ciel.toml.
    /// The app's remote-model flow uses this so the brain stays empty
    /// while a provider serves chat.
    #[arg(long)]
    no_model: bool,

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

    /// Unsloth MoE strategy (llama.cpp --n-cpu-moe): routed expert FFNs go
    /// to CPU, attention + shared weights stay on GPU. Forces full layer
    /// offload. Default: server.cpu_moe in ciel.toml, else off.
    #[arg(long)]
    cpu_moe: bool,

    /// Disable CPU MoE offload even when ciel.toml enables it.
    #[arg(long)]
    no_cpu_moe: bool,

    /// Force flash attention on (llama.cpp --flash-attn on; what Unsloth
    /// Studio runs with). Default: server.flash_attn in ciel.toml, else off.
    #[arg(long)]
    flash_attn: bool,

    /// Disable flash attention even when ciel.toml enables it.
    #[arg(long)]
    no_flash_attn: bool,

    /// CPU threads for inference (default: llama.cpp choice)
    #[arg(long)]
    threads: Option<i32>,

    /// Lock the model in RAM (server.mlock in ciel.toml also works)
    #[arg(long)]
    mlock: bool,

    /// Quantize the KV cache to q8_0 (llama-server's `--cache-type-k/v
    /// q8_0`): ~2x cheaper KV memory, negligible quality loss.
    /// Default: server.kv_cache_q8 in ciel.toml, else false.
    #[arg(long = "kv-cache-q8")]
    kv_cache_q8: bool,

    /// MoE expert cache (llama-server's `--moe-cache-mib`): a size in MiB
    /// for the device cache of experts kept in host memory, 0 = disabled,
    /// or `"auto"` to size it from the VRAM free at load time (what
    /// Unsloth Studio runs with).
    /// Default: server.moe_cache_mib in ciel.toml, else 0.
    #[arg(long = "moe-cache-mib", value_name = "N|auto")]
    moe_cache_mib: Option<String>,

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

    /// Directory where conversation sessions persist across restarts, one
    /// JSON file per session id. Default: server.sessions_dir in ciel.toml,
    /// else ~/.local/share/ciel/sessions.
    #[arg(long)]
    sessions_dir: Option<PathBuf>,

    /// Keep sessions in memory only — nothing is written to disk and
    /// restarts start fresh (overrides sessions_dir).
    #[arg(long)]
    no_session_store: bool,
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
    // Optional search provider override for the agent's web_search tool:
    // without it, DuckDuckGo scraping (no API key) is used.
    if let Some(endpoint) = file
        .web_search
        .endpoint
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        println!("[ciel] web_search provider: {endpoint}");
        ciel_server::agent::set_web_search_provider(ciel_server::agent::WebSearchProvider {
            endpoint: endpoint.to_string(),
            api_key: file.web_search.api_key.clone(),
        });
    }
    let model = if args.no_model {
        None
    } else {
        args.model.clone().or_else(|| fs.model.clone())
    };
    let mmproj = if args.no_model {
        None
    } else {
        startup_mmproj(
            args.mmproj.clone(),
            args.model.as_deref(),
            fs.model.as_deref(),
            fs.mmproj.clone(),
        )
    };
    let host = args
        .host
        .or_else(|| fs.host.clone())
        .unwrap_or_else(|| "0.0.0.0".to_string());
    let port = args.port.or(fs.port).unwrap_or(8080);
    let ctx_size = args.ctx_size.or(fs.ctx_size).unwrap_or(2048);
    let n_gpu_layers = args.n_gpu_layers.or(fs.n_gpu_layers).unwrap_or(0);
    let cpu_moe = if args.no_cpu_moe {
        false
    } else {
        args.cpu_moe || fs.cpu_moe.unwrap_or(false)
    };
    let flash_attn = if args.no_flash_attn {
        false
    } else {
        args.flash_attn || fs.flash_attn.unwrap_or(false)
    };
    let threads = args.threads.or(fs.threads);
    let mlock = args.mlock || fs.mlock.unwrap_or(false);
    let kv_cache_q8 = args.kv_cache_q8 || fs.kv_cache_q8.unwrap_or(false);
    let moe_cache = match args.moe_cache_mib.as_deref() {
        None => None,
        Some(s) => match ciel_voice::file_config::MoeCacheMib::parse(s) {
            Some(m) => Some(m),
            None => {
                eprintln!("[ciel] invalid --moe-cache-mib {s:?}: expected a size in MiB or \"auto\"");
                std::process::exit(2);
            }
        },
    }
    .or_else(|| fs.moe_cache_mib.clone())
    .unwrap_or(ciel_voice::file_config::MoeCacheMib::Size(0));
    let moe_cache_auto = moe_cache.is_auto();
    let moe_cache_mib = moe_cache.size_mib();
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
    // Session persistence: --no-session-store (or an empty
    // server.sessions_dir in ciel.toml) keeps sessions in memory only;
    // otherwise every session is one JSON file that survives restarts.
    let sessions_dir = if args.no_session_store {
        None
    } else {
        let dir = args
            .sessions_dir
            .or_else(|| fs.sessions_dir.clone())
            .unwrap_or_else(|| {
                let home = std::env::var("HOME").unwrap_or_else(|_| ".".into());
                PathBuf::from(home).join(".local/share/ciel/sessions")
            });
        if dir.as_os_str().is_empty() { None } else { Some(dir) }
    };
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
            mmproj,
            n_ctx: ctx_size,
            n_gpu_layers,
            cpu_moe,
            flash_attn,
            n_threads: threads,
            use_mlock: mlock,
            kv_q8: kv_cache_q8,
            moe_cache_mib,
            moe_cache_auto,
        };
        if kv_cache_q8 {
            println!("[ciel] kv cache: q8_0");
        }
        if moe_cache_auto {
            println!("[ciel] moe cache: auto (sized from the free VRAM at load, like Unsloth Studio)");
        } else if moe_cache_mib > 0 {
            println!("[ciel] moe cache: {moe_cache_mib} MiB");
        }
        if cfg.cpu_moe {
            println!("[ciel] cpu_moe (Unsloth strategy): expert FFNs -> CPU, everything else -> GPU (all layers offloaded)");
        }
        if cfg.flash_attn {
            println!("[ciel] flash_attn: on");
        }
        println!("[ciel] loading model {} ...", cfg.path.display());
        let status = engine.load(cfg).await?;
        println!(
            "[ciel] model '{}' loaded (ctx={}, vision={})",
            status.model_name.as_deref().unwrap_or("?"),
            status.n_ctx,
            if status.vision { "on" } else { "off" }
        );
    } else {
        println!("[ciel] no startup model — load one with POST /api/load or the app's Model hub");
    }

    let mut state = ApiState::new(engine, models_dir);
    // Conversation sessions persist to disk (one JSON file per session id)
    // so `ciel chat --session <id>` resumes after a restart. Fall back to
    // memory-only when the directory cannot be prepared — a broken data
    // dir must never keep the server from starting.
    let memory_dir = sessions_dir
        .as_ref()
        .and_then(|d| {
            let parent = d.parent().filter(|p| !p.as_os_str().is_empty());
            parent.map(|p| p.to_path_buf())
        });
    match &sessions_dir {
        Some(dir) => match ciel_server::sessions::SessionStore::persisted(dir.clone()) {
            Ok(store) => {
                println!("[ciel] sessions persist in {}", dir.display());
                state.sessions = store;
            }
            Err(e) => eprintln!(
                "[ciel] warning: sessions stay in memory only ({} not writable: {e})",
                dir.display()
            ),
        },
        None => println!("[ciel] sessions: memory only (--no-session-store)"),
    }
    // Cross-session memory (facts/preferences injected into every session)
    // lives next to the session files: ~/.local/share/ciel/memory.json by
    // default. It follows the same persistence switch as sessions.
    match &memory_dir {
        Some(dir) => match ciel_server::memory::MemoryStore::persisted(dir) {
            Ok(store) => {
                println!("[ciel] memory persists in {}", dir.join("memory.json").display());
                state.memory = store;
            }
            Err(e) => eprintln!("[ciel] warning: memory stays in-memory only ({e})"),
        },
        None => println!("[ciel] memory: in-memory only"),
    }
    // Runtime settings reused by POST /api/load for models fetched later.
    state.n_ctx = ctx_size;
    state.n_gpu_layers = n_gpu_layers;
    state.cpu_moe = cpu_moe;
    state.flash_attn = flash_attn;
    state.n_threads = threads;
    state.use_mlock = mlock;
    state.kv_q8 = kv_cache_q8;
    state.moe_cache_mib = moe_cache_mib;
    state.moe_cache_auto = moe_cache_auto;
    // Remote OpenAI-compatible providers (ciel.toml `[providers.*]`): chat
    // requests whose model resolves to one are forwarded there instead of
    // running on the local engine.
    state.providers =
        ciel_server::providers::Providers::new(&file.provider, &file.providers);
    if !state.providers.is_empty() {
        println!(
            "[ciel] remote providers: {}",
            state.providers.names().join(", ")
        );
    }
    for (provider, var) in state.providers.missing_keys() {
        eprintln!(
            "[ciel] warning: provider '{provider}' reads its API key from {var}, \
             which is not set — remote requests will fail until it is exported"
        );
    }
    // Avatar relay (ciel.toml `[voice] avatar`, same key the voice daemon
    // reads): the agent loop pushes activity cues through this bridge so the
    // avatar face watches agent work from any channel — CLI, page or voice.
    // The bridge thread outlives this scope: it exits once every sender is
    // dropped, and the state below holds one for the process lifetime.
    if let Some(url) = file.voice.avatar_url() {
        let bridge = ciel_voice::avatar::spawn(url.clone(), true);
        state.avatar_tx = Some(bridge.sender());
        drop(bridge);
        println!("[ciel] avatar relay: {url} (agent activity)");
    }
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

/// Projector for the startup load. An explicit `--mmproj` always wins.
/// Otherwise the config's projector pairs with the config's model — when
/// `--model` overrides it with a different file, the config's mmproj is
/// dropped and the engine auto-detects one beside the chosen model
/// (otherwise picking a small model would try to load the big model's
/// projector).
fn startup_mmproj(
    cli_mmproj: Option<PathBuf>,
    cli_model: Option<&Path>,
    cfg_model: Option<&Path>,
    cfg_mmproj: Option<PathBuf>,
) -> Option<PathBuf> {
    if let Some(m) = cli_mmproj {
        return Some(m);
    }
    match cli_model {
        // `--model` pins a model: keep the config's projector only when it
        // pairs with the same model (equal paths).
        Some(m) if cfg_model == Some(m) => cfg_mmproj,
        Some(_) => None,
        None => cfg_mmproj,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_mmproj_pairs_config_projector_only_with_its_own_model() {
        let p = |s: &str| Some(PathBuf::from(s));
        // Explicit CLI flag always wins.
        assert_eq!(
            startup_mmproj(p("/x/mmproj.gguf"), None, None, p("/cfg/mmproj.gguf")),
            p("/x/mmproj.gguf")
        );
        // No CLI model: the config pair stands.
        assert_eq!(
            startup_mmproj(
                None,
                None,
                Some(Path::new("/cfg/model.gguf")),
                p("/cfg/mmproj.gguf")
            ),
            p("/cfg/mmproj.gguf")
        );
        // CLI model equal to the config's: keep the config's projector.
        assert_eq!(
            startup_mmproj(
                None,
                Some(Path::new("/cfg/model.gguf")),
                Some(Path::new("/cfg/model.gguf")),
                p("/cfg/mmproj.gguf")
            ),
            p("/cfg/mmproj.gguf")
        );
        // CLI model differs (the picker's choice): the config's projector is
        // dropped — the engine auto-detects beside the chosen file.
        assert_eq!(
            startup_mmproj(
                None,
                Some(Path::new("/models/SmolLM2.gguf")),
                Some(Path::new("/cfg/model.gguf")),
                p("/cfg/mmproj.gguf")
            ),
            None
        );
    }
}
