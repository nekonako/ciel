//! The inference engine: an actor thread that owns the llama.cpp model.
//!
//! Why an actor?
//! * `LlamaContext<'a>` borrows `LlamaModel`, so they cannot live side by
//!   side in one `Send`-able struct without `unsafe`.
//! * Only one thread may touch the model/context at a time anyway (llama.cpp
//!   contexts are not thread-safe), so a dedicated thread + channels is both
//!   the simplest and the correct design.
//!
//! Each generation creates a fresh `LlamaContext` from the model. That is
//! stateless per request (which is exactly what an OpenAI-compatible API
//! wants) at the cost of re-allocating the KV cache per request. Keeping a
//! long-lived context (and KV reuse across turns) is a planned optimization.

use std::path::PathBuf;
use std::sync::mpsc as std_mpsc;
use std::thread::JoinHandle;
use std::time::Instant;

use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use tokio::sync::{mpsc, oneshot};

use crate::error::{CielError, Result};
use crate::template;
use crate::types::{ChatMessage, FinishReason, GenEvent, GenerationParams, GenerationStats};

/// Configuration for loading a model into the engine.
#[derive(Debug, Clone, Default)]
pub struct ModelConfig {
    /// Path to a GGUF model file.
    pub path: PathBuf,
    /// Context window size (tokens).
    pub n_ctx: u32,
    /// Layers to offload to GPU (`0` = CPU only).
    pub n_gpu_layers: u32,
    /// CPU threads for inference (`None` = llama.cpp default).
    pub n_threads: Option<i32>,
    /// Lock model in RAM (prevents swapping; needs enough free RAM).
    pub use_mlock: bool,
}

impl ModelConfig {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into(), ..Default::default() }
    }
}

/// Snapshot of the engine state, for `/v1/models` and the future UI.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngineStatus {
    pub loaded: bool,
    pub model_name: Option<String>,
    pub n_ctx: u32,
}

enum Command {
    Load {
        cfg: ModelConfig,
        reply: oneshot::Sender<Result<EngineStatus>>,
    },
    Unload {
        reply: oneshot::Sender<()>,
    },
    Status {
        reply: oneshot::Sender<EngineStatus>,
    },
    Generate {
        messages: Vec<ChatMessage>,
        params: GenerationParams,
        tx: mpsc::Sender<GenEvent>,
    },
    Shutdown,
}

/// Handle to the engine thread. Cheap to clone/share behind an `Arc`.
pub struct Engine {
    cmd_tx: std_mpsc::Sender<Command>,
    join: Option<JoinHandle<()>>,
}

impl Engine {
    /// Spawn the engine thread (llama.cpp backend is initialized there).
    pub fn spawn() -> Result<Self> {
        let (tx, rx) = std_mpsc::channel();
        let join = std::thread::Builder::new()
            .name("ciel-engine".into())
            .stack_size(16 * 1024 * 1024)
            .spawn(move || engine_main(rx))
            .map_err(CielError::Io)?;
        Ok(Self { cmd_tx: tx, join: Some(join) })
    }

    /// Load (or reload) a model. Blocks the caller until the model is ready.
    pub async fn load(&self, cfg: ModelConfig) -> Result<EngineStatus> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send(Command::Load { cfg, reply: reply_tx })?;
        reply_rx.await.map_err(|_| CielError::EngineGone)?
    }

    /// Unload the current model, freeing its memory.
    pub async fn unload(&self) -> Result<()> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send(Command::Unload { reply: reply_tx })?;
        reply_rx.await.map_err(|_| CielError::EngineGone)?;
        Ok(())
    }

    /// Current engine status.
    pub async fn status(&self) -> Result<EngineStatus> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send(Command::Status { reply: reply_tx })?;
        reply_rx.await.map_err(|_| CielError::EngineGone)
    }

    /// Start a generation. Returns a receiver of streamed [`GenEvent`]s.
    ///
    /// If the receiver is dropped (e.g. the HTTP client disconnected), the
    /// engine notices the failed send and aborts generation.
    pub fn generate(
        &self,
        messages: Vec<ChatMessage>,
        params: GenerationParams,
    ) -> Result<mpsc::Receiver<GenEvent>> {
        let (tx, rx) = mpsc::channel(64);
        self.send(Command::Generate { messages, params, tx })?;
        Ok(rx)
    }

    /// Ask the engine to stop and wait for the thread to exit.
    pub fn shutdown(&mut self) {
        let _ = self.cmd_tx.send(Command::Shutdown);
        if let Some(handle) = self.join.take() {
            let _ = handle.join();
        }
    }

    fn send(&self, cmd: Command) -> Result<()> {
        self.cmd_tx.send(cmd).map_err(|_| CielError::EngineGone)
    }
}

fn engine_main(rx: std_mpsc::Receiver<Command>) {
    let mut backend: Option<LlamaBackend> = match LlamaBackend::init() {
        Ok(b) => Some(b),
        Err(e) => {
            tracing::error!("llama.cpp backend init failed: {e}");
            None
        }
    };
    let mut model: Option<LlamaModel> = None;
    let mut cfg: Option<ModelConfig> = None;
    let mut status = EngineStatus::default();

    while let Ok(cmd) = rx.recv() {
        match cmd {
            Command::Shutdown => break,

            Command::Status { reply } => {
                let _ = reply.send(status.clone());
            }

            Command::Unload { reply } => {
                model = None;
                cfg = None;
                status = EngineStatus::default();
                tracing::info!("model unloaded");
                let _ = reply.send(());
            }

            Command::Load { cfg: new_cfg, reply } => {
                // Drop the previous model before loading a new one.
                model = None;
                status = EngineStatus::default();

                let result = (|| -> Result<EngineStatus> {
                    let backend = backend.as_mut().ok_or(CielError::Backend)?;
                    tracing::info!(path = %new_cfg.path.display(), n_ctx = new_cfg.n_ctx, n_gpu_layers = new_cfg.n_gpu_layers, "loading model");

                    let mparams = LlamaModelParams::default()
                        .with_n_gpu_layers(new_cfg.n_gpu_layers)
                        .with_use_mlock(new_cfg.use_mlock);

                    let m = LlamaModel::load_from_file(backend, &new_cfg.path, &mparams)
                        .map_err(|e| CielError::Llama(e.to_string()))?;

                    let name = new_cfg
                        .path
                        .file_stem()
                        .map(|s| s.to_string_lossy().to_string());
                    let new_status = EngineStatus {
                        loaded: true,
                        model_name: name,
                        n_ctx: new_cfg.n_ctx,
                    };
                    model = Some(m);
                    cfg = Some(new_cfg);
                    status = new_status.clone();
                    tracing::info!(?new_status, "model loaded");
                    Ok(new_status)
                })();

                let _ = reply.send(result);
            }

            Command::Generate { messages, params, tx } => {
                let tx_for_error = tx.clone();
                if let Err(e) = run_generation(backend.as_mut(), model.as_ref(), cfg.as_ref(), messages, params, tx) {
                    tracing::error!(%e, "generation failed");
                    let _ = tx_for_error.blocking_send(GenEvent::Error { message: e.to_string() });
                }
            }
        }
    }

    // Drop order matters: model/context before the backend.
    drop(model);
    drop(backend);
    tracing::info!("engine thread exiting");
}

fn run_generation(
    backend: Option<&mut LlamaBackend>,
    model: Option<&LlamaModel>,
    cfg: Option<&ModelConfig>,
    messages: Vec<ChatMessage>,
    params: GenerationParams,
    tx: mpsc::Sender<GenEvent>,
) -> Result<()> {
    let backend = backend.ok_or(CielError::Backend)?;
    let model = model.ok_or(CielError::ModelNotLoaded)?;

    let n_ctx = cfg.map(|c| c.n_ctx).filter(|&n| n > 0).unwrap_or(2048) as i32;
    let n_batch = 512u32;

    // ---- build prompt ----------------------------------------------------
    let prompt = build_prompt(model, &messages, params.use_template);
    let mut tokens = model.vocab().tokenize(prompt.as_bytes(), true, true);
    if tokens.is_empty() {
        return Err(CielError::Llama("prompt tokenized to zero tokens".into()));
    }
    let prompt_token_count = tokens.len();

    // Keep prompt + at least one generated token inside the context window.
    let max_prompt = (n_ctx - 1).max(1) as usize;
    if tokens.len() > max_prompt {
        let excess = tokens.len() - max_prompt;
        tracing::warn!(excess, "prompt too long for context window, truncating from the left");
        tokens = tokens.split_off(excess);
    }

    // ---- context ---------------------------------------------------------
    let mut ctx_params = LlamaContextParams::default()
        .with_n_ctx(std::num::NonZeroU32::new(n_ctx as u32))
        .with_n_batch(n_batch);
    if let Some(t) = cfg.and_then(|c| c.n_threads) {
        ctx_params = ctx_params.with_n_threads(t);
    }
    let mut ctx = model
        .new_context(backend, ctx_params)
        .map_err(|e| CielError::Llama(format!("failed to create context: {e}")))?;
    ctx.clear_kv_cache();

    // ---- sampler ---------------------------------------------------------
    let mut sampler = if params.temperature <= 0.0 {
        LlamaSampler::greedy()
    } else {
        let mut chain = vec![LlamaSampler::temp(params.temperature)];
        if params.top_k > 0 {
            chain.push(LlamaSampler::top_k(params.top_k));
        }
        if params.top_p < 1.0 {
            chain.push(LlamaSampler::top_p(params.top_p, 0));
        }
        chain.push(LlamaSampler::dist(params.seed));
        LlamaSampler::chain_simple(chain)
    };

    // ---- prefill: decode the whole prompt ---------------------------------
    let mut batch = LlamaBatch::new(n_batch as usize, 1);
    let last_idx = tokens.len() as i32 - 1;
    for (i, token) in tokens.iter().enumerate() {
        batch
            .add(*token, i as i32, &[0], i as i32 == last_idx)
            .map_err(|e| CielError::Llama(format!("batch add failed: {e}")))?;
    }
    ctx.decode(&mut batch)
        .map_err(|e| CielError::Llama(format!("prefill decode failed: {e}")))?;

    let start = Instant::now();
    let mut n_cur = batch.n_tokens() as i32;
    let mut generated = 0usize;
    let mut text = String::new();
    let mut finish = FinishReason::Length;

    // ---- decode loop ------------------------------------------------------
    while generated < params.max_tokens && n_cur < n_ctx {
        // `sample` expects the token index *within the last decoded batch*
        // (not the context position): prompt_len-1 after prefill, and 0 for
        // every subsequent single-token batch below.
        let sample_idx = batch.n_tokens() as i32 - 1;
        let token = sampler.sample(&ctx, sample_idx);
        sampler.accept(token);

        if model.vocab().is_eog(token) {
            finish = FinishReason::Eos;
            break;
        }

        let piece_bytes = model.vocab().token_to_piece(token, true, None);
        let piece = String::from_utf8_lossy(&piece_bytes).into_owned();
        text.push_str(&piece);

        // Dropped receiver (client disconnected) => abort early.
        if tx.blocking_send(GenEvent::Token { piece }).is_err() {
            tracing::debug!("generation receiver dropped, aborting");
            return Ok(());
        }
        generated += 1;

        if !params.stop.is_empty() && params.stop.iter().any(|s| !s.is_empty() && text.ends_with(s.as_str())) {
            finish = FinishReason::Stop;
            break;
        }

        batch.clear();
        batch
            .add(token, n_cur, &[0], true)
            .map_err(|e| CielError::Llama(format!("batch add failed: {e}")))?;
        n_cur += 1;
        ctx.decode(&mut batch)
            .map_err(|e| CielError::Llama(format!("decode failed: {e}")))?;
    }

    let elapsed = start.elapsed();
    let stats = GenerationStats {
        prompt_tokens: prompt_token_count,
        completion_tokens: generated,
        elapsed_ms: elapsed.as_millis() as u64,
        tokens_per_second: generated as f32 / elapsed.as_secs_f32().max(1e-6),
    };
    tracing::debug!(?stats, ?finish, "generation done");
    let _ = tx.blocking_send(GenEvent::Done { stats, finish_reason: finish });
    Ok(())
}

/// Build the prompt string: prefer the model's own GGUF chat template,
/// fall back to hand-rolled ChatML when the model has none.
fn build_prompt(model: &LlamaModel, messages: &[ChatMessage], use_template: bool) -> String {
    if !use_template {
        return messages
            .iter()
            .map(|m| m.content.clone())
            .collect::<Vec<_>>()
            .join("\n");
    }

    if let Ok(tmpl) = model.chat_template(None) {
        let chat: Vec<LlamaChatMessage> = messages
            .iter()
            .filter_map(|m| LlamaChatMessage::new(m.role.as_str().to_string(), m.content.clone()).ok())
            .collect();
        if let Ok(prompt) = model.apply_chat_template(&tmpl, &chat, true) {
            return prompt;
        }
        tracing::warn!("model chat template failed to apply, using ChatML fallback");
    }

    template::fallback_chatml(messages)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Role;

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap()
    }

    #[test]
    fn engine_spawns_and_reports_unloaded() {
        let mut engine = Engine::spawn().unwrap();
        let status = rt().block_on(engine.status()).unwrap();
        assert!(!status.loaded);
        engine.shutdown();
    }

    #[test]
    fn generate_without_model_emits_error_event() {
        let mut engine = Engine::spawn().unwrap();
        let mut rx = engine
            .generate(
                vec![ChatMessage { role: Role::User, content: "hi".into() }],
                Default::default(),
            )
            .unwrap();
        let ev = rt().block_on(rx.recv()).unwrap();
        assert!(matches!(ev, GenEvent::Error { .. }));
        engine.shutdown();
    }
}
