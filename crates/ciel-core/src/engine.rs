//! The inference engine: an actor thread that owns the llama.cpp model.
//!
//! Why an actor?
//! * `LlamaContext<'a>` borrows `LlamaModel`, so they cannot live side by
//!   side in one `Send`-able struct without `unsafe`.
//! * Only one thread may touch the model/context at a time anyway (llama.cpp
//!   contexts are not thread-safe), so a dedicated thread + channels is both
//!   the simplest and the correct design.
//!
//! A persistent `LlamaContext` is kept across generations and its KV cache
//! is reused across turns: when a new request's prompt starts with tokens
//! already materialized in the cache (the common multi-turn case), only the
//! new suffix is decoded. See [`KvState`] for the safety argument behind the
//! context's erased lifetime.

use std::path::PathBuf;
use std::sync::mpsc as std_mpsc;
use std::thread::JoinHandle;
use std::time::Instant;

use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams, LlamaPoolingType};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::{LlamaChatMessage, LlamaModel};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::token::LlamaToken;
use llama_cpp_sys_2::LLAMA_FLASH_ATTN_TYPE_ENABLED;
use tokio::sync::{mpsc, oneshot};

use crate::error::{CielError, Result};
use crate::template;
use crate::types::{
    ChatMessage, EmbeddingResult, FinishReason, GenEvent, GenerationParams, GenerationStats,
};

/// Configuration for loading a model into the engine.
#[derive(Debug, Clone, Default)]
pub struct ModelConfig {
    /// Path to a GGUF model file.
    pub path: PathBuf,
    /// Context window size (tokens).
    pub n_ctx: u32,
    /// Layers to offload to GPU (`0` = CPU only).
    pub n_gpu_layers: u32,
    /// Unsloth/llama.cpp MoE strategy (its `--n-cpu-moe`): move every routed
    /// expert FFN tensor to CPU and keep attention + shared weights on GPU.
    /// Forces `n_gpu_layers` to all layers so no non-expert tensor is left
    /// behind on CPU. The ideal setup for MoE models that do not fit in VRAM.
    pub cpu_moe: bool,
    /// Force flash attention on (llama.cpp `--flash-attn on`, the setting
    /// Unsloth Studio runs with): faster attention and cheaper long-context
    /// KV. Off = llama.cpp AUTO policy.
    pub flash_attn: bool,
    /// CPU threads for inference (`None` = llama.cpp default).
    pub n_threads: Option<i32>,
    /// Lock model in RAM (prevents swapping; needs enough free RAM).
    pub use_mlock: bool,
    /// Quantize the KV cache to q8_0 (llama-server `--cache-type-k/v q8_0`,
    /// what Unsloth Studio runs with): ~2x cheaper memory, negligible
    /// quality loss, faster long-context attention.
    pub kv_q8: bool,
    /// MoE expert cache in MiB (llama-server `--moe-cache-mib auto`; 0 =
    /// off). Device-side cache for experts that live in host memory
    /// (the `cpu_moe` setup): cuts expert round-trips over PCIe.
    pub moe_cache_mib: u32,
    /// `moe_cache_mib = "auto"` (llama-server `--moe-cache-mib auto`, what
    /// Unsloth Studio runs with): size the cache from the VRAM that is
    /// free once the model is resident, keeping a reserve for the KV cache
    /// and CUDA overhead. A busy GPU (Studio or another server still holding
    /// VRAM) degrades the cache to 0 with a warning
    /// instead of failing the load.
    pub moe_cache_auto: bool,
}

impl ModelConfig {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            ..Default::default()
        }
    }

    /// Apply sensible defaults on top of [`ModelConfig::new`] (n_ctx = 2048).
    pub fn with_defaults(mut self) -> Self {
        self.n_ctx = 2048;
        self
    }
}

/// Reserve kept free (MiB) when the MoE cache is sized automatically: the
/// KV cache, CUDA context overhead and a margin. The engine cannot measure
/// the KV size before llama.cpp allocates it, so
/// this is a conservative fixed reserve (llama-server's `--fit-target 512`
/// is the same idea with measured sizes).
const MOE_CACHE_AUTO_RESERVE_MIB: u64 = 3072;

/// Free VRAM of the first CUDA device in MiB (`nvidia-smi`); `None` when
/// the query is unavailable (no NVIDIA driver, no nvidia-smi, ...).
fn free_vram_mib() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    // One row per GPU; the engine loads on device 0.
    text.lines().next()?.trim().parse().ok()
}

/// Cache size (MiB) for `moe_cache_auto`: free VRAM minus the reserve,
/// floored at 0. Logs the decision; a too-busy GPU warns instead of
/// silently OOMing the context allocation later.
fn auto_moe_cache_mib() -> u32 {
    match free_vram_mib() {
        Some(free) => {
            let cache = free.saturating_sub(MOE_CACHE_AUTO_RESERVE_MIB);
            if cache == 0 {
                tracing::warn!(
                    free_mib = free,
                    reserve_mib = MOE_CACHE_AUTO_RESERVE_MIB,
                    "moe cache auto: only {free} MiB VRAM free (< reserve) - cache disabled; \
                     experts stay in host RAM and generation will be slow \
                     (is Unsloth Studio or another server still running?)"
                );
            } else {
                tracing::info!(
                    cache_mib = cache,
                    free_mib = free,
                    reserve_mib = MOE_CACHE_AUTO_RESERVE_MIB,
                    "moe cache auto: {cache} MiB (free VRAM {free} MiB - reserve {MOE_CACHE_AUTO_RESERVE_MIB} MiB)"
                );
            }
            u32::try_from(cache).unwrap_or(u32::MAX)
        }
        None => {
            tracing::warn!("moe cache auto: nvidia-smi unavailable - MoE cache disabled");
            0
        }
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
    ResetCache {
        reply: oneshot::Sender<()>,
    },
    Generate {
        messages: Vec<ChatMessage>,
        params: GenerationParams,
        tx: mpsc::Sender<GenEvent>,
    },
    Embeddings {
        texts: Vec<String>,
        reply: oneshot::Sender<Result<Vec<EmbeddingResult>>>,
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
        Ok(Self {
            cmd_tx: tx,
            join: Some(join),
        })
    }

    /// Load (or reload) a model. Blocks the caller until the model is ready.
    pub async fn load(&self, cfg: ModelConfig) -> Result<EngineStatus> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send(Command::Load {
            cfg,
            reply: reply_tx,
        })?;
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

    /// Drop the KV cache contents so the next generation re-prefills from
    /// scratch (no cross-turn reuse). The context object itself is kept and
    /// reused; only the cached token state — and therefore any reuse across
    /// turns — is discarded. Useful to bound memory growth or to force a
    /// clean conversation slate.
    pub async fn reset_kv_cache(&self) -> Result<()> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send(Command::ResetCache { reply: reply_tx })?;
        reply_rx.await.map_err(|_| CielError::EngineGone)?;
        Ok(())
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
        self.send(Command::Generate {
            messages,
            params,
            tx,
        })?;
        Ok(rx)
    }

    /// Embed a batch of texts. Requires a loaded model.
    ///
    /// Each input is truncated to fit the context window (logged as a warning).
    pub async fn embeddings(&self, texts: Vec<String>) -> Result<Vec<EmbeddingResult>> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.send(Command::Embeddings {
            texts,
            reply: reply_tx,
        })?;
        reply_rx.await.map_err(|_| CielError::EngineGone)?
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

/// llama.cpp signals low-level failures (CUDA out-of-memory, a truncated
/// GGUF, an unsupported architecture) with a generic "null result" or "null
/// reference" string — the real reason only reaches its own log stream.
/// Detect that pattern and append actionable hints so API clients get a
/// usable message instead of a bare "null".
fn describe_null_failure(msg: String) -> String {
    if msg.contains("null result") || msg.contains("null reference") {
        format!(
            "{msg} — llama.cpp failed without a specific message; most \
             commonly one of: not enough VRAM (retry with fewer GPU layers, \
             or n_gpu_layers=0 to force CPU), a truncated/corrupt GGUF \
             (re-download it), or an unsupported architecture. The exact \
             ggml/llama.cpp reason is in the server log."
        )
    } else {
        msg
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
    let mut kv = KvState::new();
    let mut status = EngineStatus::default();

    while let Ok(cmd) = rx.recv() {
        match cmd {
            Command::Shutdown => break,

            Command::Status { reply } => {
                let _ = reply.send(status.clone());
            }

            Command::Unload { reply } => {
                // Order: drop the context before the model it was built from.
                kv.invalidate();
                model = None;
                cfg = None;
                status = EngineStatus::default();
                tracing::info!("model unloaded");
                let _ = reply.send(());
            }

            Command::Load {
                cfg: new_cfg,
                reply,
            } => {
                // Drop the previous context and model before loading a new one.
                kv.invalidate();
                model = None;
                status = EngineStatus::default();

                let result = (|| -> Result<EngineStatus> {
                    let backend = backend.as_mut().ok_or(CielError::Backend)?;
                    tracing::info!(path = %new_cfg.path.display(), n_ctx = new_cfg.n_ctx, n_gpu_layers = new_cfg.n_gpu_layers, "loading model");

                    // cpu_moe: force full layer offload so the expert override
                    // is the ONLY thing left on CPU (u32::MAX saturates to
                    // i32::MAX = "all layers" in the bindings).
                    let layers = if new_cfg.cpu_moe { u32::MAX } else { new_cfg.n_gpu_layers };
                    let mut mparams = std::pin::pin!(
                        LlamaModelParams::default()
                            .with_n_gpu_layers(layers)
                            .with_use_mlock(new_cfg.use_mlock)
                    );
                    if new_cfg.cpu_moe {
                        // Moves \.ffn_(up|down|gate|gate_up)_(ch|)exps to the CPU
                        // buffer type; everything else follows n_gpu_layers to GPU.
                        mparams.as_mut().add_cpu_moe_override();
                    }
                    tracing::info!(
                        path = %new_cfg.path.display(),
                        n_ctx = new_cfg.n_ctx,
                        n_gpu_layers = layers,
                        cpu_moe = new_cfg.cpu_moe,
                        "loading model"
                    );

                    let m = LlamaModel::load_from_file(backend, &new_cfg.path, &mparams)
                        .map_err(|e| {
                            CielError::Llama(describe_null_failure(format!(
                                "failed to load model: {e}"
                            )))
                        })?;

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

            Command::ResetCache { reply } => {
                kv.tokens.clear();
                tracing::info!("KV cache reset");
                let _ = reply.send(());
            }

            Command::Generate {
                messages,
                params,
                tx,
            } => {
                let tx_for_error = tx.clone();
                if let Err(e) = run_generation(
                    backend.as_mut(),
                    model.as_ref(),
                    cfg.as_ref(),
                    &mut kv,
                    messages,
                    params,
                    tx,
                ) {
                    // KV contents are unknown after a failure; force a fresh
                    // prefill on the next generation.
                    kv.tokens.clear();
                    tracing::error!(%e, "generation failed");
                    let _ = tx_for_error.blocking_send(GenEvent::Error {
                        message: e.to_string(),
                    });
                }
            }

            Command::Embeddings { texts, reply } => {
                let result = run_embeddings(backend.as_mut(), model.as_ref(), cfg.as_ref(), texts);
                let _ = reply.send(result);
            }
        }
    }

    // Drop order matters: context before model, model before backend.
    drop(kv);
    drop(model);
    drop(backend);
    tracing::info!("engine thread exiting");
}

/// Persistent inference state: a llama.cpp context (which owns the KV cache)
/// plus the exact token sequence currently materialized inside it.
///
/// # Safety of the erased lifetime
/// `LlamaContext<'a>` carries its model borrow only as `PhantomData` (zero
/// sized); the underlying `llama_context` is owned by the wrapper and freed
/// in its `Drop`. The lifetime is erased to `'static` here, and the ordering
/// discipline is enforced manually instead: `kv` is always invalidated (which
/// drops the context) *before* the `LlamaModel` it was built from is
/// replaced or dropped — see the `Load`/`Unload` arms and the end-of-loop
/// cleanup in [`engine_main`]. The engine thread is the single owner of both
/// values, so no aliasing is possible.
struct KvState {
    ctx: Option<LlamaContext<'static>>,
    tokens: Vec<LlamaToken>,
}

impl KvState {
    fn new() -> Self {
        Self {
            ctx: None,
            tokens: Vec::new(),
        }
    }

    /// Drop the context and forget the cached token sequence.
    fn invalidate(&mut self) {
        self.ctx = None;
        self.tokens.clear();
    }
}

/// SAFETY: see [`KvState`]'s docs — the lifetime parameter is phantom-only
/// and the drop order (context before model) is enforced by `engine_main`.
unsafe fn erase_ctx_lifetime(ctx: LlamaContext<'_>) -> LlamaContext<'static> {
    std::mem::transmute(ctx)
}

/// Length of the longest common prefix of two token sequences.
fn common_prefix_len(a: &[LlamaToken], b: &[LlamaToken]) -> usize {
    a.iter()
        .zip(b.iter())
        .position(|(x, y)| x != y)
        .unwrap_or_else(|| a.len().min(b.len()))
}

/// Record the token sequence now materialized in the KV cache: the full
/// prompt followed by everything decoded during the generation.
fn update_kv_cache(
    kv_tokens: &mut Vec<LlamaToken>,
    prompt: &[LlamaToken],
    generated: &[LlamaToken],
) {
    kv_tokens.clear();
    kv_tokens.extend_from_slice(prompt);
    kv_tokens.extend_from_slice(generated);
}

fn run_generation(
    backend: Option<&mut LlamaBackend>,
    model: Option<&LlamaModel>,
    cfg: Option<&ModelConfig>,
    kv: &mut KvState,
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
    // Left-truncation shifts every position, so it forces a fresh prefill.
    let max_prompt = (n_ctx - 1).max(1) as usize;
    let mut truncated = false;
    if tokens.len() > max_prompt {
        let excess = tokens.len() - max_prompt;
        tracing::warn!(
            excess,
            "prompt too long for context window, truncating from the left"
        );
        tokens = tokens.split_off(excess);
        truncated = true;
    }

    // ---- KV cache resume decision -----------------------------------------
    //
    // `kv.tokens` is the exact token sequence materialized in the persistent
    // context's KV cache. Chat templates are causal, so a multi-turn request
    // starts with the same tokens already in the cache (system prompt +
    // history + the previous assistant reply). When the *whole* cache is a
    // strict prefix of the new prompt, decode only the suffix.
    //
    // Suffix reuse requires every decoded position to be strictly greater
    // than the cache's seq_pos_max: llama.cpp's batch init rejects
    // non-consecutive positions ("the sequence positions remain
    // consecutive: Y = X + 1"). That holds only when the entire cached
    // sequence is consumed as the prefix. A shorter or diverging new prompt
    // (edited history, exact retry) forces a full re-prefill instead.
    let new_len = tokens.len();
    let full_prefix = !truncated
        && !kv.tokens.is_empty()
        && new_len > kv.tokens.len()
        && common_prefix_len(&kv.tokens, &tokens) == kv.tokens.len();
    let decode_from = if full_prefix { kv.tokens.len() } else { 0 };

    // ---- persistent context ------------------------------------------------
    // Created lazily on the first generation and reused afterwards; the
    // engine thread owns it (see `KvState` for the drop-order discipline).
    if kv.ctx.is_none() {
        let mut ctx_params = LlamaContextParams::default()
            .with_n_ctx(std::num::NonZeroU32::new(n_ctx as u32))
            .with_n_batch(n_batch);
        if let Some(t) = cfg.and_then(|c| c.n_threads) {
            ctx_params = ctx_params.with_n_threads(t);
        }
        if cfg.map_or(false, |c| c.flash_attn) {
            ctx_params = ctx_params.with_flash_attention_policy(LLAMA_FLASH_ATTN_TYPE_ENABLED);
        }
        if cfg.map_or(false, |c| c.kv_q8) {
            ctx_params = ctx_params
                .with_type_k(KvCacheType::Q8_0)
                .with_type_v(KvCacheType::Q8_0);
        }
        if let Some(c) = cfg {
            let mib = if c.moe_cache_auto {
                auto_moe_cache_mib()
            } else {
                c.moe_cache_mib
            };
            if mib > 0 {
                ctx_params = ctx_params.with_moe_cache((mib as usize) << 20, 0.0);
            }
        }
        let c = model
            .new_context(backend, ctx_params)
            .map_err(|e| {
                CielError::Llama(describe_null_failure(format!(
                    "failed to create context: {e}"
                )))
            })?;
        kv.ctx = Some(unsafe { erase_ctx_lifetime(c) });
    }
    if !full_prefix {
        // Fresh prefill: wipe whatever the cache still holds.
        kv.ctx
            .as_mut()
            .expect("context created above")
            .clear_kv_cache();
    }
    let ctx = kv.ctx.as_mut().expect("context created above");

    // ---- sampler -----------------------------------------------------------
    // The grammar (if any) goes first: it masks logits before the other
    // samplers see them, so constrained output stays valid token by token.
    let mut chain: Vec<LlamaSampler> = Vec::new();
    if let Some(g) = &params.grammar {
        chain.push(
            LlamaSampler::grammar(model, &g.gbnf, &g.root)
                .map_err(|e| CielError::Llama(format!("grammar init failed: {e}")))?,
        );
    }
    if params.temperature <= 0.0 {
        chain.push(LlamaSampler::greedy());
    } else {
        if params.has_penalties() {
            // Penalty window = the whole context; freq/presence/repeat as given.
            chain.push(LlamaSampler::penalties(
                model.n_vocab(),
                n_ctx,
                params.repeat_penalty,
                params.frequency_penalty,
                params.presence_penalty,
            ));
        }
        chain.push(LlamaSampler::temp(params.temperature));
        if params.top_k > 0 {
            chain.push(LlamaSampler::top_k(params.top_k));
        }
        if params.top_p < 1.0 {
            chain.push(LlamaSampler::top_p(params.top_p, 0));
        }
        chain.push(LlamaSampler::dist(params.seed));
    }
    let mut sampler = if chain.len() == 1 {
        chain.pop().expect("chain has exactly one sampler")
    } else {
        LlamaSampler::chain_simple(chain)
    };

    // ---- prefill: decode the prompt suffix ----------------------------------
    // Chunked into batches of at most `n_batch` tokens (required for prompts
    // longer than the batch size); only the very last token of the entire
    // prefill needs logits for the first sample.
    let mut batch = LlamaBatch::new(n_batch as usize, 1);
    let mut pos = decode_from as i32;
    let last_pos = new_len as i32 - 1;
    for chunk in tokens[decode_from..new_len].chunks(n_batch as usize) {
        batch.clear();
        for (i, tok) in chunk.iter().enumerate() {
            let p = pos + i as i32;
            batch
                .add(*tok, p, &[0], p == last_pos)
                .map_err(|e| CielError::Llama(format!("batch add failed: {e}")))?;
        }
        ctx.decode(&mut batch)
            .map_err(|e| CielError::Llama(format!("prefill decode failed: {e}")))?;
        pos += chunk.len() as i32;
    }
    debug_assert_eq!(pos as usize, new_len);

    let gen_start = Instant::now();
    // Next context position: exactly `new_len` — the cache now holds the full
    // prompt, whether it was prefilled fresh or resumed from the KV cache.
    let mut n_cur = pos;
    let mut generated = 0usize;
    let mut finish = FinishReason::Length;
    // Tokens decoded into the KV cache during this generation (stop/EOG
    // tokens are never decoded), used to update the cache on every exit.
    let mut decoded_gen: Vec<LlamaToken> = Vec::new();

    // Byte buffer + hold-back for OpenAI-compatible stop handling:
    // * never emit bytes that could still be the start of a stop sequence
    //   (hold back `max_stop_len - 1` bytes), nor an incomplete UTF-8 char.
    let stops: Vec<Vec<u8>> = params
        .stop
        .iter()
        .map(|s| s.as_bytes().to_vec())
        .filter(|s| !s.is_empty())
        .collect();
    let reserve = stops
        .iter()
        .map(Vec::len)
        .max()
        .unwrap_or(0)
        .saturating_sub(1);
    let mut raw: Vec<u8> = Vec::new();
    let mut emitted = 0usize;

    // ---- decode loop ------------------------------------------------------
    while generated < params.max_tokens && n_cur < n_ctx {
        // `sample` expects the token index *within the last decoded batch*
        // (not the context position): the last prompt token after prefill,
        // and 0 for every subsequent single-token batch below.
        let sample_idx = batch.n_tokens() - 1;
        let token = sampler.sample(ctx, sample_idx);
        sampler.accept(token);

        if model.vocab().is_eog(token) {
            finish = FinishReason::Eos;
            break;
        }

        raw.extend_from_slice(&model.vocab().token_to_piece(token, true, None));
        generated += 1;

        // A completed stop sequence is trimmed out of the output
        // (OpenAI semantics) and reported as the finish reason.
        let stop_hit = if let Some(pos) = find_stop(&raw, &stops) {
            finish = FinishReason::Stop;
            raw.truncate(pos);
            true
        } else {
            false
        };

        // Emit a safe prefix: complete UTF-8 only, holding back the tail that
        // could still turn out to be part of a stop sequence.
        let target = if stop_hit {
            raw.len()
        } else {
            raw.len().saturating_sub(reserve).max(emitted)
        };
        let avail = longest_valid_utf8_prefix(&raw[emitted..]);
        let safe = emitted + avail.min(target - emitted);
        if safe > emitted {
            let piece = String::from_utf8(raw[emitted..safe].to_vec()).unwrap_or_default();
            // Dropped receiver (client disconnected) => abort early, but
            // keep the KV cache consistent with what was decoded.
            if tx.blocking_send(GenEvent::Token { piece }).is_err() {
                tracing::debug!("generation receiver dropped, aborting");
                update_kv_cache(&mut kv.tokens, &tokens, &decoded_gen);
                return Ok(());
            }
            emitted = safe;
        }

        if stop_hit {
            break;
        }

        batch.clear();
        batch
            .add(token, n_cur, &[0], true)
            .map_err(|e| CielError::Llama(format!("batch add failed: {e}")))?;
        n_cur += 1;
        ctx.decode(&mut batch)
            .map_err(|e| CielError::Llama(format!("decode failed: {e}")))?;
        decoded_gen.push(token);
    }

    // Flush held-back bytes (end of stream: no stop sequence can complete anymore).
    if emitted < raw.len() {
        let rest = String::from_utf8_lossy(&raw[emitted..]).into_owned();
        if tx.blocking_send(GenEvent::Token { piece: rest }).is_err() {
            update_kv_cache(&mut kv.tokens, &tokens, &decoded_gen);
            return Ok(());
        }
    }

    // The cache now holds the full prompt plus everything decoded above.
    update_kv_cache(&mut kv.tokens, &tokens, &decoded_gen);

    let elapsed = gen_start.elapsed();
    let stats = GenerationStats {
        prompt_tokens: prompt_token_count,
        completion_tokens: generated,
        cached_tokens: decode_from,
        elapsed_ms: elapsed.as_millis() as u64,
        tokens_per_second: generated as f32 / elapsed.as_secs_f32().max(1e-6),
    };
    tracing::debug!(?stats, ?finish, "generation done");
    let _ = tx.blocking_send(GenEvent::Done {
        stats,
        finish_reason: finish,
    });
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
            .filter_map(|m| {
                LlamaChatMessage::new(m.role.as_str().to_string(), m.content.clone()).ok()
            })
            .collect();
        if let Ok(prompt) = model.apply_chat_template(&tmpl, &chat, true) {
            return prompt;
        }
        tracing::warn!("model chat template failed to apply, using ChatML fallback");
    }

    template::fallback_chatml(messages)
}

/// Embed a batch of texts, one fresh (embeddings-enabled) context per text.
fn run_embeddings(
    backend: Option<&mut LlamaBackend>,
    model: Option<&LlamaModel>,
    cfg: Option<&ModelConfig>,
    texts: Vec<String>,
) -> Result<Vec<EmbeddingResult>> {
    let backend = backend.ok_or(CielError::Backend)?;
    let model = model.ok_or(CielError::ModelNotLoaded)?;
    let n_ctx = cfg.map(|c| c.n_ctx).filter(|&n| n > 0).unwrap_or(2048) as i32;
    let n_batch = 512u32;
    // Embedding inputs must fit a single decode pass (no incremental decoding).
    let max_input = (n_ctx - 1).min(n_batch as i32 - 1).max(1) as usize;

    let mut results = Vec::with_capacity(texts.len());
    for text in &texts {
        let mut tokens = model.vocab().tokenize(text.as_bytes(), true, true);
        if tokens.is_empty() {
            return Err(CielError::Llama("input tokenized to zero tokens".into()));
        }
        if tokens.len() > max_input {
            tracing::warn!(
                max = max_input,
                "embedding input truncated to fit the context"
            );
            tokens.truncate(max_input);
        }

        // Dedicated embedding models carry pooling metadata; plain causal LMs
        // don't and need an explicit pooling type. Try the model default first.
        let embedding = match embed_with(model, backend, n_ctx, n_batch, None, &tokens) {
            Ok(e) => e,
            Err(e) => {
                tracing::debug!(%e, "embedding failed with model default pooling; retrying with pooling=Last");
                embed_with(
                    model,
                    backend,
                    n_ctx,
                    n_batch,
                    Some(LlamaPoolingType::Last),
                    &tokens,
                )?
            }
        };
        results.push(EmbeddingResult {
            embedding,
            tokens: tokens.len(),
        });
    }
    Ok(results)
}

#[allow(clippy::too_many_arguments)]
fn embed_with(
    model: &LlamaModel,
    backend: &mut LlamaBackend,
    n_ctx: i32,
    n_batch: u32,
    pooling: Option<LlamaPoolingType>,
    tokens: &[LlamaToken],
) -> Result<Vec<f32>> {
    let mut params = LlamaContextParams::default()
        .with_n_ctx(std::num::NonZeroU32::new(n_ctx as u32))
        .with_n_batch(n_batch)
        .with_embeddings(true);
    if let Some(p) = pooling {
        params = params.with_pooling_type(p);
    }
    let mut ctx = model
        .new_context(backend, params)
        .map_err(|e| {
            CielError::Llama(describe_null_failure(format!(
                "embedding context failed: {e}"
            )))
        })?;

    let mut batch = LlamaBatch::new(n_batch as usize, 1);
    let last = tokens.len() as i32 - 1;
    for (i, t) in tokens.iter().enumerate() {
        batch
            .add(*t, i as i32, &[0], i as i32 == last)
            .map_err(|e| CielError::Llama(format!("batch add failed: {e}")))?;
    }
    ctx.decode(&mut batch)
        .map_err(|e| CielError::Llama(format!("embedding decode failed: {e}")))?;

    ctx.embeddings_ith(last)
        .map(|e| e.to_vec())
        .map_err(|e| CielError::Llama(format!("embeddings unavailable: {e}")))
}

/// Length of the longest valid UTF-8 prefix of `bytes`.
///
/// A token piece can split a multi-byte character in half; the incomplete
/// tail must stay buffered until the remaining bytes arrive.
fn longest_valid_utf8_prefix(bytes: &[u8]) -> usize {
    for extra in 0..4usize {
        let end = bytes.len().saturating_sub(extra);
        if std::str::from_utf8(&bytes[..end]).is_ok() {
            return end;
        }
    }
    0
}

/// Position of the earliest stop-sequence match in `bytes`, if any.
fn find_stop(bytes: &[u8], stops: &[Vec<u8>]) -> Option<usize> {
    let mut best: Option<usize> = None;
    for s in stops {
        if s.is_empty() || bytes.len() < s.len() {
            continue;
        }
        if let Some(rel) = bytes.windows(s.len()).position(|w| w == s.as_slice()) {
            if best.is_none_or(|b| rel < b) {
                best = Some(rel);
            }
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::Role;

    #[test]
    fn utf8_prefix_stops_at_incomplete_char() {
        // "é" is 0xC3 0xA9 — a lone lead byte is not valid yet.
        assert_eq!(longest_valid_utf8_prefix(b"abc\xc3\xa9"), 5);
        assert_eq!(longest_valid_utf8_prefix(b"abc\xc3"), 3);
        assert_eq!(longest_valid_utf8_prefix(b"\xc3"), 0);
        assert_eq!(longest_valid_utf8_prefix(b""), 0);
        // 4-byte emoji split across two pieces
        let full = "\u{1F600}".as_bytes();
        assert_eq!(longest_valid_utf8_prefix(&full[..2]), 0);
        assert_eq!(longest_valid_utf8_prefix(full), 4);
    }

    #[test]
    fn find_stop_earliest_match() {
        let stops = vec![b"END".to_vec(), b"ZZ".to_vec()];
        assert_eq!(find_stop(b"hello END world", &stops), Some(6));
        assert_eq!(find_stop(b"ZZ first", &stops), Some(0));
        assert_eq!(find_stop(b"no match here", &stops), None);
        // stop longer than input
        assert_eq!(find_stop(b"E", &stops), None);
        // empty stop lists never match
        assert_eq!(find_stop(b"abc", &[]), None);
        // empty stop sequences are ignored
        assert_eq!(find_stop(b"abc", &[Vec::new()]), None);
    }

    #[test]
    fn utf8_boundaries_never_split_chars_in_stream() {
        // Simulate the engine's emit math: pieces that split a char must not
        // be emitted until the rest arrives, and stop-holdback must not eat
        // complete output when no stops are configured.
        // pieces: "a", then "é" split in half, then "b"
        let pieces: Vec<Vec<u8>> = vec![b"a".to_vec(), vec![0xC3], vec![0xA9, b'b']];
        let mut raw = Vec::new();
        let mut emitted = 0usize;
        let mut out = String::new();
        let reserve = 0usize;
        for p in pieces {
            raw.extend_from_slice(&p);
            let target = raw.len().saturating_sub(reserve).max(emitted);
            let avail = longest_valid_utf8_prefix(&raw[emitted..]);
            let safe = emitted + avail.min(target - emitted);
            out.push_str(core::str::from_utf8(&raw[emitted..safe]).unwrap());
            emitted = safe;
        }
        assert_eq!(out, "a\u{e9}b");
        assert_eq!(emitted, raw.len());
    }

    fn rt() -> tokio::runtime::Runtime {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap()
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
                vec![ChatMessage {
                    role: Role::User,
                    content: "hi".into(),
                }],
                Default::default(),
            )
            .unwrap();
        let ev = rt().block_on(rx.recv()).unwrap();
        assert!(matches!(ev, GenEvent::Error { .. }));
        engine.shutdown();
    }

    #[test]
    fn common_prefix_basics() {
        let t = |v: &[i32]| v.iter().map(|&x| LlamaToken(x)).collect::<Vec<_>>();
        assert_eq!(common_prefix_len(&t(&[1, 2, 3]), &t(&[1, 2, 3, 4])), 3);
        assert_eq!(common_prefix_len(&t(&[1, 2, 3]), &t(&[1, 9, 3])), 1);
        assert_eq!(common_prefix_len(&t(&[1, 2, 3]), &t(&[9, 2, 3])), 0);
        assert_eq!(common_prefix_len(&t(&[]), &t(&[1])), 0);
        assert_eq!(common_prefix_len(&t(&[1, 2]), &t(&[1, 2, 3, 4, 5])), 2);
        assert_eq!(common_prefix_len(&t(&[7, 7, 7]), &t(&[7, 7, 7])), 3);
    }

    #[test]
    fn update_kv_cache_records_prompt_plus_generated() {
        let t = |v: &[i32]| v.iter().map(|&x| LlamaToken(x)).collect::<Vec<_>>();
        let mut cached = t(&[9, 9]);
        update_kv_cache(&mut cached, &t(&[1, 2]), &t(&[3]));
        assert_eq!(cached, t(&[1, 2, 3]));
    }

    #[test]
    fn null_failures_get_actionable_hints() {
        let m = describe_null_failure("null result from llama cpp".to_string());
        assert!(m.contains("VRAM"));
        assert!(m.contains("n_gpu_layers=0"));
        assert!(m.contains("corrupt"));
        // stage prefixes survive the hint append
        let m = describe_null_failure(
            "failed to create context: null reference from llama.cpp".to_string(),
        );
        assert!(m.starts_with("failed to create context:"));
        assert!(m.contains("VRAM"));
    }

    #[test]
    fn descriptive_errors_pass_through_unchanged() {
        let m = describe_null_failure("failed to decode: bad token".to_string());
        assert_eq!(m, "failed to decode: bad token");
    }
}
