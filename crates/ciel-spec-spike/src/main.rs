//! Spike: same-model MTP speculative decoding against llama-cpp-rs fb453e2.
//!
//! Greedy-only on purpose: deterministic, so `--check` can verify the
//! speculative loop against a plain baseline decode byte-for-byte. That
//! self-check is what turns position-accounting guesses into a test.
//!
//! Position scheme (mirrors speculative-simple.cpp verbatim):
//! * prefill decodes `prompt[0..N-1]` (last token kept separate as `id_last`),
//!   every ubatch goes through `spec.process()` (MTP requires the hook);
//! * each round decodes `[id_last, d0..dm]` at `[n_past, n_past+1..]` and
//!   verifies greedily (sample-and-accept-n: row 0 -> first new token, rows
//!   1..=m match the draft);
//! * this model (qwen4exp hybrid attention+SSM) cannot do partial seq_rm, so
//!   the reference's checkpoint path is used: target/draft states are saved
//!   with `llama_state_seq_*_ext(PARTIAL_ONLY)` before drafting/verify and
//!   restored on partial acceptance (accepted tokens become the next draft).

use std::path::PathBuf;
use std::time::Instant;

use anyhow::{bail, Context as _, Result};
use clap::Parser;
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::speculative::{MtpSpeculative, MtpSpeculativeParams};
use llama_cpp_2::token::LlamaToken;

#[derive(Parser)]
#[command(about = "MTP speculative decoding spike (greedy, self-checking)")]
struct Args {
    /// Target GGUF model.
    #[arg(long)]
    model: PathBuf,
    /// Draft GGUF model (default: same file as --model, loaded with MTP head).
    #[arg(long)]
    draft_model: Option<PathBuf>,
    /// Raw prompt text (no chat template in the spike).
    #[arg(long, default_value = "What is speculative decoding? Answer in two sentences.")]
    prompt: String,
    #[arg(long, default_value_t = 3)]
    n_max: i32,
    #[arg(long, default_value_t = 0)]
    n_min: i32,
    #[arg(long, default_value_t = 0.0)]
    p_min: f32,
    #[arg(long, default_value_t = 128)]
    max_tokens: usize,
    #[arg(long, default_value_t = 4096)]
    n_ctx: u32,
    #[arg(long, default_value_t = 0)]
    n_gpu_layers: u32,
    #[arg(long, default_value_t = 512)]
    n_batch: u32,
    #[arg(long)]
    mlock: bool,
    /// Do not load MTP layers (baseline-only experiments).
    #[arg(long)]
    no_load_mtp: bool,
    /// Plain greedy baseline only.
    #[arg(long)]
    baseline_only: bool,
    /// Run baseline AND speculative decode, compare outputs (must match).
    #[arg(long)]
    check: bool,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let backend = LlamaBackend::init().context("llama backend init failed")?;

    let mtp = !args.no_load_mtp;
    let draft_path = args.draft_model.clone().unwrap_or_else(|| args.model.clone());

    let model_params = |load_mtp: bool| {
        let mut p = LlamaModelParams::default()
            .with_n_gpu_layers(args.n_gpu_layers)
            .with_use_mlock(args.mlock);
        if load_mtp {
            p = p.with_load_mtp(true);
        }
        p
    };

    let t0 = Instant::now();
    let model = LlamaModel::load_from_file(&backend, &args.model, &model_params(mtp))
        .with_context(|| format!("failed to load target model {}", args.model.display()))?;
    tracing_time(&t0, &format!("target model loaded ({})", args.model.display()));

    // Draft model for the speculative path. Same file is allowed (the MTP
    // head lives inside the target GGUF); a distinct --draft-model is also
    // supported. Loaded lazily only when speculation actually runs.
    let draft_model: Option<LlamaModel> = if args.baseline_only {
        None
    } else {
        Some(
            LlamaModel::load_from_file(&backend, &draft_path, &model_params(mtp))
                .with_context(|| format!("failed to load draft model {}", draft_path.display()))?,
        )
    };

    let ctx_params = || {
        LlamaContextParams::default()
            .with_n_ctx(std::num::NonZeroU32::new(args.n_ctx))
            .with_n_batch(args.n_batch)
    };

    let prompt_tokens = model.vocab().tokenize(args.prompt.as_bytes(), false, false);
    if prompt_tokens.is_empty() {
        bail!("prompt tokenized to zero tokens");
    }
    tracing_time(&t0, &format!("prompt: {} tokens", prompt_tokens.len()));

    let mut result_baseline: Option<Vec<LlamaToken>> = None;
    if args.baseline_only || args.check {
        let mut ctx = model.new_context(&backend, ctx_params()).context("target ctx")?;
        let (tokens, tps) = run_baseline(&model, &mut ctx, &prompt_tokens, args.max_tokens);
        println!("[baseline] {} tokens @ {:.2} t/s", tokens.len(), tps);
        println!("[baseline] {}", detok(&model, &tokens));
        result_baseline = Some(tokens);
    }

    if !args.baseline_only {
        let draft_model_ref = draft_model.as_ref().expect("draft model loaded above");
        let ctx_tgt = model.new_context(&backend, ctx_params()).context("target ctx")?;
        let ctx_dft = draft_model_ref
            .new_context(&backend, ctx_params())
            .context("draft ctx")?;

        let params = MtpSpeculativeParams {
            n_max: args.n_max,
            n_min: args.n_min,
            p_min: args.p_min,
        };
        let mut spec = match MtpSpeculative::new(ctx_tgt, ctx_dft, params) {
            Ok(s) => s,
            Err(e) => bail!(
                "MtpSpeculative::new failed: {e:?} — model likely has no MTP head \
                 (this GGUF must contain MTP layers, e.g. Qwen3-Next-style)"
            ),
        };

        let t1 = Instant::now();
        let (tokens, tps, n_drafted, n_acc) = run_spec(&mut spec, &model, &prompt_tokens, args.max_tokens, args.n_ctx)?;
        let secs = t1.elapsed().as_secs_f64();
        println!(
            "[spec]     {} tokens @ {:.2} t/s (drafted {} tokens, accepted {} = {:.0}%)",
            tokens.len(), tps, n_drafted, n_acc,
            100.0 * n_acc as f64 / (n_drafted.max(1)) as f64
        );
        println!("[spec]     {:.2}s total", secs);
        println!("[spec]     {}", detok(&model, &tokens));

        if let (Some(base), true) = (&result_baseline, args.check) {
            if base == &tokens {
                println!("[check]    PASS — speculative output matches baseline greedily");
            } else {
                println!("[check]    FAIL — outputs diverge!");
                println!("[check]    baseline len {} vs spec len {}", base.len(), tokens.len());
                for (i, (a, b)) in base.iter().zip(tokens.iter()).enumerate() {
                    if a != b {
                        println!("[check]    first divergence at token {i}: {a:?} vs {b:?}");
                        break;
                    }
                }
                std::process::exit(2);
            }
        }
    }

    Ok(())
}

fn tracing_time(t0: &Instant, msg: &str) {
    println!("[{:.1}s] {}", t0.elapsed().as_secs_f64(), msg);
}

fn detok(model: &LlamaModel, tokens: &[LlamaToken]) -> String {
    let mut s = String::new();
    for t in tokens {
        s.push_str(std::str::from_utf8(&model.vocab().token_to_piece(*t, true, None)).unwrap_or("\u{fffd}"));
    }
    s
}

/// Plain greedy generation. Returns (generated tokens, tokens/sec).
fn run_baseline(
    model: &LlamaModel,
    ctx: &mut LlamaContext<'_>,
    prompt: &[LlamaToken],
    max_tokens: usize,
) -> (Vec<LlamaToken>, f64) {
    let mut sampler = LlamaSampler::greedy();
    let n_batch = prompt.len().max(1) as usize;
    let mut batch = LlamaBatch::new(n_batch, 1);

    let t0 = Instant::now();
    // prefill
    let mut pos = 0_i32;
    let last_pos = prompt.len() as i32 - 1;
    for chunk in prompt.chunks(n_batch) {
        batch.clear();
        for (i, tok) in chunk.iter().enumerate() {
            let p = pos + i as i32;
            batch.add(*tok, p, &[0], p == last_pos).expect("batch add");
        }
        ctx.decode(&mut batch).expect("prefill decode");
        pos += chunk.len() as i32;
    }

    let mut out = Vec::new();
    let mut n_cur = pos;
    while out.len() < max_tokens {
        let token = sampler.sample(ctx, batch.n_tokens() - 1);
        sampler.accept(token);
        if model.vocab().is_eog(token) {
            break;
        }
        out.push(token);
        batch.clear();
        batch.add(token, n_cur, &[0], true).expect("batch add");
        ctx.decode(&mut batch).expect("decode");
        n_cur += 1;
    }
    let secs = t0.elapsed().as_secs_f64();
    let n = out.len();
    (out, n as f64 / secs.max(1e-9))
}

/// llama.h: `LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY` = 1 (sequence state only).
const LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY: u32 = 1;

/// Save a context's sequence state in memory.
/// Reference: `common_prompt_checkpoint::update_tgt` / `update_dft`.
fn save_ctx_state(ctx: &mut LlamaContext<'_>) -> Result<Vec<u8>> {
    let ptr = ctx.as_mut_ptr();
    let size = unsafe {
        llama_cpp_sys_2::llama_state_seq_get_size_ext(ptr, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)
    };
    let mut buf = vec![0u8; size];
    let n = unsafe {
        llama_cpp_sys_2::llama_state_seq_get_data_ext(
            ptr,
            buf.as_mut_ptr(),
            size,
            0,
            LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY,
        )
    };
    anyhow::ensure!(n == size, "state save size mismatch: expected {size}, got {n}");
    Ok(buf)
}

/// Restore a context's sequence state in memory.
/// Reference: `common_prompt_checkpoint::load_tgt` / `load_dft`.
fn load_ctx_state(ctx: &mut LlamaContext<'_>, data: &[u8]) -> Result<()> {
    let ptr = ctx.as_mut_ptr();
    let n = unsafe {
        llama_cpp_sys_2::llama_state_seq_set_data_ext(
            ptr,
            data.as_ptr(),
            data.len(),
            0,
            LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY,
        )
    };
    anyhow::ensure!(n == data.len(), "state restore mismatch: expected {}, got {n}", data.len());
    Ok(())
}

/// MTP speculative generation (greedy). Returns (tokens, tps, n_drafted, n_accepted).
fn run_spec(
    spec: &mut MtpSpeculative<'_>,
    model: &LlamaModel,
    prompt: &[LlamaToken],
    max_tokens: usize,
    n_ctx: u32,
) -> Result<(Vec<LlamaToken>, f64, usize, usize)> {
    let mut sampler = LlamaSampler::greedy();
    let n_batch = (prompt.len() as usize).max(1);
    let mut batch = LlamaBatch::new(n_batch + spec_n_max(spec) as usize, 1);

    let t0 = Instant::now();

    // Reference protocol (speculative-simple.cpp): prompt_tgt EXCLUDES the last token.
    let mut prompt_spec: Vec<LlamaToken> = prompt[..prompt.len() - 1].to_vec();
    spec.begin(&prompt_spec).context("spec begin")?;

    // Prefill: all tokens except the last, no logits rows (same as reference).
    let mut pos = 0_i32;
    for chunk in prompt_spec.chunks(n_batch) {
        batch.clear();
        for (i, tok) in chunk.iter().enumerate() {
            batch.add(*tok, pos + i as i32, &[0], false).context("batch add")?;
        }
        spec.target_context_mut().decode(&mut batch).context("prefill decode")?;
        spec.process(&batch).context("spec process (prefill)")?;
        pos += chunk.len() as i32;
    }

    // "note: keep the last token separate!" — reference protocol.
    let mut id_last = *prompt.last().context("empty prompt")?;
    let mut n_past = (prompt.len() - 1) as i32;
    let _ = n_ctx; // draft budget cap (n_ctx - n_past - 2) not enforced; shim uses n_max

    let mut out = Vec::new();
    let mut n_drafted = 0usize;
    let mut n_acc = 0usize;

    // Checkpoint state (reference: common_prompt_checkpoint). qwen4exp cannot
    // do partial seq_rm, so restore-by-state replaces every truncation.
    let mut ckpt_tgt: Vec<u8> = Vec::new();
    let mut ckpt_dft: Vec<u8> = Vec::new();
    let mut ckpt_n_tokens = 0usize;
    let mut draft: Vec<LlamaToken> = Vec::new();
    let mut eog = false;

    while out.len() < max_tokens && !eog {
        if draft.is_empty() {
            // update_pos: remember the target's committed token count.
            ckpt_n_tokens = prompt_spec.len();

            // update_dft: draft ctx state before the draft implementation runs.
            ckpt_dft = save_ctx_state(spec.draft_context_mut()).context("save draft state")?;

            let new_draft = spec.draft(n_past, id_last, &prompt_spec).context("spec draft")?;
            if !new_draft.is_empty() {
                // update_tgt: target state before verify (unchanged since last commit).
                ckpt_tgt = save_ctx_state(spec.target_context_mut()).context("save target state")?;
            }
            draft = new_draft;

            // load_dft: restore the draft ctx to its pre-draft state. This is the
            // rewind the reference does (seq_rm on capable models); here it must
            // be a full state restore because partial seq_rm is unsupported.
            load_ctx_state(spec.draft_context_mut(), &ckpt_dft)
                .context("restore draft ctx before verify")?;
        }

        let m = draft.len();
        n_drafted += m;

        batch.clear();
        batch
            .add(id_last, n_past, &[0], true)
            .context("batch add id_last")?;
        n_past += 1;
        for (i, d) in draft.iter().enumerate() {
            batch.add(*d, n_past + i as i32, &[0], true).context("batch add draft")?;
        }

        spec.target_context_mut().decode(&mut batch).context("verify decode")?;
        spec.process(&batch).context("spec process (verify)")?;

        // Greedy sample-and-accept-n (reference: common_sampler_sample_and_accept_n).
        // Row 0 = id_last row -> first new token; rows 1..=m verify the draft.
        let mut ids = vec![sampler.sample(spec.target_context(), 0)];
        for i in 0..m {
            let s = sampler.sample(spec.target_context(), (i + 1) as i32);
            if s == draft[i] {
                ids.push(draft[i]);
            } else {
                break;
            }
        }
        let accepted = ids.len() - 1;

        // Partial acceptance (reference): restore both contexts to the checkpoint
        // and make the accepted tokens the next round's draft.
        if accepted < m {
            draft = ids;
            load_ctx_state(spec.target_context_mut(), &ckpt_tgt)
                .context("restore target ctx (partial)")?;
            load_ctx_state(spec.draft_context_mut(), &ckpt_dft)
                .context("restore draft ctx (partial)")?;
            prompt_spec.truncate(ckpt_n_tokens);
            n_past = prompt_spec.len() as i32;
            continue;
        }

        // Full acceptance: commit.
        if m > 0 {
            spec.accept(accepted as u16).context("spec accept")?;
        }
        n_acc += accepted;
        n_past += accepted as i32;

        for id in &ids {
            prompt_spec.push(id_last);
            id_last = *id;
            out.push(*id);
            if model.vocab().is_eog(*id) {
                eog = true;
                break;
            }
        }
        draft.clear();

        // The reference also truncates both ctxs here (seq_rm n_past, -1); after
        // full acceptance the processed positions end exactly at n_past - 1, so
        // that range is always empty (and partial seq_rm is unsupported anyway).
    }

    let secs = t0.elapsed().as_secs_f64();
    let n = out.len();
    Ok((out, n as f64 / secs.max(1e-9), n_drafted, n_acc))
}

/// n_max is not exposed by the wrapper; cap generously instead.
fn spec_n_max(_spec: &MtpSpeculative<'_>) -> i32 {
    64
}
