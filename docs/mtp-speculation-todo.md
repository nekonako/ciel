# MTP Speculative Decoding — Analysis Results & TODO

Status: analysis DONE. Spike written and committed (`ciel-spec-spike`, commit 08e4da5);
baseline path verified on SmolLM2-135M (329 t/s CPU). Spec path (35B) untested — needs
the user's llama-server stopped first (see machine facts). Reference: llama.cpp
`examples/speculative-simple/speculative-simple.cpp` + `common/speculative.cpp`
(commit fb453e2 in `~/.cargo/git/checkouts/llama-cpp-rs-c298ad6356e1ed95/`), which is
what `llama-cpp-sys-2` vendors.

## Verified findings (do not re-verify)

1. **Checkpoint gating.** `use_ckpt_tgt` / `use_ckpt_dft` are set to
   `common_context_can_seq_rm(ctx) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL`, i.e. checkpoints
   are ONLY the fallback path when a context does not support partial sequence removal.
   - `can_seq_rm` (common.cpp:1591): returns RS if `llama_n_rs_seq(ctx) > 0`, else tests
     `llama_memory_seq_rm` on a 2-token probe; FULL when partial removal fails, NO on error.
   - Qwen3.6 (SSM/linear-attention layers) is the case where partial removal can fail →
     FULL → checkpoint path becomes mandatory. This is why the draft ctx rollback logic matters.

2. **Position accounting (fully decoded, verified with concrete example).**
   - Prompt split: `prompt_tgt = inp[0..n-1]`, `n_past = inp.size() - 1`; the last prompt
     token `id_last` enters the verify batch separately via `batch_tgt.add(id_last, n_past++, seq)`.
   - Draft tokens are added at positions `n_past + i` (post-increment base).
   - `common_sampler_sample_and_accept_n` (sampling.cpp:698) returns accepted ids where the
     reference does `n_past += ids.size() - 1` combined with the post-increment above.
   - Draft budget: `n_draft_max = llama_n_ctx(ctx_tgt) - n_past - 2`.

3. **Rollback path (per iteration).**
   - Before verifying: `ckpt.update_tgt(ctx_tgt, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)`
     (and `update_dft` on draft ctx when `use_ckpt_dft`).
   - If `ids.size() - 1 < n_draft` (partial acceptance): restore with `load_dft(..., PARTIAL_ONLY)`
     then `llama_memory_seq_rm(mem_dft, seq, ckpt.pos_max + 1, -1)`.
   - Target side: when `use_ckpt_tgt`, checkpoint is reloaded on partial acceptance.

4. **Open question (only one left, small).** What `PARTIAL_ONLY` state capture actually stores
   on a context that reports FULL (no partial seq_rm) — needed to know the draft ctx rollback is
   sufficient without extra state. Resolve while implementing, not before.

## DFLASH / sys-shim facts (verified, do not re-verify)

- The fork's shim `llama_rs_mtp_speculative_init(ctx_tgt, ctx_dft, n_max, n_min, p_min)`
  hardcodes `COMMON_SPECULATIVE_TYPE_DRAFT_MTP`.
- For DFlash2 draft GGUFs the fix is ZERO Rust API change: `common_speculative_init`
  (common/speculative.cpp:~3383) already switches on
  `llama_model_dflash_variant(llama_get_model(ctx_dft))` and auto-remaps the requested
  DFLASH type to DFLASH2/DSPARK/LILICORR. So: call `llama_model_dflash_variant(model_dft)`
  in the shim, pass DRAFT_DFLASH for the DFlash family, DRAFT_MTP otherwise.
- `llama_dflash_variant` enum (llama.h:232): NONE=-1, DFLASH=0, DFLASH2=1, DSPARK=2,
  LILICORR=3. API decl at llama.h:701 (`llama_model_dflash_variant`).
- Spec type name strings (common arg parsing): "draft-mtp", "draft-dflash", "draft-dflash2".
- Engine integration decision: use RAW sys bindings inside `ciel-core` (the engine erases
  context lifetimes; the llama-cpp-2 wrapper's borrow model fights that). The wrapper is
  fine for the standalone spike only.

## llama-cpp-2 wrapper API surface (used by the spike)

- `MtpSpeculative::new(ctx_tgt, ctx_dft, MtpSpeculativeParams { n_max, n_min, p_min })`
  — takes OWNERSHIP of both contexts.
- Methods: `begin(&[LlamaToken])`, `process(&LlamaBatch)`, `draft(n_past, id_last, prompt)
  -> Vec<LlamaToken>`, `accept(n: u16)`, `target_context_mut()`.
- KV rollback: `kv_cache_seq_rm(seq_id: i32, p0: Option<u32>, p1: Option<u32>) -> Result`;
  drop rejected draft suffix = `kv_cache_seq_rm(0, Some(keep_upto), None)`.
- `MtpSpeculative::new` errors if the GGUF has no MTP head (typed error, not a crash).

## Model & machine facts (verified 2026-12-24)

- Target: `Qwen4-35B-A3B-UD-IQ3_XXS` (dev/ciel/models, 2 shards 17+11 GB = 28 GB),
  arch `qwen4exp`, GGUF KV contains `qwen4exp.nextn_predict_layers` → MTP self-drafting
  is possible WITHOUT a separate draft model.
- DFlash2 draft GGUF exists: HF cache
  `models--unsloth--Qwen4-35B-A3B-GGUF/.../MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` (symlink to blob).
- GPU = 16 GB (16303 MiB) → 35B can NEVER fully offload; partial offload always.
  Spike `--n-gpu-layers 1` was only a "survive beside your server" setting.
- RAM = 30 GB. The user's `llama-server` (Qwen4-35B) holds ~18.6 GB RAM + ~15.6 GB GPU.
  NEVER kill it without asking; spec test on 35B requires it stopped.
- No other local model has MTP/nextn heads (SmolLM2, Qwen2.5-0.5B checked — none).

## Runtime bug found 2026-12-24 (user's live 35B run) — root cause & fix

**Symptom:** `init: the tokens of sequence 0 ... inconsistent sequence positions:
X = 7 (KV) vs Y = 5 (batch start) ... X < Y required` → `llama_process(ctx_dft)
failed rc=-1 (pos=5)` → `Error: spec process (verify)`.

**Root cause (verified against speculative-simple.cpp verbatim):** the MTP draft
implementation (`common_speculative_draft`) PROCESSES ctx_dft while generating
drafts, so the draft KV runs ahead. The reference rewinds it before every verify:
`llama_memory_seq_rm(mem_dft, seq, ckpt.pos_max + 1, -1)`. The spike never did,
so the verify batch (starting at an earlier position) hit a KV that was already
ahead → position violation. Three more protocol deviations found in the same read:

1. Prefill must EXCLUDE the last prompt token (`inp[0..N-2]`, no logits rows);
   the last token stays separate as `id_last = inp.back()`, `n_past = N-1`.
   The first generated token is sampled from the `id_last` row (batch row 0) of
   the FIRST verify batch — not from a prefill logits row.
2. `begin()`/`draft()` receive `prompt_tgt = inp[0..N-1]` (grows with accepted
   tokens), NOT the full prompt.
3. After each round the reference truncates BOTH ctxs unconditionally to the new
   `n_past` (`seq_rm(mem, seq, n_past, -1)`), not just the target on partial
   acceptance.

**Fix (committed in spike):** verify batch = [id_last@n_past, drafts@n_past+1+i];
`draft_context_mut().kv_cache_seq_rm(0, Some(n_past), None)` before every
`spec.process(verify)`; greedy sample-and-accept-n mirroring
`common_sampler_sample_and_accept_n` (row 0 → first new token; rows 1..=m match
draft); commit pushes old id_last + ids into prompt_tgt; both ctxs rewound to
new n_past. Errors from `kv_cache_seq_rm` are now surfaced (not `.ok()`), which
also settles TODO#3 at runtime: if SSM/hybrid memory rejects partial seq_rm we
get a typed error instead of silent corruption.

**Test-run trick:** spike can mmap the SAME HF-cache blob the user's llama-server
has open → weight pages are shared page-cache, so a spec test can run beside the
server without 28 GB of extra RAM (only compute buffers + KV are extra).

## TODO (small, ordered)

- [x] 1. Spike bin `crates/ciel-spec-spike` (committed 08e4da5): compiles clean,
       baseline verified SmolLM2-135M @ 329 t/s. `--check` = byte-identical
       baseline-vs-spec requirement.
- [ ] 2. Run spike on Qwen4-35B with `--check` — FIXED position/rewind bugs, test
       running now against the HF-cache blob beside the server (ngl 1, 48 tokens).
       Answers: MTP head accepted? draft→verify→accept loop works? output byte-identical?
- [ ] 3. Resolve open question 4 from that live run (log `can_seq_rm` type; if SSM/full
       rollback needed, the spike's seq_rm path errors loudly → then add checkpoint path).
- [ ] 4. Port loop into `ciel-core` engine with RAW sys bindings:
       `ModelConfig` gains draft path + spec params (n_max/n_min/p_min) + flash_attn +
       n_ubatch + moe cache (mirrors unsloth studio server strategy).
- [ ] 5. Extend sys shim: auto-pick MTP vs DFLASH type via `llama_model_dflash_variant`.
- [ ] 6. If TPS gain > ~1.3x: wire into `ciel-server` behind a config flag. User tests.

## Build gotchas (learned 2026-12-24, do not rediscover)

- **Sandbox-home violation happened 2026-12-24:** a build ran with the studio
  shell's rewritten `$HOME`, so cargo resolved the llama-cpp-rs fork from a
  sandbox `.cargo/git/checkouts/...` copy. That violates `environment.md` rule 3;
  the run was killed. Always export the real-home prelude before any cargo/make:
  see `environment.md` rule 2. The fork edits (shim in `wrapper_common.cpp`,
  `as_mut_ptr` in `llama-cpp-2/src/context.rs`) live in the **real**
  `~/.cargo/git/checkouts/llama-cpp-rs-c298ad6356e1ed95/fb453e2/` copy — that is
  the only one that may be used.
- Cargo ignores mtimes on git checkouts: after editing a fork checkout always
  `cargo clean -p llama-cpp-2` (and `-p llama-cpp-sys-2` for the shim) or the
  old artifacts get reused and errors look phantom-fresh.

## Hard constraints

- Memory: must not regress the "one model in VRAM" constraint that killed OOM before.
- English only in repo artifacts (commits, docs, comments).
