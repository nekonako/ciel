# MTP Speculative Decoding — Analysis Results & TODO

Status: analysis phase DONE (reading llama.cpp reference complete). No ciel code
changed yet. Reference: llama.cpp `examples/speculative-simple/speculative-simple.cpp`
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

## TODO (small, ordered)

- [ ] 1. Spike in a scratch bin (NOT in ciel repo): target = Qwen3.6 GGUF, draft = MTP head or
       second small model, port the reference loop (findings above) against `llama-cpp-sys-2`.
       Budget check first: `-ngl` split so both models fit without OOM (user constraint: one
       model loaded at a time on 23 tps box).
- [ ] 2. Resolve open question 4 from a live run (log `can_seq_rm` type for both ctx).
- [ ] 3. If TPS gain on our model pair > ~1.3x: wire into `ciel-server` behind a config flag
       (new crate or module under server), reuse shared `ciel` session plumbing from phase 1.
- [ ] 4. If gain < threshold or OOM risk remains: close this doc with the measurement and stop.

## Hard constraints

- Memory: must not regress the "one model in VRAM" constraint that killed OOM before.
- English only in repo artifacts (commits, docs, comments).
