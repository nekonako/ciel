# ciel Roadmap

Living document. Status legend: `[ ]` planned · `[~]` in progress · `[x]` done.
Priorities assume a single maintainer and a local-first, no-Python, no-Electron stack.

## Where we are (v0.1.0, 2026-12)

- **ciel-core** — GGUF inference over llama.cpp (CUDA backend pinned to a
  llama-cpp-rs fork), actor-thread engine, streaming with UTF-8-safe tokens,
  KV-cache prefix reuse, GBNF grammar-constrained decoding, tool calling.
- **ciel-server** — OpenAI-compatible HTTP API (`/v1/chat/completions`,
  `/v1/completions`, `/v1/embeddings`, `/v1/models`), model management
  (`/api/files|load|unload|download` with SSE progress), OpenAI error envelope.
- **ciel-cli** — native terminal client: REPL chat, one-shot & pipe mode,
  model management, Hugging Face hub (search/files/pull), layered config.
- **ciel-voice** — local voice daemon: mic → VAD → wake word → STT → LLM →
  TTS with WebSocket control (sherpa-onnx, shared-lib linking).

Known gaps this roadmap addresses: single loaded model, no server-side config
file, no CI, no packaging, no multimodal input, voice daemon not exercised in
CI or by automated tests.

---

## Phase 0 — Keep the repo healthy (days)

- [ ] Push the local commits to `origin` — the default branch is 20+ commits
      ahead of GitHub; that is the first data-loss risk in the project.
- [ ] CI (GitHub Actions), designed around the llama.cpp build cost —
      `llama-cpp-sys` compiles all of llama.cpp in `build.rs`, so every
      job pays ~10–20 min (CPU-only, 8-core runner) or worse:
      - The CUDA backend sits behind ciel-core's `cuda` feature, on by
        default so plain local `cargo build` keeps GPU support. CI hosts
        have no GPU, so every CI job passes `--no-default-features`
        (CPU-only); a weekly `cargo check` with defaults runs as a
        compile-only gate (CUDA toolkit present in the image, no exec).
      - Cache `target/` + `~/.cargo` keyed by rustc version + Cargo.lock
        hash (actions/cache), with ccache for the C++ half — the first
        run pays the build, incremental PRs reuse it.
      - PR job: `cargo fmt --check`, `cargo clippy -D warnings`,
        `cargo test --workspace` (model-gated e2e tests skip without
        `CIEL_TEST_MODEL`).
      - Nightly job: `make e2e` with a small cached GGUF (Qwen2.5-0.5B).
      - GPU e2e belongs on a self-hosted runner when one exists: sm_120
        needs CUDA ≥ 12.8 which GitHub-hosted images lag on — and that
        runner doubles as the release build box.
- [ ] `rust-toolchain.toml` pinning the MSRV so CI and local builds agree.
- [ ] Track the llama-cpp-rs fork: pin doc-comment already links the fork and
      revision; add a note on how to bump it (and why crates.io lags — LFM3
      support). Consider upstreaming the `cuda` feature work.

## Phase 1 — Server fundamentals (weeks 1–2)

- [ ] **Server config file (`ciel.toml`)** — `--config` flag; resolution order
      CLI flags > env > config file > built-in defaults, mirroring the CLI's
      config design. Keys: bind host/port, ctx size, gpu layers, threads,
      models dir, log level.
- [ ] **Auth token** — optional `--api-key` / `CIEL_API_KEY`; server binds
      0.0.0.0 by default for LAN/Tailscale, so anything beyond localhost needs
      a bearer-token check on all routes (OpenAI-style 401 envelope).
- [ ] **Model management API completion** — `DELETE /api/files/{path}` (with
      in-use guard), model metadata in listings (size, arch, context length
      from GGUF header), and `GET /api/config` for introspection.
- [ ] **Graceful degradation** — clear 503 + hint when a request targets a
      model that is not loaded; `--startup-model` load failure should not kill
      the server (serve empty, report via `/health`).

## Phase 2 — Multi-model & memory (weeks 3–4)

- [ ] **Multi-model hot-swap** — several models resident at once, addressed by
      name/path in `model` (currently one global model). Engine keeps the
      actor design: per-model engine instances behind a registry.
- [ ] **Memory budgeting** — configured VRAM/RAM budget with LRU eviction
      (`--max-loaded-gb`); `/v1/models` reports which are resident vs evicted.
- [ ] **Concurrency policy** — queued vs concurrent generation when N models
      share one GPU; document the chosen policy in the README.

## Phase 3 — CLI polish (weeks 3–5, parallel with 1–2)

- [x] **Session persistence & resume** — each conversation is one JSON file
      under `~/.local/share/ciel/sessions/` (override with
      `server.sessions_dir` / `--sessions-dir`, `--no-session-store` for
      memory-only); written atomically on every turn and reloaded at boot,
      so `ciel chat --session <id>` resumes exactly where it stopped.
      `ciel sessions` lists them (newest activity first), `ciel sessions
      --delete <id>` removes one. The `/api/sessions` REST surface gained
      `updated` ordering and id sanitization keeps crafted ids from
      escaping the directory.
- [ ] **Richer terminal rendering** — markdown-aware output (code blocks,
      lists, tables) using the existing warm-neutral palette; streaming stays
      byte-faithful (render on completed blocks, not mid-token).
- [ ] **REPL ergonomics** — rustyline completer for slash commands and
      `/model` file names; Ctrl-C cancels an in-flight generation without
      killing the REPL; `/stats` shows KV-cache hit rate.
- [ ] **Download resume** — `/api/download` continues partial files instead of
      restarting (Range requests; HF supports them).
- [ ] **Drop the Node runtime dependency (avatar)** — the avatar relay is a
      67-line WebSocket hub run via `npm run server`, and the page runs on the
      vite dev server; both force a Node install at runtime, against the
      zero-external-deps policy (Rust crates + nvidia-smi/driver-tier things
      only). Port both to Rust: relay as an axum `ws` route inside
      ciel-server (axum already carries the `ws` feature), page served as
      static assets from the same server — `vite build` stays a dev-time
      step. Target: `ciel assistant` needs nothing installed beyond the Rust
      toolchain to build and the NVIDIA driver for GPU.

## Phase 4 — Voice to usable (weeks 5–7)

- [ ] **Automated tests** — CI-runnable pipeline test: canned WAV in →
      transcript + reply text out, with the LLM stubbed (no model needed).
- [ ] **Latency instrumentation** — time-to-first-token per stage (VAD,
      STT, LLM, TTS) exposed via `ciel-voice status`; a `--profile` mode that
      logs stage timings.
- [ ] **Barge-in** — speech while TTS is playing cancels playback and the
      current generation (half-duplex → full-duplex).
- [ ] **Wake-word UX** — configurable wake phrase/model, beep/visual feedback,
      timeout after wake.
- [ ] **Avatar relay: activity hooks in the agent loop** — emit `activity`
      (`thinking` / `writing` / `using_tool` / `debugging`) from the server's
      agent loop (tool dispatch + streaming transitions) to the avatar relay,
      mirroring what `ciel-voice` already sends for `speaking` (commit
      6ddc218). Today only the voice side and the JS bridge/e2e emit these.
- [ ] **Importable avatars** — replace the hand-built anime renderer with an
      import mechanism: users bring their own avatar (third-party models/
      rigs) instead of us shipping studio art. Flow and options TBD.

## Phase 5 — Multimodal & ecosystem (month 3+)

- [ ] **Vision input** — LFM3-VL-class models: accept OpenAI-style image
      content arrays in `/v1/chat/completions` (currently string-only),
      image → processor → KV pipeline in ciel-core.
- [ ] **Embeddings for RAG** — the MiniLM file is already in the library:
      add a minimal `ciel embed` + local vector store so `ciel` can ground
      answers in user documents.
- [ ] **Packaging** — Dockerfile (multi-stage, CUDA and CPU variants),
      systemd unit, `make install` for release binaries; document
      `LD_LIBRARY_PATH`-free voice bundle (the 3 `.so` files) in the image.
- [ ] **Speculative decoding / sampling extras** — evaluate with the pinned
      llama.cpp; add `min_p`, DRY repetition penalty if the upstream sampler
      supports them cheaply.

## Coding agent (in progress)

The chat is the agent: model → tools → observe → model, looping
server-side so voice/CLI/avatar all watch the same run ("one brain").
There is no separate agent command and no step budget — a chat turn runs
the tool loop until the model stops calling tools, errors, or is canceled.

- [x] **A — the loop, server-side** — chat completions with `agent: true`
      run the tool loop (SSE typed events: `run_start`/`step`/`text`/
      `tool_call`/`tool_result`/`awaiting_approval`/`approval`/`done`/
      `error`), local-engine and remote-provider steps (agents can run on
      Studio's models through `[providers.*]`), approval pause/resume
      (`/v1/agent/runs/{id}/approve`), cancel (`DELETE /v1/agent/runs/{id}`),
      session recording.
- [x] **B — CLI renderer** — Claude-Code-style activity lines inline in the
      chat stream, y/n approval prompts, Ctrl-C cancels the run (not the REPL).
- [x] **C — write tools + policy** — `write_file`/`edit_file`/`run_bash` pause
      on the approval gate while reads run automatically (agent-root sandboxed,
      1 MiB cap). `run_bash` runs bash (sh fallback) with a root-contained
      `cwd`, a wall-clock timeout that kills the command, and a 32 KiB output
      cap; stdout/stderr and the exit code go back to the model.
- [x] **D — relay wiring** — the loop pushes activity cues (thinking /
      using_tool / writing / debugging / error / idle) to the avatar param
      relay through the voice crate's bridge, so the face watches agent work
      from any channel (CLI, page, voice). Enable with `[voice] avatar` in
      ciel.toml; no relay configured = silent no-op.
- [x] **E — web access** — `fetch_url` fetches an http(s) URL and returns it
      as readable text: HTML/XML is reduced to plain text (markup, script and
      style content, comments and entities handled), JSON/text pass through
      lossily. Streamed with a 1 MiB download cap, 64 KiB text cap, 5-redirect
      limit and 30 s timeout; read-only, so it runs without the approval gate.
      The model uses it to look up docs when local knowledge is not enough.

## Explicitly out of scope (for now)

- Cloud/multi-tenant features, user accounts, billing.
- A web UI — the CLI is the client; revisit only if the REPL's limits bite.
- Training or fine-tuning tooling.

## Working agreements

- Every phase ships with tests (unit, and e2e where the feature needs a real
  model) — no phase is "done" without CI-visible verification.
- Commits stay atomic and English-only; messy history gets squashed before
  moving on.
- Version bumps: 0.x minor per phase completion.
