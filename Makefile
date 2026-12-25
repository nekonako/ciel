# Ciel — common tasks
#
#   Run `make help` for the full target list with descriptions.
#
# Everyday workflow:
#   make test          unit + integration tests (model-gated tests skip)
#   make e2e           full test suite against a real GGUF model
#   make smoke         boot the server, ping it with the CLI, tear down
#   make verify        test + e2e + headless voice selftest (full automated suite)
#   make doctor        pinned build env + cache stats (wiring self-check)
#
# Voice pipeline:
#   make voice-models    one-time download of the VAD + ASR + TTS models
#   make voice-selftest  headless pipeline test (TTS -> wav -> VAD -> ASR)
#   make voice-listen    one-shot mic transcript (LISTEN_SECS=10 to auto-stop)
#   make voice-run       full daemon (mic + speaker + wake word)
#   make voice-backend   daemon in backend mode: no local speaker, the
#                        avatar page is the audible output
#
# Avatar (packages/ciel-avatar):
#   make avatar-server   param relay on ws://127.0.0.1:8790 (foreground)
#   make avatar-dev      avatar page via vite (foreground)
#   make avatar-e2e      headless avatar e2e (spawns its own dev server)
#   make say SAY="..."   synthesize text; AVATAR=1 to also drive the relay
#
# Unified assistant (one command, lives in the `ciel` binary — no shell
# scripts; `make assistant*` are thin wrappers):
#   make assistant        boot server + voice bridge + avatar relay + page
#   make assistant-stop   stop the whole stack (pid/log files in run/assistant/)
#   make assistant-status show what is running
#

MODEL ?= models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
# "explicit" when the user pinned MODEL (command line / env), "auto" otherwise.
# auto -> serve/smoke/assistant open the interactive model picker (`ciel pick-model`).
MODEL_PICKED := $(if $(filter command line environment override,$(origin MODEL)),explicit,auto)
PORT ?= 8080
URL ?= http://127.0.0.1:$(PORT)
VOICE_MODELS ?= models/voice
# ASR model size: tiny | base | small | medium | large-v3 | turbo (int8).
# Bigger = better wake-word accuracy; `turbo` (whisper large-v3-turbo) is the
# best quality/speed trade-off. e.g. `make voice-models ASR_SIZE=turbo &&
# make voice-run ASR_SIZE=turbo`.
# "auto" (default) does not pin a size: the binary scans models/voice/asr and
# picks the best installed model (voice-models still needs an explicit size).
ASR_SIZE ?= auto
# Empty = auto (no CIEL_VOICE_ASR pin); otherwise "whisper-$(ASR_SIZE)-int8".
ASR_ENV = $(if $(filter auto,$(ASR_SIZE)),,CIEL_VOICE_ASR=whisper-$(ASR_SIZE)-int8)
# Only meaningful for voice-models (never with ASR_SIZE=auto).
ASR_DIR ?= $(VOICE_MODELS)/asr/whisper-$(ASR_SIZE)-int8
# ASR_DIR but auto-resolved to the first installed int8 model when ASR_SIZE=auto.
ASR_SEL_DIR ?= $(if $(filter auto,$(ASR_SIZE)),$(firstword $(wildcard $(VOICE_MODELS)/asr/*-int8)),$(ASR_DIR))
# Force the ASR language (e.g. en, id, ja); empty = auto-detect.
VOICE_LANG ?=
# Digital mic pre-amplification; raise (e.g. 6) if transcripts are noise tags.
MIC_GAIN ?= 1
TTS_DIR ?= $(VOICE_MODELS)/tts/default
KOKORO_DIR ?= $(VOICE_MODELS)/tts/kokoro
KOKORO_URL ?= https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/kokoro-int8-en-v0_19.tar.bz2
# The official kokoro tarball ships WITHOUT a lexicon, but sherpa-onnx >= 2.0
# requires one (espeak-ng-data is ignored). This IPA lexicon from the
# kokoro-multi-lang-v1_1 pack matches the v0_19 token space exactly.
KOKORO_LEXICON_URL ?= https://huggingface.co/csukuangfj/kokoro-multi-lang-v1_1/resolve/main/lexicon-us-en.txt
KWS_DIR ?= $(VOICE_MODELS)/kws
# Streaming wake-word (keyword spotting) model: zipformer zh-en 3M, ~5 MB int8.
KWS_URL ?= https://github.com/k2-fsa/sherpa-onnx/releases/download/kws-models/sherpa-onnx-kws-zipformer-zh-en-3M-2025-12-20.tar.bz2
VITS_BASE ?= https://huggingface.co/csukuangfj/vits-ljs/resolve/main
AVATAR_DIR ?= packages/ciel-avatar
RELAY_URL ?= ws://127.0.0.1:8790/
# `make say SAY="text here"` — optional: AVATAR=1 forwards to the relay.
SAY ?= halo, dunia
SAY_OUT ?=
LISTEN_SECS ?= 0
SHERPA_BASE ?= https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models

.DEFAULT_GOAL := help

# Speed up llama.cpp rebuilds: llama-cpp-sys compiles all of llama.cpp (and
# the CUDA backend with nvcc) from build.rs, which is the slow part of any
# feature/dependency change. cmake natively honours these launcher vars, so
# ccache caches the C++/CUDA objects without touching the build scripts.
# Degrades silently on machines without ccache; override with e.g.
# `make CMAKE_CUDA_COMPILER_LAUNCHER=`.
ifeq ($(shell command -v ccache 2>/dev/null),)
else
export CMAKE_CXX_COMPILER_LAUNCHER ?= ccache
export CMAKE_CUDA_COMPILER_LAUNCHER ?= ccache
endif

# Rust crates: ccache does NOT support rustc (every rustc call is counted as
# "called for link" and passed through). sccache is the right tool here; use
# it when installed. Override: `make RUSTC_WRAPPER=` to disable.
ifeq ($(shell command -v sccache 2>/dev/null),)
else
export RUSTC_WRAPPER ?= sccache
endif

# --- Pinned build environment ------------------------------------------------
# Everything below used to be hand-exported per invocation; forgetting one
# caused real damage: a differing TMPDIR re-hashed the entire ccache, the
# uncapped parallelism OOM'd the box (16x cicc next to llama-server), and a
# stray sandbox rustc busted every cargo fingerprint (full rebuild). They
# live here now so every `make <target>` is self-contained. All overridable
# from the command line, e.g. `make test CMAKE_BUILD_PARALLEL_LEVEL=8`.

# $HOME (and pre-set CCACHE_DIR/TMPDIR) can be remapped by agent shells to
# sandbox paths — `make doctor` caught exactly that: a bare `make` silently
# pointed at an empty cache dir and a foreign TMPDIR, re-hashing everything.
# Derive the real home from the passwd database instead, and FORCE the
# machine-critical paths so a polluted environment can never win. Command
# line still overrides everything (`make test TMPDIR=/var/tmp`).
REAL_HOME ?= $(shell getent passwd $$(id -un) 2>/dev/null | cut -d: -f6)
REAL_HOME := $(if $(REAL_HOME),$(REAL_HOME),$(HOME))

# Cache storage, forced to the real user's dirs.
export CCACHE_DIR := $(REAL_HOME)/.ccache
export SCCACHE_DIR := $(REAL_HOME)/.cache/sccache

# ccache hashes TMPDIR into its lookup keys — a differing TMPDIR between
# invocations invalidates the ENTIRE cache. Always the same one, forced.
export TMPDIR := /tmp

# Parallelism cap for the cmake/ninja build of llama.cpp. llama-cpp-sys'
# build.rs defaults to every core; the fattn template TUs need ~1 GiB each
# and OOM the box next to llama-server. 4 is proven safe — raise it when
# the GPU is free (make test CMAKE_BUILD_PARALLEL_LEVEL=8).
export CMAKE_BUILD_PARALLEL_LEVEL ?= 4

# The user's rustup toolchain, never a stray system/sandbox rustc: a
# different rustc version invalidates every cargo fingerprint (full rebuild).
# Only when ~/.rustup exists, so other machines keep their own setup.
ifneq ($(wildcard $(REAL_HOME)/.rustup),)
export RUSTUP_HOME := $(REAL_HOME)/.rustup
export CARGO_HOME := $(REAL_HOME)/.cargo
export PATH := $(REAL_HOME)/.cargo/bin:$(PATH)
endif

# CUDA arch for the llama.cpp backend. Without this, the cmake fallback
# compiles fatbins for EVERY GPU (sm_75..sm_121), which dominates release
# build time. The fork's build.rs forwards CMAKE_* env vars to cmake, so
# pinning the arch here is enough. RTX 5070 Ti = compute 12.0 -> 120a.
# Override: `make CUDA_ARCH=89` (older GPU), `make CUDA_ARCH=` (llama.cpp
# default: all arches, e.g. for redistributable binaries).
# Always export, even when empty: .cargo/config.toml pins 120a via [env] so
# that raw cargo invocations can never fall back to the fatbin default. An
# empty export (`make CUDA_ARCH=`) counts as "set" for cargo's [env], which
# then stays out of the way - that is what keeps the fatbin hatch working.
CUDA_ARCH ?= 120a
export CMAKE_CUDA_ARCHITECTURES := $(CUDA_ARCH)

# GPU=0 hides the GPU from every target (CUDA_VISIBLE_DEVICES=), forcing
# CPU-only inference. Use when the GPU is busy with something else — even
# n_gpu_layers=0 needs a small CUDA scratch buffer for the compute graph,
# which fails with "out of memory" on a crowded GPU. Example: make smoke GPU=0
GPU ?= 1
ifeq ($(GPU),0)
export CUDA_VISIBLE_DEVICES :=
endif

.PHONY: help doctor test check e2e smoke verify release serve get models cli run \
       voice voice-selftest voice-selftest-llm voice-models kws-models voice-status voice-listen voice-run voice-backend voice-doctor say \
       avatar-install avatar-server avatar-dev avatar-e2e \
       assistant assistant-stop assistant-status

help: ## Show this help
	@awk 'BEGIN{FS=":.*?## "}; /^[a-zA-Z_-]+:.*?## /{printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}' $(MAKEFILE_LIST) | sort

doctor: ## Show the pinned build environment + cache stats (wiring self-check)
	@echo "rustc:                   $$(rustc --version 2>/dev/null || echo MISSING)"
	@echo "cargo:                   $$(cargo --version 2>/dev/null || echo MISSING)"
	@echo "RUSTUP_HOME:             $$RUSTUP_HOME"
	@echo "CARGO_HOME:              $$CARGO_HOME"
	@echo "CCACHE_DIR:              $$CCACHE_DIR"
	@echo "SCCACHE_DIR:             $$SCCACHE_DIR"
	@echo "TMPDIR:                  $$TMPDIR"
	@echo "CMAKE_BUILD_PARALLEL_LEVEL: $$CMAKE_BUILD_PARALLEL_LEVEL"
	@echo "CMAKE_CUDA_ARCHITECTURES:   $$CMAKE_CUDA_ARCHITECTURES"
	@echo "RUSTC_WRAPPER:           $$RUSTC_WRAPPER"
	@echo "CUDA/CXX launcher:       $$CMAKE_CUDA_COMPILER_LAUNCHER / $$CMAKE_CXX_COMPILER_LAUNCHER"
	@if command -v ccache >/dev/null; then ccache -s | grep -E "Cacheable|Hits:|Misses:|Cache size"; else echo "ccache: not installed"; fi
	@if command -v sccache >/dev/null; then timeout 5 sccache --show-stats 2>/dev/null | grep -E "Compile requests executed|Cache hits |Cache misses |hits rate" || echo "sccache: server not running"; else echo "sccache: not installed"; fi

# `make test` hides the GPU by default: the unit/integration tests never need
# a device, and a test process that initializes the CUDA driver intermittently
# SIGSEGVs during driver teardown *after* every test passed (ggml-cuda shutdown
# racing process exit — "CUDA error: driver shutting down"). Set TEST_GPU=1 to
# run them with the GPU visible (e.g. CIEL_TEST_MODEL=... make test TEST_GPU=1).
TEST_GPU ?= 0
test: ## Unit + integration tests (model-gated tests skip; CPU-only unless TEST_GPU=1)
	@if [ "$(TEST_GPU)" = "1" ]; then \
	  cargo test --workspace; \
	else \
	  CUDA_VISIBLE_DEVICES= cargo test --workspace; \
	fi

check: ## cargo check across the workspace (all targets)
	cargo check --workspace --all-targets

e2e: ## Full test suite against a real GGUF model (MODEL=... to override; see 'make models')
	@test -f $(MODEL) || { echo "missing model: $(MODEL) — run 'make models' to list local models, then: make e2e MODEL=<path>"; exit 1; }
	CIEL_TEST_MODEL=$(MODEL) cargo test --workspace -- --test-threads=1

smoke: release ## Boot the server, roundtrip it through the CLI, tear down (picks a model interactively; GPU=0 for CPU-only)
	@model=$$(./target/release/ciel pick-model "$(MODEL)" $(MODEL_PICKED)) || exit 1; \
	set -e; \
	./target/release/ciel-server --model "$$model" --port $(PORT) & SERVER=$$!; \
	trap 'kill $$SERVER 2>/dev/null; wait $$SERVER 2>/dev/null || true' EXIT; \
	echo "[smoke] waiting for $(URL)/health"; \
	for i in $$(seq 1 60); do curl -sf $(URL)/health >/dev/null 2>&1 && break; sleep 1; done; \
	curl -sf $(URL)/health >/dev/null || { echo "[smoke] server never became healthy"; exit 1; }; \
	./target/release/ciel -u $(URL) test; \
	./target/release/ciel -u $(URL) chat "Reply with the single word: OK" --no-stream

verify: test e2e voice-selftest ## Full automated suite: unit + e2e + voice selftest

release: ## Build optimized binaries (server + CLI). GPU=1 adds CUDA (Linux only)
	cargo build --release -p ciel-server -p ciel-cli $(if $(filter 1,$(GPU)),--features ciel-core/cuda,)

serve: release ## Run the server — interactive model picker (MODEL=... to skip it, PORT=... to change port)
	@model=$$(./target/release/ciel pick-model "$(MODEL)" $(MODEL_PICKED)) || exit 1; \
	echo "[ciel] model: $$model"; \
	./target/release/ciel-server --model "$$model" --port $(PORT)

models: ## List local GGUF models with their sizes
	@find -L models -type f -name '*.gguf' ! -path 'models/voice/*' -exec du -hL -- {} + | sort -k2

get: ## Download a model from Hugging Face (REPO=... FILE=...)
	@{ [ -n "$(REPO)" ] && [ -n "$(FILE)" ]; } || { echo "usage: make get REPO=<hf-repo> FILE=<file.gguf> — e.g. make get REPO=unsloth/SmolLM2-135M-Instruct-GGUF FILE=SmolLM2-135M-Instruct-Q4_K_M.gguf"; exit 1; }
	@test -x ./target/release/ciel-get || $(MAKE) release
	./target/release/ciel-get $(REPO) $(FILE)

cli: ## Build the terminal client (debug)
	cargo build -p ciel-cli

run: cli ## Build the CLI and start an interactive chat
	./target/debug/ciel

# ---------- voice (crates/ciel-voice) ----------

voice: ## Build the voice daemon + CLI (debug)
	cargo build -p ciel-voice

voice-models: ## One-time model download (ASR_SIZE=tiny|base|small|medium|large-v3|turbo): VAD + whisper int8 + vits-ljs TTS
	@if [ "$(ASR_SIZE)" = "auto" ]; then echo "voice-models: pick a size, e.g. make voice-models ASR_SIZE=turbo (tiny|base|small|medium|large-v3|turbo)"; exit 1; fi
	@mkdir -p $(VOICE_MODELS)/vad $(ASR_DIR)
	@if [ ! -f $(VOICE_MODELS)/vad/silero_vad.onnx ]; then \
	  echo "[voice-models] downloading silero_vad.onnx"; \
	  curl -L --retry 3 -o $(VOICE_MODELS)/vad/silero_vad.onnx $(SHERPA_BASE)/silero_vad.onnx; \
	fi
	@if [ ! -f $(ASR_DIR)/decoder-int8.onnx ]; then \
	  echo "[voice-models] downloading sherpa-onnx-whisper-$(ASR_SIZE) (int8)"; \
	  tmp=$(ASR_DIR).dl-tmp; \
	  rm -rf "$$tmp"; mkdir -p "$$tmp"; \
	  curl -L --retry 3 -o "$$tmp/whisper-$(ASR_SIZE).tar.bz2" $(SHERPA_BASE)/sherpa-onnx-whisper-$(ASR_SIZE).tar.bz2; \
	  tar -xjf "$$tmp/whisper-$(ASR_SIZE).tar.bz2" -C "$$tmp"; \
	  enc=$$(find "$$tmp" -name '*encoder*int8*.onnx' | head -1); \
	  dec=$$(find "$$tmp" -name '*decoder*int8*.onnx' | head -1); \
	  tok=$$(find "$$tmp" -name '*tokens.txt' | head -1); \
	  { [ -n "$$enc" ] && [ -n "$$dec" ] && [ -n "$$tok" ]; } || { echo "[voice-models] unexpected tarball layout"; rm -rf "$$tmp"; exit 1; }; \
	  cp "$$enc" $(ASR_DIR)/encoder-int8.onnx; \
	  cp "$$dec" $(ASR_DIR)/decoder-int8.onnx; \
	  cp "$$tok" $(ASR_DIR)/tokens.txt; \
	  rm -rf "$$tmp"; \
	fi
	@if [ ! -f $(TTS_DIR)/vits-ljs.onnx ]; then \
	  echo "[voice-models] downloading vits-ljs TTS (fp32, ~110 MB)"; \
	  mkdir -p $(TTS_DIR); \
	  curl -L --retry 3 -o $(TTS_DIR)/vits-ljs.onnx $(VITS_BASE)/vits-ljs.onnx; \
	  curl -L --retry 3 -o $(TTS_DIR)/tokens.txt $(VITS_BASE)/tokens.txt; \
	  curl -L --retry 3 -o $(TTS_DIR)/lexicon.txt $(VITS_BASE)/lexicon.txt; \
	fi
	@if [ ! -f $(KOKORO_DIR)/voices.bin ]; then \
	  echo "[voice-models] installing kokoro TTS (int8, ~98 MB) — auto-preferred over vits-ljs"; \
	  tmp=$(KOKORO_DIR).dl-tmp; rm -rf "$$tmp"; mkdir -p "$$tmp"; \
	  curl -L --retry 3 -o "$$tmp/kokoro.tar.bz2" $(KOKORO_URL); \
	  tar -xjf "$$tmp/kokoro.tar.bz2" -C "$$tmp"; \
	  src=$$(find "$$tmp" -type d -name 'kokoro*' | head -1); \
	  { [ -n "$$src" ] && [ -f "$$src/voices.bin" ] && [ -f "$$src/tokens.txt" ]; } || { echo "[voice-models] unexpected kokoro tarball layout"; rm -rf "$$tmp"; exit 1; }; \
	  mkdir -p $(KOKORO_DIR); cp -r "$$src"/. $(KOKORO_DIR)/; rm -rf "$$tmp"; \
	fi
	@if [ ! -f $(KOKORO_DIR)/dict/lexicon-us-en.txt ]; then \
	  echo "[voice-models] fetching kokoro lexicon (required by sherpa-onnx >= 2.0)"; \
	  mkdir -p $(KOKORO_DIR)/dict; \
	  curl -L --retry 3 -o $(KOKORO_DIR)/dict/lexicon-us-en.txt $(KOKORO_LEXICON_URL); \
	fi
	# "ciel" (pronounced /siːl/) is OOV in the stock lexicon, so kokoro skips it
	# and she can never say her own name. Alias it to the "seel" pronunciation.
	@grep -q '^ciel ' $(KOKORO_DIR)/dict/lexicon-us-en.txt 2>/dev/null || \
	  printf 'ciel s ˈ i ᵊ l\n' >> $(KOKORO_DIR)/dict/lexicon-us-en.txt
	@if [ ! -f $(KWS_DIR)/tokens.txt ]; then \
	  echo "[voice-models] installing kws wake-word model (zipformer zh-en 3M)"; \
	  $(MAKE) --no-print-directory kws-models; \
	fi
	@echo "[voice-models] done: vad + asr + tts + kws under $(VOICE_MODELS)/"

kws-models: ## Install the streaming wake-word (KWS) model under $(KWS_DIR)
	@mkdir -p $(KWS_DIR)
	@tmp=$(KWS_DIR).dl-tmp; rm -rf "$$tmp"; mkdir -p "$$tmp"; \
	echo "[kws-models] downloading $(KWS_URL)"; \
	curl -L --retry 3 -o "$$tmp/kws.tar.bz2" $(KWS_URL); \
	tar -xjf "$$tmp/kws.tar.bz2" -C "$$tmp"; \
	src=$$(find "$$tmp" -type d -name 'sherpa-onnx-kws-*' | head -1); \
	enc=$$(find "$$src" -name 'encoder*chunk-16*int8*.onnx' | head -1); \
	dec=$$(find "$$src" -name 'decoder*chunk-16*.onnx' | head -1); \
	jo=$$(find "$$src" -name 'joiner*chunk-16*int8*.onnx' | head -1); \
	{ [ -n "$$enc" ] && [ -n "$$dec" ] && [ -n "$$jo" ] && [ -f "$$src/tokens.txt" ] && [ -f "$$src/en.phone" ]; } || { echo "[kws-models] unexpected tarball layout under $$src"; rm -rf "$$tmp"; exit 1; }; \
	cp "$$enc" $(KWS_DIR)/encoder-int8.onnx; \
	cp "$$dec" $(KWS_DIR)/decoder.onnx; \
	cp "$$jo" $(KWS_DIR)/joiner-int8.onnx; \
	cp "$$src/tokens.txt" $(KWS_DIR)/tokens.txt; \
	cp "$$src/en.phone" $(KWS_DIR)/en.phone; \
	rm -rf "$$tmp"; \
	echo "[kws-models] installed: encoder-int8.onnx decoder.onnx joiner-int8.onnx tokens.txt en.phone -> $(KWS_DIR)/"


voice-selftest: voice ## Headless pipeline test: TTS -> wav -> VAD -> ASR (no mic)
	@for f in $(VOICE_MODELS)/vad/silero_vad.onnx $(ASR_SEL_DIR)/encoder-int8.onnx $(ASR_SEL_DIR)/tokens.txt $(VOICE_MODELS)/tts/default/tokens.txt; do \
	  [ -f $$f ] || { echo "missing $$f — run: make voice-models (and check tts/default)"; exit 1; }; \
	done; \
	ls $(VOICE_MODELS)/tts/default/*.onnx >/dev/null 2>&1 || { echo "no .onnx model in $(VOICE_MODELS)/tts/default"; exit 1; }
	./target/debug/ciel-voice selftest --models-dir $(VOICE_MODELS) $(if $(WAKE_WORD),--wake-word $(WAKE_WORD))

voice-selftest-llm: voice ## Selftest plus the full loop: LLM answer -> TTS (MODEL=...)
	@test -f $(MODEL) || { echo "missing model: $(MODEL)"; exit 1; }
	./target/debug/ciel-voice selftest --models-dir $(VOICE_MODELS) --model $(MODEL)

voice-status: voice ## Query a running voice daemon over its WebSocket
	./target/debug/ciel-voice status

voice-listen: voice ## One-shot mic transcript (LISTEN_SECS=N to auto-stop; ASR_SIZE/VOICE_LANG/MIC_GAIN also apply)
	$(ASR_ENV) ./target/debug/ciel-voice listen --models-dir $(VOICE_MODELS) --duration $(LISTEN_SECS) $(if $(strip $(VOICE_LANG)),--language $(VOICE_LANG)) --mic-gain $(MIC_GAIN)

# The daemon's brain is the server (one model instance, shared "ciel"
# session): --server-url wires it in. Override with e.g.
# VOICE_EXTRA="--server-url http://127.0.0.1:9090 --ws-port 8770".
VOICE_EXTRA ?= --server-url $(URL) --avatar
voice-run: voice ## Full voice daemon: mic + speaker + wake word (brain via ciel-server; ASR_SIZE/VOICE_LANG/MIC_GAIN also apply)
	$(ASR_ENV) ./target/debug/ciel-voice run --models-dir $(VOICE_MODELS) $(if $(strip $(VOICE_LANG)),--language $(VOICE_LANG)) --mic-gain $(MIC_GAIN) $(VOICE_EXTRA)

# Thin daemon: NO local whisper/VAD/KWS — the server's /voice endpoint owns
# dumb pipe: NO local models at all — mic -> server /voice, the server runs
# VAD + wake + ASR + LLM + TTS and streams synthesized audio back. BRAIN_URL
# may point at a remote server (e.g. over an SSH tunnel).
BRAIN_URL ?= $(URL)
BRIDGE_EXTRA ?= --avatar
voice-bridge: voice ## Dumb bridge: mic -> server /voice, server audio -> speaker (no local models)
	./target/debug/ciel-voice bridge --server-url $(BRAIN_URL) --mic-gain $(MIC_GAIN) $(if $(strip $(BRIDGE_EXTRA)),$(BRIDGE_EXTRA),--no-speaker)

# Backend mode: no local speaker — the avatar page (fed by the relay) plays
# every reply, so voice+page never double up and split setups can put all
# audio on one machine. Default relay is ws://127.0.0.1:8790/; override with
# e.g. VOICE_EXTRA="--avatar ws://192.168.1.10:8790/".
voice-backend: voice ## Voice daemon, backend mode: no local speaker, the avatar page plays audio
	$(ASR_ENV) ./target/debug/ciel-voice run --models-dir $(VOICE_MODELS) $(if $(strip $(VOICE_LANG)),--language $(VOICE_LANG)) --mic-gain $(MIC_GAIN) --no-speaker $(if $(strip $(VOICE_EXTRA)),$(VOICE_EXTRA),--avatar ws://127.0.0.1:8790/)

# Doctor for split setups (voice/avatar on one machine, server on another,
# e.g. over an SSH tunnel): checks voice assets + mic/speaker devices (with a
# live silence probe) and does a real chat round-trip against the server URL.
# Override with e.g. VOICE_DOCTOR_EXTRA="--server-url http://192.168.1.10:8080".
VOICE_DOCTOR_EXTRA ?= --server-url $(URL)
voice-doctor: voice ## Doctor: voice assets + mic/speaker devices + server round-trip
	$(ASR_ENV) ./target/debug/ciel-voice doctor --models-dir $(VOICE_MODELS) $(VOICE_DOCTOR_EXTRA)

# ---------- unified assistant ----------

# The whole stack is managed natively by `ciel assistant` (builds what is
# missing, picks a model interactively, pid/log files in run/assistant/).
# These targets are thin wrappers so the old muscle memory keeps working.
# ASSISTANT_GPU=0/1 overrides the GPU auto-detect.
assistant: release ## Boot the whole stack: server + voice bridge + avatar relay + page
	@./target/release/ciel assistant $(if $(strip $(ASSISTANT_GPU)),--gpu $(ASSISTANT_GPU),) --port $(PORT) --voice-models $(VOICE_MODELS) $(if $(filter command line environment override,$(origin MODEL)),--model $(MODEL),)
assistant-stop: ## Stop everything `make assistant` started
	@./target/release/ciel assistant stop
assistant-status: ## Show the assistant stack status
	@./target/release/ciel assistant status

say: voice ## Synthesize text: make say SAY="halo dunia" [SAY_OUT=x.wav] [AVATAR=1]
	./target/debug/ciel-voice say "$(SAY)" --models-dir $(VOICE_MODELS) \
	  $(if $(SAY_OUT),--out $(SAY_OUT),) \
	  $(if $(AVATAR),--avatar $(RELAY_URL),)

# ---------- avatar (packages/ciel-avatar) ----------

avatar-install: ## Install npm dependencies for the avatar package
	@test -d $(AVATAR_DIR)/node_modules || (cd $(AVATAR_DIR) && \
	  if [ -f package-lock.json ]; then npm ci; else npm install; fi)

avatar-server: ## Avatar param relay, foreground (ws://127.0.0.1:8790)
	$(MAKE) avatar-install
	cd $(AVATAR_DIR) && npm run server

avatar-dev: ## Avatar page via vite, foreground
	$(MAKE) avatar-install
	cd $(AVATAR_DIR) && npm run dev

avatar-e2e: ## Headless avatar e2e (spawns its own vite + relay, screenshots)
	$(MAKE) avatar-install
	@set -e; \
	cd $(AVATAR_DIR); \
	npm run dev >/tmp/ciel-avatar-dev.log 2>&1 & DEV=$$!; \
	trap 'kill $$DEV 2>/dev/null; wait $$DEV 2>/dev/null || true' EXIT; \
	for i in $$(seq 1 30); do curl -sf http://127.0.0.1:5173/ >/dev/null 2>&1 && break; sleep 1; done; \
	curl -sf http://127.0.0.1:5173/ >/dev/null || { echo "[avatar-e2e] vite never came up on :5173"; exit 1; }; \
	npm run test:e2e
