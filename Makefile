# Ciel — common tasks
#
#   make test     unit + integration tests (model-gated tests skip)
#   make e2e      full test suite against a real GGUF model
#   make release  build optimized binaries (server + CLI)
#   make serve    run the server (MODEL=... to override)
#   make get      download a model from Hugging Face (REPO=... FILE=...)
#   make cli      build the terminal client (debug)
#   make run      build the CLI and start an interactive chat
#

MODEL ?= models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf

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

.PHONY: test check e2e release serve get cli run

test:
	cargo test --workspace

check:
	cargo check --workspace --all-targets

e2e:
	CIEL_TEST_MODEL=$(MODEL) cargo test --workspace -- --test-threads=1

release:
	cargo build --release -p ciel-server -p ciel-cli

serve: release
	./target/release/ciel-server --model $(MODEL)

get:
	./target/release/ciel-get $(REPO) $(FILE)

cli:
	cargo build -p ciel-cli

run: cli
	./target/debug/ciel
