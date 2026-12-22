# Ciel — common tasks
#
#   make test     unit + integration tests (model-gated tests skip)
#   make e2e      full test suite against a real GGUF model
#   make release  build optimized binaries
#   make serve    run the server (MODEL=... to override)
#   make get      download a model from Hugging Face (REPO=... FILE=...)
#   make serve-web  run the Dioxus web UI, reachable on the LAN/tailnet
#

MODEL ?= models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf
WEB_PORT ?= 8090
WEB_ADDR ?= 0.0.0.0

.PHONY: test check e2e release serve get serve-web

test:
	cargo test --workspace

check:
	cargo check --workspace --all-targets

e2e:
	CIEL_TEST_MODEL=$(MODEL) cargo test --workspace -- --test-threads=1

release:
	cargo build --release -p ciel-server

serve: release
	./target/release/ciel-server --model $(MODEL)

get:
	./target/release/ciel-get $(REPO) $(FILE)

serve-web:
	dx serve --package ciel-app --platform web --port $(WEB_PORT) --addr $(WEB_ADDR) --open false
