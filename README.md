# ciel

Local AI, your way: load GGUF models on-device and serve an **OpenAI-compatible API** — or point any OpenAI client at a model running on another machine.

One Rust workspace, one engine (llama.cpp), planned UI for **Android / iOS / Windows / macOS / Linux**.

```
crates/
  ciel-core    # inference engine: actor thread owning the GGUF model, streaming GenEvents
  ciel-server  # OpenAI-compatible HTTP server (axum) + `ciel-get` model downloader
```

## Quick start (desktop)

Build needs: Rust (stable), `cmake`, a C/C++ compiler (clang/gcc), and `git`.
The first build compiles llama.cpp from source and can take a while.

```bash
# 1. Download a small model (~1 GB, Q4_K_M quant)
cargo run -p ciel-server --bin ciel-get -- \
  bartowski/Qwen2.5-1.5B-Instruct-GGUF Qwen2.5-1.5B-Instruct-Q4_K_M.gguf

# 2. Serve an OpenAI-compatible API on http://127.0.0.1:8080
cargo run -p ciel-server --release -- \
  --model models/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf \
  --ctx-size 4096
```

### Try it

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Halo! Siapa kamu?"}]}'

# streaming
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"messages":[{"role":"user","content":"Write a haiku about rust"}],"stream":true}'
```

Any OpenAI SDK works — just override the base URL:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="ciel")
resp = client.chat.completions.create(model="ciel", messages=[{"role":"user","content":"Hi"}])
print(resp.choices[0].message.content)
```

## Server options

| Flag | Default | Description |
|---|---|---|
| `--model` | — | Path to a GGUF file (required) |
| `--host` | `127.0.0.1` | Bind address (`0.0.0.0` to expose on LAN) |
| `--port` | `8080` | Bind port |
| `--ctx-size` | `2048` | Context window (tokens) |
| `--n-gpu-layers` | `0` | Layers to offload to GPU |
| `--threads` | auto | CPU threads |
| `--mlock` | off | Lock model in RAM |

## Endpoints

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (streaming SSE supported, `stream_options.include_usage`)
- `POST /v1/completions` (legacy raw completion)

Chat templates come from the GGUF metadata when present (Qwen/Llama-3/Mistral/Gemma...), with a ChatML fallback otherwise.

## Design notes

- `ciel-core` runs llama.cpp on a **dedicated actor thread** (`LlamaContext` borrows
  `LlamaModel`, so an actor + channels design is both correct and simple).
- Each request builds a fresh context → stateless, OpenAI-style; KV-cache reuse
  across turns is a planned optimization.
- The same `Engine` API will be consumed by the future Dioxus UI (mobile + desktop),
  so the core stays UI-agnostic.

## Roadmap

- [ ] Dioxus UI (chat playground, model manager, server toggle)
- [ ] Model library browser (Hugging Face search + quant picker)
- [ ] Android foreground-service server mode / iOS in-app server
- [ ] Multi-model hot-swap and KV-cache reuse
- [ ] Function/tool calling
