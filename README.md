# ciel

Local-first AI server in Rust: load a GGUF model and serve an **OpenAI-compatible API** from it, or point any OpenAI client at a model running elsewhere.

The engine (`ciel-core`) is a pure-Rust wrapper around [llama.cpp](https://github.com/ggml-org/llama.cpp) — no Python, no Electron. The terminal client (`ciel-cli`, the `ciel` binary)
is a native client over the OpenAI-compatible API and the server's model-management endpoints; the core stays embeddable later via FFI.

## Crates

| Crate          | Role                                                                 |
| -------------- | -------------------------------------------------------------------- |
| `ciel-core`    | Inference engine: model loading, streaming chat, embeddings, GGUF chat templates. Actor-thread design: safe to drive from any UI/thread. |
| `ciel-server`  | OpenAI-compatible HTTP server (axum) + `ciel-get` model downloader.  |
| `ciel-voice`   | Local voice daemon: mic -> VAD -> wake word -> STT -> LLM -> TTS -> speaker (sherpa-onnx + `ciel-core`), with WebSocket control. |

## Quick start

The `ciel` binary is the single front door — server lifecycle, model
lifecycle, and chat all live in it:

```bash
ciel start    # builds if needed, starts the server detached, opens the
              # model picker when no model is pinned (a numbered list)
ciel chat     # or just type `ciel` — offers to start the server if none runs,
              # `ciel pull` (no args) is the guided download funnel
ciel stop     # graceful; `ciel status` shows pid, model, ctx, VRAM, log path
```

Under the hood it is a client/server pair; you can also drive the pieces
directly:

```bash
# 1. download a small model (< 1 GB) — any GGUF works
./target/debug/ciel-get bartowski/Qwen2.5-0.5B-Instruct-GGUF Qwen2.5-0.5B-Instruct-Q4_K_M.gguf

# 2. serve it (either pass the model up front...
./target/debug/ciel-server --model models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf --ctx-size 2048

# ...or start empty and load models at runtime (the CLI's `ciel pull` +
# `ciel load` do exactly this: download via /api/download, run via /api/load):
./target/debug/ciel-server --ctx-size 2048
curl -X POST http://127.0.0.1:8080/api/load -d '{"file":"Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"}'

# 3. talk to it like OpenAI
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Halo!"}],"stream":true}'
```

Or with any OpenAI SDK:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
r = client.chat.completions.create(model="local", messages=[{"role": "user", "content": "Hi"}])
print(r.choices[0].message.content)
```

## Single config file

Everything lives in one `ciel.toml` (see the commented template in the repo
root). Search order: `--config <path>` → `./ciel.toml` →
`~/.config/ciel/config.toml`. Precedence for every setting:
**CLI flag → ciel.toml → built-in default**, so with a filled-in `ciel.toml`
both binaries need no arguments at all:

```bash
ciel-server          # model, port, voice settings — all from [server]
ciel-voice bridge    # server URL, devices, wake word — all from [voice]
```

## Terminal client (`ciel-cli`)

The `ciel` binary is a native chat client for the server — or for any
OpenAI-compatible endpoint reachable over HTTP.

```bash
ciel                         # interactive chat (no arguments needed)
ciel "explain KV caching"    # one-shot question, streamed answer
echo "summarize this" | ciel # pipe-friendly: answer on stdout, stats on stderr
ciel "..." --no-stream       # single JSON response instead of streaming

ciel test                    # connectivity + loaded model + library size
ciel models                  # the model currently loaded
ciel ls                      # GGUF files in the server's models directory
ciel load <file>             # load a model — bare name, ls path, or `org/repo file.gguf`
ciel unload                  # free the loaded model

ciel sessions                # conversations stored on the server (survive restarts)
ciel sessions --delete <id>  # drop one stored session
ciel chat --session <id>     # resume a stored conversation

ciel hub <query>             # search Hugging Face for GGUF models (--page N)
ciel files <repo>            # list a repository's GGUF files
ciel pull                    # guided funnel: search -> pick repo -> pick file
                             #   -> download -> auto-load
ciel pull <repo> [file]      # download through the server (omit file to pick)

ciel start [--model F]       # server lifecycle: build if needed, start detached
                             #   (pidfile + log in run/assistant/server.*)
ciel stop                    # stop the server `ciel start` spawned
ciel status                  # running/stopped, pid, model, ctx, VRAM, log tail hint
ciel pick-model              # interactive picker: local models directory +
                             #   remote-provider models (numbered list,
                             #   active entry highlighted)

ciel assistant               # the whole stack in one command: server + voice
                             #   bridge + avatar relay + page
ciel assistant status|stop   # inspect / stop that stack
ciel setup voice             # guided voice assets: pick an ASR size with
                             #   plain-language presets, download, done

ciel config                  # show the effective configuration and its sources
ciel config set <key> <val>  # url | model | system | temperature | max_tokens
ciel config get <key>
ciel config unset <key>
```

In the interactive chat: `/help`, `/clear`, `/model [file]`, `/save [path]`,
`/stats`, `/quit` (or Ctrl-D). A line ending with `\` continues the message.

Configuration resolves from `-u/--url`, then the `CIEL_*` environment
variables, then `~/.config/ciel/config.json` (set `CIEL_CONFIG` to use a
different file).

## Server options

```
--model <PATH>          GGUF model file to load at startup (optional; also loadable later via POST /api/load)
--host <ADDR>           bind address (default 0.0.0.0 — all interfaces, reachable via LAN/Tailscale)
--port <N>              bind port (default 8080)
--ctx-size <N>          context window (default 2048)
--n-gpu-layers <N>      layers to offload to GPU (default 0 = CPU; use -1/all for full offload)
--threads <N>           CPU threads (default: auto)
--mlock                 lock model in RAM (avoid swap)
```

## API

- `GET /health` — liveness probe
- `GET /v1/models` — list the loaded model plus every remote-provider model
  (remote ids carry a `provider/` prefix and a `provider` field)
- `POST /v1/chat/completions` — chat, streaming (SSE) and non-streaming
- `POST /v1/completions` — legacy raw-text completions (no chat template)
- `POST /v1/embeddings` — embedding vectors for one or many strings

Supported request fields: `model`, `messages`, `temperature`, `top_p`, `top_k`, `seed`,
`stop` (string or array; matched sequences are trimmed from the output — OpenAI semantics),
`max_tokens` / `max_completion_tokens`, `frequency_penalty`, `presence_penalty`,
`repeat_penalty` (Ciel/Ollama extension), `stream`, `stream_options.include_usage`,
`n`, `response_format` (`json_object` / `json_schema` via GBNF grammar-constrained
decoding), `tools` + `tool_choice` (`none`/`auto`/`required`/forced function — the model
replies with a `tool_calls` message in the OpenAI envelope).

Error responses always use the OpenAI envelope: `{"error": {"message", "type", "code"}}`.

## Remote providers

ciel can serve chat requests from **remote OpenAI-compatible backends** — e.g.
an Unsloth Studio that already holds a model in RAM, so the app attaches to it
instead of loading a second copy (the same config shape works for ollama, vLLM,
LM Studio, OpenRouter, …). Configure them in `ciel.toml`:

```toml
[provider]
# default = "studio"   # serve model-less requests while nothing is loaded locally

[providers.studio]
base_url = "http://127.0.0.1:8888/v1"
api_key_env = "UNSLOTH_API_KEY"   # never commit the key; export it before start
model = "unsloth/Qwen4-35B-A3B-GGUF"
```

Routing (first match wins):

1. a request's `model` equal to a remote model id as listed by the provider's
   `/models` endpoint — Studio ids work verbatim (`unsloth/Qwen4-35B-A3B-GGUF`);
2. a `model` starting with `<provider>/` — the remainder is the remote model id;
3. no model named + `[provider] default` set + the local engine idle → the
   default provider serves it.

Everything else stays local: the local engine always wins when it has a model
loaded, shared sessions record remote turns exactly like local ones, and the
Remote models appear in every model picker — `/model` in chat, `ciel start`,
`ciel assistant`, `ciel pick-model` — right after the local files, in one
numbered sequence. Picking a remote model at boot starts the server with
`--no-model` (it skips the `model` startup entry in `ciel.toml`, so the brain
stays empty and nothing local shadows the choice); the selection is remembered
as the preferred model. Picking one there (or `/model studio/<id>` directly) makes
it the session model; at boot the choice is remembered as the preferred model,
so `ciel chat` uses it without loading anything locally. Tool calls pass through natively —
remote backends speak OpenAI `tool_calls`, no grammar needed.

## Split setup: voice/avatar on one machine, server on another

The voice pipeline and the avatar page only need `ciel-server` reachable over
HTTP (CORS is open, so the page can talk to a forwarded server directly).
Start the server on the PC (`make serve`), then tunnel its port from the
laptop:

```bash
ssh -N -L 8080:127.0.0.1:8080 user@pc
```

On the laptop (after `make voice-models` + a TTS model, and building
`ciel-voice`), diagnose in one command:

```bash
./target/debug/ciel-voice doctor --server-url http://127.0.0.1:8080
# voice assets, mic/speaker devices (with a live silence probe — catches the
# macOS microphone-permission trap), and a real chat round-trip through the
# tunnel
```

Then check what the ASR actually hears when you say the wake word:

```bash
./target/debug/ciel-voice listen
```

Wake words match **exactly** after case/punctuation normalisation, and ASR
spellings of unusual names vary between mics and languages. If `listen` shows
the wake word arriving as something else (`seal`, `cell`, …), add that
spelling as an extra wake word:

```bash
./target/debug/ciel-voice run --server-url http://127.0.0.1:8080 --avatar \
    --wake-word ciel --wake-word seal
```

Every heard utterance is logged at info level (`heard utterance …`) so the
daemon's terminal always shows whether the mic/VAD/ASR produced anything.

## Development

```bash
make test    # unit + integration tests (model-gated tests skip without a model)
make e2e     # full suite against a real model (needs the GGUF in models/)
make check   # fast type check
make release # optimized build
make serve   # release build + serve default model
```

Model-gated tests read `CIEL_TEST_MODEL=/path/to/model.gguf`. Streaming tests verify
UTF-8-safe token emission (multi-byte characters split across tokens are never mangled)
and stop-sequence trimming.

## Architecture notes

- **Engine as actor**: `ciel-core` runs inference on a dedicated thread; all commands
  (load/unload/generate/embed) cross via channels. No `unsafe`, no shared-mutex juggling,
  trivially embeddable from other languages/UIs later.
- **Chat templates**: uses the GGUF's built-in template via llama.cpp when available;
  falls back to ChatML otherwise.
- **Streaming**: tokens are emitted as bytes with UTF-8 boundary protection and stop-sequence
  holdback, so output matches OpenAI semantics even for multi-token stop strings.
- **KV-cache reuse**: one persistent `LlamaContext` per engine; multi-turn requests reuse the
  common token prefix (longest-common-prefix resume) and only decode the new suffix. Warm-cache
  output is bit-identical to a cold prefill. `POST`-side reset is available via the engine API.
- **Structured output & tools**: `response_format` and forced `tool_choice` compile JSON Schemas
  to GBNF grammars applied as a sampler mask; `auto` mode injects a deterministic tool manifest
  into the system prompt and parses the `{"name", "arguments"}` envelope from the reply.
- **Agent**: a chat turn (`"agent": true`) runs a tool loop — the model can read
  files, search, web-search + fetch pages (`web_search`, `fetch_url`),
  git history/commits, write/edit, and run shell commands within an agent
  root (writes and `run_bash` pause on an approval prompt), with no step
  limit. Cross-session memory (`remember`/`recall`/`forget`) and REST
  (`/api/memory`) keep durable facts across restarts. Conversations persist server-side, so a session
  (`ciel chat --session <id>`) resumes after a restart.
  The loop pushes activity cues (thinking, using_tool, writing, idle, …) to the
  avatar param relay (`[voice] avatar` in ciel.toml), so
  the rendered face watches the agent work from any channel.
- **Voice**: `ciel-voice` links `sherpa-onnx` with the `shared` feature (mode `shared`).
  With `--avatar [ws://host:port/]` (on `run` or `say`) each synthesized sentence — plus the
  `[emotion]` tag parsed from the model reply — is forwarded to the `ciel-avatar` parameter
  relay, so a rendered avatar lip-syncs and emotes while Ciel talks. Delivery is
  fire-and-forget: the voice pipeline never blocks on the avatar.
  Prebuilt sherpa/ORT static libs are built with GCC 11 + old COW `std::string` ABI, which
  mixes catastrophically with system-GCC-compiled llama.cpp (new SSO ABI) through weak
  template symbols (e.g. `std::regex` internals) and aborts in static init with `bad_alloc`.
  The shared `.so`s stay self-consistent; the build script copies them next to the binary and
  `.cargo/config.toml` adds `$ORIGIN` RUNPATH (ELF targets only) so no `LD_LIBRARY_PATH` is
  needed. Bundle the 3 `.so` files alongside the executable when distributing.
- **Roadmap**: vision models, multi-model hot-swap, server-side config (`ciel.toml`), Dockerfile +
  systemd unit, CI. Client polish: conversation persistence and richer rendering.

## License

MIT
