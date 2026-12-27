# ciel

```
qwen-code (its own REPL, its own key, unmodified)
   │  points its base URL at the proxy
   ▼
[avatar: proxy :8791  ⇄  provider :8888]
   │  overlay renders the proxy's phases (in-process, no hub)
voice / CLI (later, as direct consumers)
```

## Components

| crate | binary | job |
| --- | --- | --- |
| `avatar`| `ciel-avatar`| the floating transparent SDL3 overlay **and** the event sink: an OpenAI-compatible HTTP passthrough on `:8791` plus a hook ingest endpoint on the same port (`POST /phase`, the plugin path). 
The overlay renders a `.livliv` puppet (bundled LangCore-derived models; default `ai-claude`) with a native Rust+wgpu player in `avatar/src/livliv/` — no runtime dependencies; a simple box face remains as the fallback when no model loads. 
Agents keep their own REPL, provider config and key; they feed the avatar either by pointing a base URL at the proxy or — preferred — by posting their native hook events to `/phase`.
No spawning, no session files. One binary, overlay included by design. |


## Phase contract (schema v1)

Every agent phase the proxy emits is:

```json
{"event":{"kind":"ciel-agent","phase":"thinking"}}
```

Phases: `turn_start`, `init`, `thinking`, `tool_use{name}`, `tool_result{is_error}`,
`text`, `result{is_error}`, `error{message}`. The proxy is tolerant: unknown or
missing fields are skipped, never errors — one code path for any
OpenAI-compatible stream shape (SSE deltas or plain JSON), so swapping the
agent or the provider changes nothing on this side.

## Agent hooks (plugin path)

The avatar listens for `POST /phase` on the same port. An agent with HTTP hooks
points them there and its native lifecycle does the rest — no base-URL hijack:

```sh
# merge plugins/qwen-code/settings-hooks.json into ~/.qwen/settings.json
qwen                                  # hooks feed the face directly
```

qwen hook event → phase: `SessionStart`/`UserPromptSubmit` → `turn_start`,
`PreToolUse` → `tool_use{name}`, `PostToolUse` → `tool_result{false}`,
`PostToolUseFailure` → `tool_result{true}`, `MessageDisplay` → `text`,
`Stop` → `result{false}`, `StopFailure` → `error{message}`; unknown events are
ignored. Details in `plugins/qwen-code/README.md`.

## Run

```sh
cargo run -p ciel-avatar              # overlay + proxy + hook ingest on :8791
# point the agent at the proxy (its key stays with the agent):
qwen --openai-base-url http://127.0.0.1:8791/v1
```

Env for the avatar: `CIEL_PROXY_PORT` (default `8791`), `CIEL_PROXY_UPSTREAM`
(default `127.0.0.1:8888`, i.e. Studio), `CIEL_MODEL` (default
`avatar/assets/ai-claude.livliv`; the other bundled `ai-*.livliv` models live
beside it, and you can point it at any `.livliv` package to swap the puppet,
e.g. `CIEL_MODEL=/path/to/model.livliv`). Model attributions and licenses
live in `avatar/assets/CREDITS.md`. The avatar never sees the
provider key: the agent sends its own `Authorization` header and the proxy
forwards it verbatim.

## Known gaps (deliberate, for next steps)

- the proxy observes; the agent executes. Tool *calls* come from the stream,
  tool *results* from the agent's next request — the proxy never runs tools;
- `tool_result` dedupe is per-connection; an agent that opens a fresh
  connection per step can re-emit a result (cosmetic face flicker only);
- reasoning and content deltas map to thinking/text; a server that interleaves
  both inside one chunk can flap the face between the two;
- the `.livliv` player is phase-driven only: expressions come from cross-fades
  mapped to agent phases, plus procedural idle motion (breath, sway, blink,
  gaze), mouth frames for talking, and hair springs. No keyframe animation
  system, no physics soft-parts beyond the springs, no parameter toggles, and
  no audio lip-sync (mouth animates while a `text` phase is active);
- overlay window is not click-through yet;
- the hook path is lifecycle events, not a stream: no thinking deltas, and
  `MessageDisplay` arrives as debounced cumulative snapshots — the avatar
  infers the Thinking face from ~1.2 s of silence inside an active turn;
