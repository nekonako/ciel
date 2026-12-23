# ciel-avatar

A small live2d-style VTuber avatar MVP (the "honest MVP" track): layered sprite
renderer with affine/mesh transforms, a parameter stream over WebSocket, live
webcam face tracking (MediaPipe), and lip-sync driven by played TTS audio or
the microphone. Designed to be driven by an LLM through a thin bridge.

## Quick start

```sh
npm install
npm run dev            # avatar page on http://localhost:5173
node server/params.mjs # WS relay on :8790 (optional on its own; e2e spawns it)
```

The page connects to `ws://localhost:8790/` automatically. Controllers (bridge,
demos) connect to the same relay.

## Wire protocol (WS, JSON)

```jsonc
{"params":     {"mouthOpen": 0.8, "browRaise": 0.4, ...}}  // raw param overrides (anime rig)
{"expression": "joy"}                                      // preset: neutral|joy|sad|angry|surprised|smug|shy
{"activity":   "thinking"}                                 // agent lifecycle event (plexus renderer)
{"tts":        {"data": "<base64 wav, 16-bit mono>"}}       // lip-sync from audio; overrides mic while playing
```

Parameters are the rig's named channels (see `src/rig.ts`): head/body rotation,
brows, eyes, pupils, mouth, blush, tears, ahoge. `expression` also tints the
plexus accent; `activity` only affects plexus mode (anime ignores it).

## Render modes

The panel's **render** section toggles between two renderers on the same
canvas and relay stream:

- **anime** - the layered sprite avatar (default), driven by params/expressions.
- **plexus** - a constellation of drifting nodes that link when close (see
  `src/plexus.ts`). Activity presets retarget the swarm physics:

| activity | look |
| --- | --- |
| `neutral` | calm gold drift |
| `listening` | slightly tighter, responsive |
| `thinking` | slow lavender orbit around the core |
| `writing` | bright gold, fast micro-jitter |
| `using_tool` | nodes pulled into a dense sage core |
| `debugging` | sparse rose web with rogue nodes wandering off |
| `speaking` | gold drift + mouth-band swell from lip-sync |
| `error` | terracotta glitch burst |

If no activity arrives for 10s the swarm settles back to `neutral`.
Emotion tags (`[joy]` etc.) tint the accent; the TTS wav and mic envelope
drive the speaking band in both modes.

## Sensors

The panel has a **sensors** section with two toggles:

- **camera** - webcam face tracking via MediaPipe Face Landmarker (blendshapes
  + landmark geometry for head yaw/roll). Model files are served from
  `public/models/` and wasm from `public/mediapipe/`; nothing is fetched at
  runtime from CDNs.
- **mic** - live lip-sync from the microphone envelope.

Face tracking overrides the expression channels it covers each frame; the TTS
wav takes priority over the mic for the mouth.

## Scripts

| script | purpose |
| --- | --- |
| `scripts/e2e.mjs` | headless end-to-end: relay push -> page render, screenshots to `/tmp/e2e-*.png` |
| `scripts/talk-demo.mjs` | scripted conversation with synthesized voice, no LLM needed |
| `scripts/ciel-bridge.mjs` | stdin text -> LLM (OpenAI-compatible) -> `[emotion]` tag -> expression + TTS wav over WS |
| `scripts/wavsynth.mjs` | tiny formant-ish voice synthesizer used as TTS fallback |
| `scripts/gen_character.py` | generates the placeholder character art (layered PNGs) |

### LLM bridge

```sh
LLM_API_KEY=... node scripts/ciel-bridge.mjs --url http://127.0.0.1:56827/v1/chat/completions --model qwen
# then type lines on stdin; each becomes an LLM turn
```

The system prompt asks the model to prefix replies with one of
`[neutral] [joy] [sad] [angry] [surprised] [smug] [shy]`; the bridge strips the
tag, sends the expression, speaks the rest with `ciel-voice say` when available
and falls back to `wavsynth`.

## Scope notes

This is the MVP: no bezier FFD deforms, no 47-layer rig, no physics hair.
Layer transforms + parameter blending are enough for a live-feeling avatar.
Upgrading art later is an asset problem, not an engine one.

## Dev

```sh
npm run build   # typecheck + vite build
npm run test:e2e
```
