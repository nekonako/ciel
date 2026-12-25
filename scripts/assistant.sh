#!/usr/bin/env bash
# Boot the unified ciel assistant stack:
#   1. ciel-server  — the single LLM brain (shared "ciel" session)
#   2. ciel-voice   — mic -> VAD -> STT -> TTS; brain via the server's API
#   3. avatar relay — ws param + transcript-event hub (:8790)
#   4. avatar page  — vite dev server with the chat panel (:5173)
#
# Usage:
#   scripts/assistant.sh            boot everything (builds first)
#   scripts/assistant.sh --status   show what is running
#   scripts/assistant-stop.sh       stop everything
#
# Env overrides: MODEL (unset = interactive model picker), PORT, RELAY_PORT, PAGE_PORT, VOICE_MODELS,
#                VOICE_WS_PORT, SESSION, SKIP_BUILD=1, GPU, GPU_MIN_FREE_MB
set -euo pipefail
cd "$(dirname "$0")/.."

# No MODEL pinned -> interactive picker (falls back to the default without a tty).
if [ -z "${MODEL:-}" ]; then
  MODEL="$(bash scripts/pick-model.sh models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf auto)" || { printf '[assistant] model selection failed\n' >&2; exit 1; }
fi
MODEL=${MODEL:-models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf}
PORT=${PORT:-8080}
RELAY_PORT=${RELAY_PORT:-8790}
PAGE_PORT=${PAGE_PORT:-5173}
VOICE_MODELS=${VOICE_MODELS:-models/voice}
VOICE_WS_PORT=${VOICE_WS_PORT:-8765}
SESSION=${SESSION:-ciel}
RUN_DIR=run/assistant

mkdir -p "$RUN_DIR"

log()  { printf '[assistant] %s\n' "$*"; }
fail() { printf '[assistant] %s\n' "$*" >&2; exit 1; }

# A stack member is "alive" when its recorded pid (or that of its process
# group leader — members are started with setsid) still exists.
alive() {
  local f="$RUN_DIR/$1.pid" pid
  [ -f "$f" ] || return 1
  pid=$(cat "$f" 2>/dev/null) || return 1
  kill -0 -- "-$pid" 2>/dev/null || kill -0 "$pid" 2>/dev/null
}

start() {
  local name=$1; shift
  if alive "$name"; then
    log "$name already running (pid $(cat "$RUN_DIR/$name.pid"))"
    return 0
  fi
  log "starting $name: $*"
  setsid "$@" >"$RUN_DIR/$name.log" 2>&1 </dev/null &
  echo $! >"$RUN_DIR/$name.pid"
}

wait_port() {
  local port=$1 tries=${2:-120} i
  for ((i = 0; i < tries; i++)); do
    (exec 3<>/dev/tcp/127.0.0.1/$port) 2>/dev/null && return 0
    sleep 0.5
  done
  return 1
}

wait_http() {
  local url=$1 tries=${2:-240} i
  for ((i = 0; i < tries; i++)); do
    curl -sf "$url" >/dev/null 2>&1 && return 0
    sleep 0.5
  done
  return 1
}

stop() {
  local name=$1 pid i
  alive "$name" || { rm -f "$RUN_DIR/$name.pid"; return 0; }
  pid=$(cat "$RUN_DIR/$name.pid")
  log "stopping $name (pid $pid)"
  kill -TERM -- "-$pid" 2>/dev/null || true
  for ((i = 0; i < 20; i++)); do
    kill -0 -- "-$pid" 2>/dev/null || break
    sleep 0.25
  done
  kill -KILL -- "-$pid" 2>/dev/null || true
  rm -f "$RUN_DIR/$name.pid"
}

status() {
  local any=0 name
  for name in server voice relay page; do
    if alive "$name"; then
      printf '  %-7s running (pid %s)\n' "$name" "$(cat "$RUN_DIR/$name.pid")"
      any=1
    else
      printf '  %-7s stopped\n' "$name"
    fi
  done
  [ "$any" = 1 ]
}

if [ "${1:-}" = "--status" ]; then
  status
  exit $?
fi

[ -f "$MODEL" ] || fail "missing model: $MODEL (set MODEL=...)"
for f in \
  "$VOICE_MODELS/vad/silero_vad.onnx" \
  "$VOICE_MODELS/asr/whisper-tiny-int8/encoder-int8.onnx" \
  "$VOICE_MODELS/asr/whisper-tiny-int8/decoder-int8.onnx" \
  "$VOICE_MODELS/asr/whisper-tiny-int8/tokens.txt" \
  "$VOICE_MODELS/tts/default/vits-ljs.onnx" \
  "$VOICE_MODELS/tts/default/tokens.txt" \
  "$VOICE_MODELS/tts/default/lexicon.txt"; do
  [ -f "$f" ] || fail "missing voice asset: $f (run: make voice-models)"
done

if [ "${SKIP_BUILD:-0}" != 1 ]; then
  log "building server (release) + voice daemon (debug)..."
  make release voice >/dev/null
fi
[ -x target/release/ciel-server ] || fail "target/release/ciel-server missing (run: make release)"
[ -x target/debug/ciel-voice ] || fail "target/debug/ciel-voice missing (run: make voice)"

# GPU policy for the brain: 0 = CPU-only, 1 = force GPU-visible, auto (default)
# = hide the GPU when free VRAM is below GPU_MIN_FREE_MB. This matters because
# llama.cpp grabs a CUDA scratch buffer for the compute graph even with
# n_gpu_layers=0, so a visible-but-crowded GPU (e.g. another llama-server
# resident) fails context creation with cudaMalloc OOM. CPU-only is plenty for
# a small assistant model — the STT/TTS pipeline was CPU-bound anyway.
GPU=${GPU:-auto}
GPU_MIN_FREE_MB=${GPU_MIN_FREE_MB:-2048}
if [ "$GPU" = auto ]; then
  free_mb=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d '[:space:]' || true)
  case "$free_mb" in
    ''|*[!0-9]*) GPU=0 ;;
    *) if [ "$free_mb" -lt "$GPU_MIN_FREE_MB" ]; then GPU=0; fi ;;
  esac
fi
if [ "$GPU" = 0 ]; then
  log "GPU hidden -> brain runs CPU-only (free VRAM below ${GPU_MIN_FREE_MB} MiB or no NVIDIA GPU; override with GPU=1)"
fi

# 1) server — the single brain for every channel
if ! alive server; then
  stop server
  if [ "$GPU" = 0 ]; then
    start server env CUDA_VISIBLE_DEVICES= ./target/release/ciel-server --model "$MODEL" --port "$PORT" \
      --voice-models "$VOICE_MODELS" --voice-session "$SESSION"
  else
    start server ./target/release/ciel-server --model "$MODEL" --port "$PORT" \
      --voice-models "$VOICE_MODELS" --voice-session "$SESSION"
  fi
  wait_http "http://127.0.0.1:$PORT/health" 360 || {
    tail -n 20 "$RUN_DIR/server.log" >&2 || true
    stop server
    fail "server did not become healthy on :$PORT"
  }
  log "server healthy on http://127.0.0.1:$PORT"
fi

# 2) voice bridge — thin daemon: mic -> server /voice (perception lives in the
# server), server text -> local TTS -> speaker; transcripts+speech to the relay
start voice ./target/debug/ciel-voice bridge \
  --server-url "http://127.0.0.1:$PORT" \
  --avatar="ws://127.0.0.1:$RELAY_PORT/"
sleep 1
if ! pgrep -f "ciel-voice bridge" >/dev/null; then
  # Headless box (no mic/speaker): the bridge cannot run here, but the brain,
  # relay and avatar page still serve clients on other machines. Warn, don't die.
  tail -n 5 "$RUN_DIR/voice.log" >&2 || true
  stop voice
  log "WARN: no local bridge (no audio device?). Run 'ciel-voice bridge --server-url http://<this-host>:$PORT' on a machine with a mic."
else
  log "voice bridge up (server /voice on :$PORT)"
fi

# 3) avatar relay — param + transcript event hub
(cd packages/ciel-avatar && [ -d node_modules ] || npm install >/dev/null 2>&1) \
  || fail "avatar npm install failed"
start relay env PORT="$RELAY_PORT" npm --prefix packages/ciel-avatar run server
wait_port "$RELAY_PORT" 30 || {
  tail -n 20 "$RUN_DIR/relay.log" >&2 || true
  stop relay
  fail "avatar relay did not open on :$RELAY_PORT"
}
log "avatar relay up (ws://127.0.0.1:$RELAY_PORT)"

# 4) avatar page — vite dev server; chat panel included
start page npm --prefix packages/ciel-avatar run dev -- \
  --host 127.0.0.1 --port "$PAGE_PORT" --strictPort
wait_port "$PAGE_PORT" 60 || {
  tail -n 20 "$RUN_DIR/page.log" >&2 || true
  stop page
  fail "avatar page did not open on :$PAGE_PORT"
}
log "avatar page up at http://localhost:$PAGE_PORT/"

cat <<EOF

[assistant] stack is up:
  server   http://127.0.0.1:$PORT          (brain, shared session "$SESSION", GPU $([ "$GPU" = 0 ] && echo hidden || echo visible))
  voice    (bridge daemon: mic -> server /voice, wake word "ciel")
  relay    ws://127.0.0.1:$RELAY_PORT
  page     http://localhost:$PAGE_PORT/    (avatar + chat panel)

  logs:    $RUN_DIR/*.log
  stop:    make assistant-stop
  status:  make assistant-status
EOF
