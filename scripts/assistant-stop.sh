#!/usr/bin/env bash
# Stop everything `scripts/assistant.sh` (or `make assistant`) started.
set -euo pipefail
cd "$(dirname "$0")/.."

RUN_DIR=run/assistant
[ -d "$RUN_DIR" ] || { echo "[assistant-stop] nothing to stop"; exit 0; }

alive() {
  local f="$RUN_DIR/$1.pid" pid
  [ -f "$f" ] || return 1
  pid=$(cat "$f" 2>/dev/null) || return 1
  kill -0 -- "-$pid" 2>/dev/null || kill -0 "$pid" 2>/dev/null
}

stop() {
  local name=$1 pid i
  alive "$name" || { rm -f "$RUN_DIR/$name.pid"; return 0; }
  pid=$(cat "$RUN_DIR/$name.pid")
  echo "[assistant-stop] stopping $name (pid $pid)"
  kill -TERM -- "-$pid" 2>/dev/null || true
  for ((i = 0; i < 20; i++)); do
    kill -0 -- "-$pid" 2>/dev/null || break
    sleep 0.25
  done
  kill -KILL -- "-$pid" 2>/dev/null || true
  rm -f "$RUN_DIR/$name.pid"
}

# Page/relay first, then the brain; voice dies with its server dependency.
for name in page relay voice server; do
  stop "$name"
done
echo "[assistant-stop] stack stopped"
