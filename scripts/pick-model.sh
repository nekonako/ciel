#!/usr/bin/env bash
# Interactive GGUF model picker.
#
# Usage: pick-model.sh [CURRENT_MODEL] [explicit|auto]
#
#   explicit  — the caller pinned the model (MODEL=... on the make command
#               line or in the environment): use it as-is when the file
#               exists; otherwise warn and fall through to the picker.
#   auto      — show the picker (current model pre-focused). When there is
#               no terminal (CI, pipes, make output capture) fall back to
#               CURRENT_MODEL if that file exists.
#
# Prints the chosen model path on stdout. Exit 1 on failure (nothing printed).
# Requires: nothing mandatory; uses fzf when available, numbered menu else.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

current="${1:-}"
mode="${2:-auto}"
models_dir="${CIEL_MODELS_DIR:-models}"

if [ "$mode" = "explicit" ] && [ -n "$current" ] && [ -f "$current" ]; then
  printf '%s\n' "$current"
  exit 0
fi
if [ "$mode" = "explicit" ] && [ -n "$current" ]; then
  printf '[pick-model] MODEL=%s not found — opening the picker\n' "$current" >&2
fi

# ---- gather candidates: every .gguf outside the voice-model tree ----
files=()
while IFS= read -r f; do files+=("$f"); done < <(
  find -L "$models_dir" -type f -name '*.gguf' ! -path "$models_dir/voice/*" 2>/dev/null | sort
)
if [ "${#files[@]}" -eq 0 ]; then
  printf '[pick-model] no .gguf models under %s/ — run: make get REPO=... FILE=...\n' "$models_dir" >&2
  exit 1
fi

human_size() { # bytes -> "1.2 GiB"
  awk -v b="$1" 'BEGIN{split("B KiB MiB GiB TiB",u," ");i=1;while(b>=1024&&i<5){b/=1024;i++}printf "%.1f %s",b,u[i]}'
}

# ---- non-interactive fallback (no tty) ----
if ! { : >/dev/tty; } 2>/dev/null; then
  if [ -n "$current" ] && [ -f "$current" ]; then
    printf '%s\n' "$current"
    exit 0
  fi
  printf '[pick-model] no terminal available and no default model — cannot prompt\n' >&2
  exit 1
fi

# ---- build "path<TAB>size" entries ----
entries=""
for f in "${files[@]}"; do
  sz="$(human_size "$(stat -Lc %s "$f")")"
  printf -v line '%s\t%s\n' "$f" "$sz"   # printf -v keeps the trailing newline
  entries+="$line"
done

if command -v fzf >/dev/null 2>&1; then
  choice="$(printf '%s' "$entries" | fzf --ansi --height=45% --reverse \
    --prompt='Model> ' \
    --header="  enter=select · esc=cancel · type to filter (current: ${current:-none})" \
    --query="$(basename "${current:-}")" \
    --color='fg+:36,border:36' \
    || true)"  # fzf draws its UI on /dev/tty itself; exit 1 on Esc is fine
else
  printf 'Available models:\n'
  i=1
  declare -a idx
  for f in "${files[@]}"; do
    idx+=("$f")
    mark=""
    [ "$f" = "$current" ] && mark="  (current)"
    printf '  %2d)  %-8s %s%s\n' "$i" "$(human_size "$(stat -Lc %s "$f")")" "$f" "$mark"
    i=$((i+1))
  done
  printf '\nSelect model [1-%d] (q to quit): ' "${#files[@]}"
  IFS= read -r sel >/dev/tty || { printf '[pick-model] cancelled\n' >&2; exit 1; }
  case "$sel" in
    q|Q|"") printf '[pick-model] cancelled\n' >&2; exit 1 ;;
  esac
  case "$sel" in
    ''|*[!0-9]*) printf '[pick-model] not a number: %s\n' "$sel" >&2; exit 1 ;;
  esac
  if [ "$sel" -lt 1 ] || [ "$sel" -gt "${#files[@]}" ]; then
    printf '[pick-model] out of range: %s\n' "$sel" >&2
    exit 1
  fi
  printf '%s\n' "${files[$((sel-1))]}"
  exit 0
fi

[ -n "$choice" ] || { printf '[pick-model] cancelled\n' >&2; exit 1; }
printf '%s\n' "${choice%%$'\t'*}"
