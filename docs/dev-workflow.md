# Dev workflow: hot reload vs rebuild

The frontend and the backend are two independent processes. Never restart one
because the other changed, and never restart the frontend to apply a UI edit.

## Frontend (Dioxus web UI, port 8090)

One long-running dev server owns the UI:

```
make serve-web        # dx serve --package ciel-app --port 8090 --addr 0.0.0.0
```

- **Leave it running.** `dx serve` watches the sources and hot-patches
  automatically (Rust hot-patching is on by default in dx 0.8).
- **UI/template edits** (styles, literal values, RSX content) become a thin
  hot-patch pushed over the devtools WebSocket in ~1-3 s. Open browser tabs
  pick the change up live; no restart and no manual build is needed.
- **A freshly opened page** is served the last *full* build's bundle, so
  literal-only edits reach new tabs only after a full rebuild. Structural Rust
  changes take the full-rebuild path on their own.
- Restarting `dx serve` is a full rebuild (~7 s) and loses nothing hot-patch
  needs — it is only justified when the watcher itself misbehaves, not for
  every edit.

## Backend (ciel-server, port 8080)

A separate native process. Frontend edits never touch it:

```
cargo build --release -p ciel-server   # only when server code changed
./target/release/ciel-server --port 8080
```

Restarting the backend does not affect the UI, and vice versa. When verifying
the full flow (hub -> download -> load -> chat) both processes must be up:
`curl -s http://127.0.0.1:8080/health` before trusting an e2e result — a dead
backend shows up as e2e timeouts, not as an error in the UI.

## Verified behaviour (2026-12-23, dx 0.8.0-alpha.4)

- Literal CSS edit while a tab was open: `Hot-patching ... took 1241ms`, the
  open tab's computed style changed without a reload.
- New page load after a literal edit: still the old bundle (last full build).
- `touch` without a content change: correctly ignored by cargo.
