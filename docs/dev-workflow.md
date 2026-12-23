# Dev workflow: CLI client vs server backend

The client (`ciel-cli`, the `ciel` binary) and the server (`ciel-server`)
are two independent processes. The CLI is a thin client over HTTP: it never
needs the server restarted to pick up CLI changes, and CLI edits never touch
the backend.

## Client (ciel-cli)

The CLI is rebuilt on demand — it is a normal Rust binary, there is no
watcher or hot-patch step:

```
make cli              # cargo build -p ciel-cli (debug)
make run              # build and start an interactive chat
```

- **CLI edits**: `make cli` (~1-2 s incremental). Re-running `ciel` picks the
  change up; nothing else to restart.
- **The server URL** comes from `-u/--url`, then `CIEL_URL`, then
  `~/.config/ciel/config.toml` (`ciel config set url ...` to persist).

## Backend (ciel-server, port 8080)

A separate native process. Client edits never touch it:

```
cargo build --release -p ciel-server   # only when server code changed
./target/release/ciel-server --port 8080
```

Restarting the backend does not affect the CLI, and vice versa. When
verifying the full flow (hub -> pull -> load -> chat) both processes must be
up: `curl -s http://127.0.0.1:8080/health` (or `ciel test`) before trusting
an e2e result — a dead backend shows up as timeouts, not as a clear error.
