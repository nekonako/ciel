# AGENTS.md

Rules for working in this repo (written in English, always — code, comments,
commits, docs, and chat replies).

1. **One component**: `avatar` (overlay + proxy + hook ingest). Do not add a second product
   crate/package — the bus was removed on 2026-12-27 by user directive. Tooling
   (test clients, scripts) lives as an example or a script inside the crate,
   never as a new component. The plugin path is the intended mainline (README
   "Agent hooks"): agents feed the avatar through their native HTTP hooks at
   `POST /phase`; the proxy passthrough is legacy until the hook path covers
   the agents in use.
2. **The proxy is a passthrough**: forward every byte verbatim, auth headers
   included; it never sees, stores, or logs provider keys. All knowledge about
   agents, providers, and phases lives in `avatar`'s proxy and hook mappers and the
   phase contract documented in README.md.
3. **Phase contract is the only interface** between producer and renderer:
   `{"event":{"kind":"ciel-agent","phase":…}}`. The proxy tap and the hook ingest produce, the face
   consumes, in-process — no hub in between. External consumers attach to the
   avatar directly when needed; they never talk to agents themselves.
4. **Tolerant mappers**: unknown/missing provider fields are skipped, never
   errors. Never send provider-specific params unless a profile declares them.
5. **No sandbox builds**: run cargo with the real toolchain env
   (`HOME=/home/nekonako CARGO_HOME=/home/nekonako/.cargo
   RUSTUP_HOME=/home/nekonako/.rustup`), in the project dir itself.
6. **Verify before handoff**: drive the proxy end to end (fake OpenAI upstream,
   real agent turns, screenshots) before claiming something works.
