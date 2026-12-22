# ciel UI — page & flow design

Status: approved design for the Model Hub, Library and Settings pages
(companion to the chat view, which keeps its existing v5-mockup design).

## 1. Navigation model

- Single-page app with **state-based routing** (no URL router): the sidebar
  drives a `Route` signal — `Chat | Hub | Library | Settings`.
- The sidebar stays mounted on every route; only the main column swaps.
- Nav items show an active highlight for the current route. "New chat"
  always returns to `Chat` with a blank session. The gear button in the
  sidebar footer opens `Settings` (it no longer toggles the chat config
  panel, which stays a chat-only concern).
- The backend URL input moves out of the sidebar footer into Settings;
  the footer keeps a compact online/offline indicator that links to
  Settings.

## 2. Model Hub page (`Route::Hub`)

Purpose: browse and fetch GGUF models from Hugging Face without leaving
the app.

Flow:
1. On open, load **trending GGUF models**
   (`GET https://huggingface.co/api/models?library=gguf&sort=downloads&limit=18`).
2. Search box queries the same endpoint with `search=<query>` (also
   filtered to GGUF). Results render as a card grid: repo id, download
   count, tag chips.
3. **Pagination**: 18 models per page via `limit=18&skip=<page*18>`; a
   prev/next pager above the grid shows the current page and result
   count. "Next" stays disabled once a short page proves there is no
   more; changing pages scrolls the view back to the top.
4. Clicking a card opens the **detail view** (in-page, with a back
   button): repo id as title, list of GGUF files from the repo tree API
   with human-readable sizes.
5. Each file row has a **Download** action that calls the local server
   `POST /api/download {repo, file}` (new endpoint; SSE progress events).
   The row shows a live progress bar, then a "✓ Ready" badge on completion.
   Download state lives in app-level state keyed by `repo/file`, so it
   survives navigating away and back. The server enforces one download at
   a time (409 while busy).
6. Ready rows offer a **Run** button that loads the file into the running
   engine via `POST /api/load {file}` (the row shows "Loading…" while the
   engine swaps models, then "✓ Loaded — chat ready"). Loading refreshes
   the served-model list, so the chat composer chip and the token meter
   pick the model up without a server restart. Load errors render inline
   in the row.
7. Completed files land in the server's `models/` directory; a model can
   also be served by restarting with `--model models/<file>`, but Run
   covers the whole no-model → download → run → chat flow in one place.

Errors surface inline (server unreachable, HF API failure, 409 busy).

## 3. Library page (`Route::Library`)

Purpose: one place for everything produced by using ciel — chat history
today, generated media once the backend supports it.

Flow:
1. **Stats strip** on top: chat count, total messages, cumulative tokens
   (persisted across sessions).
2. **Chats tab** (default): the persisted conversation list, sorted by
   most recently updated, with a filter box. Each row: title, message
   count, last-updated date, Open and Delete actions.
   - Open → `Route::Chat` with that conversation active.
   - Delete → removes it from history (index-safe: deletion adjusts the
     active selection).
3. **Media tab**: honest empty state ("No generated media yet") until an
   image generation backend exists — no fake content.

Chat history is persisted to local storage (browser `localStorage` on
web, a JSON file under the user data dir on native targets) so recents
survive reloads; stats persist with it.

## 4. Settings page (`Route::Settings`)

Purpose: configure the app without touching the sidebar or devtools.

Sections:
1. **Backend API** — server URL input, *Test connection* (calls
   `GET /health` + `GET /v1/models`, shows model name and context size on
   success or the error inline), *Save* (persists the URL and reconnects
   the model list).
2. **Voice** — the local voice daemon address (`ws://127.0.0.1:8765`)
   with a status note; on web builds a note explains the daemon runs on
   the machine hosting the app.
3. **Data** — storage summary and *Clear chat history* with a two-step
   inline confirmation (no window.confirm dialogs).

Persistence keys: `ciel.settings`, `ciel.chats`, `ciel.stats`.

## 5. Backend changes (ciel-server)

- `POST /api/download` — validates the file name (must end in `.gguf`,
  no path traversal), streams `https://huggingface.co/<repo>/resolve/main/<file>`
  into the server's models directory, and reports progress as SSE
  (`progress` / `done` / `error` events). One download at a time via a
  mutex; the download continues server-side even if the UI disconnects.
- `--models-dir` CLI flag (default `models`) sets the download target.
- `POST /api/load {file}` — loads a GGUF already present in the models
  directory into the engine (replacing any loaded model); returns the
  served model name and context size as JSON.
- `POST /api/unload` — frees the loaded model.
- `--model` is optional: the server also starts empty and waits for
  `/api/load`, which is what makes the in-app download → run → chat flow
  work without restarting anything.
- CORS is already permissive, so browser clients on any origin work.

## 6. Visual language

All pages reuse the existing base00–base0F warm-neutral palette, flat
colors, existing typography and component idioms (cards, pill buttons,
chips, switches). No gradients, no new accent colors.
