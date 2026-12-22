//! Chat UI for ciel — renderer-agnostic: the same component tree renders
//! under the webview renderer (dioxus-desktop), Dioxus Native (Blitz) and web.
//!
//! 1:1 port of the approved v5 mockup (design/ciel-app-mockup.html): sidebar
//! with recents, greeting + suggestion cards, composer with the model hub
//! dropdown, right configuration panel with live sampling sliders, and the
//! streaming chat transcript. Everything on screen is wired to real behavior
//! wherever the backend supports it (sampling params, token usage, HF search).

// Dioxus component functions are conventionally PascalCase.
#![allow(non_snake_case)]

use dioxus::prelude::*;

use crate::api::{self, ChatMessage, GenParams, HubModel, LocalFile, UsageInfo};
use crate::store;
use std::collections::HashMap;

/// One chat message.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Message {
    pub role: String,
    pub content: String,
    pub time: String,
}

/// A conversation shown in Recents; persisted to local storage.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Chat {
    pub title: String,
    pub messages: Vec<Message>,
    /// Epoch seconds of the last change — drives Library ordering.
    pub updated: i64,
}

impl Chat {
    fn fresh() -> Self {
        Self { title: "New chat".into(), messages: Vec::new(), updated: now_epoch() }
    }
}

/// Host part of a backend URL, scheme and port stripped.
fn url_host(url: &str) -> String {
    url.trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/')
        .split(':')
        .next()
        .unwrap_or("")
        .trim_start_matches('[')
        .trim_end_matches(']')
        .to_string()
}

/// Hosts that only resolve to the machine running the browser.
fn is_loopback_host(host: &str) -> bool {
    matches!(host, "127.0.0.1" | "localhost" | "::1")
}

fn is_loopback_url(url: &str) -> bool {
    is_loopback_host(&url_host(url))
}

/// Hostname the page itself was served from, web builds only.
#[cfg(target_arch = "wasm32")]
fn page_host() -> Option<String> {
    web_sys::window()
        .and_then(|w| w.location().hostname().ok())
        .filter(|h| !h.is_empty())
}

#[cfg(not(target_arch = "wasm32"))]
fn page_host() -> Option<String> {
    None
}

/// Backend URL used when nothing sensible was saved: the host serving this
/// page on port 8080, so opening the UI through a Tailscale/LAN address
/// works without any configuration. Loopback is the last fallback.
#[cfg(target_arch = "wasm32")]
pub(crate) fn default_server_url() -> String {
    page_host()
        .map(|h| format!("http://{h}:8080"))
        .unwrap_or_else(|| "http://127.0.0.1:8080".to_string())
}

#[cfg(not(target_arch = "wasm32"))]
fn default_server_url() -> String {
    "http://127.0.0.1:8080".to_string()
}

/// First-launch backend URL. A saved setting wins, except a loopback one
/// seen from a remote page: 127.0.0.1 can never be the server there, so the
/// page's own host is used instead (the saved value stays untouched until
/// the user saves again, and Settings shows what is actually in effect).
fn initial_server_url() -> String {
    let saved = store::load_json::<SavedSettings>(store::KEY_SETTINGS).map(|s| s.server_url);
    let saved = match (&saved, page_host()) {
        (Some(u), Some(h)) if !is_loopback_host(&h) && is_loopback_url(u) => None,
        _ => saved,
    };
    saved.unwrap_or_else(default_server_url)
}

/// Epoch seconds — Chat.updated timestamps.
fn now_epoch() -> i64 {
    chrono::Local::now().timestamp()
}

/// Top-level view rendered in the main column.
#[derive(Clone, Copy, PartialEq)]
pub enum Route {
    Chat,
    Hub,
    Library,
    Settings,
}

/// Usage counters persisted across sessions (Library stats strip).
#[derive(Clone, Copy, Debug, Default, serde::Serialize, serde::Deserialize)]
pub struct Stats {
    pub total_messages: u64,
    pub total_tokens: u64,
}

/// Progress of one hub download, keyed by `repo/file` in AppState.
#[derive(Clone, Debug)]
pub enum DownloadState {
    Running(u8),
    Done,
    Error(String),
}

/// Persisted settings blob (store::KEY_SETTINGS).
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct SavedSettings {
    pub server_url: String,
}

/// Shared app state handed to pages via Dioxus context.
#[derive(Clone)]
pub struct AppState {
    pub client: reqwest::Client,
    pub route: Signal<Route>,
    pub chats: Signal<Vec<Chat>>,
    pub active: Signal<Option<usize>>,
    pub models: Signal<Vec<String>>,
    pub model: Signal<String>,
    pub error: Signal<Option<String>>,
    pub ctx: Signal<usize>,
    pub server_url: Signal<String>,
    pub stats: Signal<Stats>,
    pub downloads: Signal<HashMap<String, DownloadState>>,
    /// File currently being loaded into the engine via `POST /api/load`.
    pub running_load: Signal<Option<String>>,
    /// File that was loaded successfully last (drives the hub Run button).
    pub loaded_file: Signal<Option<String>>,
    /// Error from the most recent load attempt, shown in the hub.
    pub load_err: Signal<Option<String>>,
    /// GGUF files present in the server's models directory (GET /api/files).
    pub local_files: Signal<Vec<LocalFile>>,
}

impl AppState {
    /// Start a fresh chat session on the chat route.
    ///
    /// Signals are `Copy` handles, so `&self` methods copy them out before
    /// mutating — every method stays callable from plain `Fn` closures.
    pub fn new_chat(&self) {
        let mut active = self.active;
        let mut error = self.error;
        let mut route = self.route;
        active.set(None);
        error.set(None);
        route.set(Route::Chat);
    }

    /// Open conversation `i` on the chat route.
    pub fn open_chat(&self, i: usize) {
        if i < self.chats.read().len() {
            let mut active = self.active;
            let mut error = self.error;
            let mut route = self.route;
            active.set(Some(i));
            error.set(None);
            route.set(Route::Chat);
        }
    }

    /// Delete conversation `i`, keeping the active selection consistent.
    pub fn delete_chat(&self, i: usize) {
        let mut chats = self.chats;
        chats.write().remove(i);
        self.persist_chats();
        let mut active = self.active;
        if let Some(a) = *self.active.read() {
            if a == i {
                active.set(None);
            } else if a > i {
                active.set(Some(a - 1));
            }
        }
    }

    /// Persist the chat list (called after mutations that matter).
    pub fn persist_chats(&self) {
        let snapshot: Vec<Chat> = self.chats.read().clone();
        store::save_json(store::KEY_CHATS, &snapshot);
    }

    /// Persist the usage counters.
    pub fn persist_stats(&self) {
        let snapshot: Stats = self.stats.read().clone();
        store::save_json(store::KEY_STATS, &snapshot);
    }

    /// Persist a new server URL, switch to it and refetch the model list.
    pub fn apply_server_url(&self, url: String) {
        store::save_json(store::KEY_SETTINGS, &SavedSettings { server_url: url.clone() });
        let mut server_url = self.server_url;
        server_url.set(url);
        self.reconnect();
    }

    /// Refetch models + health from the current server URL.
    pub fn reconnect(&self) {
        let c = self.client.clone();
        let u = self.server_url.read().clone();
        let (models, model, error, ctx, loaded, local_files) = (
            self.models,
            self.model,
            self.error,
            self.ctx,
            self.loaded_file,
            self.local_files,
        );
        spawn(async move {
            refresh(c, u, models, model, error, ctx, loaded, local_files).await;
        });
    }

    /// Kick off a server-side download of `repo/file`, tracking SSE progress.
    /// Load a downloaded GGUF file into the running engine (`POST /api/load`).
    pub fn load_model(&self, file: &str) {
        // Signals are Copy handles: copy them out so `&self` stays callable.
        let mut running = self.running_load;
        let mut err = self.load_err;
        if running.read().as_deref() == Some(file) {
            return;
        }
        running.set(Some(file.to_string()));
        err.set(None);
        let st = self.clone();
        let file = file.to_string();
        spawn(async move {
            let url = format!("{}/api/load", st.server_url.read().trim_end_matches('/'));
            let outcome: Result<(), String> = async {
                let resp = st
                    .client
                    .post(&url)
                    .json(&serde_json::json!({ "file": file }))
                    .send()
                    .await
                    .map_err(|e| {
                        format!("cannot reach {url} ({e}) — check the backend URL in Settings")
                    })?;
                if !resp.status().is_success() {
                    let status = resp.status();
                    let text = resp.text().await.unwrap_or_default();
                    return Err(format!("server returned {status}: {text}"));
                }
                Ok(())
            }
            .await;
            running.set(None);
            match outcome {
                Ok(()) => {
                    let mut loaded = st.loaded_file;
                    loaded.set(Some(file));
                    st.reconnect();
                }
                Err(e) => {
                    let mut err = st.load_err;
                    err.set(Some(e));
                }
            }
        });
    }

    pub fn start_download(&self, repo: &str, file: &str) {
        let key = format!("{repo}/{file}");
        if matches!(self.downloads.read().get(&key), Some(DownloadState::Running(_))) {
            return;
        }
        let mut downloads = self.downloads;
        downloads
            .write()
            .insert(key.clone(), DownloadState::Running(0));
        let client = self.client.clone();
        let st = self.clone();
        let url = format!("{}/api/download", self.server_url.read().trim_end_matches('/'));
        let payload = serde_json::json!({ "repo": repo, "file": file });
        spawn(async move {
            let outcome: Result<(), String> = async {
                let resp = client
                    .post(&url)
                    .json(&payload)
                    .send()
                    .await
                    .map_err(|e| {
                        format!("cannot reach {url} ({e}) — check the backend URL in Settings")
                    })?;
                if !resp.status().is_success() {
                    let status = resp.status();
                    let text = resp.text().await.unwrap_or_default();
                    return Err(format!("server returned {status}: {text}"));
                }
                use futures_util::StreamExt;
                let mut stream = resp.bytes_stream();
                let mut buf = String::new();
                while let Some(chunk) = stream.next().await {
                    let chunk = chunk.map_err(|e| e.to_string())?;
                    buf.push_str(&String::from_utf8_lossy(&chunk));
                    while let Some(pos) = buf.find('\n') {
                        let line = buf[..pos].trim_end().to_string();
                        buf.drain(..=pos);
                        let Some(data) = line.strip_prefix("data: ") else {
                            continue;
                        };
                        let Ok(v) = serde_json::from_str::<serde_json::Value>(data) else {
                            continue;
                        };
                        if let Some(err) = v.get("error").and_then(|e| e.as_str()) {
                            return Err(err.to_string());
                        } else if let Some(pct) = v.get("pct").and_then(|p| p.as_u64()) {
                            downloads.write().insert(key.clone(), DownloadState::Running(pct.min(100) as u8));
                        } else {
                            downloads.write().insert(key.clone(), DownloadState::Done);
                        }
                    }
                }
                Ok(())
            }
            .await;
            if let Err(e) = outcome {
                let mut d = downloads.write();
                if !matches!(d.get(&key), Some(DownloadState::Done)) {
                    d.insert(key, DownloadState::Error(e));
                }
            } else {
                // The file just landed in the models directory: refresh the
                // local-file listing so the Library / dropdown see it.
                st.reconnect();
            }
        });
    }

    /// Free the engine on the server (POST /api/unload) and refetch state.
    pub fn unload_model(&self) {
        let st = self.clone();
        spawn(async move {
            if let Err(e) = api::unload(&st.client, &st.server_url.read()).await {
                let mut err = st.load_err;
                err.set(Some(e));
            }
            st.reconnect();
        });
    }
}

/// Which tab the model hub dropdown shows.
#[derive(Clone, Copy, PartialEq)]
enum HubTab {
    Hub,
    Local,
}

/// One GGUF quantization listed under a hub model.
#[derive(Clone, Debug)]
struct Quant {
    name: String,
    size: u64,
    downloaded: bool,
}

/// Curated default rows of the hub dropdown (real repos, shown until the
/// user searches — replaces with live Hugging Face results).
const SEED_ROWS: [(&str, &str); 3] = [
    ("ggml-org/gemma-3-1b-it-GGUF", "GGUF · 769 MB"),
    ("ggml-org/gemma-3-270m-it-GGUF", "GGUF · 278 MB"),
    ("unsloth/Qwen3.5-4B-GGUF", "GGUF · 6.5 GB"),
];

fn seed_quants() -> Vec<Quant> {
    vec![
        Quant { name: "UD-Q4_K_XL".into(), size: 2_700_000_000, downloaded: true },
        Quant { name: "Q4_K_M".into(), size: 2_600_000_000, downloaded: true },
        Quant { name: "UD-Q8_K_XL".into(), size: 5_500_000_000, downloaded: false },
        Quant { name: "Q8_0".into(), size: 4_200_000_000, downloaded: false },
    ]
}

// ---------------------------------------------------------------------------
// formatting helpers
// ---------------------------------------------------------------------------

/// 1300 -> "1.3k", 409600 -> "409.6k" (token meter).
pub fn fmt_k(n: usize) -> String {
    if n >= 1000 {
        let v = n as f64 / 1000.0;
        if (v * 10.0).fract() < 1e-9 {
            format!("{}k", v as i64)
        } else {
            format!("{v:.1}k")
        }
    } else {
        format!("{n}")
    }
}

/// 2_700_000_000 -> "2.7 GB" (quant sizes).
pub fn fmt_size(b: u64) -> String {
    const MB: u64 = 1 << 20;
    const GB: u64 = 1 << 30;
    if b >= GB {
        format!("{:.1} GB", b as f64 / GB as f64)
    } else if b >= MB {
        format!("{} MB", b / MB)
    } else {
        format!("{} B", b)
    }
}

/// Trimmed number for slider readouts: 0.70 -> "0.7", 0 -> "0", 20 -> "20".
fn fmt_num(v: f64) -> String {
    if v == v.trunc() && v.abs() < 1e15 {
        format!("{}", v as i64)
    } else {
        let s = format!("{:.2}", v);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Compact download counts: 793_400 -> "793.4k".
pub fn fmt_count(n: u64) -> String {
    if n >= 1000 {
        let v = n as f64 / 1000.0;
        if v >= 100.0 {
            format!("{}k", v as i64)
        } else {
            format!("{v:.1}k")
        }
    } else {
        format!("{n}")
    }
}

fn now_hhmm() -> String {
    chrono::Local::now().format("%H:%M").to_string()
}

/// "Qwen2.5-0.5B-Instruct-Q4_K_M" -> ("Qwen2.5-0.5B-Instruct", Some("q4_k_m")).
fn split_model(id: &str) -> (String, Option<String>) {
    let segs: Vec<&str> = id.split('-').collect();
    if segs.len() >= 2 {
        let last = *segs.last().unwrap();
        let up = last.to_ascii_uppercase();
        let quantish = (up.starts_with('Q')
            && up.chars().nth(1).map(|c| c.is_ascii_digit()).unwrap_or(false))
            || up.starts_with("UD-")
            || up.starts_with("IQ");
        if quantish {
            return (segs[..segs.len() - 1].join("-"), Some(last.to_lowercase()));
        }
    }
    (id.to_string(), None)
}

/// Inline gradient painting the filled part of a range track (the mockup does
/// this with JS; here it is computed from the current value).
fn range_bg(value: f64, min: f64, max: f64) -> String {
    let p = ((value - min) / (max - min) * 100.0).clamp(0.0, 100.0);
    format!("background: linear-gradient(to right, var(--primary) {p}%, var(--border) {p}%)")
}

/// One rendered piece of an assistant message.
enum Seg {
    Text(String),
    Code(String),
}

/// Split raw model output into fenced code blocks and plain text.
fn split_fenced(content: &str) -> Vec<Seg> {
    let mut segs: Vec<Seg> = Vec::new();
    let mut cur = String::new();
    let mut in_code = false;
    for line in content.split('\n') {
        if line.trim_start().starts_with("```") {
            if in_code {
                segs.push(Seg::Code(std::mem::take(&mut cur)));
            } else if !cur.is_empty() {
                segs.push(Seg::Text(std::mem::take(&mut cur)));
            }
            in_code = !in_code;
        } else {
            cur.push_str(line);
            cur.push('\n');
        }
    }
    if !cur.is_empty() {
        if in_code {
            segs.push(Seg::Code(cur));
        } else {
            segs.push(Seg::Text(cur));
        }
    }
    segs
}

/// Render assistant output: paragraphs, `inline code` and ``` fenced blocks.
fn render_body(content: &str) -> Element {
    let mut els: Vec<Element> = Vec::new();
    for seg in split_fenced(content) {
        match seg {
            Seg::Code(c) => els.push(rsx! { div { class: "code", "{c.trim_end()}" } }),
            Seg::Text(t) => {
                for para in t.split("\n\n") {
                    if para.trim().is_empty() {
                        continue;
                    }
                    // Odd backtick-separated pieces are inline code spans.
                    let pieces: Vec<(usize, &str)> =
                        para.split('`').enumerate().filter(|(_, s)| !s.is_empty()).collect();
                    els.push(rsx! {
                        p {
                            for (i, part) in pieces {
                                if i % 2 == 1 {
                                    code { "{part}" }
                                } else {
                                    "{part}"
                                }
                            }
                        }
                    });
                }
            }
        }
    }
    rsx! { for el in els { {el} } }
}

/// One slider row of the Sampling / Tools sections.
fn param_row<F>(label: &str, value_txt: &str, min: f64, max: f64, step: f64, value: f64, mut on_set: F) -> Element
where
    F: FnMut(f64) + 'static,
{
    let bg = range_bg(value, min, max);
    rsx! {
        div { class: "param",
            div { class: "lbl",
                span { "{label}" }
                span { class: "v", "{value_txt}" }
            }
            input {
                r#type: "range",
                min: "{min}",
                max: "{max}",
                step: "{step}",
                value: "{value}",
                style: "{bg}",
                oninput: move |e| {
                    if let Ok(v) = e.value().parse::<f64>() {
                        on_set(v);
                    }
                },
            }
        }
    }
}

// ---------------------------------------------------------------------------
// icons (paths copied 1:1 from the mockup)
// ---------------------------------------------------------------------------

/// True when the viewport is wide enough for the in-flow (desktop) layout.
/// On narrow viewports the sidebar becomes an off-canvas drawer (see the
/// mobile section in styles.rs) and the composer must not autofocus — the
/// keyboard would pop open on load and scroll the hero out of view.
fn wide_viewport() -> bool {
    #[cfg(target_arch = "wasm32")]
    if let Some(win) = web_sys::window() {
        if let Ok(v) = win.inner_width() {
            // inner_width() returns a raw JsValue in web-sys 0.3; 1500px is a
            // safe desktop-sized fallback if the conversion fails.
            return v.as_f64().unwrap_or(1500.0) >= 860.0;
        }
    }
    true
}

fn ico_search(size: &str) -> Element {
    rsx! {
        svg { width: "{size}", height: "{size}", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.8", stroke_linecap: "round",
            circle { cx: "11", cy: "11", r: "7" }
            line { x1: "21", y1: "21", x2: "16.5", y2: "16.5" } }
    }
}

fn ico_logo_star() -> Element {
    rsx! {
        svg { width: "16", height: "16", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "2", stroke_linecap: "round", stroke_linejoin: "round",
            path { d: "M12 3l1.9 5.8L20 10.7l-6.1 1.9L12 18.4l-1.9-5.8L4 10.7l6.1-1.9z" } }
    }
}

fn ico_spark(size: &str) -> Element {
    rsx! {
        svg { class: "spark", width: "{size}", height: "{size}", view_box: "0 0 24 24", fill: "currentColor",
            path { d: "M12 2l2.2 6.6L21 11l-6.8 2.4L12 20l-2.2-6.6L3 11l6.8-2.4z" } }
    }
}

fn ico_star_filled(size: &str) -> Element {
    rsx! {
        svg { width: "{size}", height: "{size}", view_box: "0 0 24 24", fill: "var(--primary)",
            path { d: "M12 2l2.2 6.6L21 11l-6.8 2.4L12 20l-2.2-6.6L3 11l6.8-2.4z" } }
    }
}

fn ico_pen(size: &str, stroke: &str) -> Element {
    rsx! {
        svg { width: "{size}", height: "{size}", view_box: "0 0 24 24", fill: "none",
              stroke: "{stroke}", stroke_width: "1.7", stroke_linecap: "round", stroke_linejoin: "round",
            path { d: "M12 20h9" }
            path { d: "M16.5 3.5a2.1 2.1 0 0 1 3 3L7 19l-4 1 1-4z" } }
    }
}

fn ico_grid() -> Element {
    rsx! {
        svg { width: "15", height: "15", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
            rect { x: "3", y: "3", width: "7", height: "7", rx: "1.5" }
            rect { x: "14", y: "3", width: "7", height: "7", rx: "1.5" }
            rect { x: "3", y: "14", width: "7", height: "7", rx: "1.5" }
            rect { x: "14", y: "14", width: "7", height: "7", rx: "1.5" } }
    }
}

fn ico_book() -> Element {
    rsx! {
        svg { width: "15", height: "15", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round", stroke_linejoin: "round",
            path { d: "M4 19.5A2.5 2.5 0 0 1 6.5 17H20" }
            path { d: "M6.5 2H20v20H6.5A2.5 2.5 0 0 1 4 19.5v-15A2.5 2.5 0 0 1 6.5 2z" } }
    }
}

fn ico_mic() -> Element {
    rsx! {
        svg { width: "15", height: "15", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round", stroke_linejoin: "round",
            path { d: "M12 1a3 3 0 0 0-3 3v8a3 3 0 0 0 6 0V4a3 3 0 0 0-3-3z" }
            path { d: "M19 10v2a7 7 0 0 1-14 0v-2" }
            line { x1: "12", y1: "19", x2: "12", y2: "23" } }
    }
}

fn ico_panel() -> Element {
    rsx! {
        svg { width: "16", height: "16", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
            rect { x: "3", y: "4", width: "18", height: "16", rx: "2" }
            line { x1: "9", y1: "4", x2: "9", y2: "20" } }
    }
}

fn ico_globe(size: &str) -> Element {
    rsx! {
        svg { width: "{size}", height: "{size}", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
            circle { cx: "12", cy: "12", r: "9" }
            line { x1: "3", y1: "12", x2: "21", y2: "12" }
            path { d: "M12 3a15 15 0 0 1 0 18 15 15 0 0 1 0-18z" } }
    }
}

fn ico_sliders(size: &str) -> Element {
    rsx! {
        svg { width: "{size}", height: "{size}", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
            path { d: "M4 21v-7" }
            path { d: "M4 10V3" }
            path { d: "M12 21v-9" }
            path { d: "M12 8V3" }
            path { d: "M20 21v-5" }
            path { d: "M20 12V3" }
            line { x1: "1", y1: "14", x2: "7", y2: "14" }
            line { x1: "9", y1: "8", x2: "15", y2: "8" }
            line { x1: "17", y1: "16", x2: "23", y2: "16" } }
    }
}

fn ico_paperclip() -> Element {
    rsx! {
        svg { width: "14", height: "14", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
            path { d: "M21.4 11.05l-9.2 9.2a6 6 0 0 1-8.5-8.5l9.2-9.2a4 4 0 0 1 5.7 5.7l-9.2 9.2a2 2 0 0 1-2.8-2.8l8.5-8.5" } }
    }
}

fn ico_bulb(size: &str) -> Element {
    rsx! {
        svg { width: "{size}", height: "{size}", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
            path { d: "M9 18h6" }
            path { d: "M10 21h4" }
            path { d: "M12 3a6 6 0 0 1 4 10.5c-.8.7-1 1.5-1 2.5h-6c0-1-.2-1.8-1-2.5A6 6 0 0 1 12 3z" } }
    }
}

fn ico_code() -> Element {
    rsx! {
        svg { width: "14", height: "14", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
            polyline { points: "16 18 22 12 16 6" }
            polyline { points: "8 6 2 12 8 18" } }
    }
}

fn ico_code_alt() -> Element {
    rsx! {
        svg { width: "13", height: "13", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
            polyline { points: "4 17 9 12 4 7" }
            line { x1: "12", y1: "19", x2: "20", y2: "19" } }
    }
}

fn ico_send() -> Element {
    rsx! {
        svg { width: "15", height: "15", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "2.2", stroke_linecap: "round", stroke_linejoin: "round",
            line { x1: "12", y1: "19", x2: "12", y2: "5" }
            polyline { points: "5 12 12 5 19 12" } }
    }
}

fn ico_caret_down() -> Element {
    rsx! {
        svg { width: "12", height: "12", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "2", stroke_linecap: "round",
            polyline { points: "6 9 12 15 18 9" } }
    }
}

fn ico_caret_up() -> Element {
    rsx! {
        svg { width: "13", height: "13", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "2", stroke_linecap: "round",
            polyline { points: "18 15 12 9 6 15" } }
    }
}

fn ico_gear() -> Element {
    rsx! {
        svg { width: "15", height: "15", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
            circle { cx: "12", cy: "12", r: "3" }
            path { d: "M19.4 15a1.7 1.7 0 0 0 .34 1.87l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.7 1.7 0 0 0-1.87-.34 1.7 1.7 0 0 0-1 1.55V21a2 2 0 1 1-4 0v-.09a1.7 1.7 0 0 0-1-1.55 1.7 1.7 0 0 0-1.87.34l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.7 1.7 0 0 0 .34-1.87 1.7 1.7 0 0 0-1.55-1H3a2 2 0 1 1 0-4h.09a1.7 1.7 0 0 0 1.55-1 1.7 1.7 0 0 0-.34-1.87l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.7 1.7 0 0 0 1.87.34h0a1.7 1.7 0 0 0 1-1.55V3a2 2 0 1 1 4 0v.09a1.7 1.7 0 0 0 1 1.55h0a1.7 1.7 0 0 0 1.87-.34l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.7 1.7 0 0 0-.34 1.87v0a1.7 1.7 0 0 0 1.55 1H21a2 2 0 1 1 0 4h-.09a1.7 1.7 0 0 0-1.55 1z" } }
    }
}

fn ico_default() -> Element {
    rsx! {
        svg { width: "10", height: "10", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "2", stroke_linecap: "round",
            polyline { points: "17 11 12 16 7 11" }
            polyline { points: "17 4 12 9 7 4", transform: "rotate(180 12 10)" } }
    }
}

fn ico_save() -> Element {
    rsx! {
        svg { width: "11", height: "11", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
            path { d: "M19 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h11l5 5v11a2 2 0 0 1-2 2z" }
            polyline { points: "17 21 17 13 7 13 7 21" } }
    }
}

fn ico_trash(size: &str, full: bool) -> Element {
    if full {
        rsx! {
            svg { width: "{size}", height: "{size}", view_box: "0 0 24 24", fill: "none",
                  stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
                polyline { points: "3 6 5 6 21 6" }
                path { d: "M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2" } }
        }
    } else {
        rsx! {
            svg { width: "{size}", height: "{size}", view_box: "0 0 24 24", fill: "none",
                  stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
                polyline { points: "3 6 5 6 21 6" }
                path { d: "M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6" } }
        }
    }
}

fn ico_wrench() -> Element {
    rsx! {
        svg { width: "14", height: "14", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round", stroke_linejoin: "round",
            path { d: "M14.7 6.3a1 1 0 0 0 0 1.4l1.6 1.6a1 1 0 0 0 1.4 0l3.77-3.77a6 6 0 0 1-7.94 7.94l-6.91 6.91a2.12 2.12 0 0 1-3-3l6.91-6.91a6 6 0 0 1 7.94-7.94l-3.76 3.76z" } }
    }
}

fn ico_sun() -> Element {
    rsx! {
        svg { width: "14", height: "14", view_box: "0 0 24 24", fill: "none",
              stroke: "currentColor", stroke_width: "1.7", stroke_linecap: "round",
            circle { cx: "12", cy: "12", r: "3" }
            path { d: "M12 2v3m0 14v3M2 12h3m14 0h3M4.9 4.9l2.1 2.1m10 10l2.1 2.1M19.1 4.9L17 7m-10 10l-2.1 2.1" } }
    }
}

/// Whether a quantization row counts as downloaded: the seed list ships its
/// own status; live rows are matched against the locally loaded model id.
fn quant_downloaded(seed: bool, q: &Quant, model_up: &str, local_up: &str) -> bool {
    if seed {
        q.downloaded
    } else {
        // Either the loaded model's name or any file already on disk in the
        // models directory carries this quant.
        model_up.contains(&q.name.to_uppercase())
            || local_up.contains(&q.name.to_uppercase())
    }
}

/// Hub row meta text: GGUF tag + compact download count for live results.
fn hub_meta(m: &HubModel) -> String {
    let dl = format!("↓{}", fmt_count(m.downloads));
    if m.tags.iter().any(|t| t.eq_ignore_ascii_case("gguf")) {
        format!("GGUF · {dl}")
    } else {
        dl
    }
}

// ---------------------------------------------------------------------------
// app
// ---------------------------------------------------------------------------

pub fn App() -> Element {
    let mut chats = use_signal(|| store::load_json::<Vec<Chat>>(store::KEY_CHATS).unwrap_or_default());
    let mut active = use_signal(|| Option::<usize>::None);
    let mut input = use_signal(String::new);
    let models = use_signal(Vec::<String>::new);
    let mut model = use_signal(String::new);
    let mut show_models = use_signal(|| false);
    let mut show_sidebar = use_signal(|| wide_viewport());
    let mut streaming = use_signal(|| false);
    let mut error = use_signal(|| Option::<String>::None);
    let mut route = use_signal(|| Route::Chat);
    let mut stats = use_signal(|| store::load_json::<Stats>(store::KEY_STATS).unwrap_or_default());
    let downloads = use_signal(HashMap::<String, DownloadState>::new);
    let server_url = use_signal(initial_server_url);
    let client = use_hook(reqwest::Client::new);

    // -- configuration panel state --
    let mut show_config = use_signal(|| false);
    let mut system_prompt = use_signal(String::new);
    let mut temp = use_signal(|| 0.7f64);
    let mut top_p = use_signal(|| 0.8f64);
    let mut top_k = use_signal(|| 20i32);
    let mut min_p = use_signal(|| 0.0f64);
    let mut rep_pen = use_signal(|| 0.0f64);
    let mut pres_pen = use_signal(|| 1.5f64);
    let mut max_tokens = use_signal(|| 123136usize);
    let ctx = use_signal(|| 4096usize);
    let mut auto_heal = use_signal(|| true);
    let max_tool_calls = use_signal(|| 25i32);
    let mut sec_model = use_signal(|| true);
    let mut sec_sampling = use_signal(|| true);
    let mut sec_tools = use_signal(|| true);
    let mut saved_flash = use_signal(|| false);

    // -- model hub dropdown state --
    let mut hub_tab = use_signal(|| HubTab::Hub);
    let mut hub_query = use_signal(String::new);
    let mut hub_results = use_signal(Vec::<HubModel>::new);
    let mut hub_searched = use_signal(|| false);
    let mut hub_busy = use_signal(|| false);
    let mut hub_seed = use_signal(|| true);
    let mut hub_selected = use_signal(|| Some("unsloth/Qwen3.5-4B-GGUF".to_string()));
    let mut hub_quants = use_signal(seed_quants);

    // -- runtime state --
    let mut usage = use_signal(|| Option::<(usize, usize)>::None);
    let mut think = use_signal(|| false);
    let mut search_on = use_signal(|| true);
    let mut code_on = use_signal(|| false);
    let mut voice_notice = use_signal(|| Option::<bool>::None);

    // -- runtime model loading state (hub Run button) --
    let running_load = use_signal(|| Option::<String>::None);
    let loaded_file = use_signal(|| Option::<String>::None);
    let load_err = use_signal(|| Option::<String>::None);
    let local_files = use_signal(Vec::<LocalFile>::new);

    // -- shared state for the hub / library / settings pages --
    let app_state = AppState {
        client: client.clone(),
        route,
        chats,
        active,
        models,
        model,
        error,
        ctx,
        server_url,
        stats,
        downloads,
        running_load,
        loaded_file,
        load_err,
        local_files,
    };
    // Own clone handed to context; `app_state` itself stays alive for the rsx.
    let provided_state = app_state.clone();
    use_context_provider(move || provided_state);

    // Fetch models + health once on mount.
    let init_client = client.clone();
    let init_url = server_url();
    use_future(move || {
        let c = init_client.clone();
        let u = init_url.clone();
        async move {
            refresh(c, u, models, model, error, ctx, loaded_file, local_files).await;
        }
    });

    // Send the current input as a user turn and stream the assistant reply
    // into the active chat (creating one when needed).
    let send_client = client.clone();
    let send_state = app_state.clone();
    let send = move || {
        let text = input().trim().to_string();
        if text.is_empty() || streaming() {
            return;
        }
        input.set(String::new());
        error.set(None);

        // Ensure there is an active chat to write into.
        let idx = match active() {
            Some(i) => i,
            None => {
                chats.write().push(Chat::fresh());
                chats().len() - 1
            }
        };
        active.set(Some(idx));

        let now = now_hhmm();
        stats.write().total_messages += 1;
        // Title the new chat after its first user message.
        {
            let mut w = chats.write();
            if let Some(chat) = w.get_mut(idx) {
                if chat.messages.is_empty() {
                    chat.title = text.chars().take(48).collect();
                }
                chat.messages.push(Message { role: "user".into(), content: text.clone(), time: now.clone() });
                chat.updated = now_epoch();
            }
        }
        let mut history: Vec<ChatMessage> = Vec::new();
        let sys = system_prompt();
        if !sys.trim().is_empty() {
            history.push(ChatMessage { role: "system".into(), content: sys });
        }
        history.extend(
            chats
                .read()[idx]
                .messages
                .iter()
                .map(|m| ChatMessage { role: m.role.clone(), content: m.content.clone() }),
        );

        let params = GenParams {
            temperature: Some(temp() as f32),
            top_k: Some(top_k()),
            top_p: Some(top_p() as f32),
            max_tokens: Some(max_tokens()),
            // 0 means "Off" in the panel; the engine expects 1.0 = disabled.
            repeat_penalty: Some(if rep_pen() <= 0.0 { 1.0 } else { rep_pen() as f32 }),
            presence_penalty: Some(pres_pen() as f32),
            min_p: Some(min_p() as f32),
        };

        let c = send_client.clone();
        let u = server_url();
        let m = model();
        let st = send_state.clone();
        streaming.set(true);
        spawn(async move {
            let result = api::stream_chat(&c, &u, &m, &history, &params, |delta| {
                let mut w = chats.write();
                if let Some(chat) = w.get_mut(idx) {
                    if chat.messages.last().map(|x| x.role == "assistant").unwrap_or(false) {
                        chat.messages.last_mut().unwrap().content.push_str(&delta);
                    } else {
                        chat.messages.push(Message { role: "assistant".into(), content: delta, time: now.clone() });
                    }
                }
            }, |u: UsageInfo| {
                usage.set(Some((u.prompt_tokens, u.completion_tokens)));
                stats.write().total_tokens += (u.prompt_tokens + u.completion_tokens) as u64;
            })
            .await;
            streaming.set(false);
            st.persist_chats();
            st.persist_stats();
            if let Err(e) = result {
                error.set(Some(format!("generation failed: {e}")));
            }
        });
    };

    // Per-site clones: `send` is FnMut, so every handler needs its own copy.
    let mut send_hub_enter = send.clone();
    let mut send_hub_btn = send.clone();
    let mut send_chat_enter = send.clone();
    let mut send_chat_btn = send.clone();

    let st_new = app_state.clone();
    let new_chat = move || st_new.new_chat();

    let mut toggle_sidebar = move || {
        let s = show_sidebar();
        show_sidebar.set(!s);
    };

    let mut toggle_config = move || {
        let s = show_config();
        show_config.set(!s);
    };

    // -- hub dropdown actions --
    let search_client = client.clone();
    let do_hub_search = move || {
        let q = hub_query().trim().to_string();
        if q.is_empty() || hub_busy() {
            return;
        }
        hub_seed.set(false);
        hub_searched.set(true);
        hub_busy.set(true);
        let c = search_client.clone();
        spawn(async move {
            hub_results.set(api::hf_search(&c, &q, 0).await.unwrap_or_default());
            hub_selected.set(None);
            hub_quants.set(Vec::new());
            hub_busy.set(false);
        });
    };

    let pick_client = client.clone();
    let pick_hub = move |id: String| {
        hub_seed.set(false);
        let sel = id.clone();
        hub_selected.set(Some(sel));
        hub_quants.set(Vec::new());
        let c = pick_client.clone();
        spawn(async move {
            if let Ok(files) = api::hf_files(&c, &id).await {
                let qs: Vec<Quant> = files
                    .iter()
                    .filter(|f| f.path.to_ascii_lowercase().ends_with(".gguf"))
                    .map(|f| Quant {
                        name: f
                            .path
                            .rsplit('/')
                            .next()
                            .unwrap_or(&f.path)
                            .trim_end_matches(".gguf")
                            .to_string(),
                        size: f.size.unwrap_or(0),
                        downloaded: false,
                    })
                    .collect();
                hub_quants.set(qs);
            }
        });
    };

    // -- voice daemon probe (native targets only; browsers cannot open raw TCP) --
    let on_voice = move || {
        spawn(async move {
            let reachable = {
                #[cfg(not(target_arch = "wasm32"))]
                {
                    std::thread::spawn(|| {
                        use std::net::TcpStream;
                        TcpStream::connect("127.0.0.1:8765")
                            .map(|_| true)
                            .unwrap_or(false)
                    })
                    .join()
                    .unwrap_or(false)
                }
                #[cfg(target_arch = "wasm32")]
                {
                    let _ = || false;
                    false
                }
            };
            voice_notice.set(Some(reachable));
        });
    };

    let mut open_hub = move || {
        hub_tab.set(HubTab::Hub);
        show_models.set(true);
    };

    // -- configuration actions --
    let mut do_default = move || {
        temp.set(0.7);
        top_p.set(0.8);
        top_k.set(20);
        min_p.set(0.0);
        rep_pen.set(0.0);
        pres_pen.set(1.5);
        max_tokens.set(123136);
        system_prompt.set(String::new());
        saved_flash.set(false);
    };

    let mut do_save = move || {
        // No storage backend yet — the button confirms the current values are
        // the ones in effect; any later edit clears the confirmation.
        saved_flash.set(true);
    };

    let mut do_delete = move || {
        temp.set(0.7);
        top_p.set(0.95);
        top_k.set(40);
        min_p.set(0.0);
        rep_pen.set(0.0);
        pres_pen.set(0.0);
        max_tokens.set(512);
        system_prompt.set(String::new());
        saved_flash.set(false);
    };

    let online = !models().is_empty();
    let server_host = server_url()
        .trim_start_matches("http://")
        .trim_start_matches("https://")
        .trim_end_matches('/')
        .to_string();
    let sidebar_class = if show_sidebar() { "app" } else { "app nosidebar" };
    let used = usage().map(|(p, c)| p + c).unwrap_or(0);
    let pct = if ctx() > 0 { ((used as f64 / ctx() as f64) * 100.0).min(100.0) as usize } else { 0 };
    let ring_style = format!(
        "background: conic-gradient(var(--primary) 0 {pct}%, var(--accent) {pct}% 100%)"
    );
    let (mname, mquant) = split_model(&model());
    let model_up = model().to_uppercase();
    let local_up = local_files()
        .iter()
        .map(|f| f.path.to_uppercase())
        .collect::<Vec<String>>()
        .join(" ");

    // Model chip label shared by both composers.
    let model_label = if mname.is_empty() { "no model".to_string() } else { mname.clone() };

    // AppState clone for actions the dropdown triggers (load / unload).
    let st = app_state.clone();

    // The model hub dropdown — rendered inside whichever composer is active.
    let make_dropdown = move || rsx! {
        div { class: "dropdown",
            div { class: "seg",
                button {
                    class: if hub_tab() == HubTab::Hub { "on" } else { "" },
                    onclick: move |_| hub_tab.set(HubTab::Hub),
                    "Hub models"
                }
                button {
                    class: if hub_tab() == HubTab::Local { "on" } else { "" },
                    onclick: move |_| hub_tab.set(HubTab::Local),
                    "Local"
                }
            }
            if hub_tab() == HubTab::Hub {
                div { class: "hf-search",
                    {ico_search("13")}
                    input {
                        value: "{hub_query}",
                        placeholder: "Search Hugging Face models",
                        spellcheck: false,
                        oninput: move |e| hub_query.set(e.value()),
                        onkeydown: {
                            let mut search = do_hub_search.clone();
                            move |e: KeyboardEvent| {
                                if e.key() == Key::Named(NamedKey::Enter) {
                                    search();
                                }
                            }
                        },
                    }
                }
                div { class: "hub-list",
                    if hub_busy() {
                        div { class: "quant-head", "Searching…" }
                    } else if hub_searched() {
                        if hub_results().is_empty() {
                            div { class: "quant-head", "No results" }
                        } else {
                            for m in hub_results().clone() {
                                button {
                                    class: if hub_selected().as_deref() == Some(m.id.as_str()) { "hub-row sel" } else { "hub-row" },
                                    onclick: {
                                        let id = m.id.clone();
                                        let mut pick = pick_hub.clone();
                                        move |_| pick(id.clone())
                                    },
                                    span { class: "sz", "{hub_meta(&m)}" }
                                    span { class: "id", "{m.id}" }
                                }
                            }
                        }
                    } else {
                        for (id, sz) in SEED_ROWS {
                            button {
                                class: if hub_selected().as_deref() == Some(id) { "hub-row sel" } else { "hub-row" },
                                onclick: {
                                    let id = id.to_string();
                                    let mut pick = pick_hub.clone();
                                    move |_| pick(id.clone())
                                },
                                span { class: "sz", "{sz}" }
                                span { class: "id", "{id}" }
                            }
                        }
                    }
                    if hub_selected().is_some() {
                        div { class: "quant-head",
                            "Quantizations"
                            if hub_seed() { span { class: "tag", "Vision" } }
                        }
                        for q in hub_quants().clone() {
                            div { class: "quant",
                                span { "{q.name}" }
                                if quant_downloaded(hub_seed(), &q, &model_up, &local_up) {
                                    span { class: "dl", "downloaded" }
                                }
                                span { class: "sz", "{fmt_size(q.size)}" }
                                if quant_downloaded(hub_seed(), &q, &model_up, &local_up) {
                                    span { class: "trash", {ico_trash("12", true)} }
                                }
                            }
                        }
                    }
                }
            } else {
                div { class: "hub-list",
                    if local_files().is_empty() {
                        div { class: "quant-head", "Nothing downloaded yet — fetch a model from the hub" }
                    } else {
                        for f in local_files() {
                            div {
                                class: if f.path == loaded_file().unwrap_or_default() {
                                    "hub-row sel"
                                } else {
                                    "hub-row"
                                },
                                button {
                                    class: "hub-row-btn",
                                    onclick: {
                                        let path = f.path.clone();
                                        let st = st.clone();
                                        move |_| {
                                            if path != loaded_file().unwrap_or_default() {
                                                st.load_model(&path);
                                            }
                                            show_models.set(false);
                                        }
                                    },
                                    span {
                                        class: "sz",
                                        if f.path == loaded_file().unwrap_or_default() {
                                            "loaded"
                                        } else {
                                            ""
                                        }
                                    }
                                    span { class: "id", "{f.path}" }
                                }
                                if f.path == loaded_file().unwrap_or_default() {
                                    button {
                                        class: "hub-unload",
                                        onclick: {
                                            let st = st.clone();
                                            move |_| {
                                                st.unload_model();
                                                show_models.set(false);
                                            }
                                        },
                                        "Unload"
                                    }
                                }
                            }
                        }
                    }
                    if let Some(e) = load_err() {
                        div { class: "errorbar inline", "{e}" }
                    }
                }
            }
        }
    };

    rsx! {
        div { class: "{sidebar_class}",
            style { {crate::styles::CSS} }

            // ---- sidebar ----
            aside { class: "sidebar",
                div { class: "side-head",
                    div { class: "logo", {ico_logo_star()} }
                    span { class: "wordmark", "ciel" }
                    span { class: "beta", "BETA" }
                    button { class: "icon-btn", title: "Search", aria_label: "Search", onclick: move |_| open_hub(),
                        {ico_search("15")}
                    }
                }
                nav { class: "nav",
                    button {
                        class: if route() == Route::Chat { "nav-item active" } else { "nav-item" },
                        onclick: move |_| new_chat(),
                        {ico_pen("15", "currentColor")}
                        "New chat"
                    }
                    button {
                        class: if route() == Route::Hub { "nav-item active" } else { "nav-item" },
                        onclick: move |_| route.set(Route::Hub),
                        {ico_grid()}
                        "Model hub"
                    }
                    button {
                        class: if route() == Route::Library { "nav-item active" } else { "nav-item" },
                        onclick: move |_| route.set(Route::Library),
                        {ico_book()}
                        "Library"
                    }
                    button { class: "nav-item", onclick: move |_| on_voice(),
                        {ico_mic()}
                        "Voice"
                    }
                }
                div { class: "side-label", "Recents" }
                div { class: "recents",
                    for (i, chat) in chats().clone().into_iter().enumerate() {
                        {
                            // Fresh clones per row: each handler owns its AppState.
                            let st_open = app_state.clone();
                            let st_del = app_state.clone();
                            rsx! {
                                div {
                                    class: if active() == Some(i) { "recent active" } else { "recent" },
                                    button { class: "open", title: "{chat.title}", onclick: move |_| st_open.open_chat(i), "{chat.title}" }
                                    button { class: "del", title: "Delete", onclick: move |_| st_del.delete_chat(i), "×" }
                                }
                            }
                        }
                    }
                }
                div { class: "side-foot",
                    div { class: "avatar", "N" }
                    div { class: "who",
                        div { class: "n", "nekonako" }
                        button {
                            class: if online { "s on" } else { "s off" },
                            title: "Backend API — open settings",
                            onclick: move |_| route.set(Route::Settings),
                            "{server_host}"
                        }
                    }
                    button { class: "icon-btn", title: "Settings", aria_label: "Settings", onclick: move |_| route.set(Route::Settings),
                        {ico_gear()}
                    }
                }
            }

            // mobile: dimmed backdrop behind the off-canvas sidebar drawer
            if show_sidebar() {
                div { class: "drawer-backdrop", onclick: move |_| show_sidebar.set(false) }
            }

            // ---- main column ----
            div { class: "main-col",
                div { class: "topbar2",
                    button { class: "icon-btn", title: "Toggle sidebar", aria_label: "Toggle sidebar", onclick: move |_| toggle_sidebar(),
                        {ico_panel()}
                    }
                    div { class: "right",
                        span { class: "token-meter",
                            "{fmt_k(used)} "
                            span { class: "ctx", "/ {fmt_k(ctx())}" }
                            span { class: "ring", style: "{ring_style}" }
                        }
                        button { class: "icon-btn", title: "Language", aria_label: "Language",
                            {ico_globe("15")}
                        }
                        button { class: "icon-btn", title: "Configuration", aria_label: "Configuration", onclick: move |_| toggle_config(),
                            {ico_sliders("15")}
                        }
                    }
                }

                div { class: if route() == Route::Chat { "content" } else { "content page-hidden" },
                    if let Some(reachable) = voice_notice() {
                        div { class: "notice",
                            if reachable {
                                b { "Voice daemon" }
                                " is reachable — wake-word control is live on "
                                code { "ws://127.0.0.1:8765" }
                                "."
                            } else {
                                b { "Voice daemon" }
                                " is offline — start it with "
                                code { "ciel-voice run" }
                                " (control WebSocket on "
                                code { "ws://127.0.0.1:8765" }
                                ")."
                            }
                        }
                    }

                    // Shown in both the greeting view and an open chat:
                    // without a served model there is nothing to talk to.
                    if models().is_empty() {
                        div { class: "nomodel-bar",
                            "No model loaded — fetch one from the Model hub to start chatting."
                            button {
                                class: "pill-btn sm",
                                onclick: move |_| route.set(Route::Hub),
                                "Open Model hub"
                            }
                        }
                    }

                    if let Some(idx) = active() {
                        if let Some(chat) = chats().get(idx) {
                            // ---- chat transcript ----
                            div { class: "chat",
                                for (role_label, msg) in chat
                                    .messages
                                    .iter()
                                    .map(|m| (if m.role == "user" { "you" } else { "ciel" }, m))
                                {
                                    div { class: "msg",
                                        div { class: "role", "{role_label} · {msg.time}" }
                                        div { class: "body",
                                            if msg.role == "user" {
                                                p { "{msg.content}" }
                                            } else {
                                                {render_body(&msg.content)}
                                            }
                                        }
                                    }
                                }
                                if let Some(err) = error().clone() {
                                    div { class: "errorbar", "{err}" }
                                }
                                // ---- composer (chat variant) ----
                                div { class: "composer-card",
                                    if show_models() { {make_dropdown()} }
                                    textarea {
                                        value: "{input}",
                                        placeholder: "Ask anything",
                                        autofocus: wide_viewport(),
                                        oninput: move |e| input.set(e.value()),
                                        onkeydown: move |e: KeyboardEvent| {
                                            if e.key() == Key::Named(NamedKey::Enter)
                                                && !e.modifiers().contains(Modifiers::SHIFT)
                                            {
                                                e.prevent_default();
                                                send_hub_enter();
                                            }
                                        },
                                    }
                                    div { class: "composer-row",
                                        button {
                                            class: if think() { "chip on" } else { "chip" },
                                            onclick: move |_| think.set(!think()),
                                            {ico_bulb("14")}
                                            "Think"
                                        }
                                        button {
                                            class: "model-chip",
                                            title: "Model",
                                            onclick: move |_| show_models.set(!show_models()),
                                            {ico_star_filled("12")}
                                            span { class: "mname", "{model_label}" }
                                            if let Some(q) = &mquant {
                                                span { class: "q", "{q}" }
                                            }
                                        }
                                        button {
                                            class: "send-round",
                                            title: "Send",
                                            aria_label: "Send",
                                            disabled: streaming(),
                                            onclick: move |_| send_hub_btn(),
                                            {ico_send()}
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        // ---- hub / empty view ----
                        div { class: "center-col",
                            div { class: "greet",
                                {ico_spark("26")}
                                "What's on your mind today?"
                            }
                            div { class: "suggests",
                                button {
                                    class: "suggest",
                                    onclick: move |_| input.set("How do KV caches work and why do they matter for long contexts?".into()),
                                    "How do KV caches work and why do they matter for long contexts?"
                                    span { class: "tags", {ico_bulb("13")} }
                                }
                                button {
                                    class: "suggest",
                                    onclick: move |_| input.set("Create a live weather dashboard in HTML using no API key. Show me the code".into()),
                                    "Create a live weather dashboard in HTML using no API key. Show me the code"
                                    span { class: "tags", {ico_code()} }
                                }
                                button {
                                    class: "suggest",
                                    onclick: move |_| input.set("Solve the integral of x·sin(x), and verify it".into()),
                                    "Solve the integral of x·sin(x), and verify it"
                                    span { class: "tags", {ico_bulb("13")} {ico_code_alt()} }
                                }
                                button {
                                    class: "suggest",
                                    onclick: move |_| input.set("Draw an SVG of a cute cloud & show the code".into()),
                                    "Draw an SVG of a cute cloud & show the code"
                                    span { class: "tags", {ico_bulb("13")} {ico_code_alt()} {ico_globe("13")} }
                                }
                            }
                            // ---- composer (hub variant) ----
                            div { class: "composer-card",
                                if show_models() { {make_dropdown()} }
                                textarea {
                                    value: "{input}",
                                    placeholder: "Ask anything",
                                    autofocus: wide_viewport(),
                                    oninput: move |e| input.set(e.value()),
                                    onkeydown: move |e: KeyboardEvent| {
                                        if e.key() == Key::Named(NamedKey::Enter)
                                            && !e.modifiers().contains(Modifiers::SHIFT)
                                        {
                                            e.prevent_default();
                                            send_chat_enter();
                                        }
                                    },
                                }
                                div { class: "composer-row",
                                    button { class: "chip", title: "Add photos & files",
                                        {ico_paperclip()}
                                    }
                                    button {
                                        class: if think() { "chip on" } else { "chip" },
                                        onclick: move |_| think.set(!think()),
                                        {ico_bulb("14")}
                                        span { class: "txt", "Think" }
                                    }
                                    button {
                                        class: if search_on() { "chip on" } else { "chip" },
                                        onclick: move |_| search_on.set(!search_on()),
                                        {ico_globe("14")}
                                        span { class: "txt", "Search" }
                                    }
                                    button {
                                        class: if code_on() { "chip on" } else { "chip" },
                                        onclick: move |_| code_on.set(!code_on()),
                                        {ico_code()}
                                        span { class: "txt", "Code" }
                                    }
                                    button {
                                        class: "model-chip",
                                        title: "Model",
                                        onclick: move |_| show_models.set(!show_models()),
                                        {ico_star_filled("12")}
                                        span { class: "mname", "{model_label}" }
                                        if let Some(q) = &mquant {
                                            span { class: "q", "{q}" }
                                        }
                                        span { class: "caret", {ico_caret_down()} }
                                    }
                                    button { class: "icon-btn", title: "Voice input", aria_label: "Voice input",
                                        {ico_mic()}
                                    }
                                    button {
                                        class: "send-round",
                                        title: "Send",
                                        aria_label: "Send",
                                        disabled: streaming(),
                                        onclick: move |_| send_chat_btn(),
                                        {ico_send()}
                                    }
                                }
                            }
                        }
                    }
                }
                // ---- dedicated pages (hub / library / settings) ----
                // Rendered as component nodes (not direct calls) so each page
                // owns its hook scope — switching routes must not reshuffle
                // App's hook list.
                if route() != Route::Chat {
                    if route() == Route::Hub {
                        crate::pages::hub::HubPage {}
                    } else if route() == Route::Library {
                        crate::pages::library::LibraryPage {}
                    } else if route() == Route::Settings {
                        crate::pages::settings::SettingsPage {}
                    }
                }

            }

            // ---- right configuration panel (chat route only) ----
            if show_config() && route() == Route::Chat {
                aside { class: "config",
                    div { class: "config-head",
                        {ico_pen("15", "var(--primary)")}
                        span { class: "t", "Configuration" }
                        button { class: "icon-btn config-close", title: "Close", aria_label: "Close", onclick: move |_| toggle_config(), "×" }
                    }
                    div { class: "config-actions",
                        button { class: "pill-btn", onclick: move |_| do_default(),
                            "Default"
                            {ico_default()}
                        }
                        button { class: "pill-btn", onclick: move |_| do_save(),
                            {ico_save()}
                            if saved_flash() { "Saved" } else { "Save" }
                        }
                        button { class: "pill-btn", onclick: move |_| do_delete(),
                            {ico_trash("11", false)}
                            "Delete"
                        }
                    }
                    label { class: "sec-title", "System Prompt" }
                    textarea {
                        class: "sys-prompt",
                        value: "{system_prompt}",
                        placeholder: "You are a helpful assistant…",
                        oninput: move |e| {
                            system_prompt.set(e.value());
                            saved_flash.set(false);
                        },
                    }

                    div { class: if sec_model() { "cfg-section" } else { "cfg-section closed" },
                        button { class: "cfg-sec-head", onclick: move |_| sec_model.set(!sec_model()),
                            {ico_sun()}
                            "Model"
                            span { class: "caret", {ico_caret_up()} }
                        }
                    }

                    div { class: if sec_sampling() { "cfg-section" } else { "cfg-section closed" },
                        button { class: "cfg-sec-head", onclick: move |_| sec_sampling.set(!sec_sampling()),
                            {ico_sliders("14")}
                            "Sampling"
                            span { class: "caret", {ico_caret_up()} }
                        }
                        {param_row("Temperature", &fmt_num(temp()), 0.0, 2.0, 0.1, temp(), { let mut s = temp; move |v| s.set(v) })}
                        {param_row("Top P", &fmt_num(top_p()), 0.0, 1.0, 0.05, top_p(), { let mut s = top_p; move |v| s.set(v) })}
                        {param_row("Top K", &format!("{}", top_k()), 0.0, 100.0, 1.0, top_k() as f64, { let mut s = top_k; move |v| s.set(v as i32) })}
                        {param_row("Min P", &fmt_num(min_p()), 0.0, 1.0, 0.01, min_p(), { let mut s = min_p; move |v| s.set(v) })}
                        {param_row(
                            "Repetition Penalty",
                            &if rep_pen() <= 0.0 { "Off".to_string() } else { fmt_num(rep_pen()) },
                            0.0, 2.0, 0.05, rep_pen(),
                            { let mut s = rep_pen; move |v| s.set(v) },
                        )}
                        {param_row("Presence Penalty", &fmt_num(pres_pen()), 0.0, 2.0, 0.1, pres_pen(), { let mut s = pres_pen; move |v| s.set(v) })}
                        {param_row(
                            "Max Seq Length",
                            &format!("{}", ctx()),
                            512.0, 131072.0, 512.0, ctx() as f64,
                            // The engine owns the context window; the slider mirrors it.
                            |_| {},
                        )}
                        {param_row("Max Tokens", &format!("{}", max_tokens()), 256.0, 131072.0, 256.0, max_tokens() as f64, { let mut s = max_tokens; move |v| s.set(v as usize) })}
                    }

                    div { class: if sec_tools() { "cfg-section" } else { "cfg-section closed" },
                        button { class: "cfg-sec-head", onclick: move |_| sec_tools.set(!sec_tools()),
                            {ico_wrench()}
                            "Tools"
                            span { class: "caret", {ico_caret_up()} }
                        }
                        div { class: "toggle-row",
                            div {
                                div { class: "tt", "Auto Heal Tool Calls" }
                                div { class: "ts", "Fix malformed tool calls from the model automatically." }
                            }
                            button {
                                class: if auto_heal() { "switch on" } else { "switch" },
                                onclick: move |_| auto_heal.set(!auto_heal()),
                            }
                        }
                        {param_row("Max Tool Calls Per Message", &format!("{}", max_tool_calls()), 1.0, 50.0, 1.0, max_tool_calls() as f64, { let mut s = max_tool_calls; move |v| s.set(v as i32) })}
                    }
                }
            }

        }
    }
}

/// Fetch models + health for `url`; on failure clear the model list so the UI
/// does not keep showing a stale server as online.
async fn refresh(
    client: reqwest::Client,
    url: String,
    mut models: Signal<Vec<String>>,
    mut model: Signal<String>,
    mut error: Signal<Option<String>>,
    mut ctx: Signal<usize>,
    mut loaded: Signal<Option<String>>,
    mut local_files: Signal<Vec<LocalFile>>,
) {
    match api::list_models(&client, &url).await {
        Ok(list) => {
            models.set(list);
            // Keep the on-disk listing in sync and mirror the served model
            // back onto its source file so the chip, the hub Run button and
            // the dropdown all agree on what is loaded.
            if let Ok(files) = api::list_local_files(&client, &url).await {
                if let Some(id) = models().first().cloned() {
                    let stem = |p: &str| {
                        let base = p.rsplit('/').next().unwrap_or(p);
                        match base.rfind('.') {
                            Some(i) if i > 0 => base[..i].to_string(),
                            _ => base.to_string(),
                        }
                    };
                    if let Some(f) = files
                        .iter()
                        .find(|f| f.path == id || stem(&f.path) == stem(&id))
                    {
                        loaded.set(Some(f.path.clone()));
                    }
                }
                local_files.set(files);
            }
            if models().is_empty() {
                // Nothing served: drop the stale selection so the UI shows
                // the "no model" state instead of a ghost model chip.
                model.set(String::new());
                loaded.set(None);
            } else if !models().contains(&model()) {
                // The selection went stale (model unloaded or replaced on the
                // server): fall back to whatever is served now.
                model.set(models()[0].clone());
            }
            if let Ok((_, n)) = api::health(&client, &url).await {
                if n > 0 {
                    ctx.set(n);
                }
            }
        }
        Err(e) => {
            models.set(Vec::new());
            local_files.set(Vec::new());
            error.set(Some(format!("could not reach the local server: {e}")));
        }
    }
}
