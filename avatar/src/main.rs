// ciel-avatar — ONE Rust binary, three jobs:
//
//   * overlay: a frameless, always-on-top, per-pixel-transparent SDL3 window
//     with a `.livliv` puppet (native wgpu player in `livliv/`);
//     the simple demo box is the fallback when no model loads,
//   * proxy: an OpenAI-compatible HTTP passthrough on CIEL_PROXY_PORT.
//     The agent (qwen-code, in its own REPL) points its base URL here; we
//     forward every byte to the real provider untouched — auth headers
//     included, the agent keeps its own key — and read the stream on the
//     side. The events the agent sees on the wire are the events we render,
//     straight into the render loop: no hub in between.
//
// Phase contract (schema v1, carried over from the node bridge):
//   {"event":{"kind":"ciel-agent","phase":PHASE,...}}
//   PHASE: turn_start | init | thinking | tool_use{name} | tool_result{is_error}
//          | text | result{is_error} | error{message}
#![allow(non_camel_case_types, non_snake_case, dead_code)]

mod livliv;

use std::collections::HashSet;
use std::ffi::{c_char, c_void};
use std::io::Write;
use std::path::Path;
use std::sync::mpsc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

// ---------------------------------------------------------------- SDL3 FFI

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SDL_FRect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

#[link(name = "SDL3")]
extern "C" {
    fn SDL_Init(flags: u64) -> bool;
    // SDL3 signature: SDL_CreateWindow(title, w, h, flags) — NOT the SDL2
    // (title, x, y, w, h, flags) form. Position is set afterwards.
    fn SDL_CreateWindow(
        title: *const c_char,
        w: i32,
        h: i32,
        flags: u64,
    ) -> *mut c_void;
    fn SDL_SetWindowPosition(window: *mut c_void, x: i32, y: i32) -> bool;
    fn SDL_CreateRenderer(window: *mut c_void, name: *const c_char) -> *mut c_void;
    fn SDL_SetRenderDrawColor(renderer: *mut c_void, r: u8, g: u8, b: u8, a: u8) -> bool;
    fn SDL_RenderClear(renderer: *mut c_void) -> bool;
    fn SDL_RenderFillRect(renderer: *mut c_void, rect: *const SDL_FRect) -> bool;
    fn SDL_RenderPresent(renderer: *mut c_void) -> bool;
    fn SDL_PollEvent(event: *mut c_void) -> bool;
    fn SDL_SetRenderDrawBlendMode(renderer: *mut c_void, mode: i32) -> bool;
    fn SDL_CreateTexture(
        renderer: *mut c_void,
        format: u32,
        access: u32,
        w: i32,
        h: i32,
    ) -> *mut c_void;
    fn SDL_UpdateTexture(
        texture: *mut c_void,
        rect: *const c_void,
        pixels: *const c_void,
        pitch: i32,
    ) -> bool;
    fn SDL_SetTextureScaleMode(texture: *mut c_void, mode: i32) -> bool;
    fn SDL_RenderTexture(
        renderer: *mut c_void,
        texture: *mut c_void,
        srcrect: *const c_void,
        dstrect: *const SDL_FRect,
    ) -> bool;
    fn SDL_DestroyTexture(texture: *mut c_void);
    fn SDL_DestroyRenderer(renderer: *mut c_void);
    fn SDL_DestroyWindow(window: *mut c_void);
    fn SDL_Quit();
    fn SDL_GetError() -> *const c_char;
    fn SDL_Delay(ms: u32);
}

const SDL_INIT_VIDEO: u64 = 0x0000_0001;
const SDL_WINDOW_BORDERLESS: u64 = 0x0000_0000_0000_0010;
const SDL_WINDOW_ALWAYS_ON_TOP: u64 = 0x0000_0000_0001_0000;
const SDL_WINDOW_TRANSPARENT: u64 = 0x0000_0000_4000_0000;
const SDL_EVENT_QUIT: u32 = 0x100;
/// SDL3 mouse event ids (MOUSE_MOTION 0x400, then motion/button/wheel).
const SDL_EVENT_MOUSE_MOTION: u32 = 0x400;
const SDL_EVENT_MOUSE_BUTTON_DOWN: u32 = 0x401;
const SDL_EVENT_MOUSE_BUTTON_UP: u32 = 0x402;
const SDL_EVENT_MOUSE_WHEEL: u32 = 0x403;
/// RGBA32, little-endian byte order (SDL3 pixel-format enum value).
const SDL_PIXELFORMAT_RGBA32: u32 = 0x1676_2004;
const SDL_TEXTUREACCESS_STREAMING: u32 = 0x0000_0002;
const SDL_BLENDMODE_BLEND: i32 = 1;
const SDL_SCALEMODE_LINEAR: i32 = 1;

fn sdl_err() -> String {
    unsafe {
        let p = SDL_GetError();
        if p.is_null() {
            return "(null)".to_string();
        }
        std::ffi::CStr::from_ptr(p).to_string_lossy().into_owned()
    }
}

// ---------------------------------------------------------------- faces

/// Face expressions, one per agent phase.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Face {
    Idle,
    Thinking,
    ToolUse,
    DebugFail,
    Writing,
    Error,
    Done,
    /// Triggered by a quick left click; fades back to Idle on its own.
    Shy,
}

fn face_for(phase: &str, is_error: bool) -> Face {
    match phase {
        "thinking" => Face::Thinking,
        "tool_use" => Face::ToolUse,
        "tool_result" => {
            if is_error {
                Face::DebugFail
            } else {
                Face::Done
            }
        }
        "text" => Face::Writing,
        "result" => {
            if is_error {
                Face::Error
            } else {
                Face::Done
            }
        }
        "error" => Face::Error,
        _ => Face::Idle,
    }
}

fn accent(f: Face) -> (u8, u8, u8) {
    match f {
        Face::Idle => (200, 200, 200),
        Face::Thinking => (64, 224, 255),
        Face::ToolUse => (255, 160, 40),
        Face::DebugFail | Face::Error => (255, 60, 60),
        Face::Writing | Face::Done => (120, 255, 140),
        Face::Shy => (255, 150, 185),
    }
}

/// States that end on their own after a beat (success/fail acks).
fn transient(f: Face) -> bool {
    matches!(f, Face::Done | Face::Error)
}

/// Hook agents emit no thinking phase: silence this long inside an active
/// turn (prompt in, no tool/text/end event yet) is inferred as thinking.
const THINK_SILENCE: Duration = Duration::from_millis(1200);

fn lerp(a: (u8, u8, u8), b: (u8, u8, u8), t: f32) -> (u8, u8, u8) {
    let t = t.clamp(0.0, 1.0);
    (
        (a.0 as f32 + (b.0 as f32 - a.0 as f32) * t) as u8,
        (a.1 as f32 + (b.1 as f32 - a.1 as f32) * t) as u8,
        (a.2 as f32 + (b.2 as f32 - a.2 as f32) * t) as u8,
    )
}

fn rand_u64(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *seed >> 33
}

/// Keep the zoomed puppet from being panned fully out of the window: when
/// it is bigger than the window it must keep covering it, when smaller it
/// must stay inside — both reduce to a +-|draw - window|/2 bound per axis.
fn clamp_pan(pan: &mut (f32, f32), zoom: f32, w: f32, h: f32) {
    let lx = (w * zoom - w).abs() / 2.0;
    let ly = (h * zoom - h).abs() / 2.0;
    pan.0 = pan.0.clamp(-lx, lx);
    pan.1 = pan.1.clamp(-ly, ly);
}


// ---------------------------------------------------------------- proxy
// The events live on the wire between the agent and the provider. We do not
// hook the agent and do not spawn it: the agent points its base URL at our
// proxy port, we forward every byte to the real provider untouched, and on
// the side we read the stream. One code path, provider-agnostic (anything that
// speaks OpenAI-compatible SSE/JSON), tolerant (unknown fields skipped).

fn proxy_port() -> u16 {
    std::env::var("CIEL_PROXY_PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8791)
}

fn proxy_upstream() -> (String, u16) {
    let raw = std::env::var("CIEL_PROXY_UPSTREAM").unwrap_or_else(|_| "127.0.0.1:8888".into());
    match raw.rsplit_once(':') {
        Some((h, p)) => (h.to_string(), p.parse().unwrap_or(8888)),
        None => (raw, 8888),
    }
}

fn emit(proxy_tx: &mpsc::Sender<String>, phase: &str, extra: Value) {
    let mut obj = match extra {
        Value::Object(map) => map,
        _ => serde_json::Map::new(),
    };
    obj.insert("kind".into(), json!("ciel-agent"));
    obj.insert("phase".into(), json!(phase));
    eprintln!("[proxy] emit {phase}");
    let _ = proxy_tx.send(json!({"event": Value::Object(obj)}).to_string());
}

/// Tap one agent request: a fresh user message starts a turn; tool results
/// are results (deduped per connection so a repeated history does not
/// re-emit the same tool result every step).
fn proxy_request(
    body: &[u8],
    proxy_tx: &mpsc::Sender<String>,
    seen: &mut HashSet<String>,
) {
    let Ok(v) = serde_json::from_slice::<Value>(body) else {
        return;
    };
    let Some(msgs) = v.get("messages").and_then(Value::as_array) else {
        return;
    };
    let mut fresh_user = false;
    for m in msgs {
        match m.get("role").and_then(Value::as_str).unwrap_or("") {
            "user" => {
                if m.get("content").and_then(Value::as_str).is_some() {
                    fresh_user = true;
                }
            }
            "tool" => {
                let id = m
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let is_err = m.get("is_error").and_then(Value::as_bool).unwrap_or(false)
                    || m.get("content").and_then(Value::as_str).unwrap_or("").contains("is_error");
                if seen.insert(id) {
                    emit(proxy_tx, "tool_result", json!({"is_error": is_err}));
                }
            }
            _ => {}
        }
    }
    if fresh_user {
        emit(proxy_tx, "turn_start", json!({}));
    }
}

/// Tap streamed SSE chunks: reasoning deltas are thinking, content deltas
/// are text, tool_calls are tool_use, finish_reason ends the turn.
fn proxy_sse_line(
    rest: &str,
    proxy_tx: &mpsc::Sender<String>,
    finished: &mut bool,
) {
    if rest.trim() == "[DONE]" {
        return;
    }
    let Ok(v) = serde_json::from_str::<Value>(rest) else {
        return;
    };
    let Some(choice) = v.get("choices").and_then(Value::as_array).and_then(|a| a.first()) else {
        return;
    };
    if !*finished && choice.get("finish_reason").and_then(Value::as_str).is_some() {
        *finished = true;
        emit(proxy_tx, "result", json!({"is_error": false}));
    }
    let Some(delta) = choice.get("delta") else { return };
    if delta.get("reasoning_content").and_then(Value::as_str).map(|s| !s.is_empty()).unwrap_or(false) {
        emit(proxy_tx, "thinking", json!({}));
    }
    if delta.get("content").and_then(Value::as_str).map(|s| !s.is_empty()).unwrap_or(false) {
        emit(proxy_tx, "text", json!({}));
    }
    if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
        for tc in tcs {
            if let Some(name) = tc.pointer("/function/name").and_then(Value::as_str) {
                if !name.is_empty() {
                    emit(proxy_tx, "tool_use", json!({"name": name}));
                }
            }
        }
    }
}

/// Tap one non-streamed JSON response body.
fn proxy_json_response(
    v: &Value,
    proxy_tx: &mpsc::Sender<String>,
    finished: &mut bool,
) {
    let Some(choice) = v.get("choices").and_then(Value::as_array).and_then(|a| a.first()) else {
        return;
    };
    if let Some(msg) = choice.get("message") {
        if msg.get("reasoning_content").and_then(Value::as_str).map(|s| !s.is_empty()).unwrap_or(false) {
            emit(proxy_tx, "thinking", json!({}));
        }
        if msg.get("content").and_then(Value::as_str).map(|s| !s.is_empty()).unwrap_or(false) {
            emit(proxy_tx, "text", json!({}));
        }
        if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                if let Some(name) = tc.pointer("/function/name").and_then(Value::as_str) {
                    if !name.is_empty() {
                        emit(proxy_tx, "tool_use", json!({"name": name}));
                    }
                }
            }
        }
    }
    if !*finished && choice.get("finish_reason").and_then(Value::as_str).is_some() {
        *finished = true;
        emit(proxy_tx, "result", json!({"is_error": false}));
    }
}

#[derive(Default)]
struct ProxyState {
    buf: Vec<u8>,
    mode: u8, // 0 unknown, 1 sse, 2 json
    finished: bool,
}

fn proxy_feed(
    state: &mut ProxyState,
    bytes: &[u8],
    proxy_tx: &mpsc::Sender<String>,
) {
    state.buf.extend_from_slice(bytes);
    if state.mode == 0 {
        if let Some(p) = state.buf.windows(4).position(|w| w == b"\r\n\r\n") {
            let head = String::from_utf8_lossy(&state.buf[..p]).to_lowercase();
            state.mode = if head.contains("text/event-stream") { 1 } else { 2 };
        } else if state.buf.len() > 1_048_576 {
            state.mode = 2;
        }
        if state.mode != 0 {
            eprintln!("[proxy] mode -> {}", state.mode);
        }
    }
    if state.mode == 1 {
        loop {
            let Some(pos) = state.buf.iter().position(|&b| b == b'\n') else { break };
            let line: Vec<u8> = state.buf.drain(..=pos).collect();
            let line = String::from_utf8_lossy(&line).trim_end().to_string();
            let Some(rest) = line.strip_prefix("data: ") else { continue };
            proxy_sse_line(rest, proxy_tx, &mut state.finished);
        }
    } else if state.mode == 2 {
        // Wait for the whole body, then parse it once.
        if let Ok(v) = serde_json::from_slice::<Value>(&state.buf) {
            proxy_json_response(&v, proxy_tx, &mut state.finished);
            state.buf.clear();
        } else if state.buf.len() > 64 * 1024 * 1024 {
            state.buf.clear(); // runaway guard
        }
    }
}

async fn handle_conn(
    mut client: tokio::net::TcpStream,
    proxy_tx: mpsc::Sender<String>,
) -> std::io::Result<()> {
    // Request head.
    let mut head: Vec<u8> = Vec::new();
    let mut buf = [0u8; 8192];
    let mut head_end = None;
    while head_end.is_none() {
        let n = client.read(&mut buf).await?;
        if n == 0 {
            return Ok(());
        }
        head.extend_from_slice(&buf[..n]);
        if let Some(p) = head.windows(4).position(|w| w == b"\r\n\r\n") {
            head_end = Some(p + 4);
        }
        if head.len() > 1_048_576 {
            return Err(std::io::Error::other("request head too large"));
        }
    }
    let head_end = head_end.unwrap();
    let head_str = String::from_utf8_lossy(&head[..head_end]).to_string();
    let mut lines = head_str.lines();
    let req_line = lines.next().unwrap_or("").to_string();
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut content_length = 0usize;
    let mut is_chunked = false;
    for l in lines {
        if let Some((k, v)) = l.split_once(':') {
            match k.trim().to_lowercase().as_str() {
                "content-length" => content_length = v.trim().parse().unwrap_or(0),
                "transfer-encoding" => is_chunked = v.trim().to_lowercase().contains("chunked"),
                _ => {}
            }
        }
    }
    // Request body (content-length case; chunked bodies just stream through).
    let mut body: Vec<u8> = head[head_end..].to_vec();
    if method == "POST" && !is_chunked {
        while body.len() < content_length {
            let n = client.read(&mut buf).await?;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&buf[..n]);
        }
        let mut seen = HashSet::new();
        proxy_request(&body, &proxy_tx, &mut seen);
    }
    // Hook ingest: an agent with HTTP hooks (qwen-code today) POSTs its raw
    // hook payload here. Map it onto the phase contract and answer with a
    // JSON body — hooks only parse the response as JSON when the Content-Type
    // says so, anything else would be injected into the agent as a message.
    if method == "POST" && path == "/phase" {
        match serde_json::from_slice::<Value>(&body) {
            Ok(payload) => {
                if let Some((phase, extra)) = hook_to_phase(&payload) {
                    emit(&proxy_tx, &phase, extra);
                }
            }
            Err(e) => eprintln!("[ingest] bad hook payload: {e}"),
        }
        const RESP: &str = "{\"continue\":true}";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{RESP}",
            RESP.len()
        );
        let _ = client.write_all(resp.as_bytes()).await;
        return Ok(());
    }
    // Upstream connection, then byte-for-byte passthrough in both directions.
    let (uh, up_port) = proxy_upstream();
    let mut upstream = tokio::net::TcpStream::connect((uh, up_port)).await?;
    upstream.write_all(&head[..head_end]).await?;
    if !is_chunked {
        upstream.write_all(&body).await?;
    }
    let (mut ur, mut uw) = upstream.into_split();
    let (mut cr, mut cw) = client.into_split();
    let proxy_tx2 = proxy_tx.clone();
    let proxy_task = tokio::spawn(async move {
        let mut state = ProxyState::default();
        let mut rbuf = [0u8; 16384];
        loop {
            match ur.read(&mut rbuf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if cw.write_all(&rbuf[..n]).await.is_err() {
                        break;
                    }
                    proxy_feed(&mut state, &rbuf[..n], &proxy_tx2);
                }
            }
        }
    });
    let mut rbuf = [0u8; 16384];
    loop {
        match cr.read(&mut rbuf).await {
            Ok(0) | Err(_) => break,
            Ok(n) => {
                if uw.write_all(&rbuf[..n]).await.is_err() {
                    break;
                }
            }
        }
    }
    proxy_task.abort();
    Ok(())
}

/// Map a raw agent hook payload (qwen-code HTTP-hook shape: common fields
/// `hook_event_name` plus event-specific ones) onto the phase contract.
/// Tolerant by rule: unknown events and missing fields are skipped, never
/// errors — the hook contract is forward-extensible and other agents will
/// post slightly different shapes.
fn hook_to_phase(payload: &Value) -> Option<(String, Value)> {
    let event = payload.get("hook_event_name").and_then(|v| v.as_str())?;
    let field = |key: &str| {
        payload
            .get(key)
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string()
    };
    let (phase, extra) = match event {
        "UserPromptSubmit" | "SessionStart" => ("turn_start".to_string(), json!({})),
        "PreToolUse" => ("tool_use".to_string(), json!({"name": field("tool_name")})),
        "PostToolUse" => ("tool_result".to_string(), json!({"is_error": false})),
        "PostToolUseFailure" => ("tool_result".to_string(), json!({"is_error": true})),
        "MessageDisplay" => ("text".to_string(), json!({})),
        "Stop" => ("result".to_string(), json!({"is_error": false})),
        "StopFailure" => {
            // qwen-code names the failure reason `error` (with `error_details`);
            // `error_type` stays as a fallback for other agents' shapes
            let reason = payload
                .get("error")
                .and_then(Value::as_str)
                .or_else(|| payload.get("error_type").and_then(Value::as_str))
                .unwrap_or("unknown");
            ("error".to_string(), json!({"is_error": true, "message": reason}))
        }
        other => {
            eprintln!("[ingest] hook event {other} has no face yet — ignored");
            return None;
        }
    };
    eprintln!("[ingest] hook {event} -> {phase}");
    Some((phase, extra))
}

/// The proxy runs on its own single-threaded tokio runtime; phases go
/// straight into the render channel, no hub involved.
fn proxy_thread(proxy_tx: mpsc::Sender<String>) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(proxy_loop(proxy_tx));
}

async fn proxy_loop(proxy_tx: mpsc::Sender<String>) {
    let port = proxy_port();
    let listener = match tokio::net::TcpListener::bind(("127.0.0.1", port)).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("[avatar] proxy bind :{port} failed: {e}");
            return;
        }
    };
    println!(
        "[avatar] proxy on 127.0.0.1:{port} — point your agent's base URL here, e.g. --openai-base-url http://127.0.0.1:{port}/v1"
    );
    loop {
        let (stream, addr) = match listener.accept().await {
            Ok(x) => x,
            Err(e) => {
                eprintln!("[avatar] proxy accept: {e}");
                continue;
            }
        };
        let proxy_tx = proxy_tx.clone();
        tokio::spawn(async move {
            if let Err(e) = handle_conn(stream, proxy_tx).await {
                eprintln!("[avatar] proxy {addr}: {e}");
            }
        });
    }
}

// ---------------------------------------------------------------- main

fn main() {
    // Model path: CIEL_MODEL overrides; default to the bundled ai-claude
    // puppet, found relative to either the project dir or the crate dir.
    let model_path = std::env::var("CIEL_MODEL").unwrap_or_else(|_| {
        ["avatar/assets/ai-claude.livliv", "assets/ai-claude.livliv"]
            .into_iter()
            .find(|p| Path::new(p).exists())
            .unwrap_or("assets/ai-claude.livliv")
            .to_string()
    });
    let mut puppet = match livliv::Puppet::load(Path::new(&model_path)) {
        Ok(p) => {
            let [cw, ch] = p.canvas_size();
            println!(
                "[avatar] puppet '{}' ({cw}x{ch}) from {model_path}",
                p.model_name()
            );
            Some(p)
        }
        Err(e) => {
            eprintln!("[avatar] puppet load failed ({e}) — falling back to box");
            None
        }
    };
    // Portrait puppet: the window aspect follows the model canvas so frames
    // are never stretched; the box demo is wide.
    let (W, H) = if let Some(p) = puppet.as_ref() {
        let [cw, ch] = p.canvas_size();
        (512.0f32, 512.0 * ch as f32 / cw as f32)
    } else {
        (640.0, 400.0)
    };
    const BW: f32 = 150.0;
    const BH: f32 = 100.0;
    const MARGIN: f32 = 60.0;

    unsafe {
        if !SDL_Init(SDL_INIT_VIDEO) {
            eprintln!("SDL_Init failed: {}", sdl_err());
            std::process::exit(1);
        }
        let title = b"ciel-avatar\0";
        let win = SDL_CreateWindow(
            title.as_ptr() as *const c_char,
            W as i32,
            H as i32,
            SDL_WINDOW_BORDERLESS | SDL_WINDOW_ALWAYS_ON_TOP | SDL_WINDOW_TRANSPARENT,
        );
        if win.is_null() {
            eprintln!("SDL_CreateWindow failed: {}", sdl_err());
            std::process::exit(1);
        }
        SDL_SetWindowPosition(win, 500, 350);
        let renderer = SDL_CreateRenderer(win, std::ptr::null());
        if renderer.is_null() {
            eprintln!("SDL_CreateRenderer failed: {}", sdl_err());
            SDL_DestroyWindow(win);
            SDL_Quit();
            std::process::exit(1);
        }
        SDL_SetRenderDrawBlendMode(renderer, SDL_BLENDMODE_BLEND);

        // Streaming RGBA32 texture for puppet frames; box mode needs none.
        let mut puppet_tex = std::ptr::null_mut();
        if puppet.is_some() {
            let (fw, fh) = puppet.as_ref().unwrap().frame_size();
            puppet_tex = SDL_CreateTexture(
                renderer,
                SDL_PIXELFORMAT_RGBA32,
                SDL_TEXTUREACCESS_STREAMING,
                fw as i32,
                fh as i32,
            );
            if puppet_tex.is_null() {
                eprintln!(
                    "[avatar] SDL_CreateTexture failed: {} — falling back to box",
                    sdl_err()
                );
                puppet = None;
            } else {
                SDL_SetTextureScaleMode(puppet_tex, SDL_SCALEMODE_LINEAR);
            }
        }

        // stdout is block-buffered when redirected to a file; keep the
        // face/proxy log live regardless of where stdout points.
        std::thread::spawn(|| loop {
            std::io::stdout().flush().ok();
            std::thread::sleep(Duration::from_millis(200));
        });

        let (tx_main, rx_main) = mpsc::channel::<String>();
        let tx_proxy = tx_main.clone();
        std::thread::spawn(move || proxy_thread(tx_proxy));

        let mut pos = (W / 2.0 - BW / 2.0, H / 2.0 - BH / 2.0);
        let mut target = pos;
        // CIEL_FACE pins the starting face (e.g. "shy") so expressions can be
        // verified on screen without an agent event landing first.
        let mut face = std::env::var("CIEL_FACE")
            .ok()
            .and_then(|v| match v.to_ascii_lowercase().as_str() {
                "idle" => Some(Face::Idle),
                "thinking" => Some(Face::Thinking),
                "tool_use" => Some(Face::ToolUse),
                "debug_fail" => Some(Face::DebugFail),
                "writing" => Some(Face::Writing),
                "error" => Some(Face::Error),
                "done" => Some(Face::Done),
                "shy" => Some(Face::Shy),
                _ => None,
            })
            .unwrap_or(Face::Idle);
        let mut state_since = Instant::now();
        let mut turn_active = false;
        let mut last_event = Instant::now();
        let mut seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos() as u64;
        let mut event = [0u8; 128]; // SDL_Event union is padded to 128 bytes
        let t0 = Instant::now();
        let mut last_frame = t0;
        // Mouse-wheel zoom scales the puppet inside the fixed window (it may
        // overflow and get clipped); left-drag pans it back into view.
        // CIEL_ZOOM sets the initial zoom (0.4–2.5), handy as a default or
        // for verifying sharpness at high zoom without scrolling.
        let mut zoom = std::env::var("CIEL_ZOOM")
            .ok()
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(1.0)
            .clamp(0.4, 2.5);
        let mut pan = (0.0f32, 0.0f32);
        let mut dragging = false;
        // A press counts as a click (shy reaction) only while it barely
        // moved and was released fast — anything else was a pan drag.
        let mut press_move = 0.0f32;
        let mut press_t = Instant::now();

        'main: loop {
            // 1. drain proxy phases; map phase -> face
            while let Ok(msg) = rx_main.try_recv() {
                let Ok(v) = serde_json::from_str::<Value>(&msg) else {
                    continue;
                };
                let Some(ev) = v.get("event") else { continue };
                let phase = ev.get("phase").and_then(Value::as_str).unwrap_or("");
                let is_error = ev.get("is_error").and_then(Value::as_bool).unwrap_or(false);
                let name = ev.get("name").and_then(Value::as_str).unwrap_or("");
                last_event = Instant::now();
                match phase {
                    "turn_start" => turn_active = true,
                    "result" | "error" => turn_active = false,
                    _ => {}
                }
                let next = face_for(phase, is_error);
                if next != face {
                    face = next;
                    state_since = Instant::now();
                    let err = if is_error { "+ERR" } else { "" };
                    let who = if name.is_empty() { String::new() } else { format!(" ({name})") };
                    let msg = ev.get("message").and_then(Value::as_str).unwrap_or("");
                    let why = if msg.is_empty() { String::new() } else { format!(" {msg}") };
                    println!("[avatar] face -> {face:?} (phase {phase}{err}{who}{why})");
                    // slide only on salient phases; chit-chat stays put
                    if matches!(
                        face,
                        Face::Thinking | Face::ToolUse | Face::DebugFail | Face::Error
                    ) {
                        let u = rand_u64(&mut seed);
                        let tx = (u >> 1) as f32 / (1u64 << 31) as f32 - 1.0; // -1..1
                        let ty = (rand_u64(&mut seed) >> 1) as f32 / (1u64 << 31) as f32 - 1.0;
                        target.0 = MARGIN + (tx + 1.0) * 0.5 * (W - BW - 2.0 * MARGIN);
                        target.1 = MARGIN + (ty + 1.0) * 0.5 * (H - BH - 2.0 * MARGIN);
                    }
                }
            }
            // transient acks decay back to idle
            if transient(face) && state_since.elapsed() > Duration::from_millis(1200) {
                face = Face::Idle;
                state_since = Instant::now();
                println!("[avatar] face -> Idle (ack decayed)");
            }
            // the shy reaction fades after a beat unless an agent event lands
            if face == Face::Shy && state_since.elapsed() > Duration::from_millis(2500) {
                face = Face::Idle;
                state_since = Instant::now();
                println!("[avatar] face -> Idle (shy faded)");
            }
            // no thinking phase exists on the hook path: infer it from
            // silence while a turn is open; any real event overrides
            if turn_active && face == Face::Idle && last_event.elapsed() > THINK_SILENCE {
                face = Face::Thinking;
                state_since = Instant::now();
                println!(
                    "[avatar] face -> Thinking (inferred, {}s silent)",
                    last_event.elapsed().as_secs_f32()
                );
            }

            // 2. animate: idle bob + ease toward target
            let t = t0.elapsed().as_secs_f32();
            pos.0 += (target.0 - pos.0) * 0.10;
            pos.1 += (target.1 - pos.1) * 0.10;
            let bx = pos.0 + 8.0 * (t * 0.7).sin();
            let by = pos.1 + 6.0 * (t * 1.1).sin();
            let pulse = 0.30 + 0.15 * (t * 2.0).sin().abs();
            let body = lerp((245, 245, 245), accent(face), pulse);
            // failure shake
            let shake = if matches!(face, Face::DebugFail | Face::Error) {
                3.0 * (t * 40.0).sin()
            } else {
                0.0
            };

            // 3. draw: puppet frame, or the box demo when there is no model.
            SDL_SetRenderDrawColor(renderer, 0, 0, 0, 0);
            SDL_RenderClear(renderer);
            if let Some(p) = puppet.as_mut() {
                let now = Instant::now();
                let dt = now.duration_since(last_frame).as_secs_f32().clamp(0.0, 0.05);
                last_frame = now;
                let frame = p.step(dt, face);
                let ok = !frame.rgba.is_empty()
                    && SDL_UpdateTexture(
                        puppet_tex,
                        std::ptr::null(),
                        frame.rgba.as_ptr() as *const c_void,
                        frame.stride as i32,
                    );
                if ok {
                    let dw = W * zoom;
                    let dh = H * zoom;
                    let dst = SDL_FRect {
                        x: (W - dw) / 2.0 + pan.0,
                        y: (H - dh) / 2.0 + pan.1,
                        w: dw,
                        h: dh,
                    };
                    SDL_RenderTexture(renderer, puppet_tex, std::ptr::null(), &dst);
                }
            } else {
                // Box fallback: opaque pixels only — SDL3 mis-blends
                // semi-transparent draws on transparent Wayland surfaces.
                let bx = bx + shake;
                let by = by + shake * 0.5;
                let shadow = SDL_FRect { x: bx - 6.0, y: by - 6.0, w: BW + 12.0, h: BH + 12.0 };
                SDL_SetRenderDrawColor(renderer, 18, 18, 22, 255);
                SDL_RenderFillRect(renderer, &shadow);
                let body_r = SDL_FRect { x: bx, y: by, w: BW, h: BH };
                SDL_SetRenderDrawColor(renderer, body.0, body.1, body.2, 255);
                SDL_RenderFillRect(renderer, &body_r);
                // eyes: thinking looks up, tool-use squints, idle blinks
                let blink = face == Face::Idle && (t % 3.7) < 0.12;
                let (ew, eh, ey) = match face {
                    Face::Thinking => (14.0, 14.0, 18.0),
                    Face::ToolUse => (18.0, 10.0, 34.0),
                    Face::Shy => (18.0, 8.0, 32.0),
                    _ => (18.0, 26.0, 28.0),
                };
                let eh = if blink { 3.0 } else { eh };
                let eye = |dx: f32| SDL_FRect { x: bx + dx, y: by + ey, w: ew, h: eh };
                SDL_SetRenderDrawColor(renderer, 30, 30, 34, 255);
                SDL_RenderFillRect(renderer, &eye(38.0));
                SDL_RenderFillRect(renderer, &eye(94.0));
                // mouth: writing babbles, tool-use is a small ok-surface, failures gasp
                let (mw, mh, my) = match face {
                    Face::Writing => (32.0, 6.0 + 10.0 * (t * 9.0).sin().abs(), 68.0),
                    Face::ToolUse => (12.0, 12.0, 66.0),
                    Face::DebugFail | Face::Error => (40.0, 14.0, 64.0),
                    _ => (32.0, 6.0, 68.0),
                };
                let mouth = SDL_FRect { x: bx + (BW - mw) / 2.0, y: by + my, w: mw, h: mh };
                SDL_RenderFillRect(renderer, &mouth);
                if face == Face::Shy {
                    SDL_SetRenderDrawColor(renderer, 255, 140, 170, 170);
                    let cheek = |dx: f32| {
                        SDL_FRect { x: bx + dx, y: by + 50.0, w: 22.0, h: 12.0 }
                    };
                    SDL_RenderFillRect(renderer, &cheek(20.0));
                    SDL_RenderFillRect(renderer, &cheek(108.0));
                }
            }
            SDL_RenderPresent(renderer);

            // 4. window events: only a real window close quits. (Any key used
            //    to quit too, but the floating overlay grabs focus and stray
            //    keystrokes kept killing it — an overlay must live like a pet.)
            while SDL_PollEvent(&mut event[0] as *mut u8 as *mut c_void) {
                let ty = u32::from_le_bytes([event[0], event[1], event[2], event[3]]);
                if ty == SDL_EVENT_QUIT {
                    eprintln!("[avatar] exiting on window close");
                    break 'main;
                } else if ty == SDL_EVENT_MOUSE_WHEEL {
                    // SDL3 SDL_MouseWheelEvent: y (f32) at byte 28, direction
                    // (i32) at byte 32. y > 0 = away from user (scroll up).
                    let y = f32::from_le_bytes([event[28], event[29], event[30], event[31]]);
                    let dir = i32::from_le_bytes([event[32], event[33], event[34], event[35]]);
                    // FLIPPED = natural scrolling; normalize so positive is
                    // always "away from user" regardless of the setting.
                    let y = if dir == 1 { -y } else { y };
                    if y != 0.0 {
                        zoom = (zoom * 1.1f32.powf(y)).clamp(0.4, 2.5);
                        clamp_pan(&mut pan, zoom, W, H);
                        eprintln!("[avatar] zoom -> {zoom:.2}");
                    }
                } else if ty == SDL_EVENT_MOUSE_BUTTON_DOWN || ty == SDL_EVENT_MOUSE_BUTTON_UP {
                    // SDL3 SDL_MouseButtonEvent: button (u8) at byte 24.
                    if event[24] == 1 {
                        let down = ty == SDL_EVENT_MOUSE_BUTTON_DOWN;
                        if down {
                            press_move = 0.0;
                            press_t = Instant::now();
                        } else if press_move < 8.0 && press_t.elapsed() < Duration::from_millis(500) {
                            face = Face::Shy;
                            state_since = Instant::now();
                            println!("[avatar] face -> Shy (clicked)");
                        }
                        // 1 = left button; drag only pans while held.
                        dragging = down;
                    }
                } else if ty == SDL_EVENT_MOUSE_MOTION && dragging {
                    // SDL3 SDL_MouseMotionEvent: xrel (f32) at byte 36,
                    // yrel (f32) at byte 40 — relative motion in pixels.
                    let rx = f32::from_le_bytes([event[36], event[37], event[38], event[39]]);
                    let ry = f32::from_le_bytes([event[40], event[41], event[42], event[43]]);
                    press_move += rx.abs() + ry.abs();
                    pan.0 += rx;
                    pan.1 += ry;
                    clamp_pan(&mut pan, zoom, W, H);
                }
            }
            SDL_Delay(15);
        }
        if !puppet_tex.is_null() {
            SDL_DestroyTexture(puppet_tex);
        }
        SDL_DestroyRenderer(renderer);
        SDL_DestroyWindow(win);
        SDL_Quit();
    }
}
