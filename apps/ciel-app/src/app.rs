//! Chat UI for ciel — renderer-agnostic: the same component tree renders
//! under the webview renderer (dioxus-desktop), Dioxus Native (Blitz) and web.
//!
//! Implements the v5 design: persistent sidebar with chat recents, centered
//! composer for the empty state, streaming transcript with the composer
//! pinned to the bottom. No placeholder content — everything on screen works.

// Dioxus component functions are conventionally PascalCase.
#![allow(non_snake_case)]

use dioxus::prelude::*;
use dioxus::prelude::dioxus_html::ModifiersInteraction;

use crate::api::{self, ChatMessage};

/// One chat message.
#[derive(Clone, Debug, PartialEq)]
struct Message {
    role: String,
    content: String,
}

/// A conversation shown in Recents.
#[derive(Clone, Debug)]
struct Chat {
    title: String,
    messages: Vec<Message>,
}

impl Chat {
    fn fresh() -> Self {
        Self { title: "New chat".into(), messages: Vec::new() }
    }
}

/// Inline stylesheet — kept inline so the MVP builds with plain cargo.
/// Flat base00-base0F warm-neutral palette, no gradients.
const CSS: &str = r#"
:root {
  --bg: #1B1B1C;
  --surface: #252527;
  --surface2: #343336;
  --faint: #776B65;
  --muted: #AA9B90;
  --text: #D0C3B7;
  --strong: #E9DCCB;
  --gold: #C5A477;
  --olive: #929B7C;
  --rose: #B88991;
}
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { height: 100%; }
body { font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; background: var(--bg); color: var(--text); }
.app { display: flex; height: 100vh; overflow: hidden; }

/* ---- sidebar ---- */
.sidebar { width: 232px; flex-shrink: 0; background: var(--surface); border-right: 1px solid var(--surface2); display: flex; flex-direction: column; padding: 14px 10px; gap: 14px; }
.app.nosidebar .sidebar { display: none; }
.brand { display: flex; align-items: center; gap: 9px; padding: 0 6px; }
.brand .mark { width: 26px; height: 26px; border-radius: 7px; background: var(--gold); color: var(--bg); display: flex; align-items: center; justify-content: center; font-size: 14px; }
.brand .name { font-weight: 700; font-size: 15px; color: var(--strong); letter-spacing: .3px; }
.brand .beta { font-size: 9px; letter-spacing: 1px; color: var(--faint); border: 1px solid var(--surface2); border-radius: 4px; padding: 1px 4px; }
.navbtn { display: flex; align-items: center; gap: 9px; width: 100%; background: none; border: none; color: var(--text); font-size: 13.5px; padding: 8px 10px; border-radius: 8px; cursor: pointer; font-family: inherit; }
.navbtn:hover { background: var(--surface2); }
.recents { flex: 1; overflow-y: auto; display: flex; flex-direction: column; gap: 2px; }
.recents .label { font-size: 11px; color: var(--faint); padding: 6px 10px 4px; }
.recent { display: flex; align-items: center; gap: 4px; border-radius: 8px; }
.recent button.open { flex: 1; text-align: left; background: none; border: none; color: var(--text); font-size: 13px; padding: 8px 10px; border-radius: 8px; cursor: pointer; font-family: inherit; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.recent button.open:hover { background: var(--surface2); }
.recent.active button.open { background: var(--surface2); color: var(--strong); }
.recent button.del { background: none; border: none; color: var(--faint); cursor: pointer; font-size: 13px; padding: 4px 8px; border-radius: 6px; visibility: hidden; }
.recent:hover button.del { visibility: visible; }
.recent button.del:hover { color: var(--rose); }
.foot { display: flex; align-items: center; gap: 9px; padding: 10px 8px 2px; border-top: 1px solid var(--surface2); }
.foot .avatar { width: 26px; height: 26px; border-radius: 50%; background: var(--surface2); color: var(--strong); display: flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 600; }
.foot .meta { display: flex; flex-direction: column; min-width: 0; }
.foot .meta .user { font-size: 12.5px; color: var(--text); }
.foot .meta input.addr { font-size: 10.5px; color: var(--faint); font-family: ui-monospace, monospace; background: none; border: none; border-bottom: 1px dashed transparent; padding: 0 0 1px; width: 100%; }
.foot .meta input.addr:focus { outline: none; color: var(--gold); }
.foot .meta input.addr.off { color: var(--rose); border-bottom-color: var(--rose); }

/* ---- main ---- */
.main { flex: 1; display: flex; flex-direction: column; min-width: 0; }
.topbar { display: flex; align-items: center; padding: 10px 16px; gap: 10px; }
.topbar .toggle { background: none; border: none; color: var(--muted); font-size: 16px; cursor: pointer; padding: 4px 6px; border-radius: 6px; }
.topbar .toggle:hover { color: var(--text); background: var(--surface); }
.topbar .status { margin-left: auto; font-size: 11.5px; font-family: ui-monospace, monospace; color: var(--faint); }
.topbar .status .dot.on { color: var(--olive); }
.topbar .status .dot.off { color: var(--rose); }
.content { flex: 1; display: flex; flex-direction: column; min-height: 0; }

/* centered composer for the empty state */
.hub { flex: 1; display: flex; align-items: center; justify-content: center; padding: 20px; }
.hub .composer { width: 100%; max-width: 720px; }

/* transcript */
.transcript { flex: 1; overflow-y: auto; padding: 20px 20px 8px; display: flex; flex-direction: column; gap: 16px; }
.tinner { width: 100%; max-width: 720px; margin: 0 auto; display: flex; flex-direction: column; gap: 16px; }
.msg .role { font-size: 11px; text-transform: uppercase; letter-spacing: .8px; color: var(--faint); margin-bottom: 4px; }
.msg.user { align-self: flex-end; max-width: 85%; }
.msg.user .content { background: var(--surface); border: 1px solid var(--surface2); border-radius: 14px 14px 4px 14px; padding: 10px 14px; font-size: 14px; line-height: 1.55; white-space: pre-wrap; word-break: break-word; }
.msg.assistant .content { font-size: 14.5px; line-height: 1.6; white-space: pre-wrap; word-break: break-word; }
.msg.assistant .content::before { content: "✦ "; color: var(--gold); }
.errorbar { width: 100%; max-width: 720px; margin: 0 auto 8px; background: var(--surface); border: 1px solid var(--rose); color: var(--rose); border-radius: 8px; padding: 8px 12px; font-size: 13px; }

/* composer */
.composerbar { padding: 8px 20px 20px; display: flex; justify-content: center; }
.composerbar .composer { width: 100%; max-width: 720px; }
.composer { background: var(--surface); border: 1px solid var(--surface2); border-radius: 16px; padding: 12px 12px 8px 14px; }
.composer textarea { width: 100%; resize: none; background: none; border: none; color: var(--text); font-size: 14.5px; font-family: inherit; line-height: 1.5; min-height: 26px; max-height: 160px; }
.composer textarea:focus { outline: none; }
.composer textarea::placeholder { color: var(--faint); }
.composer .row { display: flex; align-items: center; gap: 6px; margin-top: 8px; }
.composer .spacer { flex: 1; }
.mchip { position: relative; display: flex; align-items: center; gap: 6px; background: none; border: 1px solid var(--surface2); border-radius: 9px; padding: 5px 9px; color: var(--muted); font-size: 12px; cursor: pointer; font-family: inherit; max-width: 260px; }
.mchip:hover { color: var(--text); }
.mchip .star { color: var(--gold); }
.mchip .mname { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.mchip .caret { color: var(--faint); font-size: 9px; }
.mpop { position: absolute; bottom: calc(100% + 6px); left: 0; min-width: 220px; background: var(--surface); border: 1px solid var(--surface2); border-radius: 10px; padding: 4px; z-index: 10; box-shadow: 0 6px 24px rgba(0,0,0,.4); }
.mpop button { display: block; width: 100%; text-align: left; background: none; border: none; color: var(--text); font-size: 12.5px; padding: 7px 10px; border-radius: 7px; cursor: pointer; font-family: inherit; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.mpop button:hover { background: var(--surface2); }
.mpop button.sel { color: var(--gold); }
.mpop .none { padding: 7px 10px; font-size: 12px; color: var(--faint); }
.send { width: 32px; height: 32px; border-radius: 50%; background: var(--gold); color: var(--bg); border: none; font-size: 15px; cursor: pointer; display: flex; align-items: center; justify-content: center; }
.send:disabled { background: var(--surface2); color: var(--faint); cursor: not-allowed; }

::-webkit-scrollbar { width: 8px; }
::-webkit-scrollbar-thumb { background: var(--surface2); border-radius: 4px; }
::-webkit-scrollbar-track { background: none; }
"#;

/// Fetch the model list for `url` and update the picker.
async fn fetch_models(
    client: reqwest::Client,
    url: String,
    mut models: Signal<Vec<String>>,
    mut model: Signal<String>,
    mut error: Signal<Option<String>>,
) {
    match api::list_models(&client, &url).await {
        Ok(list) => {
            models.set(list);
            if model().is_empty() && !models().is_empty() {
                model.set(models()[0].clone());
            }
        }
        Err(e) => {
            // A failed reconnect must clear the stale model list, otherwise
            // the UI keeps showing the old server as online.
            models.set(Vec::new());
            error.set(Some(format!("could not reach the local server: {e}")))
        }
    }
}

pub fn App() -> Element {
    let mut chats = use_signal(Vec::<Chat>::new);
    let mut active = use_signal(|| Option::<usize>::None);
    let mut input = use_signal(String::new);
    let models = use_signal(Vec::<String>::new);
    let mut model = use_signal(String::new);
    let mut show_models = use_signal(|| false);
    let mut show_sidebar = use_signal(|| true);
    let mut streaming = use_signal(|| false);
    let mut error = use_signal(|| Option::<String>::None);
    let mut server_url = use_signal(|| "http://127.0.0.1:8080".to_string());
    let client = use_hook(reqwest::Client::new);

    // Fetch the model list once on mount.
    let init_client = client.clone();
    let init_url = server_url();
    use_future(move || {
        let c = init_client.clone();
        let u = init_url.clone();
        async move {
            fetch_models(c, u, models, model, error).await;
        }
    });

    // Send the current input as a user turn and stream the assistant reply
    // into the active chat (creating one when needed).
    let send_client = client.clone();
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

        // Title the new chat after its first user message.
        {
            let mut w = chats.write();
            if let Some(chat) = w.get_mut(idx) {
                if chat.messages.is_empty() {
                    chat.title = text.chars().take(48).collect();
                }
                chat.messages.push(Message { role: "user".into(), content: text.clone() });
            }
        }
        let history: Vec<ChatMessage> = chats.read()[idx]
            .messages
            .iter()
            .map(|m| ChatMessage { role: m.role.clone(), content: m.content.clone() })
            .collect();

        let c = send_client.clone();
        let u = server_url();
        let m = model();
        streaming.set(true);
        spawn(async move {
            let result = api::stream_chat(&c, &u, &m, &history, |delta| {
                let mut w = chats.write();
                if let Some(chat) = w.get_mut(idx) {
                    if chat.messages.last().map(|x| x.role == "assistant").unwrap_or(false) {
                        chat.messages.last_mut().unwrap().content.push_str(&delta);
                    } else {
                        chat.messages.push(Message { role: "assistant".into(), content: delta });
                    }
                }
            })
            .await;
            streaming.set(false);
            if let Err(e) = result {
                error.set(Some(format!("generation failed: {e}")));
            }
        });
    };

    let mut open_chat = move |i: usize| {
        active.set(Some(i));
        error.set(None);
    };

    let mut delete_chat = move |i: usize| {
        chats.write().remove(i);
        // Re-index the active selection after removal.
        if let Some(a) = active() {
            if a == i {
                active.set(None);
            } else if a > i {
                active.set(Some(a - 1));
            }
        }
    };

    let mut new_chat = move || {
        active.set(None);
        error.set(None);
    };

    let mut toggle_sidebar = move || {
        let s = show_sidebar();
        show_sidebar.set(!s);
    };

    let online = !models().is_empty();
    let status_text = if online {
        format!("● {} model{} online", models().len(), if models().len() == 1 { "" } else { "s" })
    } else {
        "● offline".to_string()
    };
    let status_class = if online { "on" } else { "off" };
    let sidebar_class = if show_sidebar() { "app" } else { "app nosidebar" };

    // The composer, shared by the empty state and the transcript view.
    let composer = {
        let mut send_a = send.clone();
        let mut send_b = send.clone();
        rsx! {
            div { class: "composer",
                textarea {
                    value: "{input}",
                    placeholder: "Ask anything",
                    autofocus: true,
                    oninput: move |e| input.set(e.value()),
                    onkeydown: move |e: KeyboardEvent| {
                        if e.key() == Key::Named(NamedKey::Enter)
                            && !e.modifiers().contains(Modifiers::SHIFT)
                        {
                            e.prevent_default();
                            send_b();
                        }
                    },
                }
                div { class: "row",
                    div { class: "spacer" }
                    button {
                        class: "mchip",
                        title: "Model",
                        onclick: move |_| show_models.set(!show_models()),
                        span { class: "star", "✦" }
                        span { class: "mname",
                            if model().is_empty() { "no model" } else { "{model()}" }
                        }
                        span { class: "caret", "▾" }
                        if show_models() {
                            div { class: "mpop",
                                onclick: |e| e.stop_propagation(),
                                if models().is_empty() {
                                    div { class: "none", "no models — start ciel-server first" }
                                } else {
                                    for m in models().clone() {
                                        button {
                                            class: if *m == model() { "sel" } else { "" },
                                            onclick: move |e| {
                                                e.stop_propagation();
                                                model.set(m.clone());
                                                show_models.set(false);
                                            },
                                            "{m}"
                                        }
                                    }
                                }
                            }
                        }
                    }
                    button {
                        class: "send",
                        title: "Send",
                        disabled: streaming(),
                        onclick: move |_| send_a(),
                        "↑"
                    }
                }
            }
        }
    };

    let messages = active()
        .and_then(|i| chats().get(i).map(|c| c.messages.clone()))
        .unwrap_or_default();

    rsx! {
        div { class: "{sidebar_class}",
            style { {CSS} }

            // ---- sidebar ----
            div { class: "sidebar",
                div { class: "brand",
                    span { class: "mark", "✦" }
                    span { class: "name", "ciel" }
                    span { class: "beta", "BETA" }
                }
                button { class: "navbtn", onclick: move |_| new_chat(), "✎ New chat" }
                div { class: "recents",
                    if !chats().is_empty() {
                        div { class: "label", "Recents" }
                        for (i, chat) in chats().clone().into_iter().enumerate() {
                            div {
                                class: if active() == Some(i) { "recent active" } else { "recent" },
                                button { class: "open", title: "{chat.title}", onclick: move |_| open_chat(i), "{chat.title}" }
                                button { class: "del", title: "Delete", onclick: move |_| delete_chat(i), "×" }
                            }
                        }
                    }
                }
                div { class: "foot",
                    div { class: "avatar", "N" }
                    div { class: "meta",
                        span { class: "user", "nekonako" }
                        input {
                            class: if models().is_empty() { "addr off" } else { "addr" },
                            title: "ciel-server URL — edit and press Enter to reconnect",
                            value: "{server_url}",
                            spellcheck: false,
                            oninput: move |e| server_url.set(e.value()),
                            onkeydown: move |e: KeyboardEvent| {
                                if e.key() == Key::Named(NamedKey::Enter) {
                                    spawn(fetch_models(
                                        client.clone(),
                                        server_url(),
                                        models,
                                        model,
                                        error,
                                    ));
                                }
                            },
                        }
                    }
                }
            }

            // ---- main ----
            div { class: "main",
                div { class: "topbar",
                    button { class: "toggle", title: "Toggle sidebar", onclick: move |_| toggle_sidebar(), "⧉" }
                    span { class: "status",
                        span { class: "dot {status_class}", "{status_text}" }
                    }
                }
                div { class: "content",
                    if messages.is_empty() {
                        div { class: "hub", {composer} }
                    } else {
                        div { class: "transcript",
                            div { class: "tinner",
                                for msg in messages.iter() {
                                    div {
                                        class: if msg.role == "user" { "msg user" } else { "msg assistant" },
                                        div { class: "content", "{msg.content}" }
                                    }
                                }
                            }
                        }
                        if let Some(err) = error().clone() {
                            div { class: "composerbar",
                                div { class: "errorbar", "{err}" }
                            }
                        }
                        div { class: "composerbar", {composer} }
                    }
                }
            }
        }
    }
}
