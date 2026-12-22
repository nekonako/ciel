//! Settings page — backend API configuration, voice daemon info and data tools.

#![allow(non_snake_case)]

use dioxus::prelude::*;

use crate::api;
use crate::app::AppState;

#[cfg(target_arch = "wasm32")]
fn voice_probe_note() -> Element {
    rsx! {
        div { class: "settings-note",
            "In the browser build the daemon cannot be probed directly — run the UI and the daemon on the same machine, or use the native build."
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn voice_probe_note() -> Element {
    rsx! {
        div { class: "settings-note",
            "The sidebar voice button probes the daemon directly on this build."
        }
    }
}

/// One-click fill of the URL field with the host serving this page, for the
/// case where a saved hostname does not resolve on the current machine.
#[cfg(target_arch = "wasm32")]
fn use_page_host_button(mut url: Signal<String>) -> Element {
    rsx! {
        button {
            class: "pill-btn",
            onclick: move |_| { url.set(crate::app::default_server_url()); },
            "Use page host"
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn use_page_host_button(_url: Signal<String>) -> Element {
    rsx! {}
}

#[derive(Clone)]
enum TestState {
    Idle,
    Busy,
    Ok { model: Option<String>, ctx: usize },
    Err(String),
}

pub fn SettingsPage() -> Element {
    let st = use_context::<AppState>();
    let mut url = use_signal(|| st.server_url.read().clone());
    let test = use_signal(|| TestState::Idle);
    let confirm_clear = use_signal(|| false);
    let mut saved_flash = use_signal(|| false);

    // Each action closure owns its own AppState clone (signals are Copy
    // handles, so local `mut` copies keep every closure an `Fn`).
    let save_st = st.clone();
    let mut do_save = move || {
        let u = url().trim().to_string();
        if u.is_empty() {
            return;
        }
        save_st.apply_server_url(u);
        saved_flash.set(true);
    };

    let test_st = st.clone();
    let do_test = move || {
        let mut test = test;
        test.set(TestState::Busy);
        let c = test_st.client.clone();
        let u = url().trim().to_string();
        let mut test2 = test;
        spawn(async move {
            match api::list_models(&c, &u).await {
                Ok(list) => {
                    let (_, n) = api::health(&c, &u).await.unwrap_or((None, 0));
                    test2.set(TestState::Ok {
                        model: list.into_iter().next(),
                        ctx: n,
                    });
                }
                Err(e) => test2.set(TestState::Err(e)),
            }
        });
    };

    let clear_st = st.clone();
    let do_clear = move || {
        let mut confirm_clear = confirm_clear;
        if confirm_clear() {
            let mut chats = clear_st.chats;
            chats.write().clear();
            let mut active = clear_st.active;
            active.set(None);
            clear_st.persist_chats();
            let mut stats = clear_st.stats;
            stats.write().total_messages = 0;
            stats.write().total_tokens = 0;
            clear_st.persist_stats();
            confirm_clear.set(false);
        } else {
            confirm_clear.set(true);
        }
    };

    rsx! {
        div { class: "page",
            div { class: "page-head",
                div { class: "page-title", "Settings" }
                div { class: "page-sub", "Backend connection, voice and stored data." }
            }

            div { class: "settings-section",
                div { class: "sec-name", "Backend API" }
                label { class: "field-label", "ciel-server URL" }
                input {
                    class: "field",
                    value: "{url}",
                    spellcheck: false,
                    oninput: move |e| {
                        url.set(e.value());
                        saved_flash.set(false);
                    },
                }
                div { class: "settings-note",
                    "Defaults to the host serving this page on port 8080, so no setup is needed"
                    " when the UI and ciel-server run on the same machine. A saved loopback URL"
                    " is ignored while browsing from a remote machine."
                }
                div { class: "btn-row",
                    {use_page_host_button(url)}
                    button { class: "pill-btn", onclick: move |_| do_test(), "Test connection" }
                    button {
                        class: "pill-btn primary",
                        onclick: move |_| do_save(),
                        if saved_flash() { "Saved ✓" } else { "Save" }
                    }
                }
                if matches!(test(), TestState::Busy) {
                    div { class: "page-note", "Testing…" }
                }
                if let TestState::Ok { model, ctx } = test() {
                    div { class: "badge ok",
                        "Connected"
                        if let Some(m) = model {
                            " — {m}"
                        }
                        if ctx > 0 {
                            " · {ctx} tokens context"
                        }
                    }
                }
                if let TestState::Err(e) = test() {
                    div { class: "badge err", "{e}" }
                }
            }

            div { class: "settings-section",
                div { class: "sec-name", "Voice" }
                div { class: "settings-note",
                    "The local voice daemon listens on "
                    code { "ws://127.0.0.1:8765" }
                    " on the machine running ciel. Start it with "
                    code { "ciel-voice run" }
                    "."
                }
                {voice_probe_note()}
            }

            div { class: "settings-section",
                div { class: "sec-name", "Data" }
                div { class: "settings-note",
                    "Chat history and usage stats are stored locally (browser storage or the app data directory)."
                }
                div { class: "btn-row",
                    button {
                        class: if confirm_clear() { "pill-btn danger" } else { "pill-btn" },
                        onclick: move |_| do_clear(),
                        if confirm_clear() { "Confirm — delete all chats" } else { "Clear chat history" }
                    }
                }
            }
        }
    }
}
