//! Library page — everything produced by using ciel: chat history today,
//! generated media once the backend supports it.

#![allow(non_snake_case)]

use dioxus::prelude::*;

use crate::app::{fmt_k, AppState, Chat};

#[derive(Clone, Copy, PartialEq)]
enum LibTab {
    Chats,
    Media,
}

/// Epoch seconds -> "Dec 23, 14:05" (local time).
fn fmt_date(epoch: i64) -> String {
    use chrono::TimeZone;
    chrono::Local
        .timestamp_opt(epoch, 0)
        .single()
        .map(|d| d.format("%b %d, %H:%M").to_string())
        .unwrap_or_else(|| "—".into())
}

pub fn LibraryPage() -> Element {
    let st = use_context::<AppState>();
    let mut tab = use_signal(|| LibTab::Chats);
    let mut filter = use_signal(String::new);

    let chats = st.chats.read().clone();
    let total_messages: usize = chats.iter().map(|c| c.messages.len()).sum();
    let tokens = st.stats.read().total_tokens;

    // Display order: most recently updated first, keeping original indices.
    let mut rows: Vec<(usize, Chat)> = chats.iter().cloned().enumerate().collect();
    let f = filter().to_lowercase();
    rows.retain(|(_, c)| f.is_empty() || c.title.to_lowercase().contains(&f));
    rows.sort_by(|a, b| b.1.updated.cmp(&a.1.updated));

    rsx! {
        div { class: "page",
            div { class: "page-head",
                div { class: "page-title", "Library" }
                div { class: "page-sub", "Your activity in ciel — conversations and generated media." }
            }
            div { class: "lib-stats",
                span { "{chats.len()} chats" }
                span { class: "sep", "·" }
                span { "{total_messages} messages" }
                span { class: "sep", "·" }
                span { "{fmt_k(tokens as usize)} tokens" }
            }
            div { class: "tabs",
                button {
                    class: if tab() == LibTab::Chats { "tab on" } else { "tab" },
                    onclick: move |_| tab.set(LibTab::Chats),
                    "Chats"
                }
                button {
                    class: if tab() == LibTab::Media { "tab on" } else { "tab" },
                    onclick: move |_| tab.set(LibTab::Media),
                    "Media"
                }
            }
            if tab() == LibTab::Chats {
                input {
                    class: "lib-filter",
                    value: "{filter}",
                    placeholder: "Filter chats…",
                    oninput: move |e| filter.set(e.value()),
                }
                if rows.is_empty() {
                    div { class: "empty", "No conversations yet — ask something in the chat." }
                }
                for (i, chat) in rows {
                    {
                        let st_open = st.clone();
                        let st_del = st.clone();
                        rsx! {
                            div {
                                key: "{i}",
                                class: "lib-row",
                                div { class: "lib-row-main",
                                    div { class: "lib-title", "{chat.title}" }
                                    div { class: "lib-meta",
                                        "{chat.messages.len()} messages · {fmt_date(chat.updated)}"
                                    }
                                }
                                button {
                                    class: "pill-btn sm",
                                    onclick: move |_| st_open.open_chat(i),
                                    "Open"
                                }
                                button {
                                    class: "icon-btn del",
                                    title: "Delete",
                                    aria_label: "Delete",
                                    onclick: move |_| st_del.delete_chat(i),
                                    "×"
                                }
                            }
                        }
                    }
                }
            } else {
                div { class: "empty",
                    b { "No generated media yet." }
                    " Images and other files created by ciel will appear here once the backend supports generation."
                }
            }
        }
    }
}
