//! Model Hub page — browse GGUF models on Hugging Face and fetch them into
//! the server's models directory (`POST /api/download`, SSE progress).

#![allow(non_snake_case)]

use dioxus::prelude::*;

use crate::api::{hf_files, hf_search, HubFile, HubModel, HUB_PAGE_SIZE};
use crate::app::{fmt_count, fmt_size, AppState, DownloadState};

/// Scroll the main column back to the top after changing hub pages.
fn scroll_page_top() {
    #[cfg(target_arch = "wasm32")]
    {
        use web_sys::{Document, Element};
        if let Some(doc) = web_sys::window().and_then(|w| w.document()) {
            if let Ok(Some(el)) = doc.query_selector(".main-col") {
                let _ = el.set_scroll_top(0);
            }
        }
    }
}

/// Run one Hugging Face search into the given signals.
async fn run_search(
    st: AppState,
    query: String,
    page: usize,
    mut results: Signal<Vec<HubModel>>,
    mut busy: Signal<bool>,
    mut load_err: Signal<Option<String>>,
) {
    busy.set(true);
    load_err.set(None);
    match hf_search(&st.client, &query, page).await {
        Ok(list) => results.set(list),
        Err(e) => load_err.set(Some(e)),
    }
    busy.set(false);
}

/// The per-file download control: idle button, live progress, ready badge
/// or retryable error, driven by the shared download-state map.
fn download_action(st: AppState, repo: String, filename: String) -> Element {
    let key = format!("{repo}/{filename}");
    let st_dl = st.clone();
    let repo_dl = repo.clone();
    let file_dl = filename.clone();
    // The GGUF may already sit in the models directory from an earlier
    // download (or a seeded directory): show it as Ready without a new fetch.
    let rel = format!("{repo}/{filename}");
    let already_local = st
        .local_files
        .read()
        .iter()
        .any(|f| f.path == rel || f.path == filename);
    let rel_dl = rel.clone();
    let session = st.downloads.read().get(&key).cloned();
    match (session, already_local) {
        (Some(DownloadState::Running(pct)), _) => rsx! {
            div { class: "dl-prog",
                div { class: "dl-bar", style: "width: {pct}%" }
                span { class: "dl-pct", "{pct}%" }
            }
        },
        (Some(DownloadState::Error(e)), _) => rsx! {
            div { class: "dl-err",
                span { class: "dl-err-msg", "{e}" }
                button {
                    class: "pill-btn sm",
                    onclick: move |_| { st_dl.start_download(&repo_dl, &file_dl); },
                    "Retry"
                }
            }
        },
        (Some(DownloadState::Done), _) | (None, true) => {
            let running_file = st.running_load.read().clone();
            let running = running_file.as_deref() == Some(file_dl.as_str())
                || running_file.as_deref() == Some(rel_dl.as_str());
            let loaded_file = st.loaded_file.read().clone();
            let loaded = loaded_file.as_deref() == Some(file_dl.as_str())
                || loaded_file.as_deref() == Some(rel_dl.as_str());
            let load_err = st.load_err.read().clone();
            rsx! {
                div { class: "dl-done",
                    span { class: "dl-ready", "✓ Ready" }
                    if running {
                        span { class: "dl-pct", "Loading…" }
                    } else if loaded {
                        span { class: "dl-loaded", "✓ Loaded — chat ready" }
                    } else {
                        button {
                            class: "pill-btn sm primary",
                            onclick: move |_| { st_dl.load_model(&rel_dl); },
                            "Run"
                        }
                    }
                    if let Some(e) = load_err {
                        span { class: "dl-err-msg", "{e}" }
                    }
                }
            }
        },
        (None, false) => rsx! {
            button {
                class: "pill-btn sm",
                onclick: move |_| { st_dl.start_download(&repo_dl, &file_dl); },
                "Download"
            }
        },
    }
}

pub fn HubPage() -> Element {
    let st = use_context::<AppState>();
    let mut query = use_signal(String::new);
    let results = use_signal(Vec::<HubModel>::new);
    let busy = use_signal(|| false);
    let load_err = use_signal(|| Option::<String>::None);
    let mut selected = use_signal(|| Option::<String>::None);
    let mut files = use_signal(Vec::<HubFile>::new);
    let mut files_busy = use_signal(|| false);
    let files_err = use_signal(|| Option::<String>::None);
    let mut page = use_signal(|| 0usize);

    // Initial load: trending GGUF repos by downloads, first page.
    let init_st = st.clone();
    use_future(move || {
        let st = init_st.clone();
        let results = results;
        let busy = busy;
        let load_err = load_err;
        async move {
            run_search(st, String::new(), 0, results, busy, load_err).await;
        }
    });

    let search_st = st.clone();
    let do_search = move || {
        let q = query.read().clone();
        // `mut` shadow keeps this closure `Fn` (Signal::set takes &mut self).
        let mut page_c = page;
        page_c.set(0);
        let st2 = search_st.clone();
        spawn(async move {
            run_search(st2, q, 0, results, busy, load_err).await;
        });
    };

    // Pager: step one Hugging Face page at a time and scroll back to the top.
    let pager_st = st.clone();
    let pager_query = query;
    let pager_results = results;
    let pager_busy = busy;
    let pager_err = load_err;
    let mut pager_page = page;
    let page_go = move |delta: i32| {
        let target = pager_page() as i64 + delta as i64;
        if target < 0 {
            return;
        }
        if delta > 0 && pager_results().len() < HUB_PAGE_SIZE {
            return;
        }
        let mut pager_page_c = pager_page;
        pager_page_c.set(target as usize);
        scroll_page_top();
        let st2 = pager_st.clone();
        let q = pager_query.read().clone();
        spawn(async move {
            run_search(st2, q, target as usize, pager_results, pager_busy, pager_err).await;
        });
    };
    let page_go_prev = page_go.clone();
    let page_go_next = page_go.clone();
    // The handler is referenced from two places — give each its own copy.
    let do_search_enter = do_search.clone();
    let do_search_btn = do_search.clone();

    let open_st = st.clone();
    let open_repo = move |id: String| {
        // Local `mut` copies keep this closure `Fn` (signals are Copy handles).
        let mut selected = selected;
        let mut files = files;
        let mut files_err = files_err;
        selected.set(Some(id.clone()));
        files.set(Vec::new());
        files_err.set(None);
        let st2 = open_st.clone();
        spawn(async move {
            files_busy.set(true);
            match hf_files(&st2.client, &id).await {
                Ok(all) => {
                    let gguf: Vec<HubFile> = all
                        .into_iter()
                        .filter(|f| f.path.to_ascii_lowercase().ends_with(".gguf"))
                        .collect();
                    files.set(gguf);
                }
                Err(e) => files_err.set(Some(e)),
            }
            files_busy.set(false);
        });
    };

    rsx! {
        div { class: "page",
            div { class: "page-head",
                div { class: "page-title", "Model hub" }
                div { class: "page-sub", "Browse GGUF models on Hugging Face and fetch them into the server's models directory." }
            }
            if let Some(repo) = selected() {
                // ---- detail view ----
                button {
                    class: "back-btn",
                    onclick: move |_| { selected.set(None); files.set(Vec::new()); },
                    "← Back to results"
                }
                div { class: "page-title repo", "{repo}" }
                div { class: "page-note", "GGUF files in this repo:" }
                if files_busy() { div { class: "page-note", "Loading file list…" } }
                if let Some(e) = files_err() { div { class: "errorbar inline", "{e}" } }
                if !files_busy() && files_err().is_none() && files().is_empty() {
                    div { class: "page-note", "No GGUF files in this repo — try another model." }
                }
                for f in files().clone() {
                    {
                        let filename = f
                            .path
                            .rsplit('/')
                            .next()
                            .unwrap_or(&f.path)
                            .to_string();
                        rsx! {
                            div {
                                key: "{f.path}",
                                class: "quant-row",
                                div { class: "quant-name", "{filename}" }
                                div { class: "quant-size", "{fmt_size(f.size.unwrap_or(0))}" }
                                {download_action(st.clone(), repo.clone(), filename)}
                            }
                        }
                    }
                }
            } else {
                // ---- search + result grid ----
                div { class: "hub-search",
                    input {
                        value: "{query}",
                        placeholder: "Search GGUF models…",
                        oninput: move |e| query.set(e.value()),
                        onkeydown: move |e: KeyboardEvent| {
                            if e.key() == Key::Named(NamedKey::Enter) {
                                do_search_enter();
                            }
                        },
                    }
                    button { class: "pill-btn", onclick: move |_| do_search_btn(), "Search" }
                }
                if busy() { div { class: "page-note", "Searching Hugging Face…" } }
                if let Some(e) = load_err() { div { class: "errorbar inline", "{e}" } }
                if !busy() && load_err().is_none() && !results().is_empty() {
                    div { class: "pager",
                        button {
                            class: "pill-btn sm",
                            disabled: page() == 0,
                            onclick: move |_| page_go_prev(-1),
                            "← Prev"
                        }
                        span { class: "pg-note", "Page {page() + 1} · {results().len()} models" }
                        button {
                            class: "pill-btn sm",
                            disabled: results().len() < HUB_PAGE_SIZE,
                            onclick: move |_| page_go_next(1),
                            "Next →"
                        }
                    }
                }
                div { class: "hub-grid",
                    for m in results().clone() {
                        {
                            let id = m.id.clone();
                            let open = open_repo.clone();
                            rsx! {
                                div {
                                    key: "{m.id}",
                                    class: "hub-card",
                                    onclick: move |_| open(id.clone()),
                                    div { class: "repo", "{m.id}" }
                                    div { class: "meta", "↓ {fmt_count(m.downloads)}" }
                                    div { class: "tagrow",
                                        for t in m.tags.iter().take(4) {
                                            span { class: "tag", "{t}" }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
