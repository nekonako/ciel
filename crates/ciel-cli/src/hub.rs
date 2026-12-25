//! Hugging Face model discovery and downloading, on top of the server's
//! `/api/download` SSE endpoint.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::io::IsTerminal as _;

use crate::{
    client::{Client, DownloadEvent},
    colors,
};

const HF_API: &str = "https://huggingface.co/api";

/// One model card from the Hugging Face search API.
#[derive(Deserialize)]
struct HubModel {
    id: String,
    #[serde(default)]
    downloads: u64,
    #[serde(default)]
    likes: u64,
    #[serde(default)]
    tags: Vec<String>,
}

#[cfg(test)]
mod tests {
    #[test]
    fn clean_repo_strips_urls_and_slashes() {
        assert_eq!(
            super::clean_repo("  https://huggingface.co/org/repo/ "),
            "org/repo"
        );
        assert_eq!(super::clean_repo("org/repo"), "org/repo");
    }

    #[test]
    fn split_repo_file_handles_full_paths() {
        assert_eq!(
            super::split_repo_file("org/repo/file.gguf"),
            ("org/repo".to_string(), Some("file.gguf".to_string()))
        );
        assert_eq!(
            super::split_repo_file("org/repo"),
            ("org/repo".to_string(), None)
        );
        assert_eq!(
            super::split_repo_file("file.gguf"),
            ("file.gguf".to_string(), None)
        );
    }
}

/// One entry from the repo tree API (files and directories).
#[derive(Deserialize)]
struct TreeEntry {
    #[serde(rename = "type")]
    kind: String,
    path: String,
    #[serde(default)]
    size: Option<u64>,
}

fn http() -> Result<reqwest::Client> {
    reqwest::Client::builder()
        .user_agent("ciel-cli")
        .build()
        .context("building HTTP client")
}

async fn get_json<T: serde::de::DeserializeOwned>(url: &str) -> Result<T> {
    let resp = http()?
        .get(url)
        .send()
        .await
        .context("contacting Hugging Face")?;
    if !resp.status().is_success() {
        bail!("Hugging Face API returned {}", resp.status());
    }
    resp.json()
        .await
        .context("decoding Hugging Face API response")
}

/// Search GGUF models by free text (trending first), one page of results.
async fn search_models(query: Option<&str>, page: u32) -> Result<Vec<HubModel>> {
    let limit = 18u32;
    let skip = page.saturating_sub(1) * limit;
    let mut url = format!("{HF_API}/models?library=gguf&sort=downloads&limit={limit}&skip={skip}");
    if let Some(q) = query.map(str::trim).filter(|q| !q.is_empty()) {
        url.push_str(&format!("&search={}", url_encode(q)));
    }
    get_json(&url).await
}

/// Search GGUF models by free text, one page at a time (trending first).
pub async fn search(query: Option<&str>, page: u32) -> Result<()> {
    let models = search_models(query, page).await?;
    if models.is_empty() {
        println!(
            "No GGUF models found{}.",
            match query {
                Some(q) if !q.trim().is_empty() => format!(" for '{q}'"),
                _ => String::new(),
            }
        );
        return Ok(());
    }
    print_models(&models);
    let limit = 18u32;
    let hint = if models.len() as u32 == limit {
        format!(
            "{} — next page: `ciel hub --page {}`",
            colors::faint("more results"),
            page + 1
        )
    } else {
        colors::faint("end of results")
    };
    println!("\n  {hint}");
    println!(
        "  {}",
        colors::faint("inspect a repo's files with `ciel files <repo>`")
    );
    Ok(())
}

/// Print a page of search results as the aligned REPO / DOWNLOADS / LIKES
/// table used by `ciel hub`.
fn print_models(models: &[HubModel]) {
    // REPO column: as wide as the longest name on the page, capped at 46,
    // so every row lines up under the header.
    const REPO_MAX: usize = 46;
    let repo_width = models
        .iter()
        .map(|m| m.id.chars().count())
        .max()
        .unwrap_or(0)
        .min(REPO_MAX)
        .max("REPO".len());
    println!(
        "  {} {} {}  TAGS",
        colors::muted(&colors::left("REPO", repo_width)),
        colors::muted(&colors::right("DOWNLOADS", 10)),
        colors::muted(&colors::right("LIKES", 7))
    );
    for m in models {
        let tags: Vec<&str> = m
            .tags
            .iter()
            .map(String::as_str)
            .filter(|t| !t.starts_with("region:") && !t.starts_with("arxiv:"))
            .take(4)
            .collect();
        let repo_cell = colors::left(&truncate(&m.id, repo_width), repo_width);
        let dl_cell = colors::right(&format_downloads(m.downloads), 10);
        let likes_cell = colors::right(&m.likes.to_string(), 7);
        println!(
            "  {} {} {}  {}",
            colors::primary(&repo_cell),
            colors::muted(&dl_cell),
            colors::muted(&likes_cell),
            colors::faint(&tags.join(", ")),
        );
    }
}

/// List the GGUF files of one repo (tree API, recursive).
/// Strip whitespace, a pasted `huggingface.co` URL prefix, and edge slashes.
fn clean_repo(repo: &str) -> String {
    repo.trim()
        .trim_start_matches("https://huggingface.co/")
        .trim_start_matches("http://huggingface.co/")
        .trim_matches('/')
        .to_string()
}

fn is_gguf_name(s: &str) -> bool {
    s.to_ascii_lowercase().ends_with(".gguf")
}

/// Split a `pull` repository argument that actually carries a full
/// `owner/name/file.gguf` path in one string.
fn split_repo_file(arg: &str) -> (String, Option<String>) {
    let segs: Vec<&str> = arg.split('/').collect();
    if segs.len() >= 3 && is_gguf_name(arg) {
        (segs[..2].join("/"), Some(segs[2..].join("/")))
    } else {
        (arg.to_string(), None)
    }
}

/// Fetch and sort the GGUF files of a repo (smallest first), with errors
/// that say what to do next instead of leaking raw HTTP statuses.
async fn list_repo_gguf(repo: &str) -> Result<Vec<(String, u64)>> {
    let url = format!("{HF_API}/models/{repo}/tree/main?recursive=true");
    let resp = http()?
        .get(&url)
        .send()
        .await
        .context("contacting Hugging Face")?;
    let status = resp.status();
    if matches!(status.as_u16(), 401 | 403 | 404) {
        bail!(
            "repository `{repo}` was not found or is private ({status}) — check the spelling, or search first: `ciel hub search <query>`"
        );
    }
    if !status.is_success() {
        bail!("Hugging Face API returned {status} for {repo}");
    }
    let entries: Vec<TreeEntry> = resp
        .json()
        .await
        .context("decoding Hugging Face API response")?;
    let mut gguf: Vec<(String, u64)> = entries
        .iter()
        .filter(|e| e.kind == "file" && is_gguf_name(&e.path))
        .map(|e| (e.path.clone(), e.size.unwrap_or(0)))
        .collect();
    gguf.sort_by_key(|(_, size)| *size);
    Ok(gguf)
}

/// List the GGUF files of one repo (tree API, recursive).
pub async fn files(repo: &str) -> Result<()> {
    let repo = clean_repo(repo);
    if is_gguf_name(&repo) {
        bail!(
            "`{repo}` looks like a file name — a repository is `owner/name`, e.g. `ggml-org/Qwen2.5-0.5B-Instruct-GGUF`"
        );
    }
    let gguf = list_repo_gguf(&repo).await?;
    if gguf.is_empty() {
        bail!("no .gguf files found in {repo}");
    }
    println!("  {}", colors::primary(&repo));
    for (path, size) in &gguf {
        println!(
            "    {}  {}",
            colors::muted(&colors::right(&human_size(*size), 10)),
            path
        );
    }
    println!(
        "\n  {}",
        colors::faint(&format!(
            "download one with:  ciel pull {repo} <FILE>   (or `ciel pull {repo}` to pick interactively)"
        ))
    );
    Ok(())
}

/// Download through the server. Accepts `owner/name` with an optional file
/// (interactive picker when the file is omitted), a full `owner/name/file.gguf`
/// path in one argument, or — for a lone word — a hub search.
pub async fn pull(client: &Client, repo_arg: &str, file: Option<&str>) -> Result<()> {
    let (repo, split_file) = split_repo_file(&clean_repo(repo_arg));
    let file = file.map(str::to_string).or(split_file);
    if is_gguf_name(&repo) {
        let stem = repo.trim_end_matches(".gguf");
        bail!(
            "`{repo}` is a file name, not a repository — find it with `ciel hub search {stem}` (or `ciel files <owner>/<repo>`), then `ciel pull <owner>/<repo> {repo}`"
        );
    }
    if !repo.contains('/') {
        // A lone word: run it as a hub search instead of failing.
        search(Some(&repo), 0).await?;
        println!(
            "  {}",
            colors::faint("then download one with:  ciel pull <owner>/<repo> [file.gguf]")
        );
        return Ok(());
    }
    pull_repo(client, &repo, file).await
}

/// The heart of `ciel pull`: pick the file when needed, download through the
/// server, then load the fresh model so chat works immediately.
async fn pull_repo(client: &Client, repo: &str, file: Option<String>) -> Result<()> {
    let file = match file {
        Some(f) => f,
        None => {
            let list = list_repo_gguf(repo).await?;
            match list.len() {
                0 => bail!("no .gguf files found in {repo}"),
                1 => list[0].0.clone(),
                _ => choose_file(repo, &list)?,
            }
        }
    };
    match download(client, repo, &file).await? {
        Some(path) => {
            load_after_download(client, &path).await;
            Ok(())
        }
        None => Ok(()), // cancelled by the user
    }
}

/// `ciel pull` with no arguments — the whole funnel: search -> pick repo ->
/// pick file (via `pull_repo`) -> download -> load. One vocabulary, zero
/// knowledge of Makefile variables or HF repository naming.
pub async fn funnel(client: &Client) -> Result<()> {
    let tty = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    if !tty {
        bail!(
            "`ciel pull` with no arguments needs a terminal — search with `ciel hub <query>`, then `ciel pull <owner>/<repo> [file.gguf]`"
        );
    }
    println!();
    println!("  {} {} — guided download", colors::primary("✦"), colors::strong("ciel pull"));
    print!("  {} ", colors::faint("search Hugging Face (Enter = trending GGUFs):"));
    use std::io::Write as _;
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).context("reading your search")?;
    let query = line.trim().to_string();
    let query_opt = if query.is_empty() { None } else { Some(query.as_str()) };

    let models = search_models(query_opt, 0).await?;
    if models.is_empty() {
        println!("  {} try different words.", colors::muted("no GGUF results"));
        return Ok(());
    }
    println!();
    for (i, m) in models.iter().enumerate() {
        println!(
            "    {}. {}  {}  ↓ {}  ♥ {}",
            i + 1,
            colors::primary(&truncate(&m.id, 60)),
            colors::muted(&format!("{:>6}", format_downloads(m.downloads))),
            colors::muted(&format!("{:>6}", m.likes)),
            colors::muted(&m.tags.iter().filter(|t| t.starts_with("gguf") || t.starts_with("transformer")).take(1).cloned().collect::<Vec<_>>().join(",")),
        );
    }
    print!("  {} ", colors::faint(&format!("pick [1-{}] or type a repo id:", models.len())));
    let _ = std::io::stdout().flush();
    let mut line = String::new();
    std::io::stdin().read_line(&mut line).context("reading your choice")?;
    let choice = line.trim();
    let repo = if let Ok(n) = choice.parse::<usize>() {
        models
            .get(n.wrapping_sub(1))
            .map(|m| m.id.clone())
            .ok_or_else(|| anyhow::anyhow!("{} is not between 1 and {}", n, models.len()))?
    } else if choice.is_empty() {
        models[0].id.clone()
    } else {
        choice.to_string()
    };
    let repo = clean_repo(&repo);
    println!();
    pull_repo(client, &repo, None).await
}

/// Load the freshly downloaded model so the user lands straight in chat.
async fn load_after_download(client: &Client, path: &str) {
    match client.load(path).await {
        Ok(v) => {
            let name = v
                .get("model")
                .and_then(serde_json::Value::as_str)
                .unwrap_or(path);
            println!(
                "  {} loaded {} — start chatting: `ciel chat`",
                colors::success("✓"),
                colors::strong(name)
            );
        }
        Err(e) => println!(
            "  {} on disk; load later with `ciel load {path}` ({e:#})",
            colors::muted("saved")
        ),
    }
}

/// Interactive file picker; falls back to an explicit error when not a TTY.
fn choose_file(repo: &str, list: &[(String, u64)]) -> Result<String> {
    // Community-default quant first, otherwise the smallest file.
    let recommended = list
        .iter()
        .position(|(p, _)| p.to_ascii_lowercase().contains("q4_k_m"))
        .unwrap_or(0);
    let tty = std::io::IsTerminal::is_terminal(&std::io::stdin())
        && std::io::IsTerminal::is_terminal(&std::io::stdout());
    if !tty {
        let mut msg = format!(
            "`{repo}` has {} GGUF files — name one: `ciel pull {repo} <FILE>`:",
            list.len()
        );
        for (i, (p, s)) in list.iter().enumerate() {
            msg.push_str(&format!("\n  {}. {}  ({})", i + 1, p, human_size(*s)));
        }
        bail!(msg);
    }
    println!("  {}", colors::primary(repo));
    for (i, (p, s)) in list.iter().enumerate() {
        let star = if i == recommended {
            colors::faint("  (recommended)")
        } else {
            "".to_string()
        };
        println!(
            "    {}. {}  {}{}",
            i + 1,
            colors::muted(&colors::right(&human_size(*s), 10)),
            p,
            star
        );
    }
    print!(
        "  {} ",
        colors::faint(&format!(
            "pick [1-{}] (Enter = {}):",
            list.len(),
            list[recommended].0
        ))
    );
    let _ = std::io::Write::flush(&mut std::io::stdout());
    let mut line = String::new();
    std::io::stdin()
        .read_line(&mut line)
        .context("reading your choice")?;
    let choice = line.trim();
    if choice.is_empty() {
        return Ok(list[recommended].0.clone());
    }
    if let Ok(n) = choice.parse::<usize>() {
        if (1..=list.len()).contains(&n) {
            return Ok(list[n - 1].0.clone());
        }
        bail!("{} is not between 1 and {}", n, list.len());
    }
    // Otherwise allow typing (part of) a file name.
    let lower = choice.to_ascii_lowercase();
    let hits: Vec<&(String, u64)> = list
        .iter()
        .filter(|(p, _)| p.to_ascii_lowercase().contains(&lower))
        .collect();
    match hits.len() {
        1 => Ok(hits[0].0.clone()),
        0 => bail!("no file in `{repo}` matches `{choice}`"),
        _ => bail!("`{choice}` is ambiguous — use a number from the list"),
    }
}

/// Download `repo/file` through the server, rendering SSE progress.
/// Returns the saved path on completion, or `None` when the user cancels.
async fn download(client: &Client, repo: &str, file: &str) -> Result<Option<String>> {
    let mut rx = client.download(repo, file).await?;
    let tty = std::io::IsTerminal::is_terminal(&std::io::stdout());
    let mut last_step: u64 = 0;
    let started = std::time::Instant::now();

    loop {
        let ev = tokio::select! {
            maybe = rx.recv() => match maybe {
                Some(ev) => ev,
                None => bail!("download stream ended unexpectedly"),
            },
            _ = tokio::signal::ctrl_c() => {
                if tty {
                    print!("\r\x1b[K");
                }
                println!(
                    "  {}",
                    colors::danger("cancelled — the server keeps the download running")
                );
                return Ok(None);
            }
        };
        match ev {
            DownloadEvent::Progress(p) => {
                let elapsed = started.elapsed().as_secs_f64().max(0.001);
                if tty {
                    let speed = p.downloaded as f64 / elapsed;
                    print!(
                        "\r  {} {:>5}%  {}  {:.1} MB/s",
                        colors::primary(&format!("{:>3}", p.pct)),
                        p.pct,
                        colors::muted(&format!(
                            "{} / {}",
                            human_size(p.downloaded),
                            human_size(p.total)
                        )),
                        speed / 1e6,
                    );
                    let _ = std::io::Write::flush(&mut std::io::stdout());
                } else if p.pct / 10 >= last_step {
                    last_step = p.pct / 10;
                    println!(
                        "  {:>3}%  {} / {}",
                        p.pct,
                        human_size(p.downloaded),
                        human_size(p.total)
                    );
                }
            }
            DownloadEvent::Done(d) => {
                if tty {
                    print!("\r\x1b[K");
                }
                println!(
                    "  {} {} ({})",
                    colors::success("downloaded"),
                    colors::strong(&d.path),
                    colors::muted(&human_size(d.bytes)),
                );
                return Ok(Some(d.path));
            }
            DownloadEvent::Error(e) => {
                if tty {
                    print!("\r\x1b[K");
                }
                bail!("server: {}", e.message);
            }
        }
    }
}

fn format_downloads(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if n >= 1_000 {
        format!("{:.0}k", n as f64 / 1e3)
    } else {
        n.to_string()
    }
}

fn human_size(n: u64) -> String {
    colors::human_bytes(n)
}

fn truncate(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        let cut: String = s.chars().take(max.saturating_sub(2)).collect();
        format!("{cut}..")
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char)
            }
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}
