//! Hugging Face model discovery and downloading, on top of the server's
//! `/api/download` SSE endpoint.

use anyhow::{bail, Context, Result};
use serde::Deserialize;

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
    let resp = http()?.get(url).send().await.context("contacting Hugging Face")?;
    if !resp.status().is_success() {
        bail!("Hugging Face API returned {}", resp.status());
    }
    resp.json().await.context("decoding Hugging Face API response")
}

/// Search GGUF models by free text, one page at a time (trending first).
pub async fn search(query: Option<&str>, page: u32) -> Result<()> {
    let limit = 18u32;
    let skip = page.saturating_sub(1) * limit;
    let mut url = format!(
        "{HF_API}/models?library=gguf&sort=downloads&limit={limit}&skip={skip}"
    );
    if let Some(q) = query.map(str::trim).filter(|q| !q.is_empty()) {
        url.push_str(&format!("&search={}", url_encode(q)));
    }
    let models: Vec<HubModel> = get_json(&url).await?;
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

    println!(
        "  {}",
        colors::muted(&format!("{: <46} {:>10} {:>7}  TAGS", "REPO", "DOWNLOADS", "LIKES"))
    );
    for m in &models {
        let tags: Vec<&str> = m
            .tags
            .iter()
            .map(String::as_str)
            .filter(|t| !t.starts_with("region:") && !t.starts_with("arxiv:"))
            .take(4)
            .collect();
        println!(
            "  {} {:>10} {:>7}  {}",
            colors::primary(&truncate(&m.id, 46)),
            colors::muted(&format_downloads(m.downloads)),
            colors::muted(&m.likes.to_string()),
            colors::faint(&tags.join(", ")),
        );
    }
    let hint = if models.len() as u32 == limit {
        format!("{} — next page: `ciel hub --page {}`", colors::faint("more results"), page + 1)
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

/// List the GGUF files of one repo (tree API, recursive).
pub async fn files(repo: &str) -> Result<()> {
    let repo = repo
        .trim()
        .trim_start_matches("https://huggingface.co/")
        .trim_matches('/');
    let url = format!("{HF_API}/models/{repo}/tree/main?recursive=true");
    let entries: Vec<TreeEntry> = get_json(&url).await?;
    let mut gguf: Vec<(&str, u64)> = entries
        .iter()
        .filter(|e| e.kind == "file")
        .filter_map(|e| {
            if e.path.to_ascii_lowercase().ends_with(".gguf") {
                Some((e.path.as_str(), e.size.unwrap_or(0)))
            } else {
                None
            }
        })
        .collect();
    gguf.sort_by_key(|(_, size)| *size);
    if gguf.is_empty() {
        bail!("no .gguf files found in {repo}");
    }
    println!("  {}", colors::primary(repo));
    for (path, size) in &gguf {
        println!("    {:>10}  {}", colors::muted(&human_size(*size)), path);
    }
    println!(
        "\n  {}",
        colors::faint(&format!("download one with:  ciel pull {repo} <FILE>"))
    );
    Ok(())
}

/// Download `repo/file` through the server, rendering SSE progress.
pub async fn pull(client: &Client, repo: &str, file: &str) -> Result<()> {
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
                return Ok(());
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
                        colors::muted(&format!("{} / {}", human_size(p.downloaded), human_size(p.total))),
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
                println!(
                    "  {}",
                    colors::faint(&format!("load it with:  ciel load {}", d.path))
                );
                return Ok(());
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
