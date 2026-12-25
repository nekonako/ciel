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

    #[test]
    fn related_files_pulls_all_shards_plus_mmproj() {
        // Real-world layout: several quant folders, drafts, several projectors.
        let list = vec![
            ("mmproj-F16.gguf".to_string(), 10),
            ("MTP/dflash-Qwen4-Q8_0.gguf".to_string(), 20),
            ("UD-IQ3_XXS/Qwen4-00002-of-00002.gguf".to_string(), 30),
            ("UD-IQ3_XXS/Qwen4-00001-of-00002.gguf".to_string(), 31),
            ("UD-IQ1_S/Qwen4-00001-of-00002.gguf".to_string(), 40),
        ];
        let group = super::related_files(&list, "UD-IQ3_XXS/Qwen4-00002-of-00002.gguf");
        let paths: Vec<&str> = group.iter().map(|(p, _)| p.as_str()).collect();
        assert_eq!(
            paths,
            vec![
                "UD-IQ3_XXS/Qwen4-00001-of-00002.gguf", // loader first
                "UD-IQ3_XXS/Qwen4-00002-of-00002.gguf",
                "mmproj-F16.gguf",
            ]
        );
    }

    #[test]
    fn related_files_prefers_f16_projector() {
        let list = vec![
            ("mmproj-BF16.gguf".to_string(), 10),
            ("mmproj-F16.gguf".to_string(), 11),
            ("model-Q4_K_M.gguf".to_string(), 30),
        ];
        let group = super::related_files(&list, "model-Q4_K_M.gguf");
        let paths: Vec<&str> = group.iter().map(|(p, _)| p.as_str()).collect();
        assert_eq!(paths, vec!["model-Q4_K_M.gguf", "mmproj-F16.gguf"]);
    }

    #[test]
    fn related_files_picking_a_projector_pulls_only_it() {
        let list = vec![
            ("mmproj-F16.gguf".to_string(), 10),
            ("model.gguf".to_string(), 30),
        ];
        let group = super::related_files(&list, "mmproj-F16.gguf");
        assert_eq!(group.len(), 1);
        assert_eq!(group[0].0, "mmproj-F16.gguf");
    }

    #[test]
    fn related_files_single_file_model_gets_just_the_projector() {
        let list = vec![
            ("mmproj-F16.gguf".to_string(), 10),
            ("MTP/dflash-Q4_K_M.gguf".to_string(), 20),
            ("model-Q4_K_M.gguf".to_string(), 30),
        ];
        let group = super::related_files(&list, "model-Q4_K_M.gguf");
        let paths: Vec<&str> = group.iter().map(|(p, _)| p.as_str()).collect();
        assert_eq!(paths, vec!["model-Q4_K_M.gguf", "mmproj-F16.gguf"]);
    }

    #[test]
    fn related_files_selected_missing_from_tree_still_included() {
        let list = vec![("UD-Q4/Qwen4-00002-of-00002.gguf".to_string(), 30)];
        let group = super::related_files(&list, "UD-Q4/Qwen4-00001-of-00002.gguf");
        let paths: Vec<&str> = group.iter().map(|(p, _)| p.as_str()).collect();
        assert_eq!(
            paths,
            vec!["UD-Q4/Qwen4-00001-of-00002.gguf", "UD-Q4/Qwen4-00002-of-00002.gguf"]
        );
    }

    #[test]
    fn related_files_never_mixes_other_quant_folders() {
        // Same model base name in a different quant folder must not match.
        let list = vec![
            ("IQ4_XS/Qwen4-00001-of-00003.gguf".to_string(), 30),
            ("IQ4_XS/Qwen4-00002-of-00003.gguf".to_string(), 31),
            ("IQ4_XS/Qwen4-00003-of-00003.gguf".to_string(), 32),
        ];
        let group = super::related_files(&list, "IQ4_XS/Qwen4-00002-of-00003.gguf");
        assert_eq!(group.len(), 3);
        assert_eq!(group[0].0, "IQ4_XS/Qwen4-00001-of-00003.gguf");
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
            "pull the model with:  ciel pull {repo} <FILE>   (shards + mmproj come along; `ciel pull {repo}` picks interactively)"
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

/// The heart of `ciel pull`: pick the file when needed, then pull every
/// file the model needs to run — all sibling shards plus the repo's mmproj
/// projector — and load the model (with its projector) so chat works
/// immediately. Downloads run one at a time (the server serialises them).
async fn pull_repo(client: &Client, repo: &str, file: Option<String>) -> Result<()> {
    let list = list_repo_gguf(repo).await?;
    let selected = match file {
        Some(f) => f,
        None => match list.len() {
            0 => bail!("no .gguf files found in {repo}"),
            1 => list[0].0.clone(),
            _ => choose_file(repo, &list)?,
        },
    };
    let group = related_files(&list, &selected);
    if group.len() > 1 {
        let total: u64 = group.iter().map(|(_, s)| *s).sum();
        println!(
            "  {} — {} files, {} total",
            colors::muted("model needs"),
            group.len(),
            human_size(total)
        );
    }
    let mut loader_rel: Option<String> = None;
    let mut mmproj_rel: Option<String> = None;
    for (path, _size) in &group {
        match download(client, repo, path).await? {
            Some(rel) => {
                if path.to_ascii_lowercase().contains("mmproj") {
                    mmproj_rel = Some(rel);
                } else if loader_rel.is_none() {
                    loader_rel = Some(rel);
                }
            }
            None => {
                // Ctrl-C: the server keeps the current file going.
                println!(
                    "  {}",
                    colors::muted("cancelled — run the same pull again to continue")
                );
                return Ok(());
            }
        }
    }
    if let Some(main) = loader_rel {
        load_after_download(client, &main, mmproj_rel.as_deref()).await;
    }
    Ok(())
}

/// File stem without directory or extension: `a/b/c.gguf` -> `c`.
fn stem_of(path: &str) -> &str {
    let name = path.rsplit('/').next().unwrap_or(path);
    match name.rfind('.') {
        Some(i) if i > 0 => &name[..i],
        _ => name,
    }
}

/// Parent directory of a path ("" for root-level files).
fn parent_of(path: &str) -> &str {
    path.rsplit_once('/').map(|(a, _)| a).unwrap_or("")
}

/// Parse a split-model stem: `Qwen4-00001-of-00002` -> Some(("Qwen4", 1)).
pub(crate) fn split_stem(stem: &str) -> Option<(String, u32)> {
    let of_pos = stem.rfind("-of-")?;
    let after = &stem[of_pos + 4..];
    if after.is_empty() || !after.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let before = &stem[..of_pos];
    let dash = before.rfind('-')?;
    let shard = &before[dash + 1..];
    if shard.is_empty() || !shard.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some((before[..dash].to_string(), shard.parse().ok()?))
}

/// Shard number for ordering (0 for non-split files).
pub(crate) fn shard_no(path: &str) -> u32 {
    split_stem(stem_of(path)).map(|(_, n)| n).unwrap_or(0)
}

/// The repo's mmproj projector: prefer an F16 file, else the smallest
/// (the list arrives sorted by size).
fn pick_mmproj(list: &[(String, u64)]) -> Option<(String, u64)> {
    let mm: Vec<&(String, u64)> = list
        .iter()
        .filter(|(p, _)| p.to_ascii_lowercase().contains("mmproj"))
        .collect();
    // `-f16`, not bare `f16`: "mmproj-bf16" also contains "f16".
    mm.iter()
        .find(|(p, _)| p.to_ascii_lowercase().contains("-f16"))
        .map(|e| (*e).clone())
        .or_else(|| mm.first().map(|e| (*e).clone()))
}

/// Every GGUF needed to run `selected`: its sibling shards (same directory,
/// same `-NNNNN-of-MMMMM` base — so other quantisations never mix in),
/// ordered with the lowest shard (the loader file) first, plus the repo's
/// mmproj projector when `selected` is the main model. Draft files
/// (`dflash*`, `mtp*`) and projectors are never expanded further.
fn related_files(list: &[(String, u64)], selected: &str) -> Vec<(String, u64)> {
    let sel_lower = stem_of(selected).to_ascii_lowercase();
    let is_aux = sel_lower.contains("mmproj")
        || sel_lower.starts_with("dflash")
        || sel_lower.starts_with("mtp");
    let sel_parent = parent_of(selected);
    let sel_split = split_stem(stem_of(selected));

    let mut group: Vec<(String, u64)> = Vec::new();
    for entry in list {
        if parent_of(&entry.0) != sel_parent {
            continue;
        }
        let entry_split = split_stem(stem_of(&entry.0));
        // Siblings share the split *base* but differ in shard number.
        let same = match (&sel_split, &entry_split) {
            (Some((a, _)), Some((b, _))) => a == b,
            _ => stem_of(&entry.0) == stem_of(selected),
        };
        if same {
            group.push(entry.clone());
        }
    }
    if !group.iter().any(|(p, _)| p == selected) {
        group.push((selected.to_string(), 0));
    }
    group.sort_by(|a, b| {
        shard_no(&a.0)
            .cmp(&shard_no(&b.0))
            .then_with(|| a.0.cmp(&b.0))
    });

    let mut out = group;
    if !is_aux {
        if let Some(m) = pick_mmproj(list) {
            if !out.iter().any(|(p, _)| *p == m.0) {
                out.push(m);
            }
        }
    }
    out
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
/// `mmproj` activates the multimodal projector when one was pulled along.
async fn load_after_download(client: &Client, path: &str, mmproj: Option<&str>) {
    match client.load_model(path, mmproj).await {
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
