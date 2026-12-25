//! Interactive local-model picker — the native Rust replacement for the
//! old `scripts/pick-model.sh`.
//!
//! Scans the repo's `models/` tree for GGUF files, groups them into one
//! entry per model the way a Hugging Face repo page lists them — the
//! shards of a split model collapse into a single entry, and mmproj
//! projectors and dflash/mtp drafts are hidden components, never choices
//! of their own — and lets the user choose from a plain numbered list (no
//! fzf, no full-screen input field — just a list where the active model is
//! highlighted). The chosen path goes to **stdout** (callers capture it);
//! all UI goes to **stderr**, so command substitution never swallows the menu.

use std::fs::File;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};

use anyhow::{bail, Result};

use crate::colors;

/// A local GGUF candidate found by [`scan`].
#[derive(Clone)]
pub struct Candidate {
    pub path: PathBuf,
    pub size: u64,
}

/// A model served by a remote provider — no local file behind it. `id` is
/// the fully qualified name the server routes by: `provider/model-id`.
#[derive(Clone)]
pub struct RemoteModel {
    pub id: String,
}

/// What the user settled on: a local GGUF path, or a remote model id.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    Local(PathBuf),
    Remote(String),
}

/// How the caller treats `current` (the default / previously pinned model).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// The model is pinned by the caller: use it as-is when the file exists,
    /// warn and fall through to the picker when it does not.
    Explicit,
    /// Nothing pinned: always offer the picker (current is pre-focused);
    /// without a terminal, fall back to `current` when it exists.
    Auto,
}

/// Recursively collect every `*.gguf` under `dir`, skipping the `voice/`
/// subtree (that is the server's voice-asset tree, not chat models).
/// Symlinked files and directories are followed, like `find -L`.
pub fn scan(dir: &Path) -> Vec<Candidate> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for entry in rd.flatten() {
            let path = entry.path();
            let is_dir = entry
                .file_type()
                .map(|t| t.is_dir())
                .unwrap_or(false)
                || (path.is_symlink() && path.is_dir());
            if is_dir {
                // The voice-model tree lives directly under the models dir.
                if d == dir && path.file_name().map(|n| n == "voice").unwrap_or(false) {
                    continue;
                }
                stack.push(path);
            } else if path.extension().map(|e| e == "gguf").unwrap_or(false) && path.is_file() {
                // fs::metadata follows symlinks, so sizes are the real ones
                // and broken links are skipped.
                if let Ok(m) = std::fs::metadata(&path) {
                    out.push(Candidate {
                        path,
                        size: m.len(),
                    });
                }
            }
        }
    }
    out.sort_by(|a, b| a.path.cmp(&b.path));
    out
}

/// A grouped local model — one entry per runnable model, the way a
/// Hugging Face repo page lists them: not one entry per file. The shards of
/// a split model collapse into a single entry (the lowest-numbered shard is
/// the loader file the server loads); mmproj projectors and dflash/mtp
/// drafts are components of the model they sit beside and never appear as
/// choices of their own.
#[derive(Clone)]
pub struct ModelEntry {
    /// The file the server loads: the lowest-numbered shard, or the file itself.
    pub loader: PathBuf,
    /// Every file belonging to this model (shards + projector).
    pub members: Vec<PathBuf>,
    /// Combined size of all members — what picking this model really means.
    pub total_size: u64,
    /// Number of split shards (1 = single file).
    pub shards: usize,
    /// The multimodal projector found beside the model, if any.
    pub mmproj: Option<PathBuf>,
}

/// Component files that are never standalone models: projectors
/// (`*mmproj*`) and speculative-decoding drafts (`dflash*`, `mtp*`).
fn is_component(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("mmproj") || lower.starts_with("dflash") || lower.starts_with("mtp")
}

/// The projector that belongs to `loader`: the nearest ancestor directory —
/// starting at the loader's own and never climbing above the scan root —
/// that holds a projector and no other model files beside it. That is a
/// model home (`models/Qwen4-35B-A3B/`) sitting above the quant folder that
/// holds the shards. The walk stops at the first directory with any
/// projector at all, so a shared or stray one higher up never attaches.
fn find_mmproj(loader: &Path, root: &Path, candidates: &[Candidate]) -> Option<PathBuf> {
    fn lower_name(c: &Candidate) -> String {
        c.path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default()
            .to_ascii_lowercase()
    }

    let mut dir = loader.parent()?;
    loop {
        let here: Vec<&Candidate> = candidates
            .iter()
            .filter(|c| c.path.parent() == Some(dir))
            .collect();
        let mmprojs: Vec<&Candidate> = here
            .iter()
            .copied()
            .filter(|c| lower_name(c).contains("mmproj"))
            .collect();
        if !mmprojs.is_empty() {
            // A clean model home has no other model files at this level
            // (the loader itself sitting there is fine).
            let others = here
                .iter()
                .filter(|c| !is_component(&lower_name(c)) && c.path.as_path() != loader)
                .count();
            if others == 0 {
                // Prefer an F16 projector, else the smallest one.
                return mmprojs
                    .iter()
                    .find(|c| lower_name(c).contains("-f16"))
                    .or_else(|| mmprojs.iter().min_by_key(|c| c.size))
                    .map(|c| c.path.clone());
            }
            return None; // shared directory — ambiguous, never guess
        }
        if dir == root {
            return None;
        }
        let up = dir.parent()?;
        if up == dir {
            return None;
        }
        dir = up;
    }
}

/// One entry from its member files: the lowest shard number loads first,
/// the projector (if any) belongs to it, and the size is the whole set.
fn build_entry(members: Vec<&Candidate>, root: &Path, candidates: &[Candidate]) -> ModelEntry {
    let mut members = members;
    members.sort_by(|a, b| {
        crate::hub::shard_no(&a.path.to_string_lossy())
            .cmp(&crate::hub::shard_no(&b.path.to_string_lossy()))
            .then_with(|| a.path.cmp(&b.path))
    });
    let loader = members[0].path.clone();
    let mmproj = find_mmproj(&loader, root, candidates);
    let mmproj_size = mmproj
        .as_ref()
        .and_then(|m| candidates.iter().find(|c| &c.path == m).map(|c| c.size))
        .unwrap_or(0);
    ModelEntry {
        total_size: members.iter().map(|c| c.size).sum::<u64>() + mmproj_size,
        shards: members.len(),
        loader,
        members: members
            .iter()
            .map(|c| c.path.clone())
            .chain(mmproj.clone())
            .collect(),
        mmproj,
    }
}

/// Group the raw scan into one entry per model (see [`ModelEntry`]).
pub fn group_models(candidates: &[Candidate], root: &Path) -> Vec<ModelEntry> {
    // Split-model groups keyed by (parent dir, base name), in scan order.
    let mut groups: Vec<(PathBuf, String, Vec<&Candidate>)> = Vec::new();
    let mut singles: Vec<&Candidate> = Vec::new();
    for c in candidates {
        let name = c
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        if is_component(name) {
            // Projectors and drafts attach to entries — they never stand alone.
            continue;
        }
        let stem = c.path.file_stem().and_then(|s| s.to_str()).unwrap_or(name);
        match crate::hub::split_stem(stem) {
            Some((base, _)) => {
                let parent = c.path.parent().unwrap_or(root).to_path_buf();
                match groups
                    .iter_mut()
                    .find(|(p, b, _)| *p == parent && *b == base)
                {
                    Some((_, _, members)) => members.push(c),
                    None => groups.push((parent, base, vec![c])),
                }
            }
            None => singles.push(c),
        }
    }

    let mut entries: Vec<ModelEntry> = groups
        .into_iter()
        .map(|(_, _, members)| build_entry(members, root, candidates))
        .chain(singles
            .into_iter()
            .map(|c| build_entry(vec![c], root, candidates)))
        .collect();
    entries.sort_by(|a, b| a.loader.cmp(&b.loader));
    entries
}

/// Resolve the model to use. Prints nothing; returns the choice (the caller
/// prints it — a path for local models, an id for remote ones).
///
/// `current_remote` / `remote` carry the provider-backed models (from the
/// running server's `/v1/models`, or fetched straight from the configured
/// providers when no server is up yet). They render after the local files
/// in one combined numbered list.
pub fn pick(
    dir: &Path,
    current: Option<&Path>,
    current_remote: Option<&str>,
    remote: &[RemoteModel],
    mode: Mode,
) -> Result<Choice> {
    if mode == Mode::Explicit {
        if let Some(cur) = current.filter(|c| c.is_file()) {
            return Ok(Choice::Local(cur.to_path_buf()));
        }
        if let Some(cur) = current {
            eprintln!(
                "{} {} not found — opening the picker",
                colors::danger("picker:"),
                cur.display()
            );
        }
    }

    let candidates = scan(dir);
    if candidates.is_empty() && remote.is_empty() {
        bail!(
            "no models available — download one first (ciel pull / make get) \
             or configure a provider in ciel.toml ([providers.<name>])"
        );
    }

    // No terminal (CI, pipes, command substitution): fall back to current.
    if File::open("/dev/tty").is_err() {
        if let Some(cur) = current.filter(|c| c.is_file()) {
            return Ok(Choice::Local(cur.to_path_buf()));
        }
        bail!("no terminal available and no usable default model — cannot prompt");
    }

    let entries = group_models(&candidates, dir);
    menu(dir, &entries, current, current_remote, remote)
}

/// Map a 1-based menu number onto the combined list — local entries first,
/// then the remote ones. `None` when out of range.
fn choice_at(entries: &[ModelEntry], remote: &[RemoteModel], n: usize) -> Option<Choice> {
    if n < 1 {
        return None;
    }
    if n <= entries.len() {
        return Some(Choice::Local(entries[n - 1].loader.clone()));
    }
    remote
        .get(n - entries.len() - 1)
        .map(|m| Choice::Remote(m.id.clone()))
}

/// True when `current` refers to this candidate. Callers pass many shapes:
/// an absolute path, a `models/`-relative path, a bare file name, or the
/// model *name* the server's health reports (no `.gguf` suffix). Matching
/// on file name — then stem — covers all of them.
fn is_current(e: &ModelEntry, current: Option<&Path>) -> bool {
    let Some(cur) = current else { return false };
    if e.members.iter().any(|m| m == cur) {
        return true;
    }
    // NB: file_stem() is wrong here — model names contain dots (Qwen2.5,
    // 0.5B), so the "stem" would cut at the wrong dot. with_extension("")
    // strips exactly the .gguf suffix and nothing else.
    let Some(cur_name) = cur.file_name() else {
        return false;
    };
    e.members
        .iter()
        .any(|m| match m.file_name() {
            // NB: strip the extension from the member side only — doing it
            // to `cur_name` too hits the same dot trap (Qwen2.5-... truncates).
            Some(a) => a == cur_name || Path::new(a).with_extension("") == Path::new(cur_name),
            None => false,
        })
}

/// Numbered list on /dev/tty; selection printed to stdout by caller.
///
/// The active model stands out: a gold ▸ marker plus the path in bold gold,
/// with a dim `(current)` tag. Everything else renders in the terminal's
/// default colors (sizes dim), so the list never fights the user's theme —
/// the only color is ciel's own accent, the same gold used across the CLI.
fn menu(
    dir: &Path,
    entries: &[ModelEntry],
    current: Option<&Path>,
    current_remote: Option<&str>,
    remote: &[RemoteModel],
) -> Result<Choice> {
    let mut tty = File::open("/dev/tty")?;
    eprintln!("{}", colors::bold("Available models:"));
    for (i, e) in entries.iter().enumerate() {
        // Show the loader's path relative to the models dir — the full
        // absolute path is long noise next to the file name that matters.
        let rel = e.loader.strip_prefix(dir).unwrap_or(&e.loader);
        let size = colors::dim(&colors::right(&colors::human_bytes(e.total_size), 9));
        // What collapsing this entry means: shards folded in, projector attached.
        let mut tag = String::new();
        if e.shards > 1 || e.mmproj.is_some() {
            let mut parts = Vec::new();
            if e.shards > 1 {
                parts.push(format!("{} shards", e.shards));
            }
            if e.mmproj.is_some() {
                parts.push("mmproj".to_string());
            }
            tag = format!(" {}", colors::dim(&format!("({})", parts.join(" + "))));
        }
        if is_current(e, current) {
            eprintln!(
                "  {}{:>2})  {}  {}{} {}",
                colors::primary("▸"),
                i + 1,
                size,
                colors::bold(&colors::primary(&rel.display().to_string())),
                tag,
                colors::dim("(current)")
            );
        } else {
            eprintln!("   {:>2})  {}  {}{}", i + 1, size, rel.display(), tag);
        }
    }
    // Remote-provider models continue the numbering — one input space for
    // the whole list. The active one gets the same gold treatment.
    if !remote.is_empty() {
        eprintln!("\n{}", colors::dim("Remote models (served by a provider — no local file):"));
        for (j, r) in remote.iter().enumerate() {
            let n = entries.len() + j + 1;
            if current_remote == Some(r.id.as_str()) {
                eprintln!(
                    "  {}{:>2})  {} {}",
                    colors::primary("▸"),
                    n,
                    colors::bold(&colors::primary(&r.id)),
                    colors::dim("(current)")
                );
            } else {
                eprintln!("   {:>2})  {}", n, r.id);
            }
        }
    }
    let total = entries.len() + remote.len();
    eprint!(
        "\n{}",
        colors::dim(&format!(
            "Select model [1-{}] (q to quit): ",
            total
        ))
    );
    tty.flush()?;

    let mut reader = std::io::BufReader::new(tty);
    let mut line = String::new();
    reader.read_line(&mut line)?;
    let sel = line.trim();
    if sel.is_empty() || sel == "q" || sel == "Q" {
        bail!("cancelled");
    }
    let n: usize = sel
        .parse()
        .map_err(|_| anyhow::anyhow!("not a number: {sel}"))?;
    choice_at(entries, remote, n).ok_or_else(|| anyhow::anyhow!("out of range: {sel}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(p: &str, size: u64) -> Candidate {
        Candidate {
            path: PathBuf::from(p),
            size,
        }
    }

    fn cands(list: &[(&str, u64)]) -> Vec<Candidate> {
        list.iter().map(|(p, s)| cand(p, *s)).collect()
    }

    fn single(loader: &str) -> ModelEntry {
        ModelEntry {
            loader: PathBuf::from(loader),
            members: vec![PathBuf::from(loader)],
            total_size: 0,
            shards: 1,
            mmproj: None,
        }
    }

    /// The real tree shape: a repo home with a quant folder (the shards),
    /// an MTP draft folder, the projector at the home, plus loose
    /// single-file models at the models root.
    fn real_tree() -> Vec<Candidate> {
        cands(&[
            ("models/LiquidAI/LFM3-1.7B-GGUF/LFM3-1.7B-Q4_K_M.gguf", 1_000),
            ("models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf", 2_000),
            ("models/Qwen4-35B-A3B/mmproj-F16.gguf", 600),
            ("models/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", 400),
            (
                "models/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
                16_000,
            ),
            (
                "models/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
                10_700,
            ),
            ("models/SmolLM2-135M-Instruct-Q4_K_M.gguf", 100),
            ("models/all-MiniLM-L6-v2.Q2_K.gguf", 18),
        ])
    }

    #[test]
    fn group_models_collapses_shards_and_hides_components() {
        let root = Path::new("models");
        let entries = group_models(&real_tree(), root);
        // Five models — not eight files: the two shards collapse into one
        // entry and the projector + draft never appear on their own.
        assert_eq!(entries.len(), 5);
        let qwen4 = entries
            .iter()
            .find(|e| e.loader.to_string_lossy().contains("Qwen4"))
            .expect("Qwen4 entry");
        assert_eq!(
            qwen4.loader,
            PathBuf::from(
                "models/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
            )
        );
        assert_eq!(qwen4.shards, 2);
        assert_eq!(
            qwen4.mmproj,
            Some(PathBuf::from("models/Qwen4-35B-A3B/mmproj-F16.gguf"))
        );
        // Total size is the whole set: both shards + the projector.
        assert_eq!(qwen4.total_size, 16_000 + 10_700 + 600);
        // Single-file models keep their own entries, nothing attached.
        let smollm = entries
            .iter()
            .find(|e| e.loader.to_string_lossy().contains("SmolLM2"))
            .expect("SmolLM2 entry");
        assert_eq!(smollm.shards, 1);
        assert_eq!(smollm.mmproj, None);
        assert_eq!(smollm.total_size, 100);
        // No component is ever a loader.
        assert!(!entries
            .iter()
            .any(|e| e.loader.to_string_lossy().contains("mmproj")));
        assert!(!entries
            .iter()
            .any(|e| e.loader.to_string_lossy().contains("dflash")));
    }

    #[test]
    fn group_models_prefers_f16_and_rejects_shared_levels() {
        // Two projector variants at the home: F16 wins.
        let list = cands(&[
            ("models/Qwen/mmproj-F16.gguf", 600),
            ("models/Qwen/mmproj-BF16.gguf", 610),
            ("models/Qwen/quant/model-00001-of-00001.gguf", 5_000),
        ]);
        let entries = group_models(&list, Path::new("models"));
        assert_eq!(entries.len(), 1);
        assert_eq!(
            entries[0].mmproj,
            Some(PathBuf::from("models/Qwen/mmproj-F16.gguf"))
        );

        // Shared level (another model beside the projector): no attachment.
        let shared = cands(&[
            ("models/mmproj-F16.gguf", 600),
            ("models/ModelA.gguf", 5_000),
            ("models/ModelB.gguf", 4_000),
        ]);
        let entries = group_models(&shared, Path::new("models"));
        assert_eq!(entries.len(), 2);
        assert!(entries.iter().all(|e| e.mmproj.is_none()));
    }

    #[test]
    fn is_current_matches_every_shape_callers_use() {
        let e = single("/repo/models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf");
        // exact absolute path
        assert!(is_current(
            &e,
            Some(Path::new("/repo/models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"))
        ));
        // models/-relative path (assistant/server.rs style)
        assert!(is_current(
            &e,
            Some(Path::new("models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"))
        ));
        // bare file name
        assert!(is_current(&e, Some(Path::new("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"))));
        // server health model name — no .gguf suffix
        assert!(is_current(&e, Some(Path::new("Qwen2.5-0.5B-Instruct-Q4_K_M"))));
        // a different model must not match
        assert!(!is_current(&e, Some(Path::new("SmolLM2-135M-Instruct-IQ4_XS"))));
        assert!(!is_current(&e, None));

        // Any member marks the entry: the current shard being #2 still
        // marks the grouped Qwen4 entry.
        let members = vec![
            PathBuf::from(
                "/repo/models/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf",
            ),
            PathBuf::from(
                "/repo/models/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf",
            ),
            PathBuf::from("/repo/models/Qwen4-35B-A3B/mmproj-F16.gguf"),
        ];
        let qwen4 = ModelEntry {
            loader: members[0].clone(),
            members,
            total_size: 0,
            shards: 2,
            mmproj: Some(PathBuf::from(
                "/repo/models/Qwen4-35B-A3B/mmproj-F16.gguf",
            )),
        };
        assert!(is_current(
            &qwen4,
            Some(Path::new(
                "/repo/models/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf"
            ))
        ));
    }

    #[test]
    fn choice_at_maps_the_combined_list() {
        let entries = vec![
            single("/repo/models/a.gguf"),
            single("/repo/models/b.gguf"),
        ];
        let remote = vec![
            RemoteModel {
                id: "studio/x".to_string(),
            },
            RemoteModel {
                id: "studio/y".to_string(),
            },
        ];
        // local entries keep their numbers; the loader is what gets returned
        assert_eq!(
            choice_at(&entries, &remote, 1),
            Some(Choice::Local(PathBuf::from("/repo/models/a.gguf")))
        );
        assert_eq!(
            choice_at(&entries, &remote, 2),
            Some(Choice::Local(PathBuf::from("/repo/models/b.gguf")))
        );
        // remote ones continue the numbering
        assert_eq!(
            choice_at(&entries, &remote, 3),
            Some(Choice::Remote("studio/x".to_string()))
        );
        assert_eq!(
            choice_at(&entries, &remote, 4),
            Some(Choice::Remote("studio/y".to_string()))
        );
        // out of range on both ends
        assert_eq!(choice_at(&entries, &remote, 0), None);
        assert_eq!(choice_at(&entries, &remote, 5), None);
        // remote-only list: numbering starts at 1
        assert_eq!(
            choice_at(&[], &remote, 1),
            Some(Choice::Remote("studio/x".to_string()))
        );
        // no remote at all: anything past the local count is out of range
        assert_eq!(choice_at(&entries, &[], 3), None);
    }
}
