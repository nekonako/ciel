//! Interactive local-model picker — the native Rust replacement for the
//! old `scripts/pick-model.sh`.
//!
//! Scans the repo's `models/` tree for GGUF files and lets the user choose
//! one from a plain numbered list (no fzf, no full-screen input field —
//! just a list where the active model is highlighted). The chosen path
//! goes to **stdout** (callers capture it); all UI goes to **stderr**, so
//! command substitution never swallows the menu.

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

/// Resolve the model to use. Prints nothing; returns the path (printed to
/// stdout by the caller).
pub fn pick(dir: &Path, current: Option<&Path>, mode: Mode) -> Result<PathBuf> {
    if mode == Mode::Explicit {
        if let Some(cur) = current.filter(|c| c.is_file()) {
            return Ok(cur.to_path_buf());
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
    if candidates.is_empty() {
        bail!(
            "no .gguf models under {} — download one first (ciel pull / make get)",
            dir.display()
        );
    }

    // No terminal (CI, pipes, command substitution): fall back to current.
    if File::open("/dev/tty").is_err() {
        if let Some(cur) = current.filter(|c| c.is_file()) {
            return Ok(cur.to_path_buf());
        }
        bail!("no terminal available and no usable default model — cannot prompt");
    }

    menu(dir, &candidates, current)
}

/// True when `current` refers to this candidate. Callers pass many shapes:
/// an absolute path, a `models/`-relative path, a bare file name, or the
/// model *name* the server's health reports (no `.gguf` suffix). Matching
/// on file name — then stem — covers all of them.
fn is_current(c: &Candidate, current: Option<&Path>) -> bool {
    let Some(cur) = current else { return false };
    if c.path == cur {
        return true;
    }
    // NB: file_stem() is wrong here — model names contain dots (Qwen2.5,
    // 0.5B), so the "stem" would cut at the wrong dot. with_extension("")
    // strips exactly the .gguf suffix and nothing else.
    match (c.path.file_name(), cur.file_name()) {
        (Some(a), Some(b)) => a == b || Path::new(a).with_extension("") == Path::new(b),
        _ => false,
    }
}

/// Numbered list on /dev/tty; selection printed to stdout by caller.
///
/// The active model stands out: a gold ▸ marker plus the path in bold gold,
/// with a dim `(current)` tag. Everything else renders in the terminal's
/// default colors (sizes dim), so the list never fights the user's theme —
/// the only color is ciel's own accent, the same gold used across the CLI.
fn menu(dir: &Path, candidates: &[Candidate], current: Option<&Path>) -> Result<PathBuf> {
    let mut tty = File::open("/dev/tty")?;
    eprintln!("{}", colors::bold("Available models:"));
    for (i, c) in candidates.iter().enumerate() {
        // Show the path relative to the models dir — the full absolute path
        // is long noise next to the file name that actually matters.
        let rel = c.path.strip_prefix(dir).unwrap_or(&c.path);
        let size = colors::dim(&colors::right(&colors::human_bytes(c.size), 9));
        if is_current(c, current) {
            eprintln!(
                "  {}{:>2})  {}  {} {}",
                colors::primary("▸"),
                i + 1,
                size,
                colors::bold(&colors::primary(&rel.display().to_string())),
                colors::dim("(current)")
            );
        } else {
            eprintln!(
                "   {:>2})  {}  {}",
                i + 1,
                size,
                rel.display().to_string()
            );
        }
    }
    eprint!(
        "\n{}",
        colors::dim(&format!(
            "Select model [1-{}] (q to quit): ",
            candidates.len()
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
    if n < 1 || n > candidates.len() {
        bail!("out of range: {sel}");
    }
    Ok(candidates[n - 1].path.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(p: &str) -> Candidate {
        Candidate {
            path: PathBuf::from(p),
            size: 0,
        }
    }

    #[test]
    fn is_current_matches_every_shape_callers_use() {
        let c = cand("/repo/models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf");
        // exact absolute path
        assert!(is_current(
            &c,
            Some(Path::new("/repo/models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"))
        ));
        // models/-relative path (assistant/server.rs style)
        assert!(is_current(
            &c,
            Some(Path::new("models/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"))
        ));
        // bare file name
        assert!(is_current(
            &c,
            Some(Path::new("Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"))
        ));
        // server health model name — no .gguf suffix
        assert!(is_current(
            &c,
            Some(Path::new("Qwen2.5-0.5B-Instruct-Q4_K_M"))
        ));
        // nested candidate, matched by name minus .gguf
        let n = cand("/repo/models/LFM3/LFM3-1.7B-Q4_K_M.gguf");
        assert!(is_current(&n, Some(Path::new("LFM3-1.7B-Q4_K_M"))));
        // a different model must not match
        assert!(!is_current(&c, Some(Path::new("SmolLM2-135M-Instruct-IQ4_XS"))));
        assert!(!is_current(&c, None));
    }
}
