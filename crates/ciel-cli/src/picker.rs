//! Interactive local-model picker — the native Rust replacement for the
//! old `scripts/pick-model.sh`.
//!
//! Scans the repo's `models/` tree for GGUF files and lets the user choose
//! one: fzf when it is installed, a plain numbered menu otherwise. The
//! chosen path goes to **stdout** (callers capture it); all UI goes to
//! **stderr**, so command substitution never swallows the menu.

use std::fs::File;
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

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

    if let Some(p) = try_fzf(&candidates, current)? {
        return Ok(p);
    }
    menu(&candidates, current)
}

/// True when `current` is one of the candidates.
fn is_current(c: &Candidate, current: Option<&Path>) -> bool {
    current.map(|cur| c.path == cur).unwrap_or(false)
}

/// fzf picker. Returns `Ok(None)` when fzf is not installed (caller falls
/// back to the numbered menu), `Ok(Some(path))` on selection, `Err` on
/// cancel.
fn try_fzf(candidates: &[Candidate], current: Option<&Path>) -> Result<Option<PathBuf>> {
    if Command::new("fzf")
        .arg("--version")
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .is_err()
    {
        return Ok(None); // not installed
    }

    let mut entries = String::new();
    for c in candidates {
        // path<TAB>human size — fzf shows the second column as the label.
        // Plain text: fzf paints entries with its own theme, which follows
        // the terminal's palette instead of hardcoded RGB codes.
        entries.push_str(&format!(
            "{}\t{}\n",
            c.path.display(),
            colors::human_bytes(c.size)
        ));
    }
    let query = current
        .and_then(|c| c.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_default();
    let header = format!(
        "  enter=select · esc=cancel · type to filter (current: {})",
        current
            .map(|c| c.display().to_string())
            .unwrap_or_else(|| "none".into())
    );

    // No --color: fzf's default theme uses the terminal's own palette, so
    // the picker stays in sync with whatever colorscheme the user runs.
    let mut child = Command::new("fzf")
        .args(["--height=45%", "--reverse", "--prompt=Model> "])
        .arg(format!("--header={header}"))
        .arg(format!("--query={query}"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| anyhow::anyhow!("spawning fzf: {e}"))?;
    {
        let stdin = child.stdin.as_mut().expect("fzf stdin piped");
        stdin.write_all(entries.as_bytes())?;
    }
    let out = child
        .wait_with_output()
        .map_err(|e| anyhow::anyhow!("fzf: {e}"))?;
    if !out.status.success() {
        bail!("cancelled"); // fzf exits 1 on Esc / empty selection
    }
    let line = String::from_utf8_lossy(&out.stdout);
    let path = line
        .lines()
        .next()
        .and_then(|l| l.split('\t').next())
        .filter(|s| !s.is_empty());
    match path {
        Some(p) => Ok(Some(PathBuf::from(p))),
        None => bail!("cancelled"),
    }
}

/// Plain numbered menu on /dev/tty; selection printed to stdout by caller.
fn menu(candidates: &[Candidate], current: Option<&Path>) -> Result<PathBuf> {
    let mut tty = File::open("/dev/tty")?;
    // Bold/dim are SGR attributes — the terminal draws them with its own
    // palette, so the menu matches the user's theme like the fzf picker does.
    eprintln!("{}", colors::bold("Available models:"));
    for (i, c) in candidates.iter().enumerate() {
        let mark = if is_current(c, current) {
            colors::dim("  (current)")
        } else {
            String::new()
        };
        eprintln!(
            "  {:>2})  {}  {}{}",
            i + 1,
            colors::dim(&colors::human_bytes(c.size)),
            colors::bold(&c.path.display().to_string()),
            mark
        );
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
