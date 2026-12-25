//! ANSI truecolor styling from ciel's warm-neutral palette (base00–base0F).
//!
//! Colors are enabled only when stdout is a TTY and `NO_COLOR` is unset;
//! otherwise every helper degrades to the plain string.

use std::io::IsTerminal;
use std::sync::atomic::{AtomicBool, Ordering};

// Palette (see design notes): warm neutrals, flat, gentle contrast.
pub const STRONG: &str = "\x1b[38;2;233;220;203m"; // #E9DCCB
pub const TEXT: &str = "\x1b[38;2;208;195;183m"; // #D0C3B7
pub const MUTED: &str = "\x1b[38;2;170;155;144m"; // #AA9B90
pub const FAINT: &str = "\x1b[38;2;119;107;101m"; // #776B65
pub const PRIMARY: &str = "\x1b[38;2;197;164;119m"; // antique gold #C5A477
pub const SUCCESS: &str = "\x1b[38;2;146;155;124m"; // olive #929B7C
pub const DANGER: &str = "\x1b[38;2;184;137;145m"; // dusty rose #B88991
pub const RESET: &str = "\x1b[0m";

// SGR *attributes*, not colors: bold/dim render with the terminal's own
// palette, so UI built from these adapts to the user's theme instead of
// fighting it. Use them wherever the palette colors would look out of
// place (the model picker, fzf entries, etc.).
pub const BOLD: &str = "\x1b[1m";
pub const DIM: &str = "\x1b[2m";

static COLOR: AtomicBool = AtomicBool::new(false);

/// Call once at startup, after deciding whether colors are wanted.
pub fn init(enabled: bool) {
    COLOR.store(enabled, Ordering::Relaxed);
}

fn on() -> bool {
    COLOR.load(Ordering::Relaxed)
}

/// True when styled output makes sense (TTY stdout, `NO_COLOR` unset, TERM sane).
pub fn wants_color() -> bool {
    if std::env::var_os("NO_COLOR").is_some() {
        return false;
    }
    if std::env::var("TERM").map(|t| t == "dumb").unwrap_or(false) {
        return false;
    }
    std::io::stdout().is_terminal()
}

/// Wrap `s` in an ANSI code when colors are on.
pub fn paint(code: &str, s: &str) -> String {
    if on() {
        format!("{code}{s}{RESET}")
    } else {
        s.to_string()
    }
}

pub fn strong(s: &str) -> String {
    paint(STRONG, s)
}
pub fn text(s: &str) -> String {
    paint(TEXT, s)
}
pub fn muted(s: &str) -> String {
    paint(MUTED, s)
}
pub fn faint(s: &str) -> String {
    paint(FAINT, s)
}
pub fn primary(s: &str) -> String {
    paint(PRIMARY, s)
}
pub fn success(s: &str) -> String {
    paint(SUCCESS, s)
}
pub fn danger(s: &str) -> String {
    paint(DANGER, s)
}
/// Bold — the terminal renders it in its own emphasis color.
pub fn bold(s: &str) -> String {
    paint(BOLD, s)
}
/// Dim — the terminal renders it in its own muted color.
pub fn dim(s: &str) -> String {
    paint(DIM, s)
}

/// Pad to a fixed width *before* wrapping with color. Padding a colored
/// string would let the ANSI escapes count toward the width and break
/// column alignment, so table cells always go through these helpers.
pub fn left(s: &str, width: usize) -> String {
    format!("{: <width$}", s, width = width)
}

pub fn right(s: &str, width: usize) -> String {
    format!("{: >width$}", s, width = width)
}

/// "Name: value" lines with the label dimmed — used by banners and `config`.
pub fn kv(label: &str, value: &str) -> String {
    format!("{} {}", faint(&format!("{label}:")), value)
}

/// Human-readable byte size (binary units, one decimal).
pub fn human_bytes(n: u64) -> String {
    const UNITS: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1024.0 && i < UNITS.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n} B")
    } else {
        format!("{v:.1} {}", UNITS[i])
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn pad_helpers_measure_plain_text() {
        assert_eq!(super::left("ab", 5), "ab   ");
        assert_eq!(super::right("ab", 5), "   ab");
        assert_eq!(super::left("", 2), "  ");
    }
}
