//! Production-quality terminal rendering for streamed chat replies.
//!
//! `Stream` renders Markdown incrementally: finished blocks are printed
//! once and never touched again, while the still-streaming tail block is
//! redrawn in place with cursor management. Very long replies automatically
//! fall back to append-only line mode so the renderer never fights the
//! terminal's scrollback. Everything degrades to plain text when colors are
//! off or stdout is not a terminal.

use std::io::{self, Write};
use std::time::Instant;

use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::colors;

/// Terminal size in (columns, rows), probing every source we can think of.
///
/// Order: `$COLUMNS`/`$ROWS` (set by shells and some terminal wrappers),
/// the `terminal_size` crate (ioctl on stdout/stderr/`/dev/tty`), then a
/// direct `TIOCGWINSZ` on `/dev/tty`. A source reporting zero — web
/// terminals and some PTYs come up with an unset window size before the
/// first resize — is treated as a miss and we keep probing, so we never
/// silently render at a tiny clamped width.
fn term_size() -> Option<(usize, usize)> {
    if let Some(size) = env_size(std::env::var("COLUMNS").ok(), std::env::var("ROWS").ok()) {
        return Some(size);
    }
    if let Some((w, h)) = terminal_size::terminal_size() {
        let size = (usize::from(w.0), usize::from(h.0));
        if is_sane(size) {
            return Some(size);
        }
    }
    ioctl_tty()
}

fn env_size(cols: Option<String>, rows: Option<String>) -> Option<(usize, usize)> {
    let cols = cols?.trim().parse().ok()?;
    let rows = rows?.trim().parse().ok()?;
    is_sane((cols, rows)).then_some((cols, rows))
}

/// A zero-sized window (unset PTY size) is a probe miss, not a real size.
fn is_sane((cols, rows): (usize, usize)) -> bool {
    cols > 0 && rows > 0
}

#[repr(C)]
struct Winsize {
    ws_row: u16,
    ws_col: u16,
    ws_xpixel: u16,
    ws_ypixel: u16,
}

/// Direct `TIOCGWINSZ` on the controlling terminal — the last-resort probe
/// when stdout/stderr probes fail or report zero (e.g. stdout piped but the
/// tty itself is alive, or a pty the caller forgot to size at creation).
fn ioctl_tty() -> Option<(usize, usize)> {
    use std::fs::OpenOptions;
    use std::os::fd::AsRawFd;
    let file = OpenOptions::new().read(true).write(true).open("/dev/tty").ok()?;
    let mut ws = Winsize {
        ws_row: 0,
        ws_col: 0,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: `ws` is a valid pointer-sized struct for the ioctl command.
    let rc = unsafe {
        libc::ioctl(
            file.as_raw_fd(),
            libc::TIOCGWINSZ,
            &mut ws as *mut Winsize,
        )
    };
    if rc == 0 && ws.ws_col > 0 && ws.ws_row > 0 {
        Some((usize::from(ws.ws_col), usize::from(ws.ws_row)))
    } else {
        None
    }
}

/// Terminal width in columns (fallback 80 when truly unknown).
pub fn term_width() -> usize {
    term_size().map_or(80, |(cols, _)| cols).clamp(24, 512)
}

/// Terminal height in rows (fallback 24 when truly unknown).
pub fn term_height() -> usize {
    term_size().map_or(24, |(_, rows)| rows).clamp(6, 512)
}

/// Text emphasis used by the renderer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Style {
    Plain,
    Bold,
    Italic,
    Code,
    Link,
    Url,
    Faint,
    Primary,
    Rail,
}

fn paint_style(style: Style, s: &str) -> String {
    if s.is_empty() {
        return String::new();
    }
    match style {
        Style::Plain => s.to_string(),
        // Bold brightens on most terminals; pair with the strong color.
        Style::Bold => colors::paint("\x1b[1m\x1b[38;2;233;220;203m", s),
        Style::Italic => colors::paint("\x1b[3m\x1b[38;2;208;195;183m", s),
        // Inline code: slightly brighter warm text on a subtle warm ground.
        Style::Code => colors::paint("\x1b[38;2;214;200;184;48;2;46;42;38m", s),
        Style::Link => colors::paint("\x1b[4m\x1b[38;2;197;164;119m", s),
        Style::Url => colors::paint("\x1b[38;2;119;107;101m", s),
        Style::Faint => colors::faint(s),
        Style::Primary => colors::primary(s),
        Style::Rail => colors::paint("\x1b[38;2;140;126;117m", s),
    }
}

/// Split inline Markdown into styled tokens. Handles `**bold**`, `*italic*`,
/// `` `code` `` and `[text](url)`. Unbalanced markers stay literal.
fn parse_inline(s: &str) -> Vec<(Style, String)> {
    let mut out: Vec<(Style, String)> = Vec::new();
    let mut plain = String::new();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0usize;

    macro_rules! flush_plain {
        () => {
            if !plain.is_empty() {
                out.push((Style::Plain, std::mem::take(&mut plain)));
            }
        };
    }

    while i < chars.len() {
        let c = chars[i];
        match c {
            '`' => {
                if let Some(j) = (i + 1..chars.len()).find(|&k| chars[k] == '`') {
                    flush_plain!();
                    let inner: String = chars[i + 1..j].iter().collect();
                    out.push((Style::Code, inner));
                    i = j + 1;
                    continue;
                }
            }
            '*' if chars.get(i + 1) == Some(&'*') => {
                let mut j = i + 2;
                let mut close = None;
                while j + 1 < chars.len() {
                    if chars[j] == '*' && chars[j + 1] == '*' {
                        close = Some(j);
                        break;
                    }
                    j += 1;
                }
                if let Some(j) = close {
                    flush_plain!();
                    let inner: String = chars[i + 2..j].iter().collect();
                    out.push((Style::Bold, inner));
                    i = j + 2;
                    continue;
                }
            }
            '*' => {
                if let Some(j) = (i + 1..chars.len()).find(|&k| chars[k] == '*') {
                    flush_plain!();
                    let inner: String = chars[i + 1..j].iter().collect();
                    out.push((Style::Italic, inner));
                    i = j + 1;
                    continue;
                }
            }
            '[' => {
                // Try a [text](url) link; otherwise fall through as literal.
                let mut j = i + 1;
                let mut text_end = None;
                while j < chars.len() {
                    if chars[j] == ']' {
                        text_end = Some(j);
                        break;
                    }
                    j += 1;
                }
                if let Some(te) = text_end {
                    if chars.get(te + 1) == Some(&'(') {
                        if let Some(k) = (te + 2..chars.len()).find(|&x| chars[x] == ')') {
                            flush_plain!();
                            let text: String = chars[i + 1..te].iter().collect();
                            let url: String = chars[te + 2..k].iter().collect();
                            out.push((Style::Link, text));
                            out.push((Style::Plain, " ".to_string()));
                            out.push((Style::Url, format!("({url})")));
                            i = k + 1;
                            continue;
                        }
                    }
                }
            }
            _ => {}
        }
        plain.push(c);
        i += 1;
    }
    flush_plain!();
    out
}

/// Split styled tokens into space-separated words, keeping their style.
fn words_of(tokens: &[(Style, String)]) -> Vec<(Style, String)> {
    let mut words = Vec::new();
    for (st, t) in tokens {
        for w in t.split(' ') {
            if !w.is_empty() {
                words.push((*st, w.to_string()));
            }
        }
    }
    words
}

/// Greedy word wrap over styled words. `left_pad` columns of the line are
/// reserved (hanging indents), the rest is filled up to `width`.
fn wrap_words(words: &[(Style, String)], width: usize, left_pad: usize) -> Vec<Vec<(Style, String)>> {
    let avail = width.saturating_sub(left_pad).max(4);
    let mut lines: Vec<Vec<(Style, String)>> = Vec::new();
    let mut cur: Vec<(Style, String)> = Vec::new();
    let mut cur_w = 0usize;
    for (st, text) in words {
        for chunk in chunk_to_width(text, avail) {
            let cw = chunk.width();
            let need = if cur.is_empty() { cw } else { 1 + cw };
            if !cur.is_empty() && cur_w + need > avail {
                lines.push(std::mem::take(&mut cur));
                cur_w = 0;
            }
            if !cur.is_empty() {
                cur_w += 1;
            }
            cur_w += cw;
            cur.push((*st, chunk));
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

/// Hard-split a string into chunks whose display width never exceeds `max`.
fn chunk_to_width(s: &str, max: usize) -> Vec<String> {
    let max = max.max(1);
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut w = 0usize;
    for ch in s.chars() {
        let cw = UnicodeWidthChar::width(ch).unwrap_or(0);
        if w + cw > max && !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
            w = 0;
        }
        cur.push(ch);
        w += cw;
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn render_line(words: &[(Style, String)], left_pad: usize) -> String {
    let mut s = String::new();
    for (i, (st, w)) in words.iter().enumerate() {
        if i > 0 {
            s.push(' ');
        }
        s.push_str(&paint_style(*st, w));
    }
    format!("{}{}", " ".repeat(left_pad), s)
}

/// Split a raw buffer into top-level blocks: blank lines separate, fenced
/// code blocks (``` … ```) are single blocks even across blank lines.
/// An unterminated fence swallows everything to the end.
fn split_blocks(buf: &str) -> Vec<String> {
    let mut blocks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut in_fence = false;
    for line in buf.lines() {
        let trimmed = line.trim_start();
        if in_fence {
            cur.push_str(line);
            cur.push('\n');
            if trimmed.starts_with("```") {
                in_fence = false;
                blocks.push(cur.trim_end().to_string());
                cur.clear();
            }
            continue;
        }
        if trimmed.starts_with("```") {
            if !cur.is_empty() {
                blocks.push(cur.trim_end().to_string());
                cur.clear();
            }
            in_fence = true;
            cur.push_str(line);
            cur.push('\n');
            continue;
        }
        if line.trim().is_empty() {
            if !cur.is_empty() {
                blocks.push(cur.trim_end().to_string());
                cur.clear();
            }
            continue;
        }
        cur.push_str(line);
        cur.push('\n');
    }
    if !cur.is_empty() {
        blocks.push(cur.trim_end().to_string());
    }
    blocks
}

fn is_hr(t: &str) -> bool {
    t.len() >= 3 && t.chars().all(|c| matches!(c, '-' | '*' | '_'))
}

fn is_table_sep(t: &str) -> bool {
    t.starts_with('|') && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' '))
}

/// Render one completed block into styled, pre-wrapped terminal lines.
pub fn render_block(block: &str, width: usize) -> Vec<String> {
    let lines: Vec<&str> = block.lines().collect();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0usize;

    // Fenced code block: dim text, one blank line of breathing room before.
    if lines.first().is_some_and(|l| l.trim_start().starts_with("```")) {
        out.push(String::new());
        i = 1;
        while i < lines.len() && !lines[i].trim().starts_with("```") {
            let l = lines[i];
            if l.trim().is_empty() {
                out.push(String::new());
            } else {
                for chunk in chunk_to_width(l.trim_end(), width) {
                    out.push(paint_style(Style::Code, &chunk));
                }
            }
            i += 1;
        }
        return out;
    }

    let mut para: Vec<String> = Vec::new();
    let flush_para = |para: &mut Vec<String>, out: &mut Vec<String>| {
        if para.is_empty() {
            return;
        }
        let joined = para.join(" ");
        let tokens = parse_inline(&joined);
        let words = words_of(&tokens);
        for line in wrap_words(&words, width, 0) {
            out.push(render_line(&line, 0));
        }
        para.clear();
    };

    while i < lines.len() {
        let line = lines[i];
        let t = line.trim();
        i += 1;
        if t.is_empty() {
            flush_para(&mut para, &mut out);
            continue;
        }

        // Heading: bold, markers stripped.
        let hashes = t.chars().take_while(|&c| c == '#').count();
        if (1..=6).contains(&hashes) {
            let text = t[hashes..].trim();
            if !text.is_empty() {
                flush_para(&mut para, &mut out);
                out.push(paint_style(Style::Bold, text));
                continue;
            }
        }

        // Horizontal rule.
        if is_hr(t) {
            flush_para(&mut para, &mut out);
            out.push(paint_style(Style::Faint, &"─".repeat(width.min(48))));
            continue;
        }

        // Blockquote: warm rail on the left.
        if let Some(rest) = t.strip_prefix("> ") {
            flush_para(&mut para, &mut out);
            let tokens = parse_inline(rest);
            let words = words_of(&tokens);
            for (n, wl) in wrap_words(&words, width, 2).into_iter().enumerate() {
                let pad = if n == 0 {
                    paint_style(Style::Rail, "┃ ")
                } else {
                    "  ".to_string()
                };
                out.push(format!("{pad}{}", render_line(&wl, 0)));
            }
            continue;
        }

        // Bullet list.
        let bullet = t
            .strip_prefix("- ")
            .or_else(|| t.strip_prefix("* "))
            .or_else(|| t.strip_prefix("+ "));
        if let Some(rest) = bullet {
            flush_para(&mut para, &mut out);
            let indent = line.chars().take_while(|&c| c == ' ').count();
            let tokens = parse_inline(rest);
            let words = words_of(&tokens);
            for (n, wl) in wrap_words(&words, width, indent + 2).into_iter().enumerate() {
                if n == 0 {
                    out.push(format!(
                        "{}{} {}",
                        " ".repeat(indent),
                        paint_style(Style::Primary, "•"),
                        render_line(&wl, 0)
                    ));
                } else {
                    out.push(format!("{}{}", " ".repeat(indent + 2), render_line(&wl, 0)));
                }
            }
            continue;
        }

        // Ordered list: keep the number, styled.
        let mut digits = 0;
        let cs: Vec<char> = t.chars().collect();
        while digits < cs.len() && cs[digits].is_ascii_digit() {
            digits += 1;
        }
        if digits > 0
            && digits < cs.len()
            && matches!(cs[digits], '.' | ')')
            && cs.get(digits + 1) == Some(&' ')
        {
            flush_para(&mut para, &mut out);
            let rest: String = cs[digits + 2..].iter().collect();
            let marker = format!("{}.", paint_style(Style::Primary, &t[..digits]));
            let tokens = parse_inline(&rest);
            let words = words_of(&tokens);
            let pad_w = digits + 2;
            for (n, wl) in wrap_words(&words, width, pad_w).into_iter().enumerate() {
                if n == 0 {
                    out.push(format!("{marker} {}", render_line(&wl, 0)));
                } else {
                    out.push(format!("{}{}", " ".repeat(pad_w), render_line(&wl, 0)));
                }
            }
            continue;
        }

        // Table rows: keep the shape, dim the separator.
        if t.starts_with('|') {
            flush_para(&mut para, &mut out);
            if is_table_sep(t) {
                out.push(paint_style(Style::Faint, t));
            } else {
                for chunk in chunk_to_width(t, width) {
                    out.push(paint_style(Style::Plain, &chunk));
                }
            }
            continue;
        }

        para.push(t.to_string());
    }
    flush_para(&mut para, &mut out);
    out
}

/// Per-source-line rendering for the append-only tail fallback, covering
/// source lines `[start, end)`. Each line is styled independently, so lines
/// already printed never change.
fn render_tail(block: &str, width: usize, start: usize, end: usize) -> Vec<String> {
    let mut out = Vec::new();
    for (idx, line) in block.lines().enumerate() {
        if idx < start || idx >= end {
            continue;
        }
        let t = line.trim();
        if t.starts_with("```") {
            continue; // fence markers stay silent
        }
        if t.is_empty() {
            out.push(String::new());
            continue;
        }
        let tokens = parse_inline(t);
        let words = words_of(&tokens);
        for wl in wrap_words(&words, width, 0) {
            out.push(render_line(&wl, 0));
        }
    }
    out
}

/// Animated "thinking" indicator shown while the first token is in flight.
/// Cleared completely when the first chunk arrives, so it never leaves marks
/// on the transcript.
pub struct Spinner {
    frames: [&'static str; 6],
    idx: usize,
    active: bool,
    started: Option<Instant>,
}

impl Spinner {
    pub fn new() -> Self {
        Spinner {
            // Claude-style spark frames; subtle and short.
            frames: ["✢", "✳", "✶", "✻", "✽", "✻"],
            idx: 0,
            active: false,
            started: None,
        }
    }

    /// Call on every timer tick. The spinner only appears after a short
    /// delay so fast replies never flicker.
    pub fn tick(&mut self) {
        let now = Instant::now();
        match self.started {
            None => {
                self.started = Some(now);
                return;
            }
            Some(t0) if now.duration_since(t0) < std::time::Duration::from_millis(180) => return,
            Some(_) => {}
        }
        let frame = self.frames[self.idx % self.frames.len()];
        self.idx += 1;
        self.active = true;
        let _ = write!(
            io::stdout(),
            "\r  {} {}",
            colors::primary(frame),
            colors::faint("thinking")
        );
        let _ = io::stdout().flush();
    }

    /// Erase the spinner line entirely.
    pub fn stop(&mut self) {
        if self.active {
            let _ = write!(io::stdout(), "\r\x1b[K");
            let _ = io::stdout().flush();
            self.active = false;
        }
    }
}

impl Drop for Spinner {
    fn drop(&mut self) {
        self.stop();
    }
}

/// Incremental Markdown renderer for one streamed reply.
///
/// Finished blocks are printed once; the in-progress tail block is redrawn
/// in place until the stream ends. Once the tail outgrows the screen, the
/// renderer switches to append-only mode and never redraws again.
pub struct Stream {
    printed: usize,
    width: usize,
    height: usize,
    append_mode: bool,
    /// Screen rows currently occupied by the redrawn tail.
    active_lines: usize,
    /// Source lines of the tail block finalized on screen. In append mode the
    /// line at this index is deliberately held back until the next chunk
    /// confirms it is complete, so partial lines never print twice.
    src_out: usize,
}

impl Stream {
    pub fn new() -> Self {
        Stream {
            printed: 0,
            width: term_width(),
            height: term_height(),
            append_mode: false,
            active_lines: 0,
            src_out: 0,
        }
    }

    /// Re-render everything known about the reply so far.
    pub fn update(&mut self, buf: &str) -> io::Result<()> {
        let blocks = split_blocks(buf);
        let n = blocks.len();
        let stdout = io::stdout();
        let mut out = stdout.lock();

        // Print finished blocks (everything before the last one).
        while self.printed + 1 < n {
            let rendered = render_block(&blocks[self.printed], self.width);
            for l in &rendered {
                writeln!(out, "{l}")?;
            }
            self.printed += 1;
        }

        let Some(active) = blocks.last() else {
            return out.flush();
        };
        let src_lines = active.lines().count();

        if !self.append_mode {
            let rendered = render_block(active, self.width);
            if rendered.len() + 1 > self.height.saturating_sub(3) {
                // The tail no longer fits for in-place redraw. Clear the
                // drawn area, restart in append-only mode from scratch, and
                // hold back the still-growing last source line.
                write!(out, "\r\x1b[{}A\x1b[J", self.active_lines)?;
                self.append_mode = true;
                let tail = render_tail(active, self.width, 0, src_lines.saturating_sub(1));
                for l in &tail {
                    writeln!(out, "{l}")?;
                }
                self.src_out = src_lines.saturating_sub(1);
                self.active_lines = 0;
                return out.flush();
            }
            // Redraw the tail in place: up, clear down, print.
            if self.active_lines > 0 {
                write!(out, "\r\x1b[{}A\x1b[J", self.active_lines)?;
            }
            for l in &rendered {
                writeln!(out, "{l}")?;
            }
            self.active_lines = rendered.len();
            self.src_out = src_lines;
            return out.flush();
        }

        // Append-only mode: finalize every source line except the last one,
        // which may still grow with the next chunk.
        let emit = src_lines.saturating_sub(1);
        if emit > self.src_out {
            let tail = render_tail(active, self.width, self.src_out, emit);
            for l in &tail {
                writeln!(out, "{l}")?;
            }
            self.src_out = emit;
        }
        out.flush()
    }

    /// Final render plus a blank line so the next prompt gets breathing room.
    pub fn finish(&mut self, buf: &str) -> io::Result<()> {
        if self.append_mode {
            // Flush the held-back last line, then breathe.
            if let Some(active) = split_blocks(buf).last() {
                let total = active.lines().count();
                if total > self.src_out {
                    let tail = render_tail(active, self.width, self.src_out, total);
                    let mut out = io::stdout().lock();
                    for l in &tail {
                        writeln!(out, "{l}")?;
                    }
                    out.flush()?;
                }
            }
            writeln!(io::stdout())?;
            return io::stdout().flush();
        }
        self.update(buf)?;
        if self.active_lines > 0 {
            writeln!(io::stdout())?;
            io::stdout().flush()?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Style names for assertions (colors are off in tests, so output is plain
    /// text; this checks the token structure instead).
    fn sty(s: &Style) -> &'static str {
        match s {
            Style::Plain => "plain",
            Style::Bold => "bold",
            Style::Italic => "italic",
            Style::Code => "code",
            Style::Link => "link",
            Style::Url => "url",
            Style::Faint => "faint",
            Style::Primary => "primary",
            Style::Rail => "rail",
        }
    }

    #[test]
    fn split_blocks_separates_paragraphs_and_fences() {
        let blocks = split_blocks("hello world\n\n```rust\nfn main() {}\n```\n\nsecond");
        assert_eq!(blocks.len(), 3);
        assert_eq!(blocks[0], "hello world");
        assert!(blocks[1].starts_with("```rust"));
        assert!(blocks[1].contains("fn main()"));
        assert_eq!(blocks[2], "second");
    }

    #[test]
    fn split_blocks_keeps_unclosed_fence_as_one_block() {
        let blocks = split_blocks("text\n\n```py\nx = 1\n");
        assert_eq!(blocks.len(), 2);
        assert!(blocks[1].contains("x = 1"));
    }

    #[test]
    fn parse_inline_styles_markers() {
        let toks = parse_inline("a **bold** `code` *it* [t](u) end");
        let flat: Vec<(&str, &str)> = toks.iter().map(|(s, t)| (sty(s), t.as_str())).collect();
        assert!(flat.contains(&("plain", "a ")));
        assert!(flat.contains(&("bold", "bold")));
        assert!(flat.contains(&("code", "code")));
        assert!(flat.contains(&("italic", "it")));
        assert!(flat.contains(&("link", "t")));
        assert!(flat.contains(&("url", "(u)")));
    }

    #[test]
    fn parse_inline_keeps_unbalanced_markers_literal() {
        let toks = parse_inline("2 ** 3 = 8");
        let flat: Vec<(&str, &str)> = toks.iter().map(|(s, t)| (sty(s), t.as_str())).collect();
        assert!(flat.iter().all(|(s, _)| *s == "plain"));
        let joined: String = flat.iter().map(|(_, t)| *t).collect();
        assert_eq!(joined, "2 ** 3 = 8");
    }

    #[test]
    fn render_block_headings_bullets_quotes_hr() {
        // Colors are off in tests, so styled output reduces to its text.
        assert_eq!(render_block("# Title", 80), vec!["Title"]);
        assert_eq!(render_block("- item one", 80), vec!["\u{2022} item one"]);
        assert_eq!(render_block("> quoted", 80), vec!["\u{2503} quoted"]);
        assert_eq!(render_block("1. first", 80), vec!["1. first"]);
        assert_eq!(
            render_block("---", 80),
            vec!["\u{2500}".repeat(48)]
        );
    }

    #[test]
    fn render_block_fenced_code_gets_blank_line_before() {
        let out = render_block("```py\nx = 1\n```", 80);
        assert_eq!(out, vec!["", "x = 1"]);
    }

    #[test]
    fn render_block_wraps_paragraphs() {
        let text = "alpha beta gamma delta epsilon zeta eta theta";
        let out = render_block(text, 20);
        assert!(out.len() > 1);
        for line in &out {
            assert!(line.chars().count() <= 20, "line too wide: {line:?}");
        }
        // All words survive the wrap.
        let joined: String = out.iter().map(|l| l.trim()).collect::<Vec<_>>().join(" ");
        for w in text.split(' ') {
            assert!(joined.contains(w), "lost word {w:?}");
        }
    }

    #[test]
    fn chunk_to_width_splits_long_words() {
        let chunks = chunk_to_width(&"x".repeat(25), 10);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].len(), 10);
        assert_eq!(chunks[2].len(), 5);
    }

    #[test]
    fn wrap_words_respects_width_and_keeps_all_words() {
        let words = parse_inline("one two three four five six seven");
        let words = words_of(&words);
        let lines = wrap_words(&words, 12, 0);
        assert!(lines.len() >= 2);
        for line in &lines {
            let rendered = render_line(line, 0);
            assert!(rendered.chars().count() <= 12, "too wide: {rendered:?}");
        }
        let joined: String = lines
            .iter()
            .flat_map(|l| l.iter().map(|(_, t)| t.clone()))
            .collect::<Vec<_>>()
            .join("");
        for w in ["one", "four", "seven"] {
            assert!(joined.contains(w), "lost word {w:?}");
        }
    }
}
