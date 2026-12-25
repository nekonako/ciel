//! Image capture for chat attachments: system clipboard + image files.
//!
//! A terminal carries text on stdin only — an image never arrives as bytes —
//! so attachments are fetched with helper tools (`wl-paste`, `xclip`,
//! `osascript`, powershell) or read straight from a path the user dragged,
//! pasted, or mentioned. Formats are limited to what the vision models
//! accept: png, jpg, gif, bmp.

use anyhow::{bail, Context, Result};
use std::path::{Path, PathBuf};
use std::process::Stdio;

/// Hard cap on one attached image (before base64 inflation).
pub const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;

/// Image formats the vision path accepts, identified by magic bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageFormat {
    Png,
    Jpeg,
    Gif,
    Bmp,
}

impl ImageFormat {
    /// Identify a format from its magic bytes; `None` for anything else
    /// (webp, svg, heic, text, ...).
    pub fn sniff(bytes: &[u8]) -> Option<Self> {
        match bytes {
            [0x89, b'P', b'N', b'G', ..] => Some(ImageFormat::Png),
            [0xFF, 0xD8, 0xFF, ..] => Some(ImageFormat::Jpeg),
            [b'G', b'I', b'F', b'8', b'7', b'a', ..]
            | [b'G', b'I', b'F', b'8', b'9', b'a', ..] => Some(ImageFormat::Gif),
            [b'B', b'M', ..] => Some(ImageFormat::Bmp),
            _ => None,
        }
    }

    pub fn mime(self) -> &'static str {
        match self {
            ImageFormat::Png => "image/png",
            ImageFormat::Jpeg => "image/jpeg",
            ImageFormat::Gif => "image/gif",
            ImageFormat::Bmp => "image/bmp",
        }
    }

    pub fn ext(self) -> &'static str {
        match self {
            ImageFormat::Png => "png",
            ImageFormat::Jpeg => "jpg",
            ImageFormat::Gif => "gif",
            ImageFormat::Bmp => "bmp",
        }
    }

    /// True for file extensions treated as image files (the cheap pre-check
    /// before reading anything off disk).
    pub fn by_extension(path: &Path) -> bool {
        matches!(
            path.extension()
                .and_then(|e| e.to_str())
                .map(str::to_ascii_lowercase),
            Some(ref e) if matches!(e.as_str(), "png" | "jpg" | "jpeg" | "gif" | "bmp")
        )
    }
}

/// A captured image: raw encoded bytes + detected format.
pub struct ClipImage {
    pub bytes: Vec<u8>,
    pub format: ImageFormat,
}

impl ClipImage {
    /// Validate captured bytes: non-empty, under the cap, known format.
    pub fn new(bytes: Vec<u8>) -> Result<Self> {
        if bytes.is_empty() {
            bail!("empty image data");
        }
        if bytes.len() > MAX_IMAGE_BYTES {
            bail!(
                "image too large ({:.0} MiB, max {} MiB)",
                bytes.len() as f64 / 1_048_576.0,
                MAX_IMAGE_BYTES / 1_048_576
            );
        }
        let format = ImageFormat::sniff(&bytes).ok_or_else(|| {
            anyhow::anyhow!("unsupported image format — vision models accept png, jpg, gif, bmp")
        })?;
        Ok(Self { bytes, format })
    }

    /// Human-readable size for UI lines.
    pub fn human_size(&self) -> String {
        let b = self.bytes.len();
        if b >= 1_048_576 {
            format!("{:.1} MiB", b as f64 / 1_048_576.0)
        } else if b >= 1024 {
            format!("{:.1} KiB", b as f64 / 1024.0)
        } else {
            format!("{b} B")
        }
    }
}

/// Read an image from a file path (`/image <path>`, dragged path, @mention).
pub fn load_file(path: &Path) -> Result<ClipImage> {
    let bytes =
        std::fs::read(path).with_context(|| format!("reading {}", path.display()))?;
    ClipImage::new(bytes).with_context(|| path.display().to_string())
}

/// Resolve a leading `~` to the user's home directory.
pub fn expand_home(p: &str) -> PathBuf {
    if p == "~" || p.starts_with("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            let mut home = PathBuf::from(home);
            if let Some(rest) = p.strip_prefix("~/") {
                home.push(rest);
            }
            return home;
        }
    }
    PathBuf::from(p)
}

/// Recognise a line that is nothing but a path to an image file — the shape
/// drag & drop and "copy file location" leave in a terminal. Quotes and
/// backslash-escaped spaces are undone. Returns `None` for anything else
/// (including paths to non-images, so prose is never swallowed).
pub fn lone_image_path(line: &str) -> Option<PathBuf> {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    // Quotes and backslash-escaped spaces are undone; a bare path with
    // unescaped spaces is accepted too — the is_file check below is the real
    // guard, so prose (which never resolves to an existing image file, and
    // always carries the trailing punctuation of a sentence) is untouched.
    let unquoted = trimmed
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(trimmed);
    let candidate = unquoted.replace("\\ ", " ");
    let path = expand_home(&candidate);
    if !path.is_file() || !ImageFormat::by_extension(&path) {
        return None;
    }
    Some(path)
}

/// The image currently on the system clipboard, if it holds a supported one.
/// `Ok(None)` = clipboard holds nothing image-like; `Err` = no tool or a
/// problem worth showing.
pub async fn from_clipboard() -> Result<Option<ClipImage>> {
    platform_clipboard().await
}

/// Run a clipboard helper; `Ok(None)` when it exits non-zero (nothing to
/// give), `Ok(Some(stdout))` otherwise — possibly empty, because the
/// macOS/Windows paths deliver bytes through a temp file, not stdout.
async fn grab(tool: &str, args: &[&str]) -> Result<Option<Vec<u8>>> {
    let out = tokio::time::timeout(std::time::Duration::from_secs(5), async {
        tokio::process::Command::new(tool)
            .args(args)
            .stdin(Stdio::null())
            .output()
            .await
    })
    .await
    .with_context(|| format!("`{tool}` timed out"))?
    .with_context(|| format!("running `{tool}`"))?;
    // Non-zero exit = the helper had nothing to give (missing type, no PNG
    // on the clipboard, ...). Zero exit returns stdout even when empty — the
    // macOS/Windows paths deliver bytes through a temp file instead.
    Ok(out.status.success().then_some(out.stdout))
}

#[cfg(target_os = "linux")]
async fn platform_clipboard() -> Result<Option<ClipImage>> {
    const MIMES: [&str; 4] = ["image/png", "image/jpeg", "image/gif", "image/bmp"];

    // Wayland: wl-clipboard reads the compositor clipboard directly.
    if std::env::var_os("WAYLAND_DISPLAY").is_some() && find_tool("wl-paste").is_some() {
        for mime in MIMES {
            if let Some(bytes) = grab("wl-paste", &["-t", mime]).await? {
                if !bytes.is_empty() {
                    return Ok(Some(ClipImage::new(bytes)?));
                }
            }
        }
        // Reachable but nothing supported: say *why* when the clipboard does
        // hold an image of another kind (e.g. webp).
        if let Some(types) = grab("wl-paste", &["-l"]).await? {
            let text = String::from_utf8_lossy(&types).to_lowercase();
            if text.lines().any(|l| l.starts_with("image/")) {
                bail!("clipboard holds an image format vision models don't accept (supported: png, jpg, gif, bmp)");
            }
        }
        return Ok(None);
    }

    // X11: xclip, if present.
    if let Some(xclip) = find_tool("xclip") {
        let tool = xclip.to_string_lossy().into_owned();
        if let Some(targets) = grab(&tool, &["-selection", "clipboard", "-t", "TARGETS", "-o"]).await? {
            let text = String::from_utf8_lossy(&targets).to_lowercase();
            for mime in MIMES {
                if text.contains(mime) {
                    if let Some(bytes) = grab(&tool, &["-selection", "clipboard", "-t", mime, "-o"]).await? {
                        if !bytes.is_empty() {
                            return Ok(Some(ClipImage::new(bytes)?));
                        }
                    }
                }
            }
            if text.lines().any(|l| l.starts_with("image/")) {
                bail!("clipboard holds an image format vision models don't accept (supported: png, jpg, gif, bmp)");
            }
        }
        return Ok(None);
    }

    bail!("no clipboard tool found — install wl-clipboard (Wayland) or xclip (X11), or attach a file with `/image <path>`")
}

#[cfg(target_os = "macos")]
async fn platform_clipboard() -> Result<Option<ClipImage>> {
    let path = std::env::temp_dir().join(format!("ciel-clip-{}.png", std::process::id()));
    let path_str = path.to_string_lossy().into_owned();
    let script = format!(
        "set tmp to POSIX file \"{path_str}\"\n\
         try\n\
             set img to the clipboard as «class PNGf»\n\
             set fh to open for access tmp with write permission\n\
             set eof of fh to 0\n\
             write img to fh\n\
             close access fh\n\
             return \"ok\"\n\
         on error errMsg\n\
             try\n\
                 close access tmp\n\
             end try\n\
             return \"err\"\n\
         end try"
    );
    match grab("osascript", &["-e", &script]).await? {
        Some(stdout) if stdout.starts_with(b"ok") => {
            let data =
                std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
            let _ = std::fs::remove_file(&path);
            Ok(Some(ClipImage::new(data)?))
        }
        // No PNG on the clipboard (or a clipboard read error) — treat as empty.
        _ => Ok(None),
    }
}

#[cfg(target_os = "windows")]
async fn platform_clipboard() -> Result<Option<ClipImage>> {
    let path = std::env::temp_dir().join(format!("ciel-clip-{}.png", std::process::id()));
    let script = format!(
        "Add-Type -AssemblyName System.Windows.Forms; \
         $img = [System.Windows.Forms.Clipboard]::GetImage(); \
         if ($img) {{ $img.Save('{}') }} else {{ exit 1 }}",
        path.display()
    );
    match grab("powershell", &["-NoProfile", "-Command", &script]).await? {
        Some(_) => {
            let data =
                std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
            let _ = std::fs::remove_file(&path);
            Ok(Some(ClipImage::new(data)?))
        }
        None => Ok(None),
    }
}

#[cfg(not(any(
    target_os = "linux",
    target_os = "macos",
    target_os = "windows"
)))]
async fn platform_clipboard() -> Result<Option<ClipImage>> {
    bail!("clipboard image capture is not supported here — use `/image <path>` instead")
}

/// Locate an executable on `$PATH`.
fn find_tool(prog: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path)
        .map(|dir| dir.join(prog))
        .find(|p| p.is_file())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniffs_supported_formats_and_rejects_others() {
        let png = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
        assert_eq!(ImageFormat::sniff(&png), Some(ImageFormat::Png));
        let jpeg = vec![0xFF, 0xD8, 0xFF, 0xE0];
        assert_eq!(ImageFormat::sniff(&jpeg), Some(ImageFormat::Jpeg));
        let gif = b"GIF89a....".to_vec();
        assert_eq!(ImageFormat::sniff(&gif), Some(ImageFormat::Gif));
        let bmp = b"BM....".to_vec();
        assert_eq!(ImageFormat::sniff(&bmp), Some(ImageFormat::Bmp));
        // webp (RIFF....WEBP), svg-ish text, empty → None
        assert_eq!(ImageFormat::sniff(b"RIFF\0\0\0\0WEBPVP8 "), None);
        assert_eq!(ImageFormat::sniff(b"<svg"), None);
        assert_eq!(ImageFormat::sniff(b""), None);
    }

    #[test]
    fn clip_image_validates_size_and_format() {
        let ok = vec![0x89, b'P', b'N', b'G'];
        assert!(ClipImage::new(ok).is_ok());
        assert!(ClipImage::new(vec![]).is_err()); // empty
        assert!(ClipImage::new(b"not an image".to_vec()).is_err()); // bad magic
        assert!(ClipImage::new(vec![0u8; MAX_IMAGE_BYTES + 1]).is_err()); // oversized
    }

    #[test]
    fn mime_and_ext_agree() {
        assert_eq!(ImageFormat::Png.mime(), "image/png");
        assert_eq!(ImageFormat::Jpeg.mime(), "image/jpeg");
        assert_eq!(ImageFormat::Png.ext(), "png");
        assert_eq!(ImageFormat::Jpeg.ext(), "jpg");
    }

    #[test]
    fn extension_precheck_covers_jpeg_spellings() {
        assert!(ImageFormat::by_extension(Path::new("a/b.PNG")));
        assert!(ImageFormat::by_extension(Path::new("shot.jpeg")));
        assert!(!ImageFormat::by_extension(Path::new("note.txt")));
        assert!(!ImageFormat::by_extension(Path::new("pic.webp")));
    }

    #[test]
    fn lone_path_recognises_drops_and_ignores_everything_else() {
        let dir = std::env::temp_dir().join("ciel-clip-test-lone");
        std::fs::create_dir_all(&dir).unwrap();
        let img = dir.join("my shot.png");
        std::fs::write(&img, [0x89, b'P', b'N', b'G']).unwrap();
        // bare path
        assert_eq!(lone_image_path(&img.to_string_lossy()), Some(img.clone()));
        // quoted (drag & drop in most terminals)
        assert_eq!(
            lone_image_path(&format!("\"{}\"", img.to_string_lossy())),
            Some(img.clone())
        );
        // backslash-escaped spaces
        let escaped = img.to_string_lossy().replace(' ', "\\ ");
        assert_eq!(lone_image_path(&escaped), Some(img.clone()));
        // a sentence mentioning a path is NOT a lone path
        assert_eq!(
            lone_image_path(&format!("what is in {}?", img.display())),
            None
        );
        // non-image extension
        let txt = dir.join("note.txt");
        std::fs::write(&txt, b"hi").unwrap();
        assert_eq!(lone_image_path(&txt.to_string_lossy()), None);
        // missing file
        assert_eq!(lone_image_path("/nonexistent/x.png"), None);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn expand_home_resolves_tilde_and_passes_other_paths_through() {
        assert_eq!(expand_home("/abs/path.png"), PathBuf::from("/abs/path.png"));
        assert_eq!(expand_home("relative.png"), PathBuf::from("relative.png"));
        if let Some(home) = std::env::var_os("HOME") {
            assert_eq!(expand_home("~/x.png"), Path::new(&home).join("x.png"));
        }
    }
}
