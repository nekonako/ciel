//! Multimodal image helpers: OpenAI `image_url` decoding/fetching, magic-byte
//! sniffing, and conversion to `ciel-core` [`ChatMessage`] attachments.

use std::time::Duration;

use axum::http::StatusCode;
use base64::{engine::general_purpose::STANDARD as B64, Engine as _};
use ciel_core::types::{ChatMessage, Role};
use futures_util::StreamExt;

use crate::openai::{ChatMessageReq, ContentPart, MessageContent};

/// Hard cap on inbound HTTP/data-URL images (20 MiB decoded).
pub const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
/// Hard cap on workspace images read by the agent `read_image` tool (10 MiB).
pub const MAX_LOCAL_IMAGE_BYTES: usize = 10 * 1024 * 1024;
/// Timeout for fetching remote `http(s)://` image URLs.
const IMAGE_FETCH_TIMEOUT: Duration = Duration::from_secs(15);
/// Default llama.cpp mtmd media marker.
pub const MEDIA_MARKER: &str = "<__media__>";

/// An image ready to travel to either a remote OpenAI provider (`data_url`)
/// or the local `mtmd` engine (`bytes`).
#[derive(Debug, Clone)]
pub struct ImageAttachment {
    pub mime: String,
    pub bytes: Vec<u8>,
    pub data_url: String,
}

impl ImageAttachment {
    /// Build an attachment from raw encoded image bytes and a detected MIME type.
    pub fn from_bytes(mime: impl Into<String>, bytes: Vec<u8>) -> Self {
        let mime = mime.into();
        let data_url = encode_data_url(&mime, &bytes);
        Self {
            mime,
            bytes,
            data_url,
        }
    }
}

/// Sniff common image formats from file magic bytes.
pub fn sniff_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(b"\xFF\xD8\xFF") {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.starts_with(b"BM") && bytes.len() >= 14 {
        Some("image/bmp")
    } else if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

/// True when `mime` is supported by llama.cpp's `stb_image` decoder.
pub fn supports_local_mtmd(mime: &str) -> bool {
    matches!(
        mime,
        "image/png" | "image/jpeg" | "image/jpg" | "image/gif" | "image/bmp"
    )
}

/// Encode raw bytes into a `data:<mime>;base64,...` URL.
pub fn encode_data_url(mime: &str, bytes: &[u8]) -> String {
    format!("data:{mime};base64,{}", B64.encode(bytes))
}

/// Decode a `data:image/...;base64,...` URL into `(mime, bytes)`.
pub fn decode_data_url(url: &str) -> Result<(String, Vec<u8>), String> {
    let rest = url
        .strip_prefix("data:")
        .ok_or_else(|| "not a data: URL".to_string())?;
    let (meta, payload) = rest
        .split_once(',')
        .ok_or_else(|| "malformed data: URL (missing ',')".to_string())?;
    let mut parts = meta.split(';');
    let mime = parts.next().unwrap_or("").trim().to_ascii_lowercase();
    let is_b64 = parts.any(|p| p.trim().eq_ignore_ascii_case("base64"));
    if !is_b64 {
        return Err("data: image URL must be base64-encoded".to_string());
    }
    if !mime.is_empty() && !mime.starts_with("image/") {
        return Err(format!("data: URL MIME '{mime}' is not an image"));
    }
    // Quick upper-bound check before allocating the decode buffer.
    let max_b64 = MAX_IMAGE_BYTES.div_ceil(3) * 4 + 16;
    if payload.len() > max_b64 {
        return Err(format!(
            "image exceeds {} MiB limit",
            MAX_IMAGE_BYTES / (1024 * 1024)
        ));
    }
    let clean: String = payload.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let bytes = B64
        .decode(clean)
        .map_err(|e| format!("invalid base64 image payload: {e}"))?;
    if bytes.is_empty() {
        return Err("empty image payload".to_string());
    }
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(format!(
            "image exceeds {} MiB limit",
            MAX_IMAGE_BYTES / (1024 * 1024)
        ));
    }
    let detected = sniff_image_mime(&bytes);
    let resolved_mime = if mime.is_empty() {
        detected
            .ok_or_else(|| "unrecognized image bytes in data: URL".to_string())?
            .to_string()
    } else {
        mime
    };
    Ok((resolved_mime, bytes))
}

/// Resolve an OpenAI `image_url` string (`data:` or `http(s)://`) to raw image bytes.
pub async fn resolve_image_url(
    http: &reqwest::Client,
    url: &str,
) -> Result<(String, Vec<u8>), String> {
    let url = url.trim();
    if url.starts_with("data:") {
        return decode_data_url(url);
    }
    if url.starts_with("http://") || url.starts_with("https://") {
        let resp = http
            .get(url)
            .timeout(IMAGE_FETCH_TIMEOUT)
            .send()
            .await
            .map_err(|e| format!("failed to fetch image URL: {e}"))?;
        let status = resp.status();
        if !status.is_success() {
            return Err(format!("image URL returned HTTP {status}"));
        }
        let ctype = resp
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|v| v.to_str().ok())
            .map(|s| s.split(';').next().unwrap_or("").trim().to_ascii_lowercase())
            .unwrap_or_default();
        if !ctype.is_empty() && !ctype.starts_with("image/") && ctype != "application/octet-stream" {
            return Err(format!("image URL returned non-image content-type '{ctype}'"));
        }
        let mut bytes = Vec::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| format!("failed reading image body: {e}"))?;
            bytes.extend_from_slice(&chunk);
            if bytes.len() > MAX_IMAGE_BYTES {
                return Err(format!(
                    "remote image exceeds {} MiB limit",
                    MAX_IMAGE_BYTES / (1024 * 1024)
                ));
            }
        }
        if bytes.is_empty() {
            return Err("remote image URL returned empty body".to_string());
        }
        let mime = sniff_image_mime(&bytes)
            .map(str::to_string)
            .or_else(|| ctype.starts_with("image/").then_some(ctype))
            .ok_or_else(|| "remote URL did not return a recognized image format".to_string())?;
        return Ok((mime, bytes));
    }
    Err("unsupported image_url (expected data:image/...;base64,... or http(s)://...)".to_string())
}

/// Convert an OpenAI [`ChatMessageReq`] into a [`ChatMessage`] for `ciel-core`,
/// resolving any `image_url` parts into raw bytes and inserting `<__media__>`
/// markers at each image position.
pub async fn to_local_message(
    http: &reqwest::Client,
    req: &ChatMessageReq,
) -> Result<ChatMessage, String> {
    let role = Role::parse(&req.role).ok_or_else(|| format!("invalid role: '{}'", req.role))?;
    match &req.content {
        MessageContent::Text(s) => Ok(ChatMessage::new(role, s.clone())),
        MessageContent::Parts(parts) => {
            let mut text = String::new();
            let mut images = Vec::new();
            for part in parts {
                match part {
                    ContentPart::Text { text: t } => {
                        if !text.is_empty() && !t.is_empty() && !text.ends_with('\n') {
                            text.push('\n');
                        }
                        text.push_str(t);
                    }
                    ContentPart::ImageUrl { image_url } => {
                        let (mime, bytes) = resolve_image_url(http, image_url.url()).await?;
                        if !supports_local_mtmd(&mime) {
                            return Err(format!(
                                "local vision engine does not support '{mime}' images (use png, jpg, gif, or bmp)"
                            ));
                        }
                        if !text.is_empty() && !text.ends_with('\n') {
                            text.push('\n');
                        }
                        text.push_str(MEDIA_MARKER);
                        images.push(bytes);
                    }
                }
            }
            Ok(ChatMessage::with_images(role, text, images))
        }
    }
}

/// True when a remote provider's HTTP error indicates the selected model
/// does not support vision / image inputs.
pub fn remote_rejects_vision(status: StatusCode, body: &str) -> bool {
    if !status.is_client_error() {
        return false;
    }
    let lower = body.to_ascii_lowercase();
    let mentions_media =
        lower.contains("image") || lower.contains("vision") || lower.contains("multimodal");
    let mentions_unsupported = lower.contains("not support")
        || lower.contains("unsupported")
        || lower.contains("does not support")
        || lower.contains("cannot process")
        || lower.contains("mmproj");
    mentions_media && mentions_unsupported
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sniff_and_roundtrip_data_url() {
        let png = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR";
        assert_eq!(sniff_image_mime(png), Some("image/png"));
        assert!(supports_local_mtmd("image/png"));
        assert!(!supports_local_mtmd("image/webp"));

        let url = encode_data_url("image/png", png);
        let (mime, decoded) = decode_data_url(&url).unwrap();
        assert_eq!(mime, "image/png");
        assert_eq!(decoded, png);
    }

    #[test]
    fn decode_data_url_rejects_non_image() {
        let url = format!("data:text/plain;base64,{}", B64.encode(b"hello"));
        assert!(decode_data_url(&url).is_err());
        assert!(decode_data_url("file:///etc/passwd").is_err());
    }

    #[test]
    fn sniff_recognizes_common_formats() {
        assert_eq!(sniff_image_mime(b"\xFF\xD8\xFF\xE0"), Some("image/jpeg"));
        assert_eq!(sniff_image_mime(b"GIF89a..."), Some("image/gif"));
        assert_eq!(sniff_image_mime(b"BM123456789012"), Some("image/bmp"));
        assert_eq!(sniff_image_mime(b"RIFF\x00\x00\x00\x00WEBP"), Some("image/webp"));
        assert_eq!(sniff_image_mime(b"plain text"), None);
    }

    #[test]
    fn detects_remote_vision_rejection() {
        assert!(remote_rejects_vision(
            StatusCode::BAD_REQUEST,
            r#"{"error":{"message":"This model does not support image inputs"}}"#
        ));
        assert!(!remote_rejects_vision(
            StatusCode::INTERNAL_SERVER_ERROR,
            "image not supported"
        ));
        assert!(!remote_rejects_vision(
            StatusCode::BAD_REQUEST,
            "invalid temperature"
        ));
    }
}
