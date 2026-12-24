//! Fire-and-forget transcript events for the avatar relay.
//!
//! The avatar page (packages/ciel-avatar) renders every conversation turn —
//! spoken ones forwarded by the voice daemon and typed ones from this CLI —
//! so the face shows the whole conversation. Each turn is a tiny transient
//! WebSocket message to the :8790 relay. Emitting is best-effort: it must
//! never break or stall a chat (relay down = silently skipped).

use std::time::Duration;

use futures_util::SinkExt;
use serde_json::{json, Value};
use tokio_tungstenite::tungstenite::Message;

/// Relay used when `CIEL_RELAY` is unset.
const DEFAULT_URL: &str = "ws://127.0.0.1:8790/";
/// Hard cap per emit: a localhost connect-refused is instant, this only
/// covers a hung relay so the chat never stalls on decoration.
const TIMEOUT: Duration = Duration::from_millis(700);

/// Relay URL from `CIEL_RELAY`; empty or "off" disables emitting entirely.
pub fn relay_url() -> Option<String> {
    match std::env::var("CIEL_RELAY") {
        Ok(v) if v.trim().is_empty() || v.eq_ignore_ascii_case("off") => None,
        Ok(v) => Some(v),
        Err(_) => Some(DEFAULT_URL.to_string()),
    }
}

/// Publish one conversation turn (`role` is `"user"` or `"assistant"`).
pub async fn emit_turn(role: &str, text: &str) {
    let Some(url) = relay_url() else { return };
    let event = json!({
        "event": { "channel": "cli", "role": role, "text": text },
    });
    let _ = tokio::time::timeout(TIMEOUT, send(&url, event)).await;
}

/// One transient connection per turn: connect, send, hang up.
async fn send(url: &str, event: Value) -> anyhow::Result<()> {
    let (mut ws, _) = tokio_tungstenite::connect_async(url).await?;
    ws.send(Message::text(event.to_string())).await?;
    ws.close(None).await.ok();
    Ok(())
}
