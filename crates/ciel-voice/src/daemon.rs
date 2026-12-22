//! WebSocket daemon: exposes the pipeline to UIs and CLIs.
//!
//! Protocol (JSON over `ws://127.0.0.1:<port>`):
//!   server -> client: [`VoiceEvent`] (state / transcript / assistant / error)
//!   client -> server: [`Command`]   (`{"cmd":"status"|"pause"|"resume"|"say"|"quit"}`)

use futures_util::{SinkExt, StreamExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_tungstenite::{accept_async, tungstenite::Message};

use crate::engine::VoiceHandle;
use crate::events::Command;

pub async fn serve(port: u16, handle: VoiceHandle) -> anyhow::Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", port)).await?;
    tracing::info!("ciel-voice daemon listening on ws://127.0.0.1:{port}");
    loop {
        let (stream, peer) = listener.accept().await?;
        let handle = handle.clone();
        tokio::spawn(async move {
            if let Err(e) = client_stream(stream, handle).await {
                tracing::debug!("client {peer}: {e}");
            }
        });
    }
}

async fn client_stream(stream: TcpStream, handle: VoiceHandle) -> anyhow::Result<()> {
    let ws = accept_async(stream).await?;
    let (mut sink, mut source) = ws.split();
    let mut events = handle.subscribe();
    loop {
        tokio::select! {
            msg = source.next() => {
                match msg {
                    Some(Ok(Message::Text(t))) => {
                        match serde_json::from_str::<Command>(&t) {
                            Ok(cmd) => {
                                let quit = matches!(cmd, Command::Quit);
                                if handle.send(cmd).is_err() {
                                    break;
                                }
                                if quit {
                                    break;
                                }
                            }
                            Err(e) => {
                                let err = serde_json::json!({
                                    "type": "error",
                                    "message": format!("bad command: {e}"),
                                });
                                let _ = sink.send(Message::text(err.to_string())).await;
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) | None => break,
                    Some(Err(_)) => break,
                    _ => {} // ping/pong/binary ignored
                }
            }
            ev = events.recv() => {
                match ev {
                    Ok(ev) => {
                        if let Ok(json) = serde_json::to_string(&ev) {
                            if sink.send(Message::text(json)).await.is_err() {
                                break;
                            }
                        }
                    }
                    Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => {}
                    Err(tokio::sync::broadcast::error::RecvError::Closed) => break,
                }
            }
        }
    }
    Ok(())
}
