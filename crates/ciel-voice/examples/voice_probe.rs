//! Headless /voice client probe: streams a 16 kHz mono f32-LE wav as mic
//! audio, prints every text event and measures the binary frames the server
//! sends back. Usage: cargo run -p ciel-voice --example voice_probe -- <wav> <url>

use std::time::{Duration, Instant};

use futures_util::{SinkExt, StreamExt};
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::Message;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let wav = std::env::args()
        .nth(1)
        .expect("usage: voice_probe <wav-16k> [url]");
    let url = std::env::args()
        .nth(2)
        .unwrap_or_else(|| "ws://127.0.0.1:8080/voice".into());

    // Read wav -> f32 samples (assume 16-bit PCM mono 16 kHz, as written by
    // the test helper).
    let bytes = std::fs::read(&wav)?;
    // skip a 44-byte canonical wav header if present
    let pcm_start = if bytes.starts_with(b"RIFF") { 44 } else { 0 };
    let mut samples: Vec<f32> = bytes[pcm_start..]
        .chunks_exact(2)
        .map(|c| i16::from_le_bytes([c[0], c[1]]) as f32 / 32768.0)
        .collect();
    println!(
        "[probe] wav: {} samples ({:.2}s)",
        samples.len(),
        samples.len() as f64 / 16000.0
    );

    let (ws, _) = connect_async(&url).await?;
    let (mut sink, mut stream) = ws.split();
    println!("[probe] connected {url}");

    // Uplink: 100 ms chunks.
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<Message>();
    tokio::spawn(async move {
        let mut up = samples.chunks(1600);
        let mut sent = 0u64;
        while let Some(chunk) = up.next() {
            let payload: Vec<u8> = chunk.iter().flat_map(|s| s.to_le_bytes()).collect();
            if tx.send(Message::Binary(payload.into())).is_err() {
                eprintln!("[probe] uplink send failed at chunk {sent}");
                break;
            }
            sent += 1;
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        println!("[probe] uplink done: {sent} chunks sent");
        // Trailing silence so VAD finalizes.
        let silence = vec![0u8; 8000 * (16000 / 20) * 4 / 16];
        for _ in 0..3 {
            if tx.send(Message::Binary(silence.clone().into())).is_err() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    });

    // Optional WAV dump of the server's TTS audio: CIEL_PROBE_OUT=out.wav
    let out_path = std::env::var("CIEL_PROBE_OUT").ok();
    let mut recorded: Vec<f32> = Vec::new();

    let mut audio_frames = 0u64;
    let mut audio_samples = 0u64;
    let mut energy = 0f64;
    let mut peak = 0f32;
    let mut rate = 0u64;
    let mut saw_audio_end = false;
    let start = Instant::now();
    while start.elapsed() < Duration::from_secs(90) {
        let msg = tokio::select! {
            m = stream.next() => match m { Some(m) => m?, None => break },
            m = rx.recv() => match m {
                // Uplink frames from the sender task -> write them to the socket.
                Some(m) => {
                    if sink.send(m).await.is_err() {
                        break;
                    }
                    continue;
                }
                None => continue,
            },
        };
        match msg {
            Message::Text(t) => {
                println!("[probe] event: {t}");
                if t.contains("audio_end") {
                    saw_audio_end = true;
                    break;
                }
            }
            Message::Binary(b) => {
                audio_frames += 1;
                let chunk: Vec<f32> = b
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                recorded.extend_from_slice(&chunk);
                audio_samples += chunk.len() as u64;
                energy += chunk.iter().map(|s| (s * s) as f64).sum::<f64>();
                peak = peak.max(chunk.iter().fold(0f32, |m, s| m.max(s.abs())));
            }
            _ => {}
        }
    }

    if rate == 0 {
        rate = 22050;
    }
    let rms = if audio_samples > 0 {
        (energy / audio_samples as f64).sqrt()
    } else {
        0.0
    };
    println!(
        "[probe] RESULT audio_end={} frames={} samples={} @{}Hz dur={:.2}s rms_dB={:.1} peak={:.3}",
        saw_audio_end,
        audio_frames,
        audio_samples,
        rate,
        audio_samples as f64 / rate as f64,
        20.0 * (rms + 1e-12).log10(),
        peak
    );

    if let Some(path) = out_path.filter(|_| !recorded.is_empty()) {
        write_wav(&path, rate as u32, &recorded)?;
        println!("[probe] wrote {} samples -> {path}", recorded.len());
    }
    Ok(())
}

/// Minimal canonical 16-bit PCM mono WAV writer.
fn write_wav(path: &str, rate: u32, samples: &[f32]) -> anyhow::Result<()> {
    use std::io::Write;
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    let data_bytes = (samples.len() * 2) as u32;
    f.write_all(b"RIFF")?;
    f.write_all(&(36 + data_bytes).to_le_bytes())?;
    f.write_all(b"WAVE")?;
    f.write_all(b"fmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&rate.to_le_bytes())?;
    f.write_all(&(rate * 2).to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?;
    f.write_all(&16u16.to_le_bytes())?;
    f.write_all(b"data")?;
    f.write_all(&data_bytes.to_le_bytes())?;
    for s in samples {
        let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}
