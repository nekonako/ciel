//! Smoke test: load a local TTS model dir and synthesize a sentence to WAV.
//! Usage: cargo run -p ciel-voice --example tts_smoke -- <tts_dir> <out.wav>
use std::path::Path;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let dir = args.get(1).map(|s| s.as_str()).unwrap_or("models/voice/tts/kokoro");
    let out = args.get(2).map(|s| s.as_str()).unwrap_or("/tmp/tts_smoke.wav");
    let tts = ciel_voice::tts::Tts::new(Path::new(dir), 2)?;
    println!("loaded ok: rate={} speakers={} lang={}", tts.sample_rate(), tts.num_speakers(), tts.lang());
    let (samples, rate) = tts.synthesize("Hello! This is a voice smoke test.", 0, 1.05)?;
    let rms = (samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32).sqrt();
    println!("synthesized {} samples @ {} Hz, peak={:.3}, rms={:.4}", samples.len(), rate,
        samples.iter().cloned().fold(0.0f32, f32::max), rms);
    // Minimal 16-bit PCM WAV writer.
    let data: Vec<u8> = samples.iter().flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0) as i16).to_le_bytes()).collect();
    let mut f = std::fs::File::create(out)?;
    use std::io::Write;
    let hz = rate as u32;
    let byte_rate = hz * 2;
    let chunks: &[u8] = &[];
    let _ = chunks;
    write!(f, "RIFF")?;
    let _ = (36 + data.len() as u32).to_le_bytes();
    f.write_all(&(36 + data.len() as u32).to_le_bytes())?;
    f.write_all(b"WAVEfmt ")?;
    f.write_all(&16u32.to_le_bytes())?;
    f.write_all(&1u16.to_le_bytes())?; // PCM
    f.write_all(&1u16.to_le_bytes())?; // mono
    f.write_all(&hz.to_le_bytes())?;
    f.write_all(&byte_rate.to_le_bytes())?;
    f.write_all(&2u16.to_le_bytes())?; // block align
    f.write_all(&16u16.to_le_bytes())?; // bits
    f.write_all(b"data")?;
    f.write_all(&(data.len() as u32).to_le_bytes())?;
    f.write_all(&data)?;
    println!("wrote {out}");
    Ok(())
}
