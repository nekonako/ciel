//! ciel-voice CLI.
//!
//! Subcommands:
//!   run       full daemon (mic + speaker + WebSocket control)
//!   say       text-to-speech (play or write wav)
//!   listen    one-shot transcript printing (no TTS/LLM)
//!   selftest  headless pipeline test: TTS -> wav -> VAD -> ASR
//!   status    query a running daemon

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use clap::{Parser, Subcommand};
use futures_util::{SinkExt, StreamExt};

use ciel_voice::audio::{Mic, PlaybackQueue, Resampler, Speaker};
use ciel_voice::config::{ModelPaths, VoiceConfig};
use ciel_voice::engine::VoiceEngine;
use ciel_voice::events::Command;
use ciel_voice::server::ServerBrain;
use ciel_voice::stt::Asr;
use ciel_voice::text;
use ciel_voice::tts::Tts;

#[derive(Parser)]
#[command(
    name = "ciel-voice",
    version,
    about = "Local voice pipeline: mic -> VAD -> wake word -> STT -> LLM -> TTS -> speaker"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run the full pipeline as a daemon (mic + speaker + WebSocket control).
    Run(RunArgs),
    /// Synthesize text to speech: play it or write a wav file.
    Say(SayArgs),
    /// One-shot listen: print transcripts (and wake-word hits) until stopped.
    Listen(ListenArgs),
    /// Headless pipeline test: TTS -> wav -> VAD -> ASR (no mic/speaker needed).
    Selftest(SelftestArgs),
    /// Query a running daemon over its WebSocket.
    Status(StatusArgs),
}

#[derive(clap::Args)]
struct RunArgs {
    /// Directory containing vad/, asr/, tts/ model folders.
    #[arg(long, default_value = "models/voice")]
    models_dir: PathBuf,
    /// URL of the running ciel-server that provides the LLM brain
    /// (e.g. http://127.0.0.1:8080). Without it the daemon runs in
    /// transcripts-only mode.
    #[arg(long)]
    server_url: Option<String>,
    /// Conversation session id shared with the CLI and the avatar page.
    #[arg(long, default_value = "ciel")]
    session: String,
    /// WebSocket control port.
    #[arg(long, default_value_t = 8765)]
    ws_port: u16,
    /// Microphone device name substring (default: system default).
    #[arg(long)]
    device: Option<String>,
    /// Speaker device name substring (default: system default).
    #[arg(long)]
    speaker_device: Option<String>,
    /// System prompt for spoken answers.
    #[arg(long)]
    system_prompt: Option<String>,
    /// Forward synthesized speech + emotion tags to a running ciel-avatar page
    /// via its parameter relay. Bare flag defaults to ws://127.0.0.1:8790/.
    #[arg(long, num_args = 0..=1, default_missing_value = "ws://127.0.0.1:8790/")]
    avatar: Option<String>,
}

#[derive(clap::Args)]
struct SayArgs {
    /// Text to synthesize.
    text: String,
    #[arg(long, default_value = "models/voice")]
    models_dir: PathBuf,
    /// Write a wav file instead of playing.
    #[arg(long)]
    out: Option<PathBuf>,
    /// Speaker device name substring.
    #[arg(long)]
    speaker_device: Option<String>,
    #[arg(long, default_value_t = 0)]
    sid: i32,
    #[arg(long, default_value_t = 1.05)]
    speed: f32,
    /// Also send the synthesized wav to a ciel-avatar parameter relay
    /// (bare flag defaults to ws://127.0.0.1:8790/).
    #[arg(long, num_args = 0..=1, default_missing_value = "ws://127.0.0.1:8790/")]
    avatar: Option<String>,
    /// Force an avatar expression for this utterance (only used with --avatar).
    #[arg(long)]
    expression: Option<String>,
}

#[derive(clap::Args)]
struct ListenArgs {
    #[arg(long, default_value = "models/voice")]
    models_dir: PathBuf,
    #[arg(long)]
    device: Option<String>,
    /// Stop after N seconds (0 = until Ctrl-C).
    #[arg(long, default_value_t = 0)]
    duration: u64,
}

#[derive(clap::Args)]
struct SelftestArgs {
    #[arg(long, default_value = "models/voice")]
    models_dir: PathBuf,
    /// Text synthesized in step 1 (contains the wake words).
    #[arg(long, default_value = "ciel ciel this is a voice test")]
    text: String,
    #[arg(long, default_value = "/tmp/ciel-voice-selftest.wav")]
    wav: PathBuf,
    /// Also run the full loop against a running ciel-server:
    /// question -> LLM answer -> TTS -> second wav. Bare flag defaults to
    /// http://127.0.0.1:8080.
    #[arg(long, num_args = 0..=1, default_missing_value = "http://127.0.0.1:8080")]
    server: Option<String>,
    /// Session id for the LLM loop (same session as voice/CLI/page).
    #[arg(long, default_value = "ciel")]
    session: String,
}

#[derive(clap::Args)]
struct StatusArgs {
    #[arg(long, default_value_t = 8765)]
    ws_port: u16,
}

fn base_config(models_dir: &Path) -> VoiceConfig {
    VoiceConfig {
        models: ModelPaths::standard(models_dir),
        ..Default::default()
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,ciel_voice=debug".into()),
        )
        .init();

    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Run(args) => run(args).await?,
        Cmd::Say(args) => say(args)?,
        Cmd::Listen(args) => listen(args)?,
        Cmd::Selftest(args) => selftest(args)?,
        Cmd::Status(args) => status(args).await?,
    }
    Ok(())
}

// ---------- run ----------

async fn run(args: RunArgs) -> anyhow::Result<()> {
    let mut cfg = base_config(&args.models_dir);
    cfg.mic_device = args.device;
    cfg.speaker_device = args.speaker_device;
    if let Some(p) = args.system_prompt {
        cfg.system_prompt = p;
    }
    cfg.avatar_relay = args.avatar;

    let brain = match &args.server_url {
        Some(url) => {
            let b = ServerBrain::new(url, &args.session)?;
            match b.health().await {
                Ok(Some(model)) => {
                    println!("[ciel-voice] LLM server ready: {model} @ {url}")
                }
                Ok(None) => {
                    println!("[ciel-voice] LLM server at {url} has NO model loaded — spoken answers will fail until one is loaded")
                }
                Err(e) => {
                    println!("[ciel-voice] WARNING: LLM server at {url} unreachable ({e}) — running transcripts-only")
                }
            }
            Some(b)
        }
        None => {
            println!("[ciel-voice] running WITHOUT LLM (transcripts only; pass --server-url to enable answers)");
            None
        }
    };

    let mut voice = VoiceEngine::spawn(cfg, brain)?;
    let handle = voice.handle().clone();
    let daemon = tokio::spawn(ciel_voice::daemon::serve(args.ws_port, handle));
    println!(
        "[ciel-voice] ready — say the wake word, or control via ws://127.0.0.1:{}",
        args.ws_port
    );
    println!(
        "[ciel-voice] CLI: ciel-voice status --ws-port {}",
        args.ws_port
    );

    tokio::signal::ctrl_c().await.ok();
    daemon.abort();
    voice.shutdown();
    println!("[ciel-voice] stopped");
    Ok(())
}

// ---------- say ----------

fn say(args: SayArgs) -> anyhow::Result<()> {
    let cfg = base_config(&args.models_dir);
    let tts = Tts::new(&cfg.models.tts_dir, 2)?;
    let (samples, rate) = tts.synthesize(&args.text, args.sid, args.speed)?;
    // Optional: forward the synthesized wav to the avatar relay and wait for
    // delivery before exiting (headless-friendly avatar demo path).
    if let Some(relay) = &args.avatar {
        let bridge = ciel_voice::avatar::spawn(relay.clone());
        let tx = bridge.sender();
        let expression = args.expression.as_deref().and_then(|e| {
            let e = e.trim().to_ascii_lowercase();
            if text::EMOTIONS.contains(&e.as_str()) {
                Some(e)
            } else {
                eprintln!("[ciel-voice] unknown expression '{e}', ignoring");
                None
            }
        });
        let _ = tx.send(ciel_voice::avatar::Outbox::Speech(
            ciel_voice::avatar::AvatarJob {
                samples: samples.clone(),
                rate,
                expression,
                // One-shot `say`: the avatar is speaking while the wav plays.
                activity: Some("speaking".into()),
            },
        ));
        drop(tx);
        bridge.finish();
        eprintln!("[ciel-voice] sent wav to avatar relay {relay}");
    }
    if let Some(out) = &args.out {
        if !sherpa_onnx::write(&out.to_string_lossy(), &samples, rate) {
            anyhow::bail!("failed to write {}", out.display());
        }
        println!(
            "wrote {} ({} samples @ {} Hz)",
            out.display(),
            samples.len(),
            rate
        );
    } else {
        let queue = PlaybackQueue::new();
        let _speaker = Speaker::start(
            args.speaker_device.as_deref(),
            rate as u32,
            Arc::clone(&queue),
        )?;
        queue.push(&samples);
        while !queue.is_empty() {
            std::thread::sleep(Duration::from_millis(100));
        }
        std::thread::sleep(Duration::from_millis(300)); // let the tail drain
    }
    Ok(())
}

// ---------- listen ----------

fn listen(args: ListenArgs) -> anyhow::Result<()> {
    let cfg = base_config(&args.models_dir);
    let vad = ciel_voice::engine::make_vad(&cfg)?;
    let asr = Asr::new(&cfg.models.asr_dir, cfg.asr_language.as_deref(), 2)?;
    let (mic_tx, mic_rx) = std::sync::mpsc::channel::<Vec<f32>>();
    let mic = Mic::start(args.device.as_deref(), cfg.target_sample_rate, mic_tx)?;

    let deadline = if args.duration > 0 {
        Some(Instant::now() + Duration::from_secs(args.duration))
    } else {
        None
    };
    let mut window: Vec<f32> = Vec::new();
    println!("[ciel-voice] listening... (Ctrl-C to stop)");

    loop {
        if deadline.map(|d| Instant::now() > d).unwrap_or(false) {
            break;
        }
        match mic_rx.recv_timeout(Duration::from_millis(200)) {
            Ok(chunk) => {
                window.extend_from_slice(&chunk);
                while window.len() >= 512 {
                    let win: Vec<f32> = window.drain(..512).collect();
                    vad.accept_waveform(&win);
                    while let Some(seg) = vad.front() {
                        let speech = seg.samples().to_vec();
                        vad.pop();
                        let t = asr.transcribe(&speech);
                        if t.is_empty() {
                            continue;
                        }
                        let (remainder, matched) = text::strip_wake_words(&t, &cfg.wake_words);
                        if matched {
                            println!("> {t}   [WAKE -> \"{remainder}\"]");
                        } else {
                            println!("> {t}");
                        }
                    }
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    drop(mic);
    Ok(())
}

// ---------- selftest ----------

fn selftest(args: SelftestArgs) -> anyhow::Result<()> {
    let cfg = base_config(&args.models_dir);
    println!("== ciel-voice selftest ==");

    // 1. TTS: text -> wav
    let tts = Tts::new(&cfg.models.tts_dir, 2)?;
    println!(
        "[tts] lang={:?} rate={}Hz speakers={}",
        tts.lang(),
        tts.sample_rate(),
        tts.num_speakers()
    );
    let t0 = Instant::now();
    let (samples, rate) = tts.synthesize(&args.text, cfg.tts_sid, cfg.tts_speed)?;
    if !sherpa_onnx::write(&args.wav.to_string_lossy(), &samples, rate) {
        anyhow::bail!("failed to write {}", args.wav.display());
    }
    println!(
        "[tts] {} samples in {:?} -> {}",
        samples.len(),
        t0.elapsed(),
        args.wav.display()
    );

    // 2. read back + resample to 16 kHz
    let wave = sherpa_onnx::Wave::read(&args.wav.to_string_lossy())
        .ok_or_else(|| anyhow::anyhow!("failed to read wav back"))?;
    let mut mono = wave.samples().to_vec();
    if wave.sample_rate() != cfg.target_sample_rate as i32 {
        let mut resampler = Resampler::new(wave.sample_rate() as u32, cfg.target_sample_rate);
        let mut out = Vec::new();
        resampler.push(&mono, &mut out);
        mono = out;
    }

    // 3. VAD: find the speech segment
    let vad = ciel_voice::engine::make_vad(&cfg)?;
    let mut speech = Vec::new();
    for chunk in mono.chunks(512) {
        vad.accept_waveform(chunk);
        while let Some(seg) = vad.front() {
            speech.extend_from_slice(seg.samples());
            vad.pop();
        }
    }
    vad.flush();
    while let Some(seg) = vad.front() {
        speech.extend_from_slice(seg.samples());
        vad.pop();
    }
    println!(
        "[vad] detected {:.2}s of speech ({} samples)",
        speech.len() as f32 / cfg.target_sample_rate as f32,
        speech.len()
    );
    anyhow::ensure!(
        !speech.is_empty(),
        "VAD detected no speech — is the wav silent?"
    );

    // 4. ASR: speech -> text
    let asr = Asr::new(&cfg.models.asr_dir, cfg.asr_language.as_deref(), 2)?;
    let t0 = Instant::now();
    let transcript = asr.transcribe(&speech);
    println!("[asr] {:?} in {:?}", transcript, t0.elapsed());
    anyhow::ensure!(!transcript.is_empty(), "ASR produced no text");

    // 5. wake word
    let (remainder, matched) = text::strip_wake_words(&transcript, &cfg.wake_words);
    println!("[wake] matched={matched} remainder={remainder:?}");

    // 6. optional full loop against a running ciel-server (question -> answer
    //    -> TTS -> second wav)
    if let Some(url) = &args.server {
        let rt = tokio::runtime::Builder::new_current_thread().build()?;
        let brain = ServerBrain::new(url, &args.session)?;
        match rt.block_on(brain.health()) {
            Ok(Some(model)) => println!("[server] model: {model}"),
            Ok(None) => anyhow::bail!("{url} has no model loaded"),
            Err(e) => anyhow::bail!("{url} unreachable: {e}"),
        }

        let question = if matched && !remainder.is_empty() {
            remainder
        } else {
            transcript.clone()
        };
        let answer = rt.block_on(brain.ask(
            &cfg.system_prompt,
            &question,
            cfg.max_answer_tokens,
        ))?;
        println!("[server] answer: {answer:?}");

        let (samples2, rate2) = tts.synthesize(answer.trim(), cfg.tts_sid, cfg.tts_speed)?;
        let wav2 = args.wav.with_file_name("ciel-voice-selftest-answer.wav");
        if sherpa_onnx::write(&wav2.to_string_lossy(), &samples2, rate2) {
            println!("[tts] answer audio -> {}", wav2.display());
        }
    }

    println!("== selftest PASSED ==");
    Ok(())
}

// ---------- status ----------

async fn status(args: StatusArgs) -> anyhow::Result<()> {
    let url = format!("ws://127.0.0.1:{}/", args.ws_port);
    let (mut ws, _) = tokio_tungstenite::connect_async(&url).await?;
    ws.send(tokio_tungstenite::tungstenite::Message::text(
        serde_json::to_string(&Command::Status).unwrap(),
    ))
    .await?;

    let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
    while tokio::time::Instant::now() < deadline {
        match tokio::time::timeout(Duration::from_millis(500), ws.next()).await {
            Ok(Some(Ok(tokio_tungstenite::tungstenite::Message::Text(t)))) => println!("{t}"),
            Ok(Some(Ok(tokio_tungstenite::tungstenite::Message::Close(_)))) | Ok(None) => break,
            Ok(Some(Err(_))) => break,
            _ => {}
        }
    }
    Ok(())
}
