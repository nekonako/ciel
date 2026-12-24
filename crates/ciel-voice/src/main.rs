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
    /// Check a (possibly split) setup: voice assets, mic/speaker devices and
    /// a real chat round-trip against a running ciel-server.
    Doctor(DoctorArgs),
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
    /// Backend mode: no local speaker — the avatar page (fed by --avatar)
    /// becomes the audible output. Requires --avatar.
    #[arg(long = "no-speaker")]
    no_speaker: bool,
    /// System prompt for spoken answers.
    #[arg(long)]
    system_prompt: Option<String>,
    /// Forward synthesized speech + emotion tags to a running ciel-avatar page
    /// via its parameter relay. Bare flag defaults to ws://127.0.0.1:8790/.
    #[arg(long, num_args = 0..=1, default_missing_value = "ws://127.0.0.1:8790/")]
    avatar: Option<String>,
    /// Wake word(s), repeatable. Overrides the defaults ("ciel"). Matching is
    /// forgiving: case/punctuation/accents are ignored and one-edit ASR
    /// misspellings count ("Tiel", "si él" both match "ciel"). For odd
    /// spellings further away, run `ciel-voice listen` to see what is heard
    /// and add that spelling here (e.g. --wake-word seal --wake-word cell).
    #[arg(long = "wake-word", value_name = "WORD")]
    wake_word: Vec<String>,
    /// Force the ASR language (e.g. en, id, ja) instead of auto-detect.
    /// Pinning the language you actually speak suppresses cross-language
    /// hallucinations (Spanish/Cyrillic transcripts for English speech).
    #[arg(long, value_name = "LANG")]
    language: Option<String>,
    /// Digital mic pre-amplification (1.0 = unchanged). If transcripts are
    /// noise tags ("[Buzzing", "[Music") or nonsense, the input level is
    /// likely too low — try 4-10. Check `heard utterance` rms_db in the log:
    /// speech should sit above ~-40 dB.
    #[arg(long, default_value_t = 1.0, value_name = "X")]
    mic_gain: f32,
    /// Minimum KWS wake-word score (0-1). The streaming keyword-spotting
    /// model is far more reliable than scanning whisper transcripts, but on
    /// noisy mics a higher threshold (0.15-0.25) reduces false wake-ups;
    /// lower it (0.01) if a quiet mic never wakes. Default 0.05.
    #[arg(long, value_name = "F")]
    kws_threshold: Option<f32>,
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
    /// Wake word(s), repeatable (see `run --wake-word`).
    #[arg(long = "wake-word", value_name = "WORD")]
    wake_word: Vec<String>,
    /// Force the ASR language (see `run --language`).
    #[arg(long, value_name = "LANG")]
    language: Option<String>,
    /// Digital mic pre-amplification (see `run --mic-gain`).
    #[arg(long, default_value_t = 1.0, value_name = "X")]
    mic_gain: f32,
    /// Minimum KWS wake-word score (see `run --kws-threshold`).
    #[arg(long, value_name = "F")]
    kws_threshold: Option<f32>,
}

#[derive(clap::Args)]
struct DoctorArgs {
    #[arg(long, default_value = "models/voice")]
    models_dir: PathBuf,
    /// ciel-server to check (health + one real chat round-trip). Omit to
    /// check only the local voice side.
    #[arg(long)]
    server_url: Option<String>,
    /// Session id for the round-trip question.
    #[arg(long, default_value = "ciel")]
    session: String,
}

#[derive(clap::Args)]
struct SelftestArgs {
    #[arg(long, default_value = "models/voice")]
    models_dir: PathBuf,
    /// Wake word(s) to test, repeatable (same as `run --wake-word`).
    #[arg(long = "wake-word", value_name = "WORD")]
    wake_word: Vec<String>,
    /// Minimum KWS wake score (same as `run --kws-threshold`). Lower it to
    /// see whether a miss is borderline (score just under the default 0.25).
    #[arg(long, value_name = "F")]
    kws_threshold: Option<f32>,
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
        Cmd::Doctor(args) => doctor(args).await?,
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
    cfg.speaker = !args.no_speaker;
    cfg.avatar_relay = args.avatar;
    // Guard AFTER the assignment: base_config() leaves avatar_relay empty,
    // so checking before the assignment always tripped the bail.
    if !cfg.speaker && cfg.avatar_relay.is_none() {
        anyhow::bail!("backend mode (--no-speaker) needs --avatar <relay-url>: the page would have nothing to play");
    }
    if let Some(p) = args.system_prompt {
        cfg.system_prompt = p;
    }
    if !args.wake_word.is_empty() {
        cfg.wake_words = args.wake_word;
    }
    if let Some(l) = args.language {
        cfg.asr_language = Some(l);
    }
    if let Some(t) = args.kws_threshold {
        cfg.kws_threshold = t;
    }
    cfg.mic_gain = args.mic_gain;
    println!("[ciel-voice] wake words: {:?}", cfg.wake_words);
    println!(
        "[ciel-voice] asr: {} (language: {}, mic gain: x{})",
        cfg.models.asr_dir.display(),
        cfg.asr_language.as_deref().unwrap_or("auto"),
        cfg.mic_gain
    );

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
        // `say` always plays locally, so the page stays a silent analyser.
        let bridge = ciel_voice::avatar::spawn(relay.clone(), true);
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
    let mut cfg = base_config(&args.models_dir);
    if !args.wake_word.is_empty() {
        cfg.wake_words = args.wake_word;
    }
    if let Some(l) = args.language {
        cfg.asr_language = Some(l);
    }
    if let Some(t) = args.kws_threshold {
        cfg.kws_threshold = t;
    }
    cfg.mic_gain = args.mic_gain;
    println!("[ciel-voice] wake words: {:?}", cfg.wake_words);
    println!(
        "[ciel-voice] asr: {} (language: {}, mic gain: x{})",
        cfg.models.asr_dir.display(),
        cfg.asr_language.as_deref().unwrap_or("auto"),
        cfg.mic_gain
    );
    let vad = ciel_voice::engine::make_vad(&cfg)?;
    let asr = Asr::new(&cfg.models.asr_dir, cfg.asr_language.as_deref(), 2)?;
    // Streaming wake-word detector (optional; falls back to the whisper scan).
    let mut kws = match ciel_voice::kws::KwsWake::load(
        &cfg.models.kws_dir(),
        &cfg.wake_words,
        cfg.kws_threshold,
    ) {
        Ok(Some(k)) => {
            println!("[ciel-voice] kws: loaded (threshold {})", cfg.kws_threshold);
            Some(k)
        }
        Ok(None) => {
            println!("[ciel-voice] kws: not installed (make voice-models) — using whisper wake scan");
            None
        }
        Err(e) => {
            println!("[ciel-voice] kws: load failed ({e}) — using whisper wake scan");
            None
        }
    };
    let mut kws_stream = kws.as_ref().map(|k| k.stream());
    let (mic_tx, mic_rx) = std::sync::mpsc::channel::<Vec<f32>>();
    let mic = Mic::start(args.device.as_deref(), cfg.target_sample_rate, mic_tx, cfg.mic_gain)?;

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
                    // Streaming KWS: report wake hits as soon as they happen.
                    if let (Some(k), Some(s)) = (&mut kws, kws_stream.as_mut()) {
                        s.accept_waveform(cfg.target_sample_rate as i32, &win);
                        k.decode_ready(s);
                        if let Some(res) = k.poll(s) {
                            println!(">>> [KWS WAKE] {}  ({})", res.keyword, res.json);
                        }
                    }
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

// ---------- doctor ----------

/// One-stop check for split setups (voice/avatar on one machine, server on
/// another): voice assets exist, audio devices are visible, and — when a
/// server URL is given — the tunnel actually delivers a chat answer.
async fn doctor(args: DoctorArgs) -> anyhow::Result<()> {
    use cpal::traits::{DeviceTrait, HostTrait};
    use std::path::Path;

    let mut problems = 0;
    let cfg = base_config(&args.models_dir);
    println!("== ciel-voice doctor ==");

    // 1. voice assets
    fn ok(what: &str, p: &Path, problems: &mut usize) {
        if p.is_file() {
            println!("[models] {what}: ok");
        } else {
            *problems += 1;
            println!("[models] {what}: MISSING ({}) — run: make voice-models", p.display());
        }
    }
    let m = &cfg.models;
    println!("[models] asr model dir: {}", m.asr_dir.display());
    println!(
        "[models] asr language: {} (override with --language on run/listen)",
        cfg.asr_language.as_deref().unwrap_or("auto-detect")
    );
    ok("vad/silero_vad.onnx", &m.vad, &mut problems);
    let pick = |names: &[&str]| {
        names
            .iter()
            .map(|n| m.asr_dir.join(n))
            .find(|p| p.is_file())
            .unwrap_or_else(|| m.asr_dir.join(names[0]))
    };
    ok("asr encoder", &pick(&["encoder-int8.onnx", "encoder.onnx"]), &mut problems);
    ok("asr decoder", &pick(&["decoder-int8.onnx", "decoder.onnx"]), &mut problems);
    ok("asr tokens.txt", &m.asr_dir.join("tokens.txt"), &mut problems);
    // Tts::new prefers model.onnx but falls back to any .onnx in the dir
    // (e.g. a raw vits-ljs.onnx drop), so doctor must accept the same set.
    let model_onnx = m.tts_dir.join("model.onnx");
    if model_onnx.is_file() {
        ok("tts model", &model_onnx, &mut problems);
    } else {
        let any_onnx = std::fs::read_dir(&m.tts_dir)
            .ok()
            .and_then(|rd| {
                rd.filter_map(Result::ok)
                    .map(|e| e.path())
                    .find(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("onnx")))
            });
        match any_onnx {
            Some(p) => println!("[models] tts model: ok ({})", p.display()),
            None => {
                problems += 1;
                println!("[models] tts model: no .onnx found in {}", m.tts_dir.display());
            }
        }
    }
    ok("tts tokens.txt", &m.tts_dir.join("tokens.txt"), &mut problems);

    // 2. wake words currently in effect
    println!("[wake] active wake words: {:?} (override with --wake-word on run/listen)", cfg.wake_words);
    let kws_dir = m.kws_dir();
    match ciel_voice::kws::KwsWake::load(&kws_dir, &cfg.wake_words, cfg.kws_threshold) {
        Ok(Some(_)) => println!("[kws] streaming wake-word detector: ok ({})", kws_dir.display()),
        Ok(None) => println!(
            "[kws] streaming wake-word detector: NOT INSTALLED — wake matching falls back to whisper transcripts (run: make voice-models)"
        ),
        Err(e) => println!("[kws] streaming wake-word detector: BROKEN ({e})"),
    }

    // 3. audio devices + a live mic level probe (a device can open yet deliver
    //    silence — the classic macOS microphone-permission trap)
    let host = cpal::default_host();
    match host.default_input_device() {
        Some(d) => println!("[audio] default input: {}", d.name().unwrap_or_else(|_| "?".into())),
        None => println!("[audio] default input: NONE — no microphone visible to this machine"),
    }
    match host.default_output_device() {
        Some(d) => println!("[audio] default output: {}", d.name().unwrap_or_else(|_| "?".into())),
        None => {
            problems += 1;
            println!("[audio] default output: NONE — TTS would have nowhere to play");
        }
    }
    let (mic_tx, mic_rx) = std::sync::mpsc::channel::<Vec<f32>>();
    match Mic::start(cfg.mic_device.as_deref(), cfg.target_sample_rate, mic_tx, 1.0) {
        Ok(_mic) => {
            let deadline = Instant::now() + Duration::from_millis(1500);
            let (mut n, mut sum) = (0usize, 0f64);
            while Instant::now() < deadline {
                if let Ok(chunk) = mic_rx.recv_timeout(Duration::from_millis(200)) {
                    for s in &chunk {
                        sum += (*s * *s) as f64;
                    }
                    n += chunk.len();
                }
            }
            let rms = if n > 0 { (sum / n as f64).sqrt() } else { 0.0 };
            if n == 0 {
                println!("[mic] probe: no samples in 1.5s — the input device opens but stays silent");
            } else if rms < 1e-4 {
                problems += 1;
                println!("[mic] probe: device delivers SILENCE (rms {rms:.6}) — on macOS grant microphone permission to the terminal (System Settings > Privacy & Security > Microphone), or pick another device with --device");
            } else {
                let db = 20.0 * rms.max(1e-9).log10();
                println!("[mic] probe: signal ok (rms {rms:.4} ≈ {db:.0} dBFS over {n} samples)");
                if rms < 0.02 {
                    println!("[mic] hint: this is quiet room tone. Speak and watch `heard utterance` rms_db in `ciel-voice run` — if speech stays below ~-40 dB, whisper will hallucinate; raise System Settings > Sound > Input volume or pass --mic-gain 4-10 on run/listen");
                }
            }
        }
        Err(e) => println!("[mic] probe: cannot open an input device ({e})"),
    }

    // 4. server reachability + a real round-trip through whatever path the
    //    user takes (localhost, LAN or SSH tunnel)
    match &args.server_url {
        Some(url) => {
            let brain = ServerBrain::new(url, &args.session)?;
            let model = match brain.health().await {
                Ok(Some(model)) => {
                    println!("[server] reachable, model loaded: {model}");
                    Some(model)
                }
                Ok(None) => {
                    problems += 1;
                    println!("[server] reachable but NO model loaded — load one first (ciel load / POST /api/load)");
                    None
                }
                Err(e) => {
                    problems += 1;
                    println!("[server] UNREACHABLE at {url}: {e}");
                    println!("[server] hint: over SSH use `ssh -N -L 8080:127.0.0.1:8080 user@host` and pass the forwarded URL");
                    None
                }
            };
            if model.is_some() {
                match brain
                    .ask("You are a health-check probe.", "Reply with exactly: OK", 8)
                    .await
                {
                    Ok(answer) => println!("[server] round-trip ok, answer: {:?}", answer.trim()),
                    Err(e) => {
                        problems += 1;
                        println!("[server] round-trip FAILED: {e}");
                    }
                }
            }
        }
        None => println!("[server] skipped — pass --server-url http://127.0.0.1:8080 to check it"),
    }

    if problems > 0 {
        println!("== doctor: {problems} problem(s) found ==");
        std::process::exit(1);
    }
    println!("== doctor: all checks passed ==");
    Ok(())
}

// ---------- selftest ----------

fn selftest(args: SelftestArgs) -> anyhow::Result<()> {
    let mut cfg = base_config(&args.models_dir);
    if !args.wake_word.is_empty() {
        cfg.wake_words = args.wake_word;
    }
    if let Some(t) = args.kws_threshold {
        cfg.kws_threshold = t;
    }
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

    // 5b. streaming KWS wake detection on the same synthesized audio (the
    //     detector the daemon actually uses when models/voice/kws exists).
    //     Feeds chunk-by-chunk and polls after every batch, exactly like the
    //     live loop, so a mid-buffer hit is caught.
    match ciel_voice::kws::KwsWake::load(&cfg.models.kws_dir(), &cfg.wake_words, cfg.kws_threshold) {
        Ok(Some(mut kws)) => {
            let t0 = Instant::now();
            match ciel_voice::kws::scan_buffer(&mut kws, &speech, cfg.target_sample_rate) {
                Some(res) => println!(
                    "[kws] wake hit on synthesized audio: keyword={:?} score_json={} in {:?}",
                    res.keyword,
                    res.json,
                    t0.elapsed()
                ),
                None => println!("[kws] NO wake hit on synthesized audio — wake detection would fail ({:?})", t0.elapsed()),
            }
        }
        Ok(None) => println!("[kws] skipped — no kws model (run: make voice-models)"),
        Err(e) => println!("[kws] skipped — load failed: {e}"),
    }

    // 6. optional full loop against a running ciel-server (question -> answer
    //    -> TTS -> second wav)
    if let Some(url) = &args.server {
        let rt = tokio::runtime::Builder::new_current_thread().enable_all().build()?;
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
