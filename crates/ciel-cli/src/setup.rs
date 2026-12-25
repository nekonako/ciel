//! `ciel setup ...` — guided wizards for one-time machine setup, so users
//! never have to know Makefile variables like `ASR_SIZE=small` up front.

use std::io::IsTerminal;
use std::process::Command;

use anyhow::{bail, Context, Result};

use crate::assistant;
use crate::colors;

/// One ASR preset with a plain-language description.
struct AsrPreset {
    size: &'static str,
    blurb: &'static str,
}

const ASR_PRESETS: &[AsrPreset] = &[
    AsrPreset { size: "tiny", blurb: "fastest, weakest accuracy — old CPUs, no GPU" },
    AsrPreset { size: "base", blurb: "small download, decent accuracy" },
    AsrPreset { size: "small", blurb: "good balance for most machines (recommended)" },
    AsrPreset { size: "medium", blurb: "better accuracy, noticeably slower" },
    AsrPreset { size: "large-v3", blurb: "best accuracy, heavy — GPU or fast CPU" },
    AsrPreset { size: "turbo", blurb: "near large-v3 quality, faster inference" },
];

struct VoiceAssets {
    vad: bool,
    asr: Option<String>,
    tts: bool,
}

fn inventory(root: &std::path::Path) -> VoiceAssets {
    let v = root.join("models/voice");
    let asr = std::fs::read_dir(v.join("asr"))
        .ok()
        .map(|rd| {
            rd.flatten()
                .filter(|e| e.path().join("encoder-int8.onnx").is_file())
                .map(|e| e.file_name().to_string_lossy().to_string())
                .next()
        })
        .flatten();
    VoiceAssets {
        vad: v.join("vad/silero_vad.onnx").is_file(),
        asr,
        tts: v.join("tts/default/vits-ljs.onnx").is_file()
            && v.join("tts/default/tokens.txt").is_file()
            && v.join("tts/default/lexicon.txt").is_file(),
    }
}

fn mark(ok: bool) -> String {
    if ok {
        colors::success("✓").to_string()
    } else {
        colors::danger("—").to_string()
    }
}

fn print_inventory(a: &VoiceAssets) {
    println!("  {} voice activity detection (VAD)", mark(a.vad));
    match &a.asr {
        Some(name) => println!("  {} speech recognition ({name})", mark(true)),
        None => println!("  {} speech recognition (ASR)", mark(false)),
    }
    println!("  {} text-to-speech (TTS)", mark(a.tts));
}

/// `ciel setup voice` — check what is installed, download what is missing,
/// verify, and point at the next step. No environment knowledge required.
pub fn voice() -> Result<()> {
    let root = assistant::repo_root()?;
    println!();
    println!("  {} {}", colors::primary("✦"), colors::strong("ciel voice setup"));
    println!("  {}", colors::faint("models/voice — VAD + ASR + TTS"));
    println!();

    let assets = inventory(&root);
    print_inventory(&assets);
    println!();

    if assets.vad && assets.asr.is_some() && assets.tts {
        println!(
            "  {} everything is installed.",
            colors::success("✓")
        );
        println!(
            "  {}",
            colors::faint(
                "test the pipeline: make voice-selftest · go live: ciel assistant"
            )
        );
        return Ok(());
    }

    // Pick the ASR size with plain-language presets (Enter = recommended).
    println!("  {}", colors::strong("Which speech-recognition model?"));
    for (i, p) in ASR_PRESETS.iter().enumerate() {
        let rec = if p.size == "small" {
            colors::faint("  (recommended)")
        } else {
            String::new()
        };
        println!(
            "    {}. {:<9} — {}{}",
            i + 1,
            p.size,
            colors::muted(p.blurb),
            rec
        );
    }

    let size = if std::io::stdin().is_terminal() && std::io::stdout().is_terminal() {
        print!(
            "  {} ",
            colors::faint(&format!("pick [1-{}] (Enter = small):", ASR_PRESETS.len()))
        );
        use std::io::Write as _;
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        std::io::stdin().read_line(&mut line).context("reading your choice")?;
        match line.trim() {
            "" => "small".to_string(),
            choice => {
                if let Ok(n) = choice.parse::<usize>() {
                    ASR_PRESETS
                        .get(n.wrapping_sub(1))
                        .map(|p| p.size.to_string())
                        .ok_or_else(|| anyhow::anyhow!("{} is not between 1 and {}", n, ASR_PRESETS.len()))?
                } else {
                    let lower = choice.to_ascii_lowercase();
                    ASR_PRESETS
                        .iter()
                        .find(|p| p.size == lower)
                        .map(|p| p.size.to_string())
                        .ok_or_else(|| anyhow::anyhow!("unknown size `{choice}` — pick one of: {}", ASR_PRESETS.iter().map(|p| p.size).collect::<Vec<_>>().join(", ")))?
                }
            }
        }
    } else {
        bail!(
            "no terminal — pick an ASR size yourself: `make voice-models ASR_SIZE=tiny|base|small|medium|large-v3|turbo`"
        );
    };

    println!(
        "\n  {} downloading voice models (ASR: {}) — this can take a few minutes...",
        colors::faint("→"),
        size
    );
    let st = Command::new("make")
        .args(["voice-models", &format!("ASR_SIZE={size}")])
        .current_dir(&root)
        .status()
        .context("spawning `make voice-models` (is make installed?)")?;
    if !st.success() {
        bail!("`make voice-models ASR_SIZE={size}` failed — see its output above");
    }

    let after = inventory(&root);
    println!();
    print_inventory(&after);
    if after.vad && after.asr.is_some() && after.tts {
        println!("\n  {} voice is ready.", colors::success("✓"));
        println!(
            "  {}",
            colors::faint("test: make voice-selftest · go live: ciel assistant")
        );
        Ok(())
    } else {
        bail!("download finished but assets are still missing — re-run `ciel setup voice` or check run output above");
    }
}
