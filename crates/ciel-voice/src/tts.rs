//! Text-to-speech via sherpa-onnx `OfflineTts` (VITS/Piper models).

use std::path::{Path, PathBuf};

use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsKokoroModelConfig,
    OfflineTtsModelConfig, OfflineTtsVitsModelConfig,
};

pub struct Tts {
    engine: OfflineTts,
}

fn pick(dir: &Path, names: &[&str]) -> Option<PathBuf> {
    names.iter().map(|n| dir.join(n)).find(|p| p.is_file())
}

fn any_onnx(dir: &Path) -> Option<PathBuf> {
    std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| p.extension().map(|x| x == "onnx").unwrap_or(false))
}

/// Normalize audio to a consistent playback level. TTS models output wildly
/// different levels (VITS LJSpeech often peaks near -20 dBFS, which sounds
/// quiet next to a close-talking mic). Scale so the loudest sample hits
/// `target`, never applying more than `max_gain`x to avoid pumping noise.
const TARGET_PEAK: f32 = 0.85;
const MAX_GAIN: f32 = 6.0;

fn normalize_peak(samples: &mut [f32], target: f32, max_gain: f32) {
    let peak = samples.iter().fold(0f32, |m, s| m.max(s.abs()));
    if peak < 1e-6 {
        return; // silence: nothing to normalize
    }
    let gain = (target / peak).min(max_gain);
    if (gain - 1.0).abs() < 0.05 {
        return; // already close: leave it alone
    }
    for s in samples.iter_mut() {
        *s = (*s * gain).clamp(-1.0, 1.0);
    }
}

/// Directory with espeak-ng phoneme data, if the model ships one.
fn espeak_dir(tts_dir: &Path) -> Option<PathBuf> {
    for candidate in ["espeak-ng-data", "data_dir", "data"] {
        let p = tts_dir.join(candidate);
        if p.is_dir() {
            return Some(p);
        }
    }
    None
}

/// Kokoro lexicon file ("word| IPA phones"), if present. Searched in the
/// common locations the official and mirror model packs use.
fn kokoro_lexicon(tts_dir: &Path) -> Option<PathBuf> {
    for rel in [
        "dict/lexicon-us-en.txt",
        "lexicon-us-en.txt",
        "dict/lexicon.txt",
        "lexicon.txt",
    ] {
        let p = tts_dir.join(rel);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

impl Tts {
    /// Load a TTS model directory. Two layouts are supported:
    /// - **Kokoro** (`voices.bin` + `model.onnx`/`model.*.onnx` + tokens):
    ///   much more natural prosody than VITS, used when present.
    /// - **VITS/Piper** (legacy): `model.onnx` + `tokens.txt`, optional lexicon.
    pub fn new(tts_dir: &Path, num_threads: i32) -> anyhow::Result<Self> {
        let model = pick(tts_dir, &["model.onnx"])
            .or_else(|| any_onnx(tts_dir))
            .ok_or_else(|| anyhow::anyhow!("no onnx model found in {}", tts_dir.display()))?;
        let tokens = pick(tts_dir, &["tokens.txt"])
            .ok_or_else(|| anyhow::anyhow!("tokens.txt missing in {}", tts_dir.display()))?;
        let debug = std::env::var("CIEL_TTS_DEBUG").is_ok();

        let model_config = if tts_dir.join("voices.bin").is_file() {
            let mut kokoro = OfflineTtsKokoroModelConfig {
                model: Some(model.to_string_lossy().into_owned()),
                voices: Some(tts_dir.join("voices.bin").to_string_lossy().into_owned()),
                tokens: Some(tokens.to_string_lossy().into_owned()),
                ..Default::default()
            };
            // sherpa-onnx >= 2.0: espeak-ng-data (`data_dir`) is ignored by
            // the Kokoro backend — synthesis requires an explicit lexicon
            // mapping words to IPA phonemes. Without it every Generate()
            // call fails with "No lexicon available".
            let lexicon = kokoro_lexicon(tts_dir);
            kokoro.lexicon = lexicon
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned());
            if let Some(dir) = espeak_dir(tts_dir) {
                // Kept for older sherpa versions that still read it.
                kokoro.data_dir = Some(dir.to_string_lossy().into_owned());
            }
            OfflineTtsModelConfig {
                kokoro,
                num_threads,
                provider: Some("cpu".to_string()),
                debug,
                ..Default::default()
            }
        } else {
            let lexicon = pick(tts_dir, &["lexicon.txt", "lexicon.json"]);
            let mut vits = OfflineTtsVitsModelConfig {
                model: Some(model.to_string_lossy().into_owned()),
                tokens: Some(tokens.to_string_lossy().into_owned()),
                lexicon: lexicon.map(|p| p.to_string_lossy().into_owned()),
                noise_scale: 0.667,
                noise_scale_w: 0.8,
                length_scale: 1.0,
                ..Default::default()
            };
            // Models without a lexicon may still ship espeak-ng data.
            if vits.lexicon.is_none() {
                if let Some(dir) = espeak_dir(tts_dir) {
                    vits.data_dir = Some(dir.to_string_lossy().into_owned());
                }
            }
            OfflineTtsModelConfig {
                vits,
                num_threads,
                provider: Some("cpu".to_string()),
                debug,
                ..Default::default()
            }
        };

        let config = OfflineTtsConfig {
            model: model_config,
            ..Default::default()
        };
        let engine =
            OfflineTts::create(&config).ok_or_else(|| anyhow::anyhow!("failed to create TTS"))?;
        Ok(Self { engine })
    }

    pub fn sample_rate(&self) -> i32 {
        self.engine.sample_rate()
    }

    pub fn num_speakers(&self) -> i32 {
        self.engine.num_speakers()
    }

    /// Model language tag, e.g. "en-us" (empty when unknown).
    pub fn lang(&self) -> String {
        self.engine.lang()
    }

    /// Synthesize one text chunk into (samples, sample_rate).
    pub fn synthesize(&self, text: &str, sid: i32, speed: f32) -> anyhow::Result<(Vec<f32>, i32)> {
        let gen = GenerationConfig {
            sid,
            speed,
            ..Default::default()
        };
        let audio = self
            .engine
            .generate_with_config(text, &gen, Some(|_s: &[f32], _p: f32| -> bool { true }))
            .ok_or_else(|| {
                // sherpa logs the root cause to stderr; mirror it here so a
                // bare Option never hides the reason.
                eprintln!("[tts] generate returned None for {text:?} (see sherpa stderr above)");
                anyhow::anyhow!("TTS generation failed for: {text:?}")
            })?;
        let mut samples = audio.samples().to_vec();
        normalize_peak(&mut samples, TARGET_PEAK, MAX_GAIN);
        Ok((samples, audio.sample_rate()))
    }
}
