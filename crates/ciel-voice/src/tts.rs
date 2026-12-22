//! Text-to-speech via sherpa-onnx `OfflineTts` (VITS/Piper models).

use std::path::{Path, PathBuf};

use sherpa_onnx::{
    GenerationConfig, OfflineTts, OfflineTtsConfig, OfflineTtsModelConfig,
    OfflineTtsVitsModelConfig,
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

impl Tts {
    /// Load a VITS/TTS model directory (model.onnx, tokens.txt, optional lexicon).
    pub fn new(tts_dir: &Path, num_threads: i32) -> anyhow::Result<Self> {
        let model = pick(tts_dir, &["model.onnx"])
            .or_else(|| any_onnx(tts_dir))
            .ok_or_else(|| anyhow::anyhow!("no onnx model found in {}", tts_dir.display()))?;
        let tokens = pick(tts_dir, &["tokens.txt"])
            .ok_or_else(|| anyhow::anyhow!("tokens.txt missing in {}", tts_dir.display()))?;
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
        // Models without a lexicon may still ship espeak-ng data for phonemization.
        if vits.lexicon.is_none() {
            for candidate in ["espeak-ng-data", "data_dir", "data"] {
                let p = tts_dir.join(candidate);
                if p.is_dir() {
                    vits.data_dir = Some(p.to_string_lossy().into_owned());
                    break;
                }
            }
        }

        let config = OfflineTtsConfig {
            model: OfflineTtsModelConfig {
                vits,
                num_threads,
                provider: Some("cpu".to_string()),
                ..Default::default()
            },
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
            .ok_or_else(|| anyhow::anyhow!("TTS generation failed for: {text:?}"))?;
        Ok((audio.samples().to_vec(), audio.sample_rate()))
    }
}
