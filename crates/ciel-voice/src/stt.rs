//! Offline speech-to-text via sherpa-onnx (whisper-style models).

use std::path::{Path, PathBuf};

use sherpa_onnx::{OfflineRecognizer, OfflineRecognizerConfig, OfflineWhisperModelConfig};

pub struct Asr {
    recognizer: OfflineRecognizer,
}

/// First existing file among `names` inside `dir`.
fn pick(dir: &Path, names: &[&str]) -> Option<PathBuf> {
    names.iter().map(|n| dir.join(n)).find(|p| p.is_file())
}

impl Asr {
    /// Load an offline ASR model from a directory with encoder/decoder/tokens.
    ///
    /// Tries int8 variants first, then fp32. `language` = None lets a
    /// multilingual whisper auto-detect.
    pub fn new(asr_dir: &Path, language: Option<&str>, num_threads: i32) -> anyhow::Result<Self> {
        let encoder = pick(
            asr_dir,
            &["encoder-int8.onnx", "encoder.int8.onnx", "encoder.onnx"],
        )
        .ok_or_else(|| anyhow::anyhow!("no encoder onnx found in {}", asr_dir.display()))?;
        let decoder = pick(
            asr_dir,
            &["decoder-int8.onnx", "decoder.int8.onnx", "decoder.onnx"],
        )
        .ok_or_else(|| anyhow::anyhow!("no decoder onnx found in {}", asr_dir.display()))?;
        let tokens = asr_dir.join("tokens.txt");
        anyhow::ensure!(
            tokens.is_file(),
            "tokens.txt missing in {}",
            asr_dir.display()
        );

        let whisper = OfflineWhisperModelConfig {
            encoder: Some(encoder.to_string_lossy().into_owned()),
            decoder: Some(decoder.to_string_lossy().into_owned()),
            language: language.map(str::to_string),
            ..Default::default()
        };

        let mut config = OfflineRecognizerConfig::default();
        config.model_config.whisper = whisper;
        config.model_config.tokens = Some(tokens.to_string_lossy().into_owned());
        config.model_config.num_threads = num_threads;
        config.model_config.provider = Some("cpu".to_string());

        let recognizer = OfflineRecognizer::create(&config)
            .ok_or_else(|| anyhow::anyhow!("failed to create ASR recognizer"))?;
        Ok(Self { recognizer })
    }

    /// Transcribe 16 kHz mono samples; returns trimmed text (empty on failure).
    pub fn transcribe(&self, samples_16k: &[f32]) -> String {
        if samples_16k.is_empty() {
            return String::new();
        }
        let stream = self.recognizer.create_stream();
        stream.accept_waveform(16_000, samples_16k);
        self.recognizer.decode(&stream);
        stream
            .get_result()
            .map(|r| r.text.trim().to_string())
            .unwrap_or_default()
    }
}
