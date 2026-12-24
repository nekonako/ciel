//! Streaming wake-word detection (keyword spotting) built on sherpa-onnx.
//!
//! Why this exists: the old wake path ran Whisper over the whole utterance
//! and fuzzy-matched the transcript against the configured wake words. Whisper
//! is a general transcriber and is unreliable on short isolated words ("test"
//! -> "text", "this is", "Texas", ...), so wake detection felt random no
//! matter which ASR size was installed. This module instead loads the small
//! zipformer KWS model (models/voice/kws, ~5 MB int8) from the same
//! sherpa-onnx runtime: a streaming detector purpose-built for wake words
//! with a far tighter decision boundary.
//!
//! Keywords are tokenized at startup from the bundled CMU-style lexicon
//! (`en.phone`, ~126k words): "test" -> "T EH1 S T @test". Unknown words are
//! fuzzy-matched against the lexicon (edit distance <= 2), so made-up wake
//! words still work ("ciel" is even an exact entry: S IY1 L).

use std::path::Path;

use sherpa_onnx::{
    KeywordResult, KeywordSpotter, KeywordSpotterConfig, OnlineModelConfig, OnlineStream,
    OnlineTransducerModelConfig,
};

/// Default keyword-score threshold (sherpa's own default is 0.25 — too
/// strict here). Measured on synthesized speech (selftest): wake phrases score >= 0.1,
/// non-wake speech (incl. the "seal the deal" homophone trap) scores < 0.02.
/// 0.05 sits in the middle of that gap; raise it (--kws-threshold 0.15-0.25)
/// on noisy mics, lower it (0.01) if a quiet mic never wakes.
pub const DEFAULT_THRESHOLD: f32 = 0.05;

/// A loaded keyword-spotting detector plus its keyword list.
pub struct KwsWake {
    spotter: KeywordSpotter,
    keywords: Vec<String>,
    threshold: f32,
    /// Dedupe: sherpa keeps returning the last result until the stream is
    /// reset, so remember what we already reported.
    last_hit: Option<(String, String)>,
}

impl KwsWake {
    /// Load the detector from the kws model directory (canonical names
    /// installed by `make voice-models`; falls back to scanning the directory
    /// for the sherpa tarball layout). Returns `Ok(None)` when the model is
    /// not installed, so callers can degrade to the whisper wake scan.
    pub fn load(
        kws_dir: &Path,
        wake_words: &[String],
        threshold: f32,
    ) -> anyhow::Result<Option<Self>> {
        if !kws_dir.is_dir() {
            return Ok(None);
        }
        let tokens = kws_dir.join("tokens.txt");
        let lexicon = kws_dir.join("en.phone");
        if !tokens.is_file() || !lexicon.is_file() {
            anyhow::bail!(
                "{} is missing tokens.txt or en.phone — rerun: make voice-models",
                kws_dir.display()
            );
        }
        let encoder = pick(
            kws_dir,
            "encoder-int8.onnx",
            &["encoder", "int8", "chunk-16"],
        );
        let decoder = pick(kws_dir, "decoder.onnx", &["decoder", "chunk-16"]);
        let joiner = pick(kws_dir, "joiner-int8.onnx", &["joiner", "int8", "chunk-16"]);
        let (Some(encoder), Some(decoder), Some(joiner)) = (encoder, decoder, joiner) else {
            anyhow::bail!(
                "{} has no complete encoder/decoder/joiner set — rerun: make voice-models",
                kws_dir.display()
            );
        };

        let lex = load_lexicon(&lexicon)?;
        let keywords_buf = build_keywords(&lex, wake_words)?;

        let mut config = KeywordSpotterConfig::default();
        // The KWS model is a zipformer2 transducer (encoder/decoder/joiner);
        // sherpa derives the model type from which paths are set.
        config.model_config = OnlineModelConfig {
            transducer: OnlineTransducerModelConfig {
                encoder: Some(encoder.to_string_lossy().into_owned()),
                decoder: Some(decoder.to_string_lossy().into_owned()),
                joiner: Some(joiner.to_string_lossy().into_owned()),
            },
            tokens: Some(tokens.to_string_lossy().into_owned()),
            num_threads: 1,
            provider: Some("cpu".to_string()),
            debug: false,
            ..Default::default()
        };
        config.keywords_buf = Some(keywords_buf);
        config.keywords_threshold = threshold;
        let spotter = KeywordSpotter::create(&config).ok_or_else(|| {
            anyhow::anyhow!("failed to create keyword spotter (check {kws_dir:?})")
        })?;
        Ok(Some(Self {
            spotter,
            keywords: wake_words.to_vec(),
            threshold,
            last_hit: None,
        }))
    }

    pub fn keywords(&self) -> &[String] {
        &self.keywords
    }

    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// A fresh decoding stream (create one per echo-gate window).
    pub fn stream(&self) -> OnlineStream {
        self.spotter.create_stream()
    }

    /// Decode as many steps as the stream has audio for.
    pub fn decode_ready(&self, stream: &OnlineStream) {
        while self.spotter.is_ready(stream) {
            self.spotter.decode(stream);
        }
    }

    /// Forget the dedupe record so the *next* detection of the same keyword
    /// reports again. Callers must also drop and recreate the decoding
    /// stream (see the /voice loop), otherwise sherpa keeps replaying the
    /// old result.
    pub fn reset(&mut self) {
        self.last_hit = None;
    }

    /// Newest undelivered wake hit, or `None`.
    ///
    /// Two filters, both required:
    /// 1. The C API returns a result struct even when nothing was detected
    ///    (empty `keyword`), so empty results must be dropped or every
    ///    decoded window would count as a wake.
    /// 2. sherpa keeps returning the last detection until the stream resets,
    ///    so an already-reported hit is not reported twice.
    pub fn poll(&mut self, stream: &OnlineStream) -> Option<KeywordResult> {
        let res = self.spotter.get_result(stream)?;
        if res.keyword.is_empty() {
            return None;
        }
        let key = (res.keyword.clone(), res.tokens.clone());
        if self.last_hit.as_ref() == Some(&key) {
            return None;
        }
        self.last_hit = Some(key);
        Some(res)
    }
}

/// First file whose name matches every given substring fragment, preferring
/// the canonical `want` name; then any file with the fragments in directory
/// order. `None` when nothing matches.
fn pick(dir: &Path, want: &str, fragments: &[&str]) -> Option<std::path::PathBuf> {
    let canonical = dir.join(want);
    if canonical.is_file() {
        return Some(canonical);
    }
    let mut found: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.extension()
                .is_some_and(|x| x.eq_ignore_ascii_case("onnx"))
                && fragments
                    .iter()
                    .all(|f| p.to_string_lossy().to_ascii_lowercase().contains(f))
        })
        .collect();
    found.sort();
    found.into_iter().next()
}

/// `word -> phones` entries of a CMU-style lexicon file.
fn load_lexicon(path: &Path) -> anyhow::Result<Vec<(String, Vec<String>)>> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| anyhow::anyhow!("read lexicon {}: {e}", path.display()))?;
    let mut lex: Vec<(String, Vec<String>)> = Vec::new();
    for line in text.lines() {
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() >= 2 {
            lex.push((
                parts[0].to_ascii_lowercase(),
                parts[1..].iter().map(|s| s.to_string()).collect(),
            ));
        }
    }
    anyhow::ensure!(!lex.is_empty(), "lexicon {} has no entries", path.display());
    Ok(lex)
}

fn levenshtein(a: &str, b: &str) -> usize {
    let (a, b) = if a.len() < b.len() { (b, a) } else { (a, b) };
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.chars().enumerate() {
        let mut cur = vec![i + 1];
        for j in 0..b.len() {
            cur.push(
                (prev[j] + usize::from(ca != b[j]))
                    .min(cur[j] + 1)
                    .min(prev[j + 1] + 1),
            );
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Phones for one wake-word component: exact lexicon hit first, then the
/// closest entry within edit distance 2.
pub fn resolve_word(lex: &[(String, Vec<String>)], word: &str) -> Option<Vec<String>> {
    let w = word.to_ascii_lowercase();
    if let Some((_, phones)) = lex.iter().find(|(k, _)| *k == w) {
        return Some(phones.clone());
    }
    let mut best: Option<(usize, Vec<String>)> = None;
    for (k, phones) in lex {
        // Skip hopeless candidates before running the DP.
        if k.chars().count().abs_diff(w.chars().count()) > 2 {
            continue;
        }
        let d = levenshtein(&w, k);
        if d <= 2 && best.as_ref().is_none_or(|(bd, _)| d < *bd) {
            best = Some((d, phones.clone()));
        }
    }
    best.map(|(_, phones)| phones)
}

/// Build the `keywords_buf` for KeywordSpotterConfig: one line per wake word,
/// `<phones...> @<DISPLAY>`. KWS forbids spaces inside the keyword display,
/// so multi-word wake phrases join with underscores ("hey ciel" -> hey_ciel).
pub fn build_keywords(
    lex: &[(String, Vec<String>)],
    wake_words: &[String],
) -> anyhow::Result<String> {
    anyhow::ensure!(!wake_words.is_empty(), "no wake words configured");
    let mut out = String::new();
    for word in wake_words {
        let parts: Vec<&str> = word.split_whitespace().collect();
        anyhow::ensure!(!parts.is_empty(), "empty wake word");
        let mut phones: Vec<String> = Vec::new();
        for part in &parts {
            match resolve_word(lex, part) {
                Some(p) => phones.extend(p),
                None => anyhow::bail!(
                    "wake word '{part}' is not in the KWS lexicon (even fuzzily); \
                     use a word the model can pronounce"
                ),
            }
        }
        let display = parts.join("_");
        out.push_str(&phones.join(" "));
        out.push_str(&format!(" @{display}\n"));
    }
    Ok(out)
}

/// Convenience: feed a whole buffer through a fresh stream and report the
/// first wake hit, if any. Used by the selftest to check the detector
/// against real synthesized audio.
pub fn scan_buffer(kws: &mut KwsWake, samples: &[f32], sample_rate: u32) -> Option<KeywordResult> {
    let stream = kws.stream();
    for chunk in samples.chunks(512) {
        stream.accept_waveform(sample_rate as i32, chunk);
        kws.decode_ready(&stream);
        // Poll every batch: a hit fires mid-buffer and the stream keeps
        // returning it afterwards, so checking only at the end can miss it.
        if let Some(res) = kws.poll(&stream) {
            return Some(res);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lex() -> Vec<(String, Vec<String>)> {
        vec![
            (
                "test".into(),
                vec!["T".into(), "EH1".into(), "S".into(), "T".into()],
            ),
            ("ciel".into(), vec!["S".into(), "IY1".into(), "L".into()]),
            ("cel".into(), vec!["S".into(), "EH1".into(), "L".into()]),
            (
                "hello".into(),
                vec!["HH".into(), "AH0".into(), "L".into(), "OW1".into()],
            ),
        ]
    }

    #[test]
    fn exact_word_resolves() {
        assert_eq!(
            resolve_word(&lex(), "test"),
            Some(vec![
                "T".to_string(),
                "EH1".to_string(),
                "S".to_string(),
                "T".to_string()
            ])
        );
    }

    #[test]
    fn case_insensitive() {
        assert!(resolve_word(&lex(), "CIEL").is_some());
        assert!(resolve_word(&lex(), "Test").is_some());
    }

    #[test]
    fn fuzzy_close_word() {
        // "cele" is distance 1 from "cel".
        assert_eq!(
            resolve_word(&lex(), "cele"),
            Some(vec!["S".to_string(), "EH1".to_string(), "L".to_string()])
        );
    }

    #[test]
    fn unknown_word_is_rejected() {
        assert!(resolve_word(&lex(), "zzzqqqxx").is_none());
    }

    #[test]
    fn keywords_buf_format() {
        let buf = build_keywords(&lex(), &["test".into(), "ciel".into()]).unwrap();
        let lines: Vec<&str> = buf.lines().collect();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0], "T EH1 S T @test");
        assert_eq!(lines[1], "S IY1 L @ciel");
    }

    #[test]
    fn multi_word_wake_phrase() {
        let buf = build_keywords(&lex(), &["test ciel".into()]).unwrap();
        assert_eq!(buf.lines().count(), 1);
        assert!(buf.starts_with("T EH1 S T S IY1 L @test_ciel"));
    }

    #[test]
    fn build_rejects_unpronounceable() {
        let err = build_keywords(&lex(), &["zzzqqqxx".into()]).unwrap_err();
        assert!(err.to_string().contains("lexicon"));
    }
}
