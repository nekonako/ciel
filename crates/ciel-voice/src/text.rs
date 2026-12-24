//! Pure text helpers: wake-word matching and sentence splitting for streaming TTS.

/// Lowercase + collapse whitespace.
pub fn normalize(s: &str) -> String {
    s.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Lowercase, strip common Latin diacritics, keep alphanumerics only.
/// Used for forgiving wake-word matching so accents/punctuation in ASR
/// output never block a match ("si él" -> "siel").
fn fold(s: &str) -> String {
    s.chars()
        .flat_map(|c| {
            let l = c.to_lowercase().next()?;
            Some(match l {
                'á' | 'à' | 'â' | 'ã' | 'ä' | 'å' => 'a',
                'é' | 'è' | 'ê' | 'ë' => 'e',
                'í' | 'ì' | 'î' | 'ï' => 'i',
                'ó' | 'ò' | 'ô' | 'õ' | 'ö' => 'o',
                'ú' | 'ù' | 'û' | 'ü' => 'u',
                'ñ' => 'n',
                'ç' => 'c',
                'ý' | 'ÿ' => 'y',
                other => other,
            })
        })
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// Char-level Levenshtein distance (tokens are short, so no optimisation).
fn lev(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    let mut cur = vec![0usize; b.len() + 1];
    for (i, ca) in a.iter().enumerate() {
        cur[0] = i + 1;
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = if ca == cb {
                prev[j]
            } else {
                1 + prev[j].min(cur[j]).min(prev[j + 1])
            };
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[b.len()]
}

/// Sound-alike folding for wake-word matching: maps the spellings whisper
/// invents for the same pronunciation onto one key. The wake word "ciel"
/// (pronounced "seel") therefore also matches its mishearings
/// "seel"/"sell"/"cell"/"siel"/"ceil" — all fold to "sel". The consonant
/// mapping is conservative (only c->s) so ordinary words stay distinct:
/// "call"->"sal", "zero"->"zera", "sea"->"se" never equal "sel".
fn pronounce(word: &str) -> String {
    const VOWELS: &[char] = &['a', 'e', 'i', 'o', 'u', 'y'];
    let s = fold(word);
    let chars: Vec<char> = s.chars().collect();
    let mut out = String::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if VOWELS.contains(&c) {
            // Consume the vowel group (vowel + optional trailing vowel),
            // then collapse it to one canonical vowel: "ea"/"ee"/"ie"/"i"
            // all sound like "e", "a"/"o" like "a", "u"/"ou" like "u".
            let mut group = String::new();
            group.push(c);
            if i + 1 < chars.len() && VOWELS.contains(&chars[i + 1]) {
                group.push(chars[i + 1]);
                i += 1;
            }
            i += 1;
            let canon = match group.as_str() {
                "ea" | "ee" | "ie" | "ei" | "e" | "i" | "y" => 'e',
                "ou" | "u" => 'u',
                "oa" => 'o',
                _ => 'a',
            };
            out.push(canon);
        } else {
            match c {
                'c' => out.push('s'),
                'k' => out.push('c'),
                'q' => out.push('k'),
                other => out.push(other),
            }
            i += 1;
        }
    }
    // Collapse doubled letters ("sell" -> "sel").
    let mut collapsed = String::new();
    for ch in out.chars() {
        if !collapsed.ends_with(ch) {
            collapsed.push(ch);
        }
    }
    collapsed
}

/// Forgiving token equality: exact, within one edit for words of 3+
/// chars ("Tiel"/"cel" for "ciel"), or identical after sound-alike
/// folding ("seal"/"sell"/"cell"/"siel"/"ceil" for "ciel"). Ordinary
/// words stay distinct ("call", "zero", "sea" all fold elsewhere).
fn fuzzy_eq(got: &str, want: &str) -> bool {
    if got == want {
        return true;
    }
    if want.chars().count() >= 3 && lev(got, want) <= 1 {
        return true;
    }
    !got.is_empty() && !want.is_empty() && pronounce(got) == pronounce(want)
}

/// True when the transcript plausibly *starts* with the wake word — the
/// text-gate fallback for when the KWS spotter misses it (it has no
/// entry for out-of-vocabulary names like "ciel", so its hits were
/// unreliable in both directions). Only the leading tokens are checked,
/// so an ordinary word later in the sentence can never trigger the gate.
pub fn starts_with_wake(text: &str, wake_words: &[String]) -> bool {
    if wake_words.is_empty() {
        return true;
    }
    let folded: Vec<String> = normalize(text)
        .split_whitespace()
        .map(|t| fold(t))
        .collect();
    let wake_folded: Vec<String> = wake_words.iter().map(|w| fold(w)).collect();
    if folded.len() < wake_folded.len() {
        return false;
    }
    folded
        .iter()
        .zip(wake_folded.iter())
        .all(|(got, want)| fuzzy_eq(got, want))
}

/// Strip a wake-word sequence from anywhere in the transcript.
///
/// Returns `(remainder, matched)`. `remainder` is everything after the last
/// occurrence of the wake sequence, normalized. Matching is token-based so
/// "oh ciel ciel hello" still matches ["ciel", "ciel"], and forgiving:
/// accents/punctuation are ignored and single-edit ASR misspellings count
/// ("Tiel" matches "ciel"). Adjacent tokens whose concatenation matches a
/// wake word are merged first ("si él" -> "siel" ~ "ciel").
pub fn strip_wake_words(text: &str, wake_words: &[String]) -> (String, bool) {
    if wake_words.is_empty() {
        return (normalize(text), true);
    }
    let raw: Vec<String> = normalize(text)
        .split_whitespace()
        .map(String::from)
        .collect();
    let wake: Vec<String> = wake_words.iter().map(|w| normalize(w)).collect();
    let wake_folded: Vec<String> = wake.iter().map(|w| fold(w)).collect();

    // Folded tokens paired with their raw start index. Adjacent tokens are
    // merged into one when their concatenation fuzzy-matches a wake word —
    // ASR often splits accented words ("si él" heard for "ciel").
    let folded: Vec<String> = raw.iter().map(|t| fold(t)).collect();
    let mut toks: Vec<(String, usize)> = Vec::new();
    let mut i = 0;
    while i < raw.len() {
        if i + 1 < raw.len() {
            let joined = format!("{}{}", folded[i], folded[i + 1]);
            if wake_folded.iter().any(|w| fuzzy_eq(&joined, w)) {
                toks.push((joined, i));
                i += 2;
                continue;
            }
        }
        toks.push((folded[i].clone(), i));
        i += 1;
    }

    // Find the last occurrence of the wake sequence (user may re-say it).
    // Only scan when there are at least as many tokens as wake elements;
    // indexing toks[start..start + wake.len()] panics on shorter input.
    let mut found: Option<usize> = None;
    if toks.len() >= wake.len() {
        for start in 0..=toks.len() - wake.len() {
            let hit = toks[start..start + wake.len()]
                .iter()
                .zip(wake_folded.iter())
                .all(|(got, want)| fuzzy_eq(&got.0, want));
            if hit {
                found = Some(start);
            }
        }
    }
    match found {
        Some(pos) => {
            let end = pos + wake.len();
            let remainder = if end < toks.len() {
                raw[toks[end].1..].join(" ")
            } else {
                String::new()
            };
            (remainder, true)
        }
        None => (normalize(text), false),
    }
}

/// Replace the leading token(s) of the transcript with the canonical wake
/// word spelling.
///
/// KWS (the neural detector) has just confirmed the wake word, so when
/// `strip_wake_words` failed to fuzzy-match, the utterance almost surely
/// *starts* with the wake word but whisper transcribed it as a homophone
/// ("sell", "zero", "sibel" for "ciel" — more than one edit away). Rewriting
/// the first `wake_words.len()` tokens to the canonical spelling lets the
/// strip and the LLM see the command without the mishearing.
pub fn fix_leading_wake(text: &str, wake_words: &[String]) -> String {
    let normalized = normalize(text);
    if wake_words.is_empty() {
        return normalized;
    }
    let n = wake_words.len().min(normalized.split_whitespace().count());
    if n == 0 {
        return normalized;
    }
    let mut toks = normalized.split_whitespace();
    let mut out: Vec<String> = wake_words
        .iter()
        .map(|w| normalize(w))
        .take(n)
        .collect();
    // Drop the misheard leading token(s), keep the command after them.
    for _ in 0..n {
        toks.next();
    }
    out.extend(toks.map(str::to_string));
    out.join(" ")
}

/// Emotion tags the avatar recognizes (mirrors the ciel-avatar expression set).
pub const EMOTIONS: [&str; 7] = ["neutral", "joy", "sad", "angry", "surprised", "smug", "shy"];

/// Strip a leading `[emotion]` tag from model output.
///
/// Returns the matched tag (lowercased) plus the text with the tag removed.
/// Matches only at the very start of the text (leading whitespace allowed),
/// and only when the tag is one of [`EMOTIONS`]; anything else is left alone.
pub fn strip_emotion_tag(text: &str) -> (Option<String>, String) {
    let trimmed = text.trim_start();
    let Some(rest) = trimmed.strip_prefix('[') else {
        return (None, text.to_string());
    };
    let Some(close) = rest.find(']') else {
        return (None, text.to_string());
    };
    let tag = rest[..close].trim().to_ascii_lowercase();
    if EMOTIONS.contains(&tag.as_str()) {
        (Some(tag), rest[close + 1..].trim_start().to_string())
    } else {
        (None, text.to_string())
    }
}

#[cfg(test)]
mod wake_tests {
    use super::*;

    #[test]
    fn pronounce_maps_wake_mishearings() {
        assert_eq!(pronounce("ciel"), "sel");
        for heard in ["seal", "sell", "cell", "siel", "ceil", "seel"] {
            assert_eq!(pronounce(heard), pronounce("ciel"), "{heard}");
        }
        // Look-alikes that must NOT match the wake word.
        for not in ["call", "zero", "sea", "till", "sim", "ya"] {
            assert_ne!(pronounce(not), pronounce("ciel"), "{not}");
        }
    }

    #[test]
    fn starts_with_wake_tolerates_mishearings() {
        let wake = vec!["ciel".to_string()];
        assert!(starts_with_wake("Seal, what time is it?", &wake));
        assert!(starts_with_wake("cell what time is it", &wake));
        assert!(!starts_with_wake("please seal the envelope", &wake));
        assert!(!starts_with_wake("what is one plus one", &wake));
    }

    #[test]
    fn strip_wake_words_accepts_phonetic_spelling() {
        let wake = vec!["ciel".to_string()];
        let (rest, matched) = strip_wake_words("sell one plus one", &wake);
        assert!(matched);
        assert_eq!(rest, "one plus one");
    }
}

#[cfg(test)]
mod emotion_tests {
    use super::*;

    #[test]
    fn strips_known_tag() {
        let (tag, rest) = strip_emotion_tag("[joy] Hello there!");
        assert_eq!(tag.as_deref(), Some("joy"));
        assert_eq!(rest, "Hello there!");
    }

    #[test]
    fn case_insensitive_and_whitespace() {
        let (tag, rest) = strip_emotion_tag("  [Surprised]  really?");
        assert_eq!(tag.as_deref(), Some("surprised"));
        assert_eq!(rest, "really?");
    }

    #[test]
    fn unknown_tag_untouched() {
        let (tag, rest) = strip_emotion_tag("[happy] hi");
        assert_eq!(tag, None);
        assert_eq!(rest, "[happy] hi");
    }

    #[test]
    fn no_tag_untouched() {
        let (tag, rest) = strip_emotion_tag("plain text [bracket] later");
        assert_eq!(tag, None);
        assert_eq!(rest, "plain text [bracket] later");
    }

    #[test]
    fn tag_must_be_at_start() {
        let (tag, rest) = strip_emotion_tag("Sure. [joy] wait, that is mid-text");
        assert_eq!(tag, None);
        assert_eq!(rest, "Sure. [joy] wait, that is mid-text");
    }
}

/// Split LLM output into TTS-friendly sentences.
///
/// Breaks on `.`, `!`, `?`, newlines and (for very long chunks) commas,
/// semicolons, or spaces past `max_chars`. Never returns empty strings.
pub fn split_sentences(text: &str, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut current = String::new();

    for ch in text.chars() {
        current.push(ch);
        let is_breaker = matches!(ch, '.' | '!' | '?' | '\n');
        if is_breaker {
            // Consume immediately following whitespace runs after a sentence end
            // so "Hi.  There." splits cleanly.
            flush(&mut current, &mut out);
            continue;
        }
        if current.chars().count() >= max_chars {
            // Hard cap: break at the last soft delimiter inside the chunk.
            let cut = find_soft_cut(&current, max_chars);
            let (head, tail) = current.split_at(cut);
            if !head.trim().is_empty() {
                out.push(head.trim().to_string());
            }
            current = tail.to_string();
        }
    }
    flush(&mut current, &mut out);
    out
}

fn find_soft_cut(s: &str, max_chars: usize) -> usize {
    // Byte offset of the last soft delimiter within the first `max_chars` chars.
    let limit = s
        .char_indices()
        .nth(max_chars)
        .map(|(i, _)| i)
        .unwrap_or(s.len());
    let window = &s[..limit];
    for (i, ch) in window.char_indices().rev() {
        if matches!(ch, ',' | ';' | ':' | ' ') {
            return i;
        }
    }
    limit
}

fn flush(current: &mut String, out: &mut Vec<String>) {
    let trimmed = current.trim().to_string();
    if !trimmed.is_empty() {
        out.push(trimmed);
    }
    current.clear();
}

/// Consume complete sentences from the front of `buf`, leaving the incomplete
/// tail in `buf`. When the front exceeds `max_chars` without a terminator,
/// cut at the last soft delimiter (or hard) within the limit.
///
/// Used by the streaming pipeline: LLM tokens accumulate in `buf`, and every
/// completed sentence is handed to TTS immediately.
pub fn take_complete(buf: &mut String, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    while !buf.is_empty() {
        let mut cut: Option<usize> = None; // byte index of the cut (exclusive)
        let mut chars_seen = 0usize;
        for (i, ch) in buf.char_indices() {
            chars_seen += 1;
            if matches!(ch, '.' | '!' | '?' | '\n') {
                cut = Some(i + ch.len_utf8());
                break;
            }
            if chars_seen == max_chars {
                let limit = i + ch.len_utf8();
                let mut soft: Option<usize> = None;
                for (j, c2) in buf[..limit].char_indices().rev() {
                    if matches!(c2, ',' | ';' | ':' | ' ') {
                        soft = Some(j);
                        break;
                    }
                }
                cut = Some(soft.unwrap_or(limit));
                break;
            }
        }
        match cut {
            Some(c) => {
                let sentence = buf[..c].trim().to_string();
                if !sentence.is_empty() {
                    out.push(sentence);
                }
                buf.drain(..c);
            }
            None => break, // no complete sentence yet; wait for more text
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wake_words_strip_and_match() {
        let wake = vec!["ciel".to_string(), "ciel".to_string()];
        assert_eq!(
            strip_wake_words("ciel ciel hello world", &wake),
            ("hello world".into(), true)
        );
        assert_eq!(
            strip_wake_words("CIEL CIEL how are you", &wake),
            ("how are you".into(), true)
        );
        assert_eq!(
            strip_wake_words("oh ciel ciel how is it going", &wake),
            ("how is it going".into(), true)
        );
        assert_eq!(
            strip_wake_words("ciel hello", &wake),
            ("ciel hello".into(), false),
            "partial (single-token) match of a multi-word wake sequence must not fire"
        );
        assert_eq!(
            strip_wake_words("no keyword here", &wake),
            ("no keyword here".into(), false)
        );
        assert_eq!(
            strip_wake_words("ciel ciel", &wake),
            (String::new(), true),
            "bare wake word -> empty remainder"
        );
    }

    #[test]
    fn short_transcript_with_multiword_wake_does_not_panic() {
        let wake = vec!["ciel".to_string(), "ciel".to_string()];
        // Regression: a one-token transcript used to panic on tokens[0..2].
        assert_eq!(strip_wake_words("ciel", &wake), ("ciel".into(), false));
        assert_eq!(
            strip_wake_words("\u{30b7}\u{30fc}\u{30eb}", &wake),
            ("\u{30b7}\u{30fc}\u{30eb}".into(), false)
        );
    }

    #[test]
    fn fuzzy_wake_matches_asr_misspellings() {
        let one = vec!["ciel".to_string()];
        // "Tiel" is one edit from "ciel" (whisper-tiny heard exactly this).
        assert_eq!(
            strip_wake_words("Tiel what time is it", &one),
            ("what time is it".into(), true)
        );
        // ASR split the accented word; fold+merge repairs "si él" -> "siel" ~ "ciel".
        assert_eq!(strip_wake_words("si él", &one), (String::new(), true));
        let two = vec!["ciel".to_string(), "ciel".to_string()];
        assert_eq!(
            strip_wake_words("siel siel hello", &two),
            ("hello".into(), true)
        );
        // "cell" is a deliberate homophone of "ciel" (both pronounced
        // "seel") and now matches by sound-alike folding; "call" and
        // "zero" fold elsewhere and must not match.
        assert_eq!(
            strip_wake_words("cell phone call", &one),
            ("phone call".into(), true)
        );
        assert_eq!(
            strip_wake_words("call me zero", &one),
            ("call me zero".into(), false)
        );
        // A lone "si el" is still too short for the double wake sequence.
        assert_eq!(strip_wake_words("si él", &two), ("si él".into(), false));
    }

    #[test]
    fn fix_leading_wake_replaces_misheard_word() {
        let one = vec!["ciel".to_string()];
        // Whisper homophones observed live: the wake word is always the
        // first token when the KWS gate just fired.
        assert_eq!(fix_leading_wake("zero test", &one), "ciel test");
        assert_eq!(fix_leading_wake("sell one plus one", &one), "ciel one plus one");
        assert_eq!(fix_leading_wake("sibel hello world", &one), "ciel hello world");
        // Already-correct spelling is untouched.
        assert_eq!(fix_leading_wake("ciel hello", &one), "ciel hello");
        // Multi-token wake replaces as many leading tokens as the wake has.
        let two = vec!["ciel".to_string(), "ciel".to_string()];
        assert_eq!(fix_leading_wake("sell zero one plus one", &two), "ciel ciel one plus one");
        // Empty / no-wake-word input is passed through normalized.
        assert_eq!(fix_leading_wake("  ", &one), "");
        assert_eq!(fix_leading_wake("hello there", &[]), "hello there");
    }

    #[test]
    fn wake_words_last_occurrence_wins() {
        let wake = vec!["ciel".to_string()];
        assert_eq!(
            strip_wake_words("ciel first ciel now", &wake),
            ("now".into(), true)
        );
    }

    #[test]
    fn sentences_split_on_punctuation() {
        let got = split_sentences("Hello world. How are you? Fine, very fine!", 80);
        assert_eq!(
            got,
            vec!["Hello world.", "How are you?", "Fine, very fine!"]
        );
    }

    #[test]
    fn sentences_split_on_newline() {
        let got = split_sentences("Line one.\nLine two", 80);
        assert_eq!(got, vec!["Line one.", "Line two"]);
    }

    #[test]
    fn sentences_hard_cap_breaks_at_space() {
        let long = "alpha beta gamma delta epsilon zeta eta theta iota";
        let got = split_sentences(long, 20);
        assert!(got.len() > 1, "long text must be chunked: {got:?}");
        for chunk in &got {
            assert!(chunk.chars().count() <= 21, "chunk too long: {chunk:?}");
        }
        // Rejoining roughly preserves content.
        let rejoined: String = got.iter().map(|s| format!("{s} ")).collect();
        assert!(rejoined.contains("alpha"));
        assert!(rejoined.contains("iota"));
    }

    #[test]
    fn empty_input_no_chunks() {
        assert!(split_sentences("", 80).is_empty());
        assert!(split_sentences("   ", 80).is_empty());
    }

    #[test]
    fn take_complete_incremental() {
        let mut buf = "Hello world. How are".to_string();
        assert_eq!(take_complete(&mut buf, 160), vec!["Hello world."]);
        assert_eq!(buf, " How are");
        buf.push_str(" you?");
        assert_eq!(take_complete(&mut buf, 160), vec!["How are you?"]);
        assert_eq!(buf, "");
        // partial tail stays buffered
        buf.push_str("Unfinish");
        assert!(take_complete(&mut buf, 160).is_empty());
        assert_eq!(buf, "Unfinish");
    }

    #[test]
    fn take_complete_max_chars_cut() {
        let mut buf = "aaaa bbbb cccc dddd eeee ffff gggg".to_string();
        let got = take_complete(&mut buf, 10);
        assert!(!got.is_empty(), "must cut long runs: {got:?}");
        assert!(!buf.is_empty() || got.len() > 1);
        for s in &got {
            assert!(s.chars().count() <= 11, "chunk too long: {s:?}");
        }
    }
}
