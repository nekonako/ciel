//! Pure text helpers: wake-word matching and sentence splitting for streaming TTS.

/// Lowercase + collapse whitespace.
pub fn normalize(s: &str) -> String {
    s.to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Strip a wake-word sequence from anywhere in the transcript.
///
/// Returns `(remainder, matched)`. `remainder` is everything after the last
/// occurrence of the wake sequence, normalized. Matching is token-based so
/// "oh ciel ciel hello" still matches ["ciel", "ciel"].
pub fn strip_wake_words(text: &str, wake_words: &[String]) -> (String, bool) {
    if wake_words.is_empty() {
        return (normalize(text), true);
    }
    let tokens: Vec<String> = normalize(text)
        .split_whitespace()
        .map(String::from)
        .collect();
    let wake: Vec<String> = wake_words.iter().map(|w| normalize(w)).collect();

    // Find the last occurrence of the wake sequence (user may re-say it).
    // Only scan when the transcript is at least as long as the wake sequence;
    // indexing tokens[start..start + wake.len()] panics on shorter input.
    let mut found: Option<usize> = None;
    if tokens.len() >= wake.len() {
        for start in 0..=tokens.len() - wake.len() {
            if tokens[start..start + wake.len()].iter().eq(wake.iter()) {
                found = Some(start);
            }
        }
    }
    match found {
        Some(pos) => {
            let remainder = tokens[pos + wake.len()..].join(" ");
            (remainder, true)
        }
        None => (normalize(text), false),
    }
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
        assert_eq!(strip_wake_words("\u{30b7}\u{30fc}\u{30eb}", &wake), ("\u{30b7}\u{30fc}\u{30eb}".into(), false));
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
