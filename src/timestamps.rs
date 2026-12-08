use crate::decoder::TimedToken;

/// Timestamp output mode for transcription results
///
/// Determines how token-level timestamps are grouped and presented:
/// - `Tokens`: Raw token-level output from the model (most detailed)
/// - `Words`: Tokens grouped into individual words
/// - `Sentences`: Tokens grouped by sentence boundaries (., ?, !)
///
/// # Model-Specific Recommendations
///
/// - **Parakeet CTC (English)**: Use `Words` mode. The CTC model only outputs lowercase
///   alphabet without punctuation, so sentence segmentation is not possible.
/// - **Parakeet TDT (Multilingual)**: Use `Sentences` mode. The TDT model predicts
///   punctuation, enabling natural sentence boundaries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TimestampMode {
    /// Raw token-level timestamps from the model
    #[default]
    Tokens,
    /// Word-level timestamps (groups subword tokens)
    Words,
    /// Sentence-level timestamps (groups by punctuation)
    ///
    /// Note: Only works with models that predict punctuation (e.g., Parakeet TDT).
    /// CTC models don't predict punctuation, so use `Words` mode instead.
    Sentences,
}

/// Convert token timestamps to the requested output mode
///
/// Takes raw token-level timestamps from the model and optionally groups them
/// into words or sentences while preserving the original timing information.
///
/// # Arguments
///
/// * `tokens` - Raw token-level timestamps from model output
/// * `mode` - Desired grouping level (Tokens, Words, or Sentences)
///
/// # Returns
///
/// Vector of TimedToken with timestamps at the requested granularity
pub fn process_timestamps(tokens: &[TimedToken], mode: TimestampMode) -> Vec<TimedToken> {
    match mode {
        TimestampMode::Tokens => tokens.to_vec(),
        TimestampMode::Words => group_by_words(tokens),
        TimestampMode::Sentences => group_by_sentences(tokens),
    }
}

/// Rebuild a flat transcript string from mode-grouped tokens.
///
/// Shared by every timestamped transcribe path so spacing/punctuation rules
/// live in one place:
/// - `Tokens`: concatenate raw SentencePiece pieces and trim.
/// - `Words`: join words with single spaces, attaching standalone punctuation
///   (".", ",", etc.) to the preceding word with no leading space.
/// - `Sentences`: join sentence strings with single spaces.
///
/// Expects `tokens` to already be at the requested granularity (i.e. the output
/// of [`process_timestamps`] for the same `mode`).
pub fn rebuild_text(tokens: &[TimedToken], mode: TimestampMode) -> String {
    match mode {
        TimestampMode::Tokens => tokens
            .iter()
            .map(|t| t.text.as_str())
            .collect::<String>()
            .trim()
            .to_string(),
        TimestampMode::Words => {
            let mut out = String::new();
            for (i, word) in tokens.iter().map(|t| t.text.as_str()).enumerate() {
                let is_standalone_punct = word.len() == 1
                    && word
                        .chars()
                        .all(|c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | ')'));
                if i > 0 && !is_standalone_punct {
                    out.push(' ');
                }
                out.push_str(word);
            }
            out
        }
        TimestampMode::Sentences => tokens
            .iter()
            .map(|t| t.text.as_str())
            .collect::<Vec<_>>()
            .join(" "),
    }
}

// Group tokens into words based on word boundary markers
pub(crate) fn group_by_words(tokens: &[TimedToken]) -> Vec<TimedToken> {
    let Some(last_token) = tokens.last() else {
        return Vec::new();
    };

    let mut words = Vec::new();
    let mut current_word_text = String::new();
    let mut current_word_start = 0.0;

    for (i, token) in tokens.iter().enumerate() {
        // Space-only tokens (from SentencePiece ▁ word boundaries) act as word separators
        // but don't contribute text. Save current word if we hit one.
        if token.text.trim().is_empty() {
            if !current_word_text.is_empty() {
                words.push(TimedToken {
                    text: current_word_text.clone(),
                    start: current_word_start,
                    end: if i > 0 { tokens[i - 1].end } else { token.end },
                });
                current_word_text.clear();
            }
            continue;
        }

        // Check if this starts a new word (SentencePiece uses ▁ or space prefix)
        // Also treat PURE punctuation marks (like ".", ",") as separate words
        // But NOT contractions like "'re" or "'s" or hyphenations like "-two" (ex. twenty-two) which should attach to previous word
        // A "." or "," between digits is part of a number like 3.5 or 1,000.
        let in_number = matches!(token.text.as_str(), "." | ",")
            && current_word_text.ends_with(|c: char| c.is_ascii_digit())
            && tokens
                .get(i + 1)
                .is_some_and(|next| next.text.starts_with(|c: char| c.is_ascii_digit()));
        let is_pure_punctuation = !in_number
            && !token.text.is_empty()
            && token.text.chars().all(|c| c.is_ascii_punctuation());

        // Check if this is a contraction or hyphenation suffix
        // These should NOT start a new word - they attach to the previous word
        let token_without_marker = token.text.trim_start_matches('▁').trim_start_matches(' ');
        let is_contraction = token_without_marker.starts_with('\'');
        let is_hyphenation = token_without_marker.starts_with('-');

        let starts_word =
            (token.text.starts_with('▁') || token.text.starts_with(' ') || is_pure_punctuation)
                && !is_contraction
                && !is_hyphenation
                || i == 0;

        if starts_word && !current_word_text.is_empty() {
            // Save previous word
            words.push(TimedToken {
                text: current_word_text.clone(),
                start: current_word_start,
                end: tokens[i - 1].end,
            });
            current_word_text.clear();
        }

        // Start new word or append to current
        if current_word_text.is_empty() {
            current_word_start = token.start;
        }

        // Add token text, removing word boundary markers
        let token_text = token.text.trim_start_matches('▁').trim_start_matches(' ');
        current_word_text.push_str(token_text);
    }

    // Add final word
    if !current_word_text.is_empty() {
        words.push(TimedToken {
            text: current_word_text,
            start: current_word_start,
            end: last_token.end,
        });
    }

    words
}

// Group words into sentences based on punctuation
fn group_by_sentences(tokens: &[TimedToken]) -> Vec<TimedToken> {
    // First get word-level grouping
    let words = group_by_words(tokens);
    if words.is_empty() {
        return Vec::new();
    }

    let mut sentences = Vec::new();
    let mut current_sentence = Vec::new();

    for word in words {
        // A sentence ends at a word ending in . ? or !, not at one with a period inside (3.5)
        let ends_sentence = word.text.ends_with(['.', '?', '!']);

        current_sentence.push(word);

        if ends_sentence {
            push_sentence(&mut sentences, &current_sentence);
            current_sentence.clear();
        }
    }

    // Add final sentence if exists
    push_sentence(&mut sentences, &current_sentence);

    sentences
}

/// Sentences of `text`, timed by the `words` in them. For models whose words are bits of the
/// transcript but may skip some of it (Cohere drops punctuation and times ja/zh per char).
/// A sentence ends at `.?!` before a space or the end, or at `。？！` anywhere; closing quotes
/// stay with it. A sentence with no timed word joins the one before (or after, if first).
#[cfg(feature = "cohere")]
pub(crate) fn sentences_from_text(text: &str, words: &[TimedToken]) -> Vec<TimedToken> {
    let is_end = |c: char| matches!(c, '.' | '?' | '!' | '。' | '？' | '！');
    let is_cjk_end = |c: char| matches!(c, '。' | '？' | '！');
    let is_closer = |c: char| matches!(c, '"' | '\'' | ')' | '”' | '’' | '」' | '』' | '）');

    // byte ranges of the sentences
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut ranges = Vec::new();
    let (mut start, mut i) = (0, 0);
    while i < chars.len() {
        if !is_end(chars[i].1) {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < chars.len() && (is_end(chars[j].1) || is_closer(chars[j].1)) {
            j += 1;
        }
        let cut = chars.get(j).map_or(text.len(), |&(at, _)| at);
        let cjk = chars[i..j].iter().any(|&(_, c)| is_cjk_end(c));
        if cjk || chars.get(j).is_none_or(|&(_, c)| c.is_whitespace()) {
            ranges.push(start..cut);
            start = cut;
        }
        i = j;
    }
    if !text[start..].trim().is_empty() {
        ranges.push(start..text.len());
    }

    // time each sentence by the words found in it, in order
    let mut times: Vec<Option<(f32, f32)>> = vec![None; ranges.len()];
    let (mut cursor, mut sentence) = (0, 0);
    for word in words {
        let Some(at) = text[cursor..].find(word.text.as_str()) else {
            continue;
        };
        let at = cursor + at;
        cursor = at + word.text.len();
        while ranges[sentence].end <= at && sentence + 1 < ranges.len() {
            sentence += 1;
        }
        times[sentence].get_or_insert((word.start, word.end)).1 = word.end;
    }

    // glue untimed sentences to a neighbour
    let mut timed: Vec<(std::ops::Range<usize>, (f32, f32))> = Vec::new();
    let mut carry = None;
    for (range, time) in ranges.into_iter().zip(times) {
        match (time, timed.last_mut()) {
            (Some(time), _) => timed.push((carry.take().unwrap_or(range.start)..range.end, time)),
            (None, Some(last)) => last.0.end = range.end,
            (None, None) => {
                carry.get_or_insert(range.start);
            }
        }
    }
    timed
        .into_iter()
        .map(|(range, (start, end))| TimedToken {
            text: text[range].trim().to_string(),
            start,
            end,
        })
        .collect()
}

// Append `words` to `sentences` as a single formatted sentence
fn push_sentence(sentences: &mut Vec<TimedToken>, words: &[TimedToken]) {
    let (Some(first), Some(last)) = (words.first(), words.last()) else {
        return;
    };

    let text = format_sentence(words);
    if !text.is_empty() {
        sentences.push(TimedToken {
            text,
            start: first.start,
            end: last.end,
        });
    }
}

// Join words with punctuation spacing
fn format_sentence(words: &[TimedToken]) -> String {
    let result: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();

    // Join words, but don't add space before certain punctuation
    let mut output = String::new();
    for (i, word) in result.iter().enumerate() {
        // Check if this word is standalone punctuation that shouldn't have space before it
        // Contractions like "'re" or "'s" should have spaces before them
        let is_standalone_punct = word.len() == 1
            && word
                .chars()
                .all(|c| matches!(c, '.' | ',' | '!' | '?' | ';' | ':' | ')'));

        if i > 0 && !is_standalone_punct {
            output.push(' ');
        }
        output.push_str(word);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_word_grouping() {
        let tokens = vec![
            TimedToken {
                text: "▁Hello".to_string(),
                start: 0.0,
                end: 0.5,
            },
            TimedToken {
                text: "▁world".to_string(),
                start: 0.5,
                end: 1.0,
            },
        ];

        let words = group_by_words(&tokens);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "Hello");
        assert_eq!(words[1].text, "world");
    }

    #[test]
    fn test_word_grouping_with_hyphenated_word() {
        let tokens = vec![
            TimedToken {
                text: "▁twenty".to_string(),
                start: 0.0,
                end: 0.3,
            },
            TimedToken {
                text: "-two".to_string(),
                start: 0.3,
                end: 0.6,
            },
            TimedToken {
                text: "▁apples".to_string(),
                start: 0.6,
                end: 1.0,
            },
        ];

        let words = group_by_words(&tokens);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "twenty-two");
        assert_eq!(words[1].text, "apples");
        assert_eq!(words[0].start, 0.0);
        assert_eq!(words[0].end, 0.6);
        assert_eq!(words[1].start, 0.6);
        assert_eq!(words[1].end, 1.0);
    }

    #[test]
    fn test_sentence_grouping() {
        let tokens = vec![
            TimedToken {
                text: "▁Hello".to_string(),
                start: 0.0,
                end: 0.5,
            },
            TimedToken {
                text: "▁world".to_string(),
                start: 0.5,
                end: 1.0,
            },
            TimedToken {
                text: ".".to_string(),
                start: 1.0,
                end: 1.1,
            },
        ];

        let sentences = group_by_sentences(&tokens);
        assert_eq!(sentences.len(), 1);
        assert_eq!(sentences[0].text, "Hello world.");
        assert_eq!(sentences[0].start, 0.0);
        assert_eq!(sentences[0].end, 1.1);
    }

    #[test]
    fn test_repetition_preservation() {
        let words = vec![
            TimedToken {
                text: "uh".to_string(),
                start: 0.0,
                end: 0.5,
            },
            TimedToken {
                text: "uh".to_string(),
                start: 0.5,
                end: 1.0,
            },
            TimedToken {
                text: "hello".to_string(),
                start: 1.0,
                end: 1.5,
            },
        ];

        let result = format_sentence(&words);
        assert_eq!(result, "uh uh hello");
    }

    #[test]
    fn test_sentences_keep_decimals() {
        let tokens: Vec<TimedToken> = "▁It|▁costs|▁|3|.|5|▁dollars|.|▁Really|?|▁In|▁|2|0|1|9|."
            .split('|')
            .enumerate()
            .map(|(i, t)| TimedToken {
                text: t.to_string(),
                start: i as f32,
                end: i as f32 + 1.0,
            })
            .collect();
        let sentences: Vec<String> = group_by_sentences(&tokens)
            .into_iter()
            .map(|s| s.text)
            .collect();
        assert_eq!(sentences, ["It costs 3.5 dollars.", "Really?", "In 2019."]);
    }

    #[test]
    fn test_word_grouping_keeps_repeated_words() {
        let tokens: Vec<TimedToken> = ["▁the", "▁the", "▁thing"]
            .iter()
            .enumerate()
            .map(|(i, t)| TimedToken {
                text: t.to_string(),
                start: i as f32,
                end: i as f32 + 1.0,
            })
            .collect();
        let words = group_by_words(&tokens);
        let texts: Vec<&str> = words.iter().map(|w| w.text.as_str()).collect();
        assert_eq!(texts, ["the", "the", "thing"]);
    }

    #[test]
    fn test_space_token_separates_words_from_digits() {
        // Simulates "like 100" tokenized as [" like", " ", "1", "0", "0"]
        // The space-only token should act as word boundary
        let tokens = vec![
            TimedToken {
                text: " like".to_string(),
                start: 0.0,
                end: 0.5,
            },
            TimedToken {
                text: " ".to_string(), // Space-only token from ▁
                start: 0.5,
                end: 0.5,
            },
            TimedToken {
                text: "1".to_string(),
                start: 0.5,
                end: 0.6,
            },
            TimedToken {
                text: "0".to_string(),
                start: 0.6,
                end: 0.7,
            },
            TimedToken {
                text: "0".to_string(),
                start: 0.7,
                end: 0.8,
            },
        ];

        let words = group_by_words(&tokens);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].text, "like");
        assert_eq!(words[1].text, "100");

        // Also test sentence formatting
        let sentence = format_sentence(&words);
        assert_eq!(sentence, "like 100");
    }

    #[cfg(feature = "cohere")]
    fn timed(words: &[&str]) -> Vec<TimedToken> {
        words
            .iter()
            .enumerate()
            .map(|(i, w)| TimedToken {
                text: w.to_string(),
                start: i as f32,
                end: i as f32 + 0.5,
            })
            .collect()
    }

    #[cfg(feature = "cohere")]
    fn sentences(text: &str, words: &[&str]) -> Vec<(String, f32, f32)> {
        sentences_from_text(text, &timed(words))
            .into_iter()
            .map(|s| (s.text, s.start, s.end))
            .collect()
    }

    #[cfg(feature = "cohere")]
    #[test]
    fn sentences_from_text_splits_on_ends() {
        let text = "It costs 3.5 dollars. Really?! He said \"yes.\" Ok";
        let words = [
            "It", "costs", "3.5", "dollars.", "Really?!", "He", "said", "\"yes.\"", "Ok",
        ];
        assert_eq!(
            sentences(text, &words),
            [
                ("It costs 3.5 dollars.".into(), 0.0, 3.5),
                ("Really?!".into(), 4.0, 4.5),
                ("He said \"yes.\"".into(), 5.0, 7.5),
                ("Ok".into(), 8.0, 8.5),
            ]
        );
    }

    #[cfg(feature = "cohere")]
    #[test]
    fn sentences_from_text_cjk_and_untimed() {
        // punctuation and some chars have no word; "好。" has none at all
        let text = "很多人。他们有羽毛,会飞。好。";
        let words = ["很", "多", "他", "们", "羽", "飞"];
        assert_eq!(
            sentences(text, &words),
            [
                ("很多人。".into(), 0.0, 1.5),
                ("他们有羽毛,会飞。好。".into(), 2.0, 5.5),
            ]
        );
        assert!(sentences_from_text("", &[]).is_empty());
        assert_eq!(
            sentences("嗯。你好。", &["你", "好"]),
            [("嗯。你好。".into(), 0.0, 1.5)]
        );
    }
}
