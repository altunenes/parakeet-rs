//! Word timestamps for Cohere Transcribe 2.0, ported from transformers'
//! `CohereAsrV2Processor.align_word_timestamps`.
//!
//! The alignment head gives, per chunk:
//! - CTC logits per encoder frame (80 ms), over `alignment_tokenizer.json` + blank
//! - word start/end logits per spectrogram frame (10 ms)
//!
//! Words are mapped to CTC labels and force-aligned (Viterbi, like torchaudio's
//! `forced_align`), then a DP snaps each start/end to the best nearby 10 ms frame.

use crate::error::{Error, Result};
use crate::tensor_utils::log_softmax;
use ndarray::ArrayView2;
use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
use tokenizers::{
    Decoder, NormalizedString, Normalizer, OffsetReferential, OffsetType, PreTokenizedString,
    PreTokenizer, Tokenizer,
};

/// Spectrogram frames per encoder frame.
const SUBSAMPLING: usize = 8;
/// The processor's `word_boundary_window_frames`, `word_boundary_penalty` and
/// `word_boundary_min_duration_frames`.
const BOUNDARY_WINDOW: f64 = 48.0;
const BOUNDARY_PENALTY: f64 = 0.05;
const BOUNDARY_MIN_DURATION: i64 = 6;
/// The word start marker, which is also the blank of the CTC head.
const WORD_START: &str = "\u{2581}";

/// A word with its start and end in spectrogram frames of its chunk.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TimedWord {
    pub(crate) text: String,
    pub(crate) start: usize,
    pub(crate) end: usize,
}

/// The vocabulary of the CTC head.
pub(crate) struct Aligner {
    tokenizer: Tokenizer,
    blank: u32,
}

impl Aligner {
    pub(crate) fn new(tokenizer: Tokenizer) -> Result<Self> {
        let blank = tokenizer.token_to_id(WORD_START).ok_or_else(|| {
            Error::Tokenizer(format!("alignment tokenizer has no {WORD_START} token"))
        })?;
        Ok(Self { tokenizer, blank })
    }

    /// Times the words of one chunk's `text`. `timestamp_logits` is `[encoder frames, classes]`,
    /// `boundary_logits` `[frames, 2]`. With `no_space` (ja/zh) each token is a word.
    /// Punctuation-only words are skipped, and nothing is timed if the chunk is too short for
    /// its labels.
    pub(crate) fn time_words(
        &self,
        transcript_tokenizer: &Tokenizer,
        text: &str,
        no_space: bool,
        timestamp_logits: ArrayView2<f32>,
        boundary_logits: ArrayView2<f32>,
        frames: usize,
    ) -> Result<Vec<TimedWord>> {
        let mut words = Vec::new();
        for word in split_words(transcript_tokenizer, text, no_space)? {
            let labels = self.labels(&word)?;
            words.push((word, labels));
        }
        let labels: Vec<u32> = words.iter().flat_map(|(_, l)| l.iter().copied()).collect();
        if labels.is_empty() {
            return Ok(Vec::new());
        }
        let repeats = labels.windows(2).filter(|w| w[0] == w[1]).count();
        let encoder_frames = frames.div_ceil(SUBSAMPLING).min(timestamp_logits.nrows());
        // needs a frame per label plus one between repeats; fast speech splits frames in two
        let Some(split) = [1, 2]
            .into_iter()
            .find(|parts| encoder_frames * parts >= labels.len() + repeats)
        else {
            return Ok(Vec::new());
        };
        let mut log_probs = Vec::with_capacity(encoder_frames * split);
        for row in timestamp_logits.rows().into_iter().take(encoder_frames) {
            let row = log_softmax(row.iter().copied());
            for _ in 0..split {
                log_probs.push(row.clone());
            }
        }
        let path = forced_align(&log_probs, &labels, self.blank as usize);
        let step = SUBSAMPLING / split;
        let mut spans = merge_tokens(&path, self.blank as usize)
            .into_iter()
            .map(|(start, end)| (start * step, end * step));

        // each word from its first label's start to its last label's end
        let mut anchors = Vec::new();
        for (word, word_labels) in words {
            let word_spans: Vec<_> = spans.by_ref().take(word_labels.len()).collect();
            if let (Some(first), Some(last)) = (word_spans.first(), word_spans.last()) {
                anchors.push((word, first.0, last.1));
            }
        }

        // log-sigmoid start/end scores per frame, last row repeated so the last word can end there
        let rows = frames.min(boundary_logits.nrows());
        let mut start_scores: Vec<f64> = (0..rows)
            .map(|r| f64::from(log_sigmoid(boundary_logits[[r, 0]])))
            .collect();
        let mut end_scores: Vec<f64> = (0..rows)
            .map(|r| f64::from(log_sigmoid(boundary_logits[[r, 1]])))
            .collect();
        if let (Some(&s), Some(&e)) = (start_scores.last(), end_scores.last()) {
            start_scores.push(s);
            end_scores.push(e);
        }
        let placed = place_word_boundaries(
            &start_scores,
            &end_scores,
            &anchors
                .iter()
                .map(|&(_, s, e)| (s as f64, e as f64))
                .collect::<Vec<_>>(),
        );
        Ok(match placed {
            Some(boundaries) => anchors
                .into_iter()
                .zip(boundaries)
                .map(|((text, _, _), (start, end))| TimedWord { text, start, end })
                .collect(),
            // no valid placement: fall back to the CTC times, ends capped at the audio end
            None => anchors
                .into_iter()
                .map(|(text, start, end)| TimedWord {
                    text,
                    start,
                    end: end.min(frames),
                })
                .collect(),
        })
    }

    /// The CTC labels of a word: NFKC, case folded, without the blank.
    fn labels(&self, word: &str) -> Result<Vec<u32>> {
        let mut normalized = NormalizedString::from(word);
        normalized.nfkc();
        let folded = case_fold(normalized.get());
        let encoding = self
            .tokenizer
            .encode(folded, false)
            .map_err(|e| Error::Tokenizer(format!("alignment tokenizer: {e}")))?;
        Ok(encoding
            .get_ids()
            .iter()
            .copied()
            .filter(|&id| id != self.blank)
            .collect())
    }
}

/// Splits `text` into words like transformers' `_split_words`: tokens with `no_space`, else the
/// normalized text split at each `▁`. Each piece is detokenized on its own.
fn split_words(tokenizer: &Tokenizer, text: &str, no_space: bool) -> Result<Vec<String>> {
    let err = |e| Error::Tokenizer(format!("splitting words: {e}"));
    let pieces: Vec<String> = if no_space {
        tokenizer
            .encode(text, false)
            .map_err(err)?
            .get_tokens()
            .to_vec()
    } else {
        let mut normalized = NormalizedString::from(text);
        if let Some(normalizer) = tokenizer.get_normalizer() {
            normalizer.normalize(&mut normalized).map_err(err)?;
        }
        let mut pretokenized = PreTokenizedString::from(normalized);
        Metaspace::new('\u{2581}', PrependScheme::Never, true)
            .pre_tokenize(&mut pretokenized)
            .map_err(err)?;
        pretokenized
            .get_splits(OffsetReferential::Normalized, OffsetType::Char)
            .into_iter()
            .map(|(piece, _, _)| piece.to_string())
            .collect()
    };
    match tokenizer.get_decoder() {
        Some(decoder) => pieces
            .into_iter()
            .map(|piece| decoder.decode(vec![piece]).map_err(err))
            .collect(),
        None => Ok(pieces),
    }
}

/// Python's `str.casefold` where it differs from lowercase in our languages: ß and final
/// sigma. Not covered: polytonic Greek and a few rare Latin letters.
fn case_fold(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            'ß' | 'ẞ' => folded.push_str("ss"),
            'ς' => folded.push('σ'),
            _ => folded.extend(c.to_lowercase()),
        }
    }
    folded
}

/// `log(sigmoid(x))` without overflow.
fn log_sigmoid(x: f32) -> f32 {
    x.min(0.0) - (-x.abs()).exp().ln_1p()
}

/// Best CTC path of `labels` over `log_probs` (`[frames][classes]`): the class per frame.
/// Viterbi with torchaudio's `forced_align` comparisons, ties included. The caller makes sure
/// there are enough frames.
fn forced_align(log_probs: &[Vec<f32>], labels: &[u32], blank: usize) -> Vec<usize> {
    let frames = log_probs.len();
    let states = 2 * labels.len() + 1;
    let class = |state: usize| {
        if state.is_multiple_of(2) {
            blank
        } else {
            labels[state / 2] as usize
        }
    };
    // a label can skip the blank before it unless it repeats the previous label
    let can_skip =
        |state: usize| state % 2 == 1 && state != 1 && labels[state / 2] != labels[state / 2 - 1];

    let mut alpha = vec![f32::NEG_INFINITY; states];
    alpha[0] = log_probs[0][blank];
    if states > 1 {
        alpha[1] = log_probs[0][class(1)];
    }
    let mut back = vec![vec![0u8; states]; frames];
    for t in 1..frames {
        let previous = alpha.clone();
        for s in 0..states {
            let stay = previous[s];
            let advance = if s > 0 {
                previous[s - 1]
            } else {
                f32::NEG_INFINITY
            };
            let skip = if can_skip(s) {
                previous[s - 2]
            } else {
                f32::NEG_INFINITY
            };
            let (best, from) = if skip > advance && skip > stay {
                (skip, 2)
            } else if advance > stay && advance > skip {
                (advance, 1)
            } else {
                (stay, 0)
            };
            alpha[s] = best + log_probs[t][class(s)];
            back[t][s] = from;
        }
    }
    // end on the last label or on the blank after it
    let mut state = if states == 1 || alpha[states - 1] > alpha[states - 2] {
        states - 1
    } else {
        states - 2
    };
    let mut path = vec![0; frames];
    for t in (0..frames).rev() {
        path[t] = class(state);
        state -= back[t][state] as usize;
    }
    path
}

/// `[start, end)` frames of each label in a CTC path, blanks dropped (torchaudio's
/// `merge_tokens`).
fn merge_tokens(path: &[usize], blank: usize) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start = 0;
    for t in 1..=path.len() {
        if t == path.len() || path[t] != path[start] {
            if path[start] != blank {
                spans.push((start, t));
            }
            start = t;
        }
    }
    spans
}

/// The positions one boundary can take in [`place_word_boundaries`].
struct Window {
    /// First position.
    start: i64,
    values: Vec<f64>,
    /// Running maximum of `values`, and where it is (the latest among equal values).
    best: Vec<f64>,
    best_index: Vec<usize>,
}

/// transformers' `_place_word_boundaries`: picks `start_1 < end_1 <= start_2 < ...` to maximize
/// the boundary scores minus [`BOUNDARY_PENALTY`] per frame off the anchor. Each word is at
/// least [`BOUNDARY_MIN_DURATION`] frames, each boundary within [`BOUNDARY_WINDOW`] of its
/// anchor. `None` if that's impossible.
fn place_word_boundaries(
    start_scores: &[f64],
    end_scores: &[f64],
    anchors: &[(f64, f64)],
) -> Option<Vec<(usize, usize)>> {
    if anchors.is_empty() {
        return Some(Vec::new());
    }
    const UNREACHABLE: f64 = -1e18;
    let positions = start_scores.len() as i64;
    // the positions of the previous boundary
    let mut previous: Option<Window> = None;
    let mut backpointers: Vec<Option<(i64, Vec<usize>)>> = Vec::new();
    for boundary in 0..2 * anchors.len() {
        let anchor = if boundary % 2 == 0 {
            anchors[boundary / 2].0
        } else {
            anchors[boundary / 2].1
        };
        let low = ((anchor - BOUNDARY_WINDOW).floor() as i64).max(0);
        let high = ((anchor + BOUNDARY_WINDOW).ceil() as i64).min(positions - 1);
        if low > high {
            return None;
        }
        let scores_of = if boundary % 2 == 0 {
            start_scores
        } else {
            end_scores
        };
        let scores: Vec<f64> = (low..=high)
            .map(|p| scores_of[p as usize] - BOUNDARY_PENALTY * (p as f64 - anchor).abs())
            .collect();
        let values: Vec<f64> = match &previous {
            None => {
                backpointers.push(None);
                scores
            }
            Some(window) => {
                // an end comes at least the minimum duration after its start, a start no
                // earlier than the previous end
                let gap = if boundary % 2 == 1 {
                    BOUNDARY_MIN_DURATION
                } else {
                    0
                };
                let last = window.start + window.values.len() as i64 - 1;
                let mut values = Vec::with_capacity(scores.len());
                let mut pointers = Vec::with_capacity(scores.len());
                for (k, score) in scores.into_iter().enumerate() {
                    let latest = (low + k as i64 - gap).min(last) - window.start;
                    if latest >= 0 {
                        let best = window.best[latest as usize];
                        values.push(if best > UNREACHABLE / 2.0 {
                            score + best
                        } else {
                            UNREACHABLE
                        });
                        pointers.push(window.best_index[latest as usize]);
                    } else {
                        values.push(UNREACHABLE);
                        pointers.push(0);
                    }
                }
                backpointers.push(Some((window.start, pointers)));
                values
            }
        };
        if values.iter().copied().fold(f64::NEG_INFINITY, f64::max) < UNREACHABLE / 2.0 {
            return None;
        }
        let mut best = Vec::with_capacity(values.len());
        let mut index = Vec::with_capacity(values.len());
        for (k, &value) in values.iter().enumerate() {
            let (running, at) = match (best.last(), index.last()) {
                (Some(&b), Some(&i)) if b > value => (b, i),
                _ => (value, k),
            };
            best.push(running);
            index.push(at);
        }
        previous = Some(Window {
            start: low,
            values,
            best,
            best_index: index,
        });
    }

    let Window {
        start: window_start,
        values,
        ..
    } = previous?;
    // the first position of the maximum, as numpy's argmax
    let mut top = 0;
    for (k, &value) in values.iter().enumerate() {
        if value > values[top] {
            top = k;
        }
    }
    let mut position = window_start + top as i64;
    let mut window_start = window_start;
    let mut path = vec![position as usize];
    for boundary in (1..2 * anchors.len()).rev() {
        let (start, pointers) = backpointers[boundary].as_ref()?;
        position = start + pointers[(position - window_start) as usize] as i64;
        window_start = *start;
        path.push(position as usize);
    }
    path.reverse();
    Some(path.chunks(2).map(|pair| (pair[0], pair[1])).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn forced_align_follows_the_likeliest_frames() {
        // classes 0 and 1 are labels, 2 the blank
        let frame = |c: usize| {
            let mut row = vec![-10.0f32; 3];
            row[c] = 0.0;
            row
        };
        let log_probs: Vec<_> = [2, 0, 0, 2, 1, 2].into_iter().map(frame).collect();
        let path = forced_align(&log_probs, &[0, 1], 2);
        assert_eq!(path, vec![2, 0, 0, 2, 1, 2]);
        assert_eq!(merge_tokens(&path, 2), vec![(1, 3), (4, 5)]);
    }

    #[test]
    fn repeated_labels_get_a_blank_between_them() {
        let log_probs = vec![vec![0.0f32, -1.0]; 3];
        let path = forced_align(&log_probs, &[0, 0], 1);
        assert_eq!(merge_tokens(&path, 1), vec![(0, 1), (2, 3)]);
    }

    #[test]
    fn boundaries_keep_words_in_order_and_long_enough() {
        let scores = vec![0.0; 100];
        // overlapping anchors are pulled apart, each word at least 6 frames long
        let placed = place_word_boundaries(&scores, &scores, &[(10.0, 20.0), (18.0, 30.0)]);
        let placed = placed.unwrap();
        assert!(placed[0].1 <= placed[1].0);
        assert!(
            placed
                .iter()
                .all(|&(s, e)| e as i64 - s as i64 >= BOUNDARY_MIN_DURATION)
        );
        // anchors far past the last frame can't be placed
        assert_eq!(
            place_word_boundaries(&scores, &scores, &[(500.0, 600.0)]),
            None
        );
    }

    #[test]
    fn case_fold_matches_python_for_german_and_greek() {
        assert_eq!(case_fold("Straße"), "strasse");
        assert_eq!(case_fold("ΛΌΓΟΣ λόγος"), "λόγοσ λόγοσ");
    }
}
