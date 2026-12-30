//! Batched greedy decoding for the offline transducers, TDT and RNN-T.

use crate::batch::{self, Limits};
use crate::error::Result;
use crate::hotwords::Hotwords;
use ndarray::{Array2, Array3, Axis, s};

/// Clips decoded together when batching. The decoder is small, so it takes more than the encoder.
const DECODE_BATCH: usize = 32;

/// Tokens found in a clip, with the encoder frame and the duration (in frames) of each.
#[derive(Debug, Clone, Default)]
pub(crate) struct Hypothesis {
    pub tokens: Vec<usize>,
    pub frames: Vec<usize>,
    pub durations: Vec<usize>,
}

/// A model with an encoder and a decoder/joint that take several clips at once.
pub(crate) trait Transducer {
    type Clip;

    /// Feature frames of a clip.
    fn frames(clip: &Self::Clip) -> usize;

    fn blank_id(&self) -> usize;

    /// Layers and hidden size of the decoder's LSTM.
    fn lstm_shape(&self) -> (usize, usize);

    fn hotwords(&self) -> Option<(&Hotwords, f32)>;

    /// Encodes clips in one run, padded to the longest. Returns `[encoder_dim, frames]` per clip,
    /// padding removed.
    fn encode(&mut self, clips: &[&Self::Clip]) -> Result<Vec<Array2<f32>>>;

    /// One decoder/joint run for encoder frames `[batch, encoder_dim, 1]`, the last token of each
    /// clip and the LSTM states `[layers, batch, hidden]`. Returns the logits, row by row, and new states.
    /// TDT has the duration logits after the blank, RNN-T has none.
    fn joint(
        &mut self,
        frames: Array3<f32>,
        last_tokens: Vec<i32>,
        state_h: Array3<f32>,
        state_c: Array3<f32>,
    ) -> Result<(Vec<f32>, Array3<f32>, Array3<f32>)>;
}

/// Greedy decoding of `clips`, one result each, in order. Clips of similar length share an
/// encoder run, within `limits`.
pub(crate) fn run<M: Transducer>(
    model: &mut M,
    clips: &[M::Clip],
    limits: Limits,
) -> Vec<Result<Hypothesis>> {
    let mut results: Vec<_> = clips.iter().map(|_| Ok(Hypothesis::default())).collect();
    let lengths: Vec<usize> = clips.iter().map(M::frames).collect();
    let decode_batch = match limits.clips {
        1 => 1,
        clips => clips.max(DECODE_BATCH),
    };
    for wave in batch::longest_first(&lengths).chunks(decode_batch) {
        let (mut ids, mut encoded) = (Vec::new(), Vec::new());
        let encoder_runs = batch::in_batches(wave, &lengths, limits, |group| {
            model.encode(&group.iter().map(|&i| &clips[i]).collect::<Vec<_>>())
        });
        for (i, result) in encoder_runs {
            match result {
                Ok(frames) => {
                    ids.push(i);
                    encoded.push(frames);
                }
                Err(e) => results[i] = Err(e),
            }
        }
        let decoded = match decode(model, &encoded) {
            Ok(found) => found.into_iter().map(Ok).collect(),
            Err(e) => batch::same_error(e, ids.len()),
        };
        for (i, result) in ids.into_iter().zip(decoded) {
            results[i] = result;
        }
    }
    results
}

/// Greedy search over clips `[encoder_dim, frames]`. Each keeps its own frame, token and
/// LSTM state, and leaves the batch when it's done.
fn decode<M: Transducer>(model: &mut M, encoded: &[Array2<f32>]) -> Result<Vec<Hypothesis>> {
    let max_tokens_per_step = 10;
    let blank_id = model.blank_id();
    let clips = encoded.len();

    let mut found = vec![Hypothesis::default(); clips];
    let mut t = vec![0; clips];
    let mut emitted_tokens = vec![0; clips];
    let mut last_tokens = vec![blank_id as i32; clips];
    let mut hotword_states = vec![0; clips];
    let (layers, hidden) = model.lstm_shape();
    let mut state_h = Array3::<f32>::zeros((layers, clips, hidden));
    let mut state_c = Array3::<f32>::zeros((layers, clips, hidden));

    loop {
        let live: Vec<usize> = (0..clips).filter(|&i| t[i] < encoded[i].ncols()).collect();
        let Some(&first) = live.first() else {
            return Ok(found);
        };
        let mut frames = Array3::<f32>::zeros((live.len(), encoded[first].nrows(), 1));
        for (row, &i) in live.iter().enumerate() {
            frames
                .slice_mut(s![row, .., 0])
                .assign(&encoded[i].column(t[i]));
        }
        let (logits, new_h, new_c) = model.joint(
            frames,
            live.iter().map(|&i| last_tokens[i]).collect(),
            state_h.select(Axis(1), &live),
            state_c.select(Axis(1), &live),
        )?;

        let width = logits.len() / live.len();
        for (row, &i) in live.iter().enumerate() {
            let logits = &logits[row * width..(row + 1) * width];
            let (token_id, duration_step) = pick(logits, blank_id + 1);
            let token_id = boost(
                model.hotwords(),
                logits,
                token_id,
                blank_id,
                &mut hotword_states[i],
            );
            if token_id != blank_id {
                found[i].tokens.push(token_id);
                found[i].frames.push(t[i]);
                found[i].durations.push(duration_step);
                last_tokens[i] = token_id as i32;
                emitted_tokens[i] += 1;
                // Update states when we emit a token
                state_h
                    .index_axis_mut(Axis(1), i)
                    .assign(&new_h.index_axis(Axis(1), row));
                state_c
                    .index_axis_mut(Axis(1), i)
                    .assign(&new_c.index_axis(Axis(1), row));
            }
            // When duration > 0, skip frames according to duration prediction
            // Otherwise advance by 1 on blank or when max tokens reached
            if duration_step > 0 {
                t[i] += duration_step;
                emitted_tokens[i] = 0;
            } else if token_id == blank_id || emitted_tokens[i] >= max_tokens_per_step {
                t[i] += 1;
                emitted_tokens[i] = 0;
            }
        }
    }
}

/// The token and the duration a joint output predicts: it holds `vocab_size` token logits
/// followed by the duration logits.
fn pick(logits: &[f32], vocab_size: usize) -> (usize, usize) {
    let argmax = |values: &[f32]| {
        values
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(idx, _)| idx)
    };
    let (vocab_logits, duration_logits) = logits.split_at(vocab_size.min(logits.len()));
    let token_id = argmax(vocab_logits).unwrap_or(vocab_size - 1);
    let duration_step = argmax(duration_logits).unwrap_or(0);
    (token_id, duration_step)
}

/// With hotwords set and `token` not blank, picks the token again with the bonus added.
/// Blank stays blank, as in NeMo.
fn boost(
    hotwords: Option<(&Hotwords, f32)>,
    logits: &[f32],
    token: usize,
    blank: usize,
    state: &mut usize,
) -> usize {
    match hotwords {
        Some((hotwords, alpha)) if token != blank => {
            let non_blank = &logits[..blank.min(logits.len())];
            let (token, next) = hotwords.pick(*state, alpha, non_blank);
            *state = next;
            token
        }
        _ => token,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pick_splits_token_and_duration_logits() {
        // vocabulary of 3, then 2 duration logits
        assert_eq!(pick(&[0.1, 0.9, 0.2, 0.3, 0.7], 3), (1, 1));
        // no duration logits: duration 0
        assert_eq!(pick(&[0.1, 0.2, 0.9], 3), (2, 0));
    }

    /// Scripted model: a clip is its list of (token, duration) per frame, 9 is blank. The LSTM
    /// state counts the tokens so far.
    struct Script;

    impl Transducer for Script {
        type Clip = Vec<(usize, usize)>;

        fn frames(clip: &Self::Clip) -> usize {
            clip.len()
        }

        fn blank_id(&self) -> usize {
            9
        }

        fn lstm_shape(&self) -> (usize, usize) {
            (1, 4)
        }

        fn hotwords(&self) -> Option<(&Hotwords, f32)> {
            None
        }

        fn encode(&mut self, clips: &[&Self::Clip]) -> Result<Vec<Array2<f32>>> {
            Ok(clips
                .iter()
                .map(|c| {
                    Array2::from_shape_fn((2, c.len()), |(row, t)| [c[t].0, c[t].1][row] as f32)
                })
                .collect())
        }

        fn joint(
            &mut self,
            frames: Array3<f32>,
            last_tokens: Vec<i32>,
            state_h: Array3<f32>,
            state_c: Array3<f32>,
        ) -> Result<(Vec<f32>, Array3<f32>, Array3<f32>)> {
            let mut logits = Vec::new();
            for (row, &last) in last_tokens.iter().enumerate() {
                let (token, duration) = (frames[[row, 0, 0]] as i32, frames[[row, 1, 0]] as usize);
                // a second look at the same frame gives blank
                let token = if token == last { 9 } else { token };
                logits.extend((0..10).map(|i| f32::from(u8::from(i == token))));
                logits.extend((0..5).map(|i| f32::from(u8::from(i == duration))));
            }
            Ok((logits, state_h + 1.0, state_c + 1.0))
        }
    }

    #[test]
    fn a_batch_decodes_like_single_clips() {
        let clips = vec![
            vec![(1, 0), (2, 2), (3, 1), (9, 0), (4, 1)],
            vec![(9, 1)],
            vec![],
            vec![
                (5, 0),
                (6, 0),
                (9, 3),
                (7, 0),
                (8, 0),
                (1, 4),
                (2, 0),
                (3, 0),
            ],
        ];
        let limits = |clips| Limits {
            clips,
            frames: 9_000,
        };
        let found: Vec<Hypothesis> = run(&mut Script, &clips, limits(1))
            .into_iter()
            .map(|r| r.unwrap())
            .collect();
        assert_eq!(found[0].tokens, [1, 2, 4]);
        assert_eq!(found[0].frames, [0, 1, 4]);
        assert_eq!(found[0].durations, [0, 2, 1]);
        assert!(found[1].tokens.is_empty() && found[2].tokens.is_empty());
        for max in [2, 8] {
            for (batched, single) in run(&mut Script, &clips, limits(max))
                .into_iter()
                .zip(&found)
            {
                let batched = batched.unwrap();
                assert_eq!(batched.tokens, single.tokens);
                assert_eq!(batched.frames, single.frames);
                assert_eq!(batched.durations, single.durations);
            }
        }
    }
}
