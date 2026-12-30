//! Shared by the models that take long audio in pieces and run several clips at once.

use crate::audio::{self, FeatureCache};
use crate::config::PreprocessorConfig;
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
use ndarray::Array2;
use std::ops::Range;

const SAMPLE_RATE: usize = 16_000;
/// Feature frames (10 ms) per encoder frame.
pub(crate) const SUBSAMPLING: usize = 8;
/// Samples per encoder frame, 80 ms.
const FRAME_SAMPLES: usize = 1280;
/// Longest piece by default. Shorter ones make more mistakes and can lose words at the cuts.
pub(crate) const DEFAULT_CHUNK: usize = 60 * SAMPLE_RATE;
/// Feature frames per second.
const FRAME_RATE: f32 = 100.0;

/// How much one encoder run may take.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Limits {
    pub clips: usize,
    /// Feature frames, padding included.
    pub frames: usize,
}

impl Limits {
    pub(crate) fn new(config: &ExecutionConfig) -> Self {
        Self {
            clips: config.max_batch_size.max(1),
            frames: (config.max_batch_seconds * FRAME_RATE) as usize,
        }
    }

    /// How many clips padded to `frames` go in one run.
    pub(crate) fn clips_of(&self, frames: usize) -> usize {
        (self.frames / frames).clamp(1, self.clips)
    }
}

pub(crate) fn chunk_samples(seconds: f32) -> usize {
    (seconds.max(5.0) * SAMPLE_RATE as f32) as usize
}

/// Features of mono `audio`, in pieces of at most `chunk` samples cut at pauses, each with the
/// encoder frames it covers.
pub(crate) fn split_features(
    audio: &[f32],
    sample_rate: u32,
    chunk: Option<usize>,
    config: &PreprocessorConfig,
    cache: &FeatureCache,
) -> Result<Vec<(Range<usize>, Array2<f32>)>> {
    audio::split_at_pauses(audio, chunk.unwrap_or(audio.len().max(1)), FRAME_SAMPLES)
        .into_iter()
        .map(|range| {
            let frames = range.start / FRAME_SAMPLES..range.end.div_ceil(FRAME_SAMPLES);
            let samples = audio[range].to_vec();
            let features =
                audio::extract_features_with_cache(samples, sample_rate, 1, config, cache)?;
            Ok((frames, features))
        })
        .collect()
}

/// Clips by length, longest first, without the empty ones. A GPU then allocates its biggest
/// buffers once.
pub(crate) fn longest_first(lengths: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..lengths.len()).filter(|&i| lengths[i] > 0).collect();
    order.sort_by_key(|&i| std::cmp::Reverse(lengths[i]));
    order
}

/// Calls `run` on groups of clips of similar length, within `limits`, and returns the result of
/// each clip. `order` comes from [`longest_first`]. If a run fails, only its clips do.
pub(crate) fn in_batches<T>(
    order: &[usize],
    lengths: &[usize],
    limits: Limits,
    mut run: impl FnMut(&[usize]) -> Result<Vec<T>>,
) -> Vec<(usize, Result<T>)> {
    let mut results = Vec::with_capacity(order.len());
    let mut rest = order;
    while let Some(&longest) = rest.first() {
        let fits = limits.clips_of(lengths[longest]);
        let (group, later) = rest.split_at(fits.min(rest.len()));
        rest = later;
        match run(group) {
            Ok(outputs) => results.extend(group.iter().copied().zip(outputs.into_iter().map(Ok))),
            Err(e) => results.extend(group.iter().copied().zip(same_error(e, group.len()))),
        }
    }
    results
}

/// `error` for each of the `clips` in a failed run.
pub(crate) fn same_error<T>(error: Error, clips: usize) -> Vec<Result<T>> {
    if clips == 1 {
        return vec![Err(error)];
    }
    let message = match error {
        Error::Model(message) => message,
        other => other.to_string(),
    };
    (0..clips)
        .map(|_| Err(Error::Model(message.clone())))
        .collect()
}

/// Gives the results of all pieces back to the files they came from. `starts`: the first encoder
/// frame of each piece, per file.
pub(crate) fn regroup<T>(
    starts: Vec<Result<Vec<usize>>>,
    results: Vec<Result<T>>,
) -> Vec<Result<Vec<(usize, T)>>> {
    let mut results = results.into_iter();
    starts
        .into_iter()
        .map(|starts| {
            let starts = starts?;
            // take all of them, so a failed piece doesn't shift the next file's
            let pieces: Vec<_> = results.by_ref().take(starts.len()).collect();
            starts
                .into_iter()
                .zip(pieces)
                .map(|(start, piece)| Ok((start, piece?)))
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn limits(clips: usize, seconds: f32) -> Limits {
        Limits::new(
            &ExecutionConfig::new()
                .with_max_batch_size(clips)
                .with_max_batch_seconds(seconds),
        )
    }

    #[test]
    fn long_clips_go_in_smaller_batches() {
        let lengths = [6000, 500, 0, 3000, 400, 3000];
        let order = longest_first(&lengths);
        assert_eq!(order, [0, 3, 5, 1, 4]);
        let groups = |limits| {
            let mut groups = Vec::new();
            in_batches(&order, &lengths, limits, |group| {
                groups.push(group.to_vec());
                Ok(vec![(); group.len()])
            });
            groups
        };
        assert_eq!(groups(limits(3, 90.0)), [vec![0], vec![3, 5, 1], vec![4]]);
        // a bigger GPU
        assert_eq!(groups(limits(3, 180.0)), [vec![0, 3, 5], vec![1, 4]]);
        // a clip over the limit still runs, alone
        assert_eq!(groups(limits(3, 1.0)).len(), 5);
    }

    #[test]
    fn a_failed_run_only_fails_its_own_clips() {
        let lengths = [10, 9, 8, 7];
        let results = in_batches(&[0, 1, 2, 3], &lengths, limits(2, 90.0), |group| {
            if group[0] == 0 {
                return Err(Error::Model("out of memory".into()));
            }
            Ok(group.to_vec())
        });
        let message = results[0].1.as_ref().unwrap_err().to_string();
        assert_eq!(message, Error::Model("out of memory".into()).to_string());
        let ok: Vec<_> = results.iter().map(|(i, r)| (*i, r.is_ok())).collect();
        assert_eq!(ok, [(0, false), (1, false), (2, true), (3, true)]);
    }

    #[test]
    fn pieces_go_back_to_their_files() {
        let bad = || Error::Model("bad".into());
        let starts = vec![Ok(vec![0, 750]), Err(bad()), Ok(vec![0, 700]), Ok(vec![0])];
        let results = vec![Ok('a'), Ok('b'), Err(bad()), Ok('c'), Ok('d')];
        let files = regroup(starts, results);
        assert_eq!(files[0].as_ref().unwrap(), &[(0, 'a'), (750, 'b')]);
        assert!(files[1].is_err() && files[2].is_err());
        assert_eq!(files[3].as_ref().unwrap(), &[(0, 'd')]);
    }
}
