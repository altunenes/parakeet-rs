use crate::audio::{self, FeatureCache};
use crate::batch;
use crate::config::PreprocessorConfig;
use crate::decoder::TranscriptionResult;
use crate::decoder_tdt::ParakeetTDTDecoder;
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
use crate::hotwords::Hotwords;
use crate::model_tdt::{stretch, Clip, ParakeetTDTModel};
use crate::nemotron::SentencePieceVocab;
use crate::timestamps::{process_timestamps, rebuild_text, TimestampMode};
use crate::transcriber::Transcriber;
use crate::transducer::Hypothesis;
use crate::vocab::Vocabulary;
use std::path::{Path, PathBuf};

/// Mono audio to transcribe.
pub(crate) struct Job {
    pub audio: Vec<f32>,
    /// Multitalker only: (speaker, everyone else) activity over the audio.
    pub targets: Option<(Vec<f32>, Vec<f32>)>,
}

/// Parakeet TDT model for multilingual ASR
pub struct ParakeetTDT {
    model: ParakeetTDTModel,
    decoder: ParakeetTDTDecoder,
    preprocessor_config: PreprocessorConfig,
    feature_cache: FeatureCache,
    model_dir: PathBuf,
    /// Longest piece the encoder gets, in samples. `None`: any length.
    chunk: Option<usize>,
    speaker_targets: Option<(Vec<f32>, Vec<f32>)>,
}

impl ParakeetTDT {
    /// Load Parakeet TDT model from path with optional configuration.
    ///
    /// # Arguments
    /// * `path` - Directory containing encoder-model.onnx, decoder_joint-model.onnx, and vocab.txt
    /// * `config` - Optional execution configuration (defaults to CPU if None)
    ///
    /// With a burn GPU provider (e.g. [`ExecutionProvider::BurnWgpu`](crate::ExecutionProvider))
    /// the encoder runs on the GPU and the decoder/joint, which runs once per token, on burn's CPU
    /// backend: a GPU round trip per token costs more than the step itself. Use
    /// [`from_pretrained_with_joint_config`](Self::from_pretrained_with_joint_config) to choose.
    pub fn from_pretrained<P: AsRef<Path>>(
        path: P,
        config: Option<ExecutionConfig>,
    ) -> Result<Self> {
        let mut joint_config = config.clone();
        if let Some(c) = joint_config.as_mut() {
            c.execution_provider = c.execution_provider.per_token_provider();
        }
        Self::from_pretrained_with_joint_config(path, config, joint_config)
    }

    /// Load Parakeet TDT model from path, running the decoder/joint graph under its own execution
    /// configuration.
    ///
    /// The encoder and the decoder/joint are separate ONNX graphs and do not have to run on the
    /// same execution provider. Splitting them matters when a provider can take one graph and not
    /// the other, and the joint runs once per token, so where it runs is a decision of its own.
    ///
    /// # Arguments
    /// * `path` - Directory containing encoder-model.onnx, decoder_joint-model.onnx, and vocab.txt
    /// * `config` - Optional execution configuration for the encoder (defaults to CPU if None)
    /// * `joint_config` - Optional execution configuration for the decoder/joint (defaults to CPU
    ///   if None)
    pub fn from_pretrained_with_joint_config<P: AsRef<Path>>(
        path: P,
        config: Option<ExecutionConfig>,
        joint_config: Option<ExecutionConfig>,
    ) -> Result<Self> {
        let path = path.as_ref();

        if !path.is_dir() {
            return Err(Error::Config(format!(
                "TDT model path must be a directory: {}",
                path.display()
            )));
        }

        let vocab_path = path.join("vocab.txt");
        if !vocab_path.exists() {
            return Err(Error::Config(format!(
                "vocab.txt not found in {}",
                path.display()
            )));
        }

        // TDT-specific preprocessor config (128 features instead of 80)
        let preprocessor_config = PreprocessorConfig {
            feature_extractor_type: "ParakeetFeatureExtractor".to_string(),
            feature_size: 128,
            hop_length: 160,
            n_fft: 512,
            padding_side: "right".to_string(),
            padding_value: 0.0,
            preemphasis: 0.97,
            processor_class: "ParakeetProcessor".to_string(),
            return_attention_mask: true,
            sampling_rate: 16000,
            win_length: 400,
        };

        let exec_config = config.unwrap_or_default();
        let joint_exec_config = joint_config.unwrap_or_else(|| {
            #[allow(unused_mut)]
            let mut joint = ExecutionConfig::default();
            #[cfg(feature = "ort")]
            {
                joint.environment = exec_config.environment.clone();
            }
            joint
        });

        // Load vocab first to get the actual vocabulary size
        let vocab = Vocabulary::from_file(&vocab_path)?;
        let vocab_size = vocab.size();

        let model = ParakeetTDTModel::from_pretrained_with_configs(
            path,
            exec_config,
            joint_exec_config,
            vocab_size,
        )?;
        let decoder = ParakeetTDTDecoder::from_vocab(vocab);
        let feature_cache = FeatureCache::from_config(&preprocessor_config);

        Ok(Self {
            model,
            decoder,
            preprocessor_config,
            feature_cache,
            model_dir: path.to_path_buf(),
            chunk: Some(batch::DEFAULT_CHUNK),
            speaker_targets: None,
        })
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    pub fn preprocessor_config(&self) -> &PreprocessorConfig {
        &self.preprocessor_config
    }

    /// Longer audio is cut at pauses into pieces of up to `seconds` (default 60, at least 5) and
    /// joined back. `None` gives the encoder the whole audio: more context, but memory grows fast
    /// and it stops working at about 4 to 5 minutes.
    pub fn set_chunk_seconds(&mut self, seconds: Option<f32>) {
        self.chunk = seconds.map(batch::chunk_samples);
    }

    /// Words or phrases the model should prefer, like names. Casing doesn't matter. `alpha`
    /// sets how strong the boost is, and an empty list turns it off.
    ///
    /// A good start is `alpha` 1.5 for up to about 100 phrases and 1.0 for about 1000.
    /// Above 2, normal words start to get replaced by phrases.
    ///
    /// The boost only changes which token is written. It doesn't change when the model
    /// writes one.
    pub fn set_hotwords(&mut self, phrases: &[&str], alpha: f32) {
        let vocab = self.decoder.vocab();
        let blank = vocab._blank_id.min(vocab.size());
        let vocab = SentencePieceVocab::from_bpe_pieces(vocab.id_to_token[..blank].to_vec());
        let hotwords = Hotwords::from_phrases(phrases, &vocab);
        self.model.set_hotwords(hotwords.map(|h| (h, alpha)));
    }

    /// Multitalker TDT only: (speaker, everyone else) activity per 80 ms for the next
    /// transcription. `None` hears everyone; exports with a `speaker_gate` input then run
    /// exactly as the base model.
    pub fn set_speaker_targets(&mut self, targets: Option<(Vec<f32>, Vec<f32>)>) {
        self.speaker_targets = targets;
    }

    /// Multitalker TDT: whether `set_speaker_targets(None)` runs exactly the base model.
    pub fn has_speaker_gate(&self) -> bool {
        self.model.has_speaker_gate()
    }

    /// Transcribes `jobs`, one result each, in order. Audio over `chunk` samples is split, and
    /// the pieces of all jobs are batched together.
    pub(crate) fn transcribe_jobs(
        &mut self,
        jobs: Vec<Job>,
        sample_rate: u32,
        chunk: Option<usize>,
        mode: TimestampMode,
    ) -> Vec<Result<TranscriptionResult>> {
        let mut clips = Vec::new();
        let starts = jobs
            .into_iter()
            .map(|job| {
                let pieces = self.clips(job, sample_rate, chunk)?;
                let (starts, pieces): (Vec<_>, Vec<_>) = pieces.into_iter().unzip();
                clips.extend(pieces);
                Ok(starts)
            })
            .collect();
        batch::regroup(starts, self.model.run(&clips))
            .into_iter()
            .map(|pieces| {
                let mut whole = Hypothesis::default();
                for (start, piece) in pieces? {
                    whole.tokens.extend(piece.tokens);
                    whole.frames.extend(piece.frames.iter().map(|f| f + start));
                    whole.durations.extend(piece.durations);
                }
                self.to_text(&whole, mode)
            })
            .collect()
    }

    /// The clips of a job, each with its first encoder frame.
    fn clips(
        &self,
        job: Job,
        sample_rate: u32,
        chunk: Option<usize>,
    ) -> Result<Vec<(usize, Clip)>> {
        let Job { audio, targets } = job;
        let (config, cache) = (&self.preprocessor_config, &self.feature_cache);
        let pieces = batch::split_features(&audio, sample_rate, chunk, config, cache)?;
        let total = pieces.last().map_or(0, |(frames, _)| frames.end);
        let targets =
            targets.map(|(speaker, others)| (stretch(&speaker, total), stretch(&others, total)));
        Ok(pieces
            .into_iter()
            .map(|(frames, features)| {
                let targets = targets
                    .as_ref()
                    .map(|(s, o)| (s[frames.clone()].to_vec(), o[frames.clone()].to_vec()));
                (frames.start, Clip { features, targets })
            })
            .collect())
    }

    fn to_text(&self, found: &Hypothesis, mode: TimestampMode) -> Result<TranscriptionResult> {
        let mut result = self.decoder.decode_with_timestamps(
            &found.tokens,
            &found.frames,
            &found.durations,
            self.preprocessor_config.hop_length,
            self.preprocessor_config.sampling_rate,
        )?;
        // Apply timestamp mode conversion
        result.tokens = process_timestamps(&result.tokens, mode);
        // Rebuild full text from processed tokens
        result.text = rebuild_text(&result.tokens, mode);
        Ok(result)
    }
}

impl Transcriber for ParakeetTDT {
    fn transcribe_samples(
        &mut self,
        audio: Vec<f32>,
        sample_rate: u32,
        channels: u16,
        mode: Option<TimestampMode>,
    ) -> Result<TranscriptionResult> {
        self.transcribe_batch(vec![audio], sample_rate, channels, mode)
            .pop()
            .expect("one result per clip")
    }

    fn transcribe_batch(
        &mut self,
        clips: Vec<Vec<f32>>,
        sample_rate: u32,
        channels: u16,
        mode: Option<TimestampMode>,
    ) -> Vec<Result<TranscriptionResult>> {
        let jobs = clips
            .into_iter()
            .map(|audio| Job {
                audio: audio::to_mono(audio, channels),
                targets: self.speaker_targets.clone(),
            })
            .collect();
        let mode = mode.unwrap_or(TimestampMode::Tokens);
        self.transcribe_jobs(jobs, sample_rate, self.chunk, mode)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Apps share models across threads, on every backend.
    #[test]
    fn parakeet_tdt_is_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ParakeetTDT>();
    }
}
