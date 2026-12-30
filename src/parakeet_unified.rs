use crate::audio::{self, load_audio, to_mono};
use crate::batch;
use crate::config::PreprocessorConfig;
use crate::decoder::{TimedToken, TranscriptionResult};
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
use crate::hotwords::Hotwords;
use crate::model_unified::{ParakeetUnifiedModel, UnifiedModelConfig, AUTO_PROMPT};
use crate::nemotron::SentencePieceVocab;
use crate::timestamps::{process_timestamps, TimestampMode};
use crate::transcriber::Transcriber;
use crate::transducer::{self, Transducer};
use ndarray::{s, Array2, Array3};
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex};

const SAMPLE_RATE: usize = 16000;
const FEATURE_SIZE: usize = 128;
const HOP_LENGTH: usize = 160;
const N_FFT: usize = 512;
const WIN_LENGTH: usize = 400;
const PREEMPHASIS: f32 = 0.97;
const DECODER_LSTM_DIM: usize = 640;
const DECODER_LSTM_LAYERS: usize = 2;
const SUBSAMPLING_FACTOR: usize = 8;
const MAX_SYMBOLS_PER_STEP: usize = 10;

/// Language ids of nemotron-labs-unified-asr-0.6b, from the .nemo prompt_dictionary
/// (its 25 languages, short and locale codes).
const PROMPT_DICTIONARY: &[(&str, i64)] = &[
    ("bg", 30), ("bg-BG", 30), ("cs", 22), ("cs-CZ", 22), ("da", 25), ("da-DK", 25), ("de", 9),
    ("de-DE", 9), ("el", 21), ("el-GR", 21), ("en", 0), ("en-US", 0), ("es", 3), ("es-ES", 2),
    ("et", 60), ("et-EE", 60), ("fi", 26), ("fi-FI", 26), ("fr", 8), ("fr-FR", 8), ("hr", 29),
    ("hr-HR", 29), ("hu", 23), ("hu-HU", 23), ("it", 15), ("it-IT", 15), ("lt", 31),
    ("lt-LT", 31), ("lv", 61), ("lv-LV", 61), ("mt", 102), ("mt-MT", 102), ("nl", 16),
    ("nl-NL", 16), ("pl", 17), ("pl-PL", 17), ("pt", 13), ("pt-PT", 13), ("ro", 20),
    ("ro-RO", 20), ("ru", 11), ("ru-RU", 11), ("sk", 28), ("sk-SK", 28), ("sl", 62),
    ("sl-SI", 62), ("sv", 24), ("sv-SE", 24), ("uk", 19), ("uk-UA", 19), ("auto", 127),
];

#[derive(Debug, Clone, Copy)]
pub struct UnifiedStreamingConfig {
    pub left_context_secs: f32,
    pub chunk_secs: f32,
    pub right_context_secs: f32,
}

impl Default for UnifiedStreamingConfig {
    fn default() -> Self {
        Self {
            left_context_secs: 5.6,
            chunk_secs: 0.56,
            right_context_secs: 0.56,
        }
    }
}

impl UnifiedStreamingConfig {
    fn frames_from_secs(secs: f32) -> usize {
        ((secs * SAMPLE_RATE as f32) / HOP_LENGTH as f32).round() as usize
    }

    pub fn validate(self) -> Result<Self> {
        let left_frames = self.left_context_frames();
        let chunk_frames = self.chunk_frames();
        let right_frames = self.right_context_frames();

        if chunk_frames == 0 {
            return Err(Error::Config(
                "Unified streaming chunk size must be greater than zero".to_string(),
            ));
        }

        for (name, frames) in [
            ("left_context_secs", left_frames),
            ("chunk_secs", chunk_frames),
            ("right_context_secs", right_frames),
        ] {
            if frames % SUBSAMPLING_FACTOR != 0 {
                return Err(Error::Config(format!(
                    "{name} must map to a mel-frame count divisible by {SUBSAMPLING_FACTOR}"
                )));
            }
        }

        Ok(self)
    }

    pub fn left_context_frames(self) -> usize {
        Self::frames_from_secs(self.left_context_secs)
    }

    pub fn chunk_frames(self) -> usize {
        Self::frames_from_secs(self.chunk_secs)
    }

    pub fn right_context_frames(self) -> usize {
        Self::frames_from_secs(self.right_context_secs)
    }

    pub fn total_window_frames(self) -> usize {
        self.left_context_frames() + self.chunk_frames() + self.right_context_frames()
    }

    pub fn left_context_samples(self) -> usize {
        self.left_context_frames() * HOP_LENGTH
    }

    pub fn chunk_samples(self) -> usize {
        self.chunk_frames() * HOP_LENGTH
    }

    pub fn right_context_samples(self) -> usize {
        self.right_context_frames() * HOP_LENGTH
    }

    pub fn total_window_samples(self) -> usize {
        self.total_window_frames() * HOP_LENGTH
    }

    pub fn chunk_encoder_frames(self) -> usize {
        self.chunk_frames() / SUBSAMPLING_FACTOR
    }

    pub fn left_context_encoder_frames(self) -> usize {
        self.left_context_frames() / SUBSAMPLING_FACTOR
    }
}

/// Shared handle to a loaded ParakeetUnified model.
/// The ONNX session is loaded once and reference-counted.
///
/// Use [`ParakeetUnifiedHandle::from_pretrained`] to load from disk, then
/// [`ParakeetUnified::from_shared`] to spawn each stream with its own state.
#[derive(Clone)]
pub struct ParakeetUnifiedHandle {
    model: Arc<Mutex<ParakeetUnifiedModel>>,
    vocab: Arc<SentencePieceVocab>,
    preprocessor_config: Arc<PreprocessorConfig>,
    feature_cache: Arc<crate::audio::FeatureCache>,
    blank_id: usize,
    has_prompt: bool,
}

pub struct ParakeetUnified {
    model: Arc<Mutex<ParakeetUnifiedModel>>,
    vocab: Arc<SentencePieceVocab>,
    preprocessor_config: Arc<PreprocessorConfig>,
    feature_cache: Arc<crate::audio::FeatureCache>,
    state_1: Array3<f32>,
    state_2: Array3<f32>,
    last_token: i32,
    blank_id: usize,
    /// Language id for the multilingual model, `None` for the English one.
    prompt_index: Option<i64>,
    streaming_config: UnifiedStreamingConfig,
    audio_buffer: Vec<f32>,
    buffer_start_sample: usize,
    next_chunk_start_sample: usize,
    accumulated_tokens: Vec<usize>,
    accumulated_timed_tokens: Vec<TimedToken>,
    /// The hotwords and their alpha, see [`ParakeetUnified::set_hotwords`].
    hotwords: Option<(Arc<Hotwords>, f32)>,
    hotword_state: usize,
    /// Longest piece the encoder gets offline, in samples. `None`: any length.
    chunk: Option<usize>,
}

impl ParakeetUnifiedHandle {
    /// Load the ParakeetUnified model, vocabulary, and preprocessor config
    /// from a directory.
    pub fn from_pretrained<P: AsRef<Path>>(
        path: P,
        exec_config: Option<ExecutionConfig>,
    ) -> Result<Self> {
        let path = path.as_ref();
        let vocab = SentencePieceVocab::from_file(path.join("tokenizer.model"))?;
        let blank_id = vocab.size();

        let model_config = UnifiedModelConfig {
            vocab_size: vocab.size() + 1,
            blank_id,
            decoder_lstm_dim: DECODER_LSTM_DIM,
            decoder_lstm_layers: DECODER_LSTM_LAYERS,
            subsampling_factor: SUBSAMPLING_FACTOR,
        };

        let model = ParakeetUnifiedModel::from_pretrained(
            path,
            exec_config.unwrap_or_default(),
            model_config,
        )?;

        let preprocessor_config = PreprocessorConfig {
            feature_extractor_type: "ParakeetFeatureExtractor".to_string(),
            feature_size: FEATURE_SIZE,
            hop_length: HOP_LENGTH,
            n_fft: N_FFT,
            padding_side: "right".to_string(),
            padding_value: 0.0,
            preemphasis: PREEMPHASIS,
            processor_class: "ParakeetProcessor".to_string(),
            return_attention_mask: true,
            sampling_rate: SAMPLE_RATE,
            win_length: WIN_LENGTH,
        };

        let feature_cache = Arc::new(crate::audio::FeatureCache::from_config(&preprocessor_config));
        let has_prompt = model.has_prompt;

        Ok(Self {
            has_prompt,
            model: Arc::new(Mutex::new(model)),
            vocab: Arc::new(vocab),
            preprocessor_config: Arc::new(preprocessor_config),
            feature_cache,
            blank_id,
        })
    }

    /// True for the multilingual model, which takes a language (see [`ParakeetUnified::set_target_lang`]).
    pub fn is_multilingual(&self) -> bool {
        self.has_prompt
    }

    /// Language codes the multilingual model accepts. Empty for the English model.
    pub fn available_languages(&self) -> Vec<&'static str> {
        if !self.has_prompt {
            return Vec::new();
        }
        PROMPT_DICTIONARY.iter().map(|(code, _)| *code).collect()
    }

    /// Backwards-compatible alias for [`ParakeetUnifiedHandle::from_pretrained`].
    pub fn load<P: AsRef<Path>>(
        path: P,
        exec_config: Option<ExecutionConfig>,
    ) -> Result<Self> {
        Self::from_pretrained(path, exec_config)
    }
}

impl ParakeetUnified {
    pub fn from_pretrained<P: AsRef<Path>>(
        path: P,
        exec_config: Option<ExecutionConfig>,
    ) -> Result<Self> {
        Self::from_pretrained_with_streaming_config(
            path,
            exec_config,
            UnifiedStreamingConfig::default(),
        )
    }

    pub fn from_pretrained_with_streaming_config<P: AsRef<Path>>(
        path: P,
        exec_config: Option<ExecutionConfig>,
        streaming_config: UnifiedStreamingConfig,
    ) -> Result<Self> {
        let handle = ParakeetUnifiedHandle::from_pretrained(path, exec_config)?;
        Self::from_shared_with_streaming_config(&handle, streaming_config)
    }

    /// Spawn a new ParakeetUnified instance bound to a shared model, using the
    /// default streaming profile.
    pub fn from_shared(handle: &ParakeetUnifiedHandle) -> Result<Self> {
        Self::from_shared_with_streaming_config(handle, UnifiedStreamingConfig::default())
    }

    /// Spawn a new ParakeetUnified instance bound to a shared model with a
    /// custom streaming profile. Each instance owns independent decoder and
    /// audio-buffer state; the ONNX session is shared through the handle.
    pub fn from_shared_with_streaming_config(
        handle: &ParakeetUnifiedHandle,
        streaming_config: UnifiedStreamingConfig,
    ) -> Result<Self> {
        let streaming_config = streaming_config.validate()?;
        let blank_id = handle.blank_id;

        Ok(Self {
            model: Arc::clone(&handle.model),
            vocab: Arc::clone(&handle.vocab),
            preprocessor_config: Arc::clone(&handle.preprocessor_config),
            feature_cache: Arc::clone(&handle.feature_cache),
            state_1: Array3::zeros((DECODER_LSTM_LAYERS, 1, DECODER_LSTM_DIM)),
            state_2: Array3::zeros((DECODER_LSTM_LAYERS, 1, DECODER_LSTM_DIM)),
            last_token: blank_id as i32,
            blank_id,
            prompt_index: handle.has_prompt.then_some(AUTO_PROMPT),
            streaming_config,
            audio_buffer: Vec::new(),
            buffer_start_sample: 0,
            next_chunk_start_sample: 0,
            accumulated_tokens: Vec::new(),
            accumulated_timed_tokens: Vec::new(),
            hotwords: None,
            hotword_state: 0,
            chunk: Some(batch::DEFAULT_CHUNK),
        })
    }

    /// Language of the audio for the multilingual model, like `"de"`, `"fr-FR"` or `"auto"`
    /// (the default). Takes effect from the next encoder call.
    pub fn set_target_lang(&mut self, lang: &str) -> Result<()> {
        if self.prompt_index.is_none() {
            return Err(Error::Config(
                "set_target_lang needs the multilingual Unified model".into(),
            ));
        }
        let index = PROMPT_DICTIONARY
            .iter()
            .find_map(|(code, id)| (*code == lang).then_some(*id))
            .ok_or_else(|| {
                Error::Config(format!("unknown language '{lang}', try de, fr, es, en or auto"))
            })?;
        self.prompt_index = Some(index);
        Ok(())
    }

    /// Offline only: longer audio is cut at pauses into pieces of up to `seconds` (default 60, at
    /// least 5) and joined back. `None` gives the encoder the whole audio: more context, but
    /// memory grows fast.
    pub fn set_chunk_seconds(&mut self, seconds: Option<f32>) {
        self.chunk = seconds.map(batch::chunk_samples);
    }

    pub fn streaming_config(&self) -> UnifiedStreamingConfig {
        self.streaming_config
    }

    pub fn preprocessor_config(&self) -> &PreprocessorConfig {
        &self.preprocessor_config
    }

    pub fn reset(&mut self) {
        self.state_1.fill(0.0);
        self.state_2.fill(0.0);
        self.last_token = self.blank_id as i32;
        self.audio_buffer.clear();
        self.buffer_start_sample = 0;
        self.next_chunk_start_sample = 0;
        self.accumulated_tokens.clear();
        self.accumulated_timed_tokens.clear();
        self.hotword_state = 0;
    }

    /// Words or phrases the model should prefer, like names. Casing doesn't matter. `alpha`
    /// sets how strong the boost is, and an empty list turns it off. Applies from the next
    /// chunk.
    ///
    /// A good start is `alpha` 1.0 for up to about 100 phrases and 0.5 for about 1000.
    /// Above 2, words that start like a phrase get cut short.
    ///
    /// The boost only changes which token is written. It doesn't change when the model
    /// writes one.
    pub fn set_hotwords(&mut self, phrases: &[&str], alpha: f32) {
        self.hotwords = Hotwords::from_phrases(phrases, &self.vocab).map(|h| (Arc::new(h), alpha));
        self.hotword_state = 0;
    }

    pub fn get_timed_transcript(&self, mode: TimestampMode) -> TranscriptionResult {
        let text = self.get_transcript();
        let tokens = process_timestamps(&self.accumulated_timed_tokens, mode);
        TranscriptionResult { text, tokens }
    }

    pub fn get_transcript(&self) -> String {
        let valid: Vec<usize> = self
            .accumulated_tokens
            .iter()
            .copied()
            .filter(|&token| token < self.blank_id)
            .collect();
        self.vocab.decode(&valid)
    }

    pub fn transcribe_audio(
        &mut self,
        audio: Vec<f32>,
        sample_rate: u32,
        channels: u16,
    ) -> Result<String> {
        self.transcribe_offline(audio, sample_rate, channels, None)
            .map(|result| result.text)
    }

    pub fn transcribe_file<P: AsRef<Path>>(&mut self, audio_path: P) -> Result<String> {
        let (audio, spec) = load_audio(audio_path)?;
        self.transcribe_audio(audio, spec.sample_rate, spec.channels)
    }

    pub fn transcribe_chunk(&mut self, audio_chunk: &[f32]) -> Result<String> {
        self.audio_buffer.extend_from_slice(audio_chunk);
        self.process_ready_chunks(false)
    }

    pub fn flush(&mut self) -> Result<String> {
        self.process_ready_chunks(true)
    }

    fn process_ready_chunks(&mut self, flush: bool) -> Result<String> {
        let mut emitted = String::new();
        let chunk_samples = self.streaming_config.chunk_samples();
        let right_context_samples = self.streaming_config.right_context_samples();

        loop {
            let total_received = self.buffer_start_sample + self.audio_buffer.len();
            let ready = if flush {
                total_received > self.next_chunk_start_sample
            } else {
                total_received
                    >= self.next_chunk_start_sample + chunk_samples + right_context_samples
            };

            if !ready {
                break;
            }

            let (window_audio, left_encoder_frames, chunk_encoder_frames) =
                self.build_window_audio(self.next_chunk_start_sample, total_received, flush);
            if chunk_encoder_frames == 0 {
                break;
            }

            let features = audio::extract_features_with_cache(
                window_audio,
                SAMPLE_RATE as u32,
                1,
                &self.preprocessor_config,
                &self.feature_cache,
            )?;
            let (encoded, encoded_len) = {
                let mut model = self.model.lock().map_err(|e| {
                    Error::Model(format!("Failed to acquire model lock: {e}"))
                })?;
                model.run_encoder(&features, self.prompt_index)?
            };

            let available_frames = (encoded_len as usize).min(encoded.shape()[2]);
            let start_frame = left_encoder_frames.min(available_frames);
            let end_frame = (start_frame + chunk_encoder_frames).min(available_frames);

            let absolute_frame_offset =
                self.next_chunk_start_sample / (HOP_LENGTH * SUBSAMPLING_FACTOR);
            let tokens = self.decode_encoder_frames(
                &encoded,
                start_frame,
                end_frame,
                absolute_frame_offset,
                None,
            )?;
            self.accumulated_tokens
                .extend(tokens.iter().map(|(id, _)| *id));
            self.accumulated_timed_tokens
                .extend(self.tokens_to_timed(&tokens));
            emitted.push_str(&self.decode_incremental_tokens(&tokens));

            self.next_chunk_start_sample += chunk_samples;
            self.trim_audio_buffer();

            if flush && total_received <= self.next_chunk_start_sample {
                break;
            }
        }

        Ok(emitted)
    }

    fn build_window_audio(
        &self,
        chunk_start_sample: usize,
        total_received: usize,
        flush: bool,
    ) -> (Vec<f32>, usize, usize) {
        let left_context_samples = self.streaming_config.left_context_samples();
        let chunk_samples = self.streaming_config.chunk_samples();
        let right_context_samples = self.streaming_config.right_context_samples();

        let available_left = chunk_start_sample.saturating_sub(self.buffer_start_sample);
        let available_left = available_left.min(left_context_samples);
        let available_main = total_received.saturating_sub(chunk_start_sample).min(chunk_samples);
        let available_right = if flush {
            total_received
                .saturating_sub(chunk_start_sample + available_main)
                .min(right_context_samples)
        } else {
            right_context_samples
        };

        let window_start = chunk_start_sample.saturating_sub(available_left);
        let window_end = chunk_start_sample + available_main + available_right;
        let total_window_samples = window_end.saturating_sub(window_start);

        let left_encoder_frames = (available_left / HOP_LENGTH) / SUBSAMPLING_FACTOR;
        let chunk_encoder_frames = (available_main / HOP_LENGTH) / SUBSAMPLING_FACTOR;

        let mut window = vec![0.0f32; total_window_samples];
        let buffer_end = self.buffer_start_sample + self.audio_buffer.len();
        let copy_start = window_start.max(self.buffer_start_sample);
        let copy_end = window_end.min(buffer_end);

        if copy_end > copy_start {
            let src_start = copy_start - self.buffer_start_sample;
            let dst_start = copy_start - window_start;
            let len = copy_end - copy_start;
            window[dst_start..dst_start + len]
                .copy_from_slice(&self.audio_buffer[src_start..src_start + len]);
        }

        (window, left_encoder_frames, chunk_encoder_frames)
    }

    fn trim_audio_buffer(&mut self) {
        let keep_from = self
            .next_chunk_start_sample
            .saturating_sub(self.streaming_config.left_context_samples());
        if keep_from <= self.buffer_start_sample {
            return;
        }

        let drop = keep_from - self.buffer_start_sample;
        if drop == 0 {
            return;
        }

        if drop >= self.audio_buffer.len() {
            self.audio_buffer.clear();
            self.buffer_start_sample = keep_from;
            return;
        }

        self.audio_buffer.drain(0..drop);
        self.buffer_start_sample = keep_from;
    }

    /// Greedy decode of `start_frame..end_frame`. With `record`, also keeps the
    /// predictor input that emitted each token.
    fn decode_encoder_frames(
        &mut self,
        encoder_out: &Array3<f32>,
        start_frame: usize,
        end_frame: usize,
        absolute_frame_offset: usize,
        mut record: Option<&mut Vec<PredictorState>>,
    ) -> Result<Vec<(usize, usize)>> {
        let mut tokens = Vec::new();
        let hidden_dim = encoder_out.shape()[1];
        let end_frame = end_frame.min(encoder_out.shape()[2]);

        // Hold the lock once across the decoder loop to avoid per-step acquire/release.
        let mut model = self
            .model
            .lock()
            .map_err(|e| Error::Model(format!("Failed to acquire model lock: {e}")))?;

        for frame_idx in start_frame..end_frame {
            let frame = encoder_out
                .slice(ndarray::s![0, .., frame_idx])
                .to_owned()
                .to_shape((1, hidden_dim, 1))
                .map_err(|e| Error::Model(format!("Failed to reshape encoder frame: {e}")))?
                .to_owned();

            let absolute_frame = absolute_frame_offset + (frame_idx - start_frame);

            for _ in 0..MAX_SYMBOLS_PER_STEP {
                let (logits, new_state_1, new_state_2) = model.run_decoder(
                    &frame,
                    self.last_token,
                    &self.state_1,
                    &self.state_2,
                )?;

                let mut token_id = logits
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(idx, _)| idx)
                    .unwrap_or(self.blank_id);

                if token_id == self.blank_id {
                    break;
                }
                if let Some((hotwords, alpha)) = &self.hotwords {
                    let non_blank: Vec<f32> = logits.iter().take(self.blank_id).copied().collect();
                    (token_id, self.hotword_state) =
                        hotwords.pick(self.hotword_state, *alpha, &non_blank);
                }

                tokens.push((token_id, absolute_frame));
                if let Some(record) = record.as_deref_mut() {
                    record.push(self.predictor_state());
                }
                self.last_token = token_id as i32;
                self.state_1 = new_state_1;
                self.state_2 = new_state_2;
            }
        }

        Ok(tokens)
    }

    fn encoder_frame_to_seconds(frame: usize) -> f32 {
        (frame * SUBSAMPLING_FACTOR * HOP_LENGTH) as f32 / SAMPLE_RATE as f32
    }

    fn tokens_to_timed(&self, tokens: &[(usize, usize)]) -> Vec<TimedToken> {
        tokens
            .iter()
            .filter(|(id, _)| *id < self.blank_id)
            .map(|&(id, frame)| TimedToken {
                text: self.vocab.decode_single(id),
                start: Self::encoder_frame_to_seconds(frame),
                end: Self::encoder_frame_to_seconds(frame + 1),
            })
            .collect()
    }

    fn decode_incremental_tokens(&self, tokens: &[(usize, usize)]) -> String {
        let mut text = String::new();
        for &(token, _) in tokens {
            if token < self.blank_id {
                text.push_str(&self.vocab.decode_single(token));
            }
        }
        text
    }

    fn transcribe_offline(
        &mut self,
        audio: Vec<f32>,
        sample_rate: u32,
        channels: u16,
        mode: Option<TimestampMode>,
    ) -> Result<TranscriptionResult> {
        self.reset();
        let tokens = self
            .offline_tokens(vec![audio], sample_rate, channels)
            .pop()
            .expect("one result per clip")?;
        self.accumulated_tokens = tokens.iter().map(|(id, _)| *id).collect();
        self.accumulated_timed_tokens = self.tokens_to_timed(&tokens);
        Ok(self.to_result(&tokens, mode))
    }

    /// Greedy decoding of whole clips: the tokens of each and their encoder frames. The streaming
    /// state is not used.
    fn offline_tokens(
        &self,
        clips: Vec<Vec<f32>>,
        sample_rate: u32,
        channels: u16,
    ) -> Vec<Result<Vec<(usize, usize)>>> {
        let (config, cache) = (&self.preprocessor_config, &self.feature_cache);
        let mut features = Vec::new();
        let starts = clips
            .into_iter()
            .map(|audio| {
                let audio = to_mono(audio, channels);
                let pieces = batch::split_features(&audio, sample_rate, self.chunk, config, cache)?;
                let (starts, pieces): (Vec<_>, Vec<_>) =
                    pieces.into_iter().map(|(f, p)| (f.start, p)).unzip();
                features.extend(pieces);
                Ok(starts)
            })
            .collect();
        let hypotheses = match self.model.lock() {
            Ok(mut model) => {
                let limits = model.limits;
                let mut offline = Offline {
                    model: &mut model,
                    prompt_index: self.prompt_index,
                    hotwords: self.hotwords.as_ref().map(|(h, alpha)| (&**h, *alpha)),
                };
                transducer::run(&mut offline, &features, limits)
            }
            Err(e) => {
                let e = Error::Model(format!("Failed to acquire model lock: {e}"));
                batch::same_error(e, features.len())
            }
        };
        batch::regroup(starts, hypotheses)
            .into_iter()
            .map(|pieces| {
                let pieces = pieces?.into_iter();
                Ok(pieces
                    .flat_map(|(start, piece)| {
                        let frames = piece.frames.into_iter().map(move |f| f + start);
                        piece.tokens.into_iter().zip(frames)
                    })
                    .collect())
            })
            .collect()
    }

    fn to_result(
        &self,
        tokens: &[(usize, usize)],
        mode: Option<TimestampMode>,
    ) -> TranscriptionResult {
        let ids: Vec<usize> = tokens.iter().map(|&(id, _)| id).collect();
        let timed = self.tokens_to_timed(tokens);
        TranscriptionResult {
            text: self.vocab.decode(&ids),
            tokens: match mode {
                Some(m) => process_timestamps(&timed, m),
                None => timed,
            },
        }
    }

    /// Resets the stream and runs the encoder over the whole of `audio`; returns
    /// the encoder output and how many of its frames carry audio.
    fn encode_offline(
        &mut self,
        audio: Vec<f32>,
        sample_rate: u32,
        channels: u16,
    ) -> Result<(Array3<f32>, usize)> {
        self.reset();

        let features = audio::extract_features_with_cache(
            audio,
            sample_rate,
            channels,
            &self.preprocessor_config,
            &self.feature_cache,
        )?;
        let (encoded, encoded_len) = {
            let mut model = self
                .model
                .lock()
                .map_err(|e| Error::Model(format!("Failed to acquire model lock: {e}")))?;
            model.run_encoder(&features, self.prompt_index)?
        };
        let frame_count = (encoded_len as usize).min(encoded.shape()[2]);
        Ok((encoded, frame_count))
    }

    fn predictor_state(&self) -> PredictorState {
        PredictorState {
            last_token: self.last_token,
            state_1: self.state_1.clone(),
            state_2: self.state_2.clone(),
        }
    }

    /// The tokenizer, to encode candidate text and read tokens back.
    pub fn vocab(&self) -> &SentencePieceVocab {
        &self.vocab
    }

    /// An offline greedy decode, like [`Self::transcribe_audio`], that keeps what
    /// [`Self::score_pieces`] needs to rescore spans of it afterwards.
    pub fn decode_offline(
        &mut self,
        audio: Vec<f32>,
        sample_rate: u32,
        channels: u16,
    ) -> Result<OfflineDecode> {
        let (encoded, frame_count) = self.encode_offline(audio, sample_rate, channels)?;
        let mut states = Vec::new();
        let tokens = self.decode_encoder_frames(&encoded, 0, frame_count, 0, Some(&mut states))?;
        states.push(self.predictor_state());
        Ok(OfflineDecode {
            tokens,
            frame_count,
            states,
            encoded,
        })
    }

    /// Log-probability (nats) of each candidate being exactly what the model emits
    /// over the encoder `frames` of `decode`, starting from the predictor state
    /// before `decode.tokens[from]` (`from == decode.tokens.len()` starts after the
    /// last token). Sums over every alignment (the RNN-T forward algorithm) and ends
    /// with a blank on the last frame. All candidates share one decoder/joint run.
    pub fn score_pieces(
        &self,
        decode: &OfflineDecode,
        from: usize,
        frames: Range<usize>,
        candidates: &[Vec<usize>],
    ) -> Result<Vec<f32>> {
        let state = decode.states.get(from).ok_or_else(|| {
            Error::Config(format!(
                "score_pieces: token {from} is past the end of the decode"
            ))
        })?;
        let end = frames.end.min(decode.frame_count);
        if frames.start >= end || candidates.is_empty() {
            return Err(Error::Config(
                "score_pieces needs at least one frame and one candidate".into(),
            ));
        }
        let span = decode
            .encoded
            .slice(ndarray::s![.., .., frames.start..end])
            .to_owned();
        let targets: Vec<Vec<i32>> = candidates
            .iter()
            .map(|pieces| {
                std::iter::once(state.last_token)
                    .chain(pieces.iter().map(|&id| id as i32))
                    .collect()
            })
            .collect();
        let logits = {
            let mut model = self
                .model
                .lock()
                .map_err(|e| Error::Model(format!("Failed to acquire model lock: {e}")))?;
            model.run_joint_grid(&span, &targets, &state.state_1, &state.state_2)?
        };
        let (batch, time, max_u, vocab) = logits.dim();
        let flat = logits
            .as_slice()
            .filter(|_| batch == candidates.len() && vocab > self.blank_id);
        let Some(flat) = flat else {
            return Err(Error::Model(format!(
                "score_pieces: unexpected joint output shape {:?}",
                logits.shape()
            )));
        };
        Ok(candidates
            .iter()
            .enumerate()
            .map(|(b, pieces)| {
                rnnt_log_likelihood(time, pieces, self.blank_id, |t, u| {
                    &flat[((b * time + t) * max_u + u) * vocab..][..vocab]
                })
            })
            .collect())
    }
}

/// Predictor (decoder LSTM) input at one point of a greedy decode: the token it
/// consumes next and the state before it.
struct PredictorState {
    last_token: i32,
    state_1: Array3<f32>,
    state_2: Array3<f32>,
}

/// A greedy offline decode that [`ParakeetUnified::score_pieces`] can rescore.
pub struct OfflineDecode {
    /// `(token id, encoder frame)` in emission order, blanks excluded.
    pub tokens: Vec<(usize, usize)>,
    /// Encoder frames that carry audio (80 ms each).
    pub frame_count: usize,
    /// The predictor input that emitted each token, plus the one after the last.
    states: Vec<PredictorState>,
    encoded: Array3<f32>,
}

/// log P(`pieces` | `time` frames) under an RNN-T, where `logits(t, u)` is the joint
/// output at frame `t` once the predictor has consumed the first `u` pieces.
fn rnnt_log_likelihood<'a>(
    time: usize,
    pieces: &[usize],
    blank: usize,
    logits: impl Fn(usize, usize) -> &'a [f32],
) -> f32 {
    let log_prob = |row: &[f32], id: usize| {
        let max = crate::tensor_utils::argmax_f32(row.iter().copied()).1;
        crate::tensor_utils::log_softmax_at(row, id, max)
    };
    let log_add = |a: f32, b: f32| {
        let max = a.max(b);
        if max == f32::NEG_INFINITY {
            return max;
        }
        max + ((a - max).exp() + (b - max).exp()).ln()
    };
    // alpha[u]: log P(the first u pieces emitted and the decoder at the current frame)
    let mut alpha = vec![f32::NEG_INFINITY; pieces.len() + 1];
    alpha[0] = 0.0;
    for t in 0..time {
        for u in 1..=pieces.len() {
            let emit = alpha[u - 1] + log_prob(logits(t, u - 1), pieces[u - 1]);
            alpha[u] = log_add(alpha[u], emit);
        }
        if t + 1 < time {
            for (u, a) in alpha.iter_mut().enumerate() {
                *a += log_prob(logits(t, u), blank);
            }
        }
    }
    alpha[pieces.len()] + log_prob(logits(time - 1, pieces.len()), blank)
}

impl Transcriber for ParakeetUnified {
    fn transcribe_samples(
        &mut self,
        audio: Vec<f32>,
        sample_rate: u32,
        channels: u16,
        mode: Option<TimestampMode>,
    ) -> Result<TranscriptionResult> {
        self.transcribe_offline(audio, sample_rate, channels, mode)
    }

    fn transcribe_batch(
        &mut self,
        clips: Vec<Vec<f32>>,
        sample_rate: u32,
        channels: u16,
        mode: Option<TimestampMode>,
    ) -> Vec<Result<TranscriptionResult>> {
        self.offline_tokens(clips, sample_rate, channels)
            .into_iter()
            .map(|tokens| Ok(self.to_result(&tokens?, mode)))
            .collect()
    }
}

/// The model as used for whole clips.
struct Offline<'a> {
    model: &'a mut ParakeetUnifiedModel,
    prompt_index: Option<i64>,
    hotwords: Option<(&'a Hotwords, f32)>,
}

impl Transducer for Offline<'_> {
    type Clip = Array2<f32>;

    fn frames(clip: &Array2<f32>) -> usize {
        clip.nrows()
    }

    fn blank_id(&self) -> usize {
        self.model.config.blank_id
    }

    fn lstm_shape(&self) -> (usize, usize) {
        let config = &self.model.config;
        (config.decoder_lstm_layers, config.decoder_lstm_dim)
    }

    fn hotwords(&self) -> Option<(&Hotwords, f32)> {
        self.hotwords
    }

    fn encode(&mut self, clips: &[&Array2<f32>]) -> Result<Vec<Array2<f32>>> {
        let (encoded, frames) = self.model.encode(clips, self.prompt_index)?;
        Ok(encoded
            .outer_iter()
            .zip(frames)
            .map(|(row, frames)| {
                let frames = (frames.max(0) as usize).min(row.ncols());
                row.slice(s![.., ..frames]).to_owned()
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
        let (logits, state_h, state_c) = self.model.joint(frames, last_tokens, state_h, state_c)?;
        Ok((logits.to_vec(), state_h, state_c))
    }
}

#[cfg(test)]
mod tests {
    use super::{UnifiedStreamingConfig, rnnt_log_likelihood};

    /// P(`pieces`) summed over every alignment, enumerated one by one.
    fn sum_over_alignments(
        time: usize,
        pieces: &[usize],
        blank: usize,
        logits: &dyn Fn(usize, usize) -> Vec<f32>,
    ) -> f64 {
        let p = |t: usize, u: usize, id: usize| {
            let row = logits(t, u);
            let total: f64 = row.iter().map(|&v| (v as f64).exp()).sum();
            (row[id] as f64).exp() / total
        };
        fn walk(
            t: usize,
            u: usize,
            time: usize,
            pieces: &[usize],
            blank: usize,
            p: &dyn Fn(usize, usize, usize) -> f64,
        ) -> f64 {
            let mut total = 0.0;
            if u < pieces.len() {
                total += p(t, u, pieces[u]) * walk(t, u + 1, time, pieces, blank, p);
            }
            if t + 1 < time {
                total += p(t, u, blank) * walk(t + 1, u, time, pieces, blank, p);
            } else if u == pieces.len() {
                total += p(t, u, blank);
            }
            total
        }
        walk(0, 0, time, pieces, blank, &p)
    }

    #[test]
    fn forward_algorithm_matches_summing_every_alignment() {
        let (vocab, blank, max_u) = (5, 4, 3);
        let rows: Vec<f32> = (0..4 * max_u * vocab)
            .map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.3)
            .collect();
        let row = |t: usize, u: usize| &rows[(t * max_u + u) * vocab..][..vocab];
        let cases = [(1, vec![]), (1, vec![2]), (3, vec![1, 0]), (4, vec![3]), (4, vec![0, 2])];
        for (time, pieces) in cases {
            let fast = rnnt_log_likelihood(time, &pieces, blank, row);
            let slow = sum_over_alignments(time, &pieces, blank, &|t, u| row(t, u).to_vec()).ln();
            assert!((fast as f64 - slow).abs() < 1e-4, "T={time} {pieces:?}: {fast} vs {slow}");
        }
    }

    #[test]
    fn default_streaming_profile_aligns_to_subsampling() {
        let config = UnifiedStreamingConfig::default().validate().unwrap();
        assert_eq!(config.left_context_frames(), 560);
        assert_eq!(config.chunk_frames(), 56);
        assert_eq!(config.right_context_frames(), 56);
        assert_eq!(config.left_context_encoder_frames(), 70);
        assert_eq!(config.chunk_encoder_frames(), 7);
    }
}
