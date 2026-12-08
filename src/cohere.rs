//! Cohere Transcribe 2.0 (`cohere-transcribe-2.0` and `-nano`): Conformer encoder + Transformer
//! decoder, 14 languages with auto detect. 16 kHz mono in, text (and word times) out.
//!
//! Reads the export of `scripts/export_cohere_transcribe2.py`: encoder on log-mel features,
//! merged decoder with `past_key_values.N.{decoder,encoder}.{key,value}` caches.

use crate::audio::{extract_features_with_cache, to_mono, FeatureCache};
use crate::cohere_align::Aligner;
use crate::config::PreprocessorConfig;
use crate::decoder::{TimedToken, TranscriptionResult};
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
use crate::model_cohere::{CohereEncoderOutput, CohereModel, N_MELS};
use crate::timestamps::{sentences_from_text, TimestampMode};
use crate::transcriber::Transcriber;
use ndarray::{Array2, Array3, Axis};
use std::collections::HashMap;
use std::ops::Range;
use std::path::Path;
use tokenizers::Tokenizer;

// The decoder prompt, as CohereAsrV2Processor in transformers builds it:
//
//   [▁, <|startofcontext|>, <|startoftranscript|>, <|pnc|>,
//    <|verbatim|>/<|clean|>, <|language|>/<|unklang|>]
//
// `▁` (SentencePiece word boundary) is the model's `decoder_start_token_id`.
// <|unklang|> lets the model detect the language.
const TOKEN_WORD_BOUNDARY: &str = "\u{2581}";
const TOKEN_STARTOFCONTEXT: &str = "<|startofcontext|>";
const TOKEN_STARTOFTRANSCRIPT: &str = "<|startoftranscript|>";
const TOKEN_ENDOFTEXT: &str = "<|endoftext|>";
const TOKEN_PNC: &str = "<|pnc|>";
const TOKEN_VERBATIM: &str = "<|verbatim|>";
const TOKEN_CLEAN: &str = "<|clean|>";
const TOKEN_UNKLANG: &str = "<|unklang|>";

/// Hard upper bound on output tokens enforced by the model (`max_position_embeddings`).
/// The user-configurable `max_decode_tokens` cannot exceed this.
const MAX_DECODE_TOKENS_LIMIT: usize = 4096;

/// Default maximum output tokens per transcription. 512 is enough for
/// ~40 seconds of typical speech at the model's tokenisation rate, which
/// covers the training range (`max_audio_clip_s = 35`).
const DEFAULT_MAX_DECODE_TOKENS: usize = 512;

/// Training chunk length recorded in `preprocessor_config.json`
/// (`max_audio_clip_s`). Longer audio is split into chunks of at most this length.
const TRAINING_CHUNK_SECS: f32 = 35.0;

// Long audio split, as transformers' CohereAsrFeatureExtractor: over 30 s goes in chunks of up
// to 35 s, each cut at the quietest 100 ms of its last 5 s.
const CHUNK_SAMPLES: usize = 35 * 16_000;
const CUT_SEARCH_SAMPLES: usize = 5 * 16_000;
const ENERGY_WINDOW_SAMPLES: usize = 1_600;

/// Seconds per spectrogram frame (hop of 160 samples at 16 kHz).
const FRAME_SECS: f64 = 0.01;
/// Languages written without spaces: chunk texts are joined without one.
const NO_SPACE_LANGUAGES: &[&str] = &["ja", "zh"];

// The 14 supported languages. The tokenizer has `<|xx|>` tokens for ~180 codes, but only these
// are trained. See https://docs.cohere.com/docs/transcribe.
const SUPPORTED_LANGUAGES: &[&str] = &[
    "ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh",
];

/// How the transcript is written.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TranscriptMode {
    /// As spoken, with fillers ("uh") and repeats.
    #[default]
    Verbatim,
    /// Without fillers and repeats, e.g. for dictation.
    Clean,
}

struct DecoderTokens {
    decoder_start: i64,
    startofcontext: i64,
    sot: i64,
    eos: i64,
    pnc: i64,
    verbatim: i64,
    clean: i64,
    unklang: i64,
}

impl DecoderTokens {
    fn resolve(tokenizer: &Tokenizer) -> Result<Self> {
        if tokenizer.token_to_id(TOKEN_VERBATIM).is_none() {
            return Err(Error::Config(
                "tokenizer.json is not Cohere Transcribe 2.0's (no <|verbatim|> token); \
                 Cohere Transcribe 1.0 is no longer supported"
                    .into(),
            ));
        }
        Ok(Self {
            decoder_start: require_token(tokenizer, TOKEN_WORD_BOUNDARY)?,
            startofcontext: require_token(tokenizer, TOKEN_STARTOFCONTEXT)?,
            sot: require_token(tokenizer, TOKEN_STARTOFTRANSCRIPT)?,
            eos: require_token(tokenizer, TOKEN_ENDOFTEXT)?,
            pnc: require_token(tokenizer, TOKEN_PNC)?,
            verbatim: require_token(tokenizer, TOKEN_VERBATIM)?,
            clean: require_token(tokenizer, TOKEN_CLEAN)?,
            unklang: require_token(tokenizer, TOKEN_UNKLANG)?,
        })
    }
}

/// Values on here are mirror from `preprocessor_config.json` in the upstream HF export. they are baked
/// into the encoder's ONNX graph (feature_size=128, hop=160, etc.) and
/// are not user tunable, so we hardcode them rather than requiring the
/// file on disk. If they share onnx script, we could consider something just like we did for the sorftformer.
fn cohere_preprocessor_config() -> PreprocessorConfig {
    PreprocessorConfig {
        feature_extractor_type: "CohereAsrFeatureExtractor".to_string(),
        feature_size: N_MELS,
        hop_length: 160,
        n_fft: 512,
        padding_side: "right".to_string(),
        padding_value: 0.0,
        preemphasis: 0.97,
        processor_class: "CohereAsrProcessor".to_string(),
        return_attention_mask: true,
        sampling_rate: 16000,
        win_length: 400,
    }
}

/// Cohere Transcribe ASR engine.
pub struct CohereASR {
    model: CohereModel,
    tokenizer: Tokenizer,
    /// Mel/STFT parameters (hardcoded — see [`cohere_preprocessor_config`]).
    preprocessor: PreprocessorConfig,
    /// Pre-built mel filterbank + FFT plan ->> reused across every transcribe call.
    feature_cache: FeatureCache,
    /// Map of supported ISO 639-1 language code -> language token id.
    lang_tokens: HashMap<String, i64>,
    tokens: DecoderTokens,
    /// Maximum number of tokens to generate per chunk.
    /// Defaults to [`DEFAULT_MAX_DECODE_TOKENS`] (512). Capped at the model's
    /// `max_position_embeddings` (4096).
    max_decode_tokens: usize,
    /// The CTC vocabulary of the alignment head (`alignment_tokenizer.json`).
    aligner: Option<Aligner>,
}

impl CohereASR {
    /// Load the Cohere Transcribe model from a directory.
    ///
    /// The folder `scripts/export_cohere_transcribe2.py` writes:
    /// - `encoder_model[_quantized].onnx`, `decoder_model_merged[_quantized].onnx` (+ data
    ///   files); int8 is used when it's there
    /// - `tokenizer.json`
    /// - for word timestamps: `alignment_head.onnx`, `alignment_tokenizer.json`
    pub fn from_pretrained<P: AsRef<Path>>(
        model_dir: P,
        exec_config: Option<ExecutionConfig>,
    ) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        let exec = exec_config.unwrap_or_default();

        let tokenizer_path = model_dir.join("tokenizer.json");
        if !tokenizer_path.exists() {
            return Err(Error::Config(format!(
                "Missing tokenizer.json in {}",
                model_dir.display()
            )));
        }
        let tokenizer = Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| Error::Tokenizer(format!("Failed to load tokenizer.json: {e}")))?;
        let tokens = DecoderTokens::resolve(&tokenizer)?;

        let model = CohereModel::from_pretrained(model_dir, exec)?;

        let preprocessor = cohere_preprocessor_config();
        let feature_cache = FeatureCache::from_config(&preprocessor);

        let mut lang_tokens = HashMap::with_capacity(SUPPORTED_LANGUAGES.len());
        for code in SUPPORTED_LANGUAGES {
            let lit = format!("<|{code}|>");
            if let Some(id) = tokenizer.token_to_id(&lit) {
                lang_tokens.insert((*code).to_string(), id as i64);
            }
        }
        if lang_tokens.is_empty() {
            return Err(Error::Tokenizer(
                "No supported language tokens found in tokenizer.json".into(),
            ));
        }

        let aligner_path = model_dir.join("alignment_tokenizer.json");
        let aligner = if aligner_path.exists() {
            let tokenizer = Tokenizer::from_file(&aligner_path).map_err(|e| {
                Error::Tokenizer(format!("Failed to load alignment_tokenizer.json: {e}"))
            })?;
            Some(Aligner::new(tokenizer)?)
        } else {
            None
        };

        Ok(Self {
            model,
            tokenizer,
            preprocessor,
            feature_cache,
            lang_tokens,
            tokens,
            max_decode_tokens: DEFAULT_MAX_DECODE_TOKENS,
            aligner,
        })
    }

    /// Training chunk length (in seconds) recorded in the upstream
    /// `preprocessor_config.json`. Audio over 30 s is split into chunks of at
    /// most this length.
    pub fn training_chunk_secs(&self) -> f32 {
        TRAINING_CHUNK_SECS
    }

    /// Current maximum number of tokens the decoder will emit per chunk.
    pub fn max_decode_tokens(&self) -> usize {
        self.max_decode_tokens
    }

    /// Set the maximum number of tokens the decoder will emit per chunk.
    /// Values above the model's hard limit (4096) are clamped.
    pub fn set_max_decode_tokens(&mut self, max: usize) {
        self.max_decode_tokens = max.clamp(1, MAX_DECODE_TOKENS_LIMIT);
    }

    /// Transcribe 16 kHz mono f32 samples, any length.
    ///
    /// `language` is an ISO 639-1 code (`"en"`, `"ja"`, ...), or `None` to detect it.
    /// `timestamps`:
    /// - `None`: text only, `tokens` is empty.
    /// - `Tokens` or `Words`: start and end of each word in seconds, as transformers'
    ///   `align_word_timestamps` (ja/zh: per token). Cohere has no finer unit than words.
    ///   Punctuation-only words get no time and are left out.
    /// - `Sentences`: those word times grouped into the sentences of the text. Our own, Cohere
    ///   only gives words.
    ///
    /// Times need `alignment_head.onnx` and `alignment_tokenizer.json`: a CTC head times words
    /// to 80 ms, a boundary head refines them to 10 ms.
    ///
    /// Audio over 30 s is split as in transformers: chunks of up to 35 s, cut at quiet points.
    /// Chunk texts are joined without spaces for ja/zh (or, with `None`, text that's mostly
    /// CJK), with a space otherwise.
    pub fn transcribe(
        &mut self,
        audio: &[f32],
        language: Option<&str>,
        mode: TranscriptMode,
        timestamps: Option<TimestampMode>,
    ) -> Result<TranscriptionResult> {
        let prompt = self.prompt(language, mode)?;
        if timestamps.is_some() && (self.aligner.is_none() || !self.model.has_alignment_head()) {
            return Err(Error::Config(
                "timestamps need alignment_head.onnx and alignment_tokenizer.json, from \
                 scripts/export_cohere_transcribe2.py"
                    .into(),
            ));
        }
        if audio.is_empty() {
            return Ok(TranscriptionResult {
                text: String::new(),
                tokens: Vec::new(),
            });
        }
        let mut texts = Vec::new();
        let mut words = Vec::new();
        // chunk start in seconds, counted in whole frames like transformers
        let mut offset = 0.0f64;
        for range in chunk_ranges(audio) {
            let features = self.features(&audio[range])?;
            let encoder_out = self.model.run_encoder(&features, timestamps.is_some())?;
            let tokens = self.decode_greedy(&prompt, &encoder_out)?;
            let text = self.decode_text(&tokens)?;
            let frames = features.shape()[1];
            if let (Some(states), Some(aligner)) = (&encoder_out.alignment, &self.aligner) {
                let logits = self.model.run_alignment_head(states, &features)?;
                let timed = aligner.time_words(
                    &self.tokenizer,
                    &text,
                    no_space(language, &text),
                    logits.word_timestamp.view(),
                    logits.word_boundary.view(),
                    frames,
                )?;
                let seconds = |frame: usize| {
                    ((offset + frame as f64 * FRAME_SECS) * 100.0).round() as f32 / 100.0
                };
                words.extend(timed.into_iter().map(|word| TimedToken {
                    text: word.text,
                    start: seconds(word.start),
                    end: seconds(word.end),
                }));
            }
            offset += frames as f64 * FRAME_SECS;
            texts.push(text);
        }
        let text = join_chunks(&texts, no_space(language, &texts.concat()));
        if timestamps == Some(TimestampMode::Sentences) {
            words = sentences_from_text(&text, &words);
        }
        Ok(TranscriptionResult {
            text,
            tokens: words,
        })
    }

    /// The decoder prompt: `language` `None` lets the model detect the language.
    fn prompt(&self, language: Option<&str>, mode: TranscriptMode) -> Result<Vec<i64>> {
        let t = &self.tokens;
        let lang_token = match language {
            Some(language) => self.lang_token(language)?,
            None => t.unklang,
        };
        let mode_token = match mode {
            TranscriptMode::Verbatim => t.verbatim,
            TranscriptMode::Clean => t.clean,
        };
        Ok(vec![
            t.decoder_start,
            t.startofcontext,
            t.sot,
            t.pnc,
            mode_token,
            lang_token,
        ])
    }

    fn lang_token(&self, language: &str) -> Result<i64> {
        self.lang_tokens.get(language).copied().ok_or_else(|| {
            Error::Config(format!(
                "Unsupported language '{}'. Supported: {:?}",
                language,
                self.supported_languages()
            ))
        })
    }

    /// Log-mel features of one chunk, `[1, T, N_MELS]`.
    fn features(&self, audio: &[f32]) -> Result<Array3<f32>> {
        // [T, N_MELS] after preemphasis, STFT, log-mel and per-feature norm, as
        // CohereAsrFeatureExtractor. Then a batch axis, made contiguous for ort.
        let mel_2d = extract_features_with_cache(
            audio.to_vec(),
            self.preprocessor.sampling_rate as u32,
            1,
            &self.preprocessor,
            &self.feature_cache,
        )?;
        Ok(mel_2d.insert_axis(Axis(0)).as_standard_layout().to_owned())
    }

    /// Detokenise (skip special tokens).
    fn decode_text(&self, token_ids: &[i64]) -> Result<String> {
        let text = self
            .tokenizer
            .decode(
                &token_ids.iter().map(|&i| i as u32).collect::<Vec<_>>(),
                true,
            )
            .map_err(|e| Error::Tokenizer(format!("Failed to decode tokens: {e}")))?;
        Ok(text.trim().to_string())
    }

    /// Greedy autoregressive decode using the merged decoder's growing
    /// `past_key_values` cache. The first call feeds the prompt and lets
    /// the model populate the cross-attention encoder cache; subsequent
    /// calls feed one token at a time.
    fn decode_greedy(
        &mut self,
        prompt: &[i64],
        encoder_out: &CohereEncoderOutput,
    ) -> Result<Vec<i64>> {
        let mut past_kv = self.model.empty_cache();
        let mut output_tokens: Vec<i64> = Vec::new();

        // First step: feed entire prompt
        let prompt_tensor = Array2::from_shape_vec((1, prompt.len()), prompt.to_vec())
            .map_err(|e| Error::Model(format!("Prompt tensor shape error: {e}")))?;
        let (logits, new_past) =
            self.model
                .run_decoder_step(&prompt_tensor, &past_kv, encoder_out)?;
        past_kv = new_past;

        let mut next_token = argmax(logits.as_slice().unwrap());
        if next_token == self.tokens.eos {
            return Ok(output_tokens);
        }
        output_tokens.push(next_token);

        // Continue one token at a time up to the configured max.
        for _ in 1..self.max_decode_tokens {
            let token_tensor = Array2::from_shape_vec((1, 1), vec![next_token])
                .map_err(|e| Error::Model(format!("Token tensor shape error: {e}")))?;
            let (logits, new_past) =
                self.model
                    .run_decoder_step(&token_tensor, &past_kv, encoder_out)?;
            past_kv = new_past;

            next_token = argmax(logits.as_slice().unwrap());
            if next_token == self.tokens.eos {
                break;
            }
            output_tokens.push(next_token);

            // Detect n-gram repetition: if the last N tokens match a
            // previous sequence the model is stuck in a loop.
            if let Some(repeat_len) = find_ngram_repetition(&output_tokens, 8) {
                output_tokens.truncate(output_tokens.len() - repeat_len);
                break;
            }
        }

        Ok(output_tokens)
    }

    /// Sorted list of supported ISO 639-1 language codes.
    pub fn supported_languages(&self) -> Vec<String> {
        let mut langs: Vec<String> = self.lang_tokens.keys().cloned().collect();
        langs.sort();
        langs
    }
}

/// Auto language, verbatim. `None` gives text only; see [`CohereASR::transcribe`].
impl Transcriber for CohereASR {
    fn transcribe_samples(
        &mut self,
        audio: Vec<f32>,
        sample_rate: u32,
        channels: u16,
        mode: Option<TimestampMode>,
    ) -> Result<TranscriptionResult> {
        if sample_rate != self.preprocessor.sampling_rate as u32 {
            return Err(Error::Audio(format!(
                "Audio sample rate {sample_rate} doesn't match expected {}. Please resample your audio first.",
                self.preprocessor.sampling_rate
            )));
        }
        let audio = to_mono(audio, channels);
        self.transcribe(&audio, None, TranscriptMode::Verbatim, mode)
    }
}

/// Look up a special token id by literal, returning a clear error if it's
/// not present in the tokenizer vocabulary.
fn require_token(tokenizer: &Tokenizer, literal: &str) -> Result<i64> {
    tokenizer
        .token_to_id(literal)
        .map(|id| id as i64)
        .ok_or_else(|| Error::Tokenizer(format!("Tokenizer is missing required token {literal}")))
}

/// Chunks for long audio, as transformers' `_split_audio_chunks_energy`: up to 30 s is one
/// chunk, longer is cut at most every 35 s, at the quietest 100 ms of the 5 s before the cut.
fn chunk_ranges(audio: &[f32]) -> Vec<Range<usize>> {
    let total = audio.len();
    let mut chunks = Vec::new();
    let mut start = 0;
    loop {
        if start + CHUNK_SAMPLES >= total {
            chunks.push(start..total);
            return chunks;
        }
        let end = start + CHUNK_SAMPLES;
        let cut = quietest_window(audio, end - CUT_SEARCH_SAMPLES, end).clamp(start + 1, total);
        chunks.push(start..cut);
        start = cut;
    }
}

/// Start of the window with the lowest RMS energy among the windows of `audio[start..end]`
/// that start every 100 ms; the first one on ties.
fn quietest_window(audio: &[f32], start: usize, end: usize) -> usize {
    let len = end - start;
    if len <= ENERGY_WINDOW_SAMPLES {
        return (start + end) / 2;
    }
    let mut quietest = (f64::INFINITY, start);
    for offset in (0..len - ENERGY_WINDOW_SAMPLES).step_by(ENERGY_WINDOW_SAMPLES) {
        let window = &audio[start + offset..start + offset + ENERGY_WINDOW_SAMPLES];
        let power = window
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>();
        let energy = (power / ENERGY_WINDOW_SAMPLES as f64).sqrt();
        if energy < quietest.0 {
            quietest = (energy, start + offset);
        }
    }
    quietest.1
}

/// No spaces between words: ja/zh, or with auto language, text that's mostly CJK.
fn no_space(language: Option<&str>, text: &str) -> bool {
    match language {
        Some(language) => NO_SPACE_LANGUAGES.contains(&language),
        None => mostly_chinese_or_japanese(text),
    }
}

/// Joins chunk texts, skipping empty ones (as transformers' `_reassemble_chunk_texts`).
fn join_chunks(texts: &[String], no_space: bool) -> String {
    let parts: Vec<&str> = texts
        .iter()
        .map(|text| text.trim())
        .filter(|text| !text.is_empty())
        .collect();
    parts.join(if no_space { "" } else { " " })
}

/// Whether most letters are Chinese characters or kana (transformers'
/// `_is_chinese_or_japanese_script`).
fn mostly_chinese_or_japanese(text: &str) -> bool {
    let is_cjk = |c: char| {
        matches!(
            u32::from(c),
            0x4E00..=0x9FFF
                | 0x3400..=0x4DBF
                | 0x20000..=0x2A6DF
                | 0x2A700..=0x2B73F
                | 0x2B740..=0x2B81F
                | 0x2B820..=0x2CEAF
                | 0xF900..=0xFAFF
                | 0x2F800..=0x2FA1F
                | 0x3040..=0x30FF
                | 0x31F0..=0x31FF
                | 0xFF66..=0xFF9F
        )
    };
    let (letters, cjk) = text
        .chars()
        .filter(|c| c.is_alphabetic())
        .fold((0, 0), |(letters, cjk), c| {
            (letters + 1, cjk + usize::from(is_cjk(c)))
        });
    2 * cjk > letters
}

/// Check if the token sequence ends with a repeated n-gram of length
/// `>= min_len`. Returns `Some(repeat_len)` if the last `repeat_len` tokens
/// are an exact copy of the preceding segment.
fn find_ngram_repetition(tokens: &[i64], min_len: usize) -> Option<usize> {
    let n = tokens.len();
    if n < min_len * 2 {
        return None;
    }
    for repeat_len in min_len..=(n / 2) {
        let tail = &tokens[n - repeat_len..];
        let prev = &tokens[n - 2 * repeat_len..n - repeat_len];
        if tail == prev {
            return Some(repeat_len);
        }
    }
    None
}

/// Greedy argmax over a slice of f32 logits.
fn argmax(logits: &[f32]) -> i64 {
    crate::tensor_utils::argmax_f32(logits.iter().copied()).0 as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_argmax() {
        assert_eq!(argmax(&[0.1, 0.5, 0.3, 0.9, 0.2]), 3);
        assert_eq!(argmax(&[1.0, 0.0, 0.0]), 0);
    }

    #[test]
    fn test_supported_languages_count() {
        // Cohere Transcribe officially ships trained weights for 14 languages
        assert_eq!(SUPPORTED_LANGUAGES.len(), 14);
    }

    #[test]
    fn test_ngram_repetition_detection() {
        // No repetition
        assert_eq!(find_ngram_repetition(&[1, 2, 3, 4, 5, 6, 7, 8], 4), None);

        // Repeated 4-gram: [1,2,3,4] appears twice
        assert_eq!(find_ngram_repetition(&[1, 2, 3, 4, 1, 2, 3, 4], 4), Some(4));

        // Repeated 8-gram
        let mut tokens = vec![10, 20, 30, 40, 50, 60, 70, 80];
        tokens.extend_from_slice(&[10, 20, 30, 40, 50, 60, 70, 80]);
        assert_eq!(find_ngram_repetition(&tokens, 8), Some(8));

        // Too short to detect
        assert_eq!(find_ngram_repetition(&[1, 2, 1, 2], 4), None);
    }

    #[test]
    fn audio_up_to_30_s_is_one_chunk() {
        let chunks = chunk_ranges(&vec![0.1; 30 * 16_000]);
        assert_eq!((chunks.len(), chunks[0].clone()), (1, 0..30 * 16_000));
        let chunks = chunk_ranges(&[]);
        assert_eq!((chunks.len(), chunks[0].clone()), (1, 0..0));
    }

    #[test]
    fn long_audio_is_cut_at_the_quietest_window_of_the_last_5_s() {
        let mut audio = vec![0.5f32; 70 * 16_000];
        // a quiet 100 ms window 32 s in, inside the search range of the first cut (30 s to 35 s)
        let quiet = 32 * 16_000;
        audio[quiet..quiet + ENERGY_WINDOW_SAMPLES].fill(0.0);
        let chunks = chunk_ranges(&audio);
        assert_eq!(chunks[0], 0..quiet);
        assert_eq!(chunks[1].start, quiet);
        assert_eq!(chunks.last().unwrap().end, audio.len());
        assert!(chunks.iter().all(|c| c.len() <= CHUNK_SAMPLES));
        assert!(chunks.windows(2).all(|w| w[0].end == w[1].start));
    }

    #[test]
    fn chunk_texts_are_joined_without_empty_chunks() {
        let texts = ["Hello there. ", "", " How are you?"].map(String::from);
        assert_eq!(join_chunks(&texts, false), "Hello there. How are you?");
        let texts = ["今日は", "いい天気"].map(String::from);
        assert_eq!(join_chunks(&texts, true), "今日はいい天気");
    }

    #[test]
    fn chinese_and_japanese_script_is_detected_by_most_letters() {
        assert!(mostly_chinese_or_japanese("很多人认为他们并非恐龙。"));
        assert!(mostly_chinese_or_japanese("ロスB数が小さいほど"));
        assert!(!mostly_chinese_or_japanese(
            "Depuis la fondation d'Asunción en 1537"
        ));
        assert!(!mostly_chinese_or_japanese(""));
    }
}
