use crate::audio::{self, FeatureCache};
use crate::batch;
use crate::config::PreprocessorConfig;
use crate::decoder::{ParakeetDecoder, TranscriptionResult};
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
use crate::model::ParakeetModel;
use crate::timestamps::{process_timestamps, rebuild_text, TimestampMode};
use crate::transcriber::Transcriber;
use std::path::{Path, PathBuf};

pub struct Parakeet {
    model: ParakeetModel,
    decoder: ParakeetDecoder,
    preprocessor_config: PreprocessorConfig,
    feature_cache: FeatureCache,
    model_dir: PathBuf,
    /// Longest piece the model gets, in samples. `None`: any length.
    chunk: Option<usize>,
}

impl Parakeet {
    /// Load Parakeet model from path with optional configuration.
    ///
    /// # Arguments
    /// * `path` - Directory containing model files, or path to specific model file
    /// * `config` - Execution configuration; ONNX Runtime needs one with an environment
    ///
    /// # Examples
    /// ```no_run
    /// # #[cfg(feature = "ort")]
    /// # fn main() -> Result<(), Box<dyn std::error::Error>> {
    /// use parakeet_rs::{ExecutionConfig, Parakeet};
    ///
    /// // One ONNX Runtime environment per process, shared by every model
    /// let env = parakeet_rs::ort::init().build()?;
    /// let config = ExecutionConfig::new().with_environment(env);
    ///
    /// // Load from directory on the CPU
    /// let parakeet = Parakeet::from_pretrained(".", Some(config.clone()))?;
    ///
    /// // Or load from specific model file
    /// let parakeet = Parakeet::from_pretrained("model_q4.onnx", Some(config))?;
    /// # Ok(())
    /// # }
    /// # #[cfg(not(feature = "ort"))]
    /// # fn main() {}
    /// ```
    ///
    /// For GPU acceleration, enable the corresponding feature (cuda, tensorrt, webgpu, etc.)
    /// and pass an `ExecutionConfig` with the desired execution provider.
    pub fn from_pretrained<P: AsRef<Path>>(
        path: P,
        config: Option<ExecutionConfig>,
    ) -> Result<Self> {
        let path = path.as_ref();

        // Determine if path is a directory or file
        let (model_path, tokenizer_path, model_dir) = if path.is_dir() {
            // Directory mode: auto-detect model file
            let model_path = Self::find_model_file(path)?;
            let tokenizer_path = path.join("tokenizer.json");
            (model_path, tokenizer_path, path.to_path_buf())
        } else if path.is_file() {
            // File mode: path points directly to model file
            let model_dir = path
                .parent()
                .ok_or_else(|| Error::Config("Invalid model path".to_string()))?;
            let tokenizer_path = model_dir.join("tokenizer.json");
            (path.to_path_buf(), tokenizer_path, model_dir.to_path_buf())
        } else {
            return Err(Error::Config(format!(
                "Path does not exist: {}",
                path.display()
            )));
        };

        // Check tokenizer exists
        if !tokenizer_path.exists() {
            return Err(Error::Config(format!(
                "Required file 'tokenizer.json' not found in {}",
                model_dir.display()
            )));
        }

        let preprocessor_config = PreprocessorConfig::default();
        let exec_config = config.unwrap_or_default();

        let model = ParakeetModel::from_pretrained_with_config(&model_path, exec_config)?;
        let decoder = ParakeetDecoder::from_pretrained(&tokenizer_path)?;
        let feature_cache = FeatureCache::from_config(&preprocessor_config);

        Ok(Self {
            model,
            decoder,
            preprocessor_config,
            feature_cache,
            model_dir,
            chunk: Some(batch::DEFAULT_CHUNK),
        })
    }

    fn find_model_file(dir: &Path) -> Result<PathBuf> {
        // Priority order: model.onnx > model_fp16.onnx > model_int8.onnx > model_q4.onnx
        let candidates = [
            "model.onnx",
            "model_fp16.onnx",
            "model_int8.onnx",
            "model_q4.onnx",
        ];

        for candidate in &candidates {
            let path = dir.join(candidate);
            if path.exists() {
                return Ok(path);
            }
        }

        // If none of the standard names found, search for any .onnx file
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|s| s.to_str()) == Some("onnx") {
                    return Ok(path);
                }
            }
        }

        Err(Error::Config(format!(
            "No model file (*.onnx) found in directory: {}",
            dir.display()
        )))
    }

    /// Longer audio is cut at pauses into pieces of up to `seconds` (default 60, at least 5) and
    /// joined back. `None` gives the model the whole audio: more context, but memory grows fast
    /// and it stops working at about 4 to 5 minutes.
    pub fn set_chunk_seconds(&mut self, seconds: Option<f32>) {
        self.chunk = seconds.map(batch::chunk_samples);
    }

    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }
    pub fn preprocessor_config(&self) -> &PreprocessorConfig {
        &self.preprocessor_config
    }
}

impl Transcriber for Parakeet {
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
        let mode = mode.unwrap_or(TimestampMode::Tokens);
        let (config, cache) = (&self.preprocessor_config, &self.feature_cache);
        let mut features = Vec::new();
        let starts = clips
            .into_iter()
            .map(|audio| {
                let audio = audio::to_mono(audio, channels);
                let pieces = batch::split_features(&audio, sample_rate, self.chunk, config, cache)?;
                let (starts, pieces): (Vec<_>, Vec<_>) =
                    pieces.into_iter().map(|(f, p)| (f.start, p)).unzip();
                features.extend(pieces);
                Ok(starts)
            })
            .collect();
        batch::regroup(starts, self.model.run(&features))
            .into_iter()
            .map(|pieces| {
                let mut tokens = Vec::new();
                for (offset, logits) in pieces? {
                    let found = self.decoder.best_tokens(&logits);
                    tokens.extend(
                        found
                            .into_iter()
                            .map(|(id, start, end)| (id, start + offset, end + offset)),
                    );
                }
                let mut result =
                    self.decoder
                        .to_text(&tokens, config.hop_length, config.sampling_rate)?;

                // Process timestamps to requested output mode
                result.tokens = process_timestamps(&result.tokens, mode);

                // Rebuild full text from processed tokens to ensure consistency
                result.text = rebuild_text(&result.tokens, mode);
                Ok(result)
            })
            .collect()
    }
}
