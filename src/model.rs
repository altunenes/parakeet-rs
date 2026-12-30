use crate::batch;
#[cfg(feature = "burn")]
use crate::burn_backend::ctc::CtcModel;
use crate::config::ModelConfig;
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
use ndarray::{Array2, Array3, s};
#[cfg(feature = "ort")]
use ort::session::Session;
use std::path::Path;

pub struct ParakeetModel {
    backend: Backend,
    config: ModelConfig,
    limits: batch::Limits,
}

/// The model, on whichever backend its execution configuration selects.
enum Backend {
    #[cfg(feature = "ort")]
    Ort(Session),
    #[cfg(feature = "burn")]
    Burn(Box<CtcModel>),
}

impl ParakeetModel {
    pub fn from_pretrained<P: AsRef<Path>>(model_path: P) -> Result<Self> {
        Self::from_pretrained_with_config(model_path, ExecutionConfig::default())
    }

    pub fn from_pretrained_with_config<P: AsRef<Path>>(
        model_path: P,
        exec_config: ExecutionConfig,
    ) -> Result<Self> {
        let model_path = model_path.as_ref();

        // Use default config (hardcoded constants for Parakeet-CTC-0.6b: please see: json files https://huggingface.co/onnx-community/parakeet-ctc-0.6b-ONNX/tree/main)
        let config = ModelConfig::default();
        let limits = batch::Limits::new(&exec_config);

        #[cfg(feature = "burn")]
        if exec_config.execution_provider.is_burn() {
            let model = CtcModel::load(model_path, exec_config.execution_provider)?;
            return Ok(Self {
                backend: Backend::Burn(Box::new(model)),
                config,
                limits,
            });
        }
        #[cfg(feature = "ort")]
        {
            let session = exec_config.build_session(model_path)?;
            Ok(Self {
                backend: Backend::Ort(session),
                config,
                limits,
            })
        }
        #[cfg(not(feature = "ort"))]
        {
            Err(Error::Config(format!(
                "{:?} needs the `ort` feature",
                exec_config.execution_provider
            )))
        }
    }

    /// Logits `[frames, vocab]` for features `[time, mels]`.
    pub fn forward(&mut self, features: Array2<f32>) -> Result<Array2<f32>> {
        let mut logits = self.encode(&[&features])?;
        Ok(logits.pop().expect("one output per clip"))
    }

    /// Like [`Self::forward`], for several clips. Batched within the limits of the execution config.
    pub(crate) fn run(&mut self, clips: &[Array2<f32>]) -> Vec<Result<Array2<f32>>> {
        let vocab = self.config.vocab_size;
        let mut results: Vec<_> = clips
            .iter()
            .map(|_| Ok(Array2::zeros((0, vocab))))
            .collect();
        let lengths: Vec<usize> = clips.iter().map(Array2::nrows).collect();
        let order = batch::longest_first(&lengths);
        let runs = batch::in_batches(&order, &lengths, self.limits, |group| {
            self.encode(&group.iter().map(|&i| &clips[i]).collect::<Vec<_>>())
        });
        for (i, result) in runs {
            results[i] = result;
        }
        results
    }

    /// One run over clips padded to the longest. Returns the logits without the padding.
    fn encode(&mut self, clips: &[&Array2<f32>]) -> Result<Vec<Array2<f32>>> {
        let time = clips.iter().map(|c| c.nrows()).max().unwrap_or(0);
        let mels = clips.first().map_or(0, |c| c.ncols());
        let mut input = Array3::<f32>::zeros((clips.len(), time, mels));
        let mut mask = Array2::<i64>::zeros((clips.len(), time));
        for (row, clip) in clips.iter().enumerate() {
            input.slice_mut(s![row, ..clip.nrows(), ..]).assign(clip);
            mask.slice_mut(s![row, ..clip.nrows()]).fill(1);
        }

        let logits = match &mut self.backend {
            #[cfg(feature = "ort")]
            Backend::Ort(session) => {
                let outputs = session.run(ort::inputs!(
                    "input_features" => ort::value::Value::from_array(input)?,
                    "attention_mask" => ort::value::Value::from_array(mask)?
                ))?;
                crate::tensor_utils::extract_3d_f32(&outputs["logits"], "logits")?
            }
            #[cfg(feature = "burn")]
            Backend::Burn(model) => model.run(input.view(), mask)?,
        };
        if logits.shape()[0] != clips.len() {
            return Err(Error::Model(format!(
                "Expected logits for {} clips, got {}",
                clips.len(),
                logits.shape()[0]
            )));
        }
        Ok(logits
            .outer_iter()
            .zip(clips)
            .map(|(row, clip)| {
                let frames = clip.nrows().div_ceil(batch::SUBSAMPLING).min(row.nrows());
                row.slice(s![..frames, ..]).to_owned()
            })
            .collect())
    }

    pub fn config(&self) -> &ModelConfig {
        &self.config
    }

    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    pub fn pad_token_id(&self) -> usize {
        self.config.pad_token_id
    }
}
