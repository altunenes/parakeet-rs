use crate::batch::Limits;
#[cfg(feature = "burn")]
use crate::burn_backend::unified::{UnifiedDecoderJoint, UnifiedEncoder};
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
#[cfg(feature = "ort")]
use crate::tensor_utils::{extract_1d_i64, extract_3d_f32, extract_4d_f32, extract_flat_f32};
use ndarray::{s, Array1, Array2, Array3, Array4};
#[cfg(feature = "ort")]
use ort::session::Session;
use std::path::{Path, PathBuf};

/// Language id NeMo uses for `auto` in the multilingual Unified model.
pub const AUTO_PROMPT: i64 = 127;

#[derive(Debug, Clone, Copy)]
pub struct UnifiedModelConfig {
    pub vocab_size: usize,
    pub blank_id: usize,
    pub decoder_lstm_dim: usize,
    pub decoder_lstm_layers: usize,
    pub subsampling_factor: usize,
}

impl Default for UnifiedModelConfig {
    fn default() -> Self {
        Self {
            vocab_size: 1025,
            blank_id: 1024,
            decoder_lstm_dim: 640,
            decoder_lstm_layers: 2,
            subsampling_factor: 8,
        }
    }
}

pub struct ParakeetUnifiedModel {
    encoder: Encoder,
    decoder_joint: DecoderJoint,
    pub config: UnifiedModelConfig,
    /// The multilingual export takes a language id (`prompt_index`) on the encoder.
    pub has_prompt: bool,
    pub(crate) limits: Limits,
}

/// The encoder graph, on whichever backend the execution configuration selects.
enum Encoder {
    #[cfg(feature = "ort")]
    Ort(Session),
    #[cfg(feature = "burn")]
    Burn(Box<UnifiedEncoder>),
}

/// The decoder/joint graph, on whichever backend the execution configuration selects.
enum DecoderJoint {
    #[cfg(feature = "ort")]
    Ort(Session),
    #[cfg(feature = "burn")]
    Burn(Box<UnifiedDecoderJoint>),
}

impl ParakeetUnifiedModel {
    pub fn from_pretrained<P: AsRef<Path>>(
        model_dir: P,
        exec_config: ExecutionConfig,
        config: UnifiedModelConfig,
    ) -> Result<Self> {
        let model_dir = model_dir.as_ref();
        let limits = Limits::new(&exec_config);
        // burn runs fp32 exports only, so it skips int8 files.
        let int8 = !exec_config.execution_provider.is_burn();
        let encoder_path = Self::find_encoder(model_dir, int8)?;
        let decoder_joint_path = Self::find_decoder_joint(model_dir, int8)?;

        #[cfg(feature = "burn")]
        if exec_config.execution_provider.is_burn() {
            let provider = exec_config.execution_provider;
            let encoder = UnifiedEncoder::load(&encoder_path, provider)?;
            // The decoder/joint runs once per token: keep it off the GPU.
            let provider = provider.per_token_provider();
            let decoder =
                UnifiedDecoderJoint::load(&decoder_joint_path, provider, encoder.has_prompt())?;
            return Ok(Self {
                has_prompt: encoder.has_prompt(),
                encoder: Encoder::Burn(Box::new(encoder)),
                decoder_joint: DecoderJoint::Burn(Box::new(decoder)),
                config,
                limits,
            });
        }
        #[cfg(feature = "ort")]
        {
            let encoder = exec_config.build_session(&encoder_path)?;
            let decoder_joint = exec_config.build_session(&decoder_joint_path)?;
            let has_prompt = encoder.inputs().iter().any(|i| i.name() == "prompt_index");
            Ok(Self {
                has_prompt,
                encoder: Encoder::Ort(encoder),
                decoder_joint: DecoderJoint::Ort(decoder_joint),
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

    fn find_encoder(dir: &Path, int8: bool) -> Result<PathBuf> {
        let candidates = ["encoder.onnx", "encoder.int8.onnx", "encoder-model.onnx"];
        for candidate in candidates.iter().filter(|c| int8 || !c.contains(".int8.")) {
            let path = dir.join(candidate);
            if path.exists() {
                return Ok(path);
            }
        }

        Err(Error::Config(format!(
            "No unified encoder model found in {}",
            dir.display()
        )))
    }

    fn find_decoder_joint(dir: &Path, int8: bool) -> Result<PathBuf> {
        let candidates = [
            "decoder_joint.onnx",
            "decoder_joint.int8.onnx",
            "decoder_joint-model.onnx",
        ];
        for candidate in candidates.iter().filter(|c| int8 || !c.contains(".int8.")) {
            let path = dir.join(candidate);
            if path.exists() {
                return Ok(path);
            }
        }

        Err(Error::Config(format!(
            "No unified decoder_joint model found in {}",
            dir.display()
        )))
    }

    /// `prompt_index` is the language id, used only by the multilingual export.
    pub fn run_encoder(
        &mut self,
        features: &Array2<f32>,
        prompt_index: Option<i64>,
    ) -> Result<(Array3<f32>, i64)> {
        let (encoded, lengths) = self.encode(&[features], prompt_index)?;
        Ok((encoded, lengths[0]))
    }

    /// Encodes clips in one run, padded to the longest: `[batch, dim, frames]` and the valid
    /// frames of each.
    pub(crate) fn encode(
        &mut self,
        clips: &[&Array2<f32>],
        prompt_index: Option<i64>,
    ) -> Result<(Array3<f32>, Vec<i64>)> {
        let time = clips.iter().map(|c| c.nrows()).max().unwrap_or(0);
        let mels = clips.first().map_or(0, |c| c.ncols());
        let mut input = Array3::<f32>::zeros((clips.len(), mels, time));
        for (mut row, clip) in input.outer_iter_mut().zip(clips) {
            row.slice_mut(s![.., ..clip.nrows()]).assign(&clip.t());
        }
        let lengths: Vec<i64> = clips.iter().map(|c| c.nrows() as i64).collect();
        let prompt = prompt_index.unwrap_or(AUTO_PROMPT);

        let (encoded, frames) = match &mut self.encoder {
            #[cfg(feature = "ort")]
            Encoder::Ort(session) => {
                let mut inputs = ort::inputs!(
                    "audio_signal" => ort::value::Value::from_array(input)?,
                    "length" => ort::value::Value::from_array(Array1::from_vec(lengths))?
                );
                if self.has_prompt {
                    let index = Array1::from_elem(clips.len(), prompt);
                    inputs.push((
                        "prompt_index".into(),
                        ort::value::Value::from_array(index)?.into(),
                    ));
                }
                let outputs = session.run(inputs)?;
                let frames = extract_1d_i64(&outputs["encoded_lengths"], "encoder lengths")?;
                (
                    extract_3d_f32(&outputs["outputs"], "encoder output")?,
                    frames.to_vec(),
                )
            }
            #[cfg(feature = "burn")]
            Encoder::Burn(encoder) => encoder.run(input.view(), lengths, prompt)?,
        };
        if encoded.shape()[0] != clips.len() || frames.len() != clips.len() {
            return Err(Error::Model(format!(
                "encoder returned {} clips for a batch of {}",
                encoded.shape()[0],
                clips.len()
            )));
        }
        Ok((encoded, frames))
    }

    pub fn run_decoder(
        &mut self,
        encoder_frame: &Array3<f32>,
        target_token: i32,
        state_1: &Array3<f32>,
        state_2: &Array3<f32>,
    ) -> Result<(Array1<f32>, Array3<f32>, Array3<f32>)> {
        self.joint(
            encoder_frame.clone(),
            vec![target_token],
            state_1.clone(),
            state_2.clone(),
        )
    }

    /// One decoder/joint run for encoder frames `[batch, dim, 1]`, one token per clip and the
    /// states `[layers, batch, hidden]`. Returns the logits, row by row, and the new states.
    pub(crate) fn joint(
        &mut self,
        frames: Array3<f32>,
        tokens: Vec<i32>,
        state_1: Array3<f32>,
        state_2: Array3<f32>,
    ) -> Result<(Array1<f32>, Array3<f32>, Array3<f32>)> {
        match &mut self.decoder_joint {
            #[cfg(feature = "ort")]
            DecoderJoint::Ort(session) => {
                let batch = tokens.len();
                let targets = Array2::from_shape_vec((batch, 1), tokens)
                    .map_err(|e| Error::Model(format!("Failed to create targets: {e}")))?;
                let target_length = Array1::from_elem(batch, 1i32);

                let outputs = session.run(ort::inputs![
                    "encoder_outputs" => ort::value::Value::from_array(frames)?,
                    "targets" => ort::value::Value::from_array(targets)?,
                    "target_length" => ort::value::Value::from_array(target_length)?,
                    "input_states_1" => ort::value::Value::from_array(state_1)?,
                    "input_states_2" => ort::value::Value::from_array(state_2)?
                ])?;

                let logits = extract_flat_f32(&outputs["outputs"], "logits")?;
                let new_state_1 = extract_3d_f32(&outputs["output_states_1"], "state_1")?;
                let new_state_2 = extract_3d_f32(&outputs["output_states_2"], "state_2")?;

                Ok((logits, new_state_1, new_state_2))
            }
            #[cfg(feature = "burn")]
            DecoderJoint::Burn(decoder) => {
                decoder.step(frames.view(), &tokens, state_1.view(), state_2.view())
            }
        }
    }

    /// Joint logits over every encoder frame in `frames` `(1, hidden, T)` and every
    /// prefix of each target sequence, all from the same predictor state. Each sequence
    /// starts with the token the predictor consumes first. Returns
    /// `(batch, T, longest target, vocab)`; shorter targets are padded with blank.
    /// The decoder/joint takes one target token per call, so this runs one prefix
    /// level at a time.
    pub fn run_joint_grid(
        &mut self,
        frames: &Array3<f32>,
        targets: &[Vec<i32>],
        state_1: &Array3<f32>,
        state_2: &Array3<f32>,
    ) -> Result<Array4<f32>> {
        let batch = targets.len();
        let time = frames.shape()[2];
        let max_len = targets.iter().map(Vec::len).max().unwrap_or(0);
        if batch == 0 || max_len == 0 || time == 0 {
            return Err(Error::Model("run_joint_grid: empty input".into()));
        }
        let repeat = |state: &Array3<f32>| {
            let (layers, dim) = (state.shape()[0], state.shape()[2]);
            state
                .broadcast((layers, batch, dim))
                .map(|s| s.to_owned())
                .ok_or_else(|| Error::Model("run_joint_grid: bad state shape".into()))
        };
        let (mut state_1, mut state_2) = (repeat(state_1)?, repeat(state_2)?);
        let blank = self.config.blank_id as i32;
        let mut grid: Option<Array4<f32>> = None;
        for u in 0..max_len {
            let tokens: Vec<i32> = targets
                .iter()
                .map(|t| t.get(u).copied().unwrap_or(blank))
                .collect();
            let (logits, next_1, next_2) = self.joint_level(frames, &tokens, &state_1, &state_2)?;
            let vocab = logits.shape()[2];
            grid.get_or_insert_with(|| Array4::zeros((batch, time, max_len, vocab)))
                .slice_mut(s![.., .., u, ..])
                .assign(&logits);
            (state_1, state_2) = (next_1, next_2);
        }
        grid.ok_or_else(|| Error::Model("run_joint_grid: empty input".into()))
    }

    /// One target token per sequence over every frame: logits `(batch, T, vocab)` and
    /// the states after consuming the tokens. `state_*` are `(layers, batch, hidden)`.
    fn joint_level(
        &mut self,
        frames: &Array3<f32>,
        tokens: &[i32],
        state_1: &Array3<f32>,
        state_2: &Array3<f32>,
    ) -> Result<(Array3<f32>, Array3<f32>, Array3<f32>)> {
        let (batch, time) = (tokens.len(), frames.shape()[2]);
        match &mut self.decoder_joint {
            #[cfg(feature = "ort")]
            DecoderJoint::Ort(session) => {
                let encoder = frames
                    .broadcast((batch, frames.shape()[1], time))
                    .ok_or_else(|| Error::Model("run_joint_grid: bad frame shape".into()))?
                    .to_owned();
                let targets = Array2::from_shape_vec((batch, 1), tokens.to_vec())
                    .map_err(|e| Error::Model(format!("run_joint_grid: {e}")))?;
                let outputs = session.run(ort::inputs![
                    "encoder_outputs" => ort::value::Value::from_array(encoder)?,
                    "targets" => ort::value::Value::from_array(targets)?,
                    "target_length" => ort::value::Value::from_array(Array1::from_elem(batch, 1i32))?,
                    "input_states_1" => ort::value::Value::from_array(state_1.clone())?,
                    "input_states_2" => ort::value::Value::from_array(state_2.clone())?
                ])?;
                let logits = extract_4d_f32(&outputs["outputs"], "joint logits")?;
                if logits.shape()[..3] != [batch, time, 1] {
                    return Err(Error::Model(format!(
                        "run_joint_grid: unexpected joint output shape {:?}",
                        logits.shape()
                    )));
                }
                Ok((
                    logits.index_axis_move(ndarray::Axis(2), 0),
                    extract_3d_f32(&outputs["output_states_1"], "state_1")?,
                    extract_3d_f32(&outputs["output_states_2"], "state_2")?,
                ))
            }
            #[cfg(feature = "burn")]
            DecoderJoint::Burn(decoder) => {
                let mut logits = Vec::new();
                let (mut next_1, mut next_2) = (state_1.clone(), state_2.clone());
                for (b, &token) in tokens.iter().enumerate() {
                    let s1 = state_1.slice(s![.., b..b + 1, ..]);
                    let s2 = state_2.slice(s![.., b..b + 1, ..]);
                    for t in 0..time {
                        let frame = frames.slice(s![.., .., t..t + 1]);
                        let (row, n1, n2) = decoder.step(frame, &[token], s1, s2)?;
                        logits.extend(row);
                        // The new state does not depend on the frame.
                        next_1.slice_mut(s![.., b..b + 1, ..]).assign(&n1);
                        next_2.slice_mut(s![.., b..b + 1, ..]).assign(&n2);
                    }
                }
                let vocab = logits.len() / (batch * time).max(1);
                let logits = Array3::from_shape_vec((batch, time, vocab), logits)
                    .map_err(|e| Error::Model(format!("run_joint_grid: {e}")))?;
                Ok((logits, next_1, next_2))
            }
        }
    }
}
