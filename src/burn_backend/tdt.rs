//! Parakeet TDT encoder and decoder/joint on burn.

#[cfg(feature = "sortformer")]
use super::generated::{multitalker_tdt_encoder, multitalker_tdt_encoder_weights};
use super::generated::{
    tdt_decoder_joint, tdt_decoder_joint_weights, tdt_encoder, tdt_encoder_weights,
};
use super::{array3, guard, ints, onnx, tensor3, vec_f32, vec_i64};
use crate::error::{Error, Result};
use crate::execution::ExecutionProvider;
use crate::model_tdt::SpeakerMasks;
use burn::tensor::Device;
use ndarray::{Array3, ArrayView3};
use std::path::Path;

enum EncoderModel {
    Plain(Box<tdt_encoder::Model>),
    #[cfg(feature = "sortformer")]
    Multitalker(Box<multitalker_tdt_encoder::Model>),
}

pub(crate) struct TdtEncoder {
    model: EncoderModel,
    device: Device,
}

impl TdtEncoder {
    pub(crate) fn load(path: &Path, provider: ExecutionProvider) -> Result<Self> {
        let device = super::device(provider)?;
        let file = onnx::OnnxFile::open(path)?;
        let multitalker = file
            .info
            .inputs
            .iter()
            .any(|(name, _)| name == "spk_targets");
        let model = if multitalker {
            load_multitalker(&file, &device)?
        } else {
            let mut model = guard("allocating the model", || tdt_encoder::Model::new(&device))?;
            file.load(&mut model, tdt_encoder_weights::WEIGHTS)?;
            EncoderModel::Plain(Box::new(model))
        };
        Ok(Self { model, device })
    }

    /// Every multitalker export burn can load has the speaker gate.
    pub(crate) fn has_speaker_gate(&self) -> bool {
        !matches!(self.model, EncoderModel::Plain(_))
    }

    /// `features` is `[batch, n_mels, time]`, `lengths` the frames of each clip; returns the
    /// encoder output `[batch, dim, frames]` and the valid frames of each. `masks`: multitalker
    /// only.
    pub(crate) fn run(
        &self,
        features: Array3<f32>,
        lengths: Vec<i64>,
        masks: Option<SpeakerMasks>,
    ) -> Result<(Array3<f32>, Vec<i64>)> {
        guard("running the encoder", || {
            let device = &self.device;
            let batch = lengths.len();
            let audio = tensor3(features.view(), device);
            let length = ints(lengths, [batch], device);
            let (out, len) = match (&self.model, masks) {
                (EncoderModel::Plain(model), None) => model.forward(audio, length),
                #[cfg(feature = "sortformer")]
                (EncoderModel::Multitalker(model), Some(masks)) => model.forward(
                    audio,
                    length,
                    super::tensor2(masks.speaker.view(), device),
                    super::tensor2(masks.others.view(), device),
                    burn::tensor::Tensor::<1>::from_data(
                        burn::tensor::TensorData::new(masks.gate, [batch]),
                        device,
                    ),
                ),
                _ => return Err(Error::Model("speaker masks don't match the encoder".into())),
            };
            Ok((array3(out)?, vec_i64(len)?))
        })?
    }
}

#[cfg(feature = "sortformer")]
fn load_multitalker(file: &onnx::OnnxFile, device: &Device) -> Result<EncoderModel> {
    if !file
        .info
        .inputs
        .iter()
        .any(|(name, _)| name == "speaker_gate")
    {
        return Err(Error::Config(
            "this multitalker TDT export is too old for burn: download it again (it needs the speaker_gate input)".into(),
        ));
    }
    let mut model = guard("allocating the model", || {
        multitalker_tdt_encoder::Model::new(device)
    })?;
    file.load(&mut model, multitalker_tdt_encoder_weights::WEIGHTS)?;
    Ok(EncoderModel::Multitalker(Box::new(model)))
}

#[cfg(not(feature = "sortformer"))]
fn load_multitalker(_: &onnx::OnnxFile, _: &Device) -> Result<EncoderModel> {
    Err(Error::Config(
        "multitalker TDT on burn needs the `sortformer` feature".into(),
    ))
}

/// Output of one decoder/joint step.
pub(crate) struct JointStep {
    /// Token logits followed by duration logits, clip after clip.
    pub logits: Vec<f32>,
    pub state_h: Array3<f32>,
    pub state_c: Array3<f32>,
}

pub(crate) struct TdtDecoderJoint {
    model: tdt_decoder_joint::Model,
    device: Device,
}

impl TdtDecoderJoint {
    /// `vocab_size` counts the blank token.
    pub(crate) fn load(
        path: &Path,
        provider: ExecutionProvider,
        vocab_size: usize,
    ) -> Result<Self> {
        let device = super::device(provider)?;
        let file = onnx::OnnxFile::open(path)?;
        // The joint emits one logit per token plus one per duration; the duration count is a
        // property of the export, so read the joint's output size from the weights.
        let joint_size = joint_output_size(&file)?;
        if joint_size <= vocab_size {
            return Err(Error::Model(format!(
                "{}: joint output size {joint_size} does not fit vocabulary size {vocab_size}",
                path.display()
            )));
        }
        let mut model = guard("allocating the model", || {
            tdt_decoder_joint::Model::new(&device, vocab_size, joint_size)
        })?;
        file.load(&mut model, tdt_decoder_joint_weights::WEIGHTS)?;
        Ok(Self { model, device })
    }

    /// One decoder/joint step for encoder frames `[batch, dim, 1]`, the previous token of each
    /// clip, and the LSTM states `[2, batch, 640]` (h and c).
    pub(crate) fn step(
        &self,
        frames: ArrayView3<f32>,
        tokens: &[i32],
        state_h: &Array3<f32>,
        state_c: &Array3<f32>,
    ) -> Result<JointStep> {
        guard("running the decoder/joint", || {
            let device = &self.device;
            let (logits, _, h, c) = self.model.forward(
                tensor3(frames, device),
                ints(
                    tokens.iter().map(|&t| i64::from(t)).collect(),
                    [tokens.len(), 1],
                    device,
                ),
                ints(vec![1; tokens.len()], [tokens.len()], device),
                tensor3(state_h.view(), device),
                tensor3(state_c.view(), device),
            );
            Ok(JointStep {
                logits: vec_f32(logits)?,
                state_h: array3(h)?,
                state_c: array3(c)?,
            })
        })?
    }
}

/// Output size of the joint network: the length of its last layer's bias.
fn joint_output_size(file: &onnx::OnnxFile) -> Result<usize> {
    let source = tdt_decoder_joint_weights::WEIGHTS
        .iter()
        .find(|w| w.path == "linear3.bias")
        .map(|w| &w.source)
        .ok_or_else(|| Error::Model("generated decoder table has no joint output layer".into()))?;
    let onnx::Source::Param(key, _) = source else {
        return Err(Error::Model(
            "joint output bias is not read from the model".into(),
        ));
    };
    Ok(file.dims(key)?.iter().product())
}
