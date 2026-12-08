//! Cohere Transcribe 2.0 on burn, Nano and 2B. The decoder runs as two graphs: the first step
//! (prompt, fills the cross-attn cache) and the one-token steps after it. Each size has its own
//! generated graphs since layer counts are baked in; we pick by encoder width.

use super::generated::{
    cohere2_alignment_head, cohere2_alignment_head_weights, cohere2_decoder_first,
    cohere2_decoder_first_weights, cohere2_decoder_next, cohere2_decoder_next_weights,
    cohere2_encoder, cohere2_encoder_weights, cohere2_nano_alignment_head,
    cohere2_nano_alignment_head_weights, cohere2_nano_decoder_first,
    cohere2_nano_decoder_first_weights, cohere2_nano_decoder_next,
    cohere2_nano_decoder_next_weights, cohere2_nano_encoder, cohere2_nano_encoder_weights,
};
use super::{array3, array4, big_stack, guard, ints, onnx, tensor3, tensor4, vec_f32};
use crate::error::{Error, Result};
use crate::execution::ExecutionProvider;
use crate::model_cohere::CoherePastKv;
use burn::tensor::Device;
use burn_store::ModuleSnapshot;
use ndarray::{Array3, ArrayView3};
use std::path::Path;
use std::sync::Arc;

/// Encoder width: 768 in Nano, 1280 in 2B.
const WIDTH_KEY: &str = "encoder.layers.0.norm_feed_forward1.weight";
const NANO_WIDTH: usize = 768;
const FULL_WIDTH: usize = 1280;

/// Logits of the last position, and the new cache.
type Step = (Vec<f32>, CoherePastKv);

/// Allocates a generated model on a big stack (see [`big_stack`]).
fn allocate<M: Send>(new: impl FnOnce() -> M + Send) -> Result<Box<M>> {
    guard("allocating the model", || big_stack(|| Box::new(new())))
}

/// Allocates a generated model and loads its weights from `file`.
fn build<M: ModuleSnapshot + Send>(
    file: &onnx::OnnxFile,
    weights: &[onnx::Weight],
    new: impl FnOnce() -> M + Send,
) -> Result<Box<M>> {
    let mut model = allocate(new)?;
    file.load(&mut *model, weights)?;
    Ok(model)
}

enum Encoder {
    Nano(Box<cohere2_nano_encoder::Model>),
    Full(Box<cohere2_encoder::Model>),
}

pub(crate) struct Cohere2Encoder {
    model: Encoder,
    device: Device,
}

impl Cohere2Encoder {
    pub(crate) fn load(path: &Path, provider: ExecutionProvider) -> Result<Self> {
        let device = super::device(provider)?;
        let file = onnx::OnnxFile::open(path)?;
        let width = file.dims(WIDTH_KEY)?.first().copied().unwrap_or(0);
        let model = match width {
            NANO_WIDTH => {
                Encoder::Nano(build(&file, cohere2_nano_encoder_weights::WEIGHTS, || {
                    cohere2_nano_encoder::Model::new(&device)
                })?)
            }
            FULL_WIDTH => Encoder::Full(build(&file, cohere2_encoder_weights::WEIGHTS, || {
                cohere2_encoder::Model::new(&device)
            })?),
            _ => return Err(unknown_size(width)),
        };
        Ok(Self { model, device })
    }

    /// `features` is `[1, time, n_mels]`; returns the hidden states `[1, frames, hidden]` and the
    /// outputs of the two encoder blocks the alignment head reads.
    pub(crate) fn run(
        &self,
        features: ArrayView3<f32>,
    ) -> Result<(Array3<f32>, Array3<f32>, Array3<f32>)> {
        let (hidden, timestamp, boundary) = guard("running the encoder", || {
            let input = tensor3(features, &self.device);
            match &self.model {
                Encoder::Nano(m) => m.forward(input),
                Encoder::Full(m) => m.forward(input),
            }
        })?;
        Ok((array3(hidden)?, array3(timestamp)?, array3(boundary)?))
    }
}

enum AlignmentHead {
    Nano(Box<cohere2_nano_alignment_head::Model>),
    Full(Box<cohere2_alignment_head::Model>),
}

pub(crate) struct Cohere2AlignmentHead {
    model: AlignmentHead,
    device: Device,
}

impl Cohere2AlignmentHead {
    pub(crate) fn load(path: &Path, provider: ExecutionProvider) -> Result<Self> {
        let device = super::device(provider)?;
        let file = onnx::OnnxFile::open(path)?;
        let width = file
            .info
            .inputs
            .iter()
            .find(|(name, _)| name == "word_timestamp_hidden_states")
            .and_then(|(_, shape)| shape.last().copied())
            .unwrap_or(0) as usize;
        let model = match width {
            NANO_WIDTH => AlignmentHead::Nano(build(
                &file,
                cohere2_nano_alignment_head_weights::WEIGHTS,
                || cohere2_nano_alignment_head::Model::new(&device),
            )?),
            FULL_WIDTH => AlignmentHead::Full(build(
                &file,
                cohere2_alignment_head_weights::WEIGHTS,
                || cohere2_alignment_head::Model::new(&device),
            )?),
            _ => return Err(unknown_size(width)),
        };
        Ok(Self { model, device })
    }

    /// Word timestamp logits `[1, frames, classes]` and word boundary logits
    /// `[1, spectrogram frames, 2]`.
    pub(crate) fn run(
        &self,
        timestamp: ArrayView3<f32>,
        boundary: ArrayView3<f32>,
        features: ArrayView3<f32>,
    ) -> Result<(Array3<f32>, Array3<f32>)> {
        let d = &self.device;
        let (timestamp, boundary) = guard("running the alignment head", || {
            let inputs = (
                tensor3(timestamp, d),
                tensor3(boundary, d),
                tensor3(features, d),
            );
            match &self.model {
                AlignmentHead::Nano(m) => m.forward(inputs.0, inputs.1, inputs.2),
                AlignmentHead::Full(m) => m.forward(inputs.0, inputs.1, inputs.2),
            }
        })?;
        Ok((array3(timestamp)?, array3(boundary)?))
    }
}

/// The first and later decoder steps of one size, with the per-layer cache tensors spelled out
/// (the generated graphs take and return each one separately).
macro_rules! decoder_steps {
    ($first_step:ident, $next_step:ident, $first:ty, $next:ty,
     $([$layer:literal $k:ident $v:ident $ek:ident $ev:ident])*) => {
        fn $first_step(model: &$first, tokens: &[i64], encoder: ArrayView3<f32>, d: &Device) -> Result<Step> {
            let n = tokens.len();
            let (logits, $($k, $v, $ek, $ev),*) = model.forward(
                ints(tokens.to_vec(), [1, n], d),
                ints((0..n as i64).collect(), [1, n], d),
                tensor3(encoder, d),
            );
            let (mut decoder_k, mut decoder_v) = (Vec::new(), Vec::new());
            let (mut encoder_k, mut encoder_v) = (Vec::new(), Vec::new());
            $(
                decoder_k.push(array4($k)?);
                decoder_v.push(array4($v)?);
                encoder_k.push(array4($ek)?);
                encoder_v.push(array4($ev)?);
            )*
            let cache = CoherePastKv {
                decoder_k,
                decoder_v,
                encoder_k: Arc::new(encoder_k),
                encoder_v: Arc::new(encoder_v),
            };
            Ok((vec_f32(logits)?, cache))
        }

        fn $next_step(model: &$next, token: i64, past: &CoherePastKv, d: &Device) -> Result<Step> {
            let past_len = past.past_decoder_len();
            $(
                let $k = tensor4(past.decoder_k[$layer].view(), d);
                let $v = tensor4(past.decoder_v[$layer].view(), d);
                let $ek = tensor4(past.encoder_k[$layer].view(), d);
                let $ev = tensor4(past.encoder_v[$layer].view(), d);
            )*
            let (logits, $($k, $v),*) = model.forward(
                ints(vec![token], [1, 1], d),
                ints(vec![past_len as i64], [1, 1], d),
                $($k, $v, $ek, $ev),*
            );
            let mut cache = CoherePastKv {
                decoder_k: Vec::new(),
                decoder_v: Vec::new(),
                encoder_k: Arc::clone(&past.encoder_k),
                encoder_v: Arc::clone(&past.encoder_v),
            };
            $(
                cache.decoder_k.push(array4($k)?);
                cache.decoder_v.push(array4($v)?);
            )*
            Ok((vec_f32(logits)?, cache))
        }
    };
}

decoder_steps!(
    nano_first_step, nano_next_step,
    cohere2_nano_decoder_first::Model, cohere2_nano_decoder_next::Model,
    [0 k0 v0 ek0 ev0] [1 k1 v1 ek1 ev1] [2 k2 v2 ek2 ev2] [3 k3 v3 ek3 ev3]
);

decoder_steps!(
    full_first_step, full_next_step,
    cohere2_decoder_first::Model, cohere2_decoder_next::Model,
    [0 k0 v0 ek0 ev0] [1 k1 v1 ek1 ev1] [2 k2 v2 ek2 ev2] [3 k3 v3 ek3 ev3]
    [4 k4 v4 ek4 ev4] [5 k5 v5 ek5 ev5] [6 k6 v6 ek6 ev6] [7 k7 v7 ek7 ev7]
);

enum Decoder {
    Nano {
        first: Box<cohere2_nano_decoder_first::Model>,
        next: Box<cohere2_nano_decoder_next::Model>,
    },
    Full {
        first: Box<cohere2_decoder_first::Model>,
        next: Box<cohere2_decoder_next::Model>,
    },
}

pub(crate) struct Cohere2Decoder {
    model: Decoder,
    device: Device,
}

impl Cohere2Decoder {
    pub(crate) fn load(path: &Path, provider: ExecutionProvider) -> Result<Self> {
        let device = super::device(provider)?;
        let file = onnx::OnnxFile::open(path)?;
        let layers = file
            .info
            .inputs
            .iter()
            .filter(|(name, _)| name.ends_with(".decoder.key"))
            .count();
        let model = match layers {
            4 => {
                let first = build(&file, cohere2_nano_decoder_first_weights::WEIGHTS, || {
                    cohere2_nano_decoder_first::Model::new(&device)
                })?;
                // the later steps use a subset of the first step's weights, so share them
                let next = allocate(|| cohere2_nano_decoder_next::Model::new(&device))?;
                let next = guard("sharing the decoder weights", || {
                    onnx::share_weights(
                        &*first,
                        cohere2_nano_decoder_first_weights::WEIGHTS,
                        *next,
                        cohere2_nano_decoder_next_weights::WEIGHTS,
                    )
                })??;
                Decoder::Nano {
                    first,
                    next: Box::new(next),
                }
            }
            8 => {
                let first = build(&file, cohere2_decoder_first_weights::WEIGHTS, || {
                    cohere2_decoder_first::Model::new(&device)
                })?;
                let next = allocate(|| cohere2_decoder_next::Model::new(&device))?;
                let next = guard("sharing the decoder weights", || {
                    onnx::share_weights(
                        &*first,
                        cohere2_decoder_first_weights::WEIGHTS,
                        *next,
                        cohere2_decoder_next_weights::WEIGHTS,
                    )
                })??;
                Decoder::Full {
                    first,
                    next: Box::new(next),
                }
            }
            _ => {
                return Err(Error::Model(format!(
                    "Cohere Transcribe 2.0 decoder with {layers} layers: not a known size"
                )));
            }
        };
        Ok(Self { model, device })
    }

    /// The prompt `tokens`, with an empty cache.
    pub(crate) fn first_step(&self, tokens: &[i64], encoder: ArrayView3<f32>) -> Result<Step> {
        let d = &self.device;
        guard("running the decoder", || match &self.model {
            Decoder::Nano { first, .. } => nano_first_step(first, tokens, encoder, d),
            Decoder::Full { first, .. } => full_first_step(first, tokens, encoder, d),
        })?
    }

    /// One more token after `past`. No causal mask in this graph, so one token at a time.
    pub(crate) fn next_step(&self, token: i64, past: &CoherePastKv) -> Result<Step> {
        if past.past_decoder_len() == 0 {
            return Err(Error::Model(
                "Cohere decoder: a later step needs the first step's cache".into(),
            ));
        }
        let d = &self.device;
        guard("running the decoder", || match &self.model {
            Decoder::Nano { next, .. } => nano_next_step(next, token, past, d),
            Decoder::Full { next, .. } => full_next_step(next, token, past, d),
        })?
    }
}

fn unknown_size(width: usize) -> Error {
    Error::Model(format!(
        "Cohere Transcribe 2.0 with encoder width {width}: not a known size"
    ))
}
