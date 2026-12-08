#[cfg(feature = "burn")]
use crate::burn_backend::cohere2::{Cohere2AlignmentHead, Cohere2Decoder, Cohere2Encoder};
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
#[cfg(feature = "ort")]
use crate::tensor_utils::{extract_3d_f32, extract_4d_f32};
#[cfg(feature = "ort")]
use ndarray::Axis;
use ndarray::{Array1, Array2, Array3, Array4};
#[cfg(feature = "ort")]
use ort::session::Session;
use std::path::{Path, PathBuf};
use std::sync::Arc;

pub(crate) const N_MELS: usize = 128;

/// Sizes of the decoder caches, read from the merged decoder's inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CacheLayout {
    pub(crate) layers: usize,
    /// Key/value heads of self-attention (`past_key_values.N.decoder.*`).
    pub(crate) self_heads: usize,
    /// Heads of cross-attention (`past_key_values.N.encoder.*`); more than self-attention's
    /// KV heads (GQA).
    pub(crate) cross_heads: usize,
    pub(crate) head_dim: usize,
}

/// Encoder hidden states.
/// Shape: `[batch=1, T_enc, HIDDEN_SIZE]`
pub(crate) struct CohereEncoderOutput {
    pub(crate) hidden_states: Array3<f32>,
    /// The outputs of the two encoder blocks the alignment head reads, when asked for.
    pub(crate) alignment: Option<AlignmentStates>,
}

/// The two encoder block outputs the alignment head reads (before the final norm),
/// `[1, T_enc, encoder width]` each.
pub(crate) struct AlignmentStates {
    word_timestamp: Array3<f32>,
    word_boundary: Array3<f32>,
}

/// Logits of the alignment head for one chunk.
pub(crate) struct AlignmentLogits {
    /// `[T_enc, CTC classes]`
    pub(crate) word_timestamp: Array2<f32>,
    /// `[spectrogram frames, 2]`: word start and word end.
    pub(crate) word_boundary: Array2<f32>,
}

/// Per-layer cache tensor for one of `{decoder, encoder}.{key, value}`.
/// Shape: `[batch=1, heads, seq_len, head_dim]`.
type LayerCache = Array4<f32>;

/// Decoder `past_key_values` cache split into self-attention (`decoder_*`)
/// and cross-attention (`encoder_*`) tensors per layer.
///
/// On the first decoder call all caches are zero-length; the model
/// populates the cross-attention caches from `encoder_hidden_states`. On
/// subsequent calls the model writes new self-attention K/V into the
/// growing decoder caches and reuses the encoder caches as-is. The merged
/// decoder returns empty encoder caches after the first step, so they are
/// kept from that step (shared, never copied).
pub(crate) struct CoherePastKv {
    pub(crate) decoder_k: Vec<LayerCache>,
    pub(crate) decoder_v: Vec<LayerCache>,
    pub(crate) encoder_k: Arc<Vec<LayerCache>>,
    pub(crate) encoder_v: Arc<Vec<LayerCache>>,
}

impl CoherePastKv {
    fn empty(layout: CacheLayout) -> Self {
        let decoder = Array4::<f32>::zeros((1, layout.self_heads, 0, layout.head_dim));
        let encoder = Array4::<f32>::zeros((1, layout.cross_heads, 0, layout.head_dim));
        Self {
            decoder_k: vec![decoder.clone(); layout.layers],
            decoder_v: vec![decoder; layout.layers],
            encoder_k: Arc::new(vec![encoder.clone(); layout.layers]),
            encoder_v: Arc::new(vec![encoder; layout.layers]),
        }
    }

    /// Total decoded tokens accumulated in the self-attention cache.
    pub(crate) fn past_decoder_len(&self) -> usize {
        self.decoder_k[0].shape()[2]
    }
}

pub(crate) struct CohereModel {
    encoder: Encoder,
    decoder: Decoder,
    layout: CacheLayout,
    /// `alignment_head.onnx`, for word timestamps.
    alignment_head: Option<AlignmentHead>,
}

/// The encoder graph, on whichever backend the execution configuration selects.
enum Encoder {
    #[cfg(feature = "ort")]
    Ort(Session),
    #[cfg(feature = "burn")]
    Burn(Box<Cohere2Encoder>),
}

/// The merged decoder graph, on whichever backend the execution configuration selects.
enum Decoder {
    #[cfg(feature = "ort")]
    Ort(Session),
    #[cfg(feature = "burn")]
    Burn(Box<Cohere2Decoder>),
}

/// The alignment head, on the encoder's backend.
enum AlignmentHead {
    #[cfg(feature = "ort")]
    Ort(Session),
    #[cfg(feature = "burn")]
    Burn(Box<Cohere2AlignmentHead>),
}

impl CohereModel {
    pub(crate) fn from_pretrained<P: AsRef<Path>>(
        model_dir: P,
        exec_config: ExecutionConfig,
    ) -> Result<Self> {
        let model_dir = model_dir.as_ref();

        // burn reads fp32 exports only.
        #[cfg(feature = "burn")]
        if exec_config.execution_provider.is_burn() {
            let encoder_path = Self::find_file(model_dir, &["encoder_model.onnx"])?;
            let decoder_path = Self::find_file(model_dir, &["decoder_model_merged.onnx"])?;
            let provider = exec_config.execution_provider;
            let decoder_inputs = crate::burn_backend::onnx::OnnxFile::open(&decoder_path)?
                .info
                .inputs;
            let layout = cache_layout(&decoder_inputs)?;
            let encoder = Cohere2Encoder::load(&encoder_path, provider)?;
            let decoder = Cohere2Decoder::load(&decoder_path, provider.per_token_provider())?;
            let alignment_head = match Self::find_file(model_dir, &["alignment_head.onnx"]) {
                Ok(path) => Some(AlignmentHead::Burn(Box::new(Cohere2AlignmentHead::load(
                    &path, provider,
                )?))),
                Err(_) => None,
            };
            return Ok(Self {
                encoder: Encoder::Burn(Box::new(encoder)),
                decoder: Decoder::Burn(Box::new(decoder)),
                layout,
                alignment_head,
            });
        }
        #[cfg(feature = "ort")]
        {
            // int8 when it's there, else fp32
            let encoder_path = Self::find_file(
                model_dir,
                &["encoder_model_quantized.onnx", "encoder_model.onnx"],
            )?;
            let decoder_path = Self::find_file(
                model_dir,
                &[
                    "decoder_model_merged_quantized.onnx",
                    "decoder_model_merged.onnx",
                ],
            )?;

            let encoder = exec_config.build_session(&encoder_path)?;
            let decoder = exec_config.build_session(&decoder_path)?;
            let inputs: Vec<(String, Vec<i64>)> = decoder
                .inputs()
                .iter()
                .filter_map(|i| Some((i.name().to_string(), i.dtype().tensor_shape()?.to_vec())))
                .collect();
            let layout = cache_layout(&inputs)?;

            let alignment_head = match Self::find_file(model_dir, &["alignment_head.onnx"]) {
                Ok(path) => Some(AlignmentHead::Ort(exec_config.build_session(&path)?)),
                Err(_) => None,
            };

            Ok(Self {
                encoder: Encoder::Ort(encoder),
                decoder: Decoder::Ort(decoder),
                layout,
                alignment_head,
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

    /// The cache before the first decoder step.
    pub(crate) fn empty_cache(&self) -> CoherePastKv {
        CoherePastKv::empty(self.layout)
    }

    /// Whether the folder has the alignment head, which word timestamps need.
    pub(crate) fn has_alignment_head(&self) -> bool {
        self.alignment_head.is_some()
    }

    /// Encoder on `[1, T, N_MELS]` features. With `alignment`, also keeps the head's inputs.
    pub(crate) fn run_encoder(
        &mut self,
        input_features: &Array3<f32>,
        alignment: bool,
    ) -> Result<CohereEncoderOutput> {
        match &mut self.encoder {
            #[cfg(feature = "ort")]
            Encoder::Ort(session) => ort_encoder(session, input_features, alignment),
            #[cfg(feature = "burn")]
            Encoder::Burn(encoder) => {
                let (hidden_states, word_timestamp, word_boundary) =
                    encoder.run(input_features.view())?;
                Ok(CohereEncoderOutput {
                    hidden_states,
                    alignment: alignment.then_some(AlignmentStates {
                        word_timestamp,
                        word_boundary,
                    }),
                })
            }
        }
    }

    /// Run the alignment head on the encoder states of one chunk and its log-mel features.
    pub(crate) fn run_alignment_head(
        &mut self,
        states: &AlignmentStates,
        input_features: &Array3<f32>,
    ) -> Result<AlignmentLogits> {
        let head = self
            .alignment_head
            .as_mut()
            .ok_or_else(|| Error::Config("this export has no alignment_head.onnx".into()))?;
        match head {
            #[cfg(feature = "ort")]
            AlignmentHead::Ort(session) => ort_alignment_head(session, states, input_features),
            #[cfg(feature = "burn")]
            AlignmentHead::Burn(head) => {
                let (word_timestamp, word_boundary) = head.run(
                    states.word_timestamp.view(),
                    states.word_boundary.view(),
                    input_features.view(),
                )?;
                Ok(AlignmentLogits {
                    word_timestamp: word_timestamp.index_axis_move(ndarray::Axis(0), 0),
                    word_boundary: word_boundary.index_axis_move(ndarray::Axis(0), 0),
                })
            }
        }
    }

    /// One decoder step: the logits of the last position and the new cache.
    pub(crate) fn run_decoder_step(
        &mut self,
        tokens: &Array2<i64>,
        past_kv: &CoherePastKv,
        encoder_out: &CohereEncoderOutput,
    ) -> Result<(Array1<f32>, CoherePastKv)> {
        match &mut self.decoder {
            #[cfg(feature = "ort")]
            Decoder::Ort(decoder) => {
                ort_decoder_step(decoder, self.layout, tokens, past_kv, encoder_out)
            }
            #[cfg(feature = "burn")]
            Decoder::Burn(decoder) => burn_decoder_step(decoder, tokens, past_kv, encoder_out),
        }
    }

    fn find_file(dir: &Path, candidates: &[&str]) -> Result<PathBuf> {
        for name in candidates {
            let path = dir.join(name);
            if path.exists() {
                return Ok(path);
            }
        }
        Err(Error::Config(format!(
            "None of {:?} found in {}",
            candidates,
            dir.display()
        )))
    }
}

/// One decoder step on burn: the first step takes the whole prompt, later steps one token.
#[cfg(feature = "burn")]
fn burn_decoder_step(
    decoder: &mut Cohere2Decoder,
    tokens: &Array2<i64>,
    past_kv: &CoherePastKv,
    encoder_out: &CohereEncoderOutput,
) -> Result<(Array1<f32>, CoherePastKv)> {
    let ids = tokens
        .as_slice()
        .ok_or_else(|| Error::Model("tokens not contiguous".into()))?;
    let (logits, past) = match (past_kv.past_decoder_len(), ids) {
        (0, _) => decoder.first_step(ids, encoder_out.hidden_states.view())?,
        (_, &[token]) => decoder.next_step(token, past_kv)?,
        _ => {
            return Err(Error::Model(
                "Cohere on burn decodes one token per step after the prompt".into(),
            ));
        }
    };
    Ok((Array1::from_vec(logits), past))
}

/// The alignment head on ONNX Runtime.
#[cfg(feature = "ort")]
fn ort_alignment_head(
    session: &mut Session,
    states: &AlignmentStates,
    input_features: &Array3<f32>,
) -> Result<AlignmentLogits> {
    let outputs = session.run(ort::inputs!(
        "word_timestamp_hidden_states" => ort::value::TensorRef::<f32>::from_array_view(states.word_timestamp.view())?,
        "word_boundary_hidden_states" => ort::value::TensorRef::<f32>::from_array_view(states.word_boundary.view())?,
        "input_features" => ort::value::TensorRef::<f32>::from_array_view(input_features.view())?,
    ))?;
    // [1, frames, n] -> [frames, n]
    let logits = |name: &str| -> Result<Array2<f32>> {
        Ok(extract_3d_f32(&outputs[name], name)?.index_axis_move(Axis(0), 0))
    };
    Ok(AlignmentLogits {
        word_timestamp: logits("word_timestamp_logits")?,
        word_boundary: logits("word_boundary_logits")?,
    })
}

#[cfg(feature = "ort")]
fn ort_encoder(
    session: &mut Session,
    input_features: &Array3<f32>,
    alignment: bool,
) -> Result<CohereEncoderOutput> {
    let features_ref = ort::value::TensorRef::<f32>::from_array_view(input_features.view())?;
    let outputs = session.run(ort::inputs!(
        "input_features" => features_ref,
    ))?;

    let tensor = |name: &str| -> Result<Array3<f32>> {
        let value = outputs.get(name).ok_or_else(|| {
            Error::Config(format!(
                "the Cohere encoder has no {name} output: export it again with \
                 scripts/export_cohere_transcribe2.py"
            ))
        })?;
        extract_3d_f32(value, name)
    };
    let alignment = if alignment {
        Some(AlignmentStates {
            word_timestamp: tensor("word_timestamp_hidden_states")?,
            word_boundary: tensor("word_boundary_hidden_states")?,
        })
    } else {
        None
    };
    Ok(CohereEncoderOutput {
        hidden_states: tensor("last_hidden_state")?,
        alignment,
    })
}

/// One step of the merged decoder on ONNX Runtime: returns the logits of the last position
/// (greedy decoding needs only the next-token distribution) and the new past_kv.
#[cfg(feature = "ort")]
fn ort_decoder_step(
    decoder: &mut Session,
    layout: CacheLayout,
    tokens: &Array2<i64>,
    past_kv: &CoherePastKv,
    encoder_out: &CohereEncoderOutput,
) -> Result<(Array1<f32>, CoherePastKv)> {
    use ort::session::SessionInputValue;
    use ort::value::TensorRef;

    let seq_len = tokens.shape()[1];
    let past_len = past_kv.past_decoder_len();
    let total_len = past_len + seq_len;

    // position_ids: [past_len, past_len+1, ..., past_len+seq_len-1]
    let position_ids = Array2::from_shape_vec(
        (1, seq_len),
        (past_len..total_len).map(|i| i as i64).collect(),
    )
    .map_err(|e| Error::Model(format!("position_ids shape mismatch: {e}")))?;

    // once the cross-attn cache is filled, pass an empty encoder output: the graph appends its
    // keys/values to the cache
    let hidden = &encoder_out.hidden_states;
    let no_hidden = Array3::<f32>::zeros((1, 0, hidden.shape()[2]));
    let hidden = if past_kv.encoder_k[0].shape()[2] > 0 {
        &no_hidden
    } else {
        hidden
    };

    // Large tensors are borrowed as views to avoid per-step copies.
    let mut inputs: Vec<(String, SessionInputValue)> = vec![
        (
            "input_ids".into(),
            TensorRef::from_array_view(tokens.view())?.into(),
        ),
        (
            "position_ids".into(),
            TensorRef::from_array_view(position_ids.view())?.into(),
        ),
        (
            "encoder_hidden_states".into(),
            TensorRef::from_array_view(hidden.view())?.into(),
        ),
    ];
    for i in 0..layout.layers {
        for (part, cache) in [
            ("decoder.key", &past_kv.decoder_k[i]),
            ("decoder.value", &past_kv.decoder_v[i]),
            ("encoder.key", &past_kv.encoder_k[i]),
            ("encoder.value", &past_kv.encoder_v[i]),
        ] {
            inputs.push((
                format!("past_key_values.{i}.{part}"),
                TensorRef::from_array_view(cache.view())?.into(),
            ));
        }
    }
    let outputs = decoder.run(inputs)?;

    // logits: [1, n_positions, vocab_size]; only the last position is needed.
    let (l_shape, l_data) = outputs["logits"]
        .try_extract_tensor::<f32>()
        .map_err(|e| Error::Model(format!("Failed to extract logits: {e}")))?;
    let n_positions = l_shape[1] as usize;
    let vocab_size = l_shape[2] as usize;
    let last_start = n_positions.saturating_sub(1) * vocab_size;
    let logits = Array1::from_vec(l_data[last_start..last_start + vocab_size].to_vec());

    let new_past = read_past_kv(&outputs, past_kv, layout.layers)?;

    Ok((logits, new_past))
}

#[cfg(feature = "ort")]
fn read_past_kv(
    outputs: &ort::session::SessionOutputs,
    past: &CoherePastKv,
    layers: usize,
) -> Result<CoherePastKv> {
    let cache = |name: String| extract_4d_f32(&outputs[name.as_str()], &name);
    let mut decoder_k = Vec::with_capacity(layers);
    let mut decoder_v = Vec::with_capacity(layers);
    for i in 0..layers {
        decoder_k.push(cache(format!("present.{i}.decoder.key"))?);
        decoder_v.push(cache(format!("present.{i}.decoder.value"))?);
    }
    // only the first step computes the encoder caches; later steps return them empty
    let (encoder_k, encoder_v) = if past.encoder_k[0].shape()[2] > 0 {
        (Arc::clone(&past.encoder_k), Arc::clone(&past.encoder_v))
    } else {
        let mut encoder_k = Vec::with_capacity(layers);
        let mut encoder_v = Vec::with_capacity(layers);
        for i in 0..layers {
            encoder_k.push(cache(format!("present.{i}.encoder.key"))?);
            encoder_v.push(cache(format!("present.{i}.encoder.value"))?);
        }
        (Arc::new(encoder_k), Arc::new(encoder_v))
    };
    Ok(CoherePastKv {
        decoder_k,
        decoder_v,
        encoder_k,
        encoder_v,
    })
}

/// Cache sizes from the decoder inputs `(name, shape)`: layers from the
/// `past_key_values.N.decoder.key` inputs, heads and head size from their shapes.
fn cache_layout(inputs: &[(String, Vec<i64>)]) -> Result<CacheLayout> {
    let dims = |name: &str| -> Result<(usize, usize)> {
        let (_, shape) = inputs
            .iter()
            .find(|(n, _)| n == name)
            .ok_or_else(|| Error::Config(format!("Cohere decoder has no {name} input")))?;
        match shape
            .iter()
            .map(|&d| usize::try_from(d).ok())
            .collect::<Vec<_>>()[..]
        {
            [_, Some(heads), _, Some(head_dim)] if heads > 0 && head_dim > 0 => {
                Ok((heads, head_dim))
            }
            _ => Err(Error::Config(format!(
                "Cohere decoder input {name} has shape {shape:?}, expected [batch, heads, seq, head_dim]"
            ))),
        }
    };
    let layers = inputs
        .iter()
        .filter(|(name, _)| name.starts_with("past_key_values.") && name.ends_with(".decoder.key"))
        .count();
    if layers == 0 {
        return Err(Error::Config(
            "Cohere decoder has no past_key_values inputs".into(),
        ));
    }
    let (self_heads, head_dim) = dims("past_key_values.0.decoder.key")?;
    let (cross_heads, _) = dims("past_key_values.0.encoder.key")?;
    Ok(CacheLayout {
        layers,
        self_heads,
        cross_heads,
        head_dim,
    })
}
