use crate::batch::{Limits, SUBSAMPLING};
#[cfg(feature = "burn")]
use crate::burn_backend::cohere2::{Cohere2AlignmentHead, Cohere2Decoder, Cohere2Encoder};
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
#[cfg(feature = "ort")]
use crate::tensor_utils::{extract_3d_f32, extract_4d_f32};
#[cfg(feature = "ort")]
use ndarray::ArrayView3;
use ndarray::{Array2, Array3, Array4, Axis, s};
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

/// Encoder output of one clip, without padding.
pub(crate) struct CohereEncoderOutput {
    /// `[1, T_enc, HIDDEN_SIZE]`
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
/// Shape: `[batch, heads, seq_len, head_dim]`.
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

/// The encoder output of the clips decoded together, padded to the longest.
pub(crate) struct DecoderAudio {
    /// `[batch, T_enc, HIDDEN_SIZE]`
    pub(crate) hidden: Array3<f32>,
    /// `[batch, T_enc]`, 1 for the frames that are not padding.
    pub(crate) mask: Array2<i64>,
}

impl DecoderAudio {
    pub(crate) fn new(clips: &[&CohereEncoderOutput]) -> Self {
        let frames = |c: &CohereEncoderOutput| c.hidden_states.shape()[1];
        let longest = clips.iter().map(|c| frames(c)).max().unwrap_or(0);
        let width = clips.first().map_or(0, |c| c.hidden_states.shape()[2]);
        // The padding is masked, but not zeros: the decoder divides by the norm of each frame, and
        // the NaN would get through the mask.
        let mut hidden = Array3::ones((clips.len(), longest, width));
        let mut mask = Array2::zeros((clips.len(), longest));
        for (row, clip) in clips.iter().enumerate() {
            hidden
                .slice_mut(s![row..row + 1, ..frames(clip), ..])
                .assign(&clip.hidden_states);
            mask.slice_mut(s![row, ..frames(clip)]).fill(1);
        }
        Self { hidden, mask }
    }
}

impl CoherePastKv {
    /// Keeps only the clips `rows`.
    pub(crate) fn select(&mut self, rows: &[usize]) {
        let select = |caches: &[LayerCache]| -> Vec<LayerCache> {
            caches.iter().map(|c| c.select(Axis(0), rows)).collect()
        };
        self.decoder_k = select(&self.decoder_k);
        self.decoder_v = select(&self.decoder_v);
        self.encoder_k = Arc::new(select(&self.encoder_k));
        self.encoder_v = Arc::new(select(&self.encoder_v));
    }

    fn empty(layout: CacheLayout, batch: usize) -> Self {
        let decoder = Array4::<f32>::zeros((batch, layout.self_heads, 0, layout.head_dim));
        let encoder = Array4::<f32>::zeros((batch, layout.cross_heads, 0, layout.head_dim));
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
    /// One clip at a time if the export has no `attention_mask` input.
    pub(crate) limits: Limits,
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
                limits: Limits::new(&exec_config),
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
            let mut limits = Limits::new(&exec_config);
            if !has_input(&encoder, "attention_mask") {
                limits.clips = 1;
            }

            let alignment_head = match Self::find_file(model_dir, &["alignment_head.onnx"]) {
                Ok(path) => Some(AlignmentHead::Ort(exec_config.build_session(&path)?)),
                Err(_) => None,
            };

            Ok(Self {
                encoder: Encoder::Ort(encoder),
                decoder: Decoder::Ort(decoder),
                layout,
                alignment_head,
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

    /// The cache before the first decoder step.
    pub(crate) fn empty_cache(&self, batch: usize) -> CoherePastKv {
        CoherePastKv::empty(self.layout, batch)
    }

    /// Whether the folder has the alignment head, which word timestamps need.
    pub(crate) fn has_alignment_head(&self) -> bool {
        self.alignment_head.is_some()
    }

    /// Encoder on clips of `[T, N_MELS]` features, padded to the longest. With `alignment`, also
    /// keeps the head's inputs.
    pub(crate) fn run_encoder(
        &mut self,
        clips: &[&Array2<f32>],
        alignment: bool,
    ) -> Result<Vec<CohereEncoderOutput>> {
        let longest = clips.iter().map(|c| c.nrows()).max().unwrap_or(0);
        let mut features = Array3::<f32>::zeros((clips.len(), longest, N_MELS));
        let mut mask = Array2::<i64>::zeros((clips.len(), longest));
        for (row, clip) in clips.iter().enumerate() {
            features.slice_mut(s![row, ..clip.nrows(), ..]).assign(clip);
            mask.slice_mut(s![row, ..clip.nrows()]).fill(1);
        }
        let batch = match &mut self.encoder {
            #[cfg(feature = "ort")]
            Encoder::Ort(session) => ort_encoder(session, &features, &mask, alignment)?,
            #[cfg(feature = "burn")]
            Encoder::Burn(encoder) => {
                let (hidden_states, word_timestamp, word_boundary) =
                    encoder.run(features.view(), &mask)?;
                CohereEncoderOutput {
                    hidden_states,
                    alignment: alignment.then_some(AlignmentStates {
                        word_timestamp,
                        word_boundary,
                    }),
                }
            }
        };
        if clips.len() == 1 {
            return Ok(vec![batch]);
        }
        Ok(clips
            .iter()
            .enumerate()
            .map(|(row, clip)| {
                let frames = clip.nrows().div_ceil(SUBSAMPLING);
                let own = |all: &Array3<f32>| all.slice(s![row..row + 1, ..frames, ..]).to_owned();
                CohereEncoderOutput {
                    hidden_states: own(&batch.hidden_states),
                    alignment: batch.alignment.as_ref().map(|states| AlignmentStates {
                        word_timestamp: own(&states.word_timestamp),
                        word_boundary: own(&states.word_boundary),
                    }),
                }
            })
            .collect())
    }

    /// Run the alignment head on the encoder states of one chunk and its log-mel features.
    pub(crate) fn run_alignment_head(
        &mut self,
        states: &AlignmentStates,
        features: &Array2<f32>,
    ) -> Result<AlignmentLogits> {
        let input_features = features.view().insert_axis(Axis(0));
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
                    input_features,
                )?;
                Ok(AlignmentLogits {
                    word_timestamp: word_timestamp.index_axis_move(Axis(0), 0),
                    word_boundary: word_boundary.index_axis_move(Axis(0), 0),
                })
            }
        }
    }

    /// One decoder step for `tokens` `[batch, n]`: the logits of the last position
    /// `[batch, vocab]` and the new cache.
    pub(crate) fn run_decoder_step(
        &mut self,
        tokens: &Array2<i64>,
        past_kv: &CoherePastKv,
        audio: &DecoderAudio,
    ) -> Result<(Array2<f32>, CoherePastKv)> {
        match &mut self.decoder {
            #[cfg(feature = "ort")]
            Decoder::Ort(decoder) => ort_decoder_step(decoder, self.layout, tokens, past_kv, audio),
            #[cfg(feature = "burn")]
            Decoder::Burn(decoder) => burn_decoder_step(decoder, tokens, past_kv, audio),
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
    audio: &DecoderAudio,
) -> Result<(Array2<f32>, CoherePastKv)> {
    let (batch, positions) = tokens.dim();
    let (logits, past) = match (past_kv.past_decoder_len(), positions) {
        (0, _) => decoder.first_step(tokens, audio)?,
        (_, 1) => decoder.next_step(tokens, past_kv, audio)?,
        _ => {
            return Err(Error::Model(
                "Cohere on burn decodes one token per step after the prompt".into(),
            ));
        }
    };
    let logits = Array2::from_shape_vec((batch, logits.len() / batch), logits)
        .map_err(|e| Error::Model(format!("logits shape: {e}")))?;
    Ok((logits, past))
}

/// The alignment head on ONNX Runtime.
#[cfg(feature = "ort")]
fn ort_alignment_head(
    session: &mut Session,
    states: &AlignmentStates,
    input_features: ArrayView3<f32>,
) -> Result<AlignmentLogits> {
    let outputs = session.run(ort::inputs!(
        "word_timestamp_hidden_states" => ort::value::TensorRef::<f32>::from_array_view(states.word_timestamp.view())?,
        "word_boundary_hidden_states" => ort::value::TensorRef::<f32>::from_array_view(states.word_boundary.view())?,
        "input_features" => ort::value::TensorRef::<f32>::from_array_view(input_features)?,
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
fn has_input(session: &Session, name: &str) -> bool {
    session.inputs().iter().any(|i| i.name() == name)
}

#[cfg(feature = "ort")]
fn ort_encoder(
    session: &mut Session,
    input_features: &Array3<f32>,
    mask: &Array2<i64>,
    alignment: bool,
) -> Result<CohereEncoderOutput> {
    use ort::value::TensorRef;

    let has_mask = has_input(session, "attention_mask");
    let mut inputs = ort::inputs!(
        "input_features" => TensorRef::from_array_view(input_features.view())?,
    );
    if has_mask {
        inputs.push((
            "attention_mask".into(),
            TensorRef::from_array_view(mask.view())?.into(),
        ));
    }
    let outputs = session.run(inputs)?;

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
/// (greedy decoding needs only the next-token distribution) and the new past_kv. All clips have
/// the same number of tokens: they start with the same prompt.
#[cfg(feature = "ort")]
fn ort_decoder_step(
    decoder: &mut Session,
    layout: CacheLayout,
    tokens: &Array2<i64>,
    past_kv: &CoherePastKv,
    audio: &DecoderAudio,
) -> Result<(Array2<f32>, CoherePastKv)> {
    use ort::session::SessionInputValue;
    use ort::value::TensorRef;

    let (batch, seq_len) = tokens.dim();
    let past_len = past_kv.past_decoder_len();

    // position_ids: [past_len, past_len+1, ..., past_len+seq_len-1]
    let position_ids = Array2::from_shape_fn((batch, seq_len), |(_, i)| (past_len + i) as i64);

    // once the cross-attn cache is filled, pass an empty encoder output: the graph appends its
    // keys/values to the cache
    let hidden = &audio.hidden;
    let no_hidden = Array3::<f32>::zeros((batch, 0, hidden.shape()[2]));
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
    if has_input(decoder, "encoder_attention_mask") {
        inputs.push((
            "encoder_attention_mask".into(),
            TensorRef::from_array_view(audio.mask.view())?.into(),
        ));
    }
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

    // [batch, positions, vocab], only the last position is needed
    let logits = extract_3d_f32(&outputs["logits"], "logits")?;
    let logits = logits
        .slice_move(s![.., -1, ..])
        .as_standard_layout()
        .into_owned();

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
