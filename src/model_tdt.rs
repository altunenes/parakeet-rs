use crate::batch::{self, Limits};
#[cfg(feature = "burn")]
use crate::burn_backend::tdt::{TdtDecoderJoint, TdtEncoder};
use crate::error::{Error, Result};
use crate::execution::ModelConfig as ExecutionConfig;
use crate::hotwords::Hotwords;
use crate::transducer::{self, Hypothesis, Transducer};
use ndarray::{Array1, Array2, Array3, s};
#[cfg(feature = "ort")]
use ort::session::Session;
use std::path::{Path, PathBuf};

/// TDT model configs
#[derive(Debug, Clone)]
pub struct TDTModelConfig {
    pub vocab_size: usize,
    pub decoder_lstm_dim: usize,
    pub decoder_lstm_layers: usize,
}

impl TDTModelConfig {
    /// Create config with specified vocab size
    pub fn new(vocab_size: usize) -> Self {
        Self {
            vocab_size,
            decoder_lstm_dim: 640,
            decoder_lstm_layers: 2,
        }
    }
}

/// Audio for one decode.
pub(crate) struct Clip {
    /// Log-mel features, `[frames, mels]`.
    pub features: Array2<f32>,
    /// Multitalker only: (speaker, everyone else) activity, stretched over the clip.
    pub targets: Option<(Vec<f32>, Vec<f32>)>,
}

impl Clip {
    fn len(&self) -> usize {
        self.features.nrows()
    }
}

pub struct ParakeetTDTModel {
    encoder: Encoder,
    decoder_joint: DecoderJoint,
    config: TDTModelConfig,
    limits: Limits,
    /// The hotwords and their alpha, see [`ParakeetTDT::set_hotwords`](crate::ParakeetTDT).
    hotwords: Option<(Hotwords, f32)>,
}

/// The encoder graph, on whichever backend its execution configuration selects.
enum Encoder {
    #[cfg(feature = "ort")]
    Ort(Session),
    #[cfg(feature = "burn")]
    Burn(Box<TdtEncoder>),
}

/// The decoder/joint graph, on whichever backend its execution configuration selects.
enum DecoderJoint {
    #[cfg(feature = "ort")]
    Ort(Session),
    #[cfg(feature = "burn")]
    Burn(Box<TdtDecoderJoint>),
}

impl Encoder {
    fn load(path: &Path, config: &ExecutionConfig) -> Result<Self> {
        #[cfg(feature = "burn")]
        if config.execution_provider.is_burn() {
            return Ok(Self::Burn(Box::new(TdtEncoder::load(
                path,
                config.execution_provider,
            )?)));
        }
        #[cfg(feature = "ort")]
        {
            Ok(Self::Ort(config.build_session(path)?))
        }
        #[cfg(not(feature = "ort"))]
        {
            Err(Error::Config(format!(
                "{:?} needs the `ort` feature",
                config.execution_provider
            )))
        }
    }

    fn is_multitalker(&self) -> bool {
        match self {
            #[cfg(feature = "ort")]
            Self::Ort(session) => session.inputs().iter().any(|i| i.name() == "spk_targets"),
            #[cfg(feature = "burn")]
            Self::Burn(encoder) => encoder.has_speaker_gate(),
        }
    }

    /// Whether the export has the `speaker_gate` input
    fn has_speaker_gate(&self) -> bool {
        match self {
            #[cfg(feature = "ort")]
            Self::Ort(session) => session.inputs().iter().any(|i| i.name() == "speaker_gate"),
            #[cfg(feature = "burn")]
            Self::Burn(encoder) => encoder.has_speaker_gate(),
        }
    }
}

impl DecoderJoint {
    #[cfg_attr(not(feature = "burn"), allow(unused_variables))]
    fn load(path: &Path, config: &ExecutionConfig, vocab_size: usize) -> Result<Self> {
        #[cfg(feature = "burn")]
        if config.execution_provider.is_burn() {
            return Ok(Self::Burn(Box::new(TdtDecoderJoint::load(
                path,
                config.execution_provider,
                vocab_size,
            )?)));
        }
        #[cfg(feature = "ort")]
        {
            Ok(Self::Ort(config.build_session(path)?))
        }
        #[cfg(not(feature = "ort"))]
        {
            Err(Error::Config(format!(
                "{:?} needs the `ort` feature",
                config.execution_provider
            )))
        }
    }
}

impl ParakeetTDTModel {
    /// Load a TDT model, running the encoder and the decoder/joint under separate execution
    /// configurations.
    ///
    /// # Arguments
    /// * `model_dir` - Directory containing encoder and decoder_joint ONNX files
    /// * `exec_config` - Execution configuration for the encoder session
    /// * `joint_config` - Execution configuration for the decoder/joint session
    /// * `vocab_size` - Vocabulary size (number of tokens including blank)
    pub fn from_pretrained_with_configs<P: AsRef<Path>>(
        model_dir: P,
        exec_config: ExecutionConfig,
        joint_config: ExecutionConfig,
        vocab_size: usize,
    ) -> Result<Self> {
        let model_dir = model_dir.as_ref();

        if vocab_size == 0 {
            return Err(Error::Config("TDT vocabulary is empty".into()));
        }
        let encoder_int8 = !exec_config.execution_provider.is_burn();
        let joint_int8 = !joint_config.execution_provider.is_burn();
        let encoder_path = Self::find_encoder(model_dir, encoder_int8)?;
        let decoder_joint_path = Self::find_decoder_joint(model_dir, joint_int8)?;

        let config = TDTModelConfig::new(vocab_size);

        let encoder = Encoder::load(&encoder_path, &exec_config)?;
        let decoder_joint = DecoderJoint::load(&decoder_joint_path, &joint_config, vocab_size)?;

        Ok(Self {
            encoder,
            decoder_joint,
            config,
            limits: Limits::new(&exec_config),
            hotwords: None,
        })
    }

    pub fn set_hotwords(&mut self, hotwords: Option<(Hotwords, f32)>) {
        self.hotwords = hotwords;
    }

    /// Multitalker TDT: whether no targets runs the plain base model.
    pub fn has_speaker_gate(&self) -> bool {
        self.encoder.has_speaker_gate()
    }
    //file names simply from: https://huggingface.co/istupakov/parakeet-tdt-0.6b-v3-onnx/tree/main
    /// `int8`: whether int8 exports may be picked (burn runs fp32 exports only).
    fn find_encoder(dir: &Path, int8: bool) -> Result<PathBuf> {
        let candidates = [
            "encoder-model.onnx",
            "encoder.onnx",
            "encoder-model.int8.onnx",
        ];
        for candidate in &candidates {
            let path = dir.join(candidate);
            if path.exists() && (int8 || !candidate.contains(".int8.")) {
                return Ok(path);
            }
        }
        // fallback
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if let Some(name) = path.file_name().and_then(|s| s.to_str())
                    && name.starts_with("encoder")
                    && name.ends_with(".onnx")
                    && (int8 || !name.contains(".int8."))
                {
                    return Ok(path);
                }
            }
        }
        Err(Error::Config(format!(
            "No encoder model found in {}",
            dir.display()
        )))
    }

    fn find_decoder_joint(dir: &Path, int8: bool) -> Result<PathBuf> {
        let candidates = [
            "decoder_joint-model.onnx",
            "decoder_joint-model.int8.onnx",
            "decoder_joint.onnx",
            "decoder-model.onnx",
        ];
        for candidate in &candidates {
            let path = dir.join(candidate);
            if path.exists() && (int8 || !candidate.contains(".int8.")) {
                return Ok(path);
            }
        }
        Err(Error::Config(format!(
            "No decoder_joint model found in {}",
            dir.display()
        )))
    }

    /// Greedy decoding of `clips`, one result each, in order.
    pub(crate) fn run(&mut self, clips: &[Clip]) -> Vec<Result<Hypothesis>> {
        let limits = self.limits;
        transducer::run(self, clips, limits)
    }
}

impl Transducer for ParakeetTDTModel {
    type Clip = Clip;

    fn frames(clip: &Clip) -> usize {
        clip.len()
    }

    fn blank_id(&self) -> usize {
        self.config.vocab_size - 1
    }

    fn lstm_shape(&self) -> (usize, usize) {
        (
            self.config.decoder_lstm_layers,
            self.config.decoder_lstm_dim,
        )
    }

    fn hotwords(&self) -> Option<(&Hotwords, f32)> {
        self.hotwords.as_ref().map(|(h, alpha)| (h, *alpha))
    }

    fn encode(&mut self, clips: &[&Clip]) -> Result<Vec<Array2<f32>>> {
        let time = clips.iter().map(|c| c.len()).max().unwrap_or(0);
        let mels = clips.first().map_or(0, |c| c.features.ncols());
        // TDT encoder expects (batch, features, time) not (batch, time, features)
        let mut input = Array3::<f32>::zeros((clips.len(), mels, time));
        for (mut row, clip) in input.outer_iter_mut().zip(clips) {
            row.slice_mut(s![.., ..clip.len()])
                .assign(&clip.features.t());
        }
        let lengths: Vec<i64> = clips.iter().map(|c| c.len() as i64).collect();
        let masks = if self.encoder.is_multitalker() {
            Some(SpeakerMasks::new(clips, time))
        } else if clips.iter().any(|c| c.targets.is_some()) {
            return Err(Error::Config(
                "speaker targets need a multitalker TDT encoder (spk_targets input)".into(),
            ));
        } else {
            None
        };

        let (encoded, frames) = match &mut self.encoder {
            #[cfg(feature = "ort")]
            Encoder::Ort(session) => {
                let mut inputs: Vec<(String, ort::session::SessionInputValue)> = vec![
                    (
                        "audio_signal".into(),
                        ort::value::Value::from_array(input)?.into(),
                    ),
                    (
                        "length".into(),
                        ort::value::Value::from_array(Array1::from_vec(lengths))?.into(),
                    ),
                ];
                if let Some(masks) = masks {
                    for (name, mask) in [
                        ("spk_targets", masks.speaker),
                        ("bg_spk_targets", masks.others),
                    ] {
                        inputs.push((name.into(), ort::value::Value::from_array(mask)?.into()));
                    }
                    if session.inputs().iter().any(|i| i.name() == "speaker_gate") {
                        inputs.push((
                            "speaker_gate".into(),
                            ort::value::Value::from_array(Array1::from_vec(masks.gate))?.into(),
                        ));
                    }
                }
                let outputs = session.run(inputs)?;
                // TDT encoder outputs [batch, encoder_dim, time] directly
                let encoded =
                    crate::tensor_utils::extract_3d_f32(&outputs["outputs"], "encoder output")?;
                let frames = crate::tensor_utils::extract_1d_i64(
                    &outputs["encoded_lengths"],
                    "encoder lengths",
                )?;
                (encoded, frames.to_vec())
            }
            #[cfg(feature = "burn")]
            Encoder::Burn(encoder) => encoder.run(input, lengths, masks)?,
        };
        if encoded.shape()[0] != clips.len() || frames.len() != clips.len() {
            return Err(Error::Model(format!(
                "encoder returned {} clips for a batch of {}",
                encoded.shape()[0],
                clips.len()
            )));
        }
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
        match &mut self.decoder_joint {
            #[cfg(feature = "ort")]
            DecoderJoint::Ort(session) => {
                let batch = last_tokens.len();
                let targets = Array2::from_shape_vec((batch, 1), last_tokens)
                    .map_err(|e| Error::Model(format!("Failed to create targets: {e}")))?;
                let outputs = session.run(ort::inputs!(
                    "encoder_outputs" => ort::value::Value::from_array(frames)?,
                    "targets" => ort::value::Value::from_array(targets)?,
                    "target_length" => ort::value::Value::from_array(Array1::from_elem(batch, 1i32))?,
                    "input_states_1" => ort::value::Value::from_array(state_h)?,
                    "input_states_2" => ort::value::Value::from_array(state_c)?
                ))?;
                let (_, logits) = outputs["outputs"]
                    .try_extract_tensor::<f32>()
                    .map_err(|e| Error::Model(format!("Failed to extract logits: {e}")))?;
                let state = |name: &str| crate::tensor_utils::extract_3d_f32(&outputs[name], name);
                Ok((
                    logits.to_vec(),
                    state("output_states_1")?,
                    state("output_states_2")?,
                ))
            }
            #[cfg(feature = "burn")]
            DecoderJoint::Burn(decoder) => {
                let step = decoder.step(frames.view(), &last_tokens, &state_h, &state_c)?;
                Ok((step.logits, step.state_h, step.state_c))
            }
        }
    }
}

fn encoder_frames(features: usize) -> usize {
    features.div_ceil(batch::SUBSAMPLING)
}

/// Speaker inputs of a multitalker encoder, one row per clip, padded like the audio.
pub(crate) struct SpeakerMasks {
    pub speaker: Array2<f32>,
    pub others: Array2<f32>,
    /// 0 turns the speaker parts off, so a clip without targets runs exactly the base model.
    pub gate: Vec<f32>,
}

impl SpeakerMasks {
    /// `time`: feature frames of the padded batch.
    fn new(clips: &[&Clip], time: usize) -> Self {
        let shape = (clips.len(), encoder_frames(time));
        let mut masks = Self {
            speaker: Array2::zeros(shape),
            others: Array2::zeros(shape),
            gate: Vec::with_capacity(clips.len()),
        };
        for (row, clip) in clips.iter().enumerate() {
            let frames = encoder_frames(clip.len());
            let mut speaker = masks.speaker.slice_mut(s![row, ..frames]);
            let mut others = masks.others.slice_mut(s![row, ..frames]);
            match &clip.targets {
                Some((spk, bg)) => {
                    speaker.assign(&Array1::from_vec(stretch(spk, frames)));
                    others.assign(&Array1::from_vec(stretch(bg, frames)));
                }
                None => speaker.fill(1.0),
            }
            masks
                .gate
                .push(if clip.targets.is_some() { 1.0 } else { 0.0 });
        }
        masks
    }
}

/// `mask` stretched to `frames` values, nearest earlier frame.
pub(crate) fn stretch(mask: &[f32], frames: usize) -> Vec<f32> {
    if mask.is_empty() {
        return vec![0.0; frames];
    }
    (0..frames).map(|i| mask[i * mask.len() / frames]).collect()
}

#[cfg(test)]
mod tests {
    use super::{Clip, SpeakerMasks, encoder_frames, stretch};
    use ndarray::{Array2, array};

    #[test]
    fn stretch_takes_the_nearest_earlier_frame() {
        assert_eq!(stretch(&[1.0, 0.0], 4), [1.0, 1.0, 0.0, 0.0]);
        assert_eq!(stretch(&[1.0], 3), [1.0, 1.0, 1.0]);
        assert_eq!(stretch(&[1.0, 0.0, 1.0, 0.0], 2), [1.0, 1.0]);
        assert_eq!(stretch(&[], 2), [0.0, 0.0]);
    }

    #[test]
    fn speaker_masks_are_padded_like_the_audio() {
        let clip = |frames, targets| Clip {
            features: Array2::zeros((frames, 1)),
            targets,
        };
        let long = clip(32, None);
        let short = clip(16, Some((vec![0.0, 1.0], vec![1.0])));
        let masks = SpeakerMasks::new(&[&long, &short], 32);
        assert_eq!(encoder_frames(32), 4);
        assert_eq!(
            masks.speaker,
            array![[1.0, 1.0, 1.0, 1.0], [0.0, 1.0, 0.0, 0.0]]
        );
        assert_eq!(
            masks.others,
            array![[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]]
        );
        assert_eq!(masks.gate, [0.0, 1.0]);
    }
}
