# Export Cohere Transcribe 2.0 (Nano or the full model) to ONNX for parakeet-rs.
#
# The model is loaded with transformers (CohereAsrV2ForConditionalGeneration) in fp32 and written
# in the usual encoder / merged decoder layout of Hugging Face ONNX exports:
#   encoder_model.onnx           input_features [batch, frames, 128], attention_mask
#                                [batch, frames] (1 for audio, 0 for padding)
#                                -> last_hidden_state [batch, T, 1024]
#                                (the encoder and the projection to the decoder's width), and
#                                word_timestamp_hidden_states, word_boundary_hidden_states
#                                [batch, T, encoder width]: the outputs of the two encoder blocks
#                                the alignment heads read, before the final norm
#   decoder_model_merged.onnx    input_ids, position_ids, encoder_hidden_states,
#                                encoder_attention_mask [batch, T], the valid encoder frames
#                                (on every step), past_key_values.N.{decoder,encoder}.{key,value}
#                                -> logits [batch, 1, vocab] (last position), present.N.*
#   alignment_head.onnx          word_timestamp_hidden_states, word_boundary_hidden_states,
#                                input_features -> word_timestamp_logits [1, T, CTC classes],
#                                word_boundary_logits [1, frames, 2]
#                                (CohereAsrV2AlignmentHead, for word timestamps; always fp32)
#   tokenizer.json, alignment_tokenizer.json
#
# Clips in a batch are padded at the end. A clip of `n` frames has ceil(n / 8) valid encoder frames.
# If you pad `encoder_hidden_states` yourself, use any value but 0: the decoder normalizes each
# frame, and an all-zero one gives NaN even when it's masked.
#
# The decoder has no If node. The cross-attention cache is the past one with the keys and values
# of `encoder_hidden_states` appended, and present.N.encoder.* holds only the appended part. So the
# first step passes the encoder output and an empty cross-attention cache, and later steps pass
# an empty encoder output and the first step's cache.
#
# Self-attention uses the model's KV heads (4) and cross-attention all heads (8), so the two
# caches have different shapes.
#
# The graphs are exported with PyTorch's dynamo exporter (opset 23); onnx_export.py in this
# folder holds the shared settings, keep it next to this script.
#
# Setup (transformers from git main, Python 3.11+):
#   pip install torch onnx onnxscript onnxruntime numpy soundfile
#   pip install "transformers[torch,audio] @ git+https://github.com/huggingface/transformers"
#
# Usage:
#   python export_cohere_transcribe2.py <output dir> [--model CohereLabs/cohere-transcribe-2.0]
#       [--int8] [--check-audio speech.wav]

import argparse
import gc
import os
import shutil
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import apply_rotary_pos_emb, repeat_kv

import onnx_export

parser = argparse.ArgumentParser(description="Export Cohere Transcribe 2.0 to ONNX.")
parser.add_argument("output_dir", help="Where to write the ONNX files")
parser.add_argument("--model", default="CohereLabs/cohere-transcribe-2.0-nano", help="Hugging Face repo or local folder")
parser.add_argument("--int8", action="store_true", help="Also write *_quantized.onnx (weight-only int8)")
parser.add_argument("--check-audio", help="16 kHz mono WAV: compare the exported graphs with transformers on it")
args = parser.parse_args()

torch.set_grad_enabled(False)


def save(raw, path, data_file):
    """Move a raw export to its final file. The full model's encoder is 8 GB, so the raw one is
    deleted before the final one is written."""
    exported = onnx.load(raw)
    for name in os.listdir(os.path.dirname(raw)):
        os.remove(os.path.join(os.path.dirname(raw), name))
    onnx_export.save(exported, path, data_file)


class Encoder(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.encoder = model.model.encoder
        self.projector = model.model.multi_modal_projector
        head_config = model.config.alignment_head_config
        self.head_layers = (head_config.word_timestamp_layer, head_config.word_boundary_layer)

    def forward(self, input_features, attention_mask):
        # CohereAsrV2Encoder.forward with the attention mask written out: create_bidirectional_mask
        # goes through as_strided, which the ONNX exporter can't convert.
        encoder = self.encoder
        hidden = encoder.subsampler(input_features, attention_mask)
        frames = (attention_mask.sum(-1) + 7) // 8
        # [batch, 1, 1, T] for the convolutions, and [batch, 1, T, T] for attention: ONNX Runtime's
        # Attention doesn't broadcast the query axis
        conv_mask = (torch.arange(hidden.shape[1])[None] < frames[:, None])[:, None, None]
        mask = conv_mask.expand(-1, -1, hidden.shape[1], -1)
        position_ids = torch.arange(hidden.shape[1])[None].expand(hidden.shape[0], -1)
        position_embeddings = encoder.rotary_emb(hidden, position_ids)
        outputs = []
        for layer in encoder.layers:
            hidden = layer(hidden, attention_mask=mask, conv_mask=conv_mask, position_embeddings=position_embeddings)
            outputs.append(hidden)
        heads = self.head_layers
        return self.projector(encoder.out_norm(hidden)), outputs[heads[0]], outputs[heads[1]]


class AlignmentHead(torch.nn.Module):
    """CohereAsrV2AlignmentHead without padding: word timestamp (CTC) logits per encoder frame and
    word start/end logits per spectrogram frame."""

    def __init__(self, model):
        super().__init__()
        head = model.alignment_head
        self.timestamp_head = head.word_timestamp_head[str(head.config.word_timestamp_layer)]
        self.projector = head.projector
        self.boundary_head = head.word_boundary_head

    def forward(self, word_timestamp_hidden_states, word_boundary_hidden_states, input_features):
        timestamp_logits = self.timestamp_head(word_timestamp_hidden_states)
        # CohereAsrV2AlignmentHeadProjector.forward. The encoder has at least frames / 8 outputs,
        # so the padding branch there never applies.
        projector = self.projector
        frames = input_features.shape[1]
        hidden = projector.encoder_projection(word_boundary_hidden_states)[:, :, None] + projector.subframe_embeddings
        hidden = hidden.flatten(start_dim=1, end_dim=2)[:, :frames].transpose(1, 2)
        hidden = hidden + projector.mel_projection(input_features.transpose(1, 2))
        return timestamp_logits, self.boundary_head(hidden)


class Decoder(torch.nn.Module):
    """One decoder step over `input_ids`, the same computation as CohereAsrV2Decoder with an
    EncoderDecoderCache, written out so the caches are plain inputs and outputs."""

    def __init__(self, model):
        super().__init__()
        decoder = model.model.decoder
        config = decoder.config
        self.embed_tokens = decoder.embed_tokens
        self.rotary_emb = decoder.rotary_emb
        self.layers = decoder.layers
        self.norm = decoder.norm
        self.proj_out = model.proj_out
        self.heads = config.num_attention_heads
        self.kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim

    def split(self, x, heads):
        # Explicit sizes: a -1 can't be inferred for an empty encoder output. The q/k norms are
        # over head_dim, the last axis either way.
        return x.view(x.shape[0], x.shape[1], heads, self.head_dim).transpose(1, 2)

    def forward(self, input_ids, position_ids, encoder_hidden_states, encoder_attention_mask, past):
        hidden = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(hidden, position_ids)
        steps = input_ids.shape[1]
        past_len = past[0].shape[2]
        # a token sees the cache and the tokens up to itself
        query_pos = torch.arange(steps) + past_len
        key_pos = torch.arange(past_len + steps)
        causal = key_pos[None, :] <= query_pos[:, None]
        audio = encoder_attention_mask.bool()[:, None, None].expand(-1, -1, steps, -1)

        present = []
        for i, layer in enumerate(self.layers):
            past_k, past_v, past_ek, past_ev = past[4 * i : 4 * i + 4]

            attn = layer.self_attn
            x = layer.input_layernorm(hidden)
            q = attn.q_norm(self.split(attn.q_proj(x), self.heads))
            k = attn.k_norm(self.split(attn.k_proj(x), self.kv_heads))
            v = self.split(attn.v_proj(x), self.kv_heads)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
            groups = self.heads // self.kv_heads
            out = F.scaled_dot_product_attention(
                q, repeat_kv(k, groups), repeat_kv(v, groups), attn_mask=causal, scale=attn.scaling
            )
            hidden = hidden + attn.o_proj(out.transpose(1, 2).reshape(hidden.shape))

            cross = layer.encoder_attn
            x = layer.post_attention_layernorm(hidden)
            q = cross.q_norm(self.split(cross.q_proj(x), self.heads))
            new_ek = cross.k_norm(self.split(cross.k_proj(encoder_hidden_states), self.heads))
            new_ev = self.split(cross.v_proj(encoder_hidden_states), self.heads)
            ek = torch.cat([past_ek, new_ek], dim=2)
            ev = torch.cat([past_ev, new_ev], dim=2)
            out = F.scaled_dot_product_attention(q, ek, ev, attn_mask=audio, scale=cross.scaling)
            hidden = hidden + cross.o_proj(out.transpose(1, 2).reshape(hidden.shape))

            hidden = hidden + layer.mlp(layer.final_layernorm(hidden))
            present += [k, v, new_ek, new_ev]

        logits = self.proj_out(self.norm(hidden[:, -1:]))
        return (logits, *present)


print(f"loading {args.model}")
model_dir = args.model if os.path.isdir(args.model) else snapshot_download(args.model)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, dtype=torch.float32).eval()
processor = AutoProcessor.from_pretrained(model_dir)
processor.feature_extractor.dither = 0.0
dec_config = model.config.decoder_config
layers = dec_config.num_hidden_layers
head_dim = dec_config.head_dim

if args.check_audio:
    audio, sr = sf.read(args.check_audio, dtype="float32")
    assert sr == 16000 and audio.ndim == 1, "--check-audio must be 16 kHz mono"
else:
    audio = np.random.default_rng(0).standard_normal(16000 * 4).astype(np.float32) * 0.1
inputs = processor.apply_transcription_request(audio[: 16000 * 30], language="en", transcript_mode="verbatim", sampling_rate=16000)
valid = int(inputs["attention_mask"][0].sum())
# contiguous: the feature extractor returns a transposed view, whose strides would be traced
features = inputs["input_features"][:1, :valid].contiguous()
mask = torch.ones(1, valid, dtype=torch.int64)
prompt = inputs["decoder_input_ids"][:1]
# Two clips, the second one padded: torch.export fixes a batch axis of size 1.
short = valid * 2 // 3
batch_mask = mask.repeat(2, 1)
batch_mask[1, short:] = 0
batch_features = features.repeat(2, 1, 1) * batch_mask[:, :, None]
batch_encoder_mask = (torch.arange((valid + 7) // 8)[None] < (batch_mask.sum(-1, keepdim=True) + 7) // 8).long()

cache_names, present_names = [], []
for i in range(layers):
    for part in ("decoder.key", "decoder.value", "encoder.key", "encoder.value"):
        cache_names.append(f"past_key_values.{i}.{part}")
        present_names.append(f"present.{i}.{part}")

os.makedirs(args.output_dir, exist_ok=True)
# onnx appends to an existing external data file, so old outputs are removed first
for name in os.listdir(args.output_dir):
    if name.startswith(("encoder_model", "decoder_model_merged", "alignment_head")):
        os.remove(os.path.join(args.output_dir, name))
encoder_path = os.path.join(args.output_dir, "encoder_model.onnx")
decoder_path = os.path.join(args.output_dir, "decoder_model_merged.onnx")
head_path = os.path.join(args.output_dir, "alignment_head.onnx")
head_outputs = ["word_timestamp_hidden_states", "word_boundary_hidden_states"]
encoder = Encoder(model)
head = AlignmentHead(model)
decoder = Decoder(model).eval()
with tempfile.TemporaryDirectory() as tmp:
    print("exporting the encoder")
    raw = os.path.join(tmp, "encoder.onnx")
    onnx_export.export(
        encoder, (batch_features, batch_mask), raw,
        input_names=["input_features", "attention_mask"], output_names=["last_hidden_state", *head_outputs],
        dynamic_axes={"input_features": [0, 1], "attention_mask": [0, 1]},
    )
    save(raw, encoder_path, "encoder_model.onnx_data")

    print("exporting the alignment head")
    _, timestamp_hidden, boundary_hidden = encoder(features, mask)
    raw = os.path.join(tmp, "alignment_head.onnx")
    onnx_export.export(
        head, (timestamp_hidden, boundary_hidden, features), raw,
        input_names=[*head_outputs, "input_features"],
        output_names=["word_timestamp_logits", "word_boundary_logits"],
        dynamic_axes={head_outputs[0]: [1], head_outputs[1]: [1], "input_features": [1]},
    )
    save(raw, head_path, "alignment_head.onnx_data")

    print("exporting the decoder")
    # Example sizes of at least 2 on every dynamic axis: torch.export fixes axes of size 0 or 1.
    hidden = encoder(batch_features, batch_mask)[0]
    kv = dec_config.num_key_value_heads
    heads = dec_config.num_attention_heads
    example_past = []
    for _ in range(layers):
        example_past += [torch.zeros(2, kv, 3, head_dim), torch.zeros(2, kv, 3, head_dim),
                         torch.zeros(2, heads, 2, head_dim), torch.zeros(2, heads, 2, head_dim)]
    example_mask = torch.cat([torch.ones(2, 2, dtype=torch.int64), batch_encoder_mask], dim=1)
    raw = os.path.join(tmp, "decoder.onnx")
    # The caches are one tuple argument, so this doesn't go through onnx_export.export, which
    # takes one dynamic shape per forward argument. Same settings.
    auto = torch.export.Dim.AUTO
    torch.onnx.export(
        decoder,
        (prompt[:, :2].repeat(2, 1), torch.tensor([[3, 4]] * 2), hidden, example_mask, tuple(example_past)),
        raw,
        input_names=["input_ids", "position_ids", "encoder_hidden_states", "encoder_attention_mask", *cache_names],
        output_names=["logits", *present_names],
        dynamic_shapes=(*({0: auto, 1: auto} for _ in range(4)), tuple({0: auto, 2: auto} for _ in cache_names)),
        opset_version=onnx_export.OPSET,
        dynamo=True,
    )
    dims = {i.name: i.type.tensor_type.shape.dim for i in onnx.load(raw, load_external_data=False).graph.input}
    axes = {name: 2 if name in cache_names else 1 for name in dims}
    fixed = [name for name, axis in axes.items() for a in (0, axis) if dims[name][a].HasField("dim_value")]
    if fixed:
        raise RuntimeError(f"{fixed}: dynamic axes became fixed sizes in the export")
    save(raw, decoder_path, "decoder_model_merged.onnx_data")

# transformers' outputs for the check at the end. The model is freed before quantizing and
# checking, which load the exported graphs: the full model is 8 GB in fp32.
eos = model.config.eos_token_id
expected_hidden = encoder(features, mask)[0].numpy()
expected_alignment = model.generate(
    input_features=features, attention_mask=inputs["attention_mask"][:1, :valid], decoder_input_ids=prompt,
    do_sample=False, num_beams=1, return_alignment_logits=True,
).alignment_logits
expected = model.generate(input_features=features, attention_mask=inputs["attention_mask"][:1, :valid],
                          decoder_input_ids=prompt, do_sample=False, num_beams=1)[0, prompt.shape[1]:].tolist()
if expected and expected[-1] == eos:
    expected = expected[:-1]
expected_logits = model(input_features=features, decoder_input_ids=prompt).logits[:, -1:].numpy()
del model, encoder, head, decoder, hidden
gc.collect()

shutil.copy(os.path.join(model_dir, "tokenizer.json"), args.output_dir)
shutil.copy(
    os.path.join(model_dir, "alignment_tokenizer", "tokenizer.json"),
    os.path.join(args.output_dir, "alignment_tokenizer.json"),
)

if args.int8:
    # Weight-only int8 (MatMulNBits, blocks of 32) with int8 compute. On the 28 FLEURS clips of
    # the Nano repo it gives the same text as fp32 at the same speed; quantize_dynamic with
    # onnx_export.INT8_OPS changed 16 of the 28 texts (zh CER 13.6% -> 33.0%).
    # The alignment head stays fp32, as transformers keeps it (_keep_in_fp32_modules_strict).
    from onnxruntime.quantization.matmul_nbits_quantizer import (
        DefaultWeightOnlyQuantConfig,
        MatMulNBitsQuantizer,
    )

    for name in ("encoder_model", "decoder_model_merged"):
        print(f"quantizing {name}")
        config = DefaultWeightOnlyQuantConfig(block_size=32, is_symmetric=True, bits=8, accuracy_level=4)
        quantizer = MatMulNBitsQuantizer(onnx.load(os.path.join(args.output_dir, f"{name}.onnx")), algo_config=config)
        quantizer.process()
        quantizer.model.save_model_to_file(
            os.path.join(args.output_dir, f"{name}_quantized.onnx"), use_external_data_format=True
        )


def greedy(session_encoder, session_decoder, features, lengths, prompt, steps):
    """Greedy decode of a batch with the exported graphs; returns the encoder output, the token ids
    of each clip and the first step's logits."""
    batch = len(lengths)
    mask = (np.arange(features.shape[1])[None] < np.array(lengths)[:, None]).astype(np.int64)
    hidden = session_encoder.run(["last_hidden_state"], {"input_features": features, "attention_mask": mask})[0]
    frames = (np.array(lengths) + 7) // 8
    encoder_mask = (np.arange(hidden.shape[1])[None] < frames[:, None]).astype(np.int64)
    empty_hidden = np.zeros((batch, 0, hidden.shape[2]), np.float32)
    past = {}
    for i in range(layers):
        for part, h in (("decoder", kv), ("encoder", heads)):
            for kind in ("key", "value"):
                past[f"past_key_values.{i}.{part}.{kind}"] = np.zeros((batch, h, 0, head_dim), np.float32)
    ids, first_logits = np.repeat(prompt, batch, axis=0), None
    tokens, done = [[] for _ in lengths], [False] * batch
    for step in range(steps):
        start = past["past_key_values.0.decoder.key"].shape[2]
        out = session_decoder.run(None, {
            "input_ids": ids,
            "position_ids": np.arange(start, start + ids.shape[1], dtype=np.int64)[None].repeat(batch, axis=0),
            "encoder_hidden_states": hidden if step == 0 else empty_hidden,
            "encoder_attention_mask": encoder_mask,
            **past,
        })
        logits, present = out[0], dict(zip(present_names, out[1:]))
        if first_logits is None:
            first_logits = logits
        for name in cache_names:
            new = present[name.replace("past_key_values", "present")]
            if ".decoder." in name or step == 0:
                past[name] = new
        ids = logits[:, -1].argmax(-1).astype(np.int64)[:, None]
        for clip, token in enumerate(ids[:, 0].tolist()):
            done[clip] = done[clip] or token == eos
            if not done[clip]:
                tokens[clip].append(token)
        if all(done):
            break
    return hidden, tokens, first_logits


options = ort.SessionOptions()
variants = [("fp32", "")] + ([("int8", "_quantized")] if args.int8 else [])
for label, suffix in variants:
    enc = ort.InferenceSession(os.path.join(args.output_dir, f"encoder_model{suffix}.onnx"), options, providers=["CPUExecutionProvider"])
    dec = ort.InferenceSession(os.path.join(args.output_dir, f"decoder_model_merged{suffix}.onnx"), options, providers=["CPUExecutionProvider"])
    hidden, (tokens,), logits = greedy(enc, dec, features.numpy(), [valid], prompt.numpy(), len(expected) + 8)
    print(f"{label}: encoder max abs diff {float(np.abs(hidden - expected_hidden).max()):.2e}, "
          f"first step logits max abs diff {float(np.abs(logits - expected_logits).max()):.2e}, "
          f"greedy tokens equal to transformers: {tokens == expected} ({len(tokens)} tokens)")
    # the short clip alone and padded in a batch
    alone, (short_tokens,), _ = greedy(enc, dec, features.numpy()[:, :short], [short], prompt.numpy(), len(expected) + 8)
    both, batch_tokens, _ = greedy(enc, dec, batch_features.numpy(), [valid, short], prompt.numpy(), len(expected) + 8)
    print(f"{label}: padded clip max abs diff {float(np.abs(both[1, :alone.shape[1]] - alone[0]).max()):.2e}, "
          f"batch tokens equal to single clips: {batch_tokens == [tokens, short_tokens]}")
    head_session = ort.InferenceSession(head_path, options, providers=["CPUExecutionProvider"])
    states = enc.run(head_outputs, {"input_features": features.numpy(), "attention_mask": mask.numpy()})
    timestamp_logits, boundary_logits = head_session.run(
        None, {head_outputs[0]: states[0], head_outputs[1]: states[1], "input_features": features.numpy()}
    )
    print(f"{label}: alignment head max abs diff, word timestamp logits "
          f"{float(np.abs(timestamp_logits - expected_alignment.word_timestamp_logits.numpy()).max()):.2e}, "
          f"word boundary logits "
          f"{float(np.abs(boundary_logits - expected_alignment.word_boundary_logits.numpy()).max()):.2e}")
    del enc, dec, head_session

for name in sorted(os.listdir(args.output_dir)):
    print(f"  {name}: {os.path.getsize(os.path.join(args.output_dir, name)) / 1e6:.0f} MB")
print(f"exported to: {args.output_dir}")
