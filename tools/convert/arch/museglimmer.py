"""GGUF conversion rules for the native GFX900 Muse Glimmer text model.

The .basalt pack keeps the source GGUF tensors byte-for-byte in its gguf section.
No NVFP4, CUDA, or NVIDIA checkpoint conversion is performed here.
"""
from __future__ import annotations

import math
import re

import model_sections as S
from . import Arch, gguf_stem, register


LAYERS = 52
HIDDEN = 6656
FFN = 19968
HEADS = 32
KV_HEADS = 2
HEAD_DIM = 128
SLIDING_WINDOW = 2048
VOCAB_SIZE = 202048
EXPECTED_PATTERN = [i % 4 != 3 for i in range(LAYERS)]

# GGML types currently covered by the native GFX900 MMVQ implementation.
NATIVE_MATRIX_TYPES = frozenset({
    "Q1_0", "Q4_0", "Q5_0", "Q5_1", "Q8_0", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K",
    "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S", "IQ2_S",
    "IQ4_XS", "IQ1_M", "Q2_0",
})
NATIVE_VECTOR_TYPES = frozenset({"F32", "F16", "BF16"})
# Keep this set identical to embed_type_supported() in src/kernels/hip/iq_kernels.cu:
# the native embedding decoder accepts IQ formats, Q6_K, BF16 and the repository's Q1_0 extension.
# Other formats may have a row-size helper or MMVQ decoder without having an embedding-row decoder.
NATIVE_EMBED_TYPES = frozenset({
    "Q1_0", "Q6_K", "BF16",
    "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S",
    "IQ2_S", "IQ4_XS", "IQ1_M",
})
NVIDIA_ONLY_TYPES = frozenset({"NVFP4", "NVFP4_PLANES"})
NATIVE_PRETOKS = frozenset({"gpt-4o", "llama4"})


class MuseGlimmer(Arch):
    name = "muse-glimmer"
    side_sections = False
    mmproj_only = False
    sampling_kv = {}
    not_in_dense = frozenset()

    def split_source(self, model, kv: dict) -> None:
        """Keep model weights in the raw GGUF section instead of the dense-pool conversion path."""
        unsupported = []
        nvidia = []
        self.source_tensors = {}
        for name, (_, tensor, _) in model.where.items():
            kind = tensor.type_name
            self.source_tensors[name] = tensor
            if kind in NVIDIA_ONLY_TYPES:
                nvidia.append(f"{name} ({kind})")
            elif kind not in NATIVE_MATRIX_TYPES and kind not in NATIVE_VECTOR_TYPES:
                unsupported.append(f"{name} ({kind})")
        if nvidia:
            raise S.ConvertError(
                "Muse Glimmer GFX900 does not accept NVIDIA-specific tensor encodings: " + ", ".join(nvidia[:8])
            )
        if unsupported:
            raise S.ConvertError(
                "Muse Glimmer GFX900 has no native kernel for these GGUF tensor encodings: " +
                ", ".join(unsupported[:8])
            )
        embedding = self.source_tensors.get("token_embd.weight")
        if embedding is None:
            raise S.ConvertError("missing required tensor token_embd.weight")
        if embedding.type_name not in NATIVE_EMBED_TYPES:
            raise S.ConvertError(
                f"token_embd.weight uses {embedding.type_name}; no GFX900 embedding-row kernel supports this format"
            )
        output = self.source_tensors.get("output.weight")
        if output is None:
            raise S.ConvertError("missing required tensor output.weight")
        if output.type_name not in NATIVE_MATRIX_TYPES and output.type_name not in NATIVE_VECTOR_TYPES:
            raise S.ConvertError(
                f"output.weight uses {output.type_name}; no native GFX900 output-projection kernel supports this format"
            )
        self.not_in_dense = frozenset(model.where)

    def check(self, kv: dict, own: dict) -> None:
        prefix = "muse-glimmer."
        expected = (
            ("block_count", LAYERS), ("embedding_length", HIDDEN), ("feed_forward_length", FFN),
            ("attention.head_count", HEADS), ("attention.head_count_kv", KV_HEADS),
            ("attention.key_length", HEAD_DIM), ("attention.sliding_window", SLIDING_WINDOW),
        )
        for key, want in expected:
            try:
                got = int(kv.get(prefix + key, -1))
            except (TypeError, ValueError):
                got = -1
            if got != want:
                raise S.ConvertError(f"{prefix}{key} is {got}; this GFX900 port requires {want}")

        if kv.get(prefix + "attention.sliding_window_pattern") != EXPECTED_PATTERN:
            raise S.ConvertError(
                f"{prefix}attention.sliding_window_pattern must be 52 entries "
                "with [sliding, sliding, sliding, global] repeating"
            )
        tokens = kv.get("tokenizer.ggml.tokens")
        if not isinstance(tokens, list) or len(tokens) != VOCAB_SIZE:
            raise S.ConvertError(f"Muse Glimmer requires its {VOCAB_SIZE}-token GPT-2 BPE vocabulary")
        if kv.get("tokenizer.ggml.model") != "gpt2":
            raise S.ConvertError("Muse Glimmer requires tokenizer.ggml.model='gpt2'")
        if kv.get("tokenizer.ggml.pre") not in NATIVE_PRETOKS:
            raise S.ConvertError(
                "Muse Glimmer requires tokenizer.ggml.pre='gpt-4o' or 'llama4' for its o200k tokenizer"
            )
        if int(kv.get(prefix + "expert_count", 0) or 0) != 0:
            raise S.ConvertError("this Muse Glimmer port supports the dense text model, not an MoE variant")

        for key in ("rope.freq_base", "rope.freq_base_swa", "attention.layer_norm_rms_epsilon",
                    "attention.post_norm_epsilon"):
            value = kv.get(prefix + key)
            if value is not None:
                try:
                    parsed = float(value)
                except (TypeError, ValueError):
                    parsed = 0.0
                if not math.isfinite(parsed) or parsed <= 0:
                    raise S.ConvertError(f"{prefix}{key} must be finite and positive")
        for key in ("logit_scale", "final_logit_softcapping"):
            value = kv.get(prefix + key)
            if value is not None:
                try:
                    parsed = float(value)
                except (TypeError, ValueError):
                    parsed = float("nan")
                if not math.isfinite(parsed):
                    raise S.ConvertError(f"{prefix}{key} must be finite")

        expected_tensors = {
            "token_embd.weight": [HIDDEN, VOCAB_SIZE],
            "output.weight": [HIDDEN, VOCAB_SIZE],
            "output_norm.weight": [HIDDEN],
        }
        for layer in range(LAYERS):
            base = f"blk.{layer}."
            expected_tensors.update({
                base + "attn_norm.weight": [HIDDEN],
                base + "post_attention_norm.weight": [HIDDEN],
                base + "attn_q.weight": [HIDDEN, HEADS * HEAD_DIM],
                base + "attn_k.weight": [HIDDEN, KV_HEADS * HEAD_DIM],
                base + "attn_v.weight": [HIDDEN, KV_HEADS * HEAD_DIM],
                base + "attn_output.weight": [HEADS * HEAD_DIM, HIDDEN],
                base + "attn_q_norm.weight": [HEAD_DIM],
                base + "attn_k_norm.weight": [HEAD_DIM],
                base + "attn_gate.weight": [HIDDEN, HEADS * HEAD_DIM],
                base + "ffn_norm.weight": [HIDDEN],
                base + "post_ffw_norm.weight": [HIDDEN],
                base + "ffn_gate.weight": [HIDDEN, FFN],
                base + "ffn_up.weight": [HIDDEN, FFN],
                base + "ffn_down.weight": [FFN, HIDDEN],
            })
        missing, malformed = [], []
        for name, shape in expected_tensors.items():
            tensor = self.source_tensors.get(name)
            if tensor is None:
                missing.append(name)
            elif list(tensor.shape) != shape:
                malformed.append(f"{name} has shape {list(tensor.shape)}, expected {shape}")
            elif name.endswith("_norm.weight") or name in ("attn_norm.weight", "post_attention_norm.weight",
                                                            "ffn_norm.weight", "post_ffw_norm.weight",
                                                            "output_norm.weight"):
                if tensor.type_name not in NATIVE_VECTOR_TYPES:
                    malformed.append(f"{name} uses {tensor.type_name}; norms must be F32, F16 or BF16")
        if missing:
            raise S.ConvertError("Muse Glimmer GGUF is missing required tensors: " + ", ".join(missing[:12]))
        if malformed:
            raise S.ConvertError("Muse Glimmer GGUF has incompatible tensor metadata: " + "; ".join(malformed[:8]))

    def license(self, kv: dict) -> dict:
        value = kv.get("general.license")
        result = {"name": str(value).strip() if value else "Unknown"}
        if kv.get("general.quantized_by"):
            result["quantized_by"] = kv["general.quantized_by"]
        return result

    def default_name(self, first_gguf, kv: dict, sections_from: bool = False) -> str:
        stem = gguf_stem(first_gguf)
        match = re.search(r"-(IQ[0-9]+_[A-Za-z0-9_]+|Q[1-8][A-Za-z0-9_]*|BF16|F16)$", stem, re.I)
        suffix = f" {match.group(1)}" if match else ""
        return f"Muse Glimmer 1.5 30B{suffix}"

    def meta_extra(self, kv: dict, tensors: dict, own: dict) -> dict:
        prefix = "muse-glimmer."
        return {
            "arch": self.name,
            "geometry": {key[len(prefix):]: value for key, value in kv.items() if key.startswith(prefix)},
            "runtime": "native HIP GFX900",
            "weight_storage": "original GGUF tensor blocks; no requantization",
        }


register(MuseGlimmer())
