"""Native GGUF conversion contract for Muse Glimmer on GFX900."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import arch as A
import model_sections as S
from gguf_reader import TensorInfo


def metadata():
    return {
        "general.architecture": "muse-glimmer",
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "gpt-4o",
        "muse-glimmer.block_count": 52,
        "muse-glimmer.embedding_length": 6656,
        "muse-glimmer.feed_forward_length": 19968,
        "muse-glimmer.attention.head_count": 32,
        "muse-glimmer.attention.head_count_kv": 2,
        "muse-glimmer.attention.key_length": 128,
        "muse-glimmer.attention.sliding_window": 2048,
        "muse-glimmer.attention.sliding_window_pattern": [i % 4 != 3 for i in range(52)],
        "muse-glimmer.rope.freq_base": 10000.0,
        "muse-glimmer.rope.freq_base_swa": 500000.0,
        "muse-glimmer.logit_scale": 0.19611613513818404,
        "muse-glimmer.final_logit_softcapping": 20.0,
        "muse-glimmer.expert_count": 0,
        "tokenizer.ggml.tokens": ["token"] * 202048,
    }


class FakeModel:
    def __init__(self, tensors):
        self.where = {tensor.name: (None, tensor, Path("model.gguf")) for tensor in tensors}


def tensors():
    result = [
        TensorInfo("token_embd.weight", [6656, 202048], 14, "Q6_K", 0),
        TensorInfo("output.weight", [6656, 202048], 14, "Q6_K", 1 << 20),
        TensorInfo("output_norm.weight", [6656], 30, "BF16", 2 << 20),
    ]
    for layer in range(52):
        base = f"blk.{layer}."
        result.extend([
            TensorInfo(base + "attn_norm.weight", [6656], 30, "BF16", 3 << 20),
            TensorInfo(base + "post_attention_norm.weight", [6656], 30, "BF16", 4 << 20),
            TensorInfo(base + "attn_q.weight", [6656, 4096], 12, "Q4_K", 5 << 20),
            TensorInfo(base + "attn_k.weight", [6656, 256], 12, "Q4_K", 6 << 20),
            TensorInfo(base + "attn_v.weight", [6656, 256], 12, "Q4_K", 7 << 20),
            TensorInfo(base + "attn_output.weight", [4096, 6656], 12, "Q4_K", 8 << 20),
            TensorInfo(base + "attn_q_norm.weight", [128], 0, "F32", 9 << 20),
            TensorInfo(base + "attn_k_norm.weight", [128], 0, "F32", 10 << 20),
            TensorInfo(base + "attn_gate.weight", [6656, 4096], 12, "Q4_K", 11 << 20),
            TensorInfo(base + "ffn_norm.weight", [6656], 30, "BF16", 12 << 20),
            TensorInfo(base + "post_ffw_norm.weight", [6656], 30, "BF16", 13 << 20),
            TensorInfo(base + "ffn_gate.weight", [6656, 19968], 12, "Q4_K", 14 << 20),
            TensorInfo(base + "ffn_up.weight", [6656, 19968], 12, "Q4_K", 15 << 20),
            TensorInfo(base + "ffn_down.weight", [19968, 6656], 12, "Q4_K", 16 << 20),
        ])
    return result


class MuseGlimmerArchTest(unittest.TestCase):
    def setUp(self):
        self.arch = A.for_architecture("muse-glimmer")

    def test_architecture_is_registered(self):
        self.assertEqual(self.arch.name, "muse-glimmer")

    def test_native_geometry_and_tensor_directory_are_accepted(self):
        model = FakeModel(tensors())
        self.arch.split_source(model, metadata())
        self.arch.check(metadata(), {})
        self.assertEqual(self.arch.not_in_dense, frozenset(model.where))

    def test_wrong_tokenizer_pre_is_refused(self):
        kv = metadata()
        kv["tokenizer.ggml.pre"] = "qwen35"
        model = FakeModel(tensors())
        self.arch.split_source(model, kv)
        with self.assertRaises(S.ConvertError):
            self.arch.check(kv, {})

    def test_wrong_head_geometry_is_refused(self):
        model = FakeModel(tensors())
        self.arch.split_source(model, metadata())
        kv = metadata()
        kv["muse-glimmer.attention.head_count_kv"] = 4
        with self.assertRaises(S.ConvertError):
            self.arch.check(kv, {})

    def test_wrong_sliding_pattern_is_refused(self):
        model = FakeModel(tensors())
        self.arch.split_source(model, metadata())
        kv = metadata()
        kv["muse-glimmer.attention.sliding_window_pattern"][3] = True
        with self.assertRaises(S.ConvertError):
            self.arch.check(kv, {})

    def test_missing_tensor_is_refused(self):
        model = FakeModel(tensors()[:-1])
        self.arch.split_source(model, metadata())
        with self.assertRaises(S.ConvertError):
            self.arch.check(metadata(), {})

    def test_nvidia_quantization_is_refused(self):
        source = tensors()
        source[0] = TensorInfo("token_embd.weight", [6656, 202048], 40, "NVFP4", 0)
        with self.assertRaises(S.ConvertError):
            self.arch.split_source(FakeModel(source), metadata())

    def test_unsupported_gguf_quantization_is_refused(self):
        source = tensors()
        source[3] = TensorInfo("blk.0.attn_norm.weight", [6656], 3, "Q4_1", 0)
        with self.assertRaises(S.ConvertError):
            self.arch.split_source(FakeModel(source), metadata())

    def test_q6_k_embedding_is_supported_by_the_native_decoder(self):
        source = tensors()
        source[0] = TensorInfo("token_embd.weight", [6656, 202048], 14, "Q6_K", 0)
        model = FakeModel(source)
        self.arch.split_source(model, metadata())
        self.arch.check(metadata(), {})

    def test_q8_embedding_is_rejected_without_an_embedding_decoder(self):
        source = tensors()
        source[0] = TensorInfo("token_embd.weight", [6656, 202048], 8, "Q8_0", 0)
        with self.assertRaises(S.ConvertError):
            self.arch.split_source(FakeModel(source), metadata())

    def test_q5_embedding_is_rejected_without_an_embedding_decoder(self):
        source = tensors()
        source[0] = TensorInfo("token_embd.weight", [6656, 202048], 6, "Q5_0", 0)
        with self.assertRaises(S.ConvertError):
            self.arch.split_source(FakeModel(source), metadata())

    def test_q1_0_embedding_is_supported_by_the_native_decoder(self):
        source = tensors()
        source[0] = TensorInfo("token_embd.weight", [6656, 202048], 41, "Q1_0", 0)
        model = FakeModel(source)
        self.arch.split_source(model, metadata())
        self.arch.check(metadata(), {})

    def test_q4_0_embedding_is_rejected_without_an_embedding_decoder(self):
        source = tensors()
        source[0] = TensorInfo("token_embd.weight", [6656, 202048], 2, "Q4_0", 0)
        with self.assertRaises(S.ConvertError):
            self.arch.split_source(FakeModel(source))

    def test_q8_output_projection_is_supported_by_native_mmvq(self):
        source = tensors()
        source[1] = TensorInfo("output.weight", [6656, 202048], 8, "Q8_0", 1 << 20)
        model = FakeModel(source)
        self.arch.split_source(model, metadata())
        self.arch.check(metadata(), {})

    def test_quantized_suffix_is_kept_in_default_name(self):
        self.assertEqual(
            self.arch.default_name("Muse-Glimmer-1.5-30B-Q4_K_M.gguf", {}),
            "Muse Glimmer 1.5 30B Q4_K_M",
        )


if __name__ == "__main__":
    unittest.main()
