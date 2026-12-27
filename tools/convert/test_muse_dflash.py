
"""Muse Glimmer DFlash-2 GGUF validation tests."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_sections import ConvertError  # noqa: E402
from muse_dflash import validate_dflash_metadata  # noqa: E402


WIDTH = 6656
FF = 19968
VOCAB = 202048
LAYERS = 5
RANK = 256
TOP_K = 16
CONV_KERNEL = 2
CONV_GROUP = 16
Q_WIDTH = 32 * 128
KV_WIDTH = 8 * 128


def make_fixture():
    metadata = {
        "general.architecture": "dflash",
        "dflash.embedding_length": WIDTH,
        "dflash.block_count": LAYERS,
        "dflash.block_size": 16,
        "dflash.conv_kernel_size": CONV_KERNEL,
        "dflash.conv_group_size": CONV_GROUP,
        "dflash.selector_rank": RANK,
        "dflash.selector_top_k": TOP_K,
        "dflash.attention.head_count": 32,
        "dflash.attention.head_count_kv": 8,
        "dflash.attention.key_length": 128,
        "dflash.feed_forward_length": FF,
        "dflash.target_layers": [2, 14, 26, 38, 50],
        "tokenizer.ggml.tokens": [f"token-{i}" for i in range(VOCAB)],
        "tokenizer.ggml.mask_token_id": 201818,
    }
    target = {
        "general.architecture": "museglimmer",
        "museglimmer.embedding_length": WIDTH,
        "museglimmer.block_count": 52,
        "tokenizer.ggml.tokens": metadata["tokenizer.ggml.tokens"],
    }
    tensors = []

    def add(name, shape, type_name="Q4_K"):
        tensors.append(SimpleNamespace(name=name, shape=list(shape), type_name=type_name))

    add("fc.weight", (WIDTH * LAYERS, WIDTH))
    add("enc.output_norm.weight", (WIDTH,), "F32")
    add("output_norm.weight", (WIDTH,), "F32")
    add("selector_predecessor.weight", (RANK, VOCAB), "BF16")
    add("selector_successor.weight", (RANK, VOCAB), "BF16")
    add("selector_hidden.weight", (WIDTH, RANK), "BF16")
    for layer in range(LAYERS):
        p = f"blk.{layer}."
        add(p + "attn_norm.weight", (WIDTH,), "F32")
        add(p + "ffn_norm.weight", (WIDTH,), "F32")
        add(p + "attn_q.weight", (WIDTH, Q_WIDTH))
        add(p + "attn_k.weight", (WIDTH, KV_WIDTH))
        add(p + "attn_v.weight", (WIDTH, KV_WIDTH))
        add(p + "attn_output.weight", (Q_WIDTH, WIDTH))
        add(p + "ffn_gate.weight", (WIDTH, FF))
        add(p + "ffn_up.weight", (WIDTH, FF))
        add(p + "ffn_down.weight", (FF, WIDTH))
        add(p + "attn_conv_base", (WIDTH, CONV_KERNEL, 2), "F32")
        add(p + "ffn_conv_base", (WIDTH, CONV_KERNEL, 2), "F32")
        add(p + "attn_conv_proj.weight", (WIDTH, 2 * CONV_KERNEL * (WIDTH // CONV_GROUP)), "BF16")
        add(p + "ffn_conv_proj.weight", (WIDTH, 2 * CONV_KERNEL * (WIDTH // CONV_GROUP)), "BF16")
    return metadata, tensors, target


class MuseDflashValidationTest(unittest.TestCase):
    def test_accepts_a_muse_glimmer_dflash2_assistant(self):
        metadata, tensors, target = make_fixture()
        result = validate_dflash_metadata(metadata, tensors, target)
        self.assertEqual(result["section"], "dflash/gguf")
        self.assertEqual(result["block_size"], 16)
        self.assertEqual(result["target_layers"], [2, 14, 26, 38, 50])
        self.assertEqual(result["layers"], 5)

    def test_refuses_a_non_dflash_architecture(self):
        metadata, tensors, target = make_fixture()
        metadata["general.architecture"] = "museglimmer"
        with self.assertRaises(ConvertError):
            validate_dflash_metadata(metadata, tensors, target)

    def test_refuses_a_target_vocab_mismatch(self):
        metadata, tensors, target = make_fixture()
        metadata["tokenizer.ggml.tokens"] = ["different"]
        with self.assertRaises(ConvertError):
            validate_dflash_metadata(metadata, tensors, target)

    def test_refuses_an_invalid_target_tap(self):
        metadata, tensors, target = make_fixture()
        metadata["dflash.target_layers"] = [2, 14, 26, 38, 53]
        with self.assertRaises(ConvertError):
            validate_dflash_metadata(metadata, tensors, target)

    def test_refuses_wrong_selector_tensor_type(self):
        metadata, tensors, target = make_fixture()
        tensors[3].type_name = "Q4_K"
        with self.assertRaises(ConvertError):
            validate_dflash_metadata(metadata, tensors, target)

    def test_refuses_wrong_drafter_width(self):
        metadata, tensors, target = make_fixture()
        metadata["dflash.embedding_length"] = 4096
        with self.assertRaises(ConvertError):
            validate_dflash_metadata(metadata, tensors, target)


if __name__ == "__main__":
    unittest.main()
