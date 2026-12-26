"""Muse Glimmer's conversion rules (tools/convert/arch/museglimmer.py) from a llama.cpp GGUF: what the architecture
selection answers, which metadata it accepts and refuses, and what it writes into the pack's meta."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import arch as A  # noqa: E402
from model_sections import ConvertError  # noqa: E402


def metadata():
    return {
        "general.architecture": "muse-glimmer",
        "general.name": "Amuse-Glummer-30B-v1h",
        "muse-glimmer.block_count": 52,
        "muse-glimmer.embedding_length": 6656,
        "muse-glimmer.feed_forward_length": 19968,
        "muse-glimmer.attention.head_count": 32,
        "muse-glimmer.attention.head_count_kv": 2,
        "muse-glimmer.attention.key_length": 128,
        "muse-glimmer.attention.value_length": 128,
        "muse-glimmer.attention.sliding_window": 2048,
        "muse-glimmer.attention.sliding_window_pattern": [i % 4 != 3 for i in range(52)],
        "muse-glimmer.rope.freq_base": 500000.0,
        "muse-glimmer.logit_scale": 0.1961161345243454,
        "muse-glimmer.final_logit_softcapping": 20.0,
        "muse-glimmer.context_length": 1048576,
        "tokenizer.ggml.tokens": ["x"] * 202048,
    }


class MuseGlimmerArchTest(unittest.TestCase):
    def setUp(self):
        self.arch = A.for_architecture("muse-glimmer")

    def test_architecture_is_registered_under_both_names(self):
        self.assertEqual(self.arch.name, "museglimmer")
        self.assertIs(A.for_architecture("museglimmer"), self.arch)

    def test_tensors_keep_the_gguf_type(self):
        # every tensor keeps its GGUF bytes: nothing is dequantized or requantized
        for name in ("token_embd.weight", "output.weight", "blk.7.attn_q.weight", "blk.0.ffn_down.weight"):
            self.assertTrue(self.arch.native(name, "Q3_K"))
            self.assertIsNone(self.arch.form_of(name))

    def test_no_side_sections(self):
        # no hyper-connection copies, no next-n block, no vision tower yet
        self.assertFalse(self.arch.side_sections)
        self.assertFalse(self.arch.mmproj_only)

    def test_geometry_and_a_large_vocabulary_are_accepted(self):
        self.arch.check(metadata(), {})

    def test_wrong_geometry_is_refused(self):
        for key, value in (("muse-glimmer.block_count", 40),
                           ("muse-glimmer.embedding_length", 4096),
                           ("muse-glimmer.feed_forward_length", 11008),
                           ("muse-glimmer.attention.head_count", 40),
                           ("muse-glimmer.attention.head_count_kv", 8),
                           ("muse-glimmer.attention.key_length", 64),
                           ("muse-glimmer.attention.sliding_window", 4096)):
            kv = metadata()
            kv[key] = value
            with self.subTest(key=key), self.assertRaises(ConvertError):
                self.arch.check(kv, {})

    def test_routed_experts_are_refused(self):
        kv = metadata()
        kv["muse-glimmer.expert_count"] = 256
        with self.assertRaises(ConvertError):
            self.arch.check(kv, {})

    def test_sliding_pattern_must_be_global_every_fourth_layer(self):
        kv = metadata()
        kv["muse-glimmer.attention.sliding_window_pattern"] = [True] * 52
        with self.assertRaises(ConvertError):
            self.arch.check(kv, {})
        kv["muse-glimmer.attention.sliding_window_pattern"] = [True] * 40
        with self.assertRaises(ConvertError):
            self.arch.check(kv, {})

    def test_vocabulary_size_is_checked(self):
        kv = metadata()
        kv["tokenizer.ggml.tokens"] = ["x"] * 128256
        with self.assertRaises(ConvertError):
            self.arch.check(kv, {})

    def test_the_pack_kv_renames_the_gguf_arch_to_the_engine_id(self):
        kv = metadata()
        pack = self.arch.pack_kv(kv)
        self.assertEqual(pack["general.architecture"], "museglimmer")
        self.assertIn("museglimmer.block_count", pack)
        self.assertFalse(any(k.startswith("muse-glimmer.") for k in pack))
        # every key but the arch and its own prefix comes through unchanged
        self.assertEqual(pack["tokenizer.ggml.tokens"], kv["tokenizer.ggml.tokens"])

    def test_meta_extra_carries_the_arch_geometry_and_license(self):
        extra = self.arch.meta_extra(self.arch.pack_kv(metadata()), {}, {})
        self.assertEqual(extra["arch"], "museglimmer")
        self.assertEqual(extra["geometry"]["block_count"], 52)
        self.assertEqual(extra["geometry"]["attention.sliding_window"], 2048)
        self.assertIsNone(extra["vision"])
        lic = self.arch.license(metadata())
        self.assertEqual(lic["name"], "Apache License 2.0")
        self.assertIn("Apache License", lic["text"])

    def test_default_name_carries_the_quant_of_the_file_name(self):
        self.assertEqual(self.arch.default_name(Path("Amuse-Glummer-30B-v1h-Q3_K_M.gguf"), metadata()),
                         "Amuse-Glummer-30B-v1h Q3_K_M")
        self.assertEqual(self.arch.default_name(Path("model.gguf"), metadata()), "Amuse-Glummer-30B-v1h")

    def test_the_pack_meta_is_json_serializable(self):
        kv = metadata()
        extra = self.arch.meta_extra(self.arch.pack_kv(kv), {}, {})
        json.dumps(extra)   # the geometry holds only JSON values (no tensor objects)


if __name__ == "__main__":
    unittest.main()
