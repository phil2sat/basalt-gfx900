"""Muse Glimmer 1.5 30B (`museglimmer`; GGUF architecture `muse-glimmer`), from a llama.cpp GGUF.

Meta's dense 30B: 52 layers, 6656 wide, 32 query heads and 2 key/value heads of 128, a 2048-token sliding window on
every layer but each fourth (3, 7, ..., 51), which attends every position with no rotary positions; SwiGLU MLP 19968
wide; weightless RMS norm on the embedding rows, centered (`1 + w`) norms around attention and MLP (the post norms with
eps 1e-8), a weightless RMS norm on q and k with the query scale folded into the stored `attn_q_norm` weight, a sigmoid
gate on the attention output, and a softcapped head (`20 tanh(logit_scale * x / 20)`).

Every tensor keeps the GGUF's type: the float tensors (the norms) go to `dense`, every quantized projection and the
embedding and the head are served from `gguf` as they are.  There are no routed experts.
"""
from __future__ import annotations

import re
from pathlib import Path

from . import Arch, gguf_stem, register

APACHE_TEXT = (Path(__file__).resolve().parent.parent / "qwen4-apache-2.0.txt").read_text(encoding="utf-8")
P = "muse-glimmer."
Q = "museglimmer."   # the engine id (upstream basalt's ARCH): what the pack's metadata and keys carry

LAYERS = 52
EMBD = 6656
FF = 19968
HEADS = 32
KV_HEADS = 2
HEAD_DIM = 128
VOCAB = 202048
WINDOW = 2048
GLOBAL_EVERY = 4          # layers 3, 7, ..., 51 are global (no rope)


class MuseGlimmer(Arch):
    name = "museglimmer"
    gguf_architecture = "muse-glimmer"
    side_sections = False          # no hc8 (no hyper-connection matrices), no next-n block
    mmproj_only = False
    # the mmproj GGUF's own `clip.vision.projector_type` (llama.cpp's PROJECTOR_TYPE_MUSE_GLIMMER_1_5)
    projector_type = "muse-glimmer-1.5"
    # the vision encoder reads the projector's matrices as BF16/F32, llama.cpp writes them as F16 (as qwen4exp's)
    vision_projector_types = True

    def license(self, kv):
        lic = {"name": "Apache License 2.0", "text": APACHE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        m = re.search(r"-(Q\d_K_\w+|Q\d_\d|IQ\d_\w+)$", gguf_stem(first_gguf))
        base = str(kv.get("general.name") or "Muse Glimmer 1.5 30B")
        return f"{base} {m.group(1)}" if m else base

    def check(self, kv, own):
        from model_sections import ConvertError
        want = {P + "block_count": LAYERS, P + "embedding_length": EMBD, P + "feed_forward_length": FF,
                P + "attention.head_count": HEADS, P + "attention.head_count_kv": KV_HEADS,
                P + "attention.key_length": HEAD_DIM, P + "attention.value_length": HEAD_DIM,
                P + "attention.sliding_window": WINDOW}
        for key, value in want.items():
            got = int(kv.get(key, 0) or 0)
            if got != value:
                raise ConvertError(f"museglimmer requires {key} {value}; the GGUF says {got}")
        if int(kv.get(P + "expert_count", 0) or 0) != 0:
            raise ConvertError("museglimmer is dense; the GGUF carries routed experts")
        pattern = kv.get(P + "attention.sliding_window_pattern")
        if not isinstance(pattern, list) or len(pattern) != LAYERS:
            raise ConvertError(f"{P}attention.sliding_window_pattern must have {LAYERS} entries")
        for i, sliding in enumerate(pattern):
            if bool(sliding) != (i % GLOBAL_EVERY != GLOBAL_EVERY - 1):
                raise ConvertError(f"{P}attention.sliding_window_pattern: layer {i} is {'sliding' if sliding else 'global'}"
                                   f", this engine runs global layers every {GLOBAL_EVERY}th only")
        vocab = len(kv.get("tokenizer.ggml.tokens") or [])
        if vocab != VOCAB:
            raise ConvertError(f"museglimmer has a vocabulary of {VOCAB}; the GGUF's is {vocab}")

    def pack_kv(self, kv):
        # upstream basalt's pack id is `museglimmer` and its metadata keys are `museglimmer.*`; llama.cpp's GGUF names
        # the architecture `muse-glimmer`.  The pack is rewritten to the engine's id, so `general.architecture`, the
        # metadata prefix, `meta.arch` and the adapter's `arch()` all say `museglimmer`.
        out = {"general.architecture": self.name} if "general.architecture" in kv else {}
        for k, v in kv.items():
            if k.startswith(P):
                out[Q + k[len(P):]] = v
            elif k != "general.architecture":
                out[k] = v
        return out

    def meta_extra(self, kv, tensors, own):
        geo = {k[len(Q):]: v for k, v in kv.items() if k.startswith(Q)}
        return {
            "arch": self.name,
            "geometry": geo,
            "vision": None,
        }


register(MuseGlimmer(), "muse-glimmer", "museglimmer")
