"""Mistral 5 Nano (`mistral5`; GGUF architecture `nemochonk`), from a llama.cpp GGUF.

Mistral's Mistral 5 NemoChonk family: 72 sublayers (32 DeltaProduct mixers, 8 sparse-attention layers, 28 expert layers,
4 dense MLPs), three residual streams, 512 routed experts a layer (top 10) working in a latent of 768 values with a
squared ReLU (cap 16) — **no gate** — beside one shared expert, 1M context, and an MTP drafter block.

Every tensor keeps the GGUF's type: the float tensors (norms, the residual-stream read/write/mix weights, the router,
`ssm_conv1d`/`ssm_a`/`ssm_dt.bias`, the indexer's norms) go to `dense`, the quantized projections and the embedding/head
are served from `gguf` as they are, and the routed experts (`blk.N.ffn_{up,down}_exps.weight`, no gate: the layout's
`gu_type` column is the up rows' type) go to `experts` + `experts.layout`.  The vision tower comes as `--mmproj` (the
Pixtral projector GGUF, written as `vision/mmproj`); the drafter comes as a separate GGUF whose next-n block is the
model's own last block (`blk.40.nextn.*`).
"""
from __future__ import annotations

import re
from pathlib import Path

from . import Arch, gguf_stem, register

LICENSE_TEXT = (Path(__file__).resolve().parent.parent / "mistral5-license.txt").read_text(encoding="utf-8")
# llama.cpp's models/templates/mistralai-NemoChonk.jinja (the model's own template: [SYSTEM_PROMPT], [INST],
# [MODEL_SETTINGS]{"reasoning_effort": low|high|max}, [THINK], [TOOL_CALLS] + [ARGS], [IMG]): the GGUF carries none
TEMPLATE_FILE = Path(__file__).resolve().parent.parent / "mistral5-chat-template.jinja"
P = "nemochonk."


class Mistral5(Arch):
    name = "mistral5"
    gguf_architecture = "nemochonk"
    # a routed expert is [up rows | down rows]: the squared ReLU has no gate
    expert_roles = ("up", "down")
    side_sections = False          # no hc8 (no hyper-connection matrices), no next-n block in this GGUF
    mmproj_only = True             # `--mmproj` adds llama.cpp's pixtral projector GGUF as vision/mmproj
    projector_type = "pixtral"
    # Mistral's recommended sampling (README): temperature 1.0, top_p 1.0, min_p 0.005
    sampling_kv = {"general.sampling.temp": 1.0, "general.sampling.top_p": 1.0,
                   "general.sampling.min_p": 0.005, "general.sampling.top_k": 0}

    def chat_template(self, kv):
        return TEMPLATE_FILE.read_text(encoding="utf-8")

    def license(self, kv):
        lic = {"name": "Mistral 5 Ecosystem Open-Weight License", "text": LICENSE_TEXT}
        if kv.get("general.quantized_by"):
            lic["quantized_by"] = kv["general.quantized_by"]
        return lic

    def default_name(self, first_gguf, kv, sections_from=False):
        m = re.search(r"-(IQ\d+_\w+|Q\d_K_\w+|Q\d_\d)$", gguf_stem(first_gguf))
        return f"Mistral 5 Nano {m.group(1)}" if m else "Mistral 5 Nano"

    def check(self, kv, own):
        from model_sections import ConvertError
        if kv.get(P + "moe_latent_size") != 768:
            raise ConvertError(f"the GGUF's MoE latent is {kv.get(P + 'moe_latent_size')}, mistral5 reads 768")
        if int(kv.get(P + "expert_shared_count", 0) or 0) != 1:
            raise ConvertError("mistral5 has one shared expert a layer; the GGUF's expert_shared_count is "
                               f"{kv.get(P + 'expert_shared_count')}")
        if int(kv.get(P + "expert_used_count", 0) or 0) != 10:
            raise ConvertError(f"mistral5 routes to 10 of its experts; the GGUF says {kv.get(P + 'expert_used_count')}")
        if int(kv.get(P + "embedding_length", 0) or 0) != 3072:
            raise ConvertError(f"mistral5 is 3072 wide; the GGUF's embedding_length is {kv.get(P + 'embedding_length')}")
        if int(kv.get(P + "expert_count", 0) or 0) != 512:
            raise ConvertError(f"mistral5 has 512 experts a layer; the GGUF says {kv.get(P + 'expert_count')}")

    def meta_extra(self, kv, tensors, own):
        return {
            "arch": self.name,
            "geometry": {k[len(P):]: v for k, v in kv.items() if k.startswith(P)},
            "vision": None,
        }

    def pack_kv(self, kv):
        """The pack's metadata keys are the model's own name, not llama.cpp's: `nemochonk.*` -> `mistral5.*`, and
        `general.architecture` is `mistral5` (the source GGUF keeps llama.cpp's architecture name)."""
        out = {}
        for k, v in kv.items():
            if k.startswith(P):
                out[self.name + "." + k[len(P):]] = v
            elif k == "general.architecture" and v == self.gguf_architecture:
                out[k] = self.name
            else:
                out[k] = v
        return out


register(Mistral5(), "nemochonk", "mistral5")
