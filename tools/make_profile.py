#!/usr/bin/env python3
"""Write an expert profile for a pack whose architecture has no shipped one.

A profile is the placement ranking of a model's (layer, expert) pairs: the engine puts the first `--expert-cache`
pairs of the list in VRAM and the rest in RAM (docs/configuration/index.md, `expert-profile`).  The shipped ones live
in data/profiles/<arch>-<layers>x<experts>.prof and are learned from a serving run; this tool writes the flat profile
a fresh pack needs to start at all - every pair ranked, layer-major, so any `--expert-cache` takes a prefix of the
model's own order.  It is a correct profile, not a tuned one: an adaptive run replaces it.

    python3 tools/make_profile.py --layers 40 --experts 256 --out data/profiles/qwen4exp-40x256.prof
    python3 tools/make_profile.py --pack MODEL.basalt --out data/profiles/<key>.prof

Format (src/core/expert_cache.cpp, read_expert_profile / write_expert_profile), little-endian:
    u32 version, n_layers, n_expert, slots, n_ranked
    n_ranked x (u16 layer, u16 expert)     the ranked pairs, hottest first
    n_layers * n_expert x i32              rank of each (layer, expert), -1 when unranked
"""
import argparse
import struct
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--layers", type=int, help="the model's layer count")
    ap.add_argument("--experts", type=int, help="the model's experts per layer")
    ap.add_argument("--pack", help="read the counts from a .basalt pack's metadata instead")
    ap.add_argument("--out", required=True, help="the .prof to write")
    ap.add_argument("--slots", type=int, default=0,
                    help="the profile's slot count (default: every pair); --expert-cache still caps it at run time")
    a = ap.parse_args()

    layers, experts = a.layers, a.experts
    if a.pack:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from model_file import ModelFile
        import json
        kv = json.loads(ModelFile(a.pack).read("meta"))["gguf_kv"]
        arch = kv.get("general.architecture")
        layers = layers or kv.get("qwen4exp.block_count")
        experts = experts or kv.get("qwen4exp.expert_count")
        if not layers or not experts:
            print(f"{a.pack}: no {arch or 'architecture'} block_count / expert_count in its metadata", file=sys.stderr)
            return 2
    if not layers or not experts or layers <= 0 or experts <= 0:
        print("give --layers and --experts, or --pack", file=sys.stderr)
        return 2

    ranked = [(l, e) for l in range(layers) for e in range(experts)]
    slots = a.slots if a.slots > 0 else len(ranked)
    if slots > len(ranked):
        slots = len(ranked)
    ranked = ranked[:slots]

    table = [-1] * (layers * experts)
    for r, (l, e) in enumerate(ranked):
        table[l * experts + e] = r

    out = bytearray(struct.pack("<5I", 1, layers, experts, slots, len(ranked)))
    for l, e in ranked:
        out += struct.pack("<2H", l, e)
    out += struct.pack(f"<{len(table)}i", *table)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_bytes(bytes(out))
    print(f"wrote {a.out}: {layers} layers x {experts} experts, {len(ranked)} ranked pairs, {slots} slots")
    return 0


if __name__ == "__main__":
    sys.exit(main())
