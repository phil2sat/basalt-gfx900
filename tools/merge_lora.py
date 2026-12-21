#!/usr/bin/env python3
"""tools/merge_lora.py - merge llama.cpp GGUF LoRA adapters into a base GGUF (shard 1), writing a new GGUF.

Only the tensors an adapter targets are rewritten: each is dequantized to f32, the low-rank delta
`scale * (alpha / rank) * B @ A` of every adapter that touches it is added, and the result is quantized back to the
base tensor's own type (Q8_0 for the dense weights of a Q8_0 pack).  Every other tensor - the routed experts above all,
the PLE table, the hyper-connection copies - is copied byte for byte, so the pack built from the merged file keeps its
source tensors exact.

The layout is llama.cpp's (tools/export-lora): with ne0 = the input side, a base weight is [in, out], an adapter's
`lora_a` is [in, rank] and `lora_b` is [rank, out], and the delta is `a^T * b` in the base's [in, out] shape.
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

import gguf
from gguf import GGMLQuantizationType as QT
from gguf import quants

# rows per dequantize / quantize block: a full 248320 x 2048 output.weight in f32 is 2 GB, in blocks it is not
BLOCK_ROWS = 8192
TARGET_TYPES = (QT.Q8_0, QT.Q4_0, QT.Q5_0, QT.Q6_K, QT.Q8_K, QT.BF16, QT.F16, QT.F32)


def tensor_map(reader: gguf.GGUFReader) -> dict[str, gguf.ReaderTensor]:
    return {t.name: t for t in reader.tensors}


def lora_alpha(reader: gguf.GGUFReader) -> float:
    key = "adapter.lora.alpha"
    if key not in reader.fields:
        return 1.0
    f = reader.fields[key]
    return float(f.parts[f.data[0]][0])


def load_adapter(path: str, scale: float) -> dict[str, dict]:
    """The adapter's targets: name -> {a, b, alpha, scale}, from `<name>.lora_a` / `<name>.lora_b`."""
    reader = gguf.GGUFReader(path)
    alpha = lora_alpha(reader)
    out: dict[str, dict] = {}
    for t in reader.tensors:
        if t.name.endswith(".lora_a"):
            base, side = t.name[: -len(".lora_a")], "a"
        elif t.name.endswith(".lora_b"):
            base, side = t.name[: -len(".lora_b")], "b"
        else:
            raise SystemExit(f"{path}: unexpected tensor {t.name} (neither .lora_a nor .lora_b)")
        slot = out.setdefault(base, {"alpha": alpha, "scale": scale})
        slot[side] = t
    for base, slot in out.items():
        if "a" not in slot or "b" not in slot:
            raise SystemExit(f"{path}: {base} has no lora_a/lora_b pair")
    return out


def merged_rows(base_t: gguf.ReaderTensor, adapters: list[tuple[str, dict]], rows: int, cols: int):
    """The base tensor's rows, with every adapter's delta added, in blocks (each yields (r0, f32 block))."""
    qtype = base_t.tensor_type
    # the adapters' factors, unpacked once (gguf keeps BF16/F16 tensors' `.data` as raw bytes): lora_a is (rank, in),
    # lora_b is (out, rank) in row-major order - the shape reversed, as gguf-py lays every tensor out
    factors = []
    for path, slot in adapters:
        a_dims = [int(v) for v in slot["a"].shape]   # [in, rank]
        b_dims = [int(v) for v in slot["b"].shape]   # [rank, out]
        if a_dims[0] != cols:
            raise SystemExit(f"{base_t.name}: {path}: lora_a has {a_dims[0]} columns, the base has {cols}")
        if b_dims[1] != rows:
            raise SystemExit(f"{base_t.name}: {path}: lora_b has {b_dims[1]} rows, the base has {rows}")
        if a_dims[1] != b_dims[0]:
            raise SystemExit(f"{base_t.name}: {path}: lora_a rank {a_dims[1]} != lora_b rank {b_dims[0]}")
        rank = b_dims[0]
        scale = slot["scale"] * slot["alpha"] / rank if slot["alpha"] else slot["scale"]
        a = quants.dequantize(slot["a"].data, slot["a"].tensor_type).astype(np.float32)   # (rank, in)
        b = quants.dequantize(slot["b"].data, slot["b"].tensor_type).astype(np.float32)   # (out, rank)
        factors.append((path, a, b, np.float32(scale)))
    for r0 in range(0, rows, BLOCK_ROWS):
        r1 = min(rows, r0 + BLOCK_ROWS)
        w = quants.dequantize(base_t.data[r0:r1], qtype).astype(np.float32)   # (rows, in)
        for path, a, b, scale in factors:
            w += scale * (b[r0:r1] @ a)
        yield r0, r1, w


def merge_tensor(out, base_t: gguf.ReaderTensor, adapters: list[tuple[str, dict]]) -> None:
    """Applies every adapter's delta to the base tensor and writes the requantized rows back in place."""
    qtype = base_t.tensor_type
    if qtype not in TARGET_TYPES:
        raise SystemExit(f"{base_t.name}: base type {qtype.name} cannot be rewritten")
    cols, rows = int(base_t.shape[0]), int(base_t.shape[1])   # ggml dims: ne0 = in, ne1 = out
    if base_t.data.shape[0] != rows:
        raise SystemExit(f"{base_t.name}: unexpected layout ({base_t.n_bytes} bytes, shapes {base_t.shape})")
    out.seek(base_t.data_offset)
    written = 0
    for r0, r1, w in merged_rows(base_t, adapters, rows, cols):
        bytes_out = quants.quantize(w, qtype).tobytes()
        out.write(bytes_out)
        written += len(bytes_out)
    if written != base_t.n_bytes:
        raise SystemExit(f"{base_t.name}: wrote {written} bytes, the base tensor has {base_t.n_bytes}")


def main() -> int:
    ap = argparse.ArgumentParser(description="merge GGUF LoRA adapters into a base GGUF")
    ap.add_argument("--gguf", required=True, help="base GGUF (shard 1 of the model, as the converter takes it)")
    ap.add_argument("--lora", action="append", required=True, metavar="FILE[:SCALE]",
                    help="adapter GGUF (llama.cpp format) with an optional scale (default 1.0); repeatable")
    ap.add_argument("--out", required=True, help="the merged GGUF to write (a copy of the base with the targets rewritten)")
    ap.add_argument("--dry-run", action="store_true", help="list the tensors and scales and exit")
    ap.add_argument("--no-copy", action="store_true",
                    help="--out is already a copy of the base (a rerun after a failure): verify and reuse it")
    ap.add_argument("--only", action="append", default=[], help="rewrite only these base tensors (a repair run)")
    a = ap.parse_args()

    adapters: list[tuple[str, dict]] = []
    for spec in a.lora:
        path, _, sc = spec.partition(":")
        scale = float(sc) if sc else 1.0
        adapters.append((path, load_adapter(path, scale)))

    base = gguf.GGUFReader(a.gguf)
    base_t = tensor_map(base)
    targets: dict[str, list[tuple[str, dict]]] = {}
    for path, slots in adapters:
        for name, slot in slots.items():
            if name not in base_t:
                raise SystemExit(f"{path}: {name} is not a tensor of {a.gguf}")
            targets.setdefault(name, []).append((path, slot))

    mixed = [n for n, s in targets.items() if len({slot["alpha"] for _, slot in s}) > 1]
    print(f"base: {a.gguf}")
    print(f"  {len(base.tensors)} tensors, {len(targets)} touched by {len(adapters)} adapter(s)")
    for path, slots in adapters:
        ranks = sorted({slot["b"].data.shape[1] for slot in slots.values()})
        alpha = sorted({slot["alpha"] for slot in slots.values()})
        scale = slots[next(iter(slots))]["scale"]
        print(f"  {Path(path).name}: {len(slots)} tensors, rank {ranks}, alpha {alpha}, scale {scale}")
    if mixed:
        print(f"  note: {len(mixed)} tensor(s) are touched by adapters with different alphas")
    by_type: dict[str, int] = {}
    for name in targets:
        k = base_t[name].tensor_type.name
        by_type[k] = by_type.get(k, 0) + 1
    print(f"  base types of the targets: {by_type}")
    for name in sorted(targets)[:8]:
        t = base_t[name]
        print(f"  {name}: {list(map(int, t.shape))} {t.tensor_type.name}, adapters {len(targets[name])}")
    if a.dry_run:
        return 0

    out_path = Path(a.out)
    if out_path.resolve() == Path(a.gguf).resolve():
        raise SystemExit("--out must not be the base file")
    todo = sorted(targets)
    if a.only:
        todo = [n for n in todo if n in set(a.only)]
    if a.no_copy:
        if not out_path.exists() or out_path.stat().st_size != Path(a.gguf).stat().st_size:
            raise SystemExit(f"--no-copy: {out_path} is not a copy of {a.gguf}")
        print(f"reusing {out_path}", flush=True)
    else:
        print(f"copying {a.gguf} -> {out_path} ...", flush=True)
        shutil.copyfile(a.gguf, out_path)
    with open(out_path, "r+b") as out:
        for i, name in enumerate(todo):
            t = base_t[name]
            merge_tensor(out, t, targets[name])
            if (i + 1) % 25 == 0 or i + 1 == len(todo):
                print(f"  {i + 1}/{len(todo)} {name}", flush=True)
        out.flush()
    print(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
