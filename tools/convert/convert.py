"""Build a .basalt model pack from supported AMD GFX900 model GGUF shards.

Supported source architectures:
- Qwen4Exp (Qwen4 / Flash-Next)
- Mistral 5 Nano (NemoChonk)
- Muse Glimmer 1.5

Examples:
    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt
    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --out MODEL.basalt --no-vision
    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --sections-from BASE.basalt --out MODEL.basalt
    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --ple PLE.gguf --out MODEL.basalt
    python3 tools/convert/convert.py --verify PACK.basalt --gguf MODEL-00001-of-0000N.gguf

Inputs:
- --gguf: model GGUF (first shard; sibling shards are discovered automatically).
- --mmproj: optional projector GGUF for models with a vision projector.
- --ple: standalone Qwen4Exp per-layer embedding GGUF.
- --sections-from: reuse compatible drafter and vision sections from an existing .basalt pack.
- --dflash: Muse Glimmer DFlash-2 assistant GGUF.
- --mtp-source / --mtp-dense / --draft-vocab: optional Qwen4Exp MTP data.
- --verify: verify section hashes and source tensor bytes without writing a pack.

The converter emits only .basalt packs. It does not import safetensors checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # for model_file, gguf_reader, tokenizer
import arch as A  # noqa: E402
import hc8 as H  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile, ModelWriter, Stream  # noqa: E402

FINGERPRINT_BYTES = 64 << 20

QWEN = A.for_architecture("qwen4exp")


def model_license(kv: dict) -> dict:
    """Flash-Next's license, with its full text (the license requires it in every copy)."""
    return QWEN.license(kv)


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


# ------------------------------------------------------------------ helpers
def fingerprint(path: Path) -> str:
    """sha256 over the first and last 64 MiB and the size: fast, and enough to tell two files apart."""
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
        f.seek(max(0, size - FINGERPRINT_BYTES))
        h.update(f.read(FINGERPRINT_BYTES))
    h.update(struct.pack("<Q", size))
    return h.hexdigest()


def source_record(path: Path) -> dict:
    return {"path": path.name, "size": path.stat().st_size, "fingerprint_sha256_first_last_64mib_and_size": fingerprint(path)}


def json_safe(v):
    """GGUF metadata as JSON: non-finite floats become strings, which JSON cannot carry."""
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    if isinstance(v, list):
        return [json_safe(x) for x in v]
    return v


def load_vision_helper():
    import pack_vision
    return pack_vision.vision_sections


def export_tokenizer(first_gguf: Path, out_dir: Path, md: dict | None = None) -> list[Path]:
    """The tokenizer files (tools/tokenizer.py) of the model's first shard, written under `out_dir`/tokenizer.  `md`:
    metadata to read instead of the shard's own (the source's with a chat template its architecture supplied)."""
    import tokenizer
    if md is None:
        tokenizer.extract(first_gguf, out_dir)
    else:
        tokenizer.extract_metadata(md, out_dir)
    return sorted(p for p in (out_dir / "tokenizer").iterdir() if p.is_file())


def source_architecture(first_gguf: Path) -> str | None:
    """`general.architecture` from the first shard's header."""
    from gguf_reader import GGUFFile
    return GGUFFile(first_gguf).metadata.get("general.architecture")


def source_tensors(model: S.SourceModel, own_sections=()):
    """(kv, [(name, shard path, absolute offset, size, TensorInfo)]) over every shard and external input (--ple),
    expert tensors and the tensors that get a section of their own (`own_sections`) excluded."""
    kv, tensors = {}, []
    for p, g in zip(model.paths, model.files):
        for k, v in g.metadata.items():
            kv.setdefault(k, json_safe(v))
    for name, (g, t, p) in model.where.items():
        if S.is_expert(name) or name in own_sections:
            continue
        a, n = g.data_start + t.offset, t.expected_bytes()
        tensors.append((name, p, a, n, t))
    order = {p: i for i, p in enumerate(model.shard_paths)}
    tensors.sort(key=lambda x: (order[x[1]], x[2]))      # sequential reads per shard
    return kv, tensors


# ------------------------------------------------------------------ the conversion
class DryWriter:
    """ModelWriter's interface without writing: sections get the offsets and sizes a real build would give them."""

    def __init__(self):
        self.pos = 64 << 10
        self.entries: list[tuple[str, int, int, bytes]] = []

    def _start(self, name):
        if any(e[0] == name for e in self.entries):
            raise ValueError(f"duplicate section: {name}")
        self.pos = (self.pos + SECTION_ALIGN - 1) // SECTION_ALIGN * SECTION_ALIGN
        return self.pos

    def add_size(self, name, size):
        off = self._start(name)
        self.pos = off + size
        self.entries.append((name, off, size, b""))
        return size

    def add_bytes(self, name, data):
        self.add_size(name, len(data))

    def add_file(self, name, src, offset=0, size=None):
        self.add_size(name, os.path.getsize(src) - offset if size is None else size)

    def add_chunks(self, name, chunks):
        return self.add_size(name, sum(len(b) for b in chunks))

    def add_parts(self, name, parts, align=TENSOR_ALIGN):
        pos, offsets = 0, []
        for part in parts:
            pos += (-pos) % align
            offsets.append(pos)
            pos += len(part) if isinstance(part, (bytes, bytearray)) else part.size if isinstance(part, Stream) else part[2]
        self.add_size(name, pos)
        return offsets

    def close(self):
        pass


class Job:
    def __init__(self, writer: ModelWriter):
        self.w = writer
        self.rows: list[tuple[str, int]] = []
        self.t0 = time.time()
        self.dry = isinstance(writer, DryWriter)
        self.index: dict[str, bytes] = {}        # a dry run's dense indexes: the hc8 section's size comes from them

    def _report(self, name, nbytes, secs):
        mbs = nbytes / (1 << 20) / secs if secs > 0 else float("inf")
        print(f"  {name:<44} {nbytes / (1 << 30):9.3f} GiB {mbs:9.0f} MB/s", flush=True)
        self.rows.append((name, nbytes))

    def bytes(self, name, data: bytes):
        t = time.time()
        self.w.add_bytes(name, data)
        if self.dry and name in ("dense.index", "mtp/dense.index"):
            self.index[name] = data
        self._report(name, len(data), time.time() - t)

    def file(self, name, src, offset=0, size=None):
        t = time.time()
        self.w.add_file(name, str(src), offset, size)
        if self.dry and name in ("dense.index", "mtp/dense.index"):
            with open(src, "rb") as f:
                f.seek(offset)
                self.index[name] = f.read() if size is None else f.read(size)
        self._report(name, self.w.entries[-1][2], time.time() - t)

    def chunks(self, name, chunks, size=None):
        t = time.time()
        n = self.w.add_size(name, size) if size is not None and self.dry else self.w.add_chunks(name, chunks)
        self._report(name, n, time.time() - t)

    def hc8(self, q8=None):
        """The `hc8` section, from the `dense` and `mtp/dense` sections already written.  `q8`: name ->
        (type_name, offset in the `gguf` section) of the tensors the pack keeps verbatim, so a hyper-connection matrix
        the source quantized to Q8_0 is repacked from its own blocks (exact) and not from the pool's values."""
        t = time.time()
        if self.dry:
            try:
                n = self.w.add_size("hc8", H.size(self.index["dense.index"], self.index.get("mtp/dense.index")))
            except H.Hc8Error as e:
                raise S.ConvertError(f"hc8: {e}")
            self._report("hc8", n, time.time() - t)
            return
        self.w.f.flush()
        at = {e[0]: (e[1], e[2]) for e in self.w.entries}
        with open(self.w.path, "rb") as f:
            def read(name, off, size):
                f.seek(at[name][0] + off)
                return f.read(size)
            whole = lambda n: read(n, 0, at[n][1]) if n in at else None
            try:
                data = H.section(read, whole("dense.index"), whole("mtp/dense.index"), q8)
            except H.Hc8Error as e:
                raise S.ConvertError(f"hc8: {e}")
        self.w.add_bytes("hc8", data)
        self._report("hc8", len(data), time.time() - t)


def source_paths(given, external_ple: bool = False) -> list[Path]:
    paths = [Path(p) for p in given]
    for p in paths:
        if not p.is_file():
            die(f"missing input: {p}")
    # An external PLE GGUF replaces the missing second model shard; it is not a model-weight shard.
    return paths if external_ple or len(paths) != 1 else S.expand_shards(paths[0])


def convert(a) -> None:
    out = Path(a.out)
    partial = Path(str(out) + ".partial")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = None
    dry = getattr(a, "dry_run", False)
    try:
        paths = source_paths(a.gguf, external_ple=bool(getattr(a, "ple", None)))
    except S.ConvertError as e:
        die(str(e))
    arch = A.for_architecture(source_architecture(paths[0]))
    if not arch.side_sections:
        # a pack without the hc8/next-n side sections carries no MTP drafter and no draft vocabulary.  Vision is NOT tied
        # to that: a model whose arch names a projector (`projector_type`) packs its mmproj in `vision/` like any other.
        given = [o for o, v in (("--mmproj", a.mmproj and not arch.mmproj_only and not arch.projector_type),
                                ("--mtp-source", a.mtp_source), ("--mtp-dense", a.mtp_dense),
                                ("--draft-vocab", a.draft_vocab))
                 if v]
        if given:
            die(f"{arch.name} packs have no MTP drafter or hc8 sections; drop {', '.join(given)}")
    dflash = Path(a.dflash) if getattr(a, "dflash", None) else None
    if dflash is not None:
        if arch.name != "museglimmer":
            die("--dflash is only supported when the target GGUF architecture is museglimmer")
        if not dflash.is_file():
            die(f"missing input: {dflash}")
    # a pack carries the vision projector when the model has one: an arch with the hc8/next-n side sections always
    # packs it (`--no-vision` leaves it out), and so does any arch whose `projector_type` names one when `--mmproj` is
    # given (Muse Glimmer: no hc8 section, but its mmproj goes into `vision/` like qwen4exp's)
    vision = (arch.side_sections or (a.mmproj is not None and bool(arch.projector_type))) and not a.no_vision
    if arch.mmproj_only and a.mmproj and not a.no_vision:
        vision = True
    if vision and a.mmproj is not None and arch.projector_type:
        with open(a.mmproj, "rb") as f:
            head = f.read(1 << 20)
        if head[:4] != b"GGUF" or arch.projector_type.encode() not in head:
            die(f"{a.mmproj} is not a {arch.projector_type} projector GGUF")
    if a.sections_from:
        base = ModelFile(a.sections_from) if Path(a.sections_from).is_file() else die(f"missing input: {a.sections_from}")
        if a.mtp_source or a.mtp_dense or a.draft_vocab or a.mmproj or a.no_vision or dflash:
            die("--sections-from supplies the drafter and vision sections; do not combine it with "
                "--mtp-source, --mtp-dense, --draft-vocab, --mmproj, --dflash or --no-vision")
        base_meta = json.loads(base.read("meta"))
    mmproj = Path(a.mmproj) if a.mmproj else None
    side = [Path(x) for x in (a.draft_vocab, a.mtp_dense) if x]
    if vision and base is None:
        side.append(mmproj if mmproj else Path("<--mmproj>"))
    for p in side:
        if not p.is_file():
            die(f"missing input: {p}")
    if a.draft_vocab and not a.mtp_source:
        die("--draft-vocab needs --mtp-source")
    if a.mtp_dense and not a.mtp_source:
        die("--mtp-dense needs --mtp-source")

    err = None
    try:
        print("reading the source GGUFs ...", flush=True)
        described = set(arch.own_sections) if base is not None else set()
        if getattr(a, "ple", None):
            described.add("per_layer_token_embd.weight")
        def source_tensor_size(name, tensor):
            if getattr(a, "ple", None) and name == "per_layer_token_embd.weight":
                return tensor.expected_bytes()
            return arch.own_section_bytes(name, tensor)

        model = S.SourceModel(paths, frozenset(described),
                              size_of=source_tensor_size,
                              ple_path=getattr(a, "ple", None))
        arch.split_source(model, {k: v for g in model.files for k, v in g.metadata.items()})
        kv, tensors = source_tensors(model, arch.own_sections)
        # a source GGUF without `tokenizer.chat_template` (llama.cpp's models ship none for some architectures): the
        # architecture supplies the model's own template, written into the pack's tokenizer/ and meta.gguf_kv
        arch_template = None
        if not kv.get("tokenizer.chat_template"):
            arch_template = arch.chat_template(kv)
            if arch_template:
                kv["tokenizer.chat_template"] = arch_template
        if getattr(a, "ple", None):
            tensor = model.where.get("per_layer_token_embd.weight")
            if tensor is None:
                raise S.ConvertError("--ple did not provide per_layer_token_embd.weight")
            ple_info = tensor[1]
            hidden = int(kv.get("qwen4exp.embedding_length", 0))
            expected_dim = int(kv.get("qwen4exp.embedding_length_per_layer_input", hidden // 16))
            if hidden <= 0 or int(ple_info.shape[0]) != expected_dim:
                raise S.ConvertError(
                    f"--ple row width is {int(ple_info.shape[0])}, but the model metadata requires {expected_dim}"
                )
            if ple_info.type_name not in {"BF16", "F16", "F32", "IQ4_NL"}:
                raise S.ConvertError(
                    f"--ple type {ple_info.type_name} is not supported by the SSD PLE reader (use BF16, F16, F32 or IQ4_NL)"
                )
        own = {n: model.where[n][1] for n in arch.own_sections if n in model.where}
        if not arch.side_sections:
            arch.check(kv, own)   # on the SOURCE's metadata (the arch's own `<gguf>.*` names)
        dflash_info = None
        if dflash is not None:
            from muse_dflash import inspect_dflash
            dflash_info = inspect_dflash(dflash, kv)
        for k, v in arch.sampling_kv.items():
            kv.setdefault(k, v)
        roles = tuple(getattr(arch, "expert_roles", S.ROLES))
        mtp_ids = arch.mtp_layers(kv)
        in_mtp = lambda n: (m := re.match(r"blk\.(\d+)\.", n)) is not None and int(m.group(1)) in mtp_ids
        mtp_gguf = None
        mtp_native = None
        if mtp_ids:
            # the drafter's layers come from the GGUF itself: its own dense pool and experts, the main sections without them
            tensors = [x for x in tensors if not in_mtp(x[0])]
            dense = S.Dense(model, a.compat_bf16, arch, only=lambda n: not in_mtp(n))
            experts = S.Experts(model, [l for l in range(min(mtp_ids)) if f"blk.{l}.ffn_gate_exps.weight" in model.where], roles)
            build = getattr(arch, "mtp_from_gguf", None)
            mtp_native = build(model, kv, mtp_ids) if build is not None else None
            if mtp_native is None:
                mtp_gguf = (S.Dense(model, a.compat_bf16, arch, only=in_mtp), S.Experts(model, mtp_ids, roles))
        else:
            dense = S.Dense(model, a.compat_bf16, arch)
            # a dense model (no routed experts, qwen4exp's n_expert 0) has no experts section
            experts = S.Experts(model, None, roles) if any(n.endswith("_exps.weight") for n in model.where) else None
        mtp = S.Mtp(a.mtp_source, a.mtp_dense) if a.mtp_source else None
        n_vocab = len(kv.get("tokenizer.ggml.tokens") or []) or None
        draft_vocab = S.draft_vocab_bytes(a.draft_vocab, n_vocab) if a.draft_vocab else None
        if base is not None:
            if base_meta.get("gguf_kv", {}).get("tokenizer.ggml.tokens") != kv.get("tokenizer.ggml.tokens"):
                die(f"{a.sections_from}s vocabulary differs from the GGUFs; its drafter and vision sections would not fit")
    except S.ConvertError as e:
        err = str(e)
    if err is not None:
        # Drop every view of the source files so they are unmapped (and deletable) before the process exits.
        model = dense = experts = mtp = None
        gc.collect()
        die(err)

    vision_extra = []
    if vision and base is None and not arch.mmproj_only:
        fn = load_vision_helper()
        if fn is None:
            print("note: pack_vision.py (vision_sections) not found; only vision/mmproj is written")
        else:
            vision_extra = list(fn(str(mmproj), [str(p) for p in model.paths]))

    if out.parent and not out.parent.exists():
        die(f"{out.parent} does not exist")
    if partial.exists():
        partial.unlink()
    w = DryWriter() if dry else ModelWriter(str(partial))
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            print("planning sections:" if dry else "writing sections:", flush=True)
            tok_files = (export_tokenizer(model.paths[0], Path(tmp), kv) if arch_template
                         else export_tokenizer(model.paths[0], Path(tmp)))
            for p in tok_files:
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("dense", dense.chunks())
            job.bytes("dense.index", dense.index_text())
            if experts is not None:
                job.chunks("experts", experts.chunks(), experts.total)
                job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            offs = w.add_parts("gguf", [(src, off, size) for _, src, off, size, _ in tensors], TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tensor_offsets = dict(zip((x[0] for x in tensors), offs))
            own_entries = {}
            copied = []
            for name, section in arch.own_sections.items():
                t = own[name]
                if name in model.short:   # its shard stops after the header: the same tensor's section in the base
                    size = arch.own_section_bytes(name, t)
                    bt = base_meta.get("tensors", {}).get(name, {})
                    if (bt.get("section"), bt.get("type_id"), bt.get("shape"), bt.get("bytes")) != \
                            (section, t.type_id, [int(d) for d in t.shape], size) or section not in base.sections:
                        die(f"{name}: its shard holds only the header, and {a.sections_from} has no section of that tensor")
                    off, _ = base.section(section)
                    job.file(section, a.sections_from, off, size)
                    if not dry and w.entries[-1][3] != base.sections[section][2]:
                        die(f"section {section}: the copy's SHA-256 differs from {a.sections_from}'s")
                    copied.append(section)
                else:
                    src, off, _ = model.abs_range(name)
                    size = arch.own_section_bytes(name, t)
                    # Bound the copy by the nearest tensor that starts after it in the shard (the directory lists
                    # tensors in name order, not offset order); the last tensor is bounded by the end of the file
                    # (its own directory offset is all the shard tells us of it).
                    g = model.where[name][0]
                    after = [x.offset for x in g.tensors if x.offset > t.offset]
                    if after:
                        limit = g.data_start + min(after) - off
                        if size > limit:
                            die(f"{name}: its shard holds {limit} bytes from its offset before the next tensor, "
                                f"the section needs {size}")
                    else:
                        avail = Path(src).stat().st_size - off
                        if size > avail:
                            die(f"{name}: its shard holds {avail} bytes from its offset, the section needs {size}")
                    job.file(section, src, off, size)
                own_entries[name] = {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.shape],
                                     "bytes": size, "offset": 0, "section": section}
            if base is not None:
                prefixes = ("vision/", "dflash/") if (mtp_gguf is not None or mtp_native is not None) else ("mtp/", "vision/", "dflash/")
                for name in base.names():
                    if name != "vision/text_vocab" and name.startswith(prefixes):
                        off, size = base.section(name)
                        job.file(name, a.sections_from, off, size)
                        if not dry and w.entries[-1][3] != base.sections[name][2]:
                            die(f"section {name}: the copy's SHA-256 differs from {a.sections_from}'s")
                        copied.append(name)
                if "vision/text_vocab" in base.sections:
                    import pack_vision
                    for p in model.paths:
                        data = pack_vision.vocab_only_gguf(str(p))
                        if data is not None:
                            job.bytes("vision/text_vocab", data)
                            break
                    else:
                        die("none of the source GGUF files carries the tokenizer metadata the vision sidecar needs")
            if mtp_native is not None:
                job.chunks("mtp/dense", mtp_native.dense_chunks())
                job.bytes("mtp/dense.index", mtp_native.dense_index())
                job.chunks("mtp/experts", mtp_native.expert_chunks(), mtp_native.expert_bytes)
                job.bytes("mtp/experts.layout", mtp_native.layout_text())
            if mtp_gguf is not None:
                m_dense, m_experts = mtp_gguf
                job.chunks("mtp/dense", m_dense.chunks())
                job.bytes("mtp/dense.index", m_dense.index_text())
                job.chunks("mtp/experts", m_experts.chunks(), m_experts.total)
                job.bytes("mtp/experts.layout", m_experts.layout_text())
            if mtp is not None:
                job.chunks("mtp/dense", mtp.dense_chunks())
                job.bytes("mtp/dense.index", mtp.dense_index())
                if dry:
                    job.chunks("mtp/experts", iter(()), mtp.expert_bytes)
                else:
                    import multiprocessing
                    workers = max(1, min(getattr(a, "workers", 16), S.MTP_NE))
                    if workers > 1:
                        with multiprocessing.Pool(workers) as pool:
                            job.chunks("mtp/experts", mtp.expert_chunks(pool), mtp.expert_bytes)
                    else:
                        job.chunks("mtp/experts", mtp.expert_chunks(), mtp.expert_bytes)
                if draft_vocab is not None:
                    job.bytes("mtp/draft_vocab", draft_vocab)
            if arch.side_sections:
                job.hc8({n: (t.type_name, tensor_offsets[n]) for n, _, _, _, t in tensors})
            written = {e[0] for e in w.entries}
            if vision and base is None:
                job.file("vision/mmproj", mmproj)
                for name, data, src, off, size in vision_extra:
                    if name in written or name == "vision/mmproj":
                        print(f"note: vision section {name} already written, skipped")
                        continue
                    if data is not None:
                        job.bytes(name, data)
                    else:
                        job.file(name, src, off, size)
            if dflash is not None:
                job.file("dflash/gguf", dflash)

            sources = [source_record(p) for p in model.shard_paths + ([mmproj] if vision and base is None else []) + ([dflash] if dflash else [])]
            meta = {
                "format": "basalt", "version": 2, "name": a.name,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": sources,
                "gguf_kv": arch.pack_kv(kv),
                "tensors": {**{n: {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.shape],
                                   "bytes": nb, "offset": tensor_offsets[n]}
                               for n, _, _, nb, t in tensors}, **own_entries},
                "conversions": {"compat_bf16": a.compat_bf16, "tensors": dense.records},
                "license": arch.license(kv),
                **arch.meta_extra(kv, {n: t for n, _, _, _, t in tensors}, own),
                "mtp": base_meta.get("mtp") if base is not None else None if mtp is None else {"source_sha256": mtp.source_sha256(),
                                                  "expert_format": "q2_0", "draft_vocab": draft_vocab is not None,
                                                  "dense": ({"tuning": "self_distilled", "sha256": mtp.tuned_sha256}
                                                            if mtp.tuned else {"tuning": None})},
                "vision": base_meta.get("vision") if base is not None else None if not vision else {"mmproj": "vision/mmproj", "mmproj_bytes": mmproj.stat().st_size,
                                                    "extra": [v[0] for v in vision_extra]},
                **({"dflash": dflash_info} if dflash_info is not None else {}),
                **({"dflash": base_meta["dflash"]} if base is not None and "dflash" in base_meta else {}),
            }
            if mtp_native is not None:
                meta["mtp"] = mtp_native.meta()
            if mtp_gguf is not None:
                meta["mtp"] = {"source": "gguf", "layers": mtp_ids, "format": "as stored in the GGUF",
                               "sections": ["mtp/dense", "mtp/dense.index", "mtp/experts", "mtp/experts.layout"],
                               "dense_shapes": {n: [int(d) for d in model.where[n][1].shape] for n in model.where if in_mtp(n)
                                                and not S.is_expert(n)},
                               "experts": {"layers": m_experts.layers, "gate_type_id": m_experts.layout[0][1],
                                           "down_type_id": m_experts.layout[0][2], "bytes": m_experts.total}}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        err = str(e)
    finally:
        if not ok and not dry:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    if err is not None:
        model = dense = experts = mtp = job = None
        gc.collect()
        die(err)
    if dry:
        end = w.pos
        print(f"dry run: {'section':<28} {'offset':>16} {'bytes':>16}")
        for name, off, size, _ in w.entries:
            print(f"         {name:<28} {off:>16} {size:>16}")
        print(f"dry run: {len(w.entries)} sections, {end} bytes ({end / (1 << 30):.3f} GiB) -> {out}")
        return
    os.replace(partial, out)
    total = out.stat().st_size
    print(f"done: {len(job.rows)} sections, {total / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections-from", metavar="PACK.basalt",
                    help="reuse compatible drafter and vision sections from an existing .basalt pack")
    ap.add_argument("--gguf", action="append", metavar="FILE",
                    help="model GGUF: first shard (sibling shards are discovered), or repeat per shard")
    ap.add_argument("--ple", metavar="FILE",
                    help="standalone Qwen4Exp per-layer token embedding GGUF")
    ap.add_argument("--mmproj", metavar="FILE", help="vision projector GGUF")
    ap.add_argument("--dflash", metavar="FILE", help="Muse Glimmer DFlash-2 assistant GGUF")
    ap.add_argument("--verify", metavar="PACK.basalt", help="verify PACK against the source --gguf; write nothing")
    ap.add_argument("--out", metavar="PACK.basalt", help="destination .basalt pack")
    ap.add_argument("--mtp-source", metavar="DIR", help="Qwen4Exp MTP BF16 tensors from mtp_fetch.py")
    ap.add_argument("--mtp-dense", metavar="FILE", help="tuned MTP dense section (requires --mtp-source)")
    ap.add_argument("--draft-vocab", metavar="FILE", help="int32 token IDs the MTP draft head may propose")
    ap.add_argument("--name", help="model name stored in pack metadata")
    ap.add_argument("--compat-bf16", action="store_true",
                    help="convert small projections stored in another form to BF16")
    ap.add_argument("--no-vision", action="store_true", help="omit the vision projector section")
    ap.add_argument("--workers", type=int, default=16, help="verification worker count")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    ap.add_argument("--dry-run", action="store_true", help="print section sizes and offsets without writing a pack")
    a = ap.parse_args()

    if a.verify:
        if not a.gguf or a.ple or a.out or a.sections_from or a.dflash or a.mtp_source or a.mtp_dense or a.draft_vocab:
            ap.error("--verify takes --gguf and nothing else")
        import verify_pack
        try:
            ok = verify_pack.verify(a.verify, a.gguf, a.workers)
        except S.ConvertError as e:
            die(str(e))
        sys.exit(0 if ok else 1)

    if not a.out:
        ap.error("--out is required")
    if not a.gguf:
        ap.error("--gguf is required")
    if not Path(a.gguf[0]).is_file():
        ap.error(f"missing input: {a.gguf[0]}")
    if a.dflash:
        if a.sections_from:
            ap.error("--dflash cannot be combined with --sections-from")
        if not Path(a.dflash).is_file():
            ap.error(f"missing input: {a.dflash}")
    if a.sections_from and not Path(a.sections_from).is_file():
        ap.error(f"missing input: {a.sections_from}")
    if a.ple:
        if a.sections_from:
            ap.error("--ple cannot be combined with --sections-from")
        if not Path(a.ple).is_file():
            ap.error(f"missing PLE input: {a.ple}")
        if source_architecture(Path(a.gguf[0])) != "qwen4exp":
            ap.error("--ple is currently supported only for Qwen4Exp GGUF models")

    arch_name = source_architecture(Path(a.gguf[0]))
    arch = A.for_architecture(arch_name)
    if arch.side_sections:
        a.name = a.name or arch.default_name(a.gguf[0], {}, bool(a.sections_from))
        if not a.no_vision and not a.mmproj and not a.sections_from:
            ap.error("--mmproj is required unless --no-vision")
    else:
        from gguf_reader import GGUFFile
        a.name = a.name or arch.default_name(a.gguf[0], GGUFFile(Path(a.gguf[0])).metadata)
    convert(a)


if __name__ == "__main__":
    main()
