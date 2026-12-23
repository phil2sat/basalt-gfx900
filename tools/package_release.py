#!/usr/bin/env python3
"""Packs the Linux x86-64 GFX900 build into a .tar.gz release archive.

Run from a tree that has been built (the executables are in bin/). The archive holds one top-level directory with the
executables, the server and the Python files it imports, the expert profiles and bench fixtures, the requirements,
the licences and the docs. No CUDA libraries and no Python environment are packed.

    python tools/package_release.py --tag v0.3.1 --platform linux-x64 [--root DIR] [--out DIR]

Prints the archive's path.
"""
from __future__ import annotations

import argparse
import re
import sys
import tarfile
from pathlib import Path

EXECUTABLES = ("basalt", "basalt-bench", "basalt-probe", "basalt-vision")
TOOLS = ("tools/tokenizer.py", "tools/model_file.py", "tools/migrations/config_v1_to_v2.py")
FILES = ("requirements.txt", "LICENSE", "THIRD_PARTY_LICENSES", "README.md")
TREES = ("serve", "data/profiles", "data/bench", "docs")
SKIP_DIRS = {"__pycache__", "tests", "img", "community", "assets"}   # docs/img, docs/community, docs/assets are web-only
SKIP_SUFFIXES = (".pyc",)


def members(root: Path) -> list[tuple[Path, str, bool]]:
    """(source, archive path inside the top directory, executable) for every file, in a fixed order."""
    out: list[tuple[Path, str, bool]] = []
    for name in EXECUTABLES:
        rel = f"bin/{name}"
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing; build first")
        out.append((root / rel, rel, True))
    for rel in FILES + TOOLS:
        if not (root / rel).is_file():
            sys.exit(f"package_release: {root / rel} is missing")
        out.append((root / rel, rel, False))
    for tree in TREES:
        base = root / tree
        if not base.is_dir():
            sys.exit(f"package_release: {base} is missing")
        for p in sorted(base.rglob("*")):
            rel_parts = p.relative_to(root).parts
            if not p.is_file() or p.suffix in SKIP_SUFFIXES:
                continue
            # the skip list applies below the tree's own directory, not to the tree itself
            if any(part in SKIP_DIRS for part in p.relative_to(base).parts[:-1]):
                continue
            out.append((p, "/".join(rel_parts), False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True, help="the release tag, v<major>.<minor>.<patch>")
    ap.add_argument("--platform", default="linux-x64", choices=("linux-x64",),
                    help="the only supported release platform")
    ap.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1], help="the built tree")
    ap.add_argument("--out", type=Path, default=Path("dist"))
    a = ap.parse_args()
    if not re.fullmatch(r"v\d+\.\d+\.\d+(-[0-9A-Za-z.]+)?", a.tag):
        sys.exit(f"package_release: tag {a.tag!r} is not of the form v0.3.1")
    cmake_text = (a.root / "CMakeLists.txt").read_text(encoding="utf-8")
    version = re.search(r"project\(basalt VERSION (\S+)", cmake_text)
    if not version or a.tag[1:].split("-")[0] != version.group(1):
        sys.exit(f"package_release: tag {a.tag} does not match the CMakeLists version {version and version.group(1)}")
    top = f"basalt-{a.tag}-linux-x64-gfx900"
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / (top + ".tar.gz")
    files = members(a.root.resolve())
    with tarfile.open(path, "w:gz") as t:
        for src, rel, exe in files:
            info = t.gettarinfo(str(src), f"{top}/{rel}")
            info.uid = info.gid = 0
            info.uname = info.gname = "root"
            info.mode = 0o755 if exe else 0o644
            with open(src, "rb") as f:
                t.addfile(info, f)
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
