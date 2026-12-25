"""VGPR/SGPR counts and spills of every compiled GFX900 kernel, from the device code object in the build objects.

    python tools/kernel_resources.py [build-dir]

Each `.cu.o` embeds its device ELF in `.hip_fatbin`; the code object's msgpack metadata (read with
`llvm-readelf --notes`) carries .vgpr_count / .vgpr_spill_count / .sgpr_count.  Kernels whose spill count is not
zero are listed, sorted by spills.
"""
import re, subprocess, sys, pathlib, tempfile, os

SDK = os.environ.get("ROCM_PATH", "/home/phil2sat/therock/.venv/lib/python3.12/site-packages/_rocm_sdk_devel")
READELF = SDK + "/lib/llvm/bin/llvm-readelf"
OBJCOPY = SDK + "/lib/llvm/bin/llvm-objcopy"

def device_elfs(obj: pathlib.Path, tmp: pathlib.Path):
    raw = obj.read_bytes()
    # find the .hip_fatbin section through objcopy, then every ELF magic inside it
    sec = tmp / "fat.bin"
    r = subprocess.run([OBJCOPY, "--dump-section", f".hip_fatbin={sec}", str(obj)], capture_output=True)
    if r.returncode != 0 or not sec.exists():
        return []
    b = sec.read_bytes()
    out, i = [], 0
    while True:
        j = b.find(b"\x7fELF", i)
        if j < 0: break
        # ELF64 header: e_shoff at 0x28, e_shentsize 0x3a, e_shnum 0x3c
        if j + 0x40 <= len(b) and b[j + 4] == 2:
            shoff = int.from_bytes(b[j + 0x28:j + 0x30], "little")
            shentsize = int.from_bytes(b[j + 0x3a:j + 0x3c], "little")
            shnum = int.from_bytes(b[j + 0x3c:j + 0x3e], "little")
            end = j + shoff + shentsize * shnum
            if shoff and end <= len(b):
                p = tmp / f"dev{i}.elf"; p.write_bytes(b[j:end]); out.append(p); i = end; continue
        i = j + 4
    return out

def notes(p: pathlib.Path):
    r = subprocess.run([READELF, "--notes", str(p)], capture_output=True, text=True).stdout
    cur, res = None, []
    for line in r.splitlines():
        m = re.search(r"\.name:\s*(\S+)", line)
        if m:
            if cur: res.append(cur)
            cur = {"name": m.group(1)}
        elif cur is not None:
            for k in ("vgpr_count", "vgpr_spill_count", "sgpr_count", "sgpr_spill_count", "wavefront_size", "private_segment_fixed_size", "group_segment_fixed_size"):
                mm = re.search(r"\." + k + r":\s*(\d+)", line)
                if mm: cur[k] = int(mm.group(1))
    if cur: res.append(cur)
    return res

def dump(build, pattern):
    """All kernels whose symbol matches pattern, with their resource numbers."""
    import re as _re
    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        for obj in pathlib.Path(build).rglob("*.cu.o"):
            for elf in device_elfs(obj, tmp):
                for k in notes(elf):
                    if "vgpr_count" in k and _re.search(pattern, k["name"]): rows.append(k)
                elf.unlink(missing_ok=True)
    for k in sorted(rows, key=lambda k: k["name"]):
        print("  vgpr %3d sgpr %3d spill %3d/%2d priv %5d lds %5d  %s" % (
            k["vgpr_count"], k.get("sgpr_count", 0), k.get("vgpr_spill_count", 0), k.get("sgpr_spill_count", 0),
            k.get("private_segment_fixed_size", 0), k.get("group_segment_fixed_size", 0), k["name"][:120]))
    return rows


def main():
    build = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "build-gfx900")
    rows = []
    with tempfile.TemporaryDirectory() as td:
        tmp = pathlib.Path(td)
        for obj in build.rglob("*.cu.o"):
            for elf in device_elfs(obj, tmp):
                for k in notes(elf):
                    if "vgpr_count" in k: rows.append(k)
                elf.unlink(missing_ok=True)
    hist = {}
    for k in rows:
        b = (k["vgpr_count"] // 32) * 32
        hist[b] = hist.get(b, 0) + 1
        if "vgpr_spill_count" in k and k["vgpr_spill_count"] > 0 and "q6_k" not in k["name"]:
            pass
    print("VGPR histogram (rounded down to 32): " + ", ".join("%d:%d" % (v, hist[v]) for v in sorted(hist)))
    spills = [k for k in rows if k.get("vgpr_spill_count", 0) > 0]
    spills.sort(key=lambda k: -k["vgpr_spill_count"])
    print("%d kernels, %d with spills" % (len(rows), len(spills)))
    if len(sys.argv) > 2:
        print("pattern %s:" % sys.argv[2])
        dump(build, sys.argv[2])
    for k in spills[:40]:
        print("  spill %4d  vgpr %3d  sgpr %3d  %s" % (k["vgpr_spill_count"], k["vgpr_count"], k.get("sgpr_count", 0),
                                                    k["name"][:110]))

if __name__ == "__main__":
    main()
