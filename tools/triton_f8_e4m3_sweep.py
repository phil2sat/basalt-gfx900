"""num_warps x waves_per_eu sweep of the F8_E4M3 x F32 Triton kernel on gfx900, with the VGPR/spill counts
from the code object (llvm-readelf --notes).  Timed with a CUDA graph (no Python launch overhead).

    python tools/triton_f8_e4m3_sweep.py
"""
import importlib.util, subprocess, pathlib, time, torch, triton
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget
spec = importlib.util.spec_from_file_location("m", "tools/triton_f8_e4m3.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
SDK = "/home/phil2sat/therock/.venv/lib/python3.12/site-packages/_rocm_sdk_devel"
OBJDUMP = SDK + "/lib/llvm/bin/llvm-objdump"
ROWS, N = 512, 2048
q = torch.randint(0, 200, (ROWS, N), dtype=torch.uint8, device="cuda")
x = torch.randn(N, dtype=torch.float32, device="cuda")
out = torch.empty(ROWS, dtype=torch.float32, device="cuda")

def graph_us(fn, reps=200):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps): fn()
    torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5): g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / (5 * reps) * 1e6

sig = {"w_ptr": "*u8", "x_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32", "ROWS": "constexpr", "BN": "constexpr"}
src = ASTSource(fn=m.f8_e4m3_gemv, signature=sig, constexprs={"ROWS": ROWS, "BN": 2048})
for nw in (1, 2, 4):
    for wpe in (2, 4, 8):
        try:
            k = triton.compile(src, target=GPUTarget("hip", "gfx900", 64), options={"num_warps": nw, "waves_per_eu": wpe})
            p = pathlib.Path("/tmp/k.hsaco"); p.write_bytes(k.asm["hsaco"])
            ru = subprocess.run([SDK + "/lib/llvm/bin/llvm-readelf", "--notes", str(p)], capture_output=True, text=True).stdout
            vg = [l.strip() for l in ru.splitlines() if ".vgpr_" in l or ".sgpr_count" in l]
            us = graph_us(lambda nw=nw, wpe=wpe: m.f8_e4m3_gemv[(ROWS,)](q, x, out, N, ROWS=ROWS, BN=2048, num_warps=nw, waves_per_eu=wpe))
            print("nw=%d wpe=%d: %6.1f us  %3.0f GB/s  | %s" % (nw, wpe, us, ROWS * N / us / 1e3, " ".join(vg)[:120]))
        except Exception as e:
            print("nw=%d wpe=%d: err %s" % (nw, wpe, str(e)[:80]))
