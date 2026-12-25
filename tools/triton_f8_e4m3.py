"""F8_E4M3 (gate/up weights) x F32 (activation) expert dot as a Triton prototype for gfx900.

The ggml contract for GGML_TYPE_F8_E4M3: one byte per weight (sign, 4-bit exponent, 3-bit mantissa), F32
activation (vec_dot_type = F32), result F32 -- ggml_vec_dot_f8_e4m3_f32.  No activation quantisation.

    python tools/triton_f8_e4m3.py [--bench]

Numerics are checked against a double reference and against a float32 emulation of the ggml dot.
"""
import sys, time
import torch
import triton
import triton.language as tl
from triton.compiler import ASTSource
from triton.backends.compiler import GPUTarget


@triton.jit
def f8_e4m3_gemv(w_ptr, x_ptr, out_ptr, n, ROWS: tl.constexpr, BN: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros([], tl.float32)
    for k0 in range(0, n, BN):
        offs = k0 + tl.arange(0, BN)
        m = offs < n
        b = tl.load(w_ptr + row * n + offs, mask=m, other=0).to(tl.uint8)
        sgn = (b & 0x80).to(tl.uint32) << 24
        exp = ((b >> 3) & 0x0F).to(tl.uint32)
        man = (b & 0x07).to(tl.uint32)
        bits = sgn | ((exp + 120) << 23) | (man << 20)      # normal: 2^(exp-7)
        w = bits.to(tl.float32, bitcast=True)
        # exp == 0: subnormal = man * 2^-9 (the bit form above would be exp 120 = 2^-7 * 1.man, wrong)
        sub = (exp == 0)
        w = tl.where(sub, man.to(tl.float32) * (1.0 / 512.0) * tl.where(sgn != 0, -1.0, 1.0), w)
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        acc += tl.sum(w * x, axis=0)
    tl.store(out_ptr + row, acc)


def e4m3_to_f32_bytes(q: torch.Tensor) -> torch.Tensor:
    b = q.view(torch.uint8).to(torch.int32)
    sgn = (b & 0x80) >> 7
    exp = (b >> 3) & 0x0F
    man = b & 0x07
    val = torch.where(exp == 0, man.float() / 512.0, torch.pow(2.0, (exp - 7).float()) * (1.0 + man.float() / 8.0))
    return torch.where(sgn == 1, -val, val)


def main():
    bench = "--bench" in sys.argv
    dev = "cuda"
    torch.manual_seed(7)
    ROWS, N = 512, 2048                      # the pack's gate+up: 512 rows of n_embd 2048
    q = torch.randint(0, 256, (ROWS, N), dtype=torch.uint8, device=dev)
    q = torch.where((q & 0x7F) == 0x7F, q & 0xFE, q)     # clear the NaN code (exp 15, man 7)
    w = e4m3_to_f32_bytes(q)                 # exact E4M3 -> f32 (values are exact)
    x = torch.randn(N, dtype=torch.float32, device=dev)
    out = torch.empty(ROWS, dtype=torch.float32, device=dev)

    sig = {"w_ptr": "*u8", "x_ptr": "*fp32", "out_ptr": "*fp32", "n": "i32", "ROWS": "constexpr", "BN": "constexpr"}
    const = {"ROWS": ROWS, "BN": 1024}
    src = ASTSource(fn=f8_e4m3_gemv, signature=sig, constexprs=const)
    k = triton.compile(src, target=GPUTarget("hip", "gfx900", 64), options={"num_warps": 4})
    f8_e4m3_gemv[(ROWS,)](q, x, out, N, ROWS=ROWS, BN=1024, num_warps=4)
    torch.cuda.synchronize()

    ref_d = (w.double() @ x.double())
    ref_f = (w * x).sum(dim=1)
    got = out.double()
    err_d = (got - ref_d).abs().max().item() / max(1e-30, ref_d.abs().max().item())
    err_f = (got - ref_f.double()).abs().max().item() / max(1e-30, ref_f.abs().max().item())
    print("f8_e4m3 x f32 gemv (512 x 2048): rel err vs double %.3e, vs f32 emulation %.3e" % (err_d, err_f))

    # v2: 32-bit loads, four F8 codes unpacked per word
    assert N % 4 == 0, "the packed path needs n % 4 == 0"
    q32 = q.contiguous().view(torch.uint32)
    out2 = torch.empty(ROWS, dtype=torch.float32, device=dev)
    f8_e4m3_gemv_v2[(ROWS,)](q32, x, out2, N, BN=256, num_warps=2)
    torch.cuda.synchronize()
    err2 = (out2.double() - ref_d).abs().max().item() / max(1e-30, ref_d.abs().max().item())
    print("  v2 (uint32 loads): rel err vs double %.3e, equal to v1: %s" % (err2, bool(torch.equal(out, out2))))

    if bench:
        for bn in (256, 512, 1024, 2048):
            for nw in (1, 2, 4, 8):
                try:
                    for _ in range(10):
                        f8_e4m3_gemv[(ROWS,)](q, x, out, N, ROWS=ROWS, BN=bn, num_warps=nw)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(200):
                        f8_e4m3_gemv[(ROWS,)](q, x, out, N, ROWS=ROWS, BN=bn, num_warps=nw)
                    torch.cuda.synchronize()
                    us = (time.perf_counter() - t0) / 200 * 1e6
                    print("  BN=%4d warps=%d: %6.1f us  %.0f GB/s" % (bn, nw, us, ROWS * N / us / 1e3))
                except Exception as e:
                    print("  BN=%4d warps=%d: %s" % (bn, nw, str(e)[:60]))

        # GPU-side timing without the Python launch overhead: capture the launch in a CUDA graph, replay it
        def graph_us(fn, reps=200):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                for _ in range(reps):
                    fn()
            torch.cuda.synchronize()
            g.replay(); torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(5):
                g.replay()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / (5 * reps) * 1e6

        for T in (1, 4, 8):
            xt = torch.randn(T, N, dtype=torch.float32, device=dev)
            ot = torch.empty(ROWS, T, dtype=torch.float32, device=dev)
            f8_e4m3_gemm_t[(ROWS * T,)](q, xt, ot, N, T=T, BN=2048, num_warps=1)
            torch.cuda.synchronize()
            refT = (w.double() @ xt.double().t())
            eT = (ot.double() - refT).abs().max().item() / max(1e-30, refT.abs().max().item())
            us = graph_us(lambda T=T, xt=xt, ot=ot: f8_e4m3_gemm_t[(ROWS * T,)](q, xt, ot, N, T=T, BN=2048, num_warps=1))
            print("  graph T=%d (BN=2048 w1): %6.1f us  %.0f GB/s  (rel %.2e)" % (T, us, ROWS * N * T / us / 1e3, eT))
            ot2 = torch.empty(ROWS, T, dtype=torch.float32, device=dev)
            f8_e4m3_gemm_t_reuse[(ROWS,)](q, xt, ot2, N, T=T, BN=2048, num_warps=1)
            torch.cuda.synchronize()
            e2 = (ot2.double() - refT).abs().max().item() / max(1e-30, refT.abs().max().item())
            us2 = graph_us(lambda T=T, xt=xt, ot2=ot2: f8_e4m3_gemm_t_reuse[(ROWS,)](q, xt, ot2, N, T=T, BN=2048, num_warps=1))
            print("  graph T=%d reuse (BN=2048 w1): %6.1f us  %.0f GB/s  (rel %.2e)" % (T, us2, ROWS * N / us2 / 1e3, e2))
        for name, fn in (
            ("v1 BN=2048 w1", lambda: f8_e4m3_gemv[(ROWS,)](q, x, out, N, ROWS=ROWS, BN=2048, num_warps=1)),
            ("v1 BN=1024 w2", lambda: f8_e4m3_gemv[(ROWS,)](q, x, out, N, ROWS=ROWS, BN=1024, num_warps=2)),
            ("v2 BN=128 w1", lambda: f8_e4m3_gemv_v2[(ROWS,)](q32, x, out2, N, BN=128, num_warps=1)),
            ("i8 ceiling BN=2048 w1", lambda: i8_gemv_ceiling[(ROWS,)](q, x, out2, N, BN=2048, num_warps=1)),
            ("splitk=4 BN=512 w1", lambda: f8_e4m3_gemv_splitk[(ROWS * 4,)](q, x, out2, N, BN=512, SPLIT=4, num_warps=1)),
            ("splitk=8 BN=256 w1", lambda: f8_e4m3_gemv_splitk[(ROWS * 8,)](q, x, out2, N, BN=256, SPLIT=8, num_warps=1)),
        ):
            try:
                us = graph_us(fn)
                print("  graph %-22s: %6.1f us  %.0f GB/s" % (name, us, ROWS * N / us / 1e3))
            except Exception as e:
                print("  graph %-22s: %s" % (name, str(e)[:70]))
        for sp in (2, 4, 8):
            for bn in (256, 512):
                for nw in (1, 2):
                    out2.zero_()
                    f8_e4m3_gemv_splitk[(ROWS * sp,)](q, x, out2, N, BN=bn, SPLIT=sp, num_warps=nw)
                    torch.cuda.synchronize()
                    e = (out2.double() - ref_d).abs().max().item() / max(1e-30, ref_d.abs().max().item())
                    for _ in range(10):
                        f8_e4m3_gemv_splitk[(ROWS * sp,)](q, x, out2, N, BN=bn, SPLIT=sp, num_warps=nw)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(200):
                        f8_e4m3_gemv_splitk[(ROWS * sp,)](q, x, out2, N, BN=bn, SPLIT=sp, num_warps=nw)
                    torch.cuda.synchronize()
                    us = (time.perf_counter() - t0) / 200 * 1e6
                    print("  splitk=%d BN=%4d warps=%d: %6.1f us  %.0f GB/s  (rel %.2e)" % (sp, bn, nw, us, ROWS * N / us / 1e3, e))
        for bn in (1024, 2048):
            for nw in (1, 2):
                for _ in range(10):
                    i8_gemv_ceiling[(ROWS,)](q, x, out2, N, BN=bn, num_warps=nw)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(200):
                    i8_gemv_ceiling[(ROWS,)](q, x, out2, N, BN=bn, num_warps=nw)
                torch.cuda.synchronize()
                us = (time.perf_counter() - t0) / 200 * 1e6
                print("  i8 ceiling BN=%4d warps=%d: %6.1f us  %.0f GB/s" % (bn, nw, us, ROWS * N / us / 1e3))
        for bn in (128, 256, 512):
            for nw in (1, 2, 4):
                try:
                    for _ in range(10):
                        f8_e4m3_gemv_v2[(ROWS,)](q32, x, out2, N, BN=bn, num_warps=nw)
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    for _ in range(200):
                        f8_e4m3_gemv_v2[(ROWS,)](q32, x, out2, N, BN=bn, num_warps=nw)
                    torch.cuda.synchronize()
                    us = (time.perf_counter() - t0) / 200 * 1e6
                    print("  v2 BN=%4d warps=%d: %6.1f us  %.0f GB/s" % (bn, nw, us, ROWS * N / us / 1e3))
                except Exception as e:
                    print("  v2 BN=%4d warps=%d: %s" % (bn, nw, str(e)[:60]))




@triton.jit
def _f8_byte(b):
    sgn = (b & 0x80).to(tl.uint32) << 24
    exp = ((b >> 3) & 0x0F).to(tl.uint32)
    man = (b & 0x07).to(tl.uint32)
    bits = sgn | ((exp + 120) << 23) | (man << 20)
    w = bits.to(tl.float32, bitcast=True)
    sub = exp == 0
    w = tl.where(sub, man.to(tl.float32) * (1.0 / 512.0) * tl.where(sgn != 0, -1.0, 1.0), w)
    return w


@triton.jit
def f8_e4m3_gemv_v2(w_ptr, x_ptr, out_ptr, n, BN: tl.constexpr):
    row = tl.program_id(0)
    acc = tl.zeros([], tl.float32)
    nw = n // 4
    for k0 in range(0, nw, BN):
        offs = k0 + tl.arange(0, BN)
        m = offs < nw
        w32 = tl.load(w_ptr + row * nw + offs, mask=m, other=0)
        for j in tl.static_range(4):
            b = ((w32 >> (8 * j)) & 0xFF).to(tl.uint8)
            x = tl.load(x_ptr + offs * 4 + j, mask=m, other=0.0)
            acc += tl.sum(_f8_byte(b) * x, axis=0)
    tl.store(out_ptr + row, acc)


@triton.jit
def i8_gemv_ceiling(w_ptr, x_ptr, out_ptr, n, BN: tl.constexpr):
    """Memory ceiling: the same access pattern with a plain int8 -> f32 conversion (no E4M3 decode)."""
    row = tl.program_id(0)
    acc = tl.zeros([], tl.float32)
    for k0 in range(0, n, BN):
        offs = k0 + tl.arange(0, BN)
        m = offs < n
        b = tl.load(w_ptr + row * n + offs, mask=m, other=0).to(tl.int8).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        acc += tl.sum(b * x, axis=0)
    tl.store(out_ptr + row, acc)


@triton.jit
def f8_e4m3_gemv_splitk(w_ptr, x_ptr, out_ptr, n, BN: tl.constexpr, SPLIT: tl.constexpr):
    """Split-K: SPLIT programs per row (the 512-row problem gives only 8 waves per CU otherwise)."""
    pid = tl.program_id(0)
    row = pid // SPLIT
    part = pid % SPLIT
    chunk = n // SPLIT
    base = part * chunk
    acc = tl.zeros([], tl.float32)
    for k0 in range(0, chunk, BN):
        offs = base + k0 + tl.arange(0, BN)
        m = offs < base + chunk
        b = tl.load(w_ptr + row * n + offs, mask=m, other=0).to(tl.uint8)
        sgn = (b & 0x80).to(tl.uint32) << 24
        exp = ((b >> 3) & 0x0F).to(tl.uint32)
        man = (b & 0x07).to(tl.uint32)
        w = (sgn | ((exp + 120) << 23) | (man << 20)).to(tl.float32, bitcast=True)
        w = tl.where(exp == 0, man.to(tl.float32) * (1.0 / 512.0) * tl.where(sgn != 0, -1.0, 1.0), w)
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        acc += tl.sum(w * x, axis=0)
    tl.atomic_add(out_ptr + row, acc)


@triton.jit
def f8_e4m3_gemm_t(w_ptr, x_ptr, out_ptr, n, T: tl.constexpr, BN: tl.constexpr):
    """T activation rows against the same weight row (one program per (row, token))."""
    row = tl.program_id(0) // T
    t = tl.program_id(0) % T
    acc = tl.zeros([], tl.float32)
    for k0 in range(0, n, BN):
        offs = k0 + tl.arange(0, BN)
        m = offs < n
        b = tl.load(w_ptr + row * n + offs, mask=m, other=0).to(tl.uint8)
        sgn = (b & 0x80).to(tl.uint32) << 24
        exp = ((b >> 3) & 0x0F).to(tl.uint32)
        man = (b & 0x07).to(tl.uint32)
        w = (sgn | ((exp + 120) << 23) | (man << 20)).to(tl.float32, bitcast=True)
        w = tl.where(exp == 0, man.to(tl.float32) * (1.0 / 512.0) * tl.where(sgn != 0, -1.0, 1.0), w)
        x = tl.load(x_ptr + t * n + offs, mask=m, other=0.0)
        acc += tl.sum(w * x, axis=0)
    tl.store(out_ptr + row * T + t, acc)


@triton.jit
def f8_e4m3_gemm_t_reuse(w_ptr, x_ptr, out_ptr, n, T: tl.constexpr, BN: tl.constexpr):
    """One program per weight row; the row's block is loaded once and dotted with all T activation rows."""
    row = tl.program_id(0)
    acc = tl.zeros([T], tl.float32)
    for k0 in range(0, n, BN):
        offs = k0 + tl.arange(0, BN)
        m = offs < n
        b = tl.load(w_ptr + row * n + offs, mask=m, other=0).to(tl.uint8)
        sgn = (b & 0x80).to(tl.uint32) << 24
        exp = ((b >> 3) & 0x0F).to(tl.uint32)
        man = (b & 0x07).to(tl.uint32)
        w = (sgn | ((exp + 120) << 23) | (man << 20)).to(tl.float32, bitcast=True)
        w = tl.where(exp == 0, man.to(tl.float32) * (1.0 / 512.0) * tl.where(sgn != 0, -1.0, 1.0), w)
        for t in tl.static_range(T):
            x = tl.load(x_ptr + t * n + offs, mask=m, other=0.0)
            d = tl.sum(w * x, axis=0)
            acc = tl.where(tl.arange(0, T) == t, d, acc)
    for t in tl.static_range(T):
        tl.store(out_ptr + row * T + t, tl.sum(tl.where(tl.arange(0, T) == t, acc, 0.0), axis=0))


if __name__ == "__main__":
    main()
