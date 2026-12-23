"""Triton tuning harness for the HC8 read kernels (gfx900, cold L2).

Flushes a 64 MiB buffer between repetitions so the weights come from DRAM, as in the engine, and sweeps warps /
block sizes / rows per program.  Prints us and GB/s for each variant; the shapes are the pack's
(rows 324 = lr 320 + 4 inject, D = n_embd 4 = 8192, groups of 32; up: 2048 columns x 320 x 4 streams).
"""
import time
import torch
import triton
import triton.language as tl


@triton.jit
def down_kernel(q_ptr, s_ptr, w_ptr, x_ptr, out_ptr,
                D: tl.constexpr, G: tl.constexpr, BLOCK: tl.constexpr, SPLIT: tl.constexpr):
    row = tl.program_id(0)
    sp = tl.program_id(1)
    offs = tl.arange(0, BLOCK)
    CH: tl.constexpr = D // SPLIT
    acc = tl.zeros([BLOCK], dtype=tl.float32)
    for base in range(sp * CH, sp * CH + CH, BLOCK):
        d = base + offs
        m = d < (sp + 1) * CH
        q = tl.load(q_ptr + row * D + d, mask=m, other=0).to(tl.float32)
        s = tl.load(s_ptr + row * (D // G) + (d // G), mask=m, other=0.0).to(tl.float32)
        wn = tl.load(w_ptr + d, mask=m, other=0.0)
        xv = tl.load(x_ptr + d, mask=m, other=0.0)
        acc += q * s * wn * xv
    v = tl.sum(acc, axis=0)
    if SPLIT == 1:
        tl.store(out_ptr + row, v)
    else:
        tl.atomic_add(out_ptr + row, v)


@triton.jit
def up_kernel(qu_ptr, su_ptr, lo_ptr, out_ptr, lr: tl.constexpr, LRB: tl.constexpr, HC: tl.constexpr):
    d = tl.program_id(0)
    offs = tl.arange(0, LRB)
    kmask = offs < lr
    lo = tl.load(lo_ptr + offs, mask=kmask, other=0.0)
    g = offs // 32
    acc = tl.zeros([LRB], dtype=tl.float32)
    for c in tl.static_range(HC):
        row = c * 2048 + d
        q = tl.load(qu_ptr + row * lr + offs, mask=kmask, other=0).to(tl.float32)
        s = tl.load(su_ptr + row * (lr // 32) + g, mask=kmask, other=0.0).to(tl.float32)
        acc += q * s * lo
    tl.store(out_ptr + d, tl.sum(acc, axis=0))


def main():
    rows, D, G = 324, 8192, 32
    q = torch.randint(-127, 127, (rows, D), dtype=torch.int8, device="cuda")
    s = torch.rand(rows, D // G, dtype=torch.float16, device="cuda")
    w = torch.rand(D, dtype=torch.float32, device="cuda")
    x = torch.rand(D, dtype=torch.float32, device="cuda")
    out = torch.zeros(rows, dtype=torch.float32, device="cuda")
    flush = torch.empty(64 << 20, dtype=torch.int8, device="cuda")
    reps = 20

    def timeit(fn):
        for _ in range(3): fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(reps):
            flush.zero_()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            ts.append((time.perf_counter() - t0) * 1e6)
        ts.sort()
        return ts[len(ts) // 2]

    print("down %dx%d (2.65 MB)" % (rows, D))
    for warps in (1, 2, 4, 8):
        for split in (1, 2, 4):
            for blk in (512, 1024, 2048):
                try:
                    out.zero_()
                    us = timeit(lambda: down_kernel[(rows, split)](
                        q, s, w, x, out, D=D, G=G, BLOCK=blk, SPLIT=split, num_warps=warps))
                    print("  warps %d SPLIT %d BLOCK %5d: %6.1f us  %5.1f GB/s" % (warps, split, blk, us, rows * D / us / 1e3))
                except Exception as e:
                    print("  warps %d SPLIT %d BLOCK %5d: fail %s" % (warps, split, blk, str(e)[:70]))

    n, lr, hc = 2048, 320, 4
    qu = torch.randint(-127, 127, (hc * n, lr), dtype=torch.int8, device="cuda")
    su = torch.rand(hc * n, lr // 32, dtype=torch.float16, device="cuda")
    lo = torch.rand(lr, dtype=torch.float32, device="cuda")
    outu = torch.zeros(n, dtype=torch.float32, device="cuda")
    print("up %d cols x %d x %d (2.65 MB)" % (n, lr, hc))
    for warps in (1, 2, 4, 8):
        us = timeit(lambda: up_kernel[(n,)](qu, su, lo, outu, lr=lr, LRB=512, HC=hc, num_warps=warps))
        print("  warps %d: %6.1f us  %5.1f GB/s" % (warps, us, hc * n * lr / us / 1e3))


if __name__ == "__main__":
    main()
