// decode_parts_bench: the small pieces of the decode path on their own, with the real kernels.
//   hc read (fused_gr_body.inc, the moe shape): gr_gemm_norm_kernel, gr_gemm_down_kernel, gr_gemm_silu_kernel,
//   bf16_gemv (up), gr_gemm_mix_kernel, and gemv_multi as a whole
//   shared expert gate: old = bf16_gemv_fp32_mmvf(n_out = 1) + sigmoid_scale_rows_kernel,
//                       new = gate_scale_rows_kernel (verbatim from shared_expert.cu)
// Weights are rotated over 8 copies so nothing stays in L2 across calls (the engine's layers).
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "smem_opt_in.cuh"

#include <hip/hip_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <random>
#include <string>
#include <vector>

#include "basalt/models/qwen4exp/shape.hpp"

using basalt::models::qwen4exp::kMoe;
using basalt::models::qwen4exp::kMoeShape;
namespace basalt::kernels {
using basalt::models::qwen4exp::kMoe;
using basalt::models::qwen4exp::kMoeShape;
#define Q4_NS bench_moe
#define Q4_SHAPE kMoe
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
}  // namespace basalt::kernels

// verbatim copies of shared_expert.cu's two kernels (file-local there)
__global__ void gate_scale_rows_kernel(float* __restrict__ out, const float* __restrict__ x,
                                       const uint16_t* __restrict__ gate_inp, int n_embd, int n) {
    __shared__ float part[8];
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    float acc = 0.0f;
    for (int i = t; i < n_embd; i += (int) blockDim.x) {
        const uint16_t w = gate_inp[i];
        acc = fmaf(x[i], __uint_as_float((uint32_t) w << 16), acc);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffffffffffull, acc, o);
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (t == 0) {
        float g = 0.0f;
        for (int w = 0; w < (int) (blockDim.x / 32); ++w) g += part[w];
        part[0] = 1.0f / (1.0f + __expf(-g));
    }
    __syncthreads();
    const float gs = part[0];
    const int row = (int) blockIdx.y;
    if (row >= n) return;
    for (int i = (int) blockIdx.x * (int) blockDim.x + t; i < n_embd; i += (int) gridDim.x * (int) blockDim.x)
        out[(size_t) row * n_embd + i] *= gs;
}

__global__ void sigmoid_scale_rows_kernel(float* __restrict__ out, const float* __restrict__ g, int n) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float gt = __fdividef(1.0f, 1.0f + __expf(-g[t]));
        out[(size_t) t * n + i] *= gt;
    }
}

int main(int argc, char** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 200;
    using namespace basalt::kernels;
    constexpr int N = bench_moe::N, HC = bench_moe::HC, D = bench_moe::D, LR = bench_moe::LR;
    hipStream_t st;
    (void) hipStreamCreate(&st);
    const int NL = 8;

    // ---------------------------------------------------------------- hc read
    float *dR, *dwn, *drs, *dlo, *dinj, *dmix, *dxn;
    uint16_t *wd[NL], *wu[NL], *wi[NL];
    (void) hipMalloc(&dR, D * 4); (void) hipMemset(dR, 0x3c, D * 4);
    (void) hipMalloc(&dwn, D * 4); (void) hipMemset(dwn, 0x3f, D * 4);
    (void) hipMalloc(&drs, HC * 4); (void) hipMalloc(&dlo, LR * 4);
    (void) hipMalloc(&dinj, HC * 4); (void) hipMalloc(&dmix, N * 4);
    (void) hipMalloc(&dxn, (size_t) D * 4);
    for (int i = 0; i < NL; ++i) {
        (void) hipMalloc(&wd[i], (size_t) LR * D * 2); (void) hipMemset(wd[i], 0x3c, (size_t) LR * D * 2);
        (void) hipMalloc(&wu[i], (size_t) D * LR * 2); (void) hipMemset(wu[i], 0x3c, (size_t) D * LR * 2);
        (void) hipMalloc(&wi[i], (size_t) HC * D * 2); (void) hipMemset(wi[i], 0x3c, (size_t) HC * D * 2);
    }
    bench_moe::GrMulti m{};
    m.T = 1; m.xn = dxn;
    m.a[0].R = dR; m.a[0].R_out = dR; m.a[0].apply = false;
    m.a[0].w_norm = dwn; m.a[0].w_down = wd[0]; m.a[0].w_up = wu[0]; m.a[0].w_inject = wi[0];
    m.a[0].eps = 1e-6f; m.a[0].lo = dlo; m.a[0].rs = drs; m.a[0].inject_out = dinj; m.a[0].mixed = dmix;

    hipEvent_t e0, e1;
    (void) hipEventCreate(&e0); (void) hipEventCreate(&e1);
    // COLD: 256 MB memset before every timed call, as hc8_parity --bench does: no weight stays in L2
    void* evict = nullptr;
    const size_t eb = (size_t) 256 << 20;
    (void) hipMalloc(&evict, eb);
    auto timeit = [&](const char* name, auto&& fn) {
        for (int i = 0; i < 3; ++i) fn(i);
        (void) hipStreamSynchronize(st);
        double best = 1e30, worst = 0, tot = 0;
        for (int i = 0; i < iters; ++i) {
            (void) hipMemsetAsync(evict, i & 0xff, eb, st);
            (void) hipEventRecord(e0, st);
            fn(i);
            (void) hipEventRecord(e1, st);
            (void) hipEventSynchronize(e1);
            float ms = 0;
            (void) hipEventElapsedTime(&ms, e0, e1);
            const double us = ms * 1e3;
            if (us < best) best = us;
            if (us > worst) worst = us;
            tot += us;
        }
        std::printf("%-34s median-of-%d %7.2f us (min %.2f max %.2f)\n", name, iters, tot / iters, best, worst);
    };

    uint16_t* xnb = reinterpret_cast<uint16_t*>(dxn);
    uint16_t* lob = xnb + D;
    float* gate = reinterpret_cast<float*>(reinterpret_cast<char*>(lob + LR) + 16);
    const unsigned dnb = (unsigned) (((LR + HC) + bench_moe::kGemmWaves - 1) / bench_moe::kGemmWaves);

    timeit("hc norm (grid 1x4)", [&](int i) {
        (void) i;
        launch_pdl(bench_moe::gr_gemm_norm_kernel, dim3(1, HC), dim3(bench_moe::THREADS), 0, st, m, xnb);
    });
    timeit("hc down+inject (65 blocks)", [&](int i) {
        FusedGrArgs a = m.a[0];
        a.w_down = wd[i % NL];
        a.w_inject = wi[i % NL];
        bench_moe::gr_gemm_down_kernel<<<dnb, bench_moe::kGemmWaves * 64, 0, st>>>(a, xnb, dlo);
    });
    timeit("hc silu (1 block)", [&](int i) {
        (void) i;
        bench_moe::gr_gemm_silu_kernel<<<1, 256, 0, st>>>(dlo, lob);
    });
    timeit("hc up bf16_gemv (2048 blocks)", [&](int i) {
        bf16_gemv(lob, wu[i % NL], gate, LR, D, (void*) st);
    });
    timeit("hc mix (8 blocks)", [&](int i) {
        (void) i;
        bench_moe::gr_gemm_mix_kernel<<<(unsigned) ((N + 255) / 256), 256, 0, st>>>(m, gate);
    });
    timeit("hc OLD plain (norm+down+up)", [&](int i) {
        m.a[0].w_down = wd[i % NL]; m.a[0].w_up = wu[i % NL]; m.a[0].w_inject = wi[i % NL];
        bench_moe::launch_multi(m, bench_moe::kHcPlain, st, nullptr, 0);
    });
    timeit("hc OLD staged (what ran)", [&](int i) {
        m.a[0].w_down = wd[i % NL]; m.a[0].w_up = wu[i % NL]; m.a[0].w_inject = wi[i % NL];
        bench_moe::launch_multi(m, bench_moe::kHcStaged, st, nullptr, 0);
    });
    timeit("hc NEW gemv_multi (whole read)", [&](int i) {
        m.a[0].w_down = wd[i % NL]; m.a[0].w_up = wu[i % NL]; m.a[0].w_inject = wi[i % NL];
        bench_moe::gemv_multi(m, st, nullptr, 0);
    });

    // ---------------------------------------------------------------- shared expert gate (n_embd 2048, 1 token)
    const int NE = 2048;
    float *dx, *dg, *dout;
    uint16_t* gin[NL];
    (void) hipMalloc(&dx, NE * 4); (void) hipMemset(dx, 0x3c, NE * 4);
    (void) hipMalloc(&dg, 4); (void) hipMalloc(&dout, NE * 4); (void) hipMemset(dout, 0x3c, NE * 4);
    for (int i = 0; i < NL; ++i) {
        (void) hipMalloc(&gin[i], NE * 2); (void) hipMemset(gin[i], 0x3c, NE * 2);
    }
    timeit("gate old: gemv n_out=1", [&](int i) {
        bf16_gemv_fp32_mmvf(dx, gin[i % NL], dg, NE, 1, (void*) st);
    });
    timeit("gate old: sigmoid_scale (8x128)", [&](int i) {
        (void) i;
        sigmoid_scale_rows_kernel<<<dim3((unsigned) ((NE + 127) / 128), 1u), 128, 0, st>>>(dout, dg, NE);
    });
    timeit("gate old: both launches", [&](int i) {
        bf16_gemv_fp32_mmvf(dx, gin[i % NL], dg, NE, 1, (void*) st);
        sigmoid_scale_rows_kernel<<<dim3((unsigned) ((NE + 127) / 128), 1u), 128, 0, st>>>(dout, dg, NE);
    });
    timeit("gate new: gate_scale_rows (8x256)", [&](int i) {
        gate_scale_rows_kernel<<<dim3((unsigned) ((NE + 255) / 256), 1u), 256, 0, st>>>(dout, dx, gin[i % NL], NE, 1);
    });
    return 0;
}
