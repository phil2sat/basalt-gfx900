// tests/models/qwen4exp/kernels/gr_read_bench.cu - the hyper-connection read (fused_gr_body.inc, kA3b) on gfx900:
// the whole read per variant, then its three kernels on their own. Cold weights (8 rotated copies, 256 MB flush
// before every timed call), hipEvents, T=1 as in decode.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fp8_mix.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "smem_opt_in.cuh"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <algorithm>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#include "basalt/log.hpp"

#include "basalt/models/qwen4exp/shape.hpp"

namespace basalt::kernels {
using basalt::models::qwen4exp::kA3b;
#define Q4_NS bench_a3b
#define Q4_SHAPE kA3b
#include "fused_gr_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
}  // namespace basalt::kernels

__global__ void empty_kernel() {}

namespace {
void ck(hipError_t e, const char* w) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error in %s: %s\n", w, hipGetErrorString(e));
        std::exit(2);
    }
}
template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(hipMalloc(&p, n * sizeof(T)), "malloc");
    return p;
}
}  // namespace


// Mustervariante: die down-Projektion ohne Shared-Memory-Staging. Jede Lane liest ihre 8 Aktivierungen je Chunk
// direkt aus m.xn (L2-resident, 40 KB); die Chunk-Reihenfolge je Lane ist die des Plain-Reads und des gestagten
// Reads (Chunk lane + 32k, k aufsteigend), also bitgleich.
template <int WPB>
__global__ void __launch_bounds__(WPB * 32) gr_down_reg_kernel(basalt::kernels::bench_a3b::GrMulti m) {
    using namespace basalt::kernels::bench_a3b;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    constexpr int DBLOCKS = LR / WPB;
    const bool inject_block = blockIdx.x == DBLOCKS;
    const int row = inject_block ? warp : blockIdx.x * WPB + warp;
    const bool active = !(inject_block && (m.a[0].w_inject == nullptr || warp >= HC));
    const uint16_t* wrow = (inject_block ? m.a[0].w_inject : m.a[0].w_down) + (size_t) (active ? row : 0) * D;
    const uint4* w4 = reinterpret_cast<const uint4*>(wrow);
    const float4* xn4 = reinterpret_cast<const float4*>(m.xn);
    constexpr int KCH = (D / 8) / 32;   // Chunks je Lane (k = 0..KCH-1)
    float acc = 0.0f;
    uint4 wv = __ldg(w4 + lane);
    float4 xa = __ldg(xn4 + 2 * lane), xb = __ldg(xn4 + 2 * lane + 1);
#pragma unroll 4
    for (int k = 0; k < KCH; ++k) {
        const uint4 wcur = wv;
        const float4 xac = xa, xbc = xb;
        if (k + 1 < KCH) {
            const int jn = lane + 32 * (k + 1);
            wv = __ldg(w4 + jn);
            xa = __ldg(xn4 + 2 * jn);
            xb = __ldg(xn4 + 2 * jn + 1);
        }
        acc += dot8v(wcur, xac, xbc);
    }
    acc = warp_sum(acc);
    if (!active || lane != 0) return;
    if (inject_block) {
        m.a[0].inject_out[row] = acc;
    } else {
        const float x = acc / (float) HC;
        m.a[0].lo[row] = x / (1.0f + __expf(-x));
    }
}

namespace basalt::kernels::bench_a3b {
__global__ void __launch_bounds__(THREADS) gr_up_old_kernel(GrMulti m) {
    pdl_wait();
    __shared__ __align__(16) float lo[kFusedGrMaxT][LR];
    __shared__ float g[kFusedGrMaxT][HC][UPM_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int T = m.T;
    const int d0 = blockIdx.x * UPM_COLS;
    for (int i = t; i < T * LR; i += THREADS) lo[i / LR][i % LR] = m.a[i / LR].lo[i % LR];
    __syncthreads();
    for (int r = warp; r < HC * UPM_COLS; r += WARPS) {
        const int c = r / UPM_COLS, dd = r - c * UPM_COLS, i = c * N + d0 + dd;
        const uint4* w4 = reinterpret_cast<const uint4*>(m.a[0].w_up + (size_t) i * LR);
        const uint4 wa = __ldg(w4 + lane);
        const uint4 wb = lane < LR / 8 - 32 ? __ldg(w4 + 32 + lane) : make_uint4(0, 0, 0, 0);
        // the epilogue inputs of this lane's token, fetched while the dots run
        float rv = 0.0f, wn = 0.0f, rsc = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (lane < T) {
            const FusedGrArgs& a = m.a[lane];
            rv = a.R[i];
            wn = a.w_norm[i];
            rsc = a.rs[c];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float mine = 0.0f;
#pragma unroll
        for (int k = 0; k < kFusedGrMaxT; ++k) {
            if (k >= T) break;
            float acc = dot8(wa, lo[k] + lane * 8);
            if (lane < LR / 8 - 32) acc += dot8(wb, lo[k] + (32 + lane) * 8);
            acc = warp_sum(acc);
            if (lane == k) mine = acc;
        }
        if (lane < T) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[lane].R_out[i] = rv;
            }
            const float x = rv * wn * rsc;
            g[lane][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float s = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) s += g[k][c][col];
        m.a[k].mixed[d0 + col] = s / (float) HC;
    }
}
}  // namespace basalt::kernels::bench_a3b

int main(int argc, char** argv) {
    namespace bn = basalt::kernels::bench_a3b;
    const int iters = argc > 1 ? std::atoi(argv[1]) : 40;
    const int NL = 8;
    const int N = bn::N, D = bn::D, HC = bn::HC, LR = bn::LR;

    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    for (auto& w : h_down) w = basalt::kernels::bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = basalt::kernels::bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = basalt::kernels::bf16_from_f32(0.02f * nd(rng));
    std::vector<float> h_norm(D), h_R(D), h_bo(N), h_ip(HC);
    for (auto& x : h_norm) x = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);

    uint16_t* wd[NL];
    uint16_t* wu[NL];
    uint16_t* wi[NL];
    for (int i = 0; i < NL; ++i) {
        wd[i] = dalloc<uint16_t>(h_down.size());
        wu[i] = dalloc<uint16_t>(h_up.size());
        wi[i] = dalloc<uint16_t>(h_inj.size());
        ck(hipMemcpy(wd[i], h_down.data(), h_down.size() * 2, hipMemcpyHostToDevice), "cp");
        ck(hipMemcpy(wu[i], h_up.data(), h_up.size() * 2, hipMemcpyHostToDevice), "cp");
        ck(hipMemcpy(wi[i], h_inj.data(), h_inj.size() * 2, hipMemcpyHostToDevice), "cp");
    }
    float* d_norm = dalloc<float>(D);
    float* d_R = dalloc<float>(D);
    float* d_bo = dalloc<float>(N);
    float* d_ip = dalloc<float>(HC);
    float* d_Rout = dalloc<float>(D);
    float* d_lo = dalloc<float>(LR);
    float* d_rs = dalloc<float>(HC);
    float* d_inj = dalloc<float>(HC);
    float* d_mixed = dalloc<float>(N);
    float* d_xn = dalloc<float>(D);
    ck(hipMemcpy(d_norm, h_norm.data(), D * 4, hipMemcpyHostToDevice), "cp");
    ck(hipMemcpy(d_R, h_R.data(), D * 4, hipMemcpyHostToDevice), "cp");
    ck(hipMemcpy(d_bo, h_bo.data(), N * 4, hipMemcpyHostToDevice), "cp");
    ck(hipMemcpy(d_ip, h_ip.data(), HC * 4, hipMemcpyHostToDevice), "cp");

    basalt::kernels::FusedGrArgs a{};
    a.R = d_R; a.w_norm = d_norm; a.w_down = wd[0]; a.w_up = wu[0]; a.w_inject = wi[0];
    a.bo_prev = d_bo; a.inj_prev = d_ip; a.inject_out = d_inj; a.R_out = d_Rout;
    a.lo = d_lo; a.rs = d_rs; a.mixed = d_mixed;
    a.apply = 1;
    a.eps = 1e-6f;
    bn::GrMulti m{};
    m.a[0] = a;
    m.xn = d_xn;
    m.T = 1;

    hipStream_t st = nullptr;
    void* evict = nullptr;
    const size_t eb = (size_t) 256 << 20;
    ck(hipMalloc(&evict, eb), "evict");
    hipEvent_t e0, e1;
    ck(hipEventCreate(&e0), "ev");
    ck(hipEventCreate(&e1), "ev");

    auto timeit = [&](const char* name, auto&& fn) {
        for (int i = 0; i < 3; ++i) fn(i);
        ck(hipStreamSynchronize(st), "sync");
        std::vector<double> v;
        for (int i = 0; i < iters; ++i) {
            ck(hipMemsetAsync(evict, i & 0xff, eb, st), "flush");
            ck(hipEventRecord(e0, st), "rec");
            fn(i);
            ck(hipEventRecord(e1, st), "rec");
            ck(hipEventSynchronize(e1), "sync");
            float ms = 0;
            ck(hipEventElapsedTime(&ms, e0, e1), "el");
            v.push_back(ms * 1e3);
        }
        std::sort(v.begin(), v.end());
        std::printf("%-38s p50 %8.2f  p90 %8.2f  min %7.2f us\n", name, v[v.size() / 2], v[v.size() * 9 / 10],
                    v.front());
    };

    auto set_w = [&](int i) {
        m.a[0].w_down = wd[i % NL];
        m.a[0].w_up = wu[i % NL];
        m.a[0].w_inject = wi[i % NL];
    };

    std::printf("hc read, kA3b (embd %d, hc %d, lr %d), T=1, cold, %d iterations\n", N, HC, LR, iters);
    timeit("(calibration) empty kernel", [&](int) { empty_kernel<<<1, 32, 0, st>>>(); });
    timeit("whole read, kHcStaged (engine)", [&](int i) { set_w(i); bn::launch_multi(m, bn::kHcStaged, st, nullptr, 0); });
    timeit("whole read, kHcPlain", [&](int i) { set_w(i); bn::launch_multi(m, bn::kHcPlain, st, nullptr, 0); });
    timeit("whole read, kHcSplit", [&](int i) { set_w(i); bn::launch_multi(m, bn::kHcSplit, st, nullptr, 0); });

    const unsigned dnb = (unsigned) ((LR + HC) + bn::WARPS - 1) / bn::WARPS;
    const size_t smem = (size_t) 2 * bn::H_TILE * sizeof(float);
    timeit("down multi (kHcSplit: N floats smem)", [&](int i) {
        set_w(i);
        bn::gr_down_multi_kernel<bn::N><<<dim3(bn::DOWN_BLOCKS + 1), bn::THREADS, (size_t) bn::N * sizeof(float), st>>>(
            m);
    });
    timeit("norm split (grid 1x4)", [&](int i) {
        (void) i;
        bn::gr_norm_split_kernel<<<dim3(1u, (unsigned) HC), bn::THREADS, 0, st>>>(m);
    });
    timeit("down staged 8 warps/block (33 blocks)", [&](int i) {
        set_w(i);
        bn::launch_staged<basalt::kernels::kFusedGrMaxT, 8>(3, m, dim3((unsigned) (LR / 8 + 1)), smem, st);
    });
    timeit("down staged 4 warps/block (65 blocks)", [&](int i) {
        set_w(i);
        bn::launch_staged<basalt::kernels::kFusedGrMaxT, 4>(3, m, dim3((unsigned) (LR / 4 + 1)), smem, st);
    });
    timeit("down staged 2 warps/block (129 blocks)", [&](int i) {
        set_w(i);
        bn::launch_staged<basalt::kernels::kFusedGrMaxT, 2>(3, m, dim3((unsigned) (LR / 2 + 1)), smem, st);
    });
    timeit("down reg (33 blocks, 8 warps, kein LDS)", [&](int i) {
        set_w(i);
        gr_down_reg_kernel<8><<<dim3((unsigned) (LR / 8 + 1)), 256, 0, st>>>(m);
    });
    timeit("down reg (65 blocks, 4 warps, kein LDS)", [&](int i) {
        set_w(i);
        gr_down_reg_kernel<4><<<dim3((unsigned) (LR / 4 + 1)), 128, 0, st>>>(m);
    });
    timeit("down reg (129 blocks, 2 warps, kein LDS)", [&](int i) {
        set_w(i);
        gr_down_reg_kernel<2><<<dim3((unsigned) (LR / 2 + 1)), 64, 0, st>>>(m);
    });
    timeit("up multi (UPM_BLOCKS)", [&](int i) {
        set_w(i);
        bn::gr_up_multi_kernel<<<dim3(bn::UPM_BLOCKS), bn::THREADS, 0, st>>>(m);
    });
    std::vector<float> ref_lo, ref_inj, ref_mix;
    // Bitvergleich der up-Projektion: der Kernel vor der Epilog-Umstellung gegen den heutigen
    {
        set_w(0);
        std::vector<float> mix_old, mix_new;
        for (int v = 0; v < 2; ++v) {
            ck(hipMemset(d_mixed, 0, N * 4), "memset");
            bn::launch_multi(m, bn::kHcSplit, st, nullptr, 0);   // norm + down
            if (v == 0) bn::gr_up_old_kernel<<<dim3((unsigned) bn::UPM_BLOCKS), bn::THREADS, 0, st>>>(m);
            else bn::gr_up_multi_kernel<<<dim3((unsigned) bn::UPM_BLOCKS), bn::THREADS, 0, st>>>(m);
            ck(hipStreamSynchronize(st), "sync");
            std::vector<float> mix(N);
            ck(hipMemcpy(mix.data(), d_mixed, N * 4, hipMemcpyDeviceToHost), "d2h");
            if (v == 0) mix_old = mix; else mix_new = mix;
        }
        int bad = 0;
        for (int i = 0; i < N; ++i) bad += std::memcmp(&mix_old[i], &mix_new[i], 4) != 0;
        std::printf("up-Projektion alt vs neu (mixed): %d von %d %s\n", bad, N, bad == 0 ? "-> bitgleich" : "-> WEICHT AB");
    }

    // Bitvergleich des ganzen Reads: kHcPlain (die Referenz des Selftests) gegen kHcSplit (Down ohne Staging)
    {
        set_w(0);
        std::vector<int> bad(3, 0);
        for (int v : {bn::kHcPlain, bn::kHcSplit}) {
            ck(hipMemset(d_lo, 0, LR * 4), "memset");
            ck(hipMemset(d_inj, 0, HC * 4), "memset");
            ck(hipMemset(d_mixed, 0, N * 4), "memset");
            bn::launch_multi(m, v, st, nullptr, 0);
            ck(hipStreamSynchronize(st), "sync");
            std::vector<float> lo(LR), inj(HC), mix(N);
            ck(hipMemcpy(lo.data(), d_lo, LR * 4, hipMemcpyDeviceToHost), "d2h");
            ck(hipMemcpy(inj.data(), d_inj, HC * 4, hipMemcpyDeviceToHost), "d2h");
            ck(hipMemcpy(mix.data(), d_mixed, N * 4, hipMemcpyDeviceToHost), "d2h");
            if (v == bn::kHcPlain) { ref_lo = lo; ref_inj = inj; ref_mix = mix; }
            else {
                for (int i = 0; i < LR; ++i) bad[0] += std::memcmp(&ref_lo[i], &lo[i], 4) != 0;
                for (int i = 0; i < HC; ++i) bad[1] += std::memcmp(&ref_inj[i], &inj[i], 4) != 0;
                for (int i = 0; i < N; ++i) bad[2] += std::memcmp(&ref_mix[i], &mix[i], 4) != 0;
            }
        }
        std::printf("whole read kHcSplit vs kHcPlain: lo %d/%d, inject %d/%d, mixed %d/%d %s\n", bad[0], LR, bad[1], HC,
                    bad[2], N, (bad[0] + bad[1] + bad[2]) == 0 ? "-> bitgleich" : "-> WEICHT AB");
    }

    // Bitvergleich der down-Ausgaenge (lo, inject_out): gestagter Produktionskernel gegen die Reg-Variante
    {
        set_w(0);
        bn::launch_multi(m, bn::kHcStaged, st, nullptr, 0);
        ck(hipStreamSynchronize(st), "sync");
        std::vector<float> lo_a(LR), inj_a(HC);
        ck(hipMemcpy(lo_a.data(), d_lo, LR * 4, hipMemcpyDeviceToHost), "d2h");
        ck(hipMemcpy(inj_a.data(), d_inj, HC * 4, hipMemcpyDeviceToHost), "d2h");
        for (int wpb : {8, 4, 2}) {
            ck(hipMemset(d_lo, 0, LR * 4), "memset");
            ck(hipMemset(d_inj, 0, HC * 4), "memset");
            if (wpb == 8) gr_down_reg_kernel<8><<<dim3((unsigned) (LR / 8 + 1)), 256, 0, st>>>(m);
            else if (wpb == 4) gr_down_reg_kernel<4><<<dim3((unsigned) (LR / 4 + 1)), 128, 0, st>>>(m);
            else gr_down_reg_kernel<2><<<dim3((unsigned) (LR / 2 + 1)), 64, 0, st>>>(m);
            ck(hipStreamSynchronize(st), "sync");
            std::vector<float> lo_b(LR), inj_b(HC);
            ck(hipMemcpy(lo_b.data(), d_lo, LR * 4, hipMemcpyDeviceToHost), "d2h");
            ck(hipMemcpy(inj_b.data(), d_inj, HC * 4, hipMemcpyDeviceToHost), "d2h");
            int bad = 0;
            for (int i = 0; i < LR; ++i) bad += std::memcmp(&lo_a[i], &lo_b[i], 4) != 0;
            for (int i = 0; i < HC; ++i) bad += std::memcmp(&inj_a[i], &inj_b[i], 4) != 0;
            std::printf("down reg, %d warps/block: %s (%d von %d Werten verschieden)\n", wpb,
                        bad == 0 ? "bitgleich zum gestagten Kernel" : "WEICHT AB", bad, LR + HC);
        }
    }
    return 0;
}
