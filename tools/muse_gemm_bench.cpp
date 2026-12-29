// tools/muse_gemm_bench.cpp - the dense prompt projections of one Muse Glimmer layer on random data, without a model:
// the FP32 path (Gemm::native, the reference) against the FP16 path (Gemm::native_h), per projection.
// usage: muse_gemm_bench [T ...]   (default 171 512)
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/models/museglimmer/prefill/gemm.hpp"

namespace {

void ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

struct Proj { const char* name; int type; int64_t N, K; };

// types and shapes of the pack: 11 = Q3_K, 12 = Q4_K, 13 = Q5_K
const Proj kProj[] = {
    {"attn_q", 11, 4096, 6656},    {"attn_gate", 11, 4096, 6656}, {"attn_k", 11, 256, 6656},
    {"attn_v", 13, 256, 6656},     {"attn_output", 12, 6656, 4096}, {"ffn_gate", 11, 19968, 6656},
    {"ffn_up", 11, 19968, 6656},   {"ffn_down", 13, 6656, 19968},
};

// random GGUF blocks with a fixed small scale (d, and dmin for Q4_K/Q5_K), so every value is finite
void* random_blocks(int type, int64_t N, int64_t K, std::mt19937& rng) {
    const size_t bb = type == 11 ? 110 : type == 12 ? 144 : 176;
    const size_t bytes = (size_t) (N * (K / 256)) * bb;
    std::vector<uint8_t> h(bytes);
    for (auto& b : h) b = (uint8_t) rng();
    const uint16_t scale = 0x1C00;   // 2^-8
    for (size_t o = 0; o < bytes; o += bb) {
        if (type == 11) std::memcpy(&h[o + 108], &scale, 2);
        else {
            std::memcpy(&h[o], &scale, 2);
            std::memcpy(&h[o + 2], &scale, 2);
        }
    }
    void* d = nullptr;
    ok(hipMalloc(&d, bytes), "hipMalloc weights");
    ok(hipMemcpy(d, h.data(), bytes, hipMemcpyHostToDevice), "upload weights");
    return d;
}

template <typename F>
float timed(hipStream_t s, hipEvent_t a, hipEvent_t b, F&& f) {
    ok(hipEventRecord(a, s), "event");
    f();
    ok(hipEventRecord(b, s), "event");
    ok(hipEventSynchronize(b), "sync");
    float ms = 0;
    ok(hipEventElapsedTime(&ms, a, b), "elapsed");
    return ms;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
    std::vector<int64_t> Ts;
    for (int i = 1; i < argc; ++i) Ts.push_back(std::atoll(argv[i]));
    if (Ts.empty()) Ts = {171, 512};

    hipStream_t s;
    ok(hipStreamCreate(&s), "stream");
    basalt::models::museglimmer::prefill::Gemm g;
    std::string err;
    if (!g.init(s, 32ll << 20, err)) { std::fprintf(stderr, "%s\n", err.c_str()); return 1; }
    hipEvent_t a, b;
    ok(hipEventCreate(&a), "event");
    ok(hipEventCreate(&b), "event");
    std::mt19937 rng(47);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    for (const int64_t T : Ts) {
        std::printf("\nT=%lld (ms, median of 5)\n%-12s %8s %8s %8s %10s %10s\n", (long long) T, "proj", "dequant",
                    "f32", "f16", "rel_rms", "max/rms");
        float sum_dq = 0, sum_f32 = 0, sum_f16 = 0;
        for (const Proj& p : kProj) {
            void* W = random_blocks(p.type, p.N, p.K, rng);
            std::vector<float> hx((size_t) (T * p.K));
            for (auto& v : hx) v = nd(rng);
            std::vector<uint16_t> hx16(hx.size());
            for (size_t i = 0; i < hx.size(); ++i) {
                const _Float16 h = (_Float16) hx[i];
                std::memcpy(&hx16[i], &h, 2);
            }
            float *X, *Yr, *Yh;
            uint16_t* X16;
            ok(hipMalloc(&X, hx.size() * 4), "X");
            ok(hipMalloc(&X16, hx16.size() * 2), "X16");
            ok(hipMalloc(&Yr, (size_t) (T * p.N) * 4), "Yref");
            ok(hipMalloc(&Yh, (size_t) (T * p.N) * 4), "Y16");
            ok(hipMemcpy(X, hx.data(), hx.size() * 4, hipMemcpyHostToDevice), "upload X");
            ok(hipMemcpy(X16, hx16.data(), hx16.size() * 2, hipMemcpyHostToDevice), "upload X16");

            const int64_t rows_max = std::min<int64_t>(p.N, g.scratch_elems() / p.K);
            auto dq = [&] {
                for (int64_t n0 = 0; n0 < p.N; n0 += rows_max)
                    basalt::kernels::dequant_f16(p.type, W, n0, std::min<int64_t>(rows_max, p.N - n0), p.K,
                                                 g.scratch(), s);
            };
            // the reference takes the same rounded activations, so the difference is the GEMM's own
            auto f32 = [&] { g.native(X16, p.type, W, Yr, T, p.N, p.K, p.N, 0.0f); };
            auto f16 = [&] { g.native_h(X, p.type, W, Yh, T, p.N, p.K); };
            dq(); f32(); f16();   // warm-up
            std::vector<float> td, t32, t16;
            for (int r = 0; r < 5; ++r) {   // interleaved: the clock moves under the 110 W cap
                td.push_back(timed(s, a, b, dq));
                t32.push_back(timed(s, a, b, f32));
                t16.push_back(timed(s, a, b, f16));
            }
            std::vector<float> hr((size_t) (T * p.N)), hh(hr.size());
            ok(hipMemcpy(hr.data(), Yr, hr.size() * 4, hipMemcpyDeviceToHost), "read Yref");
            ok(hipMemcpy(hh.data(), Yh, hh.size() * 4, hipMemcpyDeviceToHost), "read Y16");
            double se = 0, sr = 0, mx = 0;
            for (size_t i = 0; i < hr.size(); ++i) {
                const double d = (double) hh[i] - hr[i];
                se += d * d;
                sr += (double) hr[i] * hr[i];
                if (!(std::fabs(d) <= mx)) mx = std::fabs(d);   // keeps a NaN
            }
            std::printf("%-12s %8.2f %8.2f %8.2f %10.2e %10.2e\n", p.name, median(td), median(t32), median(t16),
                        std::sqrt(se / sr), mx / std::sqrt(sr / (double) hr.size()));
            sum_dq += median(td);
            sum_f32 += median(t32);
            sum_f16 += median(t16);
            ok(hipFree(W), "free"); ok(hipFree(X), "free"); ok(hipFree(X16), "free");
            ok(hipFree(Yr), "free"); ok(hipFree(Yh), "free");
        }
        std::printf("%-12s %8.2f %8.2f %8.2f\n", "layer", sum_dq, sum_f32, sum_f16);
        std::printf("52 layers, projections only: f32 %.1f tok/s, f16 %.1f tok/s (dequant is included in both)\n",
                    T / (52e-3 * sum_f32), T / (52e-3 * sum_f16));
    }
    return 0;
}
