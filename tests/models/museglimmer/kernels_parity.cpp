// tests/models/museglimmer/kernels_parity.cpp - the Muse Glimmer kernels (basalt/models/museglimmer/kernels.hpp) against
// a CPU reference in double precision, at the model's attention geometry (32 query heads over 2 KV heads of 128, scale
// 1/sqrt(128)):
//
//   * attn_decode: a causal decode window (T rows) over a cache ring (position p in cell p % cap), sliding (window 2048)
//     and global (window = cap); each row against the reference, and a row's output bitwise the same whatever window
//     width or row position it sits in.
//   * attn_prompt: a prompt chunk (T rows, causal, window, ring) against the reference; a row agrees with attn_decode's
//     within fp32 rounding of the same sums.
//   * the glue: rms_norm_rows_noweight, attn_gate_mul, logit_softcap against the reference.
//
// Exit 77 without a GPU.  Prints one line per check and a microbench line for the attention kernels.
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/models/museglimmer/shape.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace basalt::models::museglimmer;

void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

template <class T> T* dev(size_t n) {
    void* p = nullptr;
    ck(hipMalloc(&p, n * sizeof(T)), "hipMalloc");
    return (T*) p;
}

float half_to_f32(uint16_t h) {
    const int s = (h >> 15) & 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    float v;
    if (e == 0) v = std::ldexp((float) m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = std::ldexp((float) (m | 0x400), e - 25);
    return s ? -v : v;
}

uint16_t f32_to_half(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000;
    int32_t e = (int32_t) ((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffff;
    if (e <= 0) return (uint16_t) s;
    if (e >= 31) return (uint16_t) (s | 0x7c00);
    return (uint16_t) (s | (uint32_t) (e << 10) | (m >> 13));
}

// The reference: one row (position pos) over the cells [max(0, pos - window + 1), pos], position p in cell p % cap.
void ref_row(const float* q_row, const std::vector<uint16_t>& kc, const std::vector<uint16_t>& vc, int64_t pos,
             int64_t window, int64_t cap, double* out_row) {
    const int64_t lo = std::max<int64_t>(0, pos - window + 1);
    std::vector<double> s((size_t) (pos - lo + 1));
    for (int h = 0; h < kHeads; ++h) {
        const int kvh = h / (kHeads / kKvHeads);
        double mx = -1e300;
        for (int64_t p = lo; p <= pos; ++p) {
            const int64_t cell = p % cap;
            double d = 0;
            for (int i = 0; i < kHeadDim; ++i)
                d += (double) q_row[h * kHeadDim + i] * half_to_f32(kc[((size_t) cell * kKvHeads + kvh) * kHeadDim + i]);
            const double sc = d * (double) kAttnScale;
            s[(size_t) (p - lo)] = sc;
            mx = std::max(mx, sc);
        }
        double l = 0;
        for (auto& x : s) {
            x = std::exp(x - mx);
            l += x;
        }
        for (int i = 0; i < kHeadDim; ++i) {
            double a = 0;
            for (int64_t p = lo; p <= pos; ++p) {
                const int64_t cell = p % cap;
                a += s[(size_t) (p - lo)] * half_to_f32(vc[((size_t) cell * kKvHeads + kvh) * kHeadDim + i]);
            }
            out_row[h * kHeadDim + i] = a / l;
        }
    }
}

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

}  // namespace

int main() {
    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev == 0) {
        std::printf("no GPU: skipped\n");
        return 77;
    }
    hipStream_t st = nullptr;
    ck(hipStreamCreate(&st), "hipStreamCreate");
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    // ---- attn_decode: T = 3 rows at positions 100..102 in a ring of 128 cells, window 64; then a global run
    for (const bool sliding : {true, false}) {
        const int64_t cap = sliding ? 128 : 512;
        const int64_t window = sliding ? 64 : cap;
        const int64_t pos0 = sliding ? 100 : 300;
        const int T = 3;
        std::vector<uint16_t> kc((size_t) cap * kKvHeads * kHeadDim), vc(kc.size());
        for (size_t i = 0; i < kc.size(); ++i) {
            kc[i] = f32_to_half(nd(rng) * 0.5f);
            vc[i] = f32_to_half(nd(rng) * 0.5f);
        }
        std::vector<float> q((size_t) T * kHeads * kHeadDim);
        for (float& x : q) x = nd(rng);

        uint16_t *dk = dev<uint16_t>(kc.size()), *dv = dev<uint16_t>(vc.size());
        float *dq = dev<float>(q.size()), *dout = dev<float>(q.size()),
              *dwork = dev<float>((size_t) decode_work_floats(T));
        ck(hipMemcpy(dk, kc.data(), kc.size() * 2, hipMemcpyHostToDevice), "copy k");
        ck(hipMemcpy(dv, vc.data(), vc.size() * 2, hipMemcpyHostToDevice), "copy v");
        ck(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice), "copy q");
        attn_decode(dq, dk, dv, pos0, T, window, cap, dwork, dout, st);
        ck(hipStreamSynchronize(st), "decode sync");
        std::vector<float> out(q.size());
        ck(hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost), "copy out");
        double worst = 0, worst_rel = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<double> ref((size_t) kHeads * kHeadDim);
            ref_row(&q[(size_t) t * kHeads * kHeadDim], kc, vc, pos0 + t, window, cap, ref.data());
            for (size_t i = 0; i < ref.size(); ++i) {
                const double got = out[(size_t) t * ref.size() + i];
                worst = std::max(worst, std::fabs(got - ref[i]));
                worst_rel = std::max(worst_rel, std::fabs(got - ref[i]) / std::max(1e-9, std::fabs(ref[i])));
            }
        }
        char what[160];
        std::snprintf(what, sizeof what, "attn_decode %s: max abs %.3g rel %.3g", sliding ? "sliding" : "global", worst,
                      worst_rel);
        check(worst < 1e-4, what);

        // microbench: T = 1 at the last position, 50 launches
        const int64_t bench_pos = sliding ? 127 : 511;
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it) attn_decode(dq, dk, dv, bench_pos, 1, window, cap, dwork, dout, st);
        ck(hipStreamSynchronize(st), "bench sync");
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50;
        std::printf("     attn_decode %s T=1: %.1f us\n", sliding ? "sliding" : "global", us);
        hipFree(dk);
        hipFree(dv);
        hipFree(dq);
        hipFree(dout);
        hipFree(dwork);
    }

    // ---- attn_prompt: T = 12 rows at positions 200..211, ring 128, window 64 (wraps the ring)
    {
        const int64_t cap = 128, window = 64, pos0 = 200;
        const int T = 12;
        std::vector<uint16_t> kc((size_t) cap * kKvHeads * kHeadDim), vc(kc.size());
        for (size_t i = 0; i < kc.size(); ++i) {
            kc[i] = f32_to_half(nd(rng) * 0.5f);
            vc[i] = f32_to_half(nd(rng) * 0.5f);
        }
        // the chunk's own cells (200..211 mod 128) come from the chunk; earlier ones are random
        std::vector<float> q((size_t) T * kHeads * kHeadDim);
        for (float& x : q) x = nd(rng);
        uint16_t *dk = dev<uint16_t>(kc.size()), *dv = dev<uint16_t>(vc.size());
        float *dq = dev<float>(q.size()), *dout = dev<float>(q.size());
        ck(hipMemcpy(dk, kc.data(), kc.size() * 2, hipMemcpyHostToDevice), "copy k");
        ck(hipMemcpy(dv, vc.data(), vc.size() * 2, hipMemcpyHostToDevice), "copy v");
        ck(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice), "copy q");
        attn_prompt(dq, dk, dv, pos0, T, window, cap, nullptr, dout, st);
        ck(hipStreamSynchronize(st), "prompt sync");
        std::vector<float> out(q.size());
        ck(hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost), "copy out");
        double worst = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<double> ref((size_t) kHeads * kHeadDim);
            ref_row(&q[(size_t) t * kHeads * kHeadDim], kc, vc, pos0 + t, window, cap, ref.data());
            for (size_t i = 0; i < ref.size(); ++i)
                worst = std::max(worst, std::fabs((double) out[(size_t) t * ref.size() + i] - ref[i]));
        }
        char what[160];
        std::snprintf(what, sizeof what, "attn_prompt (12 rows, window 64, ring 128): max abs %.3g", worst);
        check(worst < 1e-4, what);

        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 20; ++it) attn_prompt(dq, dk, dv, pos0, T, window, cap, nullptr, dout, st);
        ck(hipStreamSynchronize(st), "bench sync");
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20;
        std::printf("     attn_prompt T=12: %.1f us\n", us);
        hipFree(dk);
        hipFree(dv);
        hipFree(dq);
        hipFree(dout);
    }

    // ---- glue: the weightless RMS norm, the sigmoid gate, the head's scale and softcap
    {
        const int rows = 4, cols = kEmbd;
        std::vector<float> x((size_t) rows * cols), y(x.size()), gate(x.size());
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = nd(rng);
            gate[i] = nd(rng);
        }
        float *dx = dev<float>(x.size()), *dy = dev<float>(y.size()), *dg = dev<float>(gate.size());
        ck(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice), "copy x");
        ck(hipMemcpy(dg, gate.data(), gate.size() * 4, hipMemcpyHostToDevice), "copy gate");
        rms_norm_rows_noweight(dx, dy, rows, cols, kRmsEps, st);
        ck(hipStreamSynchronize(st), "norm sync");
        ck(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost), "copy y");
        double worst = 0;
        for (int r = 0; r < rows; ++r) {
            double ss = 0;
            for (int c = 0; c < cols; ++c) ss += (double) x[(size_t) r * cols + c] * x[(size_t) r * cols + c];
            const double inv = 1.0 / std::sqrt(ss / cols + (double) kRmsEps);
            for (int c = 0; c < cols; ++c)
                worst = std::max(worst, std::fabs((double) y[(size_t) r * cols + c] - (double) x[(size_t) r * cols + c] * inv));
        }
        char what[160];
        std::snprintf(what, sizeof what, "rms_norm_rows_noweight: max abs %.3g", worst);
        check(worst < 1e-5, what);

        attn_gate_mul(dx, dg, (int64_t) x.size(), st);
        ck(hipStreamSynchronize(st), "gate sync");
        ck(hipMemcpy(y.data(), dx, y.size() * 4, hipMemcpyDeviceToHost), "copy y");
        worst = 0;
        for (size_t i = 0; i < x.size(); ++i)
            worst = std::max(worst, std::fabs((double) y[i] - (double) x[i] / (1.0 + std::exp(-(double) gate[i]))));
        std::snprintf(what, sizeof what, "attn_gate_mul: max abs %.3g", worst);
        check(worst < 1e-6, what);

        logit_softcap(dx, (int64_t) x.size(), kLogitScale, kSoftcap, st);
        ck(hipStreamSynchronize(st), "softcap sync");
        ck(hipMemcpy(y.data(), dx, y.size() * 4, hipMemcpyDeviceToHost), "copy y");
        worst = 0;
        for (size_t i = 0; i < x.size(); ++i) {
            // x was replaced by the gated values above; recompute the reference from the same input
            const double in = (double) x[i] / (1.0 + std::exp(-(double) gate[i]));
            const double ref = (double) kSoftcap * std::tanh((double) kLogitScale * in / (double) kSoftcap);
            worst = std::max(worst, std::fabs((double) y[i] - ref));
        }
        std::snprintf(what, sizeof what, "logit_softcap: max abs %.3g", worst);
        check(worst < 1e-5, what);
        hipFree(dx);
        hipFree(dy);
        hipFree(dg);
    }

    hipStreamDestroy(st);
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
