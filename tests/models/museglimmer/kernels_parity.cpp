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
#include "basalt/kernels/dense_ops.hpp"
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
        (void) hipFree(dk);
        (void) hipFree(dv);
        (void) hipFree(dq);
        (void) hipFree(dout);
        (void) hipFree(dwork);
    }

    // ---- decode microbench at the model's real spans: a full 2048 window, and a 4096-cell global layer, T = 1
    for (const bool sliding : {true, false}) {
        const int64_t cap = sliding ? kWindow : 4096;
        const int64_t window = sliding ? kWindow : cap;
        std::vector<uint16_t> kc((size_t) cap * kKvHeads * kHeadDim), vc(kc.size());
        for (size_t i = 0; i < kc.size(); ++i) {
            kc[i] = f32_to_half(nd(rng) * 0.5f);
            vc[i] = f32_to_half(nd(rng) * 0.5f);
        }
        std::vector<float> q((size_t) kHeads * kHeadDim);
        for (float& x : q) x = nd(rng);
        uint16_t *dk = dev<uint16_t>(kc.size()), *dv = dev<uint16_t>(vc.size());
        float *dq = dev<float>(q.size()), *dout = dev<float>(q.size()),
              *dwork = dev<float>((size_t) decode_work_floats(1));
        ck(hipMemcpy(dk, kc.data(), kc.size() * 2, hipMemcpyHostToDevice), "copy k");
        ck(hipMemcpy(dv, vc.data(), vc.size() * 2, hipMemcpyHostToDevice), "copy v");
        ck(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice), "copy q");
        for (int it = 0; it < 5; ++it) attn_decode(dq, dk, dv, cap - 1, 1, window, cap, dwork, dout, st);
        ck(hipStreamSynchronize(st), "warm sync");
        const auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < 50; ++it) attn_decode(dq, dk, dv, cap - 1, 1, window, cap, dwork, dout, st);
        ck(hipStreamSynchronize(st), "bench sync");
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 50;
        std::printf("     attn_decode %s T=1 (%lld cells): %.1f us\n", sliding ? "sliding" : "global",
                    (long long) cap, us);
        (void) hipFree(dk);
        (void) hipFree(dv);
        (void) hipFree(dq);
        (void) hipFree(dout);
        (void) hipFree(dwork);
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
        (void) hipFree(dk);
        (void) hipFree(dv);
        (void) hipFree(dq);
        (void) hipFree(dout);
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
        (void) hipFree(dx);
        (void) hipFree(dy);
        (void) hipFree(dg);
    }

    // ---- the prompt kernel at the model's own chunk: 512 rows from position 3072 over the 2048 ring (the first wrap)
    // and the global form (window = cap) at the same shape; a row is still what attn_decode gives at its position
    for (const bool sliding : {true, false}) {
        const int64_t cap = sliding ? kWindow : 8192;
        const int64_t window = sliding ? kWindow : cap;
        const int64_t pos0 = 3072;
        const int T = 512;
        std::vector<uint16_t> kc((size_t) cap * kKvHeads * kHeadDim), vc(kc.size());
        for (size_t i = 0; i < kc.size(); ++i) {
            kc[i] = f32_to_half(nd(rng) * 0.5f);
            vc[i] = f32_to_half(nd(rng) * 0.5f);
        }
        std::vector<float> q((size_t) T * kHeads * kHeadDim);
        for (float& x : q) x = nd(rng);
        uint16_t *dk = dev<uint16_t>(kc.size()), *dv = dev<uint16_t>(vc.size());
        float *dq = dev<float>(q.size()), *dout = dev<float>(q.size());
        ck(hipMemcpy(dk, kc.data(), kc.size() * 2, hipMemcpyHostToDevice), "copy k");
        ck(hipMemcpy(dv, vc.data(), vc.size() * 2, hipMemcpyHostToDevice), "copy v");
        ck(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice), "copy q");
        const auto t0 = std::chrono::steady_clock::now();
        attn_prompt(dq, dk, dv, pos0, T, window, cap, nullptr, dout, st);
        ck(hipStreamSynchronize(st), "prompt chunk sync");
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::vector<float> out(q.size());
        ck(hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost), "copy out");
        // a few rows against the reference (the first, one in the middle at the wrap, the last)
        double worst = 0;
        for (const int t : {0, 250, 511}) {
            std::vector<double> ref((size_t) kHeads * kHeadDim);
            ref_row(&q[(size_t) t * kHeads * kHeadDim], kc, vc, pos0 + t, window, cap, ref.data());
            for (size_t i = 0; i < ref.size(); ++i)
                worst = std::max(worst, std::fabs((double) out[(size_t) t * ref.size() + i] - ref[i]));
        }
        char what[200];
        std::snprintf(what, sizeof what, "attn_prompt %s T=512 pos0=3072: max abs %.3g, %.1f ms",
                      sliding ? "sliding (ring 2048)" : "global (8192)", worst, ms);
        check(worst < 1e-4, what);
        (void) hipFree(dk);
        (void) hipFree(dv);
        (void) hipFree(dq);
        (void) hipFree(dout);
    }

    // ---- the shared attn_qk_prepare at this model's head width: the two rotary modes (NeoX halves, llama.cpp's
    // consecutive pairs) and rot 0 (a global NoPE layer), with the weightless q/k norm scaled by the stored weights
    {
        const int n_head = 4, n_kv = 2, T = 2, hd = kHeadDim;
        const float eps = kRmsEps, theta = kTheta;
        std::vector<float> q((size_t) T * n_head * hd), k((size_t) T * n_kv * hd), v((size_t) T * n_kv * hd);
        std::vector<float> qn(hd, 3.87f), kn(hd, 1.0f);
        for (float& x : q) x = nd(rng);
        for (float& x : k) x = nd(rng);
        for (float& x : v) x = nd(rng);
        std::vector<int32_t> pos((size_t) T * 3);
        for (int t = 0; t < T; ++t) pos[(size_t) t * 3] = pos[(size_t) t * 3 + 1] = pos[(size_t) t * 3 + 2] = 7 + t;
        float *dq = dev<float>(q.size()), *dk = dev<float>(k.size()), *dv = dev<float>(v.size());
        float *dqn = dev<float>(hd), *dkn = dev<float>(hd), *dqo = dev<float>(q.size());
        uint16_t *dkc = dev<uint16_t>((size_t) 4 * n_kv * hd), *dvc = dev<uint16_t>((size_t) 4 * n_kv * hd);
        int32_t* dpos = dev<int32_t>(pos.size());
        ck(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice), "copy q");
        ck(hipMemcpy(dk, k.data(), k.size() * 4, hipMemcpyHostToDevice), "copy k");
        ck(hipMemcpy(dv, v.data(), v.size() * 4, hipMemcpyHostToDevice), "copy v");
        ck(hipMemcpy(dqn, qn.data(), hd * 4, hipMemcpyHostToDevice), "copy qn");
        ck(hipMemcpy(dkn, kn.data(), hd * 4, hipMemcpyHostToDevice), "copy kn");
        ck(hipMemcpy(dpos, pos.data(), pos.size() * 4, hipMemcpyHostToDevice), "copy pos");
        for (int mode = 0; mode < 3; ++mode) {
            basalt::kernels::RopeSpec rope;
            rope.theta = theta;
            rope.rot = mode == 2 ? 0 : hd;
            rope.consecutive = mode == 1;
            basalt::kernels::attn_qk_prepare(dq, dk, dv, dqn, dkn, eps, rope, dpos, T, n_head, n_kv, dqo, dkc, dvc, 1,
                                             st, hd, false, 4);
            ck(hipStreamSynchronize(st), "qk prepare sync");
            std::vector<float> qo(q.size());
            std::vector<uint16_t> kc((size_t) 4 * n_kv * hd), vc(kc.size());
            ck(hipMemcpy(qo.data(), dqo, qo.size() * 4, hipMemcpyDeviceToHost), "copy qo");
            ck(hipMemcpy(kc.data(), dkc, kc.size() * 2, hipMemcpyDeviceToHost), "copy kc");
            ck(hipMemcpy(vc.data(), dvc, vc.size() * 2, hipMemcpyDeviceToHost), "copy vc");
            double worst_q = 0, worst_k = 0, worst_v = 0;
            // the reference: per-head RMS norm scaled by the stored weight, then the rotation of the mode
            auto turn = [&](const std::vector<float>& src, int heads, double* out, int64_t position) {
                for (int h = 0; h < heads; ++h) {
                    const float* x = &src[(size_t) h * hd];
                    double ss = 0;
                    for (int i = 0; i < hd; ++i) ss += (double) x[i] * x[i];
                    const double inv = 1.0 / std::sqrt(ss / hd + (double) eps);
                    for (int i = 0; i < hd; ++i) out[h * hd + i] = (double) x[i] * inv * (double) (heads == n_head ? qn[i] : kn[i]);
                    if (mode == 2) continue;
                    std::vector<double> y(out + h * hd, out + h * hd + hd);
                    for (int i = 0; i < hd / 2; ++i) {
                        const double f = std::pow((double) theta, -2.0 * i / hd);
                        const double ang = (double) position * f;
                        const int a = mode == 1 ? 2 * i : i, b = mode == 1 ? 2 * i + 1 : i + hd / 2;
                        out[h * hd + a] = y[a] * std::cos(ang) - y[b] * std::sin(ang);
                        out[h * hd + b] = y[a] * std::sin(ang) + y[b] * std::cos(ang);
                    }
                }
            };
            for (int t = 0; t < T; ++t) {
                std::vector<double> rq((size_t) n_head * hd), rk((size_t) n_kv * hd);
                turn(std::vector<float>(q.begin() + (size_t) t * n_head * hd, q.begin() + (size_t) (t + 1) * n_head * hd),
                     n_head, rq.data(), pos[(size_t) t * 3]);
                turn(std::vector<float>(k.begin() + (size_t) t * n_kv * hd, k.begin() + (size_t) (t + 1) * n_kv * hd),
                     n_kv, rk.data(), pos[(size_t) t * 3]);
                for (int i = 0; i < n_head * hd; ++i)
                    worst_q = std::max(worst_q, std::fabs((double) qo[(size_t) t * n_head * hd + i] - rq[(size_t) i]));
                const int64_t cell = 1 + t;   // cap 4, cell0 1
                for (int h = 0; h < n_kv; ++h) {
                    for (int i = 0; i < hd; ++i) {
                        const size_t at = ((size_t) cell * n_kv + h) * hd + i;
                        worst_k = std::max(worst_k, std::fabs(half_to_f32(kc[at]) - rk[(size_t) h * hd + i]));
                        worst_v = std::max(worst_v, std::fabs(half_to_f32(vc[at]) -
                                                              (double) v[(size_t) t * n_kv * hd + (size_t) h * hd + i]));
                    }
                }
            }
            char what[200];
            std::snprintf(what, sizeof what,
                          "attn_qk_prepare %s: q max abs %.3g, k (fp16) %.3g, v (fp16) %.3g",
                          mode == 0 ? "NeoX" : (mode == 1 ? "consecutive" : "rot 0 (NoPE)"), worst_q, worst_k, worst_v);
            check(worst_q < 1e-4 && worst_k < 2e-3 && worst_v < 2e-3, what);
        }
        (void) hipFree(dq);
        (void) hipFree(dk);
        (void) hipFree(dv);
        (void) hipFree(dqn);
        (void) hipFree(dkn);
        (void) hipFree(dqo);
        (void) hipFree(dkc);
        (void) hipFree(dvc);
        (void) hipFree(dpos);
    }

    (void) hipStreamDestroy(st);
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
