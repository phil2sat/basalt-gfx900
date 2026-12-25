// tests/models/qwen4exp/kernels/hc8_parity.cpp - the reads and products that take a hyper-connection matrix held only as its 8-bit copy
// (DEC_HC8, hc_fused.hpp's hc8_adopt), real geometry and random inputs (GPU, synthetic, no model):
//
//   1. hc8_gr_read_multi (what fused_gr_read, fused_gr_read_multi and gr_read run for such matrices) against
//      fused_gr_read_multi on the bf16 matrices (the error the copies add) and on the copies dequantized to bf16 (the
//      kernels' own error), 1..8 tokens, with and without the pending write and the injection; every token's outputs
//      bitwise the same whatever the token count and column; gr_read bitwise the one-token read.
//   2. Gemm::bf16_w (the prompt path's product on a copy) against Gemm::bf16 on the bf16 matrix and against a
//      double-precision product with the copy's exact values, on the prompt path's hc shapes, with a scratch that holds
//      the whole matrix and with one that slices it (within fp32 rounding: cuBLAS's kernel can change with the width).
//   3. --bench: the read's time (weights cold in L2) and the products' time against the bf16 ones.
//
//     build/hc8_parity [--bench]
//     BASALT_HC8_DP4A=1 build/hc8_parity --bench  # experimental signed-int8 activation / DP4A reader
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"

#include <chrono>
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

namespace K = basalt::kernels;

namespace {

uint16_t bf16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    return (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
}
float f32(uint16_t b) {
    const uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
float f16f(uint16_t h) {
    const int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    float v = e == 0 ? std::ldexp((float) m, -24) : std::ldexp((float) (m | 1024), e - 25);
    return s ? -v : v;
}
std::vector<float> get(const float* d, size_t n) {
    std::vector<float> h(n);
    hipMemcpy(h.data(), d, n * 4, hipMemcpyDeviceToHost);
    return h;
}
struct Err {
    double abs = 0, ref = 0;
    void add(float a, float b) { abs = std::max(abs, (double) std::fabs(a - b)); ref = std::max(ref, (double) std::fabs(b)); }
    double rel() const { return ref > 0 ? abs / ref : abs; }
};
int g_fail = 0;
void expect(bool ok, const char* what) {
    if (!ok) { std::printf("FAIL: %s\n", what); ++g_fail; }
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const bool bench = argc > 1 && std::string(argv[1]) == "--bench";
    const int N = 2560, HC = 4, D = N * HC, LR = 320, TM = 8;
    const float EPS = 1e-6f;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.f, 1.f);
    auto fill = [&](std::vector<float>& v, float sc) { for (auto& x : v) x = sc * nd(rng); };
    std::vector<float> R((size_t) TM * D), bo((size_t) TM * N), inj((size_t) TM * HC), wn(D);
    fill(R, 1.0f); fill(bo, 0.5f); fill(inj, 1.0f); fill(wn, 0.3f);
    for (auto& x : wn) x += 1.0f;
    std::vector<uint16_t> wd((size_t) LR * D), wu((size_t) D * LR), wi((size_t) HC * D);
    for (auto& x : wd) x = bf16(0.02f * nd(rng));
    for (auto& x : wu) x = bf16(0.05f * nd(rng));
    for (auto& x : wi) x = bf16(0.02f * nd(rng));
    for (int k = 0; k < 64; ++k) wd[(size_t) (k * 5) * D + k * 101] = bf16(0.6f);   // outliers that set a group's scale

    uint16_t *dwd, *dwu, *dwi, *dqd, *dqu, *dqi;   // bf16, and the copies dequantized to bf16
    float *dwn, *dbo, *dinj;
    hipMalloc((void**) &dwd, wd.size() * 2); hipMalloc((void**) &dwu, wu.size() * 2); hipMalloc((void**) &dwi, wi.size() * 2);
    hipMalloc((void**) &dqd, wd.size() * 2); hipMalloc((void**) &dqu, wu.size() * 2); hipMalloc((void**) &dqi, wi.size() * 2);
    hipMalloc((void**) &dwn, D * 4); hipMalloc((void**) &dbo, bo.size() * 4); hipMalloc((void**) &dinj, inj.size() * 4);
    hipMemcpy(dwd, wd.data(), wd.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dwu, wu.data(), wu.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dwi, wi.data(), wi.size() * 2, hipMemcpyHostToDevice);
    hipMemcpy(dwn, wn.data(), D * 4, hipMemcpyHostToDevice);
    hipMemcpy(dbo, bo.data(), bo.size() * 4, hipMemcpyHostToDevice);
    hipMemcpy(dinj, inj.data(), inj.size() * 4, hipMemcpyHostToDevice);
    // hc8_adopt lives in hc_fused.cu, which main's HIP build excludes (hc8_gr.cu has the prepare/register path):
    // without it the 8-bit copies are not made on this build, like hc_fused_parity's "not on this device".
    if (K::hc8_adopt(dwd, LR, D) == nullptr && K::hc8_adopt(dwu, D, LR) == nullptr) {
        std::printf("hc8_parity: no hc8_adopt on this build (CUDA-only hc_fused.cu), skipped\n");
        return 77;
    }
    const void* kd = K::hc8_adopt(dwd, LR, D);
    const void* ku = K::hc8_adopt(dwu, D, LR);
    const void* ki = K::hc8_adopt(dwi, HC, D);
    K::Hc8View vd, vu, vi;
    expect(kd && ku && ki && K::hc8_view(kd, vd) && K::hc8_view(ku, vu) && K::hc8_view(ki, vi) && vd.owned, "adopt");
    if (g_fail) return 1;

    // Use dedicated pointers so registry tests cannot redirect the BF16 reference reads below.
    uint16_t *dwd_registration = nullptr, *dwu_registration = nullptr;
    hipMalloc((void**) &dwd_registration, wd.size() * sizeof(uint16_t));
    hipMalloc((void**) &dwu_registration, wu.size() * sizeof(uint16_t));
    hipMemcpy(dwd_registration, dwd, wd.size() * sizeof(uint16_t), hipMemcpyDeviceToDevice);
    hipMemcpy(dwu_registration, dwu, wu.size() * sizeof(uint16_t), hipMemcpyDeviceToDevice);

    // Exercise the same registration path used by packed HC8 tables.
    int8_t* registered_q = nullptr;
    uint16_t* registered_s = nullptr;
    const void* registered_key = K::hc8_register(dwd_registration, LR, D, &registered_q, &registered_s);
    expect(registered_key == dwd_registration && registered_q != nullptr && registered_s != nullptr, "register allocation");
    if (g_fail) return 1;
    hipMemcpy(registered_q, vd.q, wd.size(), hipMemcpyDeviceToDevice);
    hipMemcpy(registered_s, vd.s, (size_t) LR * vd.srow * 2, hipMemcpyDeviceToDevice);
    K::Hc8View registered_view;
    const int8_t* looked_q = nullptr;
    const uint16_t* looked_s = nullptr;
    size_t looked_bytes = 0;
    expect(K::hc8_view(dwd_registration, registered_view) &&
           K::hc8_lookup(dwd_registration, &looked_q, &looked_s, &looked_bytes) &&
           registered_view.q == registered_q && registered_view.s == registered_s &&
           looked_q == registered_q && looked_s == registered_s && looked_bytes == registered_view.bytes,
           "register view and lookup");

    // Exercise the on-device BF16-to-HC8 quantizer on a separate matrix pointer.
    K::hc8_prepare(dwu_registration, D, LR);
    const int8_t* prepared_q = nullptr;
    const uint16_t* prepared_s = nullptr;
    K::Hc8View prepared_view;
    expect(K::hc8_lookup(dwu_registration, &prepared_q, &prepared_s) &&
           prepared_q != nullptr && prepared_s != nullptr &&
           K::hc8_view(dwu_registration, prepared_view) &&
           prepared_view.q == prepared_q && prepared_view.s == prepared_s,
           "prepare and lookup");
    expect(K::hc8_only() && K::hc8_bytes() >= vd.bytes + vu.bytes + vi.bytes, "HC8 accounting");
    if (g_fail) return 1;
    K::hc8_dequant_bf16(vd, 0, LR, dqd, nullptr);
    K::hc8_dequant_bf16(vu, 0, D, dqu, nullptr);
    K::hc8_dequant_bf16(vi, 0, HC, dqi, nullptr);
    hipDeviceSynchronize();
    {   // the copies' quantization error
        std::vector<uint16_t> q(wd.size());
        hipMemcpy(q.data(), dqd, q.size() * 2, hipMemcpyDeviceToHost);
        double e2 = 0, w2 = 0;
        for (size_t i = 0; i < q.size(); ++i) {
            const double a = f32(wd[i]), b = f32(q[i]);
            e2 += (a - b) * (a - b); w2 += a * a;
        }
        std::printf("w_down copy (dequantized to bf16): relative rms error %.3e\n", std::sqrt(e2 / w2));
    }

    // ---------------------------------------------------------------- 1. the read
    struct Out { float *R, *xn, *lo, *rs, *io, *mix; };
    auto alloc_out = [&](Out& o) {
        hipMalloc((void**) &o.R, (size_t) TM * D * 4); hipMalloc((void**) &o.xn, (size_t) TM * D * 4);
        hipMalloc((void**) &o.lo, (size_t) TM * LR * 4); hipMalloc((void**) &o.rs, (size_t) TM * HC * 4);
        hipMalloc((void**) &o.io, (size_t) TM * HC * 4); hipMalloc((void**) &o.mix, (size_t) TM * N * 4);
    };
    Out o[3];
    for (auto& x : o) alloc_out(x);
    // run `which` (0: hc8 copies, 1: bf16, 2: dequantized copies through the bf16 read) on tokens `tok` in columns 0..n-1
    auto run = [&](int which, Out& out, const std::vector<int>& tok, bool apply, bool inject) {
        hipMemcpy(out.R, R.data(), R.size() * 4, hipMemcpyHostToDevice);
        K::FusedGrArgs a[K::kFusedGrMaxT];
        for (size_t c = 0; c < tok.size(); ++c) {
            const int t = tok[c];
            K::FusedGrArgs& x = a[c];
            x.R = out.R + (size_t) t * D; x.R_out = out.R + (size_t) t * D; x.apply = apply;
            x.bo_prev = dbo + (size_t) t * N; x.inj_prev = dinj + (size_t) t * HC;
            x.w_norm = dwn;
            x.w_down = (const uint16_t*) (which == 0 ? kd : which == 1 ? (const void*) dwd : (const void*) dqd);
            x.w_up = (const uint16_t*) (which == 0 ? ku : which == 1 ? (const void*) dwu : (const void*) dqu);
            x.w_inject = !inject ? nullptr : (const uint16_t*) (which == 0 ? ki : which == 1 ? (const void*) dwi : (const void*) dqi);
            x.eps = EPS; x.lo = out.lo + (size_t) t * LR; x.rs = out.rs + (size_t) t * HC;
            x.inject_out = out.io + (size_t) t * HC;
            x.mixed = out.mix + (size_t) t * N;
        }
        K::fused_gr_read_multi(a, (int) tok.size(), out.xn, nullptr);
        hipDeviceSynchronize();
    };
    std::vector<int> all(TM);
    for (int t = 0; t < TM; ++t) all[t] = t;
    for (int inject = 1; inject >= 0; --inject)
        for (int apply = 0; apply < 2; ++apply) {
            run(0, o[0], all, apply, inject);
            run(1, o[1], all, apply, inject);
            run(2, o[2], all, apply, inject);
            Err e[2][5];
            const float* dev[5] = {nullptr, nullptr, nullptr, nullptr, nullptr};
            const size_t n[5] = {(size_t) TM * N, (size_t) TM * LR, (size_t) TM * HC, (size_t) TM * HC, (size_t) TM * D};
            const char* nm[5] = {"mixed", "lo", "inject", "rs", "R'"};
            std::vector<float> h0[5], h1[5], h2[5];
            for (int k = 0; k < 5; ++k) {
                if (k == 2 && !inject) continue;
                float* p0[5] = {o[0].mix, o[0].lo, o[0].io, o[0].rs, o[0].R};
                float* p1[5] = {o[1].mix, o[1].lo, o[1].io, o[1].rs, o[1].R};
                float* p2[5] = {o[2].mix, o[2].lo, o[2].io, o[2].rs, o[2].R};
                h0[k] = get(p0[k], n[k]); h1[k] = get(p1[k], n[k]); h2[k] = get(p2[k], n[k]);
                for (size_t i = 0; i < n[k]; ++i) { e[0][k].add(h0[k][i], h1[k][i]); e[1][k].add(h0[k][i], h2[k][i]); }
            }
            (void) dev;
            std::printf("read, 8 tokens, %s, %s:\n", apply ? "pending write" : "no write", inject ? "injection" : "no injection");
            for (int k = 0; k < 5; ++k) {
                if (k == 2 && !inject) continue;
                std::printf("  %-6s vs bf16: max abs %.3e (rel to max %.3e) | vs dequantized copy: max abs %.3e (rel %.3e)\n",
                            nm[k], e[0][k].abs, e[0][k].rel(), e[1][k].abs, e[1][k].rel());
                const char* dp4a_env = std::getenv("BASALT_HC8_DP4A");
                const bool dp4a_enabled = dp4a_env != nullptr &&
                    (dp4a_env[0] == '1' || dp4a_env[0] == 't' || dp4a_env[0] == 'T' ||
                     dp4a_env[0] == 'y' || dp4a_env[0] == 'Y');
                expect(e[1][k].rel() < (dp4a_enabled ? 2e-2 : 2e-3),
                       "the 8-bit read against the dequantized copy");
                expect(e[0][k].rel() < 5e-2, "the 8-bit read against bf16");
            }
            // every token's outputs the same bits whatever the token count and column
            const std::vector<std::vector<int>> sets = {{0}, {5}, {7, 2, 4}, {3, 1}, {6, 0, 2, 5, 1, 7, 4}};
            bool same = true;
            for (const auto& s : sets) {
                run(0, o[2], s, apply, inject);
                float* p2[5] = {o[2].mix, o[2].lo, o[2].io, o[2].rs, o[2].R};
                for (int k = 0; k < 5; ++k) {
                    if (k == 2 && !inject) continue;
                    const std::vector<float> h = get(p2[k], n[k]);
                    const size_t per = n[k] / TM;
                    for (int t : s) same = same && std::memcmp(h.data() + t * per, h0[k].data() + t * per, per * 4) == 0;
                }
            }
            std::printf("  token count / column independence: %s\n", same ? "bitwise" : "DIFFERS");
            expect(same, "token count / column independence");
        }
    {   // gr_read on the copies: the one-token read
        const K::GrShapes gs{N, HC, LR};
        void* wsb = nullptr;
        hipMalloc(&wsb, K::gr_workspace_bytes(gs));
        K::GrWorkspace ws;
        K::gr_workspace_init(gs, wsb, ws);
        float *mix, *io;
        hipMalloc((void**) &mix, N * 4); hipMalloc((void**) &io, HC * 4);
        hipMemcpy(o[2].R, R.data(), R.size() * 4, hipMemcpyHostToDevice);
        K::gr_read(o[2].R + 3 * D, dwn, (const uint16_t*) kd, (const uint16_t*) ku, (const uint16_t*) ki, EPS, gs, ws, mix, io,
                   nullptr);
        run(0, o[0], {3}, false, true);
        const std::vector<float> a = get(mix, N), b = get(o[0].mix + 3 * N, N), c = get(io, HC), d = get(o[0].io + 3 * HC, HC);
        const bool same = std::memcmp(a.data(), b.data(), N * 4) == 0 && std::memcmp(c.data(), d.data(), HC * 4) == 0;
        std::printf("gr_read on the copies vs the one-token read: %s\n", same ? "bitwise" : "DIFFERS");
        expect(same, "gr_read");
    }

    // ---------------------------------------------------------------- 2. the prompt path's product
    hipStream_t st;
    hipStreamCreate(&st);
    std::string err;
    basalt::prefill::Gemm big, small;
    if (!big.init(st, 32ll << 20, err) || !small.init(st, 1ll << 20, err)) { std::printf("FAIL: gemm init: %s\n", err.c_str()); return 1; }
    struct Shape { int64_t T, N, K; const void* key; const uint16_t* w; const char* what; };
    const Shape shapes[] = {
        {512, LR, D, kd, dwd, "hc down 512 x 320 x 10240"},
        {512, D, LR, ku, dwu, "hc up   512 x 10240 x 320"},
        {512, HC, D, ki, dwi, "inject  512 x 4 x 10240"},
        {37, LR, D, kd, dwd, "hc down  37 x 320 x 10240"},
        {1, D, LR, ku, dwu, "hc up     1 x 10240 x 320"},
    };
    std::vector<int8_t> hq;
    std::vector<uint16_t> hs;
    for (const Shape& s : shapes) {
        K::Hc8View v;
        K::hc8_view(s.key, v);
        hq.resize((size_t) v.rows * v.cols);
        hs.resize((size_t) v.rows * v.srow);
        hipMemcpy(hq.data(), v.q, hq.size(), hipMemcpyDeviceToHost);
        hipMemcpy(hs.data(), v.s, hs.size() * 2, hipMemcpyDeviceToHost);
        std::vector<uint16_t> X((size_t) s.T * s.K);
        for (size_t i = 0; i < X.size(); ++i) {
            X[i] = bf16(nd(rng));
        }
        uint16_t* dX;
        float *Y0, *Y1, *Y2;
        const int64_t ldy = s.N + 8;
        hipMalloc((void**) &dX, X.size() * 2);
        hipMalloc((void**) &Y0, (size_t) s.T * ldy * 4); hipMalloc((void**) &Y1, (size_t) s.T * ldy * 4);
        hipMalloc((void**) &Y2, (size_t) s.T * ldy * 4);
        hipMemcpy(dX, X.data(), X.size() * 2, hipMemcpyHostToDevice);
        big.bf16_w(dX, s.w, Y0, s.T, s.N, s.K, ldy);                         // bf16 matrix
        big.bf16_w(dX, (const uint16_t*) s.key, Y1, s.T, s.N, s.K, ldy);     // copy, one slice
        small.bf16_w(dX, (const uint16_t*) s.key, Y2, s.T, s.N, s.K, ldy);   // copy, row slices
        hipStreamSynchronize(st);
        const std::vector<float> y0 = get(Y0, (size_t) s.T * ldy), y1 = get(Y1, (size_t) s.T * ldy),
                                 y2 = get(Y2, (size_t) s.T * ldy);
        Err eb, ex;
        for (int64_t t = 0; t < s.T; ++t)
            for (int64_t n = 0; n < s.N; ++n) eb.add(y1[t * ldy + n], y0[t * ldy + n]);
        std::uniform_int_distribution<int64_t> pt(0, s.T - 1), pn(0, s.N - 1);
        for (int k = 0; k < 256; ++k) {   // the copy's exact values in double
            const int64_t t = pt(rng), n = pn(rng);
            double ref = 0;
            for (int64_t i = 0; i < s.K; ++i) {
                const double x = (double) f32(X[t * s.K + i]);
                ref += x * (double) hq[n * s.K + i] * (double) f16f(hs[n * v.srow + i / 32]);
            }
            ex.add(y1[t * ldy + n], (float) ref);
        }
        Err es;   // row slices: cuBLAS may pick another kernel for the narrower product (another summation order)
        for (int64_t t = 0; t < s.T; ++t)
            for (int64_t n = 0; n < s.N; ++n) es.add(y2[t * ldy + n], y1[t * ldy + n]);
        const bool sliced = es.rel() < 1e-5;
        std::printf("%s: vs bf16 max abs %.3e (rel %.3e) | vs the copy in double max abs %.3e (rel %.3e) | sliced vs whole "
                    "rel %.1e\n", s.what, eb.abs, eb.rel(), ex.abs, ex.rel(), es.rel());
        expect(ex.rel() < 5e-3, "the product against the copy in double");
        expect(eb.rel() < 5e-2, "the product against bf16");
        expect(sliced, "row slices");
        hipFree(dX); hipFree(Y0); hipFree(Y1); hipFree(Y2);
    }

    // ---------------------------------------------------------------- 3. times
    if (bench) {
        void* evict = nullptr;
        const size_t eb = (size_t) 256 << 20;
        hipMalloc(&evict, eb);
        hipEvent_t e0, e1;
        hipEventCreate(&e0); hipEventCreate(&e1);
        auto time_us = [&](auto&& fn, int iters, bool cold) {
            double total = 0;
            for (int i = 0; i < iters + 3; ++i) {
                if (cold) hipMemsetAsync(evict, i & 0xff, eb, st);
                hipEventRecord(e0, st);
                fn();
                hipEventRecord(e1, st);
                hipEventSynchronize(e1);
                float ms = 0;
                hipEventElapsedTime(&ms, e0, e1);
                if (i >= 3) total += ms;
            }
            return total * 1e3 / iters;
        };
        const double b8 = (double) (vd.bytes + vu.bytes + vi.bytes), b16 = (double) (wd.size() + wu.size() + wi.size()) * 2;
        const char* dp4a_env = std::getenv("BASALT_HC8_DP4A");
        const bool dp4a_enabled = dp4a_env != nullptr &&
            (dp4a_env[0] == '1' || dp4a_env[0] == 't' || dp4a_env[0] == 'T' ||
             dp4a_env[0] == 'y' || dp4a_env[0] == 'Y');
        for (int T : {1, 3, 8}) {
            K::FusedGrArgs a[2][K::kFusedGrMaxT];
            for (int w = 0; w < 2; ++w)
                for (int t = 0; t < T; ++t) {
                    K::FusedGrArgs& x = a[w][t];
                    x.R = o[w].R + (size_t) t * D; x.R_out = o[w].R + (size_t) t * D; x.apply = true;
                    x.bo_prev = dbo + (size_t) t * N; x.inj_prev = dinj + (size_t) t * HC; x.w_norm = dwn;
                    x.w_down = (const uint16_t*) (w ? (const void*) dwd : kd);
                    x.w_up = (const uint16_t*) (w ? (const void*) dwu : ku);
                    x.w_inject = (const uint16_t*) (w ? (const void*) dwi : ki);
                    x.eps = EPS; x.lo = o[w].lo + (size_t) t * LR; x.rs = o[w].rs + (size_t) t * HC;
                    x.inject_out = o[w].io + (size_t) t * HC; x.mixed = o[w].mix + (size_t) t * N;
                }
            const double u8 = time_us([&] { K::fused_gr_read_multi(a[0], T, o[0].xn, st); }, 50, true);
            const double u16 = time_us([&] { K::fused_gr_read_multi(a[1], T, o[1].xn, st); }, 50, true);
            std::printf("read T %d (cold L2): 8-bit%s %.1f us (%.0f GB/s of %.1f MB) | bf16 fused_gr %.1f us (%.0f GB/s of %.1f MB)\n",
                        T, dp4a_enabled ? " DP4A" : "", u8, b8 / u8 / 1e3, b8 / 1e6,
                        u16, b16 / u16 / 1e3, b16 / 1e6);
        }
        for (int64_t T : {512, 2048, 8192}) {
            uint16_t* dX;
            float* Y;
            hipMalloc((void**) &dX, (size_t) T * D * 2);
            hipMalloc((void**) &Y, (size_t) T * D * 4);
            hipMemset(dX, 0, (size_t) T * D * 2);
            const double dn16 = time_us([&] { big.bf16(dX, dwd, Y, T, LR, D); }, 20, false);
            const double dn8 = time_us([&] { big.bf16_w(dX, (const uint16_t*) kd, Y, T, LR, D); }, 20, false);
            const double up16 = time_us([&] { big.bf16(dX, dwu, Y, T, D, LR); }, 20, false);
            const double up8 = time_us([&] { big.bf16_w(dX, (const uint16_t*) ku, Y, T, D, LR); }, 20, false);
            const double dq = time_us([&] { K::hc8_dequant_bf16(vd, 0, LR, big.scratch(), st); }, 20, false);
            std::printf("product T %lld: down bf16 %.1f us, copy %.1f us | up bf16 %.1f us, copy %.1f us | dequantize one "
                        "matrix %.1f us (%.0f GB/s of %.1f MB)\n",
                        (long long) T, dn16, dn8, up16, up8, dq, (vd.bytes + wd.size() * 2.0) / dq / 1e3,
                        (vd.bytes + wd.size() * 2.0) / 1e6);
            hipFree(dX); hipFree(Y);
        }
    }
    std::printf("%s\n", g_fail ? "hc8_parity: FAILED" : "hc8_parity: ok");
    return g_fail ? 1 : 0;
}
