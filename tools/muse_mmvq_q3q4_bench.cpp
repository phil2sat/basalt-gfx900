// tools/muse_mmvq_q3q4_bench.cpp - Q3_K / Q4_K multi-column MMVQ: reference vs K-block pipeline, bitwise and timed.
//
//     build-gfx900/muse_mmvq_q3q4_bench
//
// The shapes are the Muse Glimmer projections (n_in = K contiguous, n_out = N rows):
//   Q3_K 6656x4096 (attn_q / attn_gate), Q3_K 6656x19968 (ffn_gate / ffn_up),
//   Q4_K 4096x6656 (attn_output),        Q4_K 19968x6656 (ffn_down)
// For each shape the same weights and the same quantized Q8_1 activations run through the reference path and the
// K-block pipeline path at ncols 2, 3 and 4 (bitwise compare, diff must be 0), and at ncols = 4 both are timed with
// HIP events after a warm-up: 7 intervals in ref-then-candidate order and 7 in candidate-then-ref order, median over
// all 14 per variant (drift hits both variants).
//
// The data is reproducible (fixed seeds), finite and non-zero: weight blocks are random bytes with every fp16
// scale (and min) rewritten to a normal fp16 in +-(2^-10 .. 2^-5), activations are random floats quantized by
// native_quantize_q8_1 (which stores the fp16 scale and sum of the original values).
#include "basalt/kernels/native_mmvq.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

using namespace basalt::kernels;

namespace {

struct Shape {
    const char* name;
    const char* type_name;
    int type;        // GGML type id: Q3_K = 11, Q4_K = 12
    int n_in, n_out;
    int block_elems; // 256
    int block_bytes; // Q3_K 110, Q4_K 144
    int scale_at[2]; // byte offsets of the block's fp16 scales
};

const Shape SHAPES[] = {
    {"attn_q/gate Q3_K", "Q3_K", 11, 6656, 4096, 256, 110, {108, -1}},
    {"ffn_gate/up Q3_K", "Q3_K", 11, 6656, 19968, 256, 110, {108, -1}},
    {"attn_output Q4_K", "Q4_K", 12, 4096, 6656, 256, 144, {0, 2}},
    {"ffn_down Q4_K", "Q4_K", 12, 19968, 6656, 256, 144, {0, 2}},
};

bool ck(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::printf("HIP: %s: %s\n", what, hipGetErrorString(e));
    return false;
}

// a normal fp16 in +-(2^-10 .. 2^-5): exponent field 5..9 (bias 15), any mantissa, either sign
uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

void fill_weights(std::vector<uint8_t>& w, const Shape& s, unsigned seed) {
    std::mt19937 rng(seed);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    const int blocks = s.n_out * (s.n_in / s.block_elems);
    for (int i = 0; i < blocks; ++i) {
        uint8_t* p = w.data() + (size_t) i * s.block_bytes;
        for (int k = 0; k < 2; ++k) {
            if (s.scale_at[k] < 0) continue;
            const uint16_t h = sane_half(rng);
            std::memcpy(p + s.scale_at[k], &h, 2);
        }
    }
}

void fill_x(std::vector<float>& x, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    for (auto& v : x) {
        float f = d(rng);
        if (f == 0.0f) f = 0.25f;   // no zero activations
        v = f;
    }
}

long long bit_diff(const std::vector<float>& a, const std::vector<float>& b, long long& nonfinite) {
    long long diff = 0;
    nonfinite = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        uint32_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 4);
        std::memcpy(&ub, &b[i], 4);
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) ++nonfinite;
        if (ua != ub) ++diff;
    }
    return diff;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

}  // namespace

int main() {
    hipStream_t s = nullptr;
    if (!ck(hipStreamCreate(&s), "hipStreamCreate")) return 1;
    native_mmvq_set_multi_exact(true);
    std::printf("multi_exact = %d (1 = the ncols==1 layout, the reference path)\n", (int) native_mmvq_multi_exact());

    struct Agg { double ref = 0.0, cand = 0.0; };
    Agg agg_q3k, agg_q4k;
    bool all_ok = true;
    double worst_slowdown = 0.0;
    const char* worst_shape = "";

    for (const Shape& sh : SHAPES) {
        const int blocks_per_row = sh.n_in / sh.block_elems;
        std::vector<uint8_t> w((size_t) sh.n_out * blocks_per_row * sh.block_bytes);
        fill_weights(w, sh, 0x51u + (unsigned) sh.n_in);
        void* d_w = nullptr;
        if (!ck(hipMalloc(&d_w, w.size()), "hipMalloc weights") ||
            !ck(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice), "hipMemcpy weights"))
            return 1;

        std::printf("\n%s  (%s, n_in=%d, n_out=%d, blocks/row=%d, weights %.1f MiB)\n", sh.name, sh.type_name, sh.n_in,
                    sh.n_out, blocks_per_row, (double) w.size() / (1024.0 * 1024.0));

        std::vector<double> t_ref, t_cand;
        for (int ncols : {2, 3, 4}) {
            std::vector<float> x((size_t) ncols * sh.n_in);
            fill_x(x, 0x77u + (unsigned) ncols);
            void* d_x_f32 = nullptr;
            void* d_x_q8 = nullptr;
            float* d_y_ref = nullptr;
            float* d_y_cand = nullptr;
            const size_t q8_bytes = native_q8_1_bytes(sh.n_in, ncols);
            if (!ck(hipMalloc(&d_x_f32, x.size() * sizeof(float)), "hipMalloc x") ||
                !ck(hipMalloc(&d_x_q8, q8_bytes), "hipMalloc xq8") ||
                !ck(hipMalloc(&d_y_ref, (size_t) ncols * sh.n_out * sizeof(float)), "hipMalloc y ref") ||
                !ck(hipMalloc(&d_y_cand, (size_t) ncols * sh.n_out * sizeof(float)), "hipMalloc y cand") ||
                !ck(hipMemcpy(d_x_f32, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy x"))
                return 1;
            native_quantize_q8_1((const float*) d_x_f32, d_x_q8, sh.n_in, ncols, (void*) s);

            native_mmvq_set_kpipeline_q3k(false);
            native_mmvq_set_kpipeline_q4k(false);
            native_mmvq(sh.type, d_w, d_x_q8, d_y_ref, sh.n_in, sh.n_out, ncols, (void*) s);
            native_mmvq_set_kpipeline_q3k(true);
            native_mmvq_set_kpipeline_q4k(true);
            native_mmvq(sh.type, d_w, d_x_q8, d_y_cand, sh.n_in, sh.n_out, ncols, (void*) s);
            if (!ck(hipStreamSynchronize(s), "sync parity")) return 1;

            const size_t yn = (size_t) ncols * sh.n_out;
            std::vector<float> h_ref(yn), h_cand(yn);
            if (!ck(hipMemcpy(h_ref.data(), d_y_ref, yn * sizeof(float), hipMemcpyDeviceToHost), "cpy ref") ||
                !ck(hipMemcpy(h_cand.data(), d_y_cand, yn * sizeof(float), hipMemcpyDeviceToHost), "cpy cand"))
                return 1;
            long long nonfinite = 0;
            const long long diff = bit_diff(h_ref, h_cand, nonfinite);
            std::printf("  ncols=%d: bitwise diff=%lld  nonfinite=%lld  %s\n", ncols, diff, nonfinite,
                        (diff == 0 && nonfinite == 0) ? "PARITY OK" : "PARITY FAIL");
            if (diff != 0 || nonfinite != 0) all_ok = false;

            if (ncols == 4) {
                auto bench = [&](bool pipe, std::vector<double>& out, int intervals) {
                    native_mmvq_set_kpipeline_q3k(pipe);
                    native_mmvq_set_kpipeline_q4k(pipe);
                    for (int i = 0; i < 3; ++i)   // warm-up
                        native_mmvq(sh.type, d_w, d_x_q8, pipe ? d_y_cand : d_y_ref, sh.n_in, sh.n_out, 4,
                                    (void*) s);
                    (void) hipStreamSynchronize(s);
                    const int per = 3;
                    for (int i = 0; i < intervals; ++i) {
                        hipEvent_t e0 = nullptr, e1 = nullptr;
                        (void) hipEventCreate(&e0);
                        (void) hipEventCreate(&e1);
                        (void) hipEventRecord(e0, s);
                        for (int k = 0; k < per; ++k)
                            native_mmvq(sh.type, d_w, d_x_q8, pipe ? d_y_cand : d_y_ref, sh.n_in, sh.n_out, 4,
                                        (void*) s);
                        (void) hipEventRecord(e1, s);
                        (void) hipEventSynchronize(e1);
                        float ms = 0.0f;
                        (void) hipEventElapsedTime(&ms, e0, e1);
                        out.push_back((double) ms / per);
                        (void) hipEventDestroy(e0);
                        (void) hipEventDestroy(e1);
                    }
                };
                // pass A: reference then candidate; pass B: candidate then reference (drift hits both)
                bench(false, t_ref, 7);
                bench(true, t_cand, 7);
                bench(true, t_cand, 7);
                bench(false, t_ref, 7);
                native_mmvq_set_kpipeline_q3k(false);
                native_mmvq_set_kpipeline_q4k(false);
            }
            (void) hipFree(d_x_f32);
            (void) hipFree(d_x_q8);
            (void) hipFree(d_y_ref);
            (void) hipFree(d_y_cand);
        }
        const double m_ref = median(t_ref), m_cand = median(t_cand);
        const double sp = m_ref / m_cand;
        std::printf("  ncols=4 median (%zu intervals each): ref %.3f ms  pipeline %.3f ms  speedup %.3fx\n",
                    t_ref.size(), m_ref, m_cand, sp);
        if (sp < 1.0 / 0.95) {   // slower by more than 5 %
            if (1.0 / sp > worst_slowdown) { worst_slowdown = 1.0 / sp; worst_shape = sh.name; }
        }
        if (sh.type == 11) { agg_q3k.ref += m_ref; agg_q3k.cand += m_cand; }
        else { agg_q4k.ref += m_ref; agg_q4k.cand += m_cand; }
        (void) hipFree(d_w);
    }

    const double ref_all = agg_q3k.ref + agg_q4k.ref, cand_all = agg_q3k.cand + agg_q4k.cand;
    std::printf("\n=== totals (ncols=4, median sums) ===\n");
    std::printf("Q3_K: ref %.3f ms  pipeline %.3f ms  speedup %.3fx\n", agg_q3k.ref, agg_q3k.cand,
                agg_q3k.ref / agg_q3k.cand);
    std::printf("Q4_K: ref %.3f ms  pipeline %.3f ms  speedup %.3fx\n", agg_q4k.ref, agg_q4k.cand,
                agg_q4k.ref / agg_q4k.cand);
    std::printf("Q3_K+Q4_K: ref %.3f ms  pipeline %.3f ms  speedup %.3fx\n", ref_all, cand_all, ref_all / cand_all);
    std::printf("parity: %s   (worst single-shape slowdown %.2fx%s%s)\n", all_ok ? "ALL BITWISE EQUAL" : "FAILED",
                worst_slowdown, worst_slowdown > 0.0 ? " at " : "", worst_slowdown > 0.0 ? worst_shape : "");
    std::printf("speed gate (>= 1.20x combined, no shape > 5%% slower, parity identical): %s\n",
                (all_ok && ref_all / cand_all >= 1.20 && worst_slowdown == 0.0) ? "PASS" : "FAIL");
    return 0;
}
