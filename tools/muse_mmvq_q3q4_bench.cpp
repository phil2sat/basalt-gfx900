// tools/muse_mmvq_q3q4_bench.cpp - Q4_K multi-column MMVQ: reference vs activation group sums, bitwise and timed.
//
//     build-gfx900/muse_mmvq_q3q4_bench
//
// Shapes (n_in = K contiguous, n_out = N rows), the Muse Glimmer Q4_K projections:
//   attn_output 4096 x 6656,  ffn_down 19968 x 6656
// For each shape the same weights and the same activations (quantized once by native_quantize_q8_1) go through the
// reference path and, with the group-sum quantizer and native_q4_k_mmvq_with_group_sums, through the candidate at
// ncols 2, 3 and 4 (bitwise compare, diff must be 0); the four group sums per Q8_1 block are compared against a CPU
// reference over the quantized bytes. At ncols = 4 both are timed: kernel only (activations already quantized) and
// end to end (quantizer + kernel), 3 warm-ups, then 7 intervals in reference-then-candidate order and 7 in
// candidate-then-reference order; median over all 14 per variant and metric.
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
    int n_in, n_out;
};

const Shape SHAPES[] = {
    {"attn_output Q4_K", 4096, 6656},
    {"ffn_down Q4_K", 19968, 6656},
};

constexpr int Q4K_BLOCK_BYTES = 144;   // Q4KBlock: half2 dm (0..3), scales (4..15), qs (16..143)
constexpr int Q4K_SCALE_AT[2] = {0, 2};

bool ck(hipError_t e, const char* what) {
    if (e == hipSuccess) return true;
    std::printf("HIP: %s: %s\n", what, hipGetErrorString(e));
    return false;
}

uint16_t sane_half(std::mt19937& rng) {
    const uint32_t r = rng();
    return (uint16_t) (((r >> 31) << 15) | ((5u + (r >> 10) % 5u) << 10) | (r & 0x3ffu));
}

void fill_weights(std::vector<uint8_t>& w, const Shape& s, unsigned seed) {
    std::mt19937 rng(seed);
    for (auto& b : w) b = (uint8_t) (rng() & 0xff);
    const int blocks = s.n_out * (s.n_in / 256);
    for (int i = 0; i < blocks; ++i) {
        uint8_t* p = w.data() + (size_t) i * Q4K_BLOCK_BYTES;
        for (int k = 0; k < 2; ++k) {
            const uint16_t h = sane_half(rng);
            std::memcpy(p + Q4K_SCALE_AT[k], &h, 2);
        }
    }
}

void fill_x(std::vector<float>& x, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> d(-1.0f, 1.0f);
    for (auto& v : x) {
        float f = d(rng);
        if (f == 0.0f) f = 0.25f;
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

    struct Agg { double k_ref = 0, k_cand = 0, e_ref = 0, e_cand = 0; };
    Agg q4k;
    bool all_ok = true;
    long long sum_checks = 0, sum_mismatch = 0;

    for (const Shape& sh : SHAPES) {
        const int blocks_per_row = sh.n_in / 256;
        std::vector<uint8_t> w((size_t) sh.n_out * blocks_per_row * Q4K_BLOCK_BYTES);
        fill_weights(w, sh, 0x91u + (unsigned) sh.n_in);
        void* d_w = nullptr;
        if (!ck(hipMalloc(&d_w, w.size()), "hipMalloc weights") ||
            !ck(hipMemcpy(d_w, w.data(), w.size(), hipMemcpyHostToDevice), "hipMemcpy weights"))
            return 1;
        std::printf("\n%s  (n_in=%d, n_out=%d, blocks/row=%d, weights %.1f MiB)\n", sh.name, sh.n_in, sh.n_out,
                    blocks_per_row, (double) w.size() / (1024.0 * 1024.0));

        std::vector<double> kt_ref, kt_cand, et_ref, et_cand;
        for (int ncols : {2, 3, 4}) {
            std::vector<float> x((size_t) ncols * sh.n_in);
            fill_x(x, 0x33u + (unsigned) ncols);
            void* d_x_f32 = nullptr;
            void* d_x_q8 = nullptr;       // the reference's Q8_1 (quantized by native_quantize_q8_1)
            void* d_x_q8b = nullptr;      // the candidate's (should be the same bytes)
            int16_t* d_sums = nullptr;
            float* d_y_ref = nullptr;
            float* d_y_cand = nullptr;
            const size_t q8_bytes = native_q8_1_bytes(sh.n_in, ncols);
            const int n_blocks = ncols * (sh.n_in / 32);
            if (!ck(hipMalloc(&d_x_f32, x.size() * sizeof(float)), "hipMalloc x") ||
                !ck(hipMalloc(&d_x_q8, q8_bytes), "hipMalloc xq8") ||
                !ck(hipMalloc(&d_x_q8b, q8_bytes), "hipMalloc xq8b") ||
                !ck(hipMalloc(&d_sums, (size_t) n_blocks * 4 * sizeof(int16_t)), "hipMalloc sums") ||
                !ck(hipMalloc(&d_y_ref, (size_t) ncols * sh.n_out * sizeof(float)), "hipMalloc y ref") ||
                !ck(hipMalloc(&d_y_cand, (size_t) ncols * sh.n_out * sizeof(float)), "hipMalloc y cand") ||
                !ck(hipMemcpy(d_x_f32, x.data(), x.size() * sizeof(float), hipMemcpyHostToDevice), "hipMemcpy x"))
                return 1;

            auto quant_ref = [&]() { native_quantize_q8_1((const float*) d_x_f32, d_x_q8, sh.n_in, ncols, (void*) s); };
            auto quant_sums = [&]() {
                native_quantize_q8_1_with_group_sums((const float*) d_x_f32, d_x_q8b, d_sums, sh.n_in, ncols, (void*) s);
            };
            quant_ref();
            quant_sums();
            if (!ck(hipStreamSynchronize(s), "sync quant")) return 1;

            // the group sums against a CPU reference over the candidate's quantized bytes
            {
                std::vector<int8_t> hq(q8_bytes);
                std::vector<int16_t> hs((size_t) n_blocks * 4);
                if (!ck(hipMemcpy(hq.data(), d_x_q8b, q8_bytes, hipMemcpyDeviceToHost), "cpy q8") ||
                    !ck(hipMemcpy(hs.data(), d_sums, hs.size() * 2, hipMemcpyDeviceToHost), "cpy sums"))
                    return 1;
                std::vector<int8_t> qs_only(q8_bytes);
                for (size_t i = 0; i < qs_only.size(); ++i) qs_only[i] = hq[i];   // raw bytes; only the qs fields are read below
                long long mism = 0;
                // qs of a block sits at bytes 16..143 of the 144-byte Q4K block? No: this is the Q8_1 layout, 36 bytes
                // per block: half2 ds at 0..3, int8 qs at 4..35
                for (int b = 0; b < n_blocks; ++b) {
                    const int8_t* qs = hq.data() + (size_t) b * 36 + 4;
                    for (int j = 0; j < 4; ++j) {
                        int ref = 0;
                        for (int t = 0; t < 4; ++t) ref += qs[j * 4 + t] + qs[(j + 4) * 4 + t];
                        if ((int) hs[(size_t) b * 4 + j] != ref) ++mism;
                    }
                }
                sum_checks += (long long) n_blocks * 4;
                sum_mismatch += mism;
                std::printf("  ncols=%d: group sums %lld checked, mismatches=%lld %s\n", ncols,
                            (long long) n_blocks * 4, mism, mism == 0 ? "SUMS OK" : "SUMS FAIL");
                if (mism != 0) all_ok = false;
            }

            native_q4_k_mmvq(d_w, d_x_q8, d_y_ref, sh.n_in, sh.n_out, ncols, (void*) s);
            native_q4_k_mmvq_with_group_sums(d_w, d_x_q8b, d_sums, d_y_cand, sh.n_in, sh.n_out, ncols, (void*) s);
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
                auto bench = [&](bool cand, bool e2e, std::vector<double>& out, int intervals) {
                    for (int i = 0; i < 3; ++i) {   // warm-up
                        if (cand) {
                            if (e2e) quant_sums();
                            native_q4_k_mmvq_with_group_sums(d_w, d_x_q8b, d_sums, d_y_cand, sh.n_in, sh.n_out, 4,
                                                             (void*) s);
                        } else {
                            if (e2e) quant_ref();
                            native_q4_k_mmvq(d_w, d_x_q8, d_y_ref, sh.n_in, sh.n_out, 4, (void*) s);
                        }
                    }
                    (void) hipStreamSynchronize(s);
                    const int per = 3;
                    for (int i = 0; i < intervals; ++i) {
                        hipEvent_t e0 = nullptr, e1 = nullptr;
                        (void) hipEventCreate(&e0);
                        (void) hipEventCreate(&e1);
                        (void) hipEventRecord(e0, s);
                        for (int k = 0; k < per; ++k) {
                            if (cand) {
                                if (e2e) quant_sums();
                                native_q4_k_mmvq_with_group_sums(d_w, d_x_q8b, d_sums, d_y_cand, sh.n_in, sh.n_out, 4,
                                                                 (void*) s);
                            } else {
                                if (e2e) quant_ref();
                                native_q4_k_mmvq(d_w, d_x_q8, d_y_ref, sh.n_in, sh.n_out, 4, (void*) s);
                            }
                        }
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
                bench(false, false, kt_ref, 7);
                bench(true, false, kt_cand, 7);
                bench(true, false, kt_cand, 7);
                bench(false, false, kt_ref, 7);
                bench(false, true, et_ref, 7);
                bench(true, true, et_cand, 7);
                bench(true, true, et_cand, 7);
                bench(false, true, et_ref, 7);
            }
            (void) hipFree(d_x_f32);
            (void) hipFree(d_x_q8);
            (void) hipFree(d_x_q8b);
            (void) hipFree(d_sums);
            (void) hipFree(d_y_ref);
            (void) hipFree(d_y_cand);
        }
        const double kr = median(kt_ref), kc = median(kt_cand), er = median(et_ref), ec = median(et_cand);
        std::printf("  ncols=4 median (14 intervals each):\n");
        std::printf("    kernel only : ref %.3f ms  cand %.3f ms  speedup %.3fx\n", kr, kc, kr / kc);
        std::printf("    end to end  : ref %.3f ms  cand %.3f ms  speedup %.3fx\n", er, ec, er / ec);
        q4k.k_ref += kr; q4k.k_cand += kc; q4k.e_ref += er; q4k.e_cand += ec;
        (void) hipFree(d_w);
    }

    std::printf("\n=== totals (ncols=4, median sums) ===\n");
    std::printf("kernel only: ref %.3f ms  cand %.3f ms  speedup %.3fx\n", q4k.k_ref, q4k.k_cand, q4k.k_ref / q4k.k_cand);
    std::printf("end to end : ref %.3f ms  cand %.3f ms  speedup %.3fx\n", q4k.e_ref, q4k.e_cand, q4k.e_ref / q4k.e_cand);
    std::printf("parity: %s  (group sums checked %lld, mismatches %lld)\n", all_ok ? "ALL BITWISE EQUAL" : "FAILED",
                sum_checks, sum_mismatch);
    const bool gate = all_ok && q4k.e_ref / q4k.e_cand >= 1.20;
    std::printf("speed gate (end to end >= 1.20x, parity exact): %s\n", gate ? "PASS" : "FAIL");
    return 0;
}
