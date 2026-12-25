// tests/kernels/dequant_f16_parity.cpp - the device dequantizers' FP16 output on random blocks of the dense weight
// types: bitwise against the FP32 path rounded to half, against the artifact's CPU dequantizers, and a microbench
// line (us per call, GB/s over the bytes read and written).
//
//     dequant_f16_parity [rows cols iters]
#include "basalt/artifact/dequant.hpp"
#include "basalt/kernels/dequant_bf16.hpp"

#include <hip/hip_fp16.h>
#include <chrono>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Ty {
    int type, be, bb;
    const char* name;
    void (*cpu)(const uint8_t*, float*);
};

void cpu_q8_0(const uint8_t* b, float* o) { basalt::dequantize_q8_0(b, o); }
void cpu_iq4_xs(const uint8_t* b, float* o) { basalt::dequantize_iq4_xs(b, o); }
void cpu_q5_k(const uint8_t* b, float* o) { basalt::dequantize_q5_K(b, o); }
void cpu_q6_k(const uint8_t* b, float* o) { basalt::dequantize_q6_K(b, o); }

}  // namespace


namespace {
// host fp16 conversions for the parity check (the GPU side uses the HIP intrinsics)
uint16_t f32_to_f16_bits(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = (int32_t) ((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) return (uint16_t) sign;
    if (exp >= 31) return (uint16_t) (sign | 0x7c00u);
    uint16_t h = (uint16_t) (sign | (uint32_t) (exp << 10) | (mant >> 13));
    const uint32_t rem = mant & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return h;
}
float f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, mant = h & 0x3ffu;
    if (exp == 0) { if (mant == 0) { uint32_t o = sign; float f; std::memcpy(&f, &o, 4); return f; } }
    else if (exp == 31) { uint32_t o = sign | 0x7f800000u | (mant << 13); float f; std::memcpy(&f, &o, 4); return f; }
    else { uint32_t o = sign | ((exp - 15 + 127) << 23) | (mant << 13); float f; std::memcpy(&f, &o, 4); return f; }
    uint32_t o = sign; float f; std::memcpy(&f, &o, 4); return f;
}
}  // namespace

int main(int argc, char** argv) {
    const int64_t rows = argc > 1 ? std::atoll(argv[1]) : 10240, cols = argc > 2 ? std::atoll(argv[2]) : 2560;
    const int iters = argc > 3 ? std::atoi(argv[3]) : 50;
    const Ty tys[] = {{23, 256, 136, "IQ4_XS", cpu_iq4_xs}, {8, 32, 34, "Q8_0", cpu_q8_0},
                      {13, 256, 176, "Q5_K", cpu_q5_k}, {14, 256, 210, "Q6_K", cpu_q6_k}};
    int fails = 0;
    std::mt19937 rng(7);
    for (const Ty& t : tys) {
        const int64_t row_bytes = cols / t.be * t.bb, n = rows * cols;
        std::vector<uint8_t> blk((size_t) (rows * row_bytes));
        for (auto& x : blk) x = (uint8_t) rng();
        // a normal scale in every block (random bytes make NaN/inf scales that the comparison cannot order)
        for (int64_t b = 0; b < rows * cols / t.be; ++b) {
            uint8_t* p = blk.data() + (size_t) b * t.bb;
            const int off = (t.type == 14) ? 208 : 0;
            const __half h = __float2half(0.001f + (float) (rng() % 1000) * 1e-4f);
            std::memcpy(p + off, &h, 2);
            if (t.type == 12 || t.type == 13) { const __half m = __float2half(0.01f); std::memcpy(p + 2, &m, 2); }
        }
        uint8_t* d_b = nullptr;
        uint16_t *d_h = nullptr, *d_h2 = nullptr;
        float* d_f = nullptr;
        hipMalloc(&d_b, blk.size());
        hipMalloc(&d_h, (size_t) n * 2 + 16);
        hipMalloc(&d_h2, (size_t) n * 2 + 16);
        hipMalloc(&d_f, (size_t) n * 4);
        hipMemcpy(d_b, blk.data(), blk.size(), hipMemcpyHostToDevice);
        basalt::kernels::dequant_f16(t.type, d_b, 0, rows, cols, d_h, nullptr);
        basalt::kernels::dequant_f32(t.type, d_b, 0, rows, cols, d_f, nullptr);
        // the same output through the unaligned (scalar-store) instance
        basalt::kernels::dequant_f16(t.type, d_b, 0, rows, cols, d_h2 + 1, nullptr);
        std::vector<uint16_t> h((size_t) n), h2((size_t) n);
        std::vector<float> f((size_t) n);
        hipMemcpy(h.data(), d_h, (size_t) n * 2, hipMemcpyDeviceToHost);
        hipMemcpy(h2.data(), d_h2 + 1, (size_t) n * 2, hipMemcpyDeviceToHost);
        hipMemcpy(f.data(), d_f, (size_t) n * 4, hipMemcpyDeviceToHost);
        int64_t bad_f32 = 0, bad_scalar = 0, bad_cpu = 0;
        std::vector<float> ref(t.be);
        for (int64_t i = 0; i < n; ++i) {
            if (f32_to_f16_bits(f[(size_t) i]) != h[(size_t) i]) ++bad_f32;
            if (h[(size_t) i] != h2[(size_t) i]) ++bad_scalar;
        }
        const int64_t check_rows = std::min<int64_t>(rows, 64);
        for (int64_t r = 0; r < check_rows; ++r)
            for (int64_t b = 0; b < cols / t.be; ++b) {
                t.cpu(blk.data() + (size_t) (r * row_bytes + b * t.bb), ref.data());
                for (int k = 0; k < t.be; ++k) {
                    const float v = ref[(size_t) k];
                    const float hv = f16_bits_to_f32(h[(size_t) (r * cols + b * t.be + k)]);
                    const double e = std::fabs((double) hv - v);
                    if (e > 1e-3 * std::fabs((double) v) + 1e-6) ++bad_cpu;
                }
            }
        hipEvent_t e0, e1;
        hipEventCreate(&e0);
        hipEventCreate(&e1);
        for (int i = 0; i < 5; ++i) basalt::kernels::dequant_f16(t.type, d_b, 0, rows, cols, d_h, nullptr);
        hipEventRecord(e0);
        for (int i = 0; i < iters; ++i) basalt::kernels::dequant_f16(t.type, d_b, 0, rows, cols, d_h, nullptr);
        hipEventRecord(e1);
        hipEventSynchronize(e1);
        float ms = 0;
        hipEventElapsedTime(&ms, e0, e1);
        const double us = 1000.0 * ms / iters, gb = ((double) blk.size() + (double) n * 2) / (us * 1e3);
        const bool ok = bad_f32 == 0 && bad_scalar == 0 && bad_cpu == 0;
        if (!ok) ++fails;
        std::printf("%-7s %lld x %lld: vs f32 path %lld off, vs scalar-store %lld off, vs CPU %lld off (%s); %.1f us, %.0f GB/s\n",
                    t.name, (long long) rows, (long long) cols, (long long) bad_f32, (long long) bad_scalar,
                    (long long) bad_cpu, ok ? "ok" : "FAIL", us, gb);
        hipFree(d_b); hipFree(d_h); hipFree(d_h2); hipFree(d_f);
    }
    std::printf("dequant_f16_parity: %s\n", fails ? "FAILED" : "OK");
    return fails ? 1 : 0;
}
