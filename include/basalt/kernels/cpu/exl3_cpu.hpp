// include/basalt/kernels/cpu/exl3_cpu.hpp - the EXL3 trellis' scalar helpers (CPU), for an EXL3 n-gram table.
//
// ExLlamaV3's exl3_ngram_trellis stores 160 values as a tail-biting ring of K-bit symbols; the value of a step is a
// function of its 16-bit state alone, through the byte sum of the state multiplied by 0x83DCD12D (mod 2^32) - see
// exl3_ring_dequant_row in models/qwen4exp/kernels/ngram.hpp, which is the specification these two implement.
//
// Only an EXL3 per-layer-embedding table reads them: a pack whose table is BF16, F16, F32, IQ4_NL, Q5_0, Q5_1 or
// Q8_0 never calls them.  They are here (and not in a kernel) because the row dequantizer that uses them is CPU code
// that a test can call without a GPU.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::kernels::cpu {

/// The byte sum of a 32-bit word: the sum of its four bytes, 0 .. 1020.
inline int exl3_bytesum(uint32_t state) {
    const uint32_t x = state * 0x83DCD12Du;   // mod 2^32
    return (int) (x & 0xffu) + (int) ((x >> 8) & 0xffu) + (int) ((x >> 16) & 0xffu) + (int) (x >> 24);
}

/// The value one step's byte sum stands for: `fp16(fma(1024 + S, 0x1eee, 0xc931))`, the two constants being fp16
/// patterns widened to float (the trellis' own table builder), the sum then rounded to fp16 as the table stores it.
inline float exl3_mul1_of_sum(int s) {
    const auto f16 = [](uint16_t bits) -> float {
        const bool neg = (bits & 0x8000u) != 0;
        const int exp = (bits >> 10) & 0x1f;
        const int man = bits & 0x3ff;
        float v;
        if (exp == 0) v = std::ldexp((float) man, -24);
        else if (exp == 31) v = man == 0 ? INFINITY : NAN;
        else v = std::ldexp((float) (man | 0x400), exp - 25);
        return neg ? -v : v;
    };
    const float x = std::fma((float) (1024 + s), f16(0x1eee), f16(0xc931));
    // fp16(x), nearest-even: the table the kernels index holds halfs
    if (!(x == x) || x > 65504.0f || x < -65504.0f) return x;
    return std::ldexp(std::nearbyint(std::ldexp(x, 11)), -11);
}

}  // namespace basalt::kernels::cpu
