// GFX900-compatible scalar conversion for the OCP E4M3 finite encoding.
#pragma once

#include <cstdint>

#if defined(__HIPCC__)
#define BASALT_MISTRAL5_HOST_DEVICE __host__ __device__
#else
#define BASALT_MISTRAL5_HOST_DEVICE
#endif

namespace basalt::models::mistral5::fp8 {

BASALT_MISTRAL5_HOST_DEVICE inline uint32_t round_shift_rne(uint32_t value, uint32_t shift) {
    if (shift == 0) return value;

    const uint32_t quotient = value >> shift;
    const uint32_t mask = (uint32_t{1} << shift) - 1u;
    const uint32_t remainder = value & mask;
    const uint32_t halfway = uint32_t{1} << (shift - 1u);
    return quotient + static_cast<uint32_t>(remainder > halfway || (remainder == halfway && (quotient & 1u)));
}

// Convert FP32 to OCP E4M3 with round-to-nearest-even and finite saturation.
BASALT_MISTRAL5_HOST_DEVICE inline uint8_t from_float(float value) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, value);
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const uint32_t magnitude = bits & 0x7fffffffu;
    const uint32_t exponent = (magnitude >> 23) & 0xffu;
    const uint32_t mantissa = magnitude & 0x7fffffu;

    if (exponent == 0xffu) {
        return static_cast<uint8_t>(sign | (mantissa == 0 ? 0x7eu : 0x7fu));
    }

    // E4M3's largest finite value is 448 (0x7e for positive values).
    if (magnitude >= 0x43e00000u) return static_cast<uint8_t>(sign | 0x7eu);
    if (exponent == 0u) return sign;

    const int unbiased = static_cast<int>(exponent) - 127;
    if (unbiased < -10) return sign;

    if (unbiased < -6) {
        const uint32_t significand = 0x800000u | mantissa;
        const uint32_t subnormal = round_shift_rne(significand, static_cast<uint32_t>(14 - unbiased));
        return static_cast<uint8_t>(sign | (subnormal >= 8u ? 0x08u : subnormal));
    }

    uint32_t encoded_exponent = static_cast<uint32_t>(unbiased + 7);
    uint32_t encoded_mantissa = round_shift_rne(mantissa, 20u);
    if (encoded_mantissa == 8u) {
        ++encoded_exponent;
        encoded_mantissa = 0u;
    }

    if (encoded_exponent > 15u || (encoded_exponent == 15u && encoded_mantissa > 6u)) {
        return static_cast<uint8_t>(sign | 0x7eu);
    }

    return static_cast<uint8_t>(sign | (encoded_exponent << 3) | encoded_mantissa);
}

// Convert OCP E4M3 to FP32. Codes 0x7f and 0xff are the format's NaNs.
BASALT_MISTRAL5_HOST_DEVICE inline float to_float(uint8_t value) {
    const uint32_t sign = static_cast<uint32_t>(value & 0x80u) << 24;
    const uint32_t exponent = (value >> 3) & 0x0fu;
    const uint32_t mantissa = value & 0x07u;

    if (exponent == 0u) {
        if (mantissa == 0u) return __builtin_bit_cast(float, sign);

        uint32_t top_bit = 2u;
        while ((mantissa & (1u << top_bit)) == 0u) --top_bit;
        const uint32_t fp32_exponent = top_bit + 118u;
        const uint32_t fp32_mantissa = (mantissa - (1u << top_bit)) << (23u - top_bit);
        return __builtin_bit_cast(float, sign | (fp32_exponent << 23) | fp32_mantissa);
    }

    if (exponent == 15u && mantissa == 7u) {
        return __builtin_bit_cast(float, sign | 0x7fc00000u);
    }

    const uint32_t fp32_exponent = exponent + 120u;
    const uint32_t fp32_mantissa = mantissa << 20;
    return __builtin_bit_cast(float, sign | (fp32_exponent << 23) | fp32_mantissa);
}

}  // namespace basalt::models::mistral5::fp8

#undef BASALT_MISTRAL5_HOST_DEVICE
