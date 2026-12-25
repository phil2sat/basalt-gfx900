// include/basalt/kernels/narrow_bf16.cuh - FP8 E4M3 and FP4 E2M1 codes as bf16x2 for GFX900 HIP kernels.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include "basalt/kernels/hip_ops.hpp"

#include <cstdint>

namespace basalt::kernels {

__device__ __forceinline__ unsigned pack_bf16x2(const __hip_bfloat162 value) {
    return __builtin_bit_cast(unsigned, static_cast<__hip_bfloat162_raw>(value));
}

__device__ __forceinline__ __hip_bfloat162 unpack_bf16x2(const unsigned value) {
    return __hip_bfloat162(__builtin_bit_cast(__hip_bfloat162_raw, value));
}

/// Packed bf16x2 multiply with round-to-nearest-even.
__device__ __forceinline__ unsigned bf16x2_mul(unsigned a, unsigned b) {
    const float2 fa = __bfloat1622float2(unpack_bf16x2(a));
    const float2 fb = __bfloat1622float2(unpack_bf16x2(b));
    return pack_bf16x2(__floats2bfloat162_rn(fa.x * fb.x, fa.y * fb.y));
}

/// Convert packed fp16 values to bf16 through fp32; every input value is exact in fp32.
__device__ __forceinline__ unsigned f16x2_bf16x2(unsigned packed) {
    const __half2_raw raw = __builtin_bit_cast(__half2_raw, packed);
    const float2 values = __half22float2(__half2(raw));
    return pack_bf16x2(__floats2bfloat162_rn(values.x, values.y));
}

/// Convert two E4M3 bytes (low byte first) to packed bf16x2 through the HIP fp8 conversion.
__device__ __forceinline__ unsigned e4m3x2_bf16x2_via_f16(unsigned packed) {
    const __half2_raw raw =
        __hip_cvt_fp8x2_to_halfraw2(static_cast<__hip_fp8x2_storage_t>(packed & 0xffffu), __HIP_E4M3);
    return f16x2_bf16x2(__builtin_bit_cast(unsigned, raw));
}

/// Convert four bytes containing pairs of E2M1 nibbles to packed bf16x2 values.
__device__ __forceinline__ void e2m1x8_bf16x2_via_f16(unsigned packed, unsigned (&out)[4]) {
    static constexpr uint16_t kLut[8] = {
        0x0000u, 0x3f00u, 0x3f80u, 0x3fc0u, 0x4000u, 0x4040u, 0x4080u, 0x40c0u
    };
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned byte_value = (packed >> (8 * i)) & 0xffu;
        const unsigned low = byte_value & 15u;
        const unsigned high = byte_value >> 4;
        const uint32_t low_bits = static_cast<uint32_t>(kLut[low & 7u]) | ((low & 8u) << 12);
        const uint32_t high_bits = static_cast<uint32_t>(kLut[high & 7u]) | ((high & 8u) << 12);
        out[i] = low_bits | (high_bits << 16);
    }
}

/// Convert two E4M3 bytes (low byte first) to packed bf16x2.
__device__ __forceinline__ unsigned e4m3x2_bf16x2(unsigned packed) {
    return e4m3x2_bf16x2_via_f16(packed);
}

/// Convert eight E2M1 values to bf16x2 pairs and apply the packed bf16x2 scale.
__device__ __forceinline__ void e2m1x8_bf16x2_scaled(unsigned packed, unsigned scale, unsigned (&out)[4]) {
    unsigned values[4];
    e2m1x8_bf16x2_via_f16(packed, values);
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i] = bf16x2_mul(values[i], scale);
}

}  // namespace basalt::kernels
