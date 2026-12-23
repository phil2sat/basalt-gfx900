// include/basalt/kernels/packed_byte.hpp - GFX900 byte extraction and permutation helpers.
#pragma once

#include <chrono>
#include <hip/hip_runtime.h>

#include <cstdint>

/// Byte `index` of a packed word, extracted by shifts rather than a byte pointer.
__device__ __forceinline__ uint32_t packed_byte(uint32_t word, int index) {
    return (word >> (8 * index)) & 0xffu;
}

__device__ __forceinline__ uint32_t packed_byte(int2 words, int index) {
    return packed_byte(index < 4 ? static_cast<uint32_t>(words.x) : static_cast<uint32_t>(words.y), index & 3);
}

__device__ __forceinline__ uint32_t packed_byte(uint2 words, int index) {
    return packed_byte(index < 4 ? words.x : words.y, index & 3);
}

/// Byte `index` of a packed word as a signed 8-bit value.
__device__ __forceinline__ int packed_s8(uint32_t word, int index) {
    return static_cast<int>(static_cast<int8_t>(packed_byte(word, index)));
}

/// Select bytes using GFX900's v_perm_b32 for non-sign-extending selectors and scalar shifts otherwise.
__device__ __forceinline__ uint32_t packed_byte_permute(uint32_t x, uint32_t y, uint32_t selector) {
    if ((selector & 0x8888u) == 0u) {
        const uint32_t control = (selector & 0x0007u) |
                                 ((selector & 0x0070u) << 4) |
                                 ((selector & 0x0700u) << 8) |
                                 ((selector & 0x7000u) << 12);
        return __builtin_amdgcn_perm(y, x, control);
    }

    uint32_t result = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned select = (selector >> (4 * i)) & 0x0fu;
        const unsigned index = select & 7u;
        const uint32_t source = index < 4u ? x : y;
        const uint32_t value = (source >> (8 * (index & 3u))) & 0xffu;
        const uint32_t output = (select & 8u) != 0u ? ((value & 0x80u) != 0u ? 0xffu : 0u) : value;
        result |= output << (8 * i);
    }
    return result;
}

/// Absolute values of four packed signed bytes. The -128 magnitude remains 128.
__device__ __forceinline__ uint32_t packed_abs_s8x4(uint32_t value) {
    uint32_t result = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int lane = static_cast<int>((value >> (8 * i)) & 0xffu);
        if ((lane & 0x80) != 0) lane -= 0x100;
        const uint32_t magnitude = static_cast<uint32_t>(lane < 0 ? -lane : lane);
        result |= (magnitude & 0xffu) << (8 * i);
    }
    return result;
}

/// Four packed byte comparisons: each unequal byte becomes 0xff, each equal byte becomes 0.
__device__ __forceinline__ uint32_t packed_byte_ne4(uint32_t a, uint32_t b) {
    uint32_t result = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t av = (a >> (8 * i)) & 0xffu;
        const uint32_t bv = (b >> (8 * i)) & 0xffu;
        if (av != bv) result |= 0xffu << (8 * i);
    }
    return result;
}

/// Four independent unsigned byte subtractions modulo 256.
__device__ __forceinline__ uint32_t packed_byte_sub4(uint32_t a, uint32_t b) {
    uint32_t result = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        result |= ((((a >> (8 * i)) & 0xffu) - ((b >> (8 * i)) & 0xffu)) & 0xffu) << (8 * i);
    return result;
}

/// Four independent unsigned byte additions modulo 256.
__device__ __forceinline__ uint32_t packed_byte_add4(uint32_t a, uint32_t b) {
    uint32_t result = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i)
        result |= (((a >> (8 * i)) + (b >> (8 * i))) & 0xffu) << (8 * i);
    return result;
}

/// Four independent signed-byte subtractions with saturation to [-128, 127].
__device__ __forceinline__ uint32_t packed_s8_sub_sat4(uint32_t a, uint32_t b) {
    uint32_t result = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int av = static_cast<int>((a >> (8 * i)) & 0xffu);
        int bv = static_cast<int>((b >> (8 * i)) & 0xffu);
        if (av & 0x80) av -= 0x100;
        if (bv & 0x80) bv -= 0x100;
        const int difference = av - bv;
        const int saturated = difference > 127 ? 127 : (difference < -128 ? -128 : difference);
        result |= (static_cast<uint32_t>(saturated) & 0xffu) << (8 * i);
    }
    return result;
}

/// The Q4_K / Q5_K scales (bytes 0..1) and mins (bytes 2..3) the two aux halves hold, as one word.
__device__ __forceinline__ uint32_t pack_scale_min(const uint16_t aux[2]) {
    return static_cast<uint32_t>(aux[0]) | (static_cast<uint32_t>(aux[1]) << 16);
}
