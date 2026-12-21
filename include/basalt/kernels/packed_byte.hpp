// include/basalt/kernels/packed_byte.hpp - byte reads out of register values by shift.
#pragma once

#include <cstdint>
#if defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif

/// Byte `index` of a packed word by shift: bytes of a register value are taken this way, not through a byte pointer.
__device__ __forceinline__ uint32_t packed_byte(uint32_t word, int index) { return (word >> (8 * index)) & 0xffu; }
__device__ __forceinline__ uint32_t packed_byte(int2 words, int index) {
    return packed_byte(index < 4 ? (uint32_t) words.x : (uint32_t) words.y, index & 3);
}
__device__ __forceinline__ uint32_t packed_byte(uint2 words, int index) {
    return packed_byte(index < 4 ? words.x : words.y, index & 3);
}
/// Byte `index` of a packed word as a signed 8-bit value.
__device__ __forceinline__ int packed_s8(uint32_t word, int index) { return (int) (int8_t) packed_byte(word, index); }
/// CUDA-compatible byte permutation with native GFX900 selection for non-sign-extending selectors.
__device__ __forceinline__ uint32_t packed_byte_permute(uint32_t x, uint32_t y, uint32_t selector) {
#if defined(__HIP_PLATFORM_AMD__)
    if ((selector & 0x8888u) == 0u) {
        const uint32_t control = (selector & 0x0007u) |
                                 ((selector & 0x0070u) << 4) |
                                 ((selector & 0x0700u) << 8) |
                                 ((selector & 0x7000u) << 12);
        return __builtin_amdgcn_perm(y, x, control);
    }
#else
    return __byte_perm(x, y, selector);
#endif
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

/// The Q4_K / Q5_K scales (bytes 0..1) and mins (bytes 2..3) the two aux halves hold, as one word.
__device__ __forceinline__ uint32_t pack_scale_min(const uint16_t aux[2]) { return (uint32_t) aux[0] | ((uint32_t) aux[1] << 16); }
