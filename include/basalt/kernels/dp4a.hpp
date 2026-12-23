// include/basalt/kernels/dp4a.hpp - GFX900 byte dot products and the doorbell pause.
#pragma once

#include <cstdint>
#include <chrono>
#include <hip/hip_runtime.h>

namespace basalt::kernels {

// GFX900 has no V_DOT4 byte-dot instruction. Keep the CUDA DP4A arithmetic contract with
// explicit byte extraction so the compiler emits only instructions supported by gfx900.
__device__ __forceinline__ int dp4a(int a, int b, int accumulator) {
    const uint32_t ua = static_cast<uint32_t>(a);
    const uint32_t ub = static_cast<uint32_t>(b);
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        int av = static_cast<int>((ua >> (lane * 8)) & 0xffu);
        int bv = static_cast<int>((ub >> (lane * 8)) & 0xffu);
        av = (av ^ 0x80) - 0x80;
        bv = (bv ^ 0x80) - 0x80;
        accumulator += av * bv;
    }
    return accumulator;
}

__device__ __forceinline__ uint32_t dp4a(uint32_t a, uint32_t b, uint32_t accumulator) {
#pragma unroll
    for (int lane = 0; lane < 4; ++lane) {
        const uint32_t av = (a >> (lane * 8)) & 0xffu;
        const uint32_t bv = (b >> (lane * 8)) & 0xffu;
        accumulator += av * bv;
    }
    return accumulator;
}

}  // namespace basalt::kernels

#define DP4A(a, b, c) ::basalt::kernels::dp4a((a), (b), (c))

/// Yield the thread while a doorbell flag is being polled.
__device__ __forceinline__ void spin_pause() {
    __builtin_amdgcn_s_sleep(1);
}
