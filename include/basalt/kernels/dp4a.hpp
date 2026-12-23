// include/basalt/kernels/dp4a.hpp - GFX900 byte dot products and the doorbell pause.
#pragma once

#include <cstdint>
#include <chrono>
#include <hip/hip_runtime.h>

namespace basalt::kernels {

// GFX900 has no V_DOT4 byte-dot instruction. Keep the HIP DP4A arithmetic contract with
// explicit byte extraction so the compiler emits only instructions supported by gfx900.
__device__ __forceinline__ int dp4a(int a, int b, int accumulator) {
    // gfx900 has no V_DOT4 byte-dot instruction.  llama.cpp's HIP backend (and main's shim) uses the GCN5
    // byte-select sequence: 4 v_mul_i32_i24 + 2 v_add3_u32 = 6 instructions for 4 MACs, the same arithmetic as
    // the byte loop below but without its masks and shifts.
    int c = accumulator;
    int tmp1;
    int tmp2;
    asm volatile(
        "v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0\n"
        "v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1\n"
        "v_add3_u32 %0, %1, %2, %0\n"
        "v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2\n"
        "v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3\n"
        "v_add3_u32 %0, %1, %2, %0\n"
        : "+v"(c), "=&v"(tmp1), "=&v"(tmp2)
        : "v"(a), "v"(b));
    return c;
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
