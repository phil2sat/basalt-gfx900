// include/basalt/kernels/dp4a.hpp - GFX900 byte dot product and polling backoff helpers.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#if !defined(__HIP_PLATFORM_AMD__)
#error "basalt::kernels::dp4a.hpp requires the AMD HIP backend"
#endif

#if !defined(__gfx900__) && !defined(BASALT_HIP_GFX900)
#error "basalt::kernels::dp4a.hpp is supported only by the GFX900 HIP target"
#endif

/// Signed four-lane int8 dot product with a 32-bit accumulator.
__device__ __forceinline__ int basalt_dp4a(int a, int b, int c) {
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

/// Unsigned four-lane uint8 dot product with a 32-bit accumulator.
__device__ __forceinline__ unsigned int basalt_dp4a(unsigned int a, unsigned int b, unsigned int c) {
    unsigned int result = c;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int av = (a >> (8 * i)) & 0xffu;
        const unsigned int bv = (b >> (8 * i)) & 0xffu;
        result += av * bv;
    }
    return result;
}

#define DP4A(a, b, c) basalt_dp4a((a), (b), (c))

/// Yield the wave while a doorbell flag is being polled.
__device__ __forceinline__ void spin_pause() {
    __builtin_amdgcn_s_sleep(1);
}
