// include/basalt/kernels/wave32.hpp - the 32-lane logical warp the GFX900 sources are written in.
//
// GFX900 is wave64.  main's include/basalt/hip_shim/cuda_runtime.h maps the CUDA-style 32-lane logical warp onto the
// two halves of the physical wave: HIP's shuffles take a width of 32, and the ballot and match read the wave's 64
// bits and keep the half this lane is in.  Same mapping, in HIP's own names.
#pragma once

#include <hip/hip_runtime.h>

namespace basalt::kernels {

__device__ __forceinline__ unsigned wave32_ballot(int predicate) {
    return static_cast<unsigned>((__ballot(predicate) >> (threadIdx.x & 32)) & 0xffffffffull);
}

template <typename T>
__device__ __forceinline__ unsigned wave32_match_any(T value) {
    unsigned peers = 0;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const T other = __shfl(value, i, 32);
        if (other == value) peers |= 1u << i;
    }
    return peers;
}

__device__ __forceinline__ float __shfl_w32(float v, int l) { return __shfl(v, l, 32); }
__device__ __forceinline__ double __shfl_w32(double v, int l) { return __shfl(v, l, 32); }
__device__ __forceinline__ int __shfl_w32(int v, int l) { return __shfl(v, l, 32); }
__device__ __forceinline__ unsigned __shfl_w32(unsigned v, int l) { return __shfl(v, l, 32); }
__device__ __forceinline__ float __shfl_xor_w32(float v, int o) { return __shfl_xor(v, o, 32); }
__device__ __forceinline__ double __shfl_xor_w32(double v, int o) { return __shfl_xor(v, o, 32); }
__device__ __forceinline__ int __shfl_xor_w32(int v, int o) { return __shfl_xor(v, o, 32); }
__device__ __forceinline__ unsigned __shfl_xor_w32(unsigned v, int o) { return __shfl_xor(v, o, 32); }
__device__ __forceinline__ int __shfl_up_w32(int v, unsigned d) { return __shfl_up(v, d, 32); }
__device__ __forceinline__ float __shfl_up_w32(float v, unsigned d) { return __shfl_up(v, d, 32); }
__device__ __forceinline__ unsigned __shfl_up_w32(unsigned v, unsigned d) { return __shfl_up(v, d, 32); }
__device__ __forceinline__ unsigned long long __shfl_up_w32(unsigned long long v, unsigned d) {
    return __shfl_up(v, d, 32);
}
__device__ __forceinline__ int __shfl_down_w32(int v, unsigned d) { return __shfl_down(v, d, 32); }
__device__ __forceinline__ float __shfl_down_w32(float v, unsigned d) { return __shfl_down(v, d, 32); }
__device__ __forceinline__ unsigned __shfl_down_w32(unsigned v, unsigned d) { return __shfl_down(v, d, 32); }

}  // namespace basalt::kernels
