// include/basalt/kernels/wave32.hpp - the 32-lane logical warp the GFX900 sources are written in.
//
// GFX900 is wave64.  main's include/basalt/hip_shim/cuda_runtime.h maps the CUDA-style 32-lane logical warp onto the
// two halves of the physical wave: HIP's shuffles take a width of 32, and the ballot and match read the wave's 64
// bits and keep the half this lane is in.  Same mapping, in HIP's own names.
#pragma once

#include <hip/hip_runtime.h>

// Host translation units include the kernel headers too and have no device intrinsics: this is device code only.
#if defined(__HIPCC__) || defined(__HIP_DEVICE_COMPILE__)

namespace basalt::kernels {

__device__ __forceinline__ unsigned wave32_ballot(int predicate) {
    return static_cast<unsigned>((__ballot(predicate) >> (threadIdx.x & 32)) & 0xffffffffull);
}

__device__ __forceinline__ int wave32_any(int predicate) { return wave32_ballot(predicate) != 0; }
__device__ __forceinline__ int wave32_all(int predicate) { return wave32_ballot(predicate) == wave32_ballot(1); }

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

template <typename T>
__device__ __forceinline__ T __shfl_w32(T v, int l, int width = 32) { return __shfl(v, l, width); }
template <typename T>
__device__ __forceinline__ T __shfl_xor_w32(T v, int o, int width = 32) { return __shfl_xor(v, o, width); }
template <typename T>
__device__ __forceinline__ T __shfl_up_w32(T v, unsigned d, int width = 32) { return __shfl_up(v, d, width); }
template <typename T>
__device__ __forceinline__ T __shfl_down_w32(T v, unsigned d, int width = 32) { return __shfl_down(v, d, width); }

}  // namespace basalt::kernels

#endif  // __HIPCC__
