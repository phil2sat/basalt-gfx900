// include/basalt/kernels/q8_1_finite.hpp - finite q8_1 activation scales and sums.
#pragma once

#include <chrono>
#include <hip/hip_fp16.h>

namespace basalt::kernels {

constexpr float kHalfMax = 65504.0f;

__device__ __forceinline__ float q8_1_finite(const float value) {
    return fabsf(value) > kHalfMax ? copysignf(kHalfMax, value) : value;
}

/// The block's quantized value of xi for finite scale d; amax == 0 denotes an all-zero block.
__device__ __forceinline__ int8_t q8_1_quant(const float xi, const float d, const float amax) {
    if (amax == 0.0f) return 0;
    const float q = roundf(xi / d);
    return static_cast<int8_t>(q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
}

__device__ __forceinline__ half2 q8_1_ds(const float d, const float sum) {
    return __halves2half2(__float2half(q8_1_finite(d)), __float2half(q8_1_finite(sum)));
}

}  // namespace basalt::kernels
