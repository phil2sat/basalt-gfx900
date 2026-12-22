// src/kernels/cuda/native_mxfp8_mmvq_hip.cu - software MXFP8 MMVQ for GFX900 wave64 devices.
//
// The source weights stay in GGML block_mxfp8 form:
//   4 UE8M0 sub-block scales, followed by 128 E4M3 values (132 bytes per 128 values).
// Activations are Q8_1 rows:
//   FP16 scale, FP16 sum, then 32 signed int8 values (36 bytes).
//
// This kernel deliberately uses block-wide shared-memory reductions instead of warp32 shuffles or tensor-core
// instructions. It is the portable GFX900 baseline for decode and short prefill windows.

#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <hip/hip_runtime.h>

#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int kMxValues = 128;
constexpr int kMxScaleCount = 4;
constexpr int kMxBlockBytes = 132;
constexpr int kQ8Values = 32;
constexpr int kQ8BlockBytes = 36;
constexpr int kThreads = 256;
constexpr int kRowsPerCta = 4;

__device__ __forceinline__ float ue8m0_to_float(uint8_t value) {
    if (value == 0xffu) return 0.0f;
    return ldexpf(1.0f, static_cast<int>(value) - 127);
}

// Decode the OCP E4M3 finite-only encoding used by GGML block_mxfp8.
__device__ __forceinline__ float e4m3_to_float(uint8_t value) {
    const bool negative = (value & 0x80u) != 0;
    const int exponent = (value >> 3) & 0x0f;
    const int mantissa = value & 0x07;
    float result;
    if (exponent == 0) {
        result = ldexpf(static_cast<float>(mantissa), -9);
    } else if (exponent == 15 && mantissa == 7) {
        result = nanf("");
    } else {
        result = ldexpf(1.0f + static_cast<float>(mantissa) * 0.125f, exponent - 7);
    }
    return negative ? -result : result;
}

__global__ void mxfp8_mmvq_gfx900_kernel(const uint8_t* __restrict__ weights,
                                         const uint8_t* __restrict__ activations,
                                         float* __restrict__ output,
                                         int n_in, int n_out, int ncols) {
    __shared__ float partial[kRowsPerCta][kThreads];

    const int tid = static_cast<int>(threadIdx.x);
    const int column = static_cast<int>(blockIdx.y);
    const int first_row = static_cast<int>(blockIdx.x) * kRowsPerCta;
    const int64_t weight_row_bytes = static_cast<int64_t>(n_in / kMxValues) * kMxBlockBytes;
    const int64_t activation_column_bytes = static_cast<int64_t>(n_in / kQ8Values) * kQ8BlockBytes;
    const uint8_t* x = activations + static_cast<int64_t>(column) * activation_column_bytes;

    float sums[kRowsPerCta] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int index = tid; index < n_in; index += kThreads) {
        const int q8_block_index = index / kQ8Values;
        const int q8_value_index = index % kQ8Values;
        const uint8_t* q8 = x + static_cast<int64_t>(q8_block_index) * kQ8BlockBytes;
        const uint16_t scale_bits = static_cast<uint16_t>(q8[0]) |
                                    (static_cast<uint16_t>(q8[1]) << 8);
        const float activation_scale = f32_from_f16(scale_bits);
        const int8_t activation_value = static_cast<int8_t>(q8[4 + q8_value_index]);
        const float scaled_activation = activation_scale * static_cast<float>(activation_value);

        const int mx_block_index = index / kMxValues;
        const int mx_value_index = index % kMxValues;
        const int mx_scale_index = mx_value_index / kQ8Values;
        const int mx_code_index = mx_value_index;
        for (int row = 0; row < kRowsPerCta; ++row) {
            const int output_row = first_row + row;
            if (output_row >= n_out) continue;
            const uint8_t* mx = weights + static_cast<int64_t>(output_row) * weight_row_bytes +
                                static_cast<int64_t>(mx_block_index) * kMxBlockBytes;
            const float weight_scale = ue8m0_to_float(mx[mx_scale_index]);
            const float weight_value = e4m3_to_float(mx[kMxScaleCount + mx_code_index]);
            sums[row] = fmaf(scaled_activation, weight_scale * weight_value, sums[row]);
        }
    }

    for (int row = 0; row < kRowsPerCta; ++row) partial[row][tid] = sums[row];
    __syncthreads();

    for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
        if (tid < offset) {
#pragma unroll
            for (int row = 0; row < kRowsPerCta; ++row) {
                partial[row][tid] += partial[row][tid + offset];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
#pragma unroll
        for (int row = 0; row < kRowsPerCta; ++row) {
            const int output_row = first_row + row;
            if (output_row < n_out) output[static_cast<int64_t>(column) * n_out + output_row] = partial[row][0];
        }
    }
}

}  // namespace

void native_mxfp8_mmvq(const void* weights, const void* x_q8_1, float* y,
                        int n_in, int n_out, int ncols, void* stream) {
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr ||
        n_in <= 0 || n_in % kMxValues != 0 || n_out <= 0 || ncols <= 0) {
        throw std::invalid_argument("native_mxfp8_mmvq: invalid GFX900 matrix or activation shape");
    }

    const dim3 grid(static_cast<unsigned>((n_out + kRowsPerCta - 1) / kRowsPerCta),
                    static_cast<unsigned>(ncols));
    mxfp8_mmvq_gfx900_kernel<<<grid, kThreads, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        static_cast<const uint8_t*>(weights), static_cast<const uint8_t*>(x_q8_1), y, n_in, n_out, ncols);
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(std::string("native_mxfp8_mmvq: ") + hipGetErrorString(error));
    }
}

}  // namespace basalt::kernels
