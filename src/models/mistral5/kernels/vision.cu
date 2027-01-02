// Mistral5 vision preprocessing and activation kernels for HIP/GFX900.
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/models/mistral5/vision_math.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace basalt::models::mistral5 {
namespace {

constexpr int kThreads = 256;

void check(const char* operation) {
    const auto status = hipGetLastError();
    if (status != hipSuccess) {
        throw std::runtime_error(std::string("mistral5 vision ") + operation + ": " + hipGetErrorString(status));
    }
}

__device__ __forceinline__ uint16_t to_fp16(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exponent = (bits >> 23) & 0xffu;
    const uint32_t mantissa = bits & 0x7fffffu;

    if (exponent == 0xffu) {
        if (mantissa == 0) return static_cast<uint16_t>(sign | 0x7c00u);
        const uint16_t payload = static_cast<uint16_t>(mantissa >> 13);
        return static_cast<uint16_t>(sign | 0x7c00u | (payload ? payload : 1u));
    }
    if (exponent == 0) return sign;

    const int unbiased = static_cast<int>(exponent) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7c00u);

    if (unbiased >= -14) {
        uint32_t half_exponent = static_cast<uint32_t>(unbiased + 15) << 10;
        uint32_t half_mantissa = mantissa >> 13;
        const uint32_t remainder = mantissa & 0x1fffu;
        if (remainder > 0x1000u || (remainder == 0x1000u && (half_mantissa & 1u))) {
            ++half_mantissa;
            if (half_mantissa == 0x400u) {
                half_mantissa = 0;
                half_exponent += 0x400u;
                if (half_exponent >= 0x7c00u) return static_cast<uint16_t>(sign | 0x7c00u);
            }
        }
        return static_cast<uint16_t>(sign | half_exponent | half_mantissa);
    }

    if (unbiased < -25) return sign;
    const uint32_t significand = 0x800000u | mantissa;
    const uint32_t shift = static_cast<uint32_t>(-unbiased - 1);
    uint32_t half_mantissa = significand >> shift;
    const uint32_t mask = (1u << shift) - 1u;
    const uint32_t remainder = significand & mask;
    const uint32_t halfway = 1u << (shift - 1u);
    if (remainder > halfway || (remainder == halfway && (half_mantissa & 1u))) ++half_mantissa;
    return static_cast<uint16_t>(sign | half_mantissa);
}

__device__ float reduce_sum(float value, float* shared) {
    shared[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) shared[threadIdx.x] += shared[threadIdx.x + stride];
        __syncthreads();
    }
    return shared[0];
}

__device__ float reduce_max(float value, float* shared) {
    shared[threadIdx.x] = value;
    __syncthreads();
    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) shared[threadIdx.x] = fmaxf(shared[threadIdx.x], shared[threadIdx.x + stride]);
        __syncthreads();
    }
    return shared[0];
}

// Convert planar [3][gy * patch][gx * patch] pixels into row-major patch vectors.
__global__ void patches_kernel(const float* planar, int gx, int gy, int patch, int patch_area, float* out) {
    const int patch_row = blockIdx.x;
    const int patch_x = patch_row % gx;
    const int patch_y = patch_row / gx;
    const int image_width = gx * patch;
    const int image_height = gy * patch;

    for (int i = threadIdx.x; i < 3 * patch_area; i += blockDim.x) {
        const int channel = i / patch_area;
        const int offset = i - channel * patch_area;
        const int dy = offset / patch;
        const int dx = offset - dy * patch;
        const size_t source = ((size_t) channel * image_height + (size_t) patch_y * patch + dy) * image_width +
                              (size_t) patch_x * patch + dx;
        out[(size_t) patch_row * 3 * patch_area + i] = planar[source];
    }
}

// RMS-normalize one row and write FP16 values using round-to-nearest-even.
__global__ void rms_fp16_kernel(const float* x, const float* w, int n, float eps, uint16_t* out) {
    const int row = blockIdx.x;
    const float* input = x + (size_t) row * n;
    uint16_t* output = out + (size_t) row * n;
    __shared__ float shared[kThreads];

    float sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float value = input[i];
        sum = fmaf(value, value, sum);
    }
    const float square_sum = reduce_sum(sum, shared);
    const float scale = rsqrtf(square_sum / static_cast<float>(n) + eps);

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        output[i] = to_fp16(input[i] * scale * w[i]);
    }
}

// Apply the 2D rotary embedding to Q/K and convert Q/K/V to FP16.
__global__ void qkv_rope_kernel(const float* qkv, int gx, int heads, int hd, float theta,
                                uint16_t* q, uint16_t* k, uint16_t* v) {
    const int row = blockIdx.x;
    const int row_width = heads * hd;
    const int grid_y = row / gx;
    const int grid_x = row - grid_y * gx;
    const float* input = qkv + (size_t) row * 3 * row_width;
    uint16_t* q_row = q + (size_t) row * row_width;
    uint16_t* k_row = k + (size_t) row * row_width;
    uint16_t* v_row = v + (size_t) row * row_width;

    for (int pair_index = threadIdx.x; pair_index < row_width / 2; pair_index += blockDim.x) {
        const int head = pair_index / (hd / 2);
        const int pair = pair_index - head * (hd / 2);
        const int column = head * hd + pair * 2;
        const float angle = pixtral_rope_angle(pair, hd, grid_y, grid_x, theta);
        float sine = 0.0f, cosine = 0.0f;
        sincosf(angle, &sine, &cosine);

        const float q0 = input[column];
        const float q1 = input[column + 1];
        const float k0 = input[row_width + column];
        const float k1 = input[row_width + column + 1];

        q_row[column] = to_fp16(q0 * cosine - q1 * sine);
        q_row[column + 1] = to_fp16(q0 * sine + q1 * cosine);
        k_row[column] = to_fp16(k0 * cosine - k1 * sine);
        k_row[column + 1] = to_fp16(k0 * sine + k1 * cosine);
    }

    for (int i = threadIdx.x; i < row_width; i += blockDim.x) {
        v_row[i] = to_fp16(input[2 * row_width + i]);
    }
}

// Stable softmax for each row, with the reduction order fixed by one block.
__global__ void softmax_fp16_kernel(const float* scores, int n, uint16_t* probabilities) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const float* input = scores + row * n;
    uint16_t* output = probabilities + row * n;
    __shared__ float shared[kThreads];

    float local_max = -INFINITY;
    for (int i = threadIdx.x; i < n; i += blockDim.x) local_max = fmaxf(local_max, input[i]);
    const float maximum = reduce_max(local_max, shared);

    float local_sum = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) local_sum += expf(input[i] - maximum);
    const float denominator = reduce_sum(local_sum, shared);

    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        output[i] = to_fp16(expf(input[i] - maximum) / denominator);
    }
}

__device__ __forceinline__ float silu(float value) {
    return value / (1.0f + expf(-value));
}

__global__ void swiglu_kernel(const float* gu, int f, int64_t count, uint16_t* out) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int64_t row = index / f;
    const int column = static_cast<int>(index - row * f);
    const float* input = gu + row * (2 * static_cast<int64_t>(f));
    const float gate = input[column];
    const float up = input[f + column];
    out[index] = to_fp16(silu(gate) * up);
}

// Concatenate the 2x2 patch neighbourhood in the channel-major order used by F.unfold.
__global__ void unfold2_kernel(const uint16_t* x, int gx, int gy, int width, uint16_t* out) {
    const int merged_width = gx / 2;
    const int merged_height = gy / 2;
    const int merged_rows = merged_width * merged_height;
    const int64_t total = static_cast<int64_t>(merged_rows) * width * 4;
    const int64_t start = static_cast<int64_t>(blockIdx.x) * blockDim.x;

    for (int64_t index = start + threadIdx.x; index < total; index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int merged_row = static_cast<int>(index / (width * 4));
        const int merged_column = static_cast<int>(index % (width * 4));
        const int channel = merged_column / 4;
        const int position = merged_column & 3;
        const int dy = position >> 1;
        const int dx = position & 1;
        const int merged_y = merged_row / merged_width;
        const int merged_x = merged_row - merged_y * merged_width;
        const int source_row = (2 * merged_y + dy) * gx + 2 * merged_x + dx;
        out[index] = x[(size_t) source_row * width + channel];
    }
}

__global__ void gelu_fp16_kernel(const float* x, int64_t count, uint16_t* out) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const float value = x[index];
    constexpr float kSqrtTwoOverPi = 0.79788456080286535588f;
    const float inner = kSqrtTwoOverPi * (value + 0.044715f * value * value * value);
    out[index] = to_fp16(0.5f * value * (1.0f + tanhf(inner)));
}

}  // namespace

void v_patches(const float* planar, int gx, int gy, int patch, float* out, void* stream) {
    if (gx <= 0 || gy <= 0 || patch <= 0) throw std::runtime_error("mistral5 vision v_patches: invalid shape");
    const int patch_area = patch * patch;
    patches_kernel<<<gx * gy, kThreads, 0, static_cast<hipStream_t>(stream)>>>(planar, gx, gy, patch, patch_area, out);
    check("v_patches");
}

void v_rms_fp16(const float* x, const float* w, int rows, int n, float eps, uint16_t* out, void* stream) {
    if (rows <= 0 || n <= 0) return;
    rms_fp16_kernel<<<rows, kThreads, 0, static_cast<hipStream_t>(stream)>>>(x, w, n, eps, out);
    check("v_rms_fp16");
}

void v_qkv_rope(const float* qkv, int rows, int gx, int heads, int hd, float theta,
                uint16_t* q, uint16_t* k, uint16_t* v, void* stream) {
    if (rows <= 0) return;
    if (gx <= 0 || heads <= 0 || hd <= 0 || (hd & 1) != 0) {
        throw std::runtime_error("mistral5 vision v_qkv_rope: invalid shape");
    }
    qkv_rope_kernel<<<rows, kThreads, 0, static_cast<hipStream_t>(stream)>>>(qkv, gx, heads, hd, theta, q, k, v);
    check("v_qkv_rope");
}

void v_softmax_fp16(const float* scores, int64_t rows, int n, uint16_t* probabilities, void* stream) {
    if (rows <= 0 || n <= 0) return;
    softmax_fp16_kernel<<<static_cast<unsigned>(rows), kThreads, 0, static_cast<hipStream_t>(stream)>>>(scores, n,
                                                                                                        probabilities);
    check("v_softmax_fp16");
}

void v_swiglu(const float* gu, int rows, int f, uint16_t* out, void* stream) {
    if (rows <= 0 || f <= 0) return;
    const int64_t count = static_cast<int64_t>(rows) * f;
    const unsigned blocks = static_cast<unsigned>((count + kThreads - 1) / kThreads);
    swiglu_kernel<<<blocks, kThreads, 0, static_cast<hipStream_t>(stream)>>>(gu, f, count, out);
    check("v_swiglu");
}

void v_unfold2(const uint16_t* x, int gx, int gy, int width, uint16_t* out, void* stream) {
    if (gx <= 0 || gy <= 0 || width <= 0 || (gx & 1) != 0 || (gy & 1) != 0) {
        throw std::runtime_error("mistral5 vision v_unfold2: invalid shape");
    }
    const int64_t total = static_cast<int64_t>(gx / 2) * (gy / 2) * width * 4;
    const unsigned blocks = static_cast<unsigned>((total + kThreads - 1) / kThreads);
    unfold2_kernel<<<blocks, kThreads, 0, static_cast<hipStream_t>(stream)>>>(x, gx, gy, width, out);
    check("v_unfold2");
}

void v_gelu_fp16(const float* x, int64_t count, uint16_t* out, void* stream) {
    if (count <= 0) return;
    const unsigned blocks = static_cast<unsigned>((count + kThreads - 1) / kThreads);
    gelu_fp16_kernel<<<blocks, kThreads, 0, static_cast<hipStream_t>(stream)>>>(x, count, out);
    check("v_gelu_fp16");
}

}  // namespace basalt::models::mistral5
