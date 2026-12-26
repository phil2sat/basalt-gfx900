// Native Wave64 attention and post-operations for AMD GFX900.
#include "basalt/models/museglimmer/kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer::kernels {
namespace {

constexpr int kWave = 64;

void check_status(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
    }
}

__global__ void rope_kernel(float* values, int n_heads, int head_dim, int64_t position, float theta) {
    const int head = static_cast<int>(blockIdx.x);
    const int pair = static_cast<int>(threadIdx.x);
    if (head >= n_heads || pair >= head_dim / 2) return;

    const float inv = powf(theta, -(2.0f * pair) / head_dim);
    float sin_value, cos_value;
    sincosf(static_cast<float>(position) * inv, &sin_value, &cos_value);

    // NeoX / transformers rotate_half: pair dimension i with i + head_dim / 2.
    const int base = head * head_dim;
    const int half = head_dim / 2;
    const float a = values[base + pair];
    const float b = values[base + half + pair];
    values[base + pair] = a * cos_value - b * sin_value;
    values[base + half + pair] = a * sin_value + b * cos_value;
}

__device__ __forceinline__ float wave_sum64(float value) {
    value += __shfl_xor(value, 32, kWave);
    value += __shfl_xor(value, 16, kWave);
    value += __shfl_xor(value, 8, kWave);
    value += __shfl_xor(value, 4, kWave);
    value += __shfl_xor(value, 2, kWave);
    value += __shfl_xor(value, 1, kWave);
    return value;
}

__device__ __forceinline__ float f16_to_f32(uint16_t value) {
    return __half2float(__ushort_as_half(value));
}

__global__ void gqa_decode_kernel(const float* q, const uint16_t* k_cache, const uint16_t* v_cache,
                                  float* output, int n_heads, int n_kv_heads, int head_dim,
                                  int key_begin, int key_end, float scale) {
    const int head = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (head >= n_heads || lane >= kWave) return;

    const int query_per_kv = n_heads / n_kv_heads;
    const int kv_head = head / query_per_kv;
    const float* query = q + static_cast<size_t>(head) * head_dim;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float running_max = -INFINITY;
    float running_sum = 0.0f;

    for (int position = key_begin; position < key_end; ++position) {
        const size_t row = (static_cast<size_t>(position) * n_kv_heads + kv_head) * head_dim;
        const uint16_t* key = k_cache + row;
        const uint16_t* value = v_cache + row;

        const float k0 = f16_to_f32(key[lane]);
        const float k1 = f16_to_f32(key[lane + kWave]);
        const float dot = wave_sum64(query[lane] * k0 + query[lane + kWave] * k1);
        const float score = dot * scale;

        const float next_max = fmaxf(running_max, score);
        const float old_scale = running_sum > 0.0f ? expf(running_max - next_max) : 0.0f;
        const float new_scale = expf(score - next_max);
        acc0 = acc0 * old_scale + f16_to_f32(value[lane]) * new_scale;
        acc1 = acc1 * old_scale + f16_to_f32(value[lane + kWave]) * new_scale;
        running_sum = running_sum * old_scale + new_scale;
        running_max = next_max;
    }

    const float inverse_sum = running_sum > 0.0f ? 1.0f / running_sum : 0.0f;
    float* destination = output + static_cast<size_t>(head) * head_dim;
    destination[lane] = acc0 * inverse_sum;
    destination[lane + kWave] = acc1 * inverse_sum;
}

__global__ void sigmoid_mul_kernel(float* values, const float* gate, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) values[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

__global__ void interleaved_to_neox_kernel(const float* source, float* destination, int n_heads, int head_dim) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(n_heads) * head_dim;
    if (index >= total) return;
    const int head = static_cast<int>(index / head_dim);
    const int dim = static_cast<int>(index % head_dim);
    const int half = head_dim / 2;
    const int interleaved_dim = dim < half ? 2 * dim : 2 * (dim - half) + 1;
    destination[index] = source[static_cast<int64_t>(head) * head_dim + interleaved_dim];
}

__global__ void offset_values_kernel(float* values, int64_t n, float offset) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) values[i] += offset;
}

__global__ void transform_logits_kernel(float* logits, int64_t n, float multiplier, float softcap) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float value = logits[i] * multiplier;
    if (softcap > 0.0f) value = softcap * tanhf(value / softcap);
    logits[i] = value;
}

void validate_attention(int n_heads, int n_kv_heads, int head_dim, int capacity,
                        int key_begin, int key_end) {
    if (n_heads <= 0 || n_kv_heads <= 0 || n_heads % n_kv_heads != 0) {
        throw std::invalid_argument("Muse Glimmer GQA requires positive heads and integral query/KV grouping");
    }
    if (head_dim != 128) {
        throw std::invalid_argument("Muse Glimmer GFX900 GQA requires head_dim=128");
    }
    if (capacity <= 0 || key_begin < 0 || key_end <= key_begin || key_end > capacity) {
        throw std::invalid_argument("Muse Glimmer GQA key range is outside the F16 cache");
    }
}

}  // namespace

void rope_qk(float* q, float* k, int n_heads, int n_kv_heads, int head_dim,
             int64_t position, float theta, void* stream) {
    if (!q || !k || n_heads <= 0 || n_kv_heads <= 0 || head_dim != 128 ||
        !std::isfinite(theta) || theta <= 1.0f) {
        throw std::invalid_argument("Muse Glimmer NeoX RoPE received invalid arguments");
    }
    const auto hip_stream = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(rope_kernel, dim3(static_cast<unsigned>(n_heads)), dim3(kWave),
                       0, hip_stream, q, n_heads, head_dim, position, theta);
    check_status(hipGetLastError(), "Muse Glimmer query RoPE launch");
    hipLaunchKernelGGL(rope_kernel, dim3(static_cast<unsigned>(n_kv_heads)), dim3(kWave),
                       0, hip_stream, k, n_kv_heads, head_dim, position, theta);
    check_status(hipGetLastError(), "Muse Glimmer key RoPE launch");
}

void gqa_decode(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, float* output,
                int n_heads, int n_kv_heads, int head_dim, int capacity,
                int key_begin, int key_end, float scale, void* stream) {
    if (!q || !k_cache || !v_cache || !output || !std::isfinite(scale) || scale <= 0.0f) {
        throw std::invalid_argument("Muse Glimmer GQA received invalid pointers or scale");
    }
    validate_attention(n_heads, n_kv_heads, head_dim, capacity, key_begin, key_end);
    hipLaunchKernelGGL(gqa_decode_kernel, dim3(static_cast<unsigned>(n_heads)), dim3(kWave), 0,
                       static_cast<hipStream_t>(stream), q, k_cache, v_cache, output,
                       n_heads, n_kv_heads, head_dim, key_begin, key_end, scale);
    check_status(hipGetLastError(), "Muse Glimmer GQA decode launch");
}

void sigmoid_mul(float* values, const float* gate, int64_t n, void* stream) {
    if (n <= 0) return;
    if (!values || !gate) throw std::invalid_argument("Muse Glimmer attention gate received null pointers");
    constexpr int threads = 256;
    hipLaunchKernelGGL(sigmoid_mul_kernel, dim3(static_cast<unsigned>((n + threads - 1) / threads)),
                       dim3(threads), 0, static_cast<hipStream_t>(stream), values, gate, n);
    check_status(hipGetLastError(), "Muse Glimmer attention sigmoid gate launch");
}

void interleaved_to_neox(const float* interleaved, float* neox, int n_heads, int head_dim, void* stream) {
    if (n_heads <= 0) return;
    if (!interleaved || !neox || head_dim != 128) {
        throw std::invalid_argument("Muse Glimmer Q/K layout conversion requires non-null buffers and head_dim=128");
    }
    constexpr int threads = 256;
    const int64_t n = static_cast<int64_t>(n_heads) * head_dim;
    hipLaunchKernelGGL(interleaved_to_neox_kernel, dim3(static_cast<unsigned>((n + threads - 1) / threads)),
                       dim3(threads), 0, static_cast<hipStream_t>(stream), interleaved, neox, n_heads, head_dim);
    check_status(hipGetLastError(), "Muse Glimmer interleaved-to-NeoX conversion launch");
}

void offset_values(float* values, int64_t n, float offset, void* stream) {
    if (n <= 0) return;
    if (!values || !std::isfinite(offset)) {
        throw std::invalid_argument("Muse Glimmer norm offset received invalid arguments");
    }
    constexpr int threads = 256;
    hipLaunchKernelGGL(offset_values_kernel, dim3(static_cast<unsigned>((n + threads - 1) / threads)),
                       dim3(threads), 0, static_cast<hipStream_t>(stream), values, n, offset);
    check_status(hipGetLastError(), "Muse Glimmer norm offset launch");
}

void transform_logits(float* logits, int64_t n, float multiplier, float softcap, void* stream) {
    if (n <= 0) return;
    if (!logits || !std::isfinite(multiplier) || !std::isfinite(softcap) || softcap < 0.0f) {
        throw std::invalid_argument("Muse Glimmer logit transform received invalid arguments");
    }
    constexpr int threads = 256;
    hipLaunchKernelGGL(transform_logits_kernel, dim3(static_cast<unsigned>((n + threads - 1) / threads)),
                       dim3(threads), 0, static_cast<hipStream_t>(stream), logits, n, multiplier, softcap);
    check_status(hipGetLastError(), "Muse Glimmer logit transform launch");
}

}  // namespace basalt::models::museglimmer::kernels
