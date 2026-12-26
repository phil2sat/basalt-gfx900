// Scalar Wave64 RoPE and GQA kernels for AMD GFX900; no WMMA or CUDA dependencies.
#include "basalt/models/museglimmer/kernels.hpp"
#include <hip/hip_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace basalt::models::museglimmer::kernels {
namespace {
constexpr int kWave = 64;
void check_status(hipError_t status, const char* op) {
    if (status != hipSuccess) throw std::runtime_error(std::string(op) + ": " + hipGetErrorString(status));
}
__global__ void rope_kernel(float* values, int n_heads, int head_dim, int64_t position, float theta) {
    const int h = static_cast<int>(blockIdx.x);
    const int pair = static_cast<int>(threadIdx.x);
    if (h >= n_heads || pair >= head_dim / 2) return;
    const float inv = powf(theta, -(2.0f * pair) / head_dim);
    float s, c;
    sincosf(static_cast<float>(position) * inv, &s, &c);
    // Match transformers' rotate_half / NeoX layout: pair dimension i with i + head_dim / 2.
    const int base = h * head_dim;
    const int half = head_dim / 2;
    const float x = values[base + pair];
    const float y = values[base + half + pair];
    values[base + pair] = x * c - y * s;
    values[base + half + pair] = x * s + y * c;
}
__global__ void cache_kv_kernel(const float* k, const float* v, float* kc, float* vc,
                                int row_values, int position) {
    const int i = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= row_values) return;
    const size_t dst = static_cast<size_t>(position) * row_values + i;
    kc[dst] = k[i];
    vc[dst] = v[i];
}
__device__ __forceinline__ float wave_sum64(float x) {
    x += __shfl_xor(x, 32, kWave);
    x += __shfl_xor(x, 16, kWave);
    x += __shfl_xor(x, 8, kWave);
    x += __shfl_xor(x, 4, kWave);
    x += __shfl_xor(x, 2, kWave);
    x += __shfl_xor(x, 1, kWave);
    return x;
}
__global__ void gqa_decode_kernel(const float* q, const float* kc, const float* vc, float* out,
                                  int n_heads, int n_kv_heads, int head_dim,
                                  int key_begin, int key_end, float scale) {
    const int head = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (head >= n_heads || lane >= kWave) return;
    const int kv_head = head / (n_heads / n_kv_heads);
    const float* qh = q + static_cast<size_t>(head) * head_dim;
    float a0 = 0.0f, a1 = 0.0f, m = -INFINITY, l = 0.0f;
    for (int p = key_begin; p < key_end; ++p) {
        const size_t row = (static_cast<size_t>(p) * n_kv_heads + kv_head) * head_dim;
        const float* key = kc + row;
        const float* val = vc + row;
        const float dot = wave_sum64(qh[lane] * key[lane] + qh[lane + kWave] * key[lane + kWave]);
        const float score = dot * scale;
        const float next_m = fmaxf(m, score);
        const float old_scale = l > 0.0f ? expf(m - next_m) : 0.0f;
        const float new_scale = expf(score - next_m);
        a0 = a0 * old_scale + val[lane] * new_scale;
        a1 = a1 * old_scale + val[lane + kWave] * new_scale;
        l = l * old_scale + new_scale;
        m = next_m;
    }
    const float inv_l = l > 0.0f ? 1.0f / l : 0.0f;
    float* dst = out + static_cast<size_t>(head) * head_dim;
    dst[lane] = a0 * inv_l;
    dst[lane + kWave] = a1 * inv_l;
}
void validate(int nh, int nkv, int hd, int cap, int begin, int end) {
    if (nh <= 0 || nkv <= 0 || nh % nkv != 0) throw std::invalid_argument("invalid Muse Glimmer GQA head grouping");
    if (hd != 128) throw std::invalid_argument("Muse Glimmer GFX900 attention requires head_dim=128");
    if (cap <= 0 || begin < 0 || end < begin || end > cap) throw std::invalid_argument("invalid Muse Glimmer KV cache range");
}
}  // namespace
void rope_qk(float* q, float* k, int nh, int nkv, int hd, int64_t pos, float theta, void* stream) {
    if (!q || !k || nh <= 0 || nkv <= 0 || hd != 128 || !(theta > 0.0f))
        throw std::invalid_argument("invalid Muse Glimmer RoPE arguments");
    const auto s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(rope_kernel, dim3(static_cast<unsigned>(nh)), dim3(kWave), 0, s, q, nh, hd, pos, theta);
    check_status(hipGetLastError(), "Q RoPE launch");
    hipLaunchKernelGGL(rope_kernel, dim3(static_cast<unsigned>(nkv)), dim3(kWave), 0, s, k, nkv, hd, pos, theta);
    check_status(hipGetLastError(), "K RoPE launch");
}
void cache_kv(const float* k, const float* v, float* kc, float* vc, int nkv, int hd,
              int cap, int pos, void* stream) {
    if (!k || !v || !kc || !vc || nkv <= 0 || hd != 128 || cap <= 0 || pos < 0 || pos >= cap)
        throw std::invalid_argument("invalid Muse Glimmer KV cache arguments");
    const int n = nkv * hd, threads = 256;
    hipLaunchKernelGGL(cache_kv_kernel, dim3(static_cast<unsigned>((n + threads - 1) / threads)),
                       dim3(threads), 0, static_cast<hipStream_t>(stream), k, v, kc, vc, n, pos);
    check_status(hipGetLastError(), "KV cache write");
}
void gqa_decode(const float* q, const float* kc, const float* vc, float* out,
                int nh, int nkv, int hd, int cap, int begin, int end, float scale, void* stream) {
    if (!q || !kc || !vc || !out || !(scale > 0.0f)) throw std::invalid_argument("invalid Muse Glimmer GQA pointers or scale");
    validate(nh, nkv, hd, cap, begin, end);
    if (begin == end) throw std::invalid_argument("Muse Glimmer GQA requires at least one key");
    hipLaunchKernelGGL(gqa_decode_kernel, dim3(static_cast<unsigned>(nh)), dim3(kWave), 0,
                       static_cast<hipStream_t>(stream), q, kc, vc, out, nh, nkv, hd, begin, end, scale);
    check_status(hipGetLastError(), "GQA decode launch");
}
}  // namespace basalt::models::museglimmer::kernels
