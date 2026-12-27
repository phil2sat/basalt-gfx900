// src/models/museglimmer/kernels/glue.cu - see include/basalt/models/museglimmer/kernels.hpp.
//
// The three element-wise steps of a Muse Glimmer layer that the shared set does not carry: the weightless RMS norm of
// the embedding rows (the shared rms_norm_rows always multiplies by a weight), the sigmoid gate on the attention
// output and the head's scale and tanh softcap.
#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/models/museglimmer/kernels/attn.hpp"

#include "basalt/kernels/hip_ops.hpp"
#include "basalt/kernels/pdl.hpp"

#include <hip/hip_runtime.h>

#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::models::museglimmer {
namespace {

constexpr int kWave = 64;                              // GFX900 is wave64
constexpr unsigned long long kMask = 0xffffffffffffffffull;

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = kWave / 2; o > 0; o >>= 1) v += __shfl_xor_sync(kMask, v, o, kWave);
    return v;
}

void check(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        basalt::log::error("basalt", "museglimmer %s: %s", what, hipGetErrorString(e));
        std::exit(1);
    }
}

unsigned blocks_for(int64_t n, int t) { return (unsigned) ((n + t - 1) / t); }

// One block per row, 256 threads: the weightless RMS norm (the embedding's rows).
__global__ void rms_norm_noweight_kernel(const float* __restrict__ x, float* __restrict__ out, int64_t cols, float eps) {
    __shared__ float red[256 / kWave];
    const float* xr = x + (int64_t) blockIdx.x * cols;
    float* yr = out + (int64_t) blockIdx.x * cols;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss = fmaf(xr[c], xr[c], ss);
    ss = wave_sum(ss);
    __syncthreads();
    if ((threadIdx.x & (kWave - 1)) == 0) red[threadIdx.x / kWave] = ss;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < (int) (blockDim.x / kWave); ++i) total += red[i];
    const float inv = rsqrtf(total / (float) cols + eps);
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = xr[c] * inv;
}

__global__ void attn_gate_mul_kernel(float* attn, const float* __restrict__ gate, int64_t n) {
    basalt::kernels::pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) attn[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

__global__ void logit_softcap_kernel(float* logits, int64_t n, float scale, float cap) {
    basalt::kernels::pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) logits[i] = cap * tanhf(scale * logits[i] / cap);
}

}  // namespace

void rms_norm_rows_noweight(const float* x, float* out, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    rms_norm_noweight_kernel<<<(unsigned) rows, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, out, cols, eps);
    check("rms_norm_rows_noweight");
}

void attn_gate_mul(float* attn, const float* gate, int64_t n, void* stream) {
    if (n <= 0) return;
    basalt::kernels::launch_pdl(attn_gate_mul_kernel, blocks_for(n, 256), dim3(256), 0,
                                reinterpret_cast<hipStream_t>(stream), attn, gate, n);
    check("attn_gate_mul");
}

void logit_softcap(float* logits, int64_t n, float scale, float cap, void* stream) {
    if (n <= 0) return;
    basalt::kernels::launch_pdl(logit_softcap_kernel, blocks_for(n, 256), dim3(256), 0,
                                reinterpret_cast<hipStream_t>(stream), logits, n, scale, cap);
    check("logit_softcap");
}

}  // namespace basalt::models::museglimmer
