// src/kernels/hip/dense_ops.cu - see include/basalt/kernels/dense_ops.hpp.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/gqa_attn.hpp"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/kernels/pdl.hpp"
#include "philox.cuh"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <climits>
#include <cstdlib>
#include <stdexcept>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

__device__ __forceinline__ uint16_t dense_half_to_bits(__half value) {
    uint16_t bits;
    __builtin_memcpy(&bits, &value, sizeof(bits));
    return bits;
}

constexpr int HD = 256;   // attention head width
// This repository targets AMD GFX900 only: one native Wave64 is the execution unit.
constexpr int kDenseWave = 64;
constexpr unsigned long long kDenseMask = 0xffffffffffffffffull;

__device__ __forceinline__ __hip_bfloat162 make_bfloat162_rn(float lo, float hi) {
    return __hip_bfloat162{__float2bfloat16(lo), __float2bfloat16(hi)};
}

void check(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { basalt::log::error("basalt", "%s: %s", what, hipGetErrorString(e)); std::exit(1); }
}

unsigned blocks_for(int64_t n, int t = 256) { return (unsigned) ((n + t - 1) / t); }

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = kDenseWave / 2; o > 0; o >>= 1)
        v += __shfl_xor_sync(kDenseMask, v, o, kDenseWave);
    return v;
}

__device__ __forceinline__ void lds_barrier() {
    __syncthreads();
}

// Sum over a block of native waves; every thread receives the total.
__device__ __forceinline__ float block_sum(float v, float* red) {
    const int lane = threadIdx.x % kDenseWave, wave = threadIdx.x / kDenseWave;
    const int nw = blockDim.x / kDenseWave;
    v = warp_sum(v);
    __syncthreads();
    if (lane == 0) red[wave] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += red[i];
    return t;
}

__global__ void rms_norm_rows_kernel(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                                     int64_t cols, int64_t ld_out, float eps) {
    __shared__ float red[1024 / kDenseWave];
    const float* xr = x + (int64_t) blockIdx.x * cols;
    float* yr = out + (int64_t) blockIdx.x * ld_out;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) ss = fmaf(xr[c], xr[c], ss);
    const float inv = rsqrtf(block_sum(ss, red) / (float) cols + eps);
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = xr[c] * inv * w[c];
}

// (the elementwise kernels below go through launch_pdl: they read earlier kernels' outputs after pdl_wait, so those
// pointers are not __restrict__)
__global__ void add_scaled_kernel(float* x, const float* y, const float* __restrict__ scale, int64_t n) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += scale ? y[i] * *scale : y[i];
}

__global__ void rms_norm_rows_bf16_kernel(const __hip_bfloat16* __restrict__ x, const float* __restrict__ w,
                                          float* __restrict__ out, int64_t cols, float eps) {
    __shared__ float red[1024 / kDenseWave];
    const __hip_bfloat16* xr = x + (int64_t) blockIdx.x * cols;
    float* yr = out + (int64_t) blockIdx.x * cols;
    float ss = 0.0f;
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float) cols + eps);
    for (int64_t c = threadIdx.x; c < cols; c += blockDim.x) yr[c] = __bfloat162float(xr[c]) * inv * w[c];
}
__global__ void add_scaled_bf16_kernel(__hip_bfloat16* x, const float* y, const float* __restrict__ scale, int64_t n) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __float2bfloat16(__bfloat162float(x[i]) + (scale ? y[i] * *scale : y[i]));
}
__global__ void to_bf16_kernel(const float* __restrict__ x, __hip_bfloat16* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16(x[i]);
}
__global__ void to_f32_kernel(const __hip_bfloat16* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = __bfloat162float(x[i]);
}

__global__ void scale_values_kernel(float* __restrict__ y, const float* __restrict__ scale, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] *= *scale;
}

__global__ void swiglu_scaled_kernel(const float* g, const float* u, const float* __restrict__ sg,
                                     const float* __restrict__ su, float* h, int64_t rows, int64_t width, int64_t ld) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * width) return;
    const int64_t r = i / width, c = i % width;
    const float gv = g[r * ld + c] * (sg ? *sg : 1.0f), uv = u[r * ld + c] * (su ? *su : 1.0f);
    h[i] = gv / (1.0f + expf(-gv)) * uv;
}

// GFX900 uses the Wave64 GCN SIMD implementation.
// x is split into two tf32 terms (hi + lo: about fp32's precision; BF16 weights are exact in tf32), fp32 accumulation.  In each 8-value step thread c's k-slots c and
// c + 4 take values 2c and 2c + 1, so its loads are contiguous pairs (the sum is the same dot product).
__global__ void __launch_bounds__(128) bf16_rows_dot_hip_kernel(const float* __restrict__ x,
                                                                 const uint16_t* __restrict__ w,
                                                                 float* __restrict__ y, int64_t T, int64_t N,
                                                                 int64_t K) {
    const int wave = (int) (threadIdx.x / kDenseWave);
    const int lane = (int) (threadIdx.x % kDenseWave);
    const int64_t t = (int64_t) blockIdx.x;
    const int64_t n = (int64_t) blockIdx.y * 2 + wave;
    if (t >= T || n >= N) return;
    const float* xr = x + t * K;
    const uint16_t* wr = w + n * K;
    float acc = 0.0f;
    for (int64_t k = lane; k < K; k += kDenseWave) {
        acc = fmaf(xr[k], __uint_as_float(static_cast<uint32_t>(wr[k]) << 16), acc);
    }
    for (int o = kDenseWave / 2; o > 0; o >>= 1)
        acc += __shfl_xor_sync(kDenseMask, acc, o, kDenseWave);
    if (lane == 0) y[t * N + n] = acc;
}




__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t value) {
    const __hip_fp8_storage_t fp8 = static_cast<__hip_fp8_storage_t>(value);
    const __half half_value = __half(__hip_cvt_fp8_to_halfraw(fp8, __HIP_E4M3));
    return __half2float(half_value);
}

__global__ void __launch_bounds__(128) fp8_rows_dot_f32w_fallback_kernel(
        const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
        const float* __restrict__ w, float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    const int wave = (int) (threadIdx.x / kDenseWave), lane = (int) (threadIdx.x % kDenseWave);
    const int64_t t = (int64_t) blockIdx.x, n = (int64_t) blockIdx.y * 2 + wave;
    if (t >= T || n >= N) return;
    const uint8_t* xr = x_fp8 + t * K;
    const float* wr = w + n * K;
    float acc = 0.0f;
    for (int64_t k = lane; k < K; k += kDenseWave) {
        const float xf = fp8_e4m3_to_f32(xr[k]);
        acc = fmaf(xf, wr[k], acc);
    }
#pragma unroll
    for (int o = kDenseWave / 2; o > 0; o >>= 1)
        acc += __shfl_xor_sync(kDenseMask, acc, o, kDenseWave);
    if (lane == 0) y[t * N + n] = acc * x_scale[t];
}

// y[t][n] = sum_k x[t][k] w[n][k] in fp32: a block of 128 threads per 32 rows x 64 outputs, K in steps of 16 through shared
// memory (both tiles k-major), each thread 4 rows x 4 outputs. Every output sums its products in k order, so a row's result
// does not depend on the rows beside it.
// GFX900 F32 row projection stages through LDS and accumulates with ordered FMA operations.
// The Wave64 GCN path preserves reduction order across row tiles.

constexpr int FD_T = 32, FD_N = 64, FD_K = 16;

__global__ void __launch_bounds__(128) bf16_rows_dot_gcn_kernel(
        const float* __restrict__ x, const uint16_t* __restrict__ w, float* __restrict__ y,
        int64_t T, int64_t N, int64_t K) {
    __shared__ __align__(16) float xs[FD_K][FD_T + 4];
    __shared__ __align__(16) float ws[FD_K][FD_N + 4];
    const int tid = threadIdx.x;
    const int tr = tid / (FD_N / 4);
    const int tc = tid % (FD_N / 4);
    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * FD_T;
    const int64_t n0 = static_cast<int64_t>(blockIdx.y) * FD_N;
    float acc[4][4] = {};

    for (int64_t k0 = 0; k0 < K; k0 += FD_K) {
        const int row = tid / 4;
        const int kq = (tid % 4) * 4;
        const int64_t token = t0 + row;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int64_t k = k0 + kq + q;
            xs[kq + q][row] = token < T && k < K ? x[token * K + k] : 0.0f;
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int out_row = row + half * FD_T;
            const int64_t channel = n0 + out_row;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int64_t k = k0 + kq + q;
                const uint16_t bits = channel < N && k < K ? w[channel * K + k] : 0;
                ws[kq + q][out_row] = __uint_as_float(static_cast<uint32_t>(bits) << 16);
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < FD_K; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[k][tr * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&ws[k][tc * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w};
            const float bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t token = t0 + tr * 4 + i;
        if (token < T) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t channel = n0 + tc * 4 + j;
                if (channel < N) y[token * N + channel] = acc[i][j];
            }
        }
    }
}

__global__ void __launch_bounds__(128) fp8_rows_dot_f32w_gcn_kernel(
        const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_scale,
        const float* __restrict__ w, float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    __shared__ __align__(16) float xs[FD_K][FD_T + 4];
    __shared__ __align__(16) float ws[FD_K][FD_N + 4];
    const int tid = threadIdx.x;
    const int tr = tid / (FD_N / 4);
    const int tc = tid % (FD_N / 4);
    const int64_t t0 = static_cast<int64_t>(blockIdx.x) * FD_T;
    const int64_t n0 = static_cast<int64_t>(blockIdx.y) * FD_N;
    float acc[4][4] = {};

    for (int64_t k0 = 0; k0 < K; k0 += FD_K) {
        const int row = tid / 4;
        const int kq = (tid % 4) * 4;
        const int64_t token = t0 + row;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int64_t k = k0 + kq + q;
            xs[kq + q][row] = token < T && k < K ? fp8_e4m3_to_f32(x_fp8[token * K + k]) : 0.0f;
        }
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int out_row = row + half * FD_T;
            const int64_t channel = n0 + out_row;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int64_t k = k0 + kq + q;
                ws[kq + q][out_row] = channel < N && k < K ? w[channel * K + k] : 0.0f;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < FD_K; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[k][tr * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&ws[k][tc * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w};
            const float bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int64_t token = t0 + tr * 4 + i;
        if (token < T) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int64_t channel = n0 + tc * 4 + j;
                if (channel < N) y[token * N + channel] = acc[i][j] * x_scale[token];
            }
        }
    }
}


__global__ void __launch_bounds__(128) f32_rows_dot_kernel(const float* __restrict__ x, const float* __restrict__ w,
                                                           float* __restrict__ y, int64_t T, int64_t N, int64_t K) {
    __shared__ __align__(16) float xs[FD_K][FD_T + 4];
    __shared__ __align__(16) float ws[FD_K][FD_N + 4];
    const int tid = threadIdx.x, tr = tid / (FD_N / 4), tc = tid % (FD_N / 4);
    const int64_t t0 = (int64_t) blockIdx.x * FD_T, n0 = (int64_t) blockIdx.y * FD_N;
    float acc[4][4] = {};
    for (int64_t k0 = 0; k0 < K; k0 += FD_K) {
        {
            const int r = tid / 4, kq = (tid % 4) * 4;
            const float4 v = *reinterpret_cast<const float4*>(x + min(t0 + r, T - 1) * K + k0 + kq);
            xs[kq][r] = v.x;
            xs[kq + 1][r] = v.y;
            xs[kq + 2][r] = v.z;
            xs[kq + 3][r] = v.w;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int n = r + h * FD_T;
                const float4 u = *reinterpret_cast<const float4*>(w + min(n0 + n, N - 1) * K + k0 + kq);
                ws[kq][n] = u.x;
                ws[kq + 1][n] = u.y;
                ws[kq + 2][n] = u.z;
                ws[kq + 3][n] = u.w;
            }
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < FD_K; ++k) {
            const float4 a = *reinterpret_cast<const float4*>(&xs[k][tr * 4]);
            const float4 b = *reinterpret_cast<const float4*>(&ws[k][tc * 4]);
            const float av[4] = {a.x, a.y, a.z, a.w}, bv[4] = {b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(av[i], bv[j], acc[i][j]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int i = 0; i < 4; ++i)
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t t = t0 + tr * 4 + i, n = n0 + tc * 4 + j;
            if (t < T && n < N) y[t * N + n] = acc[i][j];
        }
}

// The GDN a/b projections of a prompt chunk with the gates fused: a and b are the first and last HV (= 48) rows of w
// [2 HV][K] (BF16), gate[t][h] = softplus(a + dt[h]) * ssm_a[h], beta[t][h] = sigmoid(b) - the expressions of gdn_gates.
// GFX900 uses the Wave64 GCN SIMD implementation.
// weights are exact), fp32 accumulation.  A 2,048-row chunk is only 128 token tiles of 16, so K is split over a cluster
// of GP_S blocks (each a 64-token tile over all 96 rows and a K / GP_S slice); the partial sums meet through distributed
// shared memory, summed in rank order (deterministic), and each block applies the gates to its 8 tokens.  The four warps
// of a block read the same weights, so those come from L1.
// Adapted from Infernix (Ian Ranson and contributors), Apache-2.0: see THIRD_PARTY_LICENSES - its
// bf16_gdn_gating_proj_gemm_mma fuses the same gating into the a/b projection's epilogue over a split K.

template <typename In>
__global__ void __launch_bounds__(256) gdn_gating_proj_gcn_kernel(
        const In* __restrict__ x, const uint16_t* __restrict__ w,
        const float* __restrict__ dt, const float* __restrict__ ssm_a,
        float* __restrict__ gate, float* __restrict__ beta,
        int64_t HV, int64_t K) {
    __shared__ float red[256 / kDenseWave];
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t token = row / (2 * HV);
    const int64_t head_row = row - token * (2 * HV);
    const bool is_beta = head_row >= HV;
    const int64_t head = is_beta ? head_row - HV : head_row;
    const In* xr = x + token * K;
    const uint16_t* wr = w + row * K;

    float acc = 0.0f;
    for (int64_t k = threadIdx.x; k < K; k += blockDim.x) {
        float xv;
        if constexpr (sizeof(In) == sizeof(float)) {
            xv = static_cast<float>(xr[k]);
        } else {
            xv = __bfloat162float(xr[k]);
        }
        const float wv = __uint_as_float(static_cast<uint32_t>(wr[k]) << 16);
        acc = fmaf(xv, wv, acc);
    }

    const float sum = block_sum(acc, red);
    if (is_beta) {
        beta[token * HV + head] = 1.0f / (1.0f + __expf(-sum));
    } else {
        const float value = sum + dt[head];
        const float softplus = value > 20.0f ? value : log1pf(__expf(value));
        gate[token * HV + head] = softplus * ssm_a[head];
    }
}

// Block (row t, head j): j < n_head a query head, else a key/value head; one thread per head dim.
__device__ __forceinline__ float ldf(const float* p) { return *p; }
__device__ __forceinline__ float ldf(const __hip_bfloat16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ void stf(float* p, float v) { *p = v; }
__device__ __forceinline__ void stf(__hip_bfloat16* p, float v) { *p = __float2bfloat16(v); }
template <int HDW, class In = float, class QO = float>
// (launched through launch_pdl: the earlier kernels' outputs are read after pdl_wait, so they are not __restrict__)
__global__ void __launch_bounds__(HDW) attn_qk_prepare_kernel(const In* q_full, const In* k, const In* v,
                                                            const float* __restrict__ q_norm,
                                                            const float* __restrict__ k_norm, float eps, RopeSpec rope,
                                                            const int32_t* pos, int n_head, int n_kv, QO* q_out,
                                                            __half* k_cache, __half* v_cache, int64_t cell0, int q_stride,
                                                            int64_t cap, const int32_t* cell0_dev, KvInt8 q8, KvFar far_kv) {
    pdl_launch_dependents();
    pdl_wait();
    __shared__ float red[HDW / kDenseWave];
    __shared__ float xs[HDW], ks8[HDW / 64], vs8[HDW / 64];
    const int64_t t = blockIdx.x;
    const int j = blockIdx.y, d = threadIdx.x;
    const bool is_q = j < n_head;
    const int head = is_q ? j : j - n_head;
    const float x = is_q ? ldf(q_full + (t * n_head + head) * q_stride + d) : ldf(k + (t * n_kv + head) * HDW + d);
    const float inv = rsqrtf(block_sum(x * x, red) / (float) HDW + eps);
    float y = x * inv * (is_q ? q_norm[d] : k_norm[d]);
    const int half = rope.rot / 2;
    xs[d] = y;
    __syncthreads();
    if (d < rope.rot) {
        // consecutive pairs (llama.cpp's normal RoPE) or the two halves (NeoX)
        const int i = rope.consecutive ? d / 2 : (d < half ? d : d - half);
        const float inv_freq = rope.inv_freq[i];
        const float ang = (float) pos[t * 3 + rope.axis[i]] * inv_freq;
        float sn, cs;
        sincosf(ang, &sn, &cs);
        if (rope.mscale != 1.0f) {
            sn *= rope.mscale;
            cs *= rope.mscale;
        }
        if (rope.consecutive)
            y = ((d & 1) == 0) ? y * cs - xs[d ^ 1] * sn : y * cs + xs[d ^ 1] * sn;
        else
            y = d < half ? y * cs - xs[d + half] * sn : y * cs + xs[d - half] * sn;
    }
    // an NVFP4 cache holds the keys turned by the Hadamard transform, so the queries read against it are turned too (the
    // transform is orthonormal: every dot product is the same); the whole block takes this branch or none of it
    if constexpr (HDW == 256) {
        if (q8.fp4) y = kv4_hadamard256(y, xs, d);
    }
    if (is_q) {
        stf(q_out + (t * n_head + head) * HDW + d, y);
        return;
    }
    const int64_t c0 = cell0_dev ? (int64_t) *cell0_dev : cell0;
    int64_t cell = cap > 0 ? (c0 + t) % cap : c0 + t;
    const bool fa = cell >= far_kv.at;   // a split cache's far cell: its row in the far buffers
    if (fa) cell -= far_kv.at;
    const int64_t at = (cell * n_kv + head) * HDW + d;
    const float vv = ldf(v + (t * n_kv + head) * HDW + d);
    if (!q8.k) {
        (fa ? (__half*) far_kv.k : k_cache)[at] = __float2half_rn(y);
        (fa ? (__half*) far_kv.v : v_cache)[at] = __float2half_rn(vv);
        return;
    }
    if (fa) q8 = far_kv.q8;
    if (q8.fp4) {
        // NVFP4: per 16 values (a logical 16-lane data group inside native Wave64) the E4M3 scale amax / 6, each value the nearest E2M1 code against the
        // decoded scale; a lane pair packs its two codes into one byte, the even dim in the low nibble
        const int64_t row = cell * n_kv + head;
        const uint32_t sk = kv4_group_scale(kv4_amax16(y)), sv = kv4_group_scale(kv4_amax16(vv));
        const uint32_t ck = kv4_group_code(y, kv4_e4m3_value(sk)), cv = kv4_group_code(vv, kv4_e4m3_value(sv));
        const uint32_t nk = __shfl_down_sync(kDenseMask, ck, 1, kDenseWave), nv = __shfl_down_sync(kDenseMask, cv, 1, kDenseWave);
        if ((d & 1) == 0) {
            reinterpret_cast<uint8_t*>(q8.k)[row * (HDW / 2) + d / 2] = (uint8_t) (ck | (nk << 4));
            reinterpret_cast<uint8_t*>(q8.v)[row * (HDW / 2) + d / 2] = (uint8_t) (cv | (nv << 4));
        }
        if ((d & 15) == 0) {
            reinterpret_cast<uint8_t*>(q8.ks)[row * (HDW / 16) + d / 16] = (uint8_t) sk;
            reinterpret_cast<uint8_t*>(q8.vs)[row * (HDW / 16) + d / 16] = (uint8_t) sv;
        }
        return;
    }
    // Int8 uses one native wave64 for each 64-value quantization group.
    float ak = fabsf(y), av = fabsf(vv);
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) {
        ak = fmaxf(ak, __shfl_xor_sync(0xffffffffffffffffull, ak, o, 64));
        av = fmaxf(av, __shfl_xor_sync(0xffffffffffffffffull, av, o, 64));
    }
    if ((d & 63) == 0) {
        ks8[d >> 6] = ak;
        vs8[d >> 6] = av;
    }
    __syncthreads();
    ak = ks8[d >> 6];
    av = vs8[d >> 6];
    const __half hk = __float2half_rn(ak / 127.0f), hv = __float2half_rn(av / 127.0f);
    const float sk = __half2float(hk), sv = __half2float(hv);
    const float qk = sk > 0.0f ? rintf(y / sk) : 0.0f, qv = sv > 0.0f ? rintf(vv / sv) : 0.0f;
    q8.k[at] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qk));
    q8.v[at] = (int8_t) fmaxf(-127.0f, fminf(127.0f, qv));
    if ((d & 63) == 0) {
        q8.ks[(cell * n_kv + head) * (HDW / 64) + d / 64] = dense_half_to_bits(hk);
        q8.vs[(cell * n_kv + head) * (HDW / 64) + d / 64] = dense_half_to_bits(hv);
    }
}

__global__ void dyn_conv2_kernel(const float* x, const float* dyn, int64_t ld_dyn, const float* __restrict__ base, float* out,
                                 int64_t T, int64_t H, int group) {
    pdl_launch_dependents();
    pdl_wait();
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * H) return;
    const int64_t t = i / H, c = i % H;
    const int64_t groups = H / group;
    const float* dr = dyn + t * ld_dyn;
    float acc = (base[c] + dr[c / group]) * x[i];
    if (t > 0) acc += (base[H + c] + dr[groups + c / group]) * x[i - H];
    out[i] = acc;
}

// A block of native waves walks the positions: the predecessor's row times h into shared memory, then each wave
// scores its candidates (a wave64 sum over the rank), then one thread picks. Two barriers per position.
// The pick: the best score (temperature <= 0), or a draw from softmax(score / temperature) on Philox's draft stream at
// (seed, pos0 + position).  q gets that softmax (one-hot at the best for an argmax pick), conf the best entry's share.
__global__ void candidate_path_kernel(const float* __restrict__ lp_rows, int stride, int top, const float* __restrict__ h,
                                      const uint16_t* __restrict__ pred, const uint16_t* __restrict__ succ, int rank,
                                      const int32_t* __restrict__ anchor, int n, int32_t* __restrict__ ids,
                                      float* __restrict__ conf, CandidateDraw draw) {
    extern __shared__ float ph[];   // [rank]
    __shared__ float score[64];
    __shared__ int32_t prev_s;
    const int r = threadIdx.x, lane = r % kDenseWave, wave = r / kDenseWave;
    const int waves = blockDim.x / kDenseWave;
    if (r == 0) prev_s = *anchor;
    __syncthreads();
    for (int p = 0; p < n; ++p) {
        const float* row = lp_rows + (size_t) p * stride;
        if (r < rank)
            ph[r] = prev_s >= 0 ? __uint_as_float((uint32_t) pred[(size_t) prev_s * rank + r] << 16) * h[(size_t) p * rank + r] : 0.0f;
        __syncthreads();
        for (int k = wave; k < top; k += waves) {
            const int32_t cand = __float_as_int(row[2 + 2 * k]);
            float v = 0.0f;
            if (cand >= 0)
                for (int i = lane; i < rank; i += kDenseWave) v += ph[i] * __uint_as_float((uint32_t) succ[(size_t) cand * rank + i] << 16);
#pragma unroll
            for (int o = kDenseWave / 2; o > 0; o >>= 1)
                v += __shfl_xor_sync(0xffffffffffffffffull, v, o, kDenseWave);
            if (lane == 0) score[k] = cand >= 0 ? row[3 + 2 * k] + v : -INFINITY;
        }
        __syncthreads();
        if (r == 0) {
            int best = -1;
            int first_valid = -1;
            float best_s = -INFINITY;
            for (int k = 0; k < top; ++k) {
                const int32_t ck = __float_as_int(row[2 + 2 * k]);
                if (ck < 0) continue;
                if (first_valid < 0) first_valid = k;
                if (!isnan(score[k]) && (best < 0 || score[k] > best_s)) { best = k; best_s = score[k]; }
            }
            if (draw.q_ids)
                for (int k = 0; k < top; ++k) draw.q_ids[(size_t) p * top + k] = __float_as_int(row[2 + 2 * k]);
            if (first_valid < 0) {
                if (draw.q_p)
                    for (int k = 0; k < top; ++k) draw.q_p[(size_t) p * top + k] = 0.0f;
                ids[p] = 0;
                conf[p] = 0.0f;
                prev_s = -1;
            } else {
                if (best < 0) best = first_valid;
                const bool finite_best = isfinite(best_s);
                float z = 0.0f;
                if (finite_best) {
                    for (int k = 0; k < top; ++k)
                        if (score[k] > -INFINITY) z += expf(score[k] - best_s);
                } else {
                    z = 1.0f;
                }
                int pick = best;
                if (draw.temperature > 0.0f && finite_best) {
                    const float inv_t = 1.0f / draw.temperature;
                    float zt = 0.0f;
                    for (int k = 0; k < top; ++k) {
                        if (score[k] > -INFINITY)
                            zt += (score[k] == best_s) ? 1.0f : expf((score[k] - best_s) * inv_t);
                    }
                    const float u = philox_uniform(draw.seed, (uint64_t) (draw.pos0 + p), kPhiloxDraft) * zt;
                    float cum = 0.0f;
                    bool found = false;
                    for (int k = 0; k < top; ++k) {
                        const float e = score[k] > -INFINITY
                                            ? ((score[k] == best_s) ? 1.0f : expf((score[k] - best_s) * inv_t))
                                            : 0.0f;
                        if (draw.q_p) draw.q_p[(size_t) p * top + k] = e / zt;
                        cum += e;
                        if (!found && e > 0.0f && u < cum) { pick = k; found = true; }
                    }
                } else if (draw.q_p) {
                    for (int k = 0; k < top; ++k) draw.q_p[(size_t) p * top + k] = k == best ? 1.0f : 0.0f;
                }
                const int32_t id = __float_as_int(row[2 + 2 * pick]);
                ids[p] = id;
                conf[p] = z > 0.0f ? 1.0f / z : 0.0f;
                prev_s = id;
            }
        }
        __syncthreads();
    }
}

__global__ void attn_gate_kernel(const float* __restrict__ attn, const float* __restrict__ q_full, float* __restrict__ out,
                                 int64_t n, int n_head) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t th = i / HD, d = i % HD;
    const float g = q_full[th * 2 * HD + HD + d];
    out[i] = attn[i] / (1.0f + expf(-g));
}

// attn_gate_kernel's values of one token's row (block per token) for the out projection.  E4M3: rounded with scale
// amax / 448 as prefill::fp8::quantize rounds them (bitwise).  Else rounded to BF16 (out16) with the token's largest
// |value| as stored (rowmax, for prefill::fp4_dense::quantize_amax).
template <class Q, class A = float, bool E4M3 = true>
__global__ void __launch_bounds__(256) attn_gate_token_kernel(const A* __restrict__ attn, const Q* __restrict__ q_full,
                                                              int n_head, uint8_t* __restrict__ codes, float* __restrict__ scales,
                                                              __hip_bfloat16* __restrict__ out16 = nullptr,
                                                              float* __restrict__ rowmax = nullptr) {
    constexpr int kPer = 8;   // values a thread keeps: n_head * HD <= 256 * 4 * kPer
    __shared__ float red[256 / kDenseWave];
    const int64_t t = blockIdx.x;
    const int cols = n_head * HD;
    float4 v[kPer];
    float m = 0.0f;
#pragma unroll
    for (int j = 0; j < kPer; ++j) {
        const int i = (j * 256 + (int) threadIdx.x) * 4;
        if (i >= cols) break;
        const int h = i / HD, d = i % HD;
        float4 a;
        if constexpr (sizeof(A) == 4) {
            a = *reinterpret_cast<const float4*>(attn + t * cols + i);
        } else {
            const uint2 u = *reinterpret_cast<const uint2*>(attn + t * cols + i);
            const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&u.x));
            const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&u.y));
            a = make_float4(x0.x, x0.y, x1.x, x1.y);
        }
        float4 g;
        if constexpr (sizeof(Q) == 4) {
            g = *reinterpret_cast<const float4*>(q_full + (t * n_head + h) * 2 * HD + HD + d);
        } else {
            const uint2 u = *reinterpret_cast<const uint2*>(q_full + (t * n_head + h) * 2 * HD + HD + d);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&u.x));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __hip_bfloat162*>(&u.y));
            g = make_float4(a.x, a.y, b.x, b.y);
        }
        const float4 val = make_float4(a.x / (1.0f + expf(-g.x)), a.y / (1.0f + expf(-g.y)),
                                       a.z / (1.0f + expf(-g.z)), a.w / (1.0f + expf(-g.w)));
        if constexpr (E4M3) {
            v[j] = val;
            m = fmaxf(m, fmaxf(fmaxf(fabsf(val.x), fabsf(val.y)), fmaxf(fabsf(val.z), fabsf(val.w))));
        } else {
            const __hip_bfloat162 lo = make_bfloat162_rn(val.x, val.y);
            const __hip_bfloat162 hi = make_bfloat162_rn(val.z, val.w);
            *reinterpret_cast<uint2*>(out16 + t * cols + i) =
                make_uint2(*reinterpret_cast<const unsigned*>(&lo), *reinterpret_cast<const unsigned*>(&hi));
            m = fmaxf(m, fmaxf(fmaxf(fabsf(__low2float(lo)), fabsf(__high2float(lo))),
                               fmaxf(fabsf(__low2float(hi)), fabsf(__high2float(hi)))));
        }
    }
#pragma unroll
    for (int o = kDenseWave / 2; o > 0; o >>= 1)
        m = fmaxf(m, __shfl_xor_sync(kDenseMask, m, o, kDenseWave));
    if ((threadIdx.x % kDenseWave) == 0) red[threadIdx.x / kDenseWave] = m;
    __syncthreads();
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 256 / kDenseWave; ++i) amax = fmaxf(amax, red[i]);
    if constexpr (E4M3) {
        if (threadIdx.x == 0) scales[t] = amax / 448.0f;
        const float q = amax > 0.0f ? 448.0f / amax : 0.0f;
#pragma unroll
        for (int j = 0; j < kPer; ++j) {
            const int i = (j * 256 + (int) threadIdx.x) * 4;
            if (i >= cols) break;
            const __hip_fp8x2_storage_t lo = __hip_cvt_float2_to_fp8x2(make_float2(v[j].x * q, v[j].y * q), __HIP_SATFINITE, __HIP_E4M3);
            const __hip_fp8x2_storage_t hi = __hip_cvt_float2_to_fp8x2(make_float2(v[j].z * q, v[j].w * q), __HIP_SATFINITE, __HIP_E4M3);
            *reinterpret_cast<uint32_t*>(codes + t * cols + i) = (uint32_t) lo | ((uint32_t) hi << 16);
        }
    } else {
        if (threadIdx.x == 0 && rowmax) rowmax[t] = amax;
    }
}


}  // namespace


void rms_norm_rows(const float* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream,
                   int64_t ld_out) {
    if (rows <= 0) return;
    rms_norm_rows_kernel<<<(unsigned) rows, 512, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, w, out, cols, ld_out > 0 ? ld_out : cols, eps);
    check("rms_norm_rows");
}

void add_scaled(float* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_kernel, blocks_for(n), dim3(256), 0, reinterpret_cast<hipStream_t>(stream), x, y, scale, n);
    check("add_scaled");
}

void rms_norm_rows(const uint16_t* x, const float* w, float* out, int64_t rows, int64_t cols, float eps, void* stream) {
    if (rows <= 0) return;
    rms_norm_rows_bf16_kernel<<<(unsigned) rows, 512, 0, reinterpret_cast<hipStream_t>(stream)>>>(reinterpret_cast<const __hip_bfloat16*>(x), w, out,
                                                                                  cols, eps);
    check("rms_norm_rows");
}
void add_scaled(uint16_t* x, const float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0) return;
    launch_pdl(add_scaled_bf16_kernel, blocks_for(n), dim3(256), 0, reinterpret_cast<hipStream_t>(stream), reinterpret_cast<__hip_bfloat16*>(x), y,
               scale, n);
    check("add_scaled");
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_bf16_kernel<<<blocks_for(n), 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, reinterpret_cast<__hip_bfloat16*>(y), n);
    check("to_bf16");
}
void to_f32(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    to_f32_kernel<<<blocks_for(n), 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(reinterpret_cast<const __hip_bfloat16*>(x), y, n);
    check("to_f32");
}

void scale_values(float* y, const float* scale, int64_t n, void* stream) {
    if (n <= 0 || scale == nullptr) return;
    scale_values_kernel<<<blocks_for(n), 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(y, scale, n);
    check("scale_values");
}

void swiglu_scaled(const float* g, const float* u, const float* sg, const float* su, float* h, int64_t rows,
                   int64_t width, int64_t ld_gu, void* stream) {
    if (rows <= 0) return;
    launch_pdl(swiglu_scaled_kernel, blocks_for(rows * width), dim3(256), 0, reinterpret_cast<hipStream_t>(stream), g, u, sg, su, h, rows, width,
               ld_gu);
    check("swiglu_scaled");
}

void bf16_rows_dot(const float* x, const uint16_t* w, float* y, int64_t T, int64_t N, int64_t K, void* stream, bool tiles) {
    if (T <= 0) return;
    if (K % 8 != 0) { basalt::log::error("basalt", "bf16_rows_dot: K %lld", (long long) K); std::exit(1); }
    (void) tiles;
    if (K % FD_K == 0) {
        bf16_rows_dot_gcn_kernel<<<dim3((unsigned) ((T + FD_T - 1) / FD_T),
                                        (unsigned) ((N + FD_N - 1) / FD_N)),
                                   128, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, w, y, T, N, K);
    } else {
        bf16_rows_dot_hip_kernel<<<dim3((unsigned) T, (unsigned) ((N + 1) / 2)), 128, 0,
                                   reinterpret_cast<hipStream_t>(stream)>>>(x, w, y, T, N, K);
    }
    check("bf16_rows_dot");
}

void f32_rows_dot(const float* x, const float* w, float* y, int64_t T, int64_t N, int64_t K, void* stream) {
    if (T <= 0 || N <= 0) return;
    if (K % FD_K != 0) { basalt::log::error("basalt", "f32_rows_dot: K %lld", (long long) K); std::exit(1); }
    f32_rows_dot_kernel<<<dim3((unsigned) ((T + FD_T - 1) / FD_T),
                               (unsigned) ((N + FD_N - 1) / FD_N)),
                          128, 0, reinterpret_cast<hipStream_t>(stream)>>>(x, w, y, T, N, K);
    check("f32_rows_dot");
}

void fp8_rows_dot_f32w(const uint8_t* x_fp8, const float* x_scale, const float* w, float* y, int64_t T, int64_t N,
                       int64_t K, void* stream) {
    if (T <= 0 || N <= 0) return;
    if (K % FD_K == 0) {
        fp8_rows_dot_f32w_gcn_kernel<<<dim3((unsigned) ((T + FD_T - 1) / FD_T),
                                            (unsigned) ((N + FD_N - 1) / FD_N)),
                                       128, 0, reinterpret_cast<hipStream_t>(stream)>>>(x_fp8, x_scale, w, y, T, N, K);
    } else {
        fp8_rows_dot_f32w_fallback_kernel<<<dim3((unsigned) T, (unsigned) ((N + 1) / 2)), 128, 0,
                                            reinterpret_cast<hipStream_t>(stream)>>>(x_fp8, x_scale, w, y, T, N, K);
    }
    check("fp8_rows_dot_f32w");
}

void gdn_gating_proj(const float* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    if (HV <= 0 || HV > INT_MAX / 2 || K <= 0 || T > INT_MAX / (2 * HV)) {
        throw std::invalid_argument("gdn_gating_proj: invalid dimensions");
    }
    gdn_gating_proj_gcn_kernel<float><<<(unsigned) (T * 2 * HV), 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        x, w_ab, dt, ssm_a, gate, beta, HV, K);
    check("gdn_gating_proj");
}
void gdn_gating_proj(const uint16_t* x, const uint16_t* w_ab, const float* dt, const float* ssm_a, float* gate, float* beta,
                     int64_t T, int64_t HV, int64_t K, void* stream) {
    if (T <= 0) return;
    if (HV <= 0 || HV > INT_MAX / 2 || K <= 0 || T > INT_MAX / (2 * HV)) {
        throw std::invalid_argument("gdn_gating_proj: invalid dimensions");
    }
    gdn_gating_proj_gcn_kernel<__hip_bfloat16><<<(unsigned) (T * 2 * HV), 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        reinterpret_cast<const __hip_bfloat16*>(x), w_ab, dt, ssm_a, gate, beta, HV, K);
    check("gdn_gating_proj");
}

namespace {
// Each pair's inverse frequency and the magnitude correction, once on the host in double.  Unscaled: theta^(-2i/rot).
// Scaled: ggml's rope_yarn on the frequency instead of the angle (the angle is the position times it): the
// interpolated frequency freq_scale theta^(-2i/rot), blended toward the trained one by the ramp at pair i times
// ext_factor; cos and sin times mscale.
RopeSpec rope_tables(const RopeSpec& rope) {
    RopeSpec r = rope;
    const RopeScaling& sc = rope.scaling;
    if (sc.type == RopeScalingType::None) {
        for (int i = 0; i < rope.rot / 2; ++i) r.inv_freq[i] = (float) std::pow((double) rope.theta, -2.0 * (double) i / (double) rope.rot);
        return r;
    }
    const double fs = sc.freq_scale();
    double cd[2];
    sc.corr_dims(rope.rot, cd);
    for (int i = 0; i < rope.rot / 2; ++i) {
        const double extrap = std::pow((double) rope.theta, -2.0 * (double) i / (double) rope.rot);
        const double mix = sc.ext_factor != 0 ? (double) rope_yarn_ramp((float) cd[0], (float) cd[1], i) * sc.ext_factor : 0.0;
        r.inv_freq[i] = (float) (fs * extrap * (1.0 - mix) + extrap * mix);
    }
    r.mscale = (float) sc.mscale();
    return r;
}
}  // namespace

void attn_qk_prepare(const float* q_full, const float* k, const float* v, const float* q_norm, const float* k_norm,
                     float eps, const RopeSpec& rope, const int32_t* pos, int64_t T, int n_head, int n_kv,
                     float* q_out, uint16_t* k_cache, uint16_t* v_cache, int64_t cell0, void* stream, int hd, bool gated,
                     int64_t cap, const int32_t* cell0_dev, KvInt8 q8, KvFar far_kv) {
    if (T <= 0) return;
    // rot 0: a layer with no rotary positions (its queries and keys are normed and cached as they are)
    if (rope.rot < 0 || rope.rot > hd || rope.rot % 2 || (hd != 128 && hd != 256)) {
        basalt::log::error("basalt", "attn_qk_prepare: a rotary width of %d in %d-wide heads", rope.rot, hd);
        std::exit(1);
    }
    const dim3 grid((unsigned) T, (unsigned) (n_head + n_kv));
    const int qs = gated ? 2 * hd : hd;
    const RopeSpec r = rope_tables(rope);
    if (hd == 256)
        launch_pdl(attn_qk_prepare_kernel<256>, grid, dim3(256), 0, reinterpret_cast<hipStream_t>(stream), q_full, k, v, q_norm, k_norm, eps, r,
                   pos, n_head, n_kv, q_out, (__half*) k_cache, (__half*) v_cache, cell0, qs, cap, cell0_dev, q8, far_kv);
    else
        launch_pdl(attn_qk_prepare_kernel<128>, grid, dim3(128), 0, reinterpret_cast<hipStream_t>(stream), q_full, k, v, q_norm, k_norm, eps, r,
                   pos, n_head, n_kv, q_out, (__half*) k_cache, (__half*) v_cache, cell0, qs, cap, cell0_dev, q8, far_kv);
    check("attn_qk_prepare");
}

void attn_qk_prepare_bf16(const uint16_t* q_full, const uint16_t* k, const uint16_t* v, const float* q_norm, const float* k_norm,
                          float eps, const RopeSpec& rope, const int32_t* pos, int64_t T, int n_head, int n_kv, uint16_t* q_out,
                          int64_t cell0, void* stream, KvInt8 q8, uint16_t* k_cache, uint16_t* v_cache, KvFar far_kv) {
    if (T <= 0) return;
    if (rope.rot <= 0 || rope.rot > 256 || rope.rot % 2) {
        basalt::log::error("basalt", "attn_qk_prepare_bf16: a rotary width of %d", rope.rot);
        std::exit(1);
    }
    const dim3 grid((unsigned) T, (unsigned) (n_head + n_kv));
    const RopeSpec r = rope_tables(rope);
    const __hip_bfloat16* qf = reinterpret_cast<const __hip_bfloat16*>(q_full);
    const __hip_bfloat16* kk = reinterpret_cast<const __hip_bfloat16*>(k);
    const __hip_bfloat16* vv = reinterpret_cast<const __hip_bfloat16*>(v);
    launch_pdl(attn_qk_prepare_kernel<256, __hip_bfloat16, __hip_bfloat16>, grid, dim3(256), 0, reinterpret_cast<hipStream_t>(stream), qf, kk, vv,
               q_norm, k_norm, eps, r, pos, n_head, n_kv, reinterpret_cast<__hip_bfloat16*>(q_out), (__half*) k_cache, (__half*) v_cache, cell0, 512, (int64_t) 0,
               (const int32_t*) nullptr, q8, far_kv);
    check("attn_qk_prepare_bf16");
}

void dyn_conv2(const float* x, const float* dyn, int64_t ld_dyn, const float* base, float* out, int64_t T, int64_t H,
               int group, void* stream) {
    if (T <= 0) return;
    launch_pdl(dyn_conv2_kernel, blocks_for(T * H), dim3(256), 0, reinterpret_cast<hipStream_t>(stream), x, dyn, ld_dyn, base, out, T, H, group);
    check("dyn_conv2");
}

void candidate_path(const float* lp_rows, int stride, int top, const float* h, const uint16_t* pred, const uint16_t* succ,
                    int rank, const int32_t* anchor, int n, int32_t* ids, float* conf, const CandidateDraw& draw, void* stream) {
    if (n <= 0) return;
    if (top <= 0 || top > 64 || rank <= 0 || rank % 32 || rank > 1024) {
        basalt::log::error("basalt", "candidate_path: %d candidates of rank %d", top, rank);
        std::exit(1);
    }
    const int threads = ((rank + kDenseWave - 1) / kDenseWave) * kDenseWave;
    candidate_path_kernel<<<1, threads, (size_t) rank * sizeof(float), reinterpret_cast<hipStream_t>(stream)>>>(lp_rows, stride, top, h, pred, succ, rank, anchor, n, ids, conf, draw);
    check("candidate_path");
}

void attn_gate(const float* attn, const float* q_full, float* out, int64_t T, int n_head, void* stream) {
    const int64_t n = T * n_head * HD;
    if (n <= 0) return;
    attn_gate_kernel<<<blocks_for(n), 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(attn, q_full, out, n, n_head);
    check("attn_gate");
}

void attn_gate_e4m3(const float* attn, const float* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<float><<<(unsigned) T, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(attn, q_full, n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__hip_bfloat16, __hip_bfloat16><<<(unsigned) T, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        reinterpret_cast<const __hip_bfloat16*>(attn), reinterpret_cast<const __hip_bfloat16*>(q_full), n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_e4m3(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint8_t* codes, float* scales, void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_e4m3: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__hip_bfloat16><<<(unsigned) T, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        attn, reinterpret_cast<const __hip_bfloat16*>(q_full), n_head, codes, scales);
    check("attn_gate_e4m3");
}
void attn_gate_bf16(const uint16_t* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_bf16: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__hip_bfloat16, __hip_bfloat16, false><<<(unsigned) T, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        reinterpret_cast<const __hip_bfloat16*>(attn), reinterpret_cast<const __hip_bfloat16*>(q_full), n_head, nullptr,
        nullptr, reinterpret_cast<__hip_bfloat16*>(out), rowmax);
    check("attn_gate_bf16");
}
void attn_gate_bf16(const float* attn, const uint16_t* q_full, int64_t T, int n_head, uint16_t* out, float* rowmax,
                    void* stream) {
    if (T <= 0) return;
    if (n_head * HD > 256 * 4 * 8) {
        basalt::log::error("basalt", "attn_gate_bf16: %d heads", n_head);
        std::abort();
    }
    attn_gate_token_kernel<__hip_bfloat16, float, false><<<(unsigned) T, 256, 0, reinterpret_cast<hipStream_t>(stream)>>>(
        attn, reinterpret_cast<const __hip_bfloat16*>(q_full), n_head, nullptr, nullptr,
        reinterpret_cast<__hip_bfloat16*>(out), rowmax);
    check("attn_gate_bf16");
}

}  // namespace basalt::kernels
