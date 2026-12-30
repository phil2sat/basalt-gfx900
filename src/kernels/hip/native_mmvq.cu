// Arithmetic adapted from the MIT-licensed llama.cpp 3cf03257f219afbe7334045ff7c6a06ac68c627d quantized dot kernels.
//
// MIT License
// Copyright (c) 2023-2026 The ggml authors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/pdl.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "basalt/kernels/wave32.hpp"
#include "basalt/kernels/hip_ops.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <string>

namespace basalt::kernels {
namespace {

constexpr int QK = 256;
constexpr int Q8K = 32;
constexpr int QI = 32;
constexpr int VDR = 2;
constexpr int WARPS = 4;
constexpr int WARP = 32;
// Four output rows a block for the K-quant single-column kernels (Q3_K, Q4_K): the rows of one block read the activation
// once, and Muse Glimmer's decode measured 188.2 -> 166.7 ms a token on the WX 9100 with bit-identical output
// (ROWS 2: 191 ms, ROWS 8: 199 ms).  BASALT_KQ_ROWS=1|2|4|8 (read at startup, the setter overrides it, for tests and
// sweeps) picks another geometry; 0 keeps the pinned one (one row a block, WARPS rows on the small-K path).  A row's
// dot and its reduction are its own, so a row's bits never depend on the rows beside it.
int g_kq_rows = -1;
int kq_rows() {
    if (g_kq_rows < 0) {
        const char* e = std::getenv("BASALT_KQ_ROWS");
        const int v = e ? std::atoi(e) : 4;
        g_kq_rows = (v == 1 || v == 2 || v == 4 || v == 8) ? v : 0;
    }
    return g_kq_rows;
}
void native_mmvq_set_kq_rows(int rows) {
    g_kq_rows = (rows == 1 || rows == 2 || rows == 4 || rows == 8) ? rows : 0;
}
constexpr int QUANT_THREADS = 256;

constexpr int MAX_PLANES_NCOLS = 320;

void validate_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || block_elems <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > 8) {
        throw std::invalid_argument("native MMVQ requires 1 <= ncols <= 8");
    }
}

void validate_planes_shape(int n_in, int ncols, int block_elems = Q8K) {
    if (n_in <= 0 || block_elems <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native planes MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > MAX_PLANES_NCOLS) {
        throw std::invalid_argument("native planes MMVQ requires 1 <= ncols <= 320");
    }
}

void validate_pointer(const void* pointer) {
    if (pointer == nullptr || reinterpret_cast<std::uintptr_t>(pointer) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}

void validate_stream(void* stream) {
    if (stream == nullptr) throw std::invalid_argument("native MMVQ requires an explicit non-null HIP stream");
}

void launch_check() {
    const hipError_t error = hipGetLastError();
    if (error != hipSuccess) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + hipGetErrorString(error));
    }
}
__device__ __forceinline__ uint32_t hip_byte_perm(uint32_t a, uint32_t b, uint32_t selector) {
    const uint64_t source = (static_cast<uint64_t>(b) << 32) | a;
    uint32_t result = 0;
#pragma unroll
    for (int byte = 0; byte < 4; ++byte) {
        const uint32_t index = (selector >> (4 * byte)) & 0x0fu;
        const uint32_t value = index < 8 ? static_cast<uint32_t>((source >> (8 * index)) & 0xffu) : 0u;
        result |= value << (8 * byte);
    }
    return result;
}

struct Q5KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
struct Q20Block {
    half d;
    uint8_t qs[16];
};
struct Q3KBlock {
    uint8_t hmask[32];
    uint8_t qs[64];
    uint8_t scales[12];
    half d;
};
struct IQ4XSBlock {
    half d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
struct Q4KBlock {
    half2 dm;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct Q6KBlock {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    half d;
};
struct Q40Block {
    half d;
    uint8_t qs[16];
};
struct Q50Block {
    half d;
    uint8_t qh[4];
    uint8_t qs[16];
};
struct Q80Block {
    half d;
    int8_t qs[32];
};
struct IQ4NLBlock {
    half d;
    uint8_t qs[16];
};
static_assert(sizeof(Q5KBlock) == 176 && alignof(Q5KBlock) == 4);
static_assert(sizeof(Q81Block) == 36 && alignof(Q81Block) == 4);
static_assert(sizeof(Q20Block) == 18 && alignof(Q20Block) == 2 && offsetof(Q20Block, qs) == 2);
static_assert(sizeof(Q3KBlock) == 110 && alignof(Q3KBlock) == 2 && offsetof(Q3KBlock, qs) == 32 &&
              offsetof(Q3KBlock, scales) == 96 && offsetof(Q3KBlock, d) == 108);
static_assert(sizeof(IQ4XSBlock) == 136 && alignof(IQ4XSBlock) == 2 &&
              offsetof(IQ4XSBlock, scales_h) == 2 && offsetof(IQ4XSBlock, scales_l) == 4 &&
              offsetof(IQ4XSBlock, qs) == 8);
static_assert(offsetof(Q5KBlock, scales) == 4 && offsetof(Q5KBlock, qh) == 16 &&
              offsetof(Q5KBlock, qs) == 48 && offsetof(Q81Block, qs) == 4);
static_assert(sizeof(Q4KBlock) == 144 && alignof(Q4KBlock) == 4 &&
              offsetof(Q4KBlock, scales) == 4 && offsetof(Q4KBlock, qs) == 16);
static_assert(sizeof(Q6KBlock) == 210 && alignof(Q6KBlock) == 2 &&
              offsetof(Q6KBlock, qh) == 128 && offsetof(Q6KBlock, scales) == 192 &&
              offsetof(Q6KBlock, d) == 208);
static_assert(sizeof(Q40Block) == 18 && alignof(Q40Block) == 2 && offsetof(Q40Block, qs) == 2);
static_assert(sizeof(Q50Block) == 22 && alignof(Q50Block) == 2 &&
              offsetof(Q50Block, qh) == 2 && offsetof(Q50Block, qs) == 6);
static_assert(sizeof(Q80Block) == 34 && alignof(Q80Block) == 2 && offsetof(Q80Block, qs) == 2);
static_assert(sizeof(IQ4NLBlock) == 18 && alignof(IQ4NLBlock) == 2 && offsetof(IQ4NLBlock, qs) == 2);

__device__ __forceinline__ float warp_sum(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x += __shfl_xor(x, offset, WARP);
    }
    return x;
}

__device__ __forceinline__ float warp_max(float x) {
#pragma unroll
    for (int offset = WARP / 2; offset > 0; offset >>= 1) {
        x = fmaxf(x, __shfl_xor(x, offset, WARP));
    }
    return x;
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_quantize_q8_1_kernel(const float* __restrict__ x,
                                           Q81Block* __restrict__ y, int n_in) {
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

// The Q8_1 quantizer with the four 8-value group sums per block (Q4_K's min correction): the same Q8_1 bytes
// and ds as native_quantize_q8_1_kernel, plus sums[block][j] = sum(qs[j*4..j*4+3]) + sum(qs[(j+4)*4..+3]) as the
// exact int16. The block's 32 lanes are one warp: lanes 4j..4j+3 and 16+4j..16+4j+3 form group j.
__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_quantize_q8_1_sums_kernel(const float* __restrict__ x, Q81Block* __restrict__ y,
                                                 int16_t* __restrict__ sums, int n_in) {
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return;
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
    // the four-lane partial of this lane's group, then the partner lane 16 away (the other 4-byte word)
    int v = (int) q;
    v += __shfl_xor(v, 1, WARP);
    v += __shfl_xor(v, 2, WARP);
    const int other = __shfl_xor(v, 16, WARP);
    const int lane = i % Q8K;
    if (lane < 16 && (lane & 3) == 0) {
        const int block = i / Q8K;
        sums[(std::size_t) block * 4 + lane / 4] = (int16_t) (v + other);
    }
}

__launch_bounds__(QUANT_THREADS, 1)
__global__ void native_swiglu_quantize_q8_1_kernel(const float* __restrict__ gate,
                                                   const float* __restrict__ up,
                                                   Q81Block* __restrict__ y, int n_in) {
    pdl_launch_dependents();
    pdl_wait();
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_in) return; // n_in is a multiple of 32: only whole warps return.
    const float gi = gate[i];
    const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), up[i]);
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);   // q8_1_finite.hpp - the same bits for every finite block
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    if (i % Q8K == 0) y[i / Q8K].ds = q8_1_ds(d, sum);
}

// Exact pinned vec_dot_q5_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q5_q8_dot_impl(
    const int* __restrict__ vl, const int* __restrict__ vh, const int* __restrict__ u,
    const uint32_t scm, const half2& dm5,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl0i = (vl[0] >> (4 * i)) & 0x0f0f0f0f;
        const int vl1i = (vl[1] >> (4 * i)) & 0x0f0f0f0f;
        const int vh0i = ((vh[0] >> i) << 4) & 0x10101010;
        const int vh1i = ((vh[1] >> i) << 4) & 0x10101010;
        const int v0i = vl0i | vh0i;
        const int v1i = vl1i | vh1i;
        const int dot1 = DP4A(v0i, u[2 * i], DP4A(v1i, u[2 * i + 1], 0));
        const int dot2 = DP4A(0x01010101, u[2 * i], DP4A(0x01010101, u[2 * i + 1], 0));
        sumf_d += d8[i] * (dot1 * (int) packed_byte(scm, i));
        sumf_m += d8[i] * (dot2 * (int) packed_byte(scm, 2 + i));
    }
    const float2 dm5f = __half22float2(dm5);
    return dm5f.x * sumf_d - dm5f.y * sumf_m;
}

__device__ __forceinline__ float q5_q8_dot(const Q5KBlock* __restrict__ bq5,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int vl[2];
    int vh[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
    vl[0] = ql[0];
    vl[1] = ql[4];
    vh[0] = qh[0] >> bq8_offset;
    vh[1] = qh[4] >> bq8_offset;

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint32_t scm = pack_scale_min(aux);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q5_q8_dot_impl(vl, vh, u, scm, bq5->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q5_k_mmvq_kernel(const Q5KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    pdl_wait();
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q5_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q2_0_q8_1: each thread handles one 32-element chunk.
// The weight block is only 2-byte aligned, so qs is intentionally loaded as
// int16_t, unlike the naturally 4-byte aligned activation codes.
__device__ __forceinline__ float q2_q8_dot(const Q20Block* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const float d2 = w->d;
    const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
    const Q81Block* chunk = x + iqs;
    const int* q8 = reinterpret_cast<const int*>(chunk->qs);
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int q = qs[j];
        const int u = q8[j * 2];
        const int v = q8[j * 2 + 1];
        const int qe = hip_byte_perm(0x020100ff, 0x020100ff, q >> 0);
        const int qo = hip_byte_perm(0x020100ff, 0x020100ff, q >> 2);
        const int qx = hip_byte_perm(qe, qo, 0x5140);
        const int qy = hip_byte_perm(qe, qo, 0x7362);
        sumi = DP4A(u, qx, sumi);
        sumi = DP4A(v, qy, sumi);
    }
    const float d8 = __low2float(chunk->ds);
    return d2 * d8 * sumi;
}

// Q2_0 generic MMVQ: QK=64, QI=2, VDR=1, 64 blocks per iteration.
// Preserve the same outer accumulation and cross-warp reduction as the oracle.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q2_0_mmvq_kernel(const Q20Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 2;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 64;
    float tmp[ROWS] = {};
    for (int kbx = tid / 2; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 2;
        const int kqs = tid % 2;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q2_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// HIP implementation of the pinned Q2_0 byte-selection sequence.
__device__ __forceinline__ int load_int_b2(const void* ptr, int i32) {
    int value;
    __builtin_memcpy(&value, static_cast<const uint8_t*>(ptr) + 4 * i32, sizeof(int));
    return value;
}

__device__ __forceinline__ int2 load_int2_b2(const void* ptr, int i32) {
    int2 value;
    __builtin_memcpy(&value, static_cast<const uint8_t*>(ptr) + 4 * i32, sizeof(int2));
    return value;
}
__device__ __forceinline__ void lds_barrier() {
    __syncthreads();
}

__device__ __forceinline__ float q3_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const uint8_t* __restrict__ scales,
                                              int scale_offset, float d3,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int isc = scale_offset + 2 * i;
        const int isc_low = isc % 8;
        const int sc_shift_low = 4 * (isc / 8);
        const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
        const int isc_high = isc % 4;
        const int sc_shift_high = 2 * (isc / 4);
        const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
        const int sc = (sc_low | sc_high) - 32;
        const int vil = (vl >> (2 * i)) & 0x03030303;
        const int vih = ((vh >> i) << 2) & 0x04040404;
        const int vi = sub_s8x4_sat(vil, vih);
        sumf += d8[i] * (DP4A(vi, u[i], 0) * sc);
    }
    return d3 * sumf;
}

__device__ __forceinline__ float q3_q8_dot(const Q3KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 8);
    const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
    const float d = w->d;
    const int vl = load_int_b2(w->qs, iqs);
    const int vh = ~load_int_b2(w->hmask, iqs % 8) >> bq8_offset;
    int u[4];
    float d8[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + i].ds);
    }
    return q3_q8_dot_impl(vl, vh, u, w->scales, scale_offset, d, d8);
}

// Q3_K generic MMVQ: QK=256, QI=16, VDR=1, eight blocks per iteration; ROWS output rows a block.
template<int ROWS>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q3_k_mmvq_kernel(const Q3KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 16;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 16; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 16;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q3_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// The pinned nonlinear IQ4 codebook and its HIP two-stage byte lookup. The
// explicit alignment satisfies the four 32-bit table loads; values are unchanged.
__device__ __align__(4) int8_t iq4nl_values[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __forceinline__ int2 iq4_table_lookup(int q4) {
    const uint32_t* t32 = reinterpret_cast<const uint32_t*>(iq4nl_values);
    const uint32_t uq = static_cast<uint32_t>(q4);
    const uint32_t lo_idx = uq & 0x07070707u;
    const uint32_t lo_0 = __builtin_amdgcn_perm(t32[1], t32[0], lo_idx);
    const uint32_t lo_1 = __builtin_amdgcn_perm(t32[3], t32[2], lo_idx);
    const uint32_t lo_m = ((uq >> 3) & 0x01010101u) * 0xffu;
    const uint32_t vx = (lo_0 & ~lo_m) | (lo_1 & lo_m);
    const uint32_t uq_hi = uq >> 4;
    const uint32_t hi_idx = uq_hi & 0x07070707u;
    const uint32_t hi_0 = __builtin_amdgcn_perm(t32[1], t32[0], hi_idx);
    const uint32_t hi_1 = __builtin_amdgcn_perm(t32[3], t32[2], hi_idx);
    const uint32_t hi_m = ((uq_hi >> 3) & 0x01010101u) * 0xffu;
    const uint32_t vy = (hi_0 & ~hi_m) | (hi_1 & hi_m);
    return make_int2(static_cast<int>(vx), static_cast<int>(vy));
}

// Exact pinned vec_dot_iq4_xs_q8_1: a lane consumes one 32-element subblock,
// computes integer dot products, applies signed scale in the integer domain,
// then multiplies the two half scales and integer sum in the original order.
__device__ __forceinline__ float iq4_xs_q8_dot(const IQ4XSBlock* __restrict__ w,
                                              const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int aux_q4 = reinterpret_cast<const int*>(w->qs)[iqs + j];
        const int2 v = iq4_table_lookup(aux_q4);
        const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
        const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
        sumi = DP4A(v.x, u0, sumi);
        sumi = DP4A(v.y, u1, sumi);
    }
    const int ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) |
                   (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
    sumi *= ls - 32;
    const float d = __half2float(w->d) * __low2float(x[iqs / 4].ds);
    return d * sumi;
}

// IQ4_XS generic MMVQ: QK=256, QI=32, VDR=4,16 blocks per iteration.
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_iq4_xs_mmvq_kernel(const IQ4XSBlock* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 4 * WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    pdl_wait();
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 8; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = 4 * (tid % 8);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += iq4_xs_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q4_K_q8_1_impl_vmmq expression and integer dot order.
__device__ __forceinline__ float q4_q8_dot_impl(
    const int* __restrict__ v, const int* __restrict__ u,
    const uint32_t scm, const half2& dm4,
    const float* __restrict__ d8) {
    float sumf_d = 0.0f;
    float sumf_m = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v0i = (v[0] >> (4 * i)) & 0x0f0f0f0f;
        const int v1i = (v[1] >> (4 * i)) & 0x0f0f0f0f;
        const int dot1 = DP4A(v1i, u[2 * i + 1], DP4A(v0i, u[2 * i], 0));
        const int dot2 = DP4A(0x01010101, u[2 * i + 1], DP4A(0x01010101, u[2 * i], 0));
        sumf_d += d8[i] * (dot1 * (int) packed_byte(scm, i));
        sumf_m += d8[i] * (dot2 * (int) packed_byte(scm, 2 + i));
    }
    const float2 dm4f = __half22float2(dm4);
    return dm4f.x * sumf_d - dm4f.y * sumf_m;
}

__device__ __forceinline__ float q4_q8_dot(const Q4KBlock* __restrict__ bq4,
                                          const Q81Block* __restrict__ bq8, int iqs) {
    int v[2];
    int u[4];
    float d8[2];
    const int bq8_offset = 2 * ((iqs / 2) / 4);
    const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
    v[0] = ql[0];
    v[1] = ql[4];

    const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
    const int j = bq8_offset / 2;
    const int jm = j & 1;
    const uint32_t s0 = scales[jm];
    const uint32_t s2 = scales[jm + 2];
    const uint32_t s4 = scales[jm + 4];
    const uint32_t hi = uint32_t(-int32_t(j >= 2));
    uint16_t aux[2];
    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) |
                     ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) |
                     ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
    const uint32_t scm = pack_scale_min(aux);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const Q81Block* bq8i = bq8 + bq8_offset + i;
        d8[i] = __low2float(bq8i->ds);
        const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
        u[2 * i] = q8[0];
        u[2 * i + 1] = q8[4];
    }
    return q4_q8_dot_impl(v, u, scm, bq4->dm, d8);
}

// The generic ncols=1 oracle uses 4 warps and 1 row (or 4 rows for small K),
// eight weight blocks per K iteration, warp-ascending shared sum, then XOR tree.
template<int ROWS>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q4_k_mmvq_kernel(const Q4KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int BLOCKS_PER_ITER = VDR * WARPS * WARP / QI;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    pdl_wait();
    const int blocks_per_row = n_in / QK;
    float tmp[ROWS] = {};
    for (int kbx = tid / (QI / VDR); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * (QK / Q8K);
        const int kqs = VDR * (tid % (QI / VDR));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            // The source assumes allocator padding for partial row groups. This
            // guard preserves every valid row's math without an out-of-bounds read.
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += q4_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}

// Exact pinned vec_dot_q6_K_q8_1: keep signed per-16-element scales,
// signed-byte subtraction, DP4A order, and the float accumulation sequence.
// sc[i] is the block's scales[4 * i] at the lane's scale offset.
__device__ __forceinline__ float q6_q8_dot_sc(int vl, int vh, const int* __restrict__ u, const int (&sc)[2], float d,
                                              const float* __restrict__ d8) {
    float sumf = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vil = (vl >> (4 * i)) & 0x0f0f0f0f;
        const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
        const int vi = sub_s8x4_sat(vil | vih, 0x20202020);
        sumf += d8[i] * (DP4A(vi, u[i], 0) * sc[i]);
    }
    return d * sumf;
}

__device__ __forceinline__ float q6_q8_dot_impl(int vl, int vh, const int* __restrict__ u,
                                              const int8_t* __restrict__ scales,
                                              float d, const float* __restrict__ d8) {
    const int sc[2] = {scales[0], scales[4]};
    return q6_q8_dot_sc(vl, vh, u, sc, d, d8);
}

__device__ __forceinline__ float q6_q8_dot(const Q6KBlock* __restrict__ w,
                                          const Q81Block* __restrict__ x, int iqs) {
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int vl = load_int_b2(w->ql, iqs);
    const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
    int u[2];
    float d8[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        u[i] = reinterpret_cast<const int*>(x[bq8_offset + 2 * i].qs)[iqs % 8];
        d8[i] = __low2float(x[bq8_offset + 2 * i].ds);
    }
    return q6_q8_dot_impl(vl, vh, u, w->scales + scale_offset, w->d, d8);
}

// Q6_K generic MMVQ: QK=256, QI=32, VDR=1, four blocks per iteration.  Mapped: output row r is weight row rows[r].
template<bool SmallK, bool Mapped>
__device__ __forceinline__ void q6_k_mmvq_body(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                               float* __restrict__ y, int n_in, int n_out,
                                               const int32_t* __restrict__ rows) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = WARPS * WARP / 32;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    pdl_wait();
    const int blocks_per_row = n_in / 256;
    float tmp[ROWS] = {};
    for (int kbx = tid / 32; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kby = kbx * 8;
        const int kqs = tid % 32;
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const int wr = Mapped ? __ldg(rows + row0 + i) : row0 + i;
                const std::size_t block = std::size_t(wr) * blocks_per_row + kbx;
                tmp[i] += q6_q8_dot(w + block, x + kby, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_mmvq_kernel(const Q6KBlock* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    q6_k_mmvq_body<SmallK, false>(w, x, y, n_in, n_out, nullptr);
}
template<bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_mmvq_rows_kernel(const Q6KBlock* __restrict__ w, const int32_t* __restrict__ rows,
                                             const Q81Block* __restrict__ x, float* __restrict__ y, int n_in,
                                             int n_out) {
    q6_k_mmvq_body<SmallK, true>(w, x, y, n_in, n_out, rows);
}

// The four 32-element formats use native two-byte loads and VDR=2. The affine
// Q4_0/Q5_0 correction consumes the original-input sum stored in Q8_1, exactly
// as the pinned HIP dot does; a signed-integer code substitution would differ.
__device__ __forceinline__ float small_q8_dot(const Q40Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int vi0 = (v >> 0) & 0x0f0f0f0f;
        const int vi1 = (v >> 4) & 0x0f0f0f0f;
        sumi = DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        sumi = DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 4 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q50Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int vl = load_int_b2(w->qs, iqs + i);
        const int vh = load_int_b2(w->qh, 0) >> (4 * (iqs + i));
        int vi0 = (vl >> 0) & 0x0f0f0f0f;
        vi0 |= (vh << 4) & 0x00000010;
        vi0 |= (vh << 11) & 0x00001000;
        vi0 |= (vh << 18) & 0x00100000;
        vi0 |= (vh << 25) & 0x10000000;
        sumi = DP4A(vi0, reinterpret_cast<const int*>(x->qs)[iqs + i], sumi);
        int vi1 = (vl >> 4) & 0x0f0f0f0f;
        vi1 |= (vh >> 12) & 0x00000010;
        vi1 |= (vh >> 5) & 0x00001000;
        vi1 |= (vh << 2) & 0x00100000;
        vi1 |= (vh << 9) & 0x10000000;
        sumi = DP4A(vi1, reinterpret_cast<const int*>(x->qs)[iqs + i + 4], sumi);
    }
    const float2 ds = __half22float2(x->ds);
    const float d = w->d;
    return d * (sumi * ds.x - 8 * ds.y);
}

__device__ __forceinline__ float small_q8_dot(const Q80Block* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = load_int_b2(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = DP4A(v, u, sumi);
    }
    const float d0 = w->d;
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

// Q8_0 weight words and scales, plain or (Stream) cache-streaming; the same values either way.
template<bool Stream> __device__ __forceinline__ int q80_word(const int8_t* qs, int i32) {
    if constexpr (Stream) {
        const auto* x = reinterpret_cast<const unsigned short*>(qs);
        int value = load_cs(x + 2 * i32);
        value |= load_cs(x + 2 * i32 + 1) << 16;
        return value;
    } else {
        return load_int_b2(qs, i32);
    }
}
template<bool Stream> __device__ __forceinline__ float q80_scale(const Q80Block* b) {
    if constexpr (Stream) return __half2float(load_cs(&b->d));
    else return b->d;
}
template<bool Stream> __device__ __forceinline__ float small_q8_dot_s(const Q80Block* __restrict__ w,
                                                                    const Q81Block* __restrict__ x, int iqs) {
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int v = q80_word<Stream>(w->qs, iqs + i);
        const int u = reinterpret_cast<const int*>(x->qs)[iqs + i];
        sumi = DP4A(v, u, sumi);
    }
    const float d0 = q80_scale<Stream>(w);
    const float d1 = __low2float(x->ds);
    return d0 * d1 * float(sumi);
}

__device__ __forceinline__ float small_q8_dot(const IQ4NLBlock* __restrict__ w,
                                             const Q81Block* __restrict__ x, int iqs) {
    const int* q8 = reinterpret_cast<const int*>(x->qs) + iqs;
    int sumi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int2 v = iq4_table_lookup(load_int_b2(w->qs, iqs + i));
        sumi = DP4A(v.x, q8[i], sumi);
        sumi = DP4A(v.y, q8[i + 4], sumi);
    }
    const float d = __half2float(w->d) * __low2float(x->ds);
    return d * sumi;
}

// QI=4 for Q4_0/Q5_0/IQ4_NL and QI=8 for Q8_0. With VDR=2 this preserves
// the pinned 64/32-block iteration and 2048/1024-element small-K thresholds.
template<typename Weight, int Qi, bool SmallK>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_small_mmvq_kernel(const Weight* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    constexpr int ROWS = SmallK ? WARPS : 1;
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * int(blockIdx.x);
    const int blocks_per_row = n_in / 32;
    float tmp[ROWS] = {};
    for (int kbx = tid / (Qi / 2); kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
        const int kqs = 2 * (tid % (Qi / 2));
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                tmp[i] += small_q8_dot(w + block, x + kbx, kqs);
            }
        }
    }
    __shared__ float partial[WARPS - 1][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][i][threadIdx.x] = tmp[i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int i = 0; i < ROWS; ++i) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[i] += partial[l][i][threadIdx.x];
        tmp[i] = warp_sum(tmp[i]);
        if (threadIdx.x == i && row0 + i < n_out) y[row0 + i] = tmp[i];
    }
}


// The Q8_0 one-column kernel: the same per-row arithmetic as native_small_mmvq_kernel, with the first weight blocks
// loaded before pdl_wait (weights are constant) and the dependents let in at the start, so the launch overlaps the
// previous kernel's tail. Plain launches run it unchanged. Stream: the weights are read cache-streaming.
// NCOLS > 1 (not SmallK): columns j read x + j * (n_in / 32) and write y + j * n_out, each weight block loaded once
// for all of them; each column's sums are the one-column kernel's in the same order, so it is BITWISE a one-column
// call on that column, like native_mmvq_multi_kernel's exact layout (which this replaces for Q8_0).
// The body takes the block's index `bx` (blockIdx.x in its own launch; a segment's own index in a segmented launch).
// ROWS_T > 0 overrides the rows a block owns (0 = the default layout); one warp still owns one output row at the end
// and every lane's chain keeps its kbx order, so each row's bits are the default layout's whatever ROWS_T is.
template<bool SmallK, bool Stream, int NCOLS, bool Scatter = false, int ROWS_T = 0>
__device__ __forceinline__ void small_q80_body(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                               float* __restrict__ y, int n_in, int n_out, int bx,
                                               float softcap = 0.0f, int dst_stride = 0, int dst_off = 0) {
    constexpr int Qi = 8;
    static_assert(ROWS_T == 0 || (!Scatter && ROWS_T <= WARPS), "a row override needs the plain write path");
    constexpr int ROWS = ROWS_T > 0 ? ROWS_T : (SmallK ? (NCOLS <= 6 ? WARPS : 2) : 1);
    constexpr int BLOCKS_PER_ITER = 2 * WARPS * WARP / Qi;
    constexpr int NPRE = 3;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bx;
    const int blocks_per_row = n_in / 32;
    const int x_stride = n_in / 32;
    const int kbx0 = tid / (Qi / 2);
    const int kqs = 2 * (tid % (Qi / 2));
    float tmp[NCOLS][ROWS] = {};
    pdl_launch_dependents();
    pdl_wait();
    const Q80Block* wr[ROWS];
#pragma unroll
    for (int i = 0; i < ROWS; ++i) wr[i] = w + std::size_t(min(row0 + i, n_out - 1)) * blocks_per_row;
    if constexpr (NCOLS == 1) {
        for (int kbx = kbx0; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
            const int2 ux = load_int2_b2(x[kbx].qs, kqs);
            const float dx = __low2float(x[kbx].ds);
            int2 qw[ROWS];
            __half dw_h[ROWS];
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const Q80Block* b = wr[i] + kbx;
                qw[i] = load_int2_b2(b->qs, kqs);
                dw_h[i] = b->d;
            }
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const float d = static_cast<float>(dw_h[i]);
                int sumi = DP4A(qw[i].x, ux.x, 0);
                sumi = DP4A(qw[i].y, ux.y, sumi);
                tmp[0][i] += d * dx * float(sumi);
            }
        }
        if constexpr (SmallK) {
            __shared__ float partial[WARPS][ROWS][WARP];
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y][i][threadIdx.x] = tmp[0][i];
            lds_barrier();
            const int r_i = int(threadIdx.y);
            if (r_i >= ROWS) return;   // ROWS < WARPS: the extra warps only contributed their partials above
            float acc = partial[0][r_i][threadIdx.x];
            acc += partial[1][r_i][threadIdx.x];
            acc += partial[2][r_i][threadIdx.x];
            acc += partial[3][r_i][threadIdx.x];
            acc = warp_sum(acc);
            if constexpr (!Scatter) {
                if (threadIdx.x == 0 && row0 + r_i < n_out) y[row0 + r_i] = acc;
            } else {
                if (threadIdx.x == 0) {
                    const float out_v = (softcap > 0.0f) ? (softcap * tanhf(acc * (1.0f / softcap))) : acc;
                    partial[0][r_i][0] = out_v;
                }
                lds_barrier();
                if (threadIdx.y == 0 && threadIdx.x == 0) {
                    float* outp = y + dst_off + row0;
                    const std::uintptr_t out_addr = reinterpret_cast<std::uintptr_t>(outp);
                    if (ROWS == 4 && row0 + 4 <= n_out && ((out_addr & 15u) == 0u)) {
                        *reinterpret_cast<float4*>(outp) =
                            make_float4(partial[0][0][0], partial[0][1][0], partial[0][2][0], partial[0][3][0]);
                    } else if (ROWS == 4 && row0 + 2 <= n_out && ((out_addr & 7u) == 0u)) {
                        *reinterpret_cast<float2*>(outp) = make_float2(partial[0][0][0], partial[0][1][0]);
                        if (row0 + 4 <= n_out) {
                            *reinterpret_cast<float2*>(outp + 2) = make_float2(partial[0][2][0], partial[0][3][0]);
                        } else if (row0 + 3 <= n_out) {
                            outp[2] = partial[0][2][0];
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < ROWS; ++i)
                            if (row0 + i < n_out) outp[i] = partial[0][i][0];
                    }
                }
            }
            return;
        }
    } else {
        for (int kbx = kbx0; kbx < blocks_per_row; kbx += BLOCKS_PER_ITER) {
            int2 qw[ROWS];
            __half dw_h[ROWS];
#pragma unroll
            for (int i = 0; i < ROWS; ++i) {
                const Q80Block* b = wr[i] + kbx;
                qw[i] = load_int2_b2(b->qs, kqs);
                dw_h[i] = b->d;
            }
            float dw_f[ROWS];
#pragma unroll
            for (int i = 0; i < ROWS; ++i) dw_f[i] = static_cast<float>(dw_h[i]);
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xj = x + std::size_t(j) * x_stride + kbx;
                const int2 ux = load_int2_b2(xj->qs, kqs);
                const float dx = __low2float(xj->ds);
#pragma unroll
                for (int i = 0; i < ROWS; ++i) {
                    int sumi = DP4A(qw[i].x, ux.x, 0);
                    sumi = DP4A(qw[i].y, ux.y, sumi);
                    tmp[j][i] += dw_f[i] * dx * float(sumi);
                }
            }
        }
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    lds_barrier();
    if (threadIdx.y > 0) return;
    [[maybe_unused]] const float inv_cap = (Scatter && softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) {
                if constexpr (!Scatter) {
                    y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
                } else {
                    const float out_v = (softcap > 0.0f) ? (softcap * tanhf(tmp[j][i] * inv_cap)) : tmp[j][i];
                    y[std::size_t(j) * dst_stride + dst_off + row0 + i] = out_v;
                }
            }
        }
    }
}

template<bool SmallK, bool Stream = false, int NCOLS = 1, int ROWS_T = 0>
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_small_q80_kernel(const Q80Block* __restrict__ w,
                                        const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    small_q80_body<SmallK, Stream, NCOLS, false, ROWS_T>(w, x, y, n_in, n_out, int(blockIdx.x));
}

// Two Q8_0 matrices of the same shape against one activation in one launch: blocks [0, n_out) compute the first
// matrix, [n_out, 2 n_out) the second, each block exactly as native_small_q80_kernel's one-row layout, so every row
// is that kernel's bits.  One launch instead of two for the shared expert's gate and up pair.
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_small_q80_pair_kernel(const Q80Block* __restrict__ w0, const Q80Block* __restrict__ w1,
                                             const Q81Block* __restrict__ x, float* __restrict__ y0,
                                             float* __restrict__ y1, int n_in, int n_out) {
    const int bx = int(blockIdx.x);
    if (bx < n_out) small_q80_body<true, false, 1>(w0, x, y0, n_in, n_out, bx);
    else small_q80_body<true, false, 1>(w1, x, y1, n_in, n_out, bx - n_out);
}

template<bool SmallK, int NCOLS = 1>
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_small_q80_scatter_kernel(const Q80Block* __restrict__ w,
                                                const Q81Block* __restrict__ x,
                                                float* __restrict__ dst, int n_in, int n_out,
                                                float softcap, int dst_stride, int dst_off) {
    small_q80_body<SmallK, false, NCOLS, true>(w, x, dst, n_in, n_out, int(blockIdx.x), softcap, dst_stride, dst_off);
}

// A segmented launch: up to three row ranges of one matrix, each with its own input and output, the blocks of segment
// i after those of the segments before it. Each block runs as block (its index - the segment's first) of the segment's
// own launch, so every output is that launch's bits.
struct SegArgs {
    int end[3];               // a segment's last block + 1, cumulative
    int row0[3], n_out[3];    // its first row in the matrix and its rows
    const Q81Block* x[3];
    float* y[3];
};
struct SegPick {
    int bx, row0, n_out;
    const Q81Block* x;
    float* y;
};
__device__ __forceinline__ SegPick seg_pick(const SegArgs& a, int b) {
    const int i = b < a.end[0] ? 0 : b < a.end[1] ? 1 : 2;
    return {b - (i == 0 ? 0 : i == 1 ? a.end[0] : a.end[1]), i == 0 ? a.row0[0] : i == 1 ? a.row0[1] : a.row0[2],
            i == 0 ? a.n_out[0] : i == 1 ? a.n_out[1] : a.n_out[2], i == 0 ? a.x[0] : i == 1 ? a.x[1] : a.x[2],
            i == 0 ? a.y[0] : i == 1 ? a.y[1] : a.y[2]};
}

template<int NCOLS>
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_small_q80_seg_kernel(const Q80Block* __restrict__ w, SegArgs a, int n_in) {
    const SegPick p = seg_pick(a, int(blockIdx.x));
    constexpr bool kMultiRow = (NCOLS == 1);
    small_q80_body<kMultiRow, false, NCOLS>(w + std::size_t(p.row0) * (n_in / 32), p.x, p.y, n_in, p.n_out, p.bx);
}

// ============================ ncols = 2..8 (speculative verify, small batches) ============================
//
// One generic kernel for every format, parameterized by the format's iteration traits below, which are
// transcribed from the ncols = 1 kernels above (same thread-to-block mapping, same blocks per iteration, same
// small-K rule). Column j reads activation blocks x + j * (n_in / 32) and writes y + j * n_out. Each (column,
// row) value is accumulated over kbx in the same order, summed across warps in the same order and reduced with
// the same warp tree as the ncols = 1 kernel, so every column is BITWISE equal to a single-column call on that
// column (checked by mmvq_multi_parity). The ncols = 1 kernels are untouched.
constexpr int MAX_NCOLS = 8;

// Each format splits its dot product into `load` (everything that depends only on the weight block: codes,
// unpacked scales, block scale) and `apply` (the activation loads and the original *_impl expression). `load` runs
// once per (row, block) and `apply` once per column, so adding columns adds only activation work. `apply` calls
// the same impl functions, in the same order, with the same values as the ncols = 1 dot, which is what keeps
// every column bitwise equal to it.
struct Q5KTraits {
    using Block = Q5KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int vl[2], vh[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq5->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = reinterpret_cast<const int*>(bq5->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> r.bq8_offset;
        r.vh[1] = qh[4] >> r.bq8_offset;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq5->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq5->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        return q5_q8_dot_impl(r.vl, r.vh, u, pack_scale_min(r.aux), r.dm, d8);
    }
};
struct Q4KTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    // the raw weight words (two dwords) for a K-block lookahead: the only state a pipeline keeps in flight
    struct Prefetch { int v0, v1; };
    __device__ static Prefetch prefetch(const Block* __restrict__ bq4, int iqs) {
        const int bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        return Prefetch{ql[0], ql[4]};
    }
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        return finish(bq4, iqs, prefetch(bq4, iqs));
    }
    __device__ static W finish(const Block* __restrict__ bq4, int iqs, const Prefetch& pf) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        r.v[0] = pf.v0;
        r.v[1] = pf.v1;
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        return q4_q8_dot_impl(r.v, u, pack_scale_min(r.aux), r.dm, d8);
    }
};
// Q4_K with the column-independent weight decode hoisted into load(): the nibbles of both 32-element halves and
// the packed scale/min pair are the same for every activation column. The dots, the scale/min products and the
// fp32 accumulation run in q4_q8_dot_impl's exact order, so every column keeps the reference's bits.
struct Q4KPreTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v0i[2], v1i[2]; uint32_t scm; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        const int v0 = ql[0];
        const int v1 = ql[4];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            r.v0i[i] = (v0 >> (4 * i)) & 0x0f0f0f0f;
            r.v1i[i] = (v1 >> (4 * i)) & 0x0f0f0f0f;
        }
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        uint16_t aux[2];
        aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.scm = pack_scale_min(aux);
        r.dm = bq4->dm;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int dot1 = DP4A(r.v1i[i], u[2 * i + 1], DP4A(r.v0i[i], u[2 * i], 0));
            const int dot2 = DP4A(0x01010101, u[2 * i + 1], DP4A(0x01010101, u[2 * i], 0));
            sumf_d += d8[i] * (dot1 * (int) packed_byte(r.scm, i));
            sumf_m += d8[i] * (dot2 * (int) packed_byte(r.scm, 2 + i));
        }
        const float2 dm4f = __half22float2(r.dm);
        return dm4f.x * sumf_d - dm4f.y * sumf_m;
    }
};
// Q4_K's multi-column path with the min correction's activation sum taken from the precomputed group sums
// (native_quantize_q8_1_with_group_sums): dot1 (weight x activation) is the reference's two DP4A calls, dot2 is read
// as a column sum. The integer values and the fp32 accumulation order are the reference's, so the bits are equal.
struct Q4KSumTraits {
    using Block = Q4KBlock;
    static constexpr int DIV = QK, T = QI / VDR, KBY = QK / Q8K, BPI = VDR * WARPS * WARP / QI;
    __device__ static int kqs(int tid) { return VDR * (tid % (QI / VDR)); }
    struct W { int v[2]; uint16_t aux[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        W r;
        r.bq8_offset = 2 * ((iqs / 2) / 4);
        const int* ql = reinterpret_cast<const int*>(bq4->qs + 16 * r.bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = ql[0];
        r.v[1] = ql[4];
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(bq4->scales);
        const int j = r.bq8_offset / 2;
        const int jm = j & 1;
        const uint32_t s0 = scales[jm];
        const uint32_t s2 = scales[jm + 2];
        const uint32_t s4 = scales[jm + 4];
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
        r.dm = bq4->dm;
        return r;
    }
    // col_sums: the sums of this activation column at the two Q8 blocks of the current k-block
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, const int16_t* __restrict__ col_sums,
                                  int iqs) {
        int u[4];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bq8i = bq8 + r.bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = reinterpret_cast<const int*>(bq8i->qs) + ((iqs / 2) % 4);
            u[2 * i] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint32_t scm = pack_scale_min(r.aux);
        const int jg = (iqs / 2) % 4;
        const int dot2[2] = {(int) col_sums[(std::size_t(r.bq8_offset) + 0) * 4 + jg],
                             (int) col_sums[(std::size_t(r.bq8_offset) + 1) * 4 + jg]};
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int v0i = (r.v[0] >> (4 * i)) & 0x0f0f0f0f;
            const int v1i = (r.v[1] >> (4 * i)) & 0x0f0f0f0f;
            const int dot1 = DP4A(v1i, u[2 * i + 1], DP4A(v0i, u[2 * i], 0));
            sumf_d += d8[i] * (dot1 * (int) packed_byte(scm, i));
            sumf_m += d8[i] * (dot2[i] * (int) packed_byte(scm, 2 + i));
        }
        const float2 dm4f = __half22float2(r.dm);
        return dm4f.x * sumf_d - dm4f.y * sumf_m;
    }
};
struct Q20Traits {
    using Block = Q20Block;
    static constexpr int DIV = 64, T = 2, KBY = 2, BPI = WARPS * WARP / 2;
    __device__ static int kqs(int tid) { return tid % 2; }
    struct W { int qx[4], qy[4]; float d2; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.d2 = w->d;
        const int16_t* qs = reinterpret_cast<const int16_t*>(w->qs) + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = hip_byte_perm(0x020100ff, 0x020100ff, q >> 0);
            const int qo = hip_byte_perm(0x020100ff, 0x020100ff, q >> 2);
            r.qx[j] = hip_byte_perm(qe, qo, 0x5140);
            r.qy[j] = hip_byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const Q81Block* chunk = x + iqs;
        const int* q8 = reinterpret_cast<const int*>(chunk->qs);
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = DP4A(q8[j * 2], r.qx[j], sumi);
            sumi = DP4A(q8[j * 2 + 1], r.qy[j], sumi);
        }
        const float d8 = __low2float(chunk->ds);
        return r.d2 * d8 * sumi;
    }
};
struct Q3KTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W { int vl, vh; float d; const uint8_t* scales; int scale_offset, bq8_offset; };
    // the raw weight words (qs and hmask dwords) for a K-block lookahead
    struct Prefetch { int ql, hm; };
    __device__ static Prefetch prefetch(const Block* __restrict__ w, int iqs) {
        return Prefetch{load_int_b2(w->qs, iqs), load_int_b2(w->hmask, iqs % 8)};
    }
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        return finish(w, iqs, prefetch(w, iqs));
    }
    __device__ static W finish(const Block* __restrict__ w, int iqs, const Prefetch& pf) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        r.scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        r.vl = pf.ql;
        r.vh = ~pf.hm >> r.bq8_offset;
        r.scales = w->scales;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        return q3_q8_dot_impl(r.vl, r.vh, u, r.scales, r.scale_offset, r.d, d8);
    }
};
// Q3_K with the column-independent weight decode hoisted into load(): the four signed weight words and the four
// signed sub-block scales depend only on the weight block and iqs. apply keeps q3_q8_dot_impl's DP4A and fp32 order.
struct Q3KPreTraits {
    using Block = Q3KBlock;
    static constexpr int DIV = 256, T = 16, KBY = 8, BPI = WARPS * WARP / 16;
    __device__ static int kqs(int tid) { return tid % 16; }
    struct W { int vi[4]; int sc[4]; float d; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 8);
        const int scale_offset = iqs - iqs % 8 + (iqs % 8) / 4;
        r.d = w->d;
        const int vl = load_int_b2(w->qs, iqs);
        const int vh = ~load_int_b2(w->hmask, iqs % 8) >> r.bq8_offset;
        const uint8_t* scales = w->scales;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int isc = scale_offset + 2 * i;
            const int isc_low = isc % 8;
            const int sc_shift_low = 4 * (isc / 8);
            const int sc_low = (scales[isc_low] >> sc_shift_low) & 0xf;
            const int isc_high = isc % 4;
            const int sc_shift_high = 2 * (isc / 4);
            const int sc_high = ((scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
            r.sc[i] = (sc_low | sc_high) - 32;
            const int vil = (vl >> (2 * i)) & 0x03030303;
            const int vih = ((vh >> i) << 2) & 0x04040404;
            r.vi[i] = sub_s8x4_sat(vil, vih);
        }
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[4];
        float d8[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + i].ds);
        }
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i)
            sumf += d8[i] * (DP4A(r.vi[i], u[i], 0) * r.sc[i]);
        return r.d * sumf;
    }
};
struct Q6KTraits {
    using Block = Q6KBlock;
    static constexpr int DIV = 256, T = 32, KBY = 8, BPI = WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return tid % 32; }
    struct W { int vl, vh; float d; const int8_t* scales; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        r.vl = load_int_b2(w->ql, iqs);
        r.vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.scales = w->scales + scale_offset;
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int u[2];
        float d8[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            u[i] = reinterpret_cast<const int*>(x[r.bq8_offset + 2 * i].qs)[iqs % 8];
            d8[i] = __low2float(x[r.bq8_offset + 2 * i].ds);
        }
        return q6_q8_dot_impl(r.vl, r.vh, u, r.scales, r.d, d8);
    }
};
struct IQ4XSTraits {
    using Block = IQ4XSBlock;
    static constexpr int DIV = 256, T = 8, KBY = 8, BPI = 4 * WARPS * WARP / 32;
    __device__ static int kqs(int tid) { return 4 * (tid % 8); }
    struct W { int2 v[4]; int ls; float dw; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(reinterpret_cast<const int*>(w->qs)[iqs + j]);
        r.ls = ((w->scales_l[iqs / 8] >> (iqs & 0x04)) & 0x0f) | (((w->scales_h >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(w->d);
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u0 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j];
            const int u1 = reinterpret_cast<const int*>(x[iqs / 4].qs)[j + 4];
            sumi = DP4A(r.v[j].x, u0, sumi);
            sumi = DP4A(r.v[j].y, u1, sumi);
        }
        sumi *= r.ls - 32;
        const float d = r.dw * __low2float(x[iqs / 4].ds);
        return d * sumi;
    }
};
// The four 32-element formats: `load` keeps the block pointer (their decode is a few integer ops) and `apply` is
// the unchanged small_q8_dot. Their per-column cost is small; the win above is for the K and IQ formats.
template<typename Weight, int Qi>
struct SmallTraits {
    using Block = Weight;
    static constexpr int DIV = 32, T = Qi / 2, KBY = 1, BPI = 2 * WARPS * WARP / Qi;
    __device__ static int kqs(int tid) { return 2 * (tid % (Qi / 2)); }
    struct W { const Weight* w; };
    __device__ static W load(const Block* __restrict__ w, int) { return W{w}; }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int k) { return small_q8_dot(r.w, x, k); }
};

template<>
struct SmallTraits<Q80Block, 8> {
    using Block = Q80Block;
    static constexpr int DIV = 32, T = 4, KBY = 1, BPI = 2 * WARPS * WARP / 8;
    __device__ static int kqs(int tid) { return 2 * (tid % 4); }
    struct W { int v0, v1; float d; };
    __device__ static W load(const Block* __restrict__ w, int kqs) {
        const int2 q = load_int2_b2(w->qs, kqs);
        return W{q.x, q.y, static_cast<float>(w->d)};
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int kqs) {
        const int2 u = load_int2_b2(x->qs, kqs);
        int sumi = DP4A(r.v0, u.x, 0);
        sumi = DP4A(r.v1, u.y, sumi);
        return r.d * __low2float(x->ds) * float(sumi);
    }
};

// NW warps per block and ROWS rows per block. The EXACT layout (NW = 4, ROWS = 1, or 4 for small K) is the
// ncols = 1 layout and keeps every column bitwise equal to a single-column call. The UPSTREAM layout is
// llama.cpp's generic multi-column table (ncols 2-4: 4 warps; 5-8: 2 warps; always 2 rows per block): faster,
// equal to ncols = 1 only to float rounding (the cross-warp reduction groups partial sums differently).
bool g_multi_exact = true;   // the upstream layout is not the default
// Q3_K / Q4_K weight predecode in the multi-column path (Q3KPreTraits / Q4KPreTraits), switchable per type.
// BASALT_MMVQ_PREDECODE_Q3K / _Q4K (read once, the setter overrides) for an A/B without a rebuild.
bool g_predecode_q3k = false, g_predecode_q4k = false;
// Q3_K / Q4_K one-block-lookahead K pipeline in the multi-column path (MMVQ_KPIPE), per type; env
// BASALT_MMVQ_KPIPE_Q3K / _Q4K read once, the setter overrides. Independent of the predecode switches.
bool g_kpipe_q3k = false, g_kpipe_q4k = false;

template<typename F, int NCOLS, int NW, int ROWS>
__device__ __forceinline__ void mmvq_multi_body(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                float* __restrict__ y, int n_in, int n_out, int bx) {
    constexpr int BPI = F::BPI * NW / WARPS;           // blocks per iteration scale with the warp count
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bx;
    const int blocks_per_row = n_in / F::DIV;
    pdl_wait();
    const int x_stride = n_in / Q8K;                   // Q8_1 blocks per activation column
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const typename F::W wv = F::load(w + block, kqs);      // once per (row, block)
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)                         // then per column
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template<typename F, int NCOLS, int NW, int ROWS>
__launch_bounds__(NW * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_mmvq_multi_kernel(const typename F::Block* __restrict__ w,
                                         const Q81Block* __restrict__ x,
                                         float* __restrict__ y, int n_in, int n_out) {
    mmvq_multi_body<F, NCOLS, NW, ROWS>(w, x, y, n_in, n_out, int(blockIdx.x));
}

// One K-block lookahead (MMVQ_KPIPE): the weight block of the thread's NEXT k-block is loaded before the current
// block is multiplied, so its global-load latency overlaps the current block's DP4A / fp32 work. The k-block order
// per thread is still strictly ascending and every column's fp32 accumulation order is the reference's, so the
// output bits are unchanged. One row a block (the ncols > 1 layout for the real shapes).
template<typename F, int NCOLS, int NW>
__device__ __forceinline__ void mmvq_multi_body_pipe(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                     float* __restrict__ y, int n_in, int n_out, int bx) {
    constexpr int BPI = F::BPI * NW / WARPS;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = bx;
    const int blocks_per_row = n_in / F::DIV;
    pdl_wait();
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    float tmp[NCOLS] = {};
    int kbx = tid / F::T;
    if (row0 < n_out) {
        const typename F::Block* row_w = w + std::size_t(row0) * blocks_per_row;
        if (kbx < blocks_per_row) {
            // only the next block's raw weight words stay in flight (two dwords), so the lookahead does not
            // raise the register pressure of the current block's multiply
            typename F::Prefetch pf = F::prefetch(row_w + kbx, kqs);
            for (;;) {
                const int kbx_next = kbx + BPI;
                const bool more = kbx_next < blocks_per_row;
                typename F::Prefetch pf_next;
                if (more) pf_next = F::prefetch(row_w + kbx_next, kqs);
                const int kby = kbx * F::KBY;
                const typename F::W cur = F::finish(row_w + kbx, kqs, pf);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)
                    tmp[j] += F::apply(cur, x + std::size_t(j) * x_stride + kby, kqs);
                if (!more) break;
                pf = pf_next;
                kbx = kbx_next;
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][1][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) partial[threadIdx.y - 1][j][0][threadIdx.x] = tmp[j];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int l = 0; l < NW - 1; ++l) tmp[j] += partial[l][j][0][threadIdx.x];
        tmp[j] = warp_sum(tmp[j]);
        if (threadIdx.x == 0 && row0 < n_out) y[std::size_t(j) * n_out + row0] = tmp[j];
    }
}

template<typename F, int NCOLS, int NW>
__launch_bounds__(NW * WARP, 4)
__global__ void native_mmvq_multi_pipe_kernel(const typename F::Block* __restrict__ w,
                                              const Q81Block* __restrict__ x,
                                              float* __restrict__ y, int n_in, int n_out) {
    mmvq_multi_body_pipe<F, NCOLS, NW>(w, x, y, n_in, n_out, int(blockIdx.x));
}

// Q4_K multi-column with the activation group sums: mmvq_multi_body's loop and reduction, with Q4KSumTraits::apply
// reading the min correction's dot from the sums buffer instead of computing it per row.
template<int NCOLS, int NW, int ROWS>
__device__ __forceinline__ void mmvq_multi_body_q4sum(const Q4KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                                      const int16_t* __restrict__ sums, float* __restrict__ y, int n_in,
                                                      int n_out, int bx) {
    using F = Q4KSumTraits;
    constexpr int BPI = F::BPI * NW / WARPS;
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bx;
    const int blocks_per_row = n_in / F::DIV;
    pdl_wait();
    const int x_stride = n_in / Q8K;
    float tmp[NCOLS][ROWS] = {};
    for (int kbx = tid / F::T; kbx < blocks_per_row; kbx += BPI) {
        const int kby = kbx * F::KBY;
        const int kqs = F::kqs(tid);
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
            if (row0 + i < n_out) {
                const std::size_t block = std::size_t(row0 + i) * blocks_per_row + kbx;
                const Q4KSumTraits::W wv = F::load(w + block, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j)
                    tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby,
                                          sums + (std::size_t(j) * x_stride + kby) * 4, kqs);
            }
        }
    }
    __shared__ float partial[NW - 1 > 0 ? NW - 1 : 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < NW - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
}

template<int NCOLS, int NW, int ROWS>
__launch_bounds__(NW * WARP, (ROWS <= 2 ? 4 : 1))
__global__ void native_q4_k_mmvq_sum_kernel(const Q4KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                            const int16_t* __restrict__ sums, float* __restrict__ y, int n_in,
                                            int n_out) {
    mmvq_multi_body_q4sum<NCOLS, NW, ROWS>(w, x, sums, y, n_in, n_out, int(blockIdx.x));
}

template<typename F, int NCOLS>
__launch_bounds__(WARPS * WARP, 4)   // native_mmvq_multi_kernel's bound at one row a block
__global__ void native_mmvq_multi_seg_kernel(const typename F::Block* __restrict__ w, SegArgs a, int n_in) {
    const SegPick p = seg_pick(a, int(blockIdx.x));
    mmvq_multi_body<F, NCOLS, WARPS, 1>(w + std::size_t(p.row0) * (n_in / F::DIV), p.x, p.y, n_in, p.n_out, p.bx);
}

// ---------------------------------------------------------------- Q6_K columns on short rows (exact layout)
// With few blocks per row the exact layout's one-row block does little work per launch slot and its threads reload the
// columns' q8_1 words for every row.  Here a block stages the columns once, per lane as {u0, u1, d8_0, d8_1} (the words
// and scales Q6KTraits::apply reads), and each warp walks whole rows.  Lane L adds the blocks kbx = w + 4 i of each
// reference warp w at iqs L in ascending kbx (that warp's sum), then the four sums in warp order (the partial[] fold),
// then warp_sum: the exact layout's order, so every column is bitwise a single-column call's.
constexpr int kStagedWarps = 8;
constexpr int kStagedMaxBlocks = 8;   // blocks of 256 per row that take it
constexpr int kStagedRowsPerSm = 16;  // and the fewest rows per SM
constexpr int kStagedRowsPerWarp = 2;

// A lane's words of one Q6_K block (Q6KTraits::load's, scales read too), so a warp's rows can be read before their dots.
struct Q6Words {
    int vl, vh, sc[2];
    float d;
};
__device__ __forceinline__ Q6Words q6_words(const Q6KBlock* __restrict__ b, int lane) {
    const Q6KTraits::W r = Q6KTraits::load(b, lane);
    return {r.vl, r.vh, {r.scales[0], r.scales[4]}, r.d};
}

// Stage: block `block` of `n_blocks` stages the columns in `xs` and its warps take rows block * kStagedWarps + warp,
// then n_blocks * kStagedWarps further on, kStagedRowsPerWarp of them at a time: all their NB blocks' words are read
// before the first dot, and each row's sums are the ones above in the same order.
template<int NCOLS, int NB>
__device__ __forceinline__ void q6_k_staged_rows(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                                 float* __restrict__ y, int n_out, float4* xs, int block,
                                                 int n_blocks) {
    const int lane = int(threadIdx.x), warp = int(threadIdx.y);
    const int x_stride = NB * 256 / Q8K;
    for (int i = warp * WARP + lane; i < NB * NCOLS * WARP; i += kStagedWarps * WARP) {
        const int L = i % WARP, j = (i / WARP) % NCOLS, kbx = i / (WARP * NCOLS);
        const Q81Block* xb = x + std::size_t(j) * x_stride + kbx * 8 + 4 * (L / 16) + (L % 16) / 8;
        xs[i] = make_float4(__int_as_float(reinterpret_cast<const int*>(xb[0].qs)[L % 8]),
                            __int_as_float(reinterpret_cast<const int*>(xb[2].qs)[L % 8]), __low2float(xb[0].ds),
                            __low2float(xb[2].ds));
    }
    __syncthreads();
    const int step = n_blocks * kStagedWarps;
    for (int row0 = block * kStagedWarps + warp; row0 < n_out; row0 += kStagedRowsPerWarp * step) {
        Q6Words wv[kStagedRowsPerWarp][NB];
#pragma unroll
        for (int r = 0; r < kStagedRowsPerWarp; ++r) {
            const Q6KBlock* wr = w + std::size_t(min(row0 + r * step, n_out - 1)) * NB;
#pragma unroll
            for (int kbx = 0; kbx < NB; ++kbx) wv[r][kbx] = q6_words(wr + kbx, lane);
        }
#pragma unroll
        for (int r = 0; r < kStagedRowsPerWarp; ++r) {
            const int row = row0 + r * step;
            if (row >= n_out) break;
            float acc[NCOLS][4];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j)
#pragma unroll
                for (int v = 0; v < 4; ++v) acc[j][v] = 0.0f;
#pragma unroll
            for (int kbx = 0; kbx < NB; ++kbx) {
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const float4 xv = xs[(kbx * NCOLS + j) * WARP + lane];
                    const int u[2] = {__float_as_int(xv.x), __float_as_int(xv.y)};
                    const float d8[2] = {xv.z, xv.w};
                    acc[j][kbx % 4] += q6_q8_dot_sc(wv[r][kbx].vl, wv[r][kbx].vh, u, wv[r][kbx].sc, wv[r][kbx].d, d8);
                }
            }
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                float t = acc[j][0];
#pragma unroll
                for (int v = 1; v < 4; ++v) t += acc[j][v];
                t = warp_sum(t);
                if (lane == 0) y[std::size_t(j) * n_out + row] = t;
            }
        }
    }
}

template<int NCOLS, int NB>
__launch_bounds__(kStagedWarps * WARP)
__global__ void native_q6_k_staged_kernel(const Q6KBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                          float* __restrict__ y, int n_out) {
    __shared__ float4 xs[NB * NCOLS * WARP];
    pdl_wait();
    q6_k_staged_rows<NCOLS, NB>(w, x, y, n_out, xs, int(blockIdx.x), int(gridDim.x));
}

// Return the current GFX900 device's compute-unit count, caching the checked HIP query.
int device_sms() {
    static std::atomic<int> known[64]{};
    int dev = -1;
    hipError_t status = hipGetDevice(&dev);
    if (status != hipSuccess) {
        throw std::runtime_error(std::string("hipGetDevice: ") + hipGetErrorString(status));
    }
    if (dev < 0 || dev >= 64) {
        throw std::runtime_error("GFX900 device index exceeds the supported device cache");
    }

    int sms = known[dev].load(std::memory_order_relaxed);
    if (sms == 0) {
        int queried = 0;
        status = hipDeviceGetAttribute(&queried, hipDeviceAttributeMultiprocessorCount, dev);
        if (status != hipSuccess) {
            throw std::runtime_error(std::string("hipDeviceGetAttribute(MultiprocessorCount): ") +
                                     hipGetErrorString(status));
        }
        if (queried <= 0) {
            throw std::runtime_error("GFX900 device reported an invalid compute-unit count");
        }

        int expected = 0;
        if (!known[dev].compare_exchange_strong(expected, queried, std::memory_order_relaxed)) {
            queried = expected;
        }
        sms = queried;
    }
    return sms;
}

// Rows shorter than kStagedMaxBlocks blocks, at least kStagedRowsPerSm per SM. Each warp takes kStagedRowsPerWarp rows:
// the staging is shared by enough rows, and the blocks still end often enough for the kernels of the head's other
// branches (a cluster launch needs several free slots at once) to start beside it.
template<int NCOLS>
bool launch_q6_k_staged(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, hipStream_t s) {
    const int sms = device_sms();
    if (n_in / 256 >= kStagedMaxBlocks || sms == 0 || n_out < kStagedRowsPerSm * sms) return false;
    constexpr int kRowsPerBlock = kStagedWarps * kStagedRowsPerWarp;
    const dim3 grid(unsigned((n_out + kRowsPerBlock - 1) / kRowsPerBlock)), threads(WARP, kStagedWarps);
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    switch (n_in / 256) {
    case 1: launch_pdl(native_q6_k_staged_kernel<NCOLS, 1>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 2: launch_pdl(native_q6_k_staged_kernel<NCOLS, 2>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 3: launch_pdl(native_q6_k_staged_kernel<NCOLS, 3>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 4: launch_pdl(native_q6_k_staged_kernel<NCOLS, 4>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 5: launch_pdl(native_q6_k_staged_kernel<NCOLS, 5>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 6: launch_pdl(native_q6_k_staged_kernel<NCOLS, 6>, grid, threads, 0, s, w, x, y, n_out); return true;
    case 7: launch_pdl(native_q6_k_staged_kernel<NCOLS, 7>, grid, threads, 0, s, w, x, y, n_out); return true;
    default: return false;
    }
}

template<typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, hipStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + 1) / 2);
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, NW, 2>, dim3(blocks), dim3(WARP, NW), 0, s, w, x, y, n_in, n_out);
        return;
    }
    if constexpr (std::is_same_v<F, Q6KTraits>) {
        if (launch_q6_k_staged<NCOLS>(weights, x_q8_1, y, n_in, n_out, s)) return;
    }
    const dim3 threads(WARP, WARPS);
    // Q8_0 at 2-3 columns in the one-row layout: the weights loaded before the wait, as at one column (4+ columns
    // measured slower: the preloaded words cost occupancy where the activation loads bind)
    if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>> && NCOLS <= 3) {
        if (n_in / F::DIV >= F::BPI) {
            launch_pdl(native_small_q80_kernel<false, false, NCOLS>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in,
                       n_out);
            return;
        }
    }
    if (n_in / F::DIV < F::BPI) {
        constexpr int ROWS = 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + ROWS - 1) / ROWS);
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS>, dim3(blocks), threads, 0, s, w, x, y, n_in, n_out);
    } else {
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in,
                   n_out);
    }
}

template<typename F>
void launch_multi_f(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                    void* stream) {
    const auto s = static_cast<hipStream_t>(stream);
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= 8");
    }
}

bool predecode_q3k() {
    static const bool env = [] {
        const char* e = std::getenv("BASALT_MMVQ_PREDECODE_Q3K");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return g_predecode_q3k || env;
}
bool kpipe_q3k() {
    static const bool env = [] {
        const char* e = std::getenv("BASALT_MMVQ_KPIPE_Q3K");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return g_kpipe_q3k || env;
}
bool kpipe_q4k() {
    static const bool env = [] {
        const char* e = std::getenv("BASALT_MMVQ_KPIPE_Q4K");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return g_kpipe_q4k || env;
}
bool predecode_q4k() {
    static const bool env = [] {
        const char* e = std::getenv("BASALT_MMVQ_PREDECODE_Q4K");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    return g_predecode_q4k || env;
}

// The K pipeline at one row a block (the exact layout's geometry for the real shapes): the lookahead needs the
// ascending k-block loop of a full row, i.e. n_in / DIV >= BPI.
template<typename F, int NCOLS>
bool launch_multi_pipe(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, hipStream_t s) {
    if (n_in / F::DIV < F::BPI) return false;
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const dim3 threads(WARP, WARPS);
    launch_pdl(native_mmvq_multi_pipe_kernel<F, NCOLS, WARPS>, dim3(unsigned(n_out)), threads, 0, s, w, x, y, n_in,
               n_out);
    return true;
}

template<typename F>
bool launch_multi_pipe_cols(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                            void* stream) {
    const auto s = static_cast<hipStream_t>(stream);
    switch (ncols) {
        case 2: return launch_multi_pipe<F, 2>(weights, x_q8_1, y, n_in, n_out, s);
        case 3: return launch_multi_pipe<F, 3>(weights, x_q8_1, y, n_in, n_out, s);
        case 4: return launch_multi_pipe<F, 4>(weights, x_q8_1, y, n_in, n_out, s);
        case 5: return launch_multi_pipe<F, 5>(weights, x_q8_1, y, n_in, n_out, s);
        case 6: return launch_multi_pipe<F, 6>(weights, x_q8_1, y, n_in, n_out, s);
        case 7: return launch_multi_pipe<F, 7>(weights, x_q8_1, y, n_in, n_out, s);
        case 8: return launch_multi_pipe<F, 8>(weights, x_q8_1, y, n_in, n_out, s);
        default: return false;
    }
}

template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    if constexpr (std::is_same_v<F, Q3KTraits>) {
        if (kpipe_q3k() && g_multi_exact &&
            launch_multi_pipe_cols<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream))
            return;
    }
    if constexpr (std::is_same_v<F, Q4KTraits>) {
        if (kpipe_q4k() && g_multi_exact &&
            launch_multi_pipe_cols<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream))
            return;
    }
    if constexpr (std::is_same_v<F, Q3KTraits>) {
        if (predecode_q3k()) return launch_multi_f<Q3KPreTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
    }
    if constexpr (std::is_same_v<F, Q4KTraits>) {
        if (predecode_q4k()) return launch_multi_f<Q4KPreTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
    }
    launch_multi_f<F>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_mmvq_segments(const void* weights, const Q80Segments& seg, int n_in, int ncols, void* stream) {
    if (seg.n < 1 || seg.n > 3) throw std::invalid_argument("native_q8_0_mmvq_segments takes 1 to 3 segments");
    validate_shape(n_in, ncols, 32);
    validate_pointer(weights);
    validate_stream(stream);
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto s = static_cast<hipStream_t>(stream);
    const std::size_t row_bytes = std::size_t(n_in / 32) * sizeof(Q80Block);
    const auto separate = [&] {
        for (int i = 0; i < seg.n; ++i)
            native_q8_0_mmvq(static_cast<const uint8_t*>(weights) + seg.row0[i] * row_bytes, seg.x[i], seg.y[i], n_in,
                             seg.n_out[i], ncols, stream);
    };
    constexpr int BPI = 2 * WARPS * WARP / 8;
    for (int i = 0; i < seg.n; ++i) {
        validate_pointer(seg.x[i]);
        validate_pointer(seg.y[i]);
        if (seg.n_out[i] <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    }
    if (n_in / 32 < BPI || (ncols > 1 && !g_multi_exact)) return separate();

    const int rows_a_block = ncols == 1 ? WARPS : 1;
    SegArgs a{};
    int end = 0;
    for (int i = 0; i < 3; ++i) {
        const int k = i < seg.n ? i : seg.n - 1;
        if (i < seg.n) end += (seg.n_out[i] + rows_a_block - 1) / rows_a_block;
        a.end[i] = end;
        a.row0[i] = seg.row0[k];
        a.n_out[i] = seg.n_out[k];
        a.x[i] = static_cast<const Q81Block*>(seg.x[k]);
        a.y[i] = seg.y[k];
    }
    const dim3 grid{unsigned(end)}, threads(WARP, WARPS);
    using F = SmallTraits<Q80Block, 8>;
    switch (ncols) {
    case 1: launch_pdl(native_small_q80_seg_kernel<1>, grid, threads, 0, s, w, a, n_in); break;
    case 2: launch_pdl(native_small_q80_seg_kernel<2>, grid, threads, 0, s, w, a, n_in); break;
    case 3: launch_pdl(native_small_q80_seg_kernel<3>, grid, threads, 0, s, w, a, n_in); break;
    case 4: launch_pdl(native_mmvq_multi_seg_kernel<F, 4>, grid, threads, 0, s, w, a, n_in); break;
    case 5: launch_pdl(native_mmvq_multi_seg_kernel<F, 5>, grid, threads, 0, s, w, a, n_in); break;
    case 6: launch_pdl(native_mmvq_multi_seg_kernel<F, 6>, grid, threads, 0, s, w, a, n_in); break;
    case 7: launch_pdl(native_mmvq_multi_seg_kernel<F, 7>, grid, threads, 0, s, w, a, n_in); break;
    default: launch_pdl(native_mmvq_multi_seg_kernel<F, 8>, grid, threads, 0, s, w, a, n_in); break;
    }
    launch_check();
}

// ============================ Q8_0 in planes (aligned codes [rows][n_in], fp16 scales [rows][n_in/32]) ============================

namespace {

struct Q8Planes {
    const int8_t* codes;
    const half* scales;
};

__host__ __device__ __forceinline__ Q8Planes q8p_offset(Q8Planes p, int row0, int n_in) {
    return {p.codes + std::size_t(row0) * n_in, p.scales + std::size_t(row0) * (n_in / 32)};
}

// 1 warp per row, 4 rows per CTA, 16-byte coalesced int4 (LDG.128) weight loads, zero shared memory & zero __syncthreads.
// Two lanes cover each 32-value block (lane&1 picks bytes 0..15 or 16..31), so one warp sweeps 16 blocks (512 bytes) per step.
template<int NCOLS, int NPRE>
__device__ __forceinline__ void q8p_w1_body(Q8Planes w, const Q81Block* __restrict__ x, float* __restrict__ y,
                                            int n_in, int n_out, int bx, float softcap = 0.0f) {
    const int row = bx * WARPS + int(threadIdx.y);
    if (row >= n_out) {
        pdl_launch_dependents();
        pdl_wait();
        return;
    }
    const int lane = int(threadIdx.x);
    const int nb = n_in / 32;
    const int b0 = lane >> 1;
    const int h = lane & 1;   // 0: bytes 0..15, 1: bytes 16..31
    const int8_t* wc = w.codes + std::size_t(row) * n_in;
    const half* ws = w.scales + std::size_t(row) * nb;
    float tmp[NCOLS] = {};
    if constexpr (NPRE > 0) {
        int4 q[NPRE];
        float d[NPRE];
#pragma unroll
        for (int p = 0; p < NPRE; ++p) {
            const int kbx = b0 + p * 16;
            if (kbx < nb) {
                q[p] = __ldg(reinterpret_cast<const int4*>(wc + kbx * 32 + h * 16));
                d[p] = __half2float(__ldg(ws + kbx));
            }
        }
        pdl_launch_dependents();
        pdl_wait();
#pragma unroll
        for (int p = 0; p < NPRE; ++p) {
            const int kbx = b0 + p * 16;
            if (kbx < nb) {
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
                    const Q81Block* xj = x + std::size_t(j) * nb + kbx;
                    const int* u = reinterpret_cast<const int*>(xj->qs) + h * 4;
                    int sumi = DP4A(q[p].x, u[0], 0);
                    sumi = DP4A(q[p].y, u[1], sumi);
                    sumi = DP4A(q[p].z, u[2], sumi);
                    sumi = DP4A(q[p].w, u[3], sumi);
                    tmp[j] = fmaf(__fmul_rn(d[p], __low2float(xj->ds)), float(sumi), tmp[j]);
                }
            }
        }
    } else {
        pdl_launch_dependents();
        pdl_wait();
    }
    for (int kbx = b0 + NPRE * 16; kbx < nb; kbx += 16) {
        const int4 q = __ldg(reinterpret_cast<const int4*>(wc + kbx * 32 + h * 16));
        const float d = __half2float(__ldg(ws + kbx));
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) {
            const Q81Block* xj = x + std::size_t(j) * nb + kbx;
            const int* u = reinterpret_cast<const int*>(xj->qs) + h * 4;
            int sumi = DP4A(q.x, u[0], 0);
            sumi = DP4A(q.y, u[1], sumi);
            sumi = DP4A(q.z, u[2], sumi);
            sumi = DP4A(q.w, u[3], sumi);
            tmp[j] = fmaf(__fmul_rn(d, __low2float(xj->ds)), float(sumi), tmp[j]);
        }
    }
    const float inv_cap = softcap > 0.0f ? 1.0f / softcap : 0.0f;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
        float val = warp_sum(tmp[j]);
        if (lane == 0) y[std::size_t(j) * n_out + row] = softcap > 0.0f ? softcap * tanhf(val * inv_cap) : val;
    }
}

template<int NCOLS, int NPRE>
__launch_bounds__(WARPS * WARP)
__global__ void native_q8p_w1_kernel(Q8Planes w, const Q81Block* __restrict__ x, float* __restrict__ y, int n_in, int n_out, float softcap) {
    q8p_w1_body<NCOLS, NPRE>(w, x, y, n_in, n_out, int(blockIdx.x), softcap);
}

template<int NCOLS, int NPRE>
__launch_bounds__(WARPS * WARP)
__global__ void native_q8p_w1_seg_kernel(Q8Planes w, SegArgs a, int n_in) {
    const SegPick p = seg_pick(a, int(blockIdx.x));
    q8p_w1_body<NCOLS, NPRE>(q8p_offset(w, p.row0, n_in), p.x, p.y, n_in, p.n_out, p.bx);
}

void launch_q8p(Q8Planes w, const Q81Block* x, float* y, int n_in, int n_out, int ncols, hipStream_t s, float softcap = 0.0f) {
    if (ncols > 8) {
        for (int c0 = 0; c0 < ncols; c0 += 8)
            launch_q8p(w, x + std::size_t(c0) * (n_in / 32), y + std::size_t(c0) * n_out, n_in, n_out, std::min(8, ncols - c0), s, softcap);
        return;
    }
    const dim3 threads(WARP, WARPS);
    const dim3 grid{unsigned((n_out + WARPS - 1) / WARPS)};
    switch (ncols) {
    case 1: launch_pdl(native_q8p_w1_kernel<1, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, softcap); break;
    case 2: launch_pdl(native_q8p_w1_kernel<2, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, softcap); break;
    case 3: launch_pdl(native_q8p_w1_kernel<3, 2>, grid, threads, 0, s, w, x, y, n_in, n_out, softcap); break;
    case 4: launch_pdl(native_q8p_w1_kernel<4, 1>, grid, threads, 0, s, w, x, y, n_in, n_out, softcap); break;
    case 5: launch_pdl(native_q8p_w1_kernel<5, 1>, grid, threads, 0, s, w, x, y, n_in, n_out, softcap); break;
    case 6: launch_pdl(native_q8p_w1_kernel<6, 1>, grid, threads, 0, s, w, x, y, n_in, n_out, softcap); break;
    case 7: launch_pdl(native_q8p_w1_kernel<7, 1>, grid, threads, 0, s, w, x, y, n_in, n_out, softcap); break;
    default: launch_pdl(native_q8p_w1_kernel<8, 0>, grid, threads, 0, s, w, x, y, n_in, n_out, softcap); break;
    }
}

}  // namespace

}  // namespace

void native_q8_planes_mmvq(const void* planes, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                           void* stream, float softcap) {
    validate_planes_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(planes);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* codes = static_cast<const int8_t*>(planes);
    const auto* scales = reinterpret_cast<const half*>(codes + std::size_t(n_out) * n_in);
    launch_q8p({codes, scales}, static_cast<const Q81Block*>(x_q8_1), y, n_in, n_out, ncols,
               static_cast<hipStream_t>(stream), softcap);
    launch_check();
}

void native_q8_planes_mmvq_segments(const void* planes, int total_rows, const Q80Segments& seg, int n_in, int ncols,
                                    void* stream) {
    if (seg.n < 1 || seg.n > 3) throw std::invalid_argument("native_q8_planes_mmvq_segments takes 1 to 3 segments");
    validate_planes_shape(n_in, ncols, 32);
    validate_pointer(planes);
    validate_stream(stream);
    const auto* codes = static_cast<const int8_t*>(planes);
    const auto* scales = reinterpret_cast<const half*>(codes + std::size_t(total_rows) * n_in);
    const Q8Planes w{codes, scales};
    const auto s = static_cast<hipStream_t>(stream);
    constexpr int BPI = 2 * WARPS * WARP / 8;
    for (int i = 0; i < seg.n; ++i) {
        validate_pointer(seg.x[i]);
        validate_pointer(seg.y[i]);
        if (seg.n_out[i] <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    }
    if (n_in / 32 < BPI || ncols > 8) {
        for (int j = 0; j < seg.n; ++j)
            launch_q8p(q8p_offset(w, seg.row0[j], n_in), static_cast<const Q81Block*>(seg.x[j]), seg.y[j], n_in,
                       seg.n_out[j], ncols, s);
        launch_check();
        return;
    }
    SegArgs a{};
    int end = 0;
    for (int i = 0; i < 3; ++i) {
        const int k = i < seg.n ? i : seg.n - 1;
        if (i < seg.n) end += (seg.n_out[i] + WARPS - 1) / WARPS;
        a.end[i] = end;
        a.row0[i] = seg.row0[k];
        a.n_out[i] = seg.n_out[k];
        a.x[i] = static_cast<const Q81Block*>(seg.x[k]);
        a.y[i] = seg.y[k];
    }
    const dim3 grid{unsigned(end)}, threads(WARP, WARPS);
    switch (ncols) {
    case 1: launch_pdl(native_q8p_w1_seg_kernel<1, 2>, grid, threads, 0, s, w, a, n_in); break;
    case 2: launch_pdl(native_q8p_w1_seg_kernel<2, 2>, grid, threads, 0, s, w, a, n_in); break;
    case 3: launch_pdl(native_q8p_w1_seg_kernel<3, 2>, grid, threads, 0, s, w, a, n_in); break;
    case 4: launch_pdl(native_q8p_w1_seg_kernel<4, 1>, grid, threads, 0, s, w, a, n_in); break;
    case 5: launch_pdl(native_q8p_w1_seg_kernel<5, 1>, grid, threads, 0, s, w, a, n_in); break;
    case 6: launch_pdl(native_q8p_w1_seg_kernel<6, 1>, grid, threads, 0, s, w, a, n_in); break;
    case 7: launch_pdl(native_q8p_w1_seg_kernel<7, 1>, grid, threads, 0, s, w, a, n_in); break;
    default: launch_pdl(native_q8p_w1_seg_kernel<8, 0>, grid, threads, 0, s, w, a, n_in); break;
    }
    launch_check();
}

void native_q8_0_mmvq_stream(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, void* stream) {
    validate_shape(n_in, 1, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* w = static_cast<const Q80Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<hipStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    launch_pdl(native_small_q80_kernel<true, true>, dim3(unsigned((std::size_t(n_out) + WARPS - 1) / WARPS)), threads,
               0, s, w, x, y, n_in, n_out);
    launch_check();
}

template<typename Weight, int Qi>
static void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, Q8K);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<hipStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / Q8K < 2 * WARPS * WARP / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_small_mmvq_kernel<Weight, Qi, true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_small_mmvq_kernel<Weight, Qi, false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}
void native_mmvq_set_multi_exact(bool exact) { g_multi_exact = exact; }
bool native_mmvq_multi_exact() { return g_multi_exact; }

void native_mmvq_set_predecode_q3k(bool on) { g_predecode_q3k = on; }

void native_mmvq_set_predecode_q4k(bool on) { g_predecode_q4k = on; }

void native_mmvq_set_kpipeline_q3k(bool on) { g_kpipe_q3k = on; }

void native_mmvq_set_kpipeline_q4k(bool on) { g_kpipe_q4k = on; }

bool native_mmvq_kpipeline_q3k() { return kpipe_q3k(); }

bool native_mmvq_kpipeline_q4k() { return kpipe_q4k(); }

bool native_mmvq_predecode_q3k() { return predecode_q3k(); }

bool native_mmvq_predecode_q4k() { return predecode_q4k(); }

std::size_t native_q8_1_bytes(int n_in, int ncols) {
    validate_shape(n_in, ncols, Q8K);
    return std::size_t(ncols) * std::size_t(n_in / Q8K) * sizeof(Q81Block);
}

void native_quantize_q8_1(const float* x, void* x_q8_1, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols, Q8K);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    // Columns are contiguous and n_in is a multiple of 32, so ncols columns quantize as one vector of
    // ncols * n_in elements: every 32-element block stays inside one column.
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, reinterpret_cast<hipStream_t>(stream), x,
               static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_quantize_q8_1_with_group_sums(const float* x, void* x_q8_1, int16_t* sums, int n_in, int ncols,
                                          void* stream) {
    validate_shape(n_in, ncols, Q8K);
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_pointer(sums);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_quantize_q8_1_sums_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, static_cast<hipStream_t>(stream),
               x, static_cast<Q81Block*>(x_q8_1), sums, n_total);
    launch_check();
}

void native_swiglu_quantize_q8_1(const float* gate, const float* up, void* x_q8_1,
                                 int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols, Q8K);
    validate_pointer(gate);
    validate_pointer(up);
    validate_pointer(x_q8_1);
    validate_stream(stream);
    const int n_total = n_in * ncols;
    const unsigned blocks = unsigned((std::size_t(n_total) + QUANT_THREADS - 1) / QUANT_THREADS);
    launch_pdl(native_swiglu_quantize_q8_1_kernel, dim3(blocks), dim3(QUANT_THREADS), 0, reinterpret_cast<hipStream_t>(stream),
               gate, up, static_cast<Q81Block*>(x_q8_1), n_total);
    launch_check();
}

void native_q5_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q5KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q5KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = reinterpret_cast<hipStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / QK < VDR * WARPS * WARP / QI) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q5_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q5_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q5_k_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    // Validate all outputs before enqueueing the first operation.
    validate_shape(n_in, ncols, QK);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q5_k_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q2_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q20Traits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q20Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = reinterpret_cast<hipStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 64 < WARPS * WARP / 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q2_0_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q2_0_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q2_0_f32(const void* weights, const float* x, void* scratch_q8_1,
                     float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 64);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    native_q2_0_mmvq(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q3_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q3KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q3KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<hipStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    const int kqr = kq_rows();
    if (kqr > 0) {
        const auto grid = [&](int r) { return unsigned((std::size_t(n_out) + r - 1) / r); };
        switch (kqr) {
            case 2: native_q3_k_mmvq_kernel<2><<<grid(2), threads, 0, s>>>(w, x, y, n_in, n_out); break;
            case 4: native_q3_k_mmvq_kernel<4><<<grid(4), threads, 0, s>>>(w, x, y, n_in, n_out); break;
            case 8: native_q3_k_mmvq_kernel<8><<<grid(8), threads, 0, s>>>(w, x, y, n_in, n_out); break;
            default: native_q3_k_mmvq_kernel<1><<<grid(1), threads, 0, s>>>(w, x, y, n_in, n_out); break;
        }
    } else if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q3_k_mmvq_kernel<WARPS><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q3_k_mmvq_kernel<1><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}


void native_iq4_xs_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<IQ4XSTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const IQ4XSBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = reinterpret_cast<hipStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < 4 * WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_iq4_xs_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_iq4_xs_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q4KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }

    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<hipStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    const int kqr = kq_rows();
    if (kqr > 0) {
        const auto grid = [&](int r) { return unsigned((std::size_t(n_out) + r - 1) / r); };
        switch (kqr) {
            case 2: native_q4_k_mmvq_kernel<2><<<grid(2), threads, 0, s>>>(w, x, y, n_in, n_out); break;
            case 4: native_q4_k_mmvq_kernel<4><<<grid(4), threads, 0, s>>>(w, x, y, n_in, n_out); break;
            case 8: native_q4_k_mmvq_kernel<8><<<grid(8), threads, 0, s>>>(w, x, y, n_in, n_out); break;
            default: native_q4_k_mmvq_kernel<1><<<grid(1), threads, 0, s>>>(w, x, y, n_in, n_out); break;
        }
    } else if (n_in / 256 < WARPS * WARP / 16) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q4_k_mmvq_kernel<WARPS><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q4_k_mmvq_kernel<1><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_k_mmvq_with_group_sums(const void* weights, const void* x_q8_1, const int16_t* sums, float* y,
                                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, QK);
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(sums);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols == 1) {   // the ncols == 1 path has no multi-column rows and computes its own sum
        native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, 1, stream);
        return;
    }
    if (!g_multi_exact) {
        native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        return;
    }
    const auto s = static_cast<hipStream_t>(stream);
    const auto* w = static_cast<const Q4KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const dim3 threads(WARP, WARPS);
    const bool tall = n_in / Q4KSumTraits::DIV >= Q4KSumTraits::BPI;
    switch (ncols) {
#define BASALT_Q4SUM_CASE(NC)                                                                                     \
    case NC:                                                                                                      \
        if (tall)                                                                                                 \
            launch_pdl(native_q4_k_mmvq_sum_kernel<NC, WARPS, 1>, dim3(unsigned(n_out)), threads, 0, s, w, x, \
                       sums, y, n_in, n_out);                                                                     \
        else                                                                                                      \
            launch_pdl(native_q4_k_mmvq_sum_kernel<NC, WARPS, 2>, dim3(unsigned((std::size_t(n_out) + 1) / 2)), \
                       threads, 0, s, w, x, sums, y, n_in, n_out);                                                \
        break;
        BASALT_Q4SUM_CASE(2)
        BASALT_Q4SUM_CASE(3)
        BASALT_Q4SUM_CASE(4)
        BASALT_Q4SUM_CASE(5)
        BASALT_Q4SUM_CASE(6)
        BASALT_Q4SUM_CASE(7)
        BASALT_Q4SUM_CASE(8)
#undef BASALT_Q4SUM_CASE
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= 8");
    }
    launch_check();
}


void native_q6_k_mmvq(const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    if (ncols > 1) {
        launch_multi<Q6KTraits>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = reinterpret_cast<hipStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_kernel<true><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q6_k_mmvq_rows(const void* weights, const int32_t* rows, const void* x_q8_1, float* y, int n_in, int n_out,
                           void* stream) {
    validate_shape(n_in, 1, 256);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(rows);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* w = static_cast<const Q6KBlock*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = reinterpret_cast<hipStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 256 < WARPS * WARP / 32) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_q6_k_mmvq_rows_kernel<true><<<blocks, threads, 0, s>>>(w, rows, x, y, n_in, n_out);
    } else {
        native_q6_k_mmvq_rows_kernel<false><<<unsigned(n_out), threads, 0, s>>>(w, rows, x, y, n_in, n_out);
    }
    launch_check();
}

void native_q4_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q40Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q5_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q50Block, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<Q80Block, 8>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

void native_q8_0_mmvq_softcap_scatter(const void* weights, const void* x_q8_1, float* dst,
                                      int n_in, int n_out, int ncols, float softcap,
                                      int dst_stride, int dst_off, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    if (dst_off < 0 || dst_stride < dst_off + n_out) {
        throw std::invalid_argument("native MMVQ softcap_scatter requires dst_off >= 0 and dst_stride >= dst_off + n_out");
    }
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(dst);
    validate_stream(stream);

    const auto* w = static_cast<const Q80Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto stream_handle = reinterpret_cast<hipStream_t>(stream);
    const dim3 threads(WARP, WARPS);

    if (ncols == 1) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        launch_pdl(native_small_q80_scatter_kernel<true, 1>, dim3(blocks), threads, 0, stream_handle,
                   w, x, dst, n_in, n_out, softcap, dst_stride, dst_off);
        launch_check();
        return;
    }

    const int rows_per_block = (ncols <= 6) ? WARPS : 2;
    const unsigned blocks = unsigned((std::size_t(n_out) + rows_per_block - 1) / rows_per_block);
    switch (ncols) {
    case 2: launch_pdl(native_small_q80_scatter_kernel<true, 2>, dim3(blocks), threads, 0, stream_handle, w, x, dst, n_in, n_out, softcap, dst_stride, dst_off); break;
    case 3: launch_pdl(native_small_q80_scatter_kernel<true, 3>, dim3(blocks), threads, 0, stream_handle, w, x, dst, n_in, n_out, softcap, dst_stride, dst_off); break;
    case 4: launch_pdl(native_small_q80_scatter_kernel<true, 4>, dim3(blocks), threads, 0, stream_handle, w, x, dst, n_in, n_out, softcap, dst_stride, dst_off); break;
    case 5: launch_pdl(native_small_q80_scatter_kernel<true, 5>, dim3(blocks), threads, 0, stream_handle, w, x, dst, n_in, n_out, softcap, dst_stride, dst_off); break;
    case 6: launch_pdl(native_small_q80_scatter_kernel<true, 6>, dim3(blocks), threads, 0, stream_handle, w, x, dst, n_in, n_out, softcap, dst_stride, dst_off); break;
    case 7: launch_pdl(native_small_q80_scatter_kernel<true, 7>, dim3(blocks), threads, 0, stream_handle, w, x, dst, n_in, n_out, softcap, dst_stride, dst_off); break;
    default: launch_pdl(native_small_q80_scatter_kernel<true, 8>, dim3(blocks), threads, 0, stream_handle, w, x, dst, n_in, n_out, softcap, dst_stride, dst_off); break;
    }
    launch_check();
}


void native_iq4_nl_mmvq(const void* weights, const void* x_q8_1, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    small_mmvq<IQ4NLBlock, 4>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
}

bool native_mmvq_supported(int ggml_type) noexcept {
    return ggml_type == 2 || ggml_type == 6 || ggml_type == 7 || ggml_type == 8 || ggml_type == 11 ||
           ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 20 ||
           ggml_type == 23 || ggml_type == 42 || ggml_type == 16 || ggml_type == 17 || ggml_type == 18 ||
           ggml_type == 21 || ggml_type == 22 || ggml_type == 29;
}

std::size_t native_mmvq_weight_bytes(int ggml_type, int n_in, int n_out) {
    int block_elems, block_bytes;
    switch (ggml_type) {
    case 2: block_elems = 32; block_bytes = 18; break;
    case 6: block_elems = 32; block_bytes = 22; break;
    case 7: block_elems = 32; block_bytes = 24; break;
    case 8: block_elems = 32; block_bytes = 34; break;
    case 20: block_elems = 32; block_bytes = 18; break;
    case 11: block_elems = 256; block_bytes = 110; break;
    case 12: block_elems = 256; block_bytes = 144; break;
    case 13: block_elems = 256; block_bytes = 176; break;
    case 14: block_elems = 256; block_bytes = 210; break;
    case 23: block_elems = 256; block_bytes = 136; break;
    case 42: block_elems = 64; block_bytes = 18; break;
    case 16: case 17: case 18: case 21: case 22: case 29:
        block_elems = 256; block_bytes = (int) iq_row_bytes(ggml_type, 256); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
    validate_shape(n_in, 1, block_elems);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    const std::size_t row_bytes = std::size_t(n_in / block_elems) * block_bytes;
    if (row_bytes > std::numeric_limits<std::size_t>::max() / std::size_t(n_out)) {
        throw std::length_error("native MMVQ weight byte count overflows size_t");
    }
    return row_bytes * std::size_t(n_out);
}

void native_mmvq_pair(int ggml_type, const void* w0, const void* w1, const void* x_q8_1, float* y0, float* y1,
                      int n_in, int n_out, void* stream) {
    if (ggml_type != 8) throw std::invalid_argument("native MMVQ pair: Q8_0 only");
    validate_shape(n_in, 1, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ pair requires n_out > 0");
    validate_pointer(w0); validate_pointer(w1); validate_pointer(x_q8_1); validate_pointer(y0); validate_pointer(y1);
    validate_stream(stream);
    const auto s = static_cast<hipStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    launch_pdl(native_small_q80_pair_kernel, dim3((unsigned) (2 * n_out)), threads, 0, s,
               static_cast<const Q80Block*>(w0), static_cast<const Q80Block*>(w1),
               static_cast<const Q81Block*>(x_q8_1), y0, y1, n_in, n_out);
    launch_check();
}

void native_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                 int n_in, int n_out, int ncols, void* stream) {
    switch (ggml_type) {
    case 2: native_q4_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 6: native_q5_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 7: iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 8: native_q8_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 20: native_iq4_nl_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 11: native_q3_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 12: native_q4_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 13: native_q5_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 14: native_q6_k_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 23: native_iq4_xs_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 42: native_q2_0_mmvq(weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    case 16: case 17: case 18: case 21: case 22: case 29:
        iq_mmvq(ggml_type, weights, x_q8_1, y, n_in, n_out, ncols, stream); break;
    default: throw std::invalid_argument("unsupported native MMVQ GGML type");
    }
}


} // namespace basalt::kernels
