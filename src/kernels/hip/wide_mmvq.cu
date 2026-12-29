// src/kernels/hip/wide_mmvq.cu - K-quant matvec for the verify window (2-4 columns) on gfx900.
//
// native_mmvq's multi-column kernels unpack a weight's bits again for every column, so their time grows with the
// column count.  Here one lane unpacks a weight ONCE into fp32 and runs one FMA per column.
//   * A block is 4 warps; a warp computes 4 rows; all 16 rows share the activations of the current 256-value tile.
//   * The tile (256 values x 4 columns, fp32) is staged from the Q8_1 blocks into LDS, double-buffered, one barrier
//     per tile.
//   * Lane L owns the values L, L+64, L+128, L+192 of every 256-value weight block.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>

#include "basalt/kernels/wide_mmvq.hpp"

namespace basalt::kernels {
namespace {

struct WideQ81 {
    uint16_t ds[2];   // d, sum (fp16)
    int8_t qs[32];
};
static_assert(sizeof(WideQ81) == 36);

__device__ __forceinline__ float wide_h2f(uint16_t bits) {
    __half h;
    __builtin_memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ uint32_t wide_u32(const uint16_t* p) {
    return (uint32_t) p[0] | ((uint32_t) p[1] << 16);
}

__device__ __forceinline__ float wide_sum64(float v) {
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) v += __shfl_xor(v, o, 64);
    return v;
}

// The lane's four weights of block `b` (bit layouts as in dequant_bf16.cu's group32).
template <int TYPE>
__device__ __forceinline__ void wide_unpack(const uint8_t* __restrict__ b, int lane, float (&w)[4]) {
    const int t = lane & 31, h = lane >> 5;
    if constexpr (TYPE == 11) {          // hmask[32] qs[64] scales[12] d
        const uint16_t* s = reinterpret_cast<const uint16_t*>(b + 96);
        const uint32_t a0 = wide_u32(s), a1 = wide_u32(s + 2), a2 = wide_u32(s + 4);
        const float d = wide_h2f(*reinterpret_cast<const uint16_t*>(b + 108));
        const uint32_t hm = b[t];
        const uint32_t q[2] = {b[32 + t], b[64 + t]};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int n = m >> 1, jj = 2 * (m & 1) + h;
            const int is = 8 * n + 2 * jj + (t >> 4), k = is >> 2, sh = 8 * (is & 3);
            const uint32_t lo = ((k & 1) ? a1 : a0) >> sh;
            const uint32_t nib = (k & 2) ? (lo >> 4) & 15u : lo & 15u;
            const int sc = (int) (nib | (((a2 >> (sh + 2 * k)) & 3u) << 4)) - 32;
            const int v = (int) ((q[n] >> (2 * jj)) & 3u) - ((hm & (1u << (4 * n + jj))) ? 0 : 4);
            w[m] = d * (float) (sc * v);
        }
    } else if constexpr (TYPE == 12) {   // d dmin scales[12] qs[128]
        const uint16_t* s = reinterpret_cast<const uint16_t*>(b);
        const float d = wide_h2f(s[0]), dmin = wide_h2f(s[1]);
        const uint32_t a0 = wide_u32(s + 2), a1 = wide_u32(s + 4), a2 = wide_u32(s + 6);
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int gi = 2 * m + h, j = gi & 3, sh = 8 * j;
            const uint32_t q0 = (a0 >> sh) & 255u, q4 = (a1 >> sh) & 255u, q8 = (a2 >> sh) & 255u;
            // scale_min_k4: q[0..3] = a0, q[4..7] = a1, q[8..11] = a2
            const uint32_t sc = gi < 4 ? (q0 & 63u) : ((q8 & 15u) | ((q0 >> 6) << 4));
            const uint32_t mn = gi < 4 ? (q4 & 63u) : ((q8 >> 4) | ((q4 >> 6) << 4));
            const uint32_t byte = b[16 + 32 * m + t];
            const uint32_t nib = h ? (byte >> 4) : (byte & 15u);
            w[m] = d * (float) (sc * nib) - dmin * (float) mn;
        }
    } else {                             // Q6_K: ql[128] qh[64] scales[16] d
        const float d = wide_h2f(*reinterpret_cast<const uint16_t*>(b + 208));
        const uint32_t qh[2] = {b[128 + t], b[160 + t]};
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const int n = m >> 1, qu = 2 * (m & 1) + h;
            // group32 (Q6_K): qu 0/1 are the low nibbles of ql[l] / ql[l+32], qu 2/3 the high nibbles of the same bytes
            const uint32_t byte = b[64 * n + t + 32 * (qu & 1)];
            const uint32_t q = ((byte >> (4 * (qu >> 1))) & 15u) | (((qh[n] >> (2 * qu)) & 3u) << 4);
            const int sc = reinterpret_cast<const int8_t*>(b + 192)[8 * n + (t >> 4) + 2 * qu];
            w[m] = d * (float) (sc * ((int) q - 32));
        }
    }
}

constexpr int kWideRows = 4;    // rows per warp
constexpr int kWideWarps = 4;

template <int TYPE>
__launch_bounds__(kWideWarps * 64)
__global__ void wide_mmvq_kernel(const uint8_t* __restrict__ w, const WideQ81* __restrict__ x, float* __restrict__ y,
                                 int n_in, int n_out, int ncols) {
    constexpr size_t BB = TYPE == 11 ? 110 : TYPE == 12 ? 144 : 210;
    __shared__ float4 tile[2][256];
    const int lane = (int) threadIdx.x, warp = (int) threadIdx.y, tid = warp * 64 + lane;
    const int blocks = n_in / 256, x_stride = n_in / 32;
    const int row0 = ((int) blockIdx.x * kWideWarps + warp) * kWideRows;
    float acc[kWideRows][4];
#pragma unroll
    for (int r = 0; r < kWideRows; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;

    for (int kb = 0; kb < blocks; ++kb) {
        float xv[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            xv[c] = 0.0f;
            if (c < ncols) {
                const WideQ81* q = x + (size_t) c * x_stride + 8 * kb + (tid >> 5);
                xv[c] = wide_h2f(q->ds[0]) * (float) q->qs[tid & 31];
            }
        }
        float4* stage = tile[kb & 1];
        stage[tid] = make_float4(xv[0], xv[1], xv[2], xv[3]);
        __syncthreads();
        float4 a[4];
#pragma unroll
        for (int m = 0; m < 4; ++m) a[m] = stage[lane + 64 * m];
#pragma unroll
        for (int r = 0; r < kWideRows; ++r) {
            const int row = row0 + r < n_out ? row0 + r : n_out - 1;   // past the end: computed, not stored
            float wv[4];
            wide_unpack<TYPE>(w + ((size_t) row * blocks + kb) * BB, lane, wv);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                acc[r][0] = fmaf(wv[m], a[m].x, acc[r][0]);
                acc[r][1] = fmaf(wv[m], a[m].y, acc[r][1]);
                acc[r][2] = fmaf(wv[m], a[m].z, acc[r][2]);
                acc[r][3] = fmaf(wv[m], a[m].w, acc[r][3]);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kWideRows; ++r) {
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            const float s = wide_sum64(acc[r][c]);
            if (lane == 0 && c < ncols && row0 + r < n_out) y[(size_t) c * n_out + row0 + r] = s;
        }
    }
}

}  // namespace

bool wide_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
               void* stream) {
    if (ncols < 2 || ncols > 4 || n_in <= 0 || n_in % 256 != 0 || n_out <= 0) return false;
    const auto* w = static_cast<const uint8_t*>(weights);
    const auto* x = static_cast<const WideQ81*>(x_q8_1);
    const auto s = static_cast<hipStream_t>(stream);
    const dim3 grid((unsigned) ((n_out + kWideRows * kWideWarps - 1) / (kWideRows * kWideWarps)));
    const dim3 threads(64, kWideWarps);
    switch (ggml_type) {
    case 11: wide_mmvq_kernel<11><<<grid, threads, 0, s>>>(w, x, y, n_in, n_out, ncols); return true;
    case 12: wide_mmvq_kernel<12><<<grid, threads, 0, s>>>(w, x, y, n_in, n_out, ncols); return true;
    case 14: wide_mmvq_kernel<14><<<grid, threads, 0, s>>>(w, x, y, n_in, n_out, ncols); return true;
    default: return false;
    }
}

}  // namespace basalt::kernels
