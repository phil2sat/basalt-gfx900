// src/vision/vision_kernels.cu - see vision_kernels.cuh.
#include "vision_kernels.cuh"
#include <hip/hip_runtime.h>
#include "basalt/kernels/wave32.hpp"

#include <cstdint>
#if defined(BASALT_HIP) && !defined(BASALT_HIP_GFX900) && !defined(__gfx900__)
#include "basalt/kernels/hip_wmma.cuh"
#endif

namespace basalt::vision {

namespace {

constexpr int E = 1152, H = 16, D = 72, DP = 80;   // the 1152-wide towers: 16 heads of 72, padded to 80
constexpr int BQ = 64, BK = 64;

__device__ __forceinline__ float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

// bilinear source taps along one axis of the 48-entry table, align-corners
__device__ __forceinline__ void axis_taps(int out_n, int i, int& i0, int& i1, float& d) {
    constexpr int S = 48;
    float sf = (float) out_n / S;
    if (out_n > 1) sf = (float) (out_n - 1) / (S - 1);
    const float v = (float) i / sf;
    int a = (int) floorf(v), b = a + 1;
    a = max(0, min(a, S - 1));
    b = max(0, min(b, S - 1));
    d = fmaxf(0.0f, fminf(v - (float) a, 1.0f));
    i0 = a;
    i1 = b;
}

// merge-order row -> patch row and column
__device__ __forceinline__ void patch_pos(int t, int gx, int& py, int& px) {
    const int g = t >> 2, r = t & 3, per = gx >> 1;
    py = (g / per) * 2 + (r >> 1);
    px = (g % per) * 2 + (r & 1);
}

__global__ void embed_finish_k(float* x, const float* bias, const float* pos, int gx, int gy) {
    const int t = blockIdx.x, S = 48;
    int py, px, x0, x1, y0, y1;
    float dx, dy;
    patch_pos(t, gx, py, px);
    axis_taps(gx, px, x0, x1, dx);
    axis_taps(gy, py, y0, y1, dy);
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        const float a = pos[((size_t) y0 * S + x0) * E + c], b = pos[((size_t) y0 * S + x1) * E + c],
                    cc = pos[((size_t) y1 * S + x0) * E + c], d = pos[((size_t) y1 * S + x1) * E + c];
        const float pe = a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + cc * (1 - dx) * dy + d * dx * dy;
        x[(size_t) t * E + c] += bias[c] + pe;
    }
}

__global__ void rope_table_k(float* tab, int n, int gx) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int py, px;
    patch_pos(t, gx, py, px);
    const float ts = powf(10000.0f, -2.0f / 36);
    float th = (float) py;
    for (int j = 0; j < 36; ++j) {
        if (j == 18) th = (float) px;
        float s, c;
        sincosf(th, &s, &c);
        tab[((size_t) t * 36 + j) * 2] = c;
        tab[((size_t) t * 36 + j) * 2 + 1] = s;
        th *= ts;
    }
}

// one warp a row: W / 32 values a lane; bf16 out, or fp32 back into x
template <int W, bool InPlace>
__global__ void layernorm_k(float* x, const float* w, const float* b, __hip_bfloat16* y, int n, float eps) {
    constexpr int V = W / 32;
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= n) return;
    float* xr = x + (size_t) row * W;
    float v[V];
    float s = 0;
#pragma unroll
    for (int i = 0; i < V; ++i) { v[i] = xr[i * 32 + lane]; s += v[i]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) s += kernels::__shfl_xor_w32( s, o);
    const float mean = s / W;
    float q = 0;
#pragma unroll
    for (int i = 0; i < V; ++i) { const float d = v[i] - mean; q += d * d; }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += kernels::__shfl_xor_w32( q, o);
    const float inv = 1.0f / sqrtf(q / W + eps);
#pragma unroll
    for (int i = 0; i < V; ++i) {
        const int c = i * 32 + lane;
        const float r = (v[i] - mean) * inv * w[c] + b[c];
        if constexpr (InPlace) xr[c] = r;
        else y[(size_t) row * W + c] = __float2bfloat16(r);
    }
}

// one block a token: the 16 x 2 x 36 rotary pairs of q and k, then v
__global__ void qkv_epilogue_k(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n) {
    const int t = blockIdx.x;
    const float* r = g + (size_t) t * 3 * E;
    for (int i = threadIdx.x; i < 2 * H * 36; i += blockDim.x) {
        const int part = i / (H * 36), rem = i % (H * 36), hd = rem / 36, j = rem % 36;
        const int base = part * E + hd * D;
        const float a = r[base + j] + bias[base + j], b = r[base + j + 36] + bias[base + j + 36];
        const float c = rope[((size_t) t * 36 + j) * 2], s = rope[((size_t) t * 36 + j) * 2 + 1];
        __half* dst = (part == 0 ? q : k) + ((size_t) hd * n + t) * DP;
        dst[j] = __float2half_rn(a * c - b * s);
        dst[j + 36] = __float2half_rn(a * s + b * c);
    }
    for (int i = threadIdx.x; i < H * D; i += blockDim.x) {
        const int hd = i / D, d = i % D;
        v[((size_t) hd * n + t) * DP + d] = __float2half_rn(r[2 * E + i] + bias[2 * E + i]);
    }
}

#if !defined(BASALT_HIP_GFX900) && !defined(__gfx900__)
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(BASALT_HIP)
    basalt::kernels::hip_wmma::mma_m16n8k16_f16(c, a[0], a[1], a[2], a[3], b0, b1);
#else
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

#endif  // !BASALT_HIP_GFX900

#if !defined(BASALT_HIP_GFX900) && !defined(__gfx900__)
__device__ __forceinline__ uint32_t pack_half2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
#if defined(BASALT_HIP)
    const __half2_raw raw = static_cast<__half2_raw>(h);
    return __builtin_bit_cast(uint32_t, raw);
#else
    return *reinterpret_cast<const uint32_t*>(&h);
#endif
}

// Flash attention, one head and 64 queries a block (4 warps, 16 query rows each), the queries [q_begin, q_end) over all n
// keys.  QK^T over the HDP (zero-padded) columns in HDP / 16 k-steps; P.V over the HD real columns in HD / 8 n-tiles.
template <int HD, int HDP>
__global__ void __launch_bounds__(128) attention_k(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                    const __half* __restrict__ V, __hip_bfloat16* __restrict__ O, int n,
                                                    int q_begin, int q_end, float scale_log2) {
    constexpr int DS = HDP + 8;              // shared-memory row stride (halves), conflict-free
    constexpr int KS = HDP / 16, NT = HD / 8, CH = HDP / 8, OW = H * HD;
    __shared__ __align__(16) __half sQ[BQ * DS], sK[BK * DS], sV[BK * DS];
    const int h = blockIdx.y, q0 = q_begin + blockIdx.x * BQ, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int gq = lane >> 2, tg = lane & 3;
    const __half* Qh = Q + (size_t) h * n * HDP;
    const __half* Kh = K + (size_t) h * n * HDP;
    const __half* Vh = V + (size_t) h * n * HDP;
    const uint4 zero4 = make_uint4(0, 0, 0, 0);
    for (int i = tid; i < BQ * CH; i += 128) {
        const int r = i / CH, c = i % CH;
        *reinterpret_cast<uint4*>(&sQ[r * DS + c * 8]) =
            q0 + r < q_end ? *reinterpret_cast<const uint4*>(Qh + (size_t) (q0 + r) * HDP + c * 8) : zero4;
    }
    __syncthreads();
    uint32_t qa[KS][4];
    const int r0 = warp * 16 + gq;
#pragma unroll
    for (int kk = 0; kk < KS; ++kk) {
        qa[kk][0] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * DS + kk * 16 + tg * 2]);
        qa[kk][1] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * DS + kk * 16 + tg * 2]);
        qa[kk][2] = *reinterpret_cast<const uint32_t*>(&sQ[r0 * DS + kk * 16 + tg * 2 + 8]);
        qa[kk][3] = *reinterpret_cast<const uint32_t*>(&sQ[(r0 + 8) * DS + kk * 16 + tg * 2 + 8]);
    }
    float o[NT][4];
#pragma unroll
    for (int i = 0; i < NT; ++i) o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;

    for (int k0 = 0; k0 < n; k0 += BK) {
        __syncthreads();
        for (int i = tid; i < BK * CH; i += 128) {
            const int r = i / CH, c = i % CH;
            const bool ok = k0 + r < n;
            *reinterpret_cast<uint4*>(&sK[r * DS + c * 8]) = ok ? *reinterpret_cast<const uint4*>(Kh + (size_t) (k0 + r) * HDP + c * 8) : zero4;
            *reinterpret_cast<uint4*>(&sV[r * DS + c * 8]) = ok ? *reinterpret_cast<const uint4*>(Vh + (size_t) (k0 + r) * HDP + c * 8) : zero4;
        }
        __syncthreads();
        float s[8][4];
#pragma unroll
        for (int i = 0; i < 8; ++i) s[i][0] = s[i][1] = s[i][2] = s[i][3] = 0.f;
#pragma unroll
        for (int kk = 0; kk < KS; ++kk)
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[(nt * 8 + gq) * DS + kk * 16 + tg * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[(nt * 8 + gq) * DS + kk * 16 + tg * 2 + 8]);
                mma16816(s[nt], qa[kk], b0, b1);
            }
        float mx0 = -INFINITY, mx1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt)
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int key = k0 + nt * 8 + tg * 2 + (e & 1);
                s[nt][e] = key < n ? s[nt][e] * scale_log2 : -INFINITY;
                if (e < 2) mx0 = fmaxf(mx0, s[nt][e]); else mx1 = fmaxf(mx1, s[nt][e]);
            }
#pragma unroll
        for (int o2 = 1; o2 <= 2; o2 <<= 1) {
            mx0 = fmaxf(mx0, kernels::__shfl_xor_w32( mx0, o2));
            mx1 = fmaxf(mx1, kernels::__shfl_xor_w32( mx1, o2));
        }
        const float mn0 = fmaxf(m0, mx0), mn1 = fmaxf(m1, mx1);
        const float al0 = exp2f(m0 - mn0), al1 = exp2f(m1 - mn1);
        m0 = mn0;
        m1 = mn1;
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - mn0);
            s[nt][1] = exp2f(s[nt][1] - mn0);
            s[nt][2] = exp2f(s[nt][2] - mn1);
            s[nt][3] = exp2f(s[nt][3] - mn1);
            sum0 += s[nt][0] + s[nt][1];
            sum1 += s[nt][2] + s[nt][3];
        }
        l0 = l0 * al0 + sum0;
        l1 = l1 * al1 + sum1;
#pragma unroll
        for (int dt = 0; dt < NT; ++dt) {
            o[dt][0] *= al0; o[dt][1] *= al0;
            o[dt][2] *= al1; o[dt][3] *= al1;
        }
#pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a[4];
            a[0] = pack_half2(s[2 * kt][0], s[2 * kt][1]);
            a[1] = pack_half2(s[2 * kt][2], s[2 * kt][3]);
            a[2] = pack_half2(s[2 * kt + 1][0], s[2 * kt + 1][1]);
            a[3] = pack_half2(s[2 * kt + 1][2], s[2 * kt + 1][3]);
#pragma unroll
            for (int dt = 0; dt < NT; ++dt) {
                uint32_t b0, b1;
#if defined(BASALT_HIP)
                basalt::kernels::hip_wmma::ldsm_x2_t(b0, b1, &sV[(kt * 16 + (lane & 15)) * DS + dt * 8]);
#else
                const uint32_t addr = (uint32_t) __cvta_generic_to_shared(&sV[(kt * 16 + (lane & 15)) * DS + dt * 8]);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];\n" : "=r"(b0), "=r"(b1) : "r"(addr));
#endif
                mma16816(o[dt], a, b0, b1);
            }
        }
    }
#pragma unroll
    for (int o2 = 1; o2 <= 2; o2 <<= 1) {
        l0 += kernels::__shfl_xor_w32( l0, o2);
        l1 += kernels::__shfl_xor_w32( l1, o2);
    }
    const float i0 = 1.0f / l0, i1 = 1.0f / l1;
    const int ra = q0 + warp * 16 + gq, rb = ra + 8;
#pragma unroll
    for (int dt = 0; dt < NT; ++dt) {
        const int col = h * HD + dt * 8 + tg * 2;
        if (ra < q_end) *reinterpret_cast<__hip_bfloat162*>(&O[(size_t) (ra - q_begin) * OW + col]) = __floats2bfloat162_rn(o[dt][0] * i0, o[dt][1] * i0);
        if (rb < q_end) *reinterpret_cast<__hip_bfloat162*>(&O[(size_t) (rb - q_begin) * OW + col]) = __floats2bfloat162_rn(o[dt][2] * i1, o[dt][3] * i1);
    }
}

#endif  // !BASALT_HIP_GFX900

__global__ void bias_residual_k(float* x, const float* g, const float* bias, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) x[i] += g[i] + bias[i % cols];
}
__global__ void bias_gelu_k(const float* g, const float* bias, __hip_bfloat16* y, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = __float2bfloat16(gelu_tanh(g[i] + bias[i % cols]));
}
__global__ void bias_copy_k(const float* g, const float* bias, float* y, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = g[i] + bias[i % cols];
}

__device__ __forceinline__ float gelu_erf(float x) { return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f)); }

// Hy4: bilinear taps along one axis of an S-entry table, align_corners false, with the reference's scale factor
// (size + 0.1) / S: source = (i + 0.5) / scale_factor - 0.5, clamped at 0 (torch's upsample_bilinear2d)
// An axis whose output size is the table's is copied (torch's special case; inv_scale 0).
__device__ __forceinline__ void interp_taps(float inv_scale, int S, int i, int& i0, int& i1, float& d) {
    if (inv_scale == 0.0f) { i0 = i1 = i; d = 0.0f; return; }
    const float src = fmaxf(inv_scale * ((float) i + 0.5f) - 0.5f, 0.0f);
    const int a = min((int) floorf(src), S - 1);
    i0 = a;
    i1 = a + (a < S - 1 ? 1 : 0);
    d = fminf(fmaxf(src - (float) a, 0.0f), 1.0f);
}

__global__ void embed_finish_interp_k(float* x, const float* bias, const float* pos, int gx, int S, float inv_sx, float inv_sy) {
    const int t = blockIdx.x;
    int py, px, x0, x1, y0, y1;
    float dx, dy;
    patch_pos(t, gx, py, px);
    interp_taps(inv_sx, S, px, x0, x1, dx);
    interp_taps(inv_sy, S, py, y0, y1, dy);
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        const float a = pos[((size_t) y0 * S + x0) * E + c], b = pos[((size_t) y0 * S + x1) * E + c],
                    cc = pos[((size_t) y1 * S + x0) * E + c], d = pos[((size_t) y1 * S + x1) * E + c];
        const float pe = (1 - dy) * ((1 - dx) * a + dx * b) + dy * ((1 - dx) * cc + dx * d);
        x[(size_t) t * E + c] += bias[c] + pe;
    }
}

// the split of the plain qkv product (no rotation): bias, then the fp16 head-major q, k, v
__global__ void qkv_plain_k(const float* g, const float* bias, __half* q, __half* k, __half* v, int n) {
    const int t = blockIdx.x;
    const float* r = g + (size_t) t * 3 * E;
    for (int i = threadIdx.x; i < H * D; i += blockDim.x) {
        const int hd = i / D, d = i % D;
        const size_t o = ((size_t) hd * n + t) * DP + d;
        q[o] = __float2half_rn(r[i] + bias[i]);
        k[o] = __float2half_rn(r[E + i] + bias[E + i]);
        v[o] = __float2half_rn(r[2 * E + i] + bias[2 * E + i]);
    }
}

// one warp a row: y = x / sqrt(mean(x^2) + eps) * w, as bf16
__global__ void rmsnorm_k(const float* x, const float* w, __hip_bfloat16* y, int n, float eps) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= n) return;
    const float* xr = x + (size_t) row * E;
    float v[36];
    float q = 0;
#pragma unroll
    for (int i = 0; i < 36; ++i) { v[i] = xr[i * 32 + lane]; q += v[i] * v[i]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) q += kernels::__shfl_xor_w32( q, o);
    const float inv = 1.0f / sqrtf(q / E + eps);
#pragma unroll
    for (int i = 0; i < 36; ++i) {
        const int c = i * 32 + lane;
        y[(size_t) row * E + c] = __float2bfloat16(v[i] * inv * w[c]);
    }
}

__global__ void bias_gelu_erf_k(const float* g, const float* bias, __hip_bfloat16* y, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) y[i] = __float2bfloat16(gelu_erf(g[i] + bias[i % cols]));
}

// m merged rows g[m][cols] + bias as lines of `ow` rows, each followed by the newline row: y[m + m / ow][cols]
__global__ void bias_copy_lines_k(const float* g, const float* bias, const float* newline, float* y, size_t total, int cols, int ow) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t r = i / cols;
    const int c = (int) (i % cols);
    const size_t line = r / (ow + 1), col = r % (ow + 1);
    y[i] = col == (size_t) ow ? newline[c] : g[(line * ow + col) * cols + c] + bias[c];
}

// ---- the class-token tower ------------------------------------------------------------------------------------------
constexpr int CE = 1024, CD = 64, CPAIRS = 32;   // its width, head width and rotated pairs a head

// One block a patch row: the 3 x patch x patch values (channel, row, column) of patch r0 + blockIdx.x (merge order), from the
// picture at the canvas' top left, -1 past it, normalised and rounded to bf16 as the reference makes its pixels (PixelNorm;
// no contracted multiply-add, so the roundings are the host's).
#define BASALT_FDIV_RN(a, b) ((a) / (b))
#define BASALT_FADD_RN(a, b) ((a) + (b))
#define BASALT_FSUB_RN(a, b) ((a) - (b))
#define BASALT_FMUL_RN(a, b) ((a) * (b))

__global__ void patch_rows_k(const uint8_t* rgb, int w, int h, int gx, int patch, PixelNorm nm, __hip_bfloat16* rows, int r0) {
    const int t = r0 + blockIdx.x, pp = patch * patch, vals = 3 * pp;
    int py, px;
    patch_pos(t, gx, py, px);
    __hip_bfloat16* dst = rows + (size_t) blockIdx.x * vals;
    for (int j = threadIdx.x; j < vals; j += blockDim.x) {
        const int c = j / pp, rem = j % pp, X = px * patch + rem % patch, Y = py * patch + rem / patch;
        const float v = X < w && Y < h ? (float) rgb[((size_t) Y * w + X) * 3 + c] : -1.0f;
        const float x = __bfloat162float(__float2bfloat16(
            BASALT_FDIV_RN(BASALT_FSUB_RN(BASALT_FDIV_RN(v, 255.0f), nm.clip_mean[c]), nm.clip_std[c])));
        const float sd = __bfloat162float(__float2bfloat16(nm.clip_std[c])), mn = __bfloat162float(__float2bfloat16(nm.clip_mean[c]));
        dst[j] = __float2bfloat16(
            BASALT_FDIV_RN(BASALT_FSUB_RN(BASALT_FADD_RN(BASALT_FMUL_RN(x, sd), mn), nm.mean[c]), nm.std[c]));
    }
}

// torch's bilinear taps along one axis, align_corners false: src = (i + 0.5) * S / size - 0.5, the two taps clamped to the
// table and weighted by the hat kernel of their distance to src (vision_utils' interpolation helper)
__device__ __forceinline__ void hat_taps(int S, int size, int i, int& i0, int& i1, float& w0, float& w1) {
    const float src = ((float) i + 0.5f) * (float) S / (float) size - 0.5f;
    const float fl = floorf(src);
    const int a = (int) fl;
    w0 = fmaxf(1.0f - fabsf(src - fl), 0.0f);
    w1 = fmaxf(1.0f - fabsf(src - fl - 1.0f), 0.0f);
    i0 = min(max(a, 0), S - 1);
    i1 = min(max(a + 1, 0), S - 1);
}

// one block a row of the sequence: the class token, or a patch's position added to its embedding
__global__ void embed_cls_k(float* x, const float* cls, const float* pos, int gx, int gy, int S, int cols) {
    const int t = blockIdx.x;
    float* row = x + (size_t) t * cols;
    if (t == 0) {
        for (int c = threadIdx.x; c < cols; c += blockDim.x) row[c] = cls[c];
        return;
    }
    int py, px, x0, x1, y0, y1;
    float wx0, wx1, wy0, wy1;
    patch_pos(t - 1, gx, py, px);
    hat_taps(S, gx, px, x0, x1, wx0, wx1);
    hat_taps(S, gy, py, y0, y1, wy0, wy1);
    const float w00 = wy0 * wx0, w01 = wy0 * wx1, w10 = wy1 * wx0, w11 = wy1 * wx1;
    const float *p00 = pos + ((size_t) y0 * S + x0) * cols, *p01 = pos + ((size_t) y0 * S + x1) * cols,
                *p10 = pos + ((size_t) y1 * S + x0) * cols, *p11 = pos + ((size_t) y1 * S + x1) * cols;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) row[c] += p00[c] * w00 + p01[c] * w01 + p10[c] * w10 + p11[c] * w11;
}

__global__ void rope_axial_k(float* tab, int n, int gx) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n) return;
    int py = -1, px = -1;
    if (t > 0) patch_pos(t - 1, gx, py, px);
    for (int j = 0; j < CPAIRS; ++j) {
        const int f = j % 16;
        const float inv = 1.0f / powf(10000.0f, (float) (2 * f) / 32.0f);
        const float th = (float) (j < 16 ? px + 1 : py + 1) * inv;
        float sn, cs;
        sincosf(th, &sn, &cs);
        tab[((size_t) t * CPAIRS + j) * 2] = cs;
        tab[((size_t) t * CPAIRS + j) * 2 + 1] = sn;
    }
}

// one block a row: the 16 x 2 x 32 interleaved pairs of q and k, then v
__global__ void qkv_axial_k(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n, int r0) {
    const int t = r0 + blockIdx.x;
    const float* r = g + (size_t) blockIdx.x * 3 * CE;
    for (int i = threadIdx.x; i < 2 * H * CPAIRS; i += blockDim.x) {
        const int part = i / (H * CPAIRS), rem = i % (H * CPAIRS), hd = rem / CPAIRS, j = rem % CPAIRS;
        const int base = part * CE + hd * CD + 2 * j;
        const float a = r[base] + bias[base], b = r[base + 1] + bias[base + 1];
        const float c = rope[((size_t) t * CPAIRS + j) * 2], s = rope[((size_t) t * CPAIRS + j) * 2 + 1];
        __half* dst = (part == 0 ? q : k) + ((size_t) hd * n + t) * CD;
        dst[2 * j] = __float2half_rn(a * c - b * s);
        dst[2 * j + 1] = __float2half_rn(b * c + a * s);
    }
    for (int i = threadIdx.x; i < H * CD; i += blockDim.x) {
        const int hd = i / CD, d = i % CD;
        v[((size_t) hd * n + t) * CD + d] = __float2half_rn(r[2 * CE + i] + bias[2 * CE + i]);
    }
}

__global__ void bias_scale_residual_k(float* x, const float* g, const float* bias, const float* scale, size_t total, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int c = (int) (i % cols);
    x[i] += scale[c] * (g[i] + bias[c]);
}

__global__ void to_bf16_k(const float* x, __hip_bfloat16* y, size_t count) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = __float2bfloat16(x[i]);
}

#if defined(BASALT_HIP)
__device__ __forceinline__ void load_bf16_tile_row8(uint16_t* dst, const __hip_bfloat16* src, bool fast,
                                                    int gr, int R, int gk, int K, uint4 zero4) {
    if (fast && gr < R && gk + 8 <= K) {
        *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(src + (size_t) gr * K + gk);
    } else if (gr >= R || gk >= K) {
        *reinterpret_cast<uint4*>(dst) = zero4;
    } else {
        for (int j = 0; j < 8; ++j) {
            if (gk + j < K) __builtin_memcpy(&dst[j], src + (size_t) gr * K + gk + j, 2);
            else dst[j] = 0;
        }
    }
}

#if !defined(BASALT_HIP_GFX900) && !defined(__gfx900__)
__global__ void __launch_bounds__(128) gemm_bf16_k(const __hip_bfloat16* __restrict__ X,
                                                   const __hip_bfloat16* __restrict__ W,
                                                   float* __restrict__ Y, int M, int N, int K) {
    using bf16x8_t = short __attribute__((ext_vector_type(8)));
    using f32x8_t = float __attribute__((ext_vector_type(8)));
    constexpr int LD = 40;
    __shared__ __align__(16) uint16_t sA[64 * LD], sB[64 * LD];

    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int warp_m = (warp >> 1) * 32, warp_n = (warp & 1) * 32;
    const int l16 = lane & 15, hi = lane >> 4;
    const bool fast_x = ((K & 7) == 0) && (((uintptr_t) X & 15) == 0);
    const bool fast_w = ((K & 7) == 0) && (((uintptr_t) W & 15) == 0);
    const uint4 zero4 = make_uint4(0, 0, 0, 0);

    f32x8_t acc[2][2];
#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
        for (int in = 0; in < 2; ++in) acc[im][in] = f32x8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += 32) {
#pragma unroll
        for (int i = tid; i < 256; i += 128) {
            const int r = i >> 2, c8 = (i & 3) << 3, gk = k0 + c8;
            load_bf16_tile_row8(&sA[r * LD + c8], X, fast_x, m0 + r, M, gk, K, zero4);
            load_bf16_tile_row8(&sB[r * LD + c8], W, fast_w, n0 + r, N, gk, K, zero4);
        }
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = ks * 16 + hi * 8;
            bf16x8_t af[2], bf[2];
#pragma unroll
            for (int im = 0; im < 2; ++im) {
                const uint4 va = *reinterpret_cast<const uint4*>(&sA[(warp_m + im * 16 + l16) * LD + k_off]);
                af[im] = __builtin_bit_cast(bf16x8_t, va);
            }
#pragma unroll
            for (int in = 0; in < 2; ++in) {
                const uint4 vb = *reinterpret_cast<const uint4*>(&sB[(warp_n + in * 16 + l16) * LD + k_off]);
                bf[in] = __builtin_bit_cast(bf16x8_t, vb);
            }
#pragma unroll
            for (int im = 0; im < 2; ++im)
#pragma unroll
                for (int in = 0; in < 2; ++in)
                    acc[im][in] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(af[im], bf[in], acc[im][in]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int im = 0; im < 2; ++im)
#pragma unroll
        for (int in = 0; in < 2; ++in) {
            const int gn = n0 + warp_n + in * 16 + l16;
            if (gn < N) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int gm = m0 + warp_m + im * 16 + hi * 8 + e;
                    if (gm < M) Y[(size_t) gm * N + gn] = acc[im][in][e];
                }
            }
        }
}

#endif  // !BASALT_HIP_GFX900

__global__ void __launch_bounds__(256) gemm_f32_k(const float* __restrict__ X, const float* __restrict__ W,
                                                  float* __restrict__ Y, int M, int N, int K) {
    __shared__ float sA[64][17], sB[64][17];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float acc[4][4] = {};

    for (int k0 = 0; k0 < K; k0 += 16) {
#pragma unroll
        for (int i = tid; i < 64 * 16; i += 256) {
            const int r = i >> 4, c = i & 15, gk = k0 + c;
            const int gm = m0 + r, gn = n0 + r;
            sA[r][c] = (gm < M && gk < K) ? X[(size_t) gm * K + gk] : 0.f;
            sB[r][c] = (gn < N && gk < K) ? W[(size_t) gn * K + gk] : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sA[i * 16 + ty][k];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sB[j * 16 + tx][k];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + i * 16 + ty;
        if (gm < M) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gn = n0 + j * 16 + tx;
                if (gn < N) Y[(size_t) gm * N + gn] = acc[i][j];
            }
        }
    }
}
#endif

#if defined(BASALT_HIP_GFX900) || defined(__gfx900__)
// GFX900 (wave64, no WMMA): the two kernels above that lean on matrix cores have plain shared-memory forms here.  The
// same tiling and the same arithmetic, a thread per output element in register blocks.
__global__ void __launch_bounds__(256) gemm_bf16_simt_k(const __hip_bfloat16* __restrict__ X,
                                                        const __hip_bfloat16* __restrict__ W,
                                                        float* __restrict__ Y, int M, int N, int K) {
    __shared__ float sA[64][17], sB[64][17];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float acc[4][4] = {};

    for (int k0 = 0; k0 < K; k0 += 16) {
#pragma unroll
        for (int i = tid; i < 64 * 16; i += 256) {
            const int r = i >> 4, c = i & 15, gk = k0 + c;
            const int gm = m0 + r, gn = n0 + r;
            sA[r][c] = (gm < M && gk < K) ? __bfloat162float(X[(size_t) gm * K + gk]) : 0.f;
            sB[r][c] = (gn < N && gk < K) ? __bfloat162float(W[(size_t) gn * K + gk]) : 0.f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sA[i * 16 + ty][k];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sB[j * 16 + tx][k];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + i * 16 + ty;
        if (gm < M) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gn = n0 + j * 16 + tx;
                if (gn < N) Y[(size_t) gm * N + gn] = acc[i][j];
            }
        }
    }
}

// Flash attention, 64 queries of one head a block over all n keys: two threads per query row, each holding half of the
// head dims (36 or 32) in registers; the two halves' dot products meet in a lane-xor(1) shuffle (lanes t and t^1 stay in
// one wave on wave64).  The keys of a 64-row tile are staged to shared as floats (HDP = head dim zero padded to 80).
template <int HD, int HDP>
__global__ void __launch_bounds__(128) attention_simt_k(const __half* __restrict__ Q, const __half* __restrict__ K,
                                                        const __half* __restrict__ V, __hip_bfloat16* __restrict__ O, int n,
                                                        int q_begin, int q_end, float scale_log2) {
    constexpr int BQ = 64, BK = 64, HALF = HD / 2;
    __shared__ float sK[BK][HDP], sV[BK][HDP];
    const int h = blockIdx.y, q0 = q_begin + blockIdx.x * BQ, tid = threadIdx.x;
    const int row = tid >> 1, side = tid & 1, qr = q0 + row;
    const int OW = H * HD;
    const __half* Qh = Q + (size_t) h * n * HDP;
    const __half* Kh = K + (size_t) h * n * HDP;
    const __half* Vh = V + (size_t) h * n * HDP;

    float qreg[HALF], oreg[HALF];
    const int c0 = side * HALF;
#pragma unroll
    for (int i = 0; i < HALF; ++i) {
        qreg[i] = qr < q_end ? __half2float(Qh[(size_t) qr * HDP + c0 + i]) : 0.f;
        oreg[i] = 0.f;
    }
    float m = -INFINITY, l = 0.f;

    for (int k0 = 0; k0 < n; k0 += BK) {
        for (int idx = tid; idx < BK * HDP; idx += 128) {
            const int r = idx / HDP, c = idx % HDP, kk = k0 + r;
            const bool ok = kk < n && c < HD;
            sK[r][c] = ok ? __half2float(Kh[(size_t) kk * HDP + c]) : 0.f;
            sV[r][c] = ok ? __half2float(Vh[(size_t) kk * HDP + c]) : 0.f;
        }
        __syncthreads();
        const int kend = n - k0 < BK ? n - k0 : BK;
        for (int kk = 0; kk < kend; ++kk) {
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < HALF; ++i) dot = fmaf(qreg[i], sK[kk][c0 + i], dot);
            dot += kernels::__shfl_xor_w32( dot, 1);
            const float s = dot * scale_log2;
            if (s > m) {
                const float a = exp2f(m - s);
                l *= a;
#pragma unroll
                for (int i = 0; i < HALF; ++i) oreg[i] *= a;
                m = s;
            }
            const float p = exp2f(s - m);
            l += p;
#pragma unroll
            for (int i = 0; i < HALF; ++i) oreg[i] = fmaf(p, sV[kk][c0 + i], oreg[i]);
        }
        __syncthreads();
    }

    if (qr < q_end) {
        const float inv = 1.0f / l;
        __hip_bfloat16* orow = O + (size_t) (qr - q_begin) * OW + h * HD + c0;
#pragma unroll
        for (int i = 0; i < HALF; ++i) orow[i] = __float2bfloat16(oreg[i] * inv);
    }
}
#endif

inline unsigned blocks(size_t total, int per) { return (unsigned) ((total + per - 1) / per); }

}  // namespace


#if defined(BASALT_HIP_GFX900) || defined(__gfx900__)

__global__ void muse_to_f32_k(const __half* __restrict__ W, float* __restrict__ Y, size_t count) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) Y[i] = __half2float(W[i]);
}

__global__ void __launch_bounds__(256) muse_gemm_f16_k(const float* __restrict__ X, const __half* __restrict__ W,
                                                       float* __restrict__ Y, int M, int N, int K,
                                                       int ldx, int x_offset) {
    __shared__ float sA[64][17], sB[64][17];
    const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    const int m0 = blockIdx.y * 64, n0 = blockIdx.x * 64;
    float acc[4][4] = {};

    for (int k0 = 0; k0 < K; k0 += 16) {
#pragma unroll
        for (int i = tid; i < 64 * 16; i += 256) {
            const int r = i >> 4, col = i & 15, gk = k0 + col;
            const int gm = m0 + r, gn = n0 + r;
            sA[r][col] = (gm < M && gk < K) ? X[(size_t) gm * ldx + x_offset + gk] : 0.0f;
            sB[r][col] = (gn < N && gk < K) ? __half2float(W[(size_t) gn * K + gk]) : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int kk = 0; kk < 16; ++kk) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = sA[i * 16 + ty][kk];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = sB[j * 16 + tx][kk];
#pragma unroll
            for (int i = 0; i < 4; ++i)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + i * 16 + ty;
        if (gm < M) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int gn = n0 + j * 16 + tx;
                if (gn < N) Y[(size_t) gm * N + gn] = acc[i][j];
            }
        }
    }
}

#else
__global__ void __launch_bounds__(256) muse_gemm_f16_k(const float* __restrict__ X, const __half* __restrict__ W,
                                                       float* __restrict__ Y, int M, int N, int K,
                                                       int ldx, int x_offset) {
    const size_t index = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t) M * N;
    if (index >= total) return;
    const int row = (int) (index / N), col = (int) (index % N);
    const float* xr = X + (size_t) row * ldx + x_offset;
    const __half* wr = W + (size_t) col * K;
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum = fmaf(xr[k], __half2float(wr[k]), sum);
    Y[index] = sum;
}
#endif

__global__ void __launch_bounds__(256) muse_embed_k(float* x, const float* second, const float* bias,
                                                     const float* pos, int n, int gx, int gy, int edge, int E) {
    const int token = blockIdx.x;
    const int px = token % gx, py = token / gx;
    const float src_x = ((float) px + 0.5f) * (float) edge / (float) gx - 0.5f;
    const float src_y = ((float) py + 0.5f) * (float) edge / (float) gy - 0.5f;
    const float floor_x = floorf(src_x), floor_y = floorf(src_y);
    const int x0 = max(0, min((int) floor_x, edge - 1));
    const int x1 = max(0, min((int) floor_x + 1, edge - 1));
    const int y0 = max(0, min((int) floor_y, edge - 1));
    const int y1 = max(0, min((int) floor_y + 1, edge - 1));
    const float dx = fmaxf(0.0f, fminf(src_x - floor_x, 1.0f));
    const float dy = fmaxf(0.0f, fminf(src_y - floor_y, 1.0f));
    for (int c = threadIdx.x; c < E; c += blockDim.x) {
        const float p00 = pos[((size_t) y0 * edge + x0) * E + c];
        const float p01 = pos[((size_t) y0 * edge + x1) * E + c];
        const float p10 = pos[((size_t) y1 * edge + x0) * E + c];
        const float p11 = pos[((size_t) y1 * edge + x1) * E + c];
        const float top = p00 * (1.0f - dx) + p01 * dx;
        const float bottom = p10 * (1.0f - dx) + p11 * dx;
        x[(size_t) token * E + c] += second[(size_t) token * E + c] + bias[c] +
                                       top * (1.0f - dy) + bottom * dy;
    }
}

__global__ void __launch_bounds__(64) muse_layer_norm_k(const float* x, const float* w, const float* b, float* y,
                                                         int rows, int cols, float eps) {
    const int row = blockIdx.x, lane = threadIdx.x;
    const float* src = x + (size_t) row * cols;
    float* dst = y + (size_t) row * cols;
    float sum = 0.0f;
    for (int c = lane; c < cols; c += 64) sum += src[c];
    for (int offset = 32; offset > 0; offset >>= 1) sum += __shfl_xor(sum, offset, 64);
    const float mean = sum / (float) cols;
    float square_sum = 0.0f;
    for (int c = lane; c < cols; c += 64) {
        const float delta = src[c] - mean;
        square_sum += delta * delta;
    }
    for (int offset = 32; offset > 0; offset >>= 1) square_sum += __shfl_xor(square_sum, offset, 64);
    const float inv = rsqrtf(square_sum / (float) cols + eps);
    for (int c = lane; c < cols; c += 64) dst[c] = (src[c] - mean) * inv * w[c] + b[c];
}

__global__ void muse_copy_k(const float* x, float* y, size_t count) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) y[i] = x[i];
}

__global__ void muse_gather_k(const float* x, const int32_t* indices, float* y, int n, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) n * cols) return;
    const int row = (int) (i / cols), col = (int) (i % cols);
    y[i] = x[(size_t) indices[row] * cols + col];
}

__global__ void muse_add_bias_k(float* x, const float* bias, size_t count, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] += bias[i % (size_t) cols];
}

__global__ void muse_rope_k(float* q, float* k, const int32_t* pos_w, const int32_t* pos_h,
                            int n, int E, int heads, int D, float theta) {
    const int token = blockIdx.x;
    const int axis_dim = D / 2;
    const int pairs_per_axis = axis_dim / 2;
    for (int idx = threadIdx.x; idx < heads * pairs_per_axis; idx += blockDim.x) {
        const int head = idx / pairs_per_axis;
        const int pair = idx % pairs_per_axis;
        const int base = head * D;
        const float inv = powf(theta, -(2.0f * pair) / (float) axis_dim);

        const float aw = (float) pos_w[token] * inv;
        float sw, cw;
        sincosf(aw, &sw, &cw);
        const int w0 = base + 2 * pair, w1 = w0 + 1;
        const size_t qi0 = (size_t) token * E + w0, qi1 = (size_t) token * E + w1;
        const size_t ki0 = qi0, ki1 = qi1;
        const float q0 = q[qi0], q1 = q[qi1], k0 = k[ki0], k1 = k[ki1];
        q[qi0] = q0 * cw - q1 * sw;
        q[qi1] = q0 * sw + q1 * cw;
        k[ki0] = k0 * cw - k1 * sw;
        k[ki1] = k0 * sw + k1 * cw;

        const float ah = (float) pos_h[token] * inv;
        sincosf(ah, &sw, &cw);
        const int h0 = base + axis_dim + 2 * pair, h1 = h0 + 1;
        const size_t qh0 = (size_t) token * E + h0, qh1 = qh0 + 1;
        const float qa = q[qh0], qb = q[qh1], ka = k[qh0], kb = k[qh1];
        q[qh0] = qa * cw - qb * sw;
        q[qh1] = qa * sw + qb * cw;
        k[qh0] = ka * cw - kb * sw;
        k[qh1] = ka * sw + kb * cw;
    }
}

// Muse Glimmer ViT attention, tiled: one block per (16 query rows, head), 128 threads (two waves). A row's key
// range is its window (sparse layers) or the whole picture (global layers). One LDS buffer (kv, 32 rows x 100)
// holds K for the score pass and then V for the value pass, so the 21 KB block fits three times a CU: six waves,
// all four SIMDs busy. Scores take one lane per (row, key) with four partial sums; values take four keys a step.
// D must be 96 (1536 / 16).
__global__ void __launch_bounds__(128) muse_attention_k(const float* __restrict__ q, const float* __restrict__ k,
                                                        const float* __restrict__ v, float* __restrict__ out,
                                                        const int32_t* window_begin, const int32_t* window_end,
                                                        int n, int E, int heads, int D, bool global, float scale) {
    constexpr int TQ = 16, KC = 32, DD = 96, DPAD = 100;
    __shared__ float qs[TQ * DPAD], kv[KC * DPAD];
    __shared__ float sc[TQ * KC];
    __shared__ float mx[TQ], ls[TQ], al[TQ];
    __shared__ int wb[TQ], we[TQ];

    const int tid = (int) threadIdx.x;                   // 0..127 (two waves)
    const int head = (int) blockIdx.y;
    const int t0 = (int) blockIdx.x * TQ;
    (void) heads;

    if (tid < TQ) {
        const int row = min(t0 + tid, n - 1);
        wb[tid] = global ? 0 : window_begin[row];
        we[tid] = global ? n : window_end[row];
        mx[tid] = -INFINITY;
        ls[tid] = 0.0f;
    }
    for (int i = tid; i < TQ * (DD / 4); i += 128) {
        const int r = i / (DD / 4), c = (i % (DD / 4)) * 4, row = t0 + r;
        float4 x = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (row < n) x = *reinterpret_cast<const float4*>(&q[(size_t) row * E + head * DD + c]);
        *reinterpret_cast<float4*>(&qs[r * DPAD + c]) = x;
    }
    __syncthreads();
    int begin = n, end = 0;
    for (int i = 0; i < TQ; ++i) {
        begin = begin < wb[i] ? begin : wb[i];
        end = end > we[i] ? end : we[i];
    }
    const int dg = tid >> 6;                 // the two waves take 8 rows each in the value pass
    const int l64 = tid & 63;
    const bool has1 = l64 < DD - 64;
    if (begin >= end) {
        for (int i = 0; i < 8; ++i) {
            const int row = t0 + dg * 8 + i;
            if (row >= n) continue;
            float* orow = out + (size_t) row * E + head * DD;
            orow[l64] = 0.0f;
            if (has1) orow[l64 + 64] = 0.0f;
        }
        return;
    }

    float acc[8][2];
    for (int i = 0; i < 8; ++i) { acc[i][0] = 0.0f; acc[i][1] = 0.0f; }

    const int hr = tid >> 5;                 // four 32-lane groups: four rows at a time in the score pass
    const int key_off = tid & 31;

    for (int k0 = begin; k0 < end; k0 += KC) {
        const int kc = min(KC, end - k0);
        for (int i = tid; i < kc * (DD / 4); i += 128) {
            const int r = i / (DD / 4), c = (i % (DD / 4)) * 4;
            const size_t off = (size_t) (k0 + r) * E + head * DD + c;
            *reinterpret_cast<float4*>(&kv[r * DPAD + c]) = *reinterpret_cast<const float4*>(&k[off]);
        }
        __syncthreads();
        for (int qp = 0; qp < TQ; qp += 4) {
            const int row = qp + hr, r = t0 + row;
            float s = -INFINITY;
            if (key_off < kc && r < n) {
                const int key = k0 + key_off;
                if (key >= wb[row] && key < we[row]) {
                    const float4* qrow = reinterpret_cast<const float4*>(&qs[row * DPAD]);
                    const float4* krow = reinterpret_cast<const float4*>(&kv[key_off * DPAD]);
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
                    for (int t = 0; t < DD / 16; ++t) {
                        const float4 a0 = qrow[4 * t + 0], b0 = krow[4 * t + 0];
                        const float4 a1 = qrow[4 * t + 1], b1 = krow[4 * t + 1];
                        const float4 a2 = qrow[4 * t + 2], b2 = krow[4 * t + 2];
                        const float4 a3 = qrow[4 * t + 3], b3 = krow[4 * t + 3];
                        d0 = fmaf(a0.x, b0.x, fmaf(a0.y, b0.y, fmaf(a0.z, b0.z, fmaf(a0.w, b0.w, d0))));
                        d1 = fmaf(a1.x, b1.x, fmaf(a1.y, b1.y, fmaf(a1.z, b1.z, fmaf(a1.w, b1.w, d1))));
                        d2 = fmaf(a2.x, b2.x, fmaf(a2.y, b2.y, fmaf(a2.z, b2.z, fmaf(a2.w, b2.w, d2))));
                        d3 = fmaf(a3.x, b3.x, fmaf(a3.y, b3.y, fmaf(a3.z, b3.z, fmaf(a3.w, b3.w, d3))));
                    }
                    s = ((d0 + d1) + (d2 + d3)) * scale;
                }
            }
            sc[row * KC + key_off] = s;
        }
        __syncthreads();
        for (int qp = 0; qp < TQ; qp += 4) {
            const int row = qp + hr;
            const float s = key_off < kc ? sc[row * KC + key_off] : -INFINITY;
            float m = s;
            for (int o = 16; o; o >>= 1) m = fmaxf(m, __shfl_xor(m, o, 32));
            const float old_max = mx[row];
            const float new_max = fmaxf(old_max, m);
            const float a = old_max == -INFINITY ? 0.0f : expf(old_max - new_max);
            const float p = s == -INFINITY ? 0.0f : expf(s - new_max);
            float sum = p;
            for (int o = 16; o; o >>= 1) sum += __shfl_xor(sum, o, 32);
            sc[row * KC + key_off] = p;
            if (key_off == 0) {
                al[row] = a;
                mx[row] = new_max;
                ls[row] = ls[row] * a + sum;
            }
        }
        __syncthreads();
        for (int i = tid; i < kc * (DD / 4); i += 128) {      // V reuses kv now
            const int r = i / (DD / 4), c = (i % (DD / 4)) * 4;
            const size_t off = (size_t) (k0 + r) * E + head * DD + c;
            *reinterpret_cast<float4*>(&kv[r * DPAD + c]) = *reinterpret_cast<const float4*>(&v[off]);
        }
        __syncthreads();
        for (int i = 0; i < 8; ++i) {
            const float a = al[dg * 8 + i];
            acc[i][0] *= a;
            acc[i][1] *= a;
        }
        for (int key = 0; key < kc; key += 4) {
            const int kn = min(4, kc - key);
            float v0[4], v1[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                if (t < kn) {
                    const float* vrow = kv + (key + t) * DPAD;
                    v0[t] = vrow[l64];
                    v1[t] = has1 ? vrow[l64 + 64] : 0.0f;
                } else {
                    v0[t] = 0.0f;
                    v1[t] = 0.0f;
                }
            }
            for (int i = 0; i < 8; ++i) {
                const float* prow = sc + (dg * 8 + i) * KC + key;
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const float p = t < kn ? prow[t] : 0.0f;
                    s0 = fmaf(p, v0[t], s0);
                    s1 = fmaf(p, v1[t], s1);
                }
                acc[i][0] += s0;
                acc[i][1] += s1;
            }
        }
        __syncthreads();
    }
    for (int i = 0; i < 8; ++i) {
        const int row = t0 + dg * 8 + i;
        if (row >= n) continue;
        const float inv = ls[dg * 8 + i] > 0.0f ? 1.0f / ls[dg * 8 + i] : 0.0f;
        float* orow = out + (size_t) row * E + head * DD;
        orow[l64] = acc[i][0] * inv;
        if (has1) orow[l64 + 64] = acc[i][1] * inv;
    }
}

__global__ void muse_residual_k(float* x, const float* y, const float* bias, size_t count, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] += y[i] + bias[i % (size_t) cols];
}

__global__ void muse_gelu_bias_k(float* x, const float* bias, size_t count, int cols) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float value = x[i] + (bias ? bias[i % (size_t) cols] : 0.0f);
        x[i] = 0.5f * value * (1.0f + erff(value * 0.70710678118654752440f));
    }
}

__global__ void muse_pool_k(const float* x, float* y, int gx, int gy, int E, int factor) {
    const size_t count = (size_t) (gx / factor) * (gy / factor) * E;
    const size_t index = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const int Eindex = (int) (index % E);
    const int pixel = (int) (index / E);
    const int out_w = gx / factor;
    const int ox = pixel % out_w, oy = pixel / out_w;
    float sum = 0.0f;
    for (int dy = 0; dy < factor; ++dy)
        for (int dx = 0; dx < factor; ++dx) {
            const int sx = ox * factor + dx, sy = oy * factor + dy;
            sum += x[((size_t) sy * gx + sx) * E + Eindex];
        }
    y[index] = sum / (float) (factor * factor);
}

__global__ void muse_shuffle_k(const float* x, const int32_t* ds_perm, float* y,
                               int n_pooled, int n_out, int E) {
    const size_t count = (size_t) n_out * 4 * E;
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    // pixel shuffle concatenates channel-outer: out[c * 4 + sub] = x[source(sub)][c] (llama.cpp ggml_permute(1,0,2,3))
    const size_t within = i % ((size_t) E * 4);
    const int channel = (int) (within / 4);
    const int sub = (int) (within % 4);
    const int out_token = (int) (i / ((size_t) E * 4));
    const int source = ds_perm[out_token * 4 + sub];
    if (source < 0 || source >= n_pooled) return;
    y[i] = x[(size_t) source * E + channel];
}

void launch_embed_finish(float* x, const float* bias, const float* pos_table, int n, int gx, int gy, hipStream_t s) {
    embed_finish_k<<<n, 128, 0, s>>>(x, bias, pos_table, gx, gy);
}
void launch_rope_table(float* tab, int n, int gx, hipStream_t s) { rope_table_k<<<blocks(n, 128), 128, 0, s>>>(tab, n, gx); }
void launch_layernorm(const float* x, const float* w, const float* b, __hip_bfloat16* y, int n, int cols, float eps,
                      hipStream_t s) {
    float* xm = const_cast<float*>(x);   // read only: the in-place form is the other instance
    if (cols == 1024) layernorm_k<1024, false><<<blocks(n, 4), 128, 0, s>>>(xm, w, b, y, n, eps);
    else layernorm_k<E, false><<<blocks(n, 4), 128, 0, s>>>(xm, w, b, y, n, eps);
}
void launch_qkv_epilogue(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n,
                         hipStream_t s) {
    qkv_epilogue_k<<<n, 256, 0, s>>>(g, bias, rope, q, k, v, n);
}
void launch_attention(const __half* q, const __half* k, const __half* v, __hip_bfloat16* out, int n, int q_begin, int q_end,
                      int head_dim, float scale_log2, hipStream_t s) {
    const dim3 grid(blocks((size_t) (q_end - q_begin), BQ), H);
#if defined(BASALT_HIP_GFX900) || defined(__gfx900__)
    if (head_dim == 64) attention_simt_k<64, 64><<<grid, 128, 0, s>>>(q, k, v, out, n, q_begin, q_end, scale_log2);
    else attention_simt_k<D, DP><<<grid, 128, 0, s>>>(q, k, v, out, n, q_begin, q_end, scale_log2);
#else
    if (head_dim == 64) attention_k<64, 64><<<grid, 128, 0, s>>>(q, k, v, out, n, q_begin, q_end, scale_log2);
    else attention_k<D, DP><<<grid, 128, 0, s>>>(q, k, v, out, n, q_begin, q_end, scale_log2);
#endif
}
void launch_bias_residual(float* x, const float* g, const float* bias, int n, int cols, hipStream_t s) {
    bias_residual_k<<<blocks((size_t) n * cols, 256), 256, 0, s>>>(x, g, bias, (size_t) n * cols, cols);
}
void launch_bias_gelu(const float* g, const float* bias, __hip_bfloat16* y, int n, int cols, hipStream_t s) {
    bias_gelu_k<<<blocks((size_t) n * cols, 256), 256, 0, s>>>(g, bias, y, (size_t) n * cols, cols);
}
void launch_bias_copy(const float* g, const float* bias, float* y, int n, int cols, hipStream_t s) {
    bias_copy_k<<<blocks((size_t) n * cols, 256), 256, 0, s>>>(g, bias, y, (size_t) n * cols, cols);
}

void launch_embed_finish_interp(float* x, const float* bias, const float* pos_table, int n, int gx, int gy, int table_edge,
                                hipStream_t s) {
    const float isx = gx == table_edge ? 0.0f : (float) (1.0 / (((double) gx + 0.1) / table_edge)),
                isy = gy == table_edge ? 0.0f : (float) (1.0 / (((double) gy + 0.1) / table_edge));
    embed_finish_interp_k<<<n, 128, 0, s>>>(x, bias, pos_table, gx, table_edge, isx, isy);
}
void launch_qkv_plain(const float* g, const float* bias, __half* q, __half* k, __half* v, int n, hipStream_t s) {
    qkv_plain_k<<<n, 256, 0, s>>>(g, bias, q, k, v, n);
}
void launch_rmsnorm(const float* x, const float* w, __hip_bfloat16* y, int n, float eps, hipStream_t s) {
    rmsnorm_k<<<blocks(n, 4), 128, 0, s>>>(x, w, y, n, eps);
}
void launch_bias_gelu_erf(const float* g, const float* bias, __hip_bfloat16* y, int n, int cols, hipStream_t s) {
    bias_gelu_erf_k<<<blocks((size_t) n * cols, 256), 256, 0, s>>>(g, bias, y, (size_t) n * cols, cols);
}
void launch_bias_copy_lines(const float* g, const float* bias, const float* newline, float* y, int m, int cols, int ow,
                            hipStream_t s) {
    const size_t rows = (size_t) m + (size_t) (m / ow);
    bias_copy_lines_k<<<blocks(rows * cols, 256), 256, 0, s>>>(g, bias, newline, y, rows * cols, cols, ow);
}


void launch_patch_rows(const uint8_t* rgb, int w, int h, int gx, int patch, PixelNorm norm, __hip_bfloat16* rows, int r0,
                       int count, hipStream_t s) {
    if (count > 0) patch_rows_k<<<count, 256, 0, s>>>(rgb, w, h, gx, patch, norm, rows, r0);
}
void launch_embed_cls(float* x, const float* cls, const float* pos_table, int gx, int gy, int edge, int cols, hipStream_t s) {
    embed_cls_k<<<gx * gy + 1, 256, 0, s>>>(x, cls, pos_table, gx, gy, edge, cols);
}
void launch_layernorm_inplace(float* x, const float* w, const float* b, int n, float eps, hipStream_t s) {
    layernorm_k<CE, true><<<blocks(n, 4), 128, 0, s>>>(x, w, b, nullptr, n, eps);
}
void launch_rope_axial(float* tab, int n, int gx, hipStream_t s) { rope_axial_k<<<blocks(n, 128), 128, 0, s>>>(tab, n, gx); }
void launch_qkv_axial(const float* g, const float* bias, const float* rope, __half* q, __half* k, __half* v, int n, int r0,
                      int count, hipStream_t s) {
    if (count > 0) qkv_axial_k<<<count, 256, 0, s>>>(g, bias, rope, q, k, v, n, r0);
}
void launch_bias_scale_residual(float* x, const float* g, const float* bias, const float* scale, int n, int cols, hipStream_t s) {
    bias_scale_residual_k<<<blocks((size_t) n * cols, 256), 256, 0, s>>>(x, g, bias, scale, (size_t) n * cols, cols);
}
void launch_to_bf16(const float* x, __hip_bfloat16* y, size_t count, hipStream_t s) {
    if (count > 0) to_bf16_k<<<blocks(count, 256), 256, 0, s>>>(x, y, count);
}

#if defined(BASALT_HIP)

void launch_muse_to_f32(const __half* W, float* Y, size_t count, hipStream_t s) {
    if (count > 0) muse_to_f32_k<<<blocks(count, 256), 256, 0, s>>>(W, Y, count);
}
void launch_muse_gemm_f16(const float* X, const __half* W, float* Y, int M, int N, int K,
                          int ldx, int x_offset, hipStream_t s) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const dim3 grid((unsigned) ((N + 63) / 64), (unsigned) ((M + 63) / 64));
    const dim3 block(16, 16);
    muse_gemm_f16_k<<<grid, block, 0, s>>>(X, W, Y, M, N, K, ldx, x_offset);
}
void launch_muse_embed(float* x, const float* second, const float* bias, const float* pos,
                       int n, int gx, int gy, int edge, int embd, hipStream_t s) {
    if (n > 0) muse_embed_k<<<n, 256, 0, s>>>(x, second, bias, pos, n, gx, gy, edge, embd);
}
void launch_muse_layer_norm(const float* x, const float* w, const float* b, float* y,
                            int n, int cols, float eps, hipStream_t s) {
    if (n > 0) muse_layer_norm_k<<<n, 64, 0, s>>>(x, w, b, y, n, cols, eps);
}
void launch_muse_copy(const float* x, float* y, size_t count, hipStream_t s) {
    if (count > 0) muse_copy_k<<<blocks(count, 256), 256, 0, s>>>(x, y, count);
}
void launch_muse_gather(const float* x, const int32_t* indices, float* y, int n, int cols, hipStream_t s) {
    if (n > 0 && cols > 0) muse_gather_k<<<blocks((size_t) n * cols, 256), 256, 0, s>>>(x, indices, y, n, cols);
}
void launch_muse_add_bias(float* x, const float* bias, int n, int cols, hipStream_t s) {
    if (n > 0 && cols > 0) muse_add_bias_k<<<blocks((size_t) n * cols, 256), 256, 0, s>>>(x, bias, (size_t) n * cols, cols);
}
void launch_muse_rope(float* q, float* k, const int32_t* pos_w, const int32_t* pos_h,
                      int n, int embd, int heads, int head_dim, float theta, hipStream_t s) {
    if (n > 0) muse_rope_k<<<n, 256, 0, s>>>(q, k, pos_w, pos_h, n, embd, heads, head_dim, theta);
}
void launch_muse_attention(const float* q, const float* k, const float* v, float* out,
                           const int32_t* window_begin, const int32_t* window_end,
                           int n, int embd, int heads, int head_dim, bool global, float scale, hipStream_t s) {
    if (n > 0 && heads > 0)
        muse_attention_k<<<dim3((n + 15) / 16, heads), 128, 0, s>>>(q, k, v, out, window_begin, window_end,
                                                                   n, embd, heads, head_dim, global, scale);
}
void launch_muse_residual(float* x, const float* y, const float* bias, int n, int cols, hipStream_t s) {
    if (n > 0 && cols > 0) muse_residual_k<<<blocks((size_t) n * cols, 256), 256, 0, s>>>(x, y, bias, (size_t) n * cols, cols);
}
void launch_muse_gelu_bias(float* x, const float* bias, size_t count, int cols, hipStream_t s) {
    if (count > 0) muse_gelu_bias_k<<<blocks(count, 256), 256, 0, s>>>(x, bias, count, cols);
}
void launch_muse_pool(const float* x, float* y, int gx, int gy, int embd, int factor, hipStream_t s) {
    if (factor == 1) {
        launch_muse_copy(x, y, (size_t) gx * gy * embd, s);
    } else {
        const size_t count = (size_t) (gx / factor) * (gy / factor) * embd;
        if (count > 0) muse_pool_k<<<blocks(count, 256), 256, 0, s>>>(x, y, gx, gy, embd, factor);
    }
}
void launch_muse_shuffle(const float* x, const int32_t* ds_perm, float* y,
                         int n_pooled, int n_out, int embd, hipStream_t s) {
    const size_t count = (size_t) n_out * 4 * embd;
    if (count > 0) muse_shuffle_k<<<blocks(count, 256), 256, 0, s>>>(x, ds_perm, y, n_pooled, n_out, embd);
}

void launch_gemm_bf16(const __hip_bfloat16* X, const __hip_bfloat16* W, float* Y, int M, int N, int K, hipStream_t s) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const dim3 grid((unsigned) ((N + 63) / 64), (unsigned) ((M + 63) / 64));
#if defined(BASALT_HIP_GFX900) || defined(__gfx900__)
    const dim3 block(16, 16);
    gemm_bf16_simt_k<<<grid, block, 0, s>>>(X, W, Y, M, N, K);
#else
    gemm_bf16_k<<<grid, 128, 0, s>>>(X, W, Y, M, N, K);
#endif
}
void launch_gemm_f32(const float* X, const float* W, float* Y, int M, int N, int K, hipStream_t s) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const dim3 grid((unsigned) ((N + 63) / 64), (unsigned) ((M + 63) / 64));
    const dim3 block(16, 16);
    gemm_f32_k<<<grid, block, 0, s>>>(X, W, Y, M, N, K);
}
#endif

}  // namespace basalt::vision
