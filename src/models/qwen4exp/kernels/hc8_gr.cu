// src/models/qwen4exp/kernels/hc8_gr.cu - the hyper-connection read on the matrices' 8-bit copies (int8, one f16 scale per 32
// values of a row; hc_fused.hpp) for every caller that does not run hc_fused_read: fused_gr_read, fused_gr_read_multi
// and gr_read hand such matrices here.  Three kernels:
//
//   norm : R' = R + bo_prev * 2 sigmoid(inj_prev / hc) into R_out (when apply),  rs[c] = rsqrt(mean(R'[c]^2) + eps)
//   down : lo[k] = silu((q_down[k] . xn) / hc),  inject[c] = q_inject[c] . xn,  xn = R' * w_norm * rs (on the fly)
//   up   : mixed[d] = mean_c xn[c,d] * sigmoid(q_up[c*n_embd + d] . lo)
//
// Every token's values come from the same operations in the same order whatever the token count.
#include "basalt/models/qwen4exp/kernels/fused_gr.hpp"
#include "basalt/models/qwen4exp/kernels/hc_fused.hpp"
#include "hsaco/hc8_up_t1.h"
#include "basalt/kernels/dp4a.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int MT = kFusedGrMaxT;
constexpr int MAX_HC = 4;
constexpr int MAX_LR = 512;
constexpr int G8 = 32;
constexpr int DOWN_ROWS = 2;      // rows per down CTA (swept at T=1/3/8: 2 beats 1 and 4)
constexpr int DOWN_THREADS = 64;  // (swept: 64 of 64..512)
constexpr int UP_THREADS = 512;   // (swept: 512 of 64..512)
constexpr int kHcWave = 64;
constexpr unsigned long long kHcMask = 0xffffffffffffffffull;

struct Hc8Gr {
    const float* R[MT];
    float* R_out[MT];
    const float* bo[MT];
    const float* inj_prev[MT];
    float* lo[MT];
    float* rs[MT];
    float* inj_out[MT];
    float* mixed[MT];
    const float* w_norm;
    const int8_t* qd;
    const uint16_t* sd;
    const int8_t* qu;
    const uint16_t* su;
    const int8_t* qi;
    const uint16_t* si;
    int sd_row, su_row, si_row;
    int T, n, hc, lr, ninj;
    bool apply;
    float eps;
    const int* qxd = nullptr;   // pre-quantized down activations [T][gpr] of 8 int4 (32 values)
    const float* sxd = nullptr; // their scales: rs[t][c] * amax/127
    const int* qxu = nullptr;   // pre-quantized up activations [T][lr/32] of 8 int4
    const float* sxu = nullptr;
    const float* xn = nullptr;  // [T][n*hc]: src * w_norm, once a token (BASALT_HC8_XN), null: computed in place
};

__device__ __forceinline__ const float* src_of(const Hc8Gr& p, int t) { return p.apply ? p.R_out[t] : p.R[t]; }
__device__ __forceinline__ float s8(uint32_t w, int j) { return (float) (int) (int8_t) (w >> (8 * j)); }
__device__ __forceinline__ float f16f(uint16_t h) { return __half2float(__ushort_as_half(h)); }

// xn[t][i] = src[i] * w_norm[i]: the down kernel's weights meet this product, and reading it instead of the two
// vectors halves what every row block re-reads (162 blocks x 32 KiB).
__global__ void hc8_xn_kernel(Hc8Gr p, int D) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= D) return;
    const float w = p.w_norm[i];
    for (int t = 0; t < p.T; ++t) const_cast<float*>(p.xn)[(size_t) t * D + i] = src_of(p, t)[i] * w;
}

// one CTA per (stream, token)
__device__ void hc8_norm(const Hc8Gr& p, int c, int t) {
    __shared__ float red[256 / kHcWave];
    const int n = p.n;
    const float* r = p.R[t] + (size_t) c * n;
    float w = 0.0f;
    if (p.apply) w = 2.0f / (1.0f + expf(-p.inj_prev[t][c] / (float) p.hc));
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = r[i];
        if (p.apply) {
            v = fmaf(p.bo[t][i], w, v);
            p.R_out[t][(size_t) c * n + i] = v;
        }
        ss = fmaf(v, v, ss);
    }
    for (int o = kHcWave / 2; o > 0; o >>= 1) ss += __shfl_xor_sync(kHcMask, ss, o, kHcWave);
    if ((threadIdx.x % kHcWave) == 0) red[threadIdx.x / kHcWave] = ss;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int k = 0; k < (int) (blockDim.x / kHcWave); ++k) s += red[k];
        p.rs[t][c] = rsqrtf(s / (float) n + p.eps);
    }
}
__global__ void hc8_norm_kernel(Hc8Gr p) { hc8_norm(p, blockIdx.x, blockIdx.y); }

// DOWN_ROWS rows of [q_down; q_inject] per CTA; a thread takes whole scale groups
template <int ROWS, int TT>
__device__ void hc8_down(const Hc8Gr& p, int blk) {
    __shared__ float red[8][ROWS][TT];
    const int D = p.n * p.hc, gpr = D / G8, nrows = p.lr + p.ninj;
    const int8_t* q[ROWS];
    const uint16_t* s[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int k = min(blk * ROWS + r, nrows - 1);
        if (k < p.lr) { q[r] = p.qd + (size_t) k * D; s[r] = p.sd + (size_t) k * p.sd_row; }
        else { q[r] = p.qi + (size_t) (k - p.lr) * D; s[r] = p.si + (size_t) (k - p.lr) * p.si_row; }
    }
    float acc[ROWS][TT];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[r][t] = 0.0f;
    const bool use_xn = p.xn != nullptr;
    for (int g = threadIdx.x; g < gpr; g += blockDim.x) {
        const int col0 = g * G8, c = col0 / p.n;
        float wq[ROWS][G8];
        float sc[ROWS];
        {
            float wn[G8];
            if (!use_xn) {
                const float4* w4 = reinterpret_cast<const float4*>(p.w_norm + col0);
#pragma unroll
                for (int j = 0; j < G8 / 4; ++j) {
                    const float4 v = w4[j];
                    wn[4 * j] = v.x; wn[4 * j + 1] = v.y; wn[4 * j + 2] = v.z; wn[4 * j + 3] = v.w;
                }
            }
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                const uint4 a = reinterpret_cast<const uint4*>(q[r] + col0)[0];
                const uint4 b = reinterpret_cast<const uint4*>(q[r] + col0)[1];
                const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
                for (int i = 0; i < G8; ++i) wq[r][i] = use_xn ? s8(w[i >> 2], i & 3) : s8(w[i >> 2], i & 3) * wn[i];
                sc[r] = f16f(s[r][g]);
            }
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t < p.T) {
                const float4* x4 = reinterpret_cast<const float4*>(use_xn ? p.xn + (size_t) t * p.n * p.hc + col0
                                                                          : src_of(p, t) + col0);
                float d[ROWS];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) d[r] = 0.0f;
#pragma unroll
                for (int j = 0; j < G8 / 4; ++j) {
                    const float4 v = x4[j];
#pragma unroll
                    for (int r = 0; r < ROWS; ++r) {
                        d[r] = fmaf(wq[r][4 * j], v.x, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 1], v.y, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 2], v.z, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 3], v.w, d[r]);
                    }
                }
                const float rs = p.rs[t][c];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) acc[r][t] = fmaf(sc[r] * rs, d[r], acc[r][t]);
            }
        }
    }
    const int wave = threadIdx.x / kHcWave, lane = threadIdx.x % kHcWave;
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t < p.T) {
                float v = acc[r][t];
                for (int o = kHcWave / 2; o > 0; o >>= 1) v += __shfl_xor_sync(kHcMask, v, o, kHcWave);
                if (lane == 0) red[wave][r][t] = v;
            }
        }
    __syncthreads();
    if (threadIdx.x < ROWS * TT) {
        const int r = threadIdx.x / TT, t = threadIdx.x % TT, k = blk * ROWS + r;
        if (t < p.T && k < nrows) {
            float v = 0.0f;
            for (int w = 0; w < (int) (blockDim.x / kHcWave); ++w) v += red[w][r][t];
            if (k < p.lr) {
                const float x = v / (float) p.hc;
                p.lo[t][k] = x / (1.0f + expf(-x));
            } else {
                p.inj_out[t][k - p.lr] = v;
            }
        }
    }
}
template <int ROWS, int TT, int THREADS>
__global__ void __launch_bounds__(THREADS) hc8_down_kernel(Hc8Gr p) { hc8_down<ROWS, TT>(p, blockIdx.x); }

// one native wave64 per output column d: the hc rows c*n + d, lo staged in shared memory; a lane takes 4-value chunks
template <int TT>
__device__ void hc8_up(const Hc8Gr& p, int blk) {
    const int lr = p.lr;   // lo read from global (L2-resident): the shared copy cost a barrier a block
    const int wave = threadIdx.x / kHcWave, lane = threadIdx.x % kHcWave;
    const int d = blk * (int) (blockDim.x / kHcWave) + wave;
    if (d >= p.n) return;
    const int nch = lr / 4;   // chunks of 4 per row
    float part[MAX_HC][TT];
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
        for (int t = 0; t < TT; ++t) part[c][t] = 0.0f;
    // chunks outermost, all streams inside: lo[t] is loaded once a chunk and used by every stream, where the
    // stream-outer order loaded the same 16 bytes four times
    const uint32_t* qr[MAX_HC];
    const uint16_t* sr[MAX_HC];
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) {
        if (c < p.hc) {
            const size_t row = (size_t) c * p.n + d;
            qr[c] = reinterpret_cast<const uint32_t*>(p.qu + row * lr);
            sr[c] = p.su + row * p.su_row;
        }
    }
#pragma unroll
    for (int j = 0; j < MAX_LR / kHcWave; ++j) {
        const int ch = lane + kHcWave * j;
        if (ch < nch) {
            float4 l[TT];
#pragma unroll
            for (int t = 0; t < TT; ++t)
                if (t < p.T) l[t] = *reinterpret_cast<const float4*>(p.lo[t] + 4 * ch);
            const int sg = ch / (G8 / 4);
#pragma unroll
            for (int c = 0; c < MAX_HC; ++c) {
                if (c < p.hc) {
                    const uint32_t w = qr[c][ch];
                    const float sc = f16f(sr[c][sg]);
                    const float q0 = s8(w, 0), q1 = s8(w, 1), q2 = s8(w, 2), q3 = s8(w, 3);
#pragma unroll
                    for (int t = 0; t < TT; ++t) {
                        if (t < p.T) {
                            float v = q0 * l[t].x;
                            v = fmaf(q1, l[t].y, v);
                            v = fmaf(q2, l[t].z, v);
                            v = fmaf(q3, l[t].w, v);
                            part[c][t] = fmaf(sc, v, part[c][t]);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
        for (int t = 0; t < TT; ++t)
            if (c < p.hc && t < p.T)
                for (int o = kHcWave / 2; o > 0; o >>= 1) part[c][t] += __shfl_xor_sync(kHcMask, part[c][t], o, kHcWave);
#pragma unroll
    for (int t = 0; t < TT; ++t) {
        if (t < p.T && lane == t) {
            const float* src = src_of(p, t);
            float m = 0.0f;
#pragma unroll
            for (int c = 0; c < MAX_HC; ++c) {
                if (c < p.hc) {
                    const size_t i = (size_t) c * p.n + d;
                    const float xn = src[i] * p.w_norm[i] * p.rs[t][c];
                    m = fmaf(xn, 1.0f / (1.0f + expf(-part[c][t])), m);
                }
            }
            p.mixed[t][d] = m / (float) p.hc;
        }
    }
}
template <int TT, int THREADS>
__global__ void __launch_bounds__(THREADS) hc8_up_kernel(Hc8Gr p) { hc8_up<TT>(p, blockIdx.x); }

}  // namespace


namespace {

// Pack four signed activation values into one word for the GFX900 DP4A emulation.
__device__ __forceinline__ int hc8_pack_s8x4(float x0, float x1, float x2, float x3, float scale) {
    if (!(scale > 0.0f)) return 0;
    int packed = 0;
    int8_t* bytes = reinterpret_cast<int8_t*>(&packed);
    bytes[0] = (int8_t) max(-127, min(127, (int) rintf(x0 / scale)));
    bytes[1] = (int8_t) max(-127, min(127, (int) rintf(x1 / scale)));
    bytes[2] = (int8_t) max(-127, min(127, (int) rintf(x2 / scale)));
    bytes[3] = (int8_t) max(-127, min(127, (int) rintf(x3 / scale)));
    return packed;
}

// The activations quantized ONCE a call, not once a row block: each block re-did 32 fmax, a divide and 8 packs per
// group for its own rows, which is twice the work of the dot it feeds.
__global__ void hc8_qact_down_kernel(Hc8Gr p, int gpr) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.T * gpr) return;
    const int t = i / gpr, g = i % gpr, col0 = g * G8;
    const float* x = src_of(p, t) + col0;
    const float* wn = p.w_norm + col0;
    float v[G8], amax = 0.0f;
#pragma unroll
    for (int k = 0; k < G8; ++k) { v[k] = x[k] * wn[k]; amax = fmaxf(amax, fabsf(v[k])); }
    const float sc = amax / 127.0f;
    int* out = const_cast<int*>(p.qxd) + (size_t) i * (G8 / 4);
#pragma unroll
    for (int j = 0; j < G8 / 4; ++j)
        out[j] = hc8_pack_s8x4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3], sc);
    const_cast<float*>(p.sxd)[i] = p.rs[t][col0 / p.n] * sc;
}
__global__ void hc8_qact_up_kernel(Hc8Gr p, int ng) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.T * ng) return;
    const int t = i / ng, g = i % ng;
    const float* l = p.lo[t] + g * G8;
    float v[G8], amax = 0.0f;
#pragma unroll
    for (int k = 0; k < G8; ++k) { v[k] = l[k]; amax = fmaxf(amax, fabsf(v[k])); }
    const float sc = amax / 127.0f;
    int* out = const_cast<int*>(p.qxu) + (size_t) i * (G8 / 4);
#pragma unroll
    for (int j = 0; j < G8 / 4; ++j)
        out[j] = hc8_pack_s8x4(v[4 * j], v[4 * j + 1], v[4 * j + 2], v[4 * j + 3], sc);
    const_cast<float*>(p.sxu)[i] = sc;
}

// Split-K down: a CTA covers RG rows x one slice of the columns, so the token vectors and w_norm of that slice
// are read once per CTA instead of once per row block (the plain kernel re-reads them 162 times: 13 MB of traffic
// for 2.65 MB of weights, which is what its 51 us measure).  Partials go to a raw sum by atomicAdd; the activation
// of the `lr` rows follows in hc8_act_kernel.
template <int RG, int TT>
__device__ void hc8_down_split(const Hc8Gr& p, int rowb, int colb, int ncolb) {
    __shared__ float red[8][RG][TT];
    const int D = p.n * p.hc, nrows = p.lr + p.ninj;
    const int cs = D / ncolb, col0s = colb * cs, gpr = cs / G8;
    const int row0 = rowb * RG;
    const int8_t* q[RG];
    const uint16_t* s[RG];
#pragma unroll
    for (int r = 0; r < RG; ++r) {
        const int k = min(row0 + r, nrows - 1);
        if (k < p.lr) { q[r] = p.qd + (size_t) k * D; s[r] = p.sd + (size_t) k * p.sd_row; }
        else { q[r] = p.qi + (size_t) (k - p.lr) * D; s[r] = p.si + (size_t) (k - p.lr) * p.si_row; }
    }
    float acc[RG][TT];
#pragma unroll
    for (int r = 0; r < RG; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) acc[r][t] = 0.0f;
    for (int g = threadIdx.x; g < gpr; g += blockDim.x) {
        const int col0 = col0s + g * G8, c = col0 / p.n;
        float wn[G8];
        const float4* w4 = reinterpret_cast<const float4*>(p.w_norm + col0);
#pragma unroll
        for (int j = 0; j < G8 / 4; ++j) {
            const float4 v = w4[j];
            wn[4 * j] = v.x; wn[4 * j + 1] = v.y; wn[4 * j + 2] = v.z; wn[4 * j + 3] = v.w;
        }
        float wq[RG][G8], sc[RG];
#pragma unroll
        for (int r = 0; r < RG; ++r) {
            const uint4 a = reinterpret_cast<const uint4*>(q[r] + col0)[0];
            const uint4 b = reinterpret_cast<const uint4*>(q[r] + col0)[1];
            const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
            for (int i = 0; i < G8; ++i) wq[r][i] = s8(w[i >> 2], i & 3) * wn[i];
            sc[r] = f16f(s[r][g + col0s / G8]);
        }
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t < p.T) {
                const float4* x4 = reinterpret_cast<const float4*>(src_of(p, t) + col0);
                float d[RG];
#pragma unroll
                for (int r = 0; r < RG; ++r) d[r] = 0.0f;
#pragma unroll
                for (int j = 0; j < G8 / 4; ++j) {
                    const float4 v = x4[j];
#pragma unroll
                    for (int r = 0; r < RG; ++r) {
                        d[r] = fmaf(wq[r][4 * j], v.x, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 1], v.y, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 2], v.z, d[r]);
                        d[r] = fmaf(wq[r][4 * j + 3], v.w, d[r]);
                    }
                }
                const float rs = p.rs[t][c];
#pragma unroll
                for (int r = 0; r < RG; ++r) acc[r][t] = fmaf(sc[r] * rs, d[r], acc[r][t]);
            }
        }
    }
    const int wave = threadIdx.x / kHcWave, lane = threadIdx.x % kHcWave;
#pragma unroll
    for (int r = 0; r < RG; ++r)
#pragma unroll
        for (int t = 0; t < TT; ++t) {
            if (t < p.T) {
                float v = acc[r][t];
                for (int o = kHcWave / 2; o > 0; o >>= 1) v += __shfl_xor_sync(kHcMask, v, o, kHcWave);
                if (lane == 0) red[wave][r][t] = v;
            }
        }
    __syncthreads();
    if (threadIdx.x < RG * TT) {
        const int r = threadIdx.x / TT, t = threadIdx.x % TT, k = row0 + r;
        if (t < p.T && k < nrows) {
            float v = 0.0f;
            for (int w = 0; w < (int) (blockDim.x / kHcWave); ++w) v += red[w][r][t];
            atomicAdd(k < p.lr ? p.lo[t] + k : p.inj_out[t] + (k - p.lr), v);
        }
    }
}

template <int RG, int TT, int THREADS>
__global__ void __launch_bounds__(THREADS) hc8_down_split_kernel(Hc8Gr p, int ncolb) {
    hc8_down_split<RG, TT>(p, blockIdx.x, blockIdx.y, ncolb);
}

// the raw sums of the first `lr` rows into the activated lo
template <int TT>
__global__ void hc8_act_kernel(Hc8Gr p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.T * p.lr) return;
    const int t = i / p.lr, k = i % p.lr;
    const float x = p.lo[t][k];
    p.lo[t][k] = x / (1.0f + expf(-x));
}

// One CTA per (stream, token). Activations are quantized per 32 values and reused by both rows in the CTA.
template <int ROWS>
__device__ void hc8_down_dp4a(const Hc8Gr& p, int blk) {
    __shared__ float red[8][ROWS][MT];
    const int D = p.n * p.hc, gpr = D / G8, nrows = p.lr + p.ninj;
    const int8_t* q[ROWS];
    const uint16_t* s[ROWS];
    const int* qw[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        const int k = min(blk * ROWS + r, nrows - 1);
        if (k < p.lr) {
            q[r] = p.qd + (size_t) k * D;
            s[r] = p.sd + (size_t) k * p.sd_row;
        } else {
            q[r] = p.qi + (size_t) (k - p.lr) * D;
            s[r] = p.si + (size_t) (k - p.lr) * p.si_row;
        }
        qw[r] = reinterpret_cast<const int*>(q[r]);
    }

    float acc[ROWS][MT];
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) acc[r][t] = 0.0f;

    for (int g = threadIdx.x; g < gpr; g += blockDim.x) {
        const int col0 = g * G8;
        const int c = col0 / p.n;
        float weight_scale[ROWS];
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            qw[r] = reinterpret_cast<const int*>(q[r] + col0);
            weight_scale[r] = f16f(s[r][g]);
        }

#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T) {
                const int* qx = p.qxd + (size_t) (t * gpr + g) * (G8 / 4);
                const float stream_scale = p.sxd[t * gpr + g];
#pragma unroll
                for (int r = 0; r < ROWS; ++r) {
                    int dot = 0;
#pragma unroll
                    for (int j = 0; j < G8 / 4; ++j) dot = dp4a(qw[r][j], qx[j], dot);
                    acc[r][t] = fmaf(weight_scale[r] * stream_scale, (float) dot, acc[r][t]);
                }
            }
        }
    }

    const int wave = threadIdx.x / kHcWave, lane = threadIdx.x % kHcWave;
#pragma unroll
    for (int r = 0; r < ROWS; ++r)
#pragma unroll
        for (int t = 0; t < MT; ++t) {
            if (t < p.T) {
                float v = acc[r][t];
                for (int o = kHcWave / 2; o > 0; o >>= 1) v += __shfl_xor_sync(kHcMask, v, o, kHcWave);
                if (lane == 0) red[wave][r][t] = v;
            }
        }
    __syncthreads();
    if (threadIdx.x < ROWS * MT) {
        const int r = threadIdx.x / MT, t = threadIdx.x % MT, k = blk * ROWS + r;
        if (t < p.T && k < nrows) {
            float v = 0.0f;
            for (int w = 0; w < (int) (blockDim.x / kHcWave); ++w) v += red[w][r][t];
            if (k < p.lr) {
                const float x = v / (float) p.hc;
                p.lo[t][k] = x / (1.0f + expf(-x));
            } else {
                p.inj_out[t][k - p.lr] = v;
            }
        }
    }
}
template <int ROWS>
__global__ void __launch_bounds__(64) hc8_down_dp4a_kernel(Hc8Gr p) { hc8_down_dp4a<ROWS>(p, blockIdx.x); }

// The 64-lane wave is split into eight independent 8-lane groups. Each group quantizes 32 lo values,
// then reuses that activation pack against all hyper-connection streams for the current output column.
__device__ void hc8_up_dp4a(const Hc8Gr& p, int blk) {
    const int lr = p.lr;   // lo is read pre-quantized (hc8_qact_up_kernel), not staged here

    const int lane = threadIdx.x % kHcWave;
    const int wave = threadIdx.x / kHcWave;
    const int d = blk * (int) (blockDim.x / kHcWave) + wave;
    if (d >= p.n) return;

    const int nch = lr / 4;
    float part[MAX_HC][MT];
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
        for (int t = 0; t < MT; ++t) part[c][t] = 0.0f;

    const int ng = lr / G8;
    // the streams' row pointers once, not per (token, chunk, stream): row * lr is a 64-bit multiply in the
    // innermost loop otherwise
    const int* qr[MAX_HC];
    const uint16_t* sr[MAX_HC];
#pragma unroll
    for (int c = 0; c < MAX_HC; ++c) {
        if (c < p.hc) {
            const size_t row = (size_t) c * p.n + d;
            qr[c] = reinterpret_cast<const int*>(p.qu + row * lr);
            sr[c] = p.su + row * p.su_row;
        }
    }
    // chunks outermost, tokens inside: the weight word and the scale of a chunk are loaded once and used by every
    // token of the window instead of being re-read a token at a time
#pragma unroll
    for (int j = 0; j < MAX_LR / kHcWave; ++j) {
        const int ch = lane + kHcWave * j;
        if (ch < nch) {
            const int g = ch >> 3, k = ch & 7;
            int wq[MAX_HC];
            float ws[MAX_HC];
#pragma unroll
            for (int c = 0; c < MAX_HC; ++c) {
                if (c < p.hc) {
                    wq[c] = qr[c][ch];
                    ws[c] = f16f(sr[c][g]);
                }
            }
#pragma unroll
            for (int t = 0; t < MT; ++t) {
                if (t < p.T) {
                    const int qx = p.qxu[(size_t) (t * ng + g) * (G8 / 4) + k];
                    const float act = p.sxu[t * ng + g];
#pragma unroll
                    for (int c = 0; c < MAX_HC; ++c)
                        if (c < p.hc) part[c][t] = fmaf(ws[c] * act, (float) dp4a(wq[c], qx, 0), part[c][t]);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < MAX_HC; ++c)
#pragma unroll
        for (int t = 0; t < MT; ++t)
            if (c < p.hc && t < p.T)
                for (int o = kHcWave / 2; o > 0; o >>= 1)
                    part[c][t] += __shfl_xor_sync(kHcMask, part[c][t], o, kHcWave);

#pragma unroll
    for (int t = 0; t < MT; ++t) {
        if (t < p.T && lane == t) {
            const float* src = src_of(p, t);
            float m = 0.0f;
#pragma unroll
            for (int c = 0; c < MAX_HC; ++c) {
                if (c < p.hc) {
                    const size_t i = (size_t) c * p.n + d;
                    const float xn = src[i] * p.w_norm[i] * p.rs[t][c];
                    m = fmaf(xn, 1.0f / (1.0f + expf(-part[c][t])), m);
                }
            }
            p.mixed[t][d] = m / (float) p.hc;
        }
    }
}
__global__ void __launch_bounds__(512) hc8_up_dp4a_kernel(Hc8Gr p) { hc8_up_dp4a(p, blockIdx.x); }

// launch-geometry knobs for the sweep (read once; the defaults are the constants above)
int hc8_knob(const char* name, int def) {
    static std::mutex mu;
    static std::unordered_map<const char*, int> cache;
    std::lock_guard<std::mutex> lk(mu);
    const auto it = cache.find(name);
    if (it != cache.end()) return it->second;
    const char* v = std::getenv(name);
    const int out = v != nullptr && *v != 0 ? std::atoi(v) : def;
    cache[name] = out;
    return out;
}

bool hc8_dp4a_enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("BASALT_HC8_DP4A");
        return value != nullptr && (value[0] == '1' || value[0] == 't' || value[0] == 'T' ||
                                    value[0] == 'y' || value[0] == 'Y');
    }();
    return enabled;
}

}  // namespace

// The 1-token up kernel as a Triton-compiled HSACO (tools/triton_hc8.py; the blob is checked in).  Loaded once a
// device; false when the module or its function does not load (the HIP kernel then runs).
bool hc8_up_triton_t1(const Hc8Gr& p, hipStream_t st) {
    static hipModule_t mod[16] = {};
    static hipFunction_t fn[16] = {};
    static bool tried[16] = {};
    int dev = 0;
    (void) hipGetDevice(&dev);
    if (dev < 0 || dev >= 16) return false;
    if (!tried[dev]) {
        tried[dev] = true;
        void* scratch = nullptr;
        (void) hipModuleLoadData(&mod[dev], hc8_triton_up_t1::kBlob);
        if (mod[dev] != nullptr) (void) hipModuleGetFunction(&fn[dev], mod[dev], hc8_triton_up_t1::kName);
        (void) scratch;
        if (fn[dev] == nullptr) {
            (void) hipGetLastError();
            basalt::log::error("basalt hc8", "the Triton up kernel did not load; the HIP one runs");
        }
    }
    if (fn[dev] == nullptr) return false;
    const int8_t* qu = p.qu;
    const uint16_t* su = p.su;
    const float* lo = p.lo[0];
    const float* xs = p.apply ? p.R_out[0] : p.R[0];
    const float* wn = p.w_norm;
    const float* rs = p.rs[0];
    float* out = p.mixed[0];
    int n = p.n, lr = p.lr, srow = p.su_row;
    // Triton 3.x appends two scratch pointers (both sizes 0 here)
    void* scratch1 = nullptr, *scratch2 = nullptr;
    void* args[12] = {&qu, &su, &lo, &xs, &wn, &rs, &out, &n, &lr, &srow, &scratch1, &scratch2};
    const unsigned block = (unsigned) (64 * hc8_triton_up_t1::kNumWarps);
    const hipError_t e = hipModuleLaunchKernel(fn[dev], (unsigned) p.n, 1, 1, block, 1, 1,
                                               (unsigned) hc8_triton_up_t1::kShared, st, args, nullptr);
    if (e != hipSuccess) {
        basalt::log::error("basalt hc8", "Triton up kernel: %s", hipGetErrorString(e));
        return false;
    }
    return true;
}

bool hc8_gr_read_multi(const FusedGrArgs* a, int n_tok, int64_t n_embd, int64_t hc, void* stream) {
    if (!hc8_enabled() || n_tok < 1 || a == nullptr) return false;
    Hc8View vd, vu, vi;
    if (!hc8_view(a[0].w_down, vd)) return false;
    const bool inj = a[0].w_inject != nullptr;
    const int64_t D = n_embd * hc;
    const bool have = hc8_view(a[0].w_up, vu) && (!inj || hc8_view(a[0].w_inject, vi));
    if (!have) {
        if (vd.owned || vu.owned) {
            basalt::log::error("basalt", "hc8_gr_read: a read's matrices are not all 8-bit copies");
            std::exit(1);
        }
        return false;
    }
    if (n_tok > MT || hc < 1 || hc > MAX_HC || vd.cols != D || vu.rows != D || vu.cols != vd.rows || vd.rows > MAX_LR ||
        (inj && (vi.rows != hc || vi.cols != D)) || n_embd % G8 != 0) {
        basalt::log::error("basalt", "hc8_gr_read: unsupported geometry (%d tokens, n_embd %lld, hc %lld, lr %d)", n_tok,
                     (long long) n_embd, (long long) hc, vd.rows);
        std::exit(1);
    }
    Hc8Gr p{};
    for (int t = 0; t < n_tok; ++t) {
        const FusedGrArgs& x = a[t];
        if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || (inj && !x.inject_out) || x.apply != a[0].apply ||
            (x.apply && (!x.bo_prev || !x.inj_prev || !x.R_out)) || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm) {
            basalt::log::error("basalt", "hc8_gr_read: invalid arguments for token %d", t);
            std::exit(1);
        }
        p.R[t] = x.R; p.R_out[t] = x.R_out; p.bo[t] = x.bo_prev; p.inj_prev[t] = x.inj_prev;
        p.lo[t] = x.lo; p.rs[t] = x.rs; p.inj_out[t] = x.inject_out; p.mixed[t] = x.mixed;
    }
    p.w_norm = a[0].w_norm;
    p.qd = vd.q; p.sd = vd.s; p.sd_row = vd.srow;
    p.qu = vu.q; p.su = vu.s; p.su_row = vu.srow;
    if (inj) { p.qi = vi.q; p.si = vi.s; p.si_row = vi.srow; }
    p.T = n_tok; p.n = (int) n_embd; p.hc = (int) hc; p.lr = vd.rows; p.ninj = inj ? (int) hc : 0;
    p.apply = a[0].apply; p.eps = a[0].eps;
    hipStream_t st = (hipStream_t) stream;
    p.xn = nullptr;
    if (hc8_knob("BASALT_HC8_XN", 0) != 0) {   // measured level (95.3/166/393 against 96.2/163/400)
        const size_t Dn = (size_t) n_tok * (size_t) D;
        static float* xnb[16] = {};
        static size_t xnc[16] = {};
        int dev0 = 0;
        (void) hipGetDevice(&dev0);
        if (dev0 >= 0 && dev0 < 16) {
            if (xnc[dev0] < Dn) {
                if (xnb[dev0] != nullptr) (void) hipFree(xnb[dev0]);
                xnb[dev0] = nullptr;
                xnc[dev0] = 0;
                if (hipMalloc((void**) &xnb[dev0], Dn * 4) == hipSuccess) xnc[dev0] = Dn;
                else (void) hipGetLastError();
            }
            if (xnb[dev0] != nullptr) p.xn = xnb[dev0];
        }
    }
    const bool prof = hc8_knob("BASALT_HC8_TIMING", 0) != 0;
    hipEvent_t en0 = nullptr, en1 = nullptr;
    if (prof) { (void) hipEventCreate(&en0); (void) hipEventCreate(&en1); (void) hipEventRecord(en0, st); }
    hc8_norm_kernel<<<dim3((unsigned) hc, (unsigned) n_tok), 256, 0, st>>>(p);
    if (p.xn != nullptr)
        hc8_xn_kernel<<<(unsigned) ((D + 255) / 256), 256, 0, st>>>(p, (int) D);
    if (prof) { (void) hipEventRecord(en1, st); }

    const bool dp4a_requested = hc8_dp4a_enabled();
    const bool use_dp4a = dp4a_requested && (p.n % G8 == 0) && (p.lr % G8 == 0);
    if (dp4a_requested && !use_dp4a) {
        basalt::log::error("basalt", "hc8_gr_read: DP4A path needs n_embd and lr divisible by %d; using float HC8 reader", G8);
    }
    bool dp4a_ok = use_dp4a;
    int qact_groups[2] = {0, 0}, qact_gpr = 0, qact_ng = 0;
    if (use_dp4a) {
        // the activations quantized once a call: [T][gpr] groups of 32 for down, [T][lr/32] for up
        const int gpr = (int) (D / G8), ng = (int) (p.lr / G8);
        const size_t nd = (size_t) n_tok * (size_t) gpr, nu = (size_t) n_tok * (size_t) ng;
        const size_t ints = (nd + nu) * (G8 / 4), flts = nd + nu;
        static int* qi[16] = {};
        static float* sf[16] = {};
        static size_t ci[16] = {}, cf[16] = {};
        int dev = 0;
        (void) hipGetDevice(&dev);
        if (dev >= 0 && dev < 16) {
            if (ci[dev] < ints) {
                if (qi[dev] != nullptr) (void) hipFree(qi[dev]);
                qi[dev] = nullptr;
                ci[dev] = 0;
                if (hipMalloc((void**) &qi[dev], ints * 4) == hipSuccess) ci[dev] = ints;
                else (void) hipGetLastError();
            }
            if (cf[dev] < flts) {
                if (sf[dev] != nullptr) (void) hipFree(sf[dev]);
                sf[dev] = nullptr;
                cf[dev] = 0;
                if (hipMalloc((void**) &sf[dev], flts * 4) == hipSuccess) cf[dev] = flts;
                else (void) hipGetLastError();
            }
        }
        if (dev >= 0 && dev < 16 && qi[dev] != nullptr && sf[dev] != nullptr) {
            p.qxd = qi[dev];
            p.qxu = qi[dev] + nd * (G8 / 4);
            p.sxd = sf[dev];
            p.sxu = sf[dev] + nd;
            qact_groups[0] = (int) nd;
            qact_groups[1] = (int) nu;
            qact_gpr = gpr;
            qact_ng = ng;
        } else {
            basalt::log::error("basalt", "hc8_gr_read: no scratch for the DP4A activations; float reader");
            dp4a_ok = false;
        }
    }
    const int dth = hc8_knob("BASALT_HC8_DTHREADS", DOWN_THREADS);
    const int drows = hc8_knob("BASALT_HC8_DROWS", DOWN_ROWS);
    auto down_launch = [&](bool dp4a) {
        const unsigned g = (unsigned) ((p.lr + p.ninj + drows - 1) / drows);
        if (dp4a) {
            switch (drows) {
            case 1: hc8_down_dp4a_kernel<1><<<g, (unsigned) dth, 0, st>>>(p); break;
            case 2: hc8_down_dp4a_kernel<2><<<g, (unsigned) dth, 0, st>>>(p); break;
            case 4: hc8_down_dp4a_kernel<4><<<g, (unsigned) dth, 0, st>>>(p); break;
            default: hc8_down_dp4a_kernel<8><<<g, (unsigned) dth, 0, st>>>(p); break;
            }
            return;
        }
        const int ncolb = hc8_knob("BASALT_HC8_SPLIT", 1);
        if (ncolb > 1 && (p.n * p.hc) % (ncolb * G8) == 0) {
            // split-K: zero the raw sums, RG rows x one column slice a CTA, then the activation of the lr rows
            for (int t = 0; t < n_tok; ++t) {
                (void) hipMemsetAsync(p.lo[t], 0, (size_t) p.lr * 4, st);
                if (p.ninj > 0) (void) hipMemsetAsync(p.inj_out[t], 0, (size_t) p.ninj * 4, st);
            }
            const int rg = 4;
            const unsigned gy = (unsigned) ncolb, gx = (unsigned) ((p.lr + p.ninj + rg - 1) / rg);
            auto go = [&](auto tag) {
                constexpr int TT = decltype(tag)::value;
                hc8_down_split_kernel<rg, TT, 64><<<dim3(gx, gy), 64, 0, st>>>(p, ncolb);
                const int n = n_tok * p.lr;
                hc8_act_kernel<TT><<<(unsigned) ((n + 255) / 256), 256, 0, st>>>(p);
            };
            switch (n_tok) {
            case 1: go(std::integral_constant<int, 1>{}); break;
            case 2: go(std::integral_constant<int, 2>{}); break;
            case 3: go(std::integral_constant<int, 3>{}); break;
            case 4: go(std::integral_constant<int, 4>{}); break;
            default: go(std::integral_constant<int, MT>{}); break;
            }
            return;
        }
        // the token count is a template parameter: MT = 8 loops with dead branches cost registers and time at T = 1..4
        auto go = [&](auto tag) {
            constexpr int TT = decltype(tag)::value;
            auto go2 = [&](auto t2) {
                constexpr int TH = decltype(t2)::value;
                switch (drows) {
                case 1: hc8_down_kernel<1, TT, TH><<<g, (unsigned) TH, 0, st>>>(p); break;
                case 2: hc8_down_kernel<2, TT, TH><<<g, (unsigned) TH, 0, st>>>(p); break;
                case 4: hc8_down_kernel<4, TT, TH><<<g, (unsigned) TH, 0, st>>>(p); break;
                default: hc8_down_kernel<8, TT, TH><<<g, (unsigned) TH, 0, st>>>(p); break;
                }
            };
            switch (dth) {
            case 64: go2(std::integral_constant<int, 64>{}); break;
            case 128: go2(std::integral_constant<int, 128>{}); break;
            case 256: go2(std::integral_constant<int, 256>{}); break;
            default: go2(std::integral_constant<int, 512>{}); break;
            }
        };
        switch (n_tok) {
        case 1: go(std::integral_constant<int, 1>{}); break;
        case 2: go(std::integral_constant<int, 2>{}); break;
        case 3: go(std::integral_constant<int, 3>{}); break;
        case 4: go(std::integral_constant<int, 4>{}); break;
        default: go(std::integral_constant<int, MT>{}); break;
        }
    };
    auto up_launch = [&] {
        auto up = [&](auto tag) {
            constexpr int TT = decltype(tag)::value;
            auto up2 = [&](auto t2) {
                constexpr int TH = decltype(t2)::value;
                if constexpr (TT == 1) {
                    // off by default: measured equal to the HIP kernel in the cold read (44.9 against 44.4 us) and
                    // it breaks the bitwise token independence (T = 1 would take Triton, T = 8 the HIP kernel)
                    const char* e = std::getenv("BASALT_HC8_TRITON");
                    static const bool tri = e != nullptr && std::atoi(e) != 0;
                    if (tri && hc8_up_triton_t1(p, st)) return;
                }
                const unsigned ug = (unsigned) ((n_embd + (TH / kHcWave) - 1) / (TH / kHcWave));
                hc8_up_kernel<TT, TH><<<ug, (unsigned) TH, 0, st>>>(p);
            };
            // 128 threads (2 waves) at 1-2 tokens, 512 at 3+: swept T1 120/155 us, T8 594/423 us
            const char* env_uth = std::getenv("BASALT_HC8_UTHREADS");   // no cache: the default depends on TT
            const int pick = env_uth != nullptr && *env_uth != 0 ? std::atoi(env_uth) : (TT <= 2 ? 128 : 512);
            switch (pick) {
            case 128: up2(std::integral_constant<int, 128>{}); break;
            case 256: up2(std::integral_constant<int, 256>{}); break;
            default: up2(std::integral_constant<int, 512>{}); break;
            }
        };
        switch (n_tok) {
        case 1: up(std::integral_constant<int, 1>{}); break;
        case 2: up(std::integral_constant<int, 2>{}); break;
        case 3: up(std::integral_constant<int, 3>{}); break;
        case 4: up(std::integral_constant<int, 4>{}); break;
        default: up(std::integral_constant<int, MT>{}); break;
        }
    };
    if (dp4a_ok) {
        const unsigned tb = 256;
        hc8_qact_down_kernel<<<(unsigned) ((qact_groups[0] + (int) tb - 1) / (int) tb), tb, 0, st>>>(p, qact_gpr);
        down_launch(true);
        // after the down kernel wrote lo, before up reads it
        hc8_qact_up_kernel<<<(unsigned) ((qact_groups[1] + (int) tb - 1) / (int) tb), tb, 0, st>>>(p, qact_ng);
        const int uth = UP_THREADS;
        const unsigned ug = (unsigned) ((n_embd + (uth / kHcWave) - 1) / (uth / kHcWave));
        hc8_up_dp4a_kernel<<<ug, (unsigned) uth, 0, st>>>(p);
    } else if (hc8_knob("BASALT_HC8_TIMING", 0) != 0) {
        hipEvent_t e1, e2, e3;
        (void) hipEventCreate(&e1); (void) hipEventCreate(&e2); (void) hipEventCreate(&e3);
        (void) hipEventRecord(e1, st);
        down_launch(false);
        (void) hipEventRecord(e2, st);
        up_launch();
        (void) hipEventRecord(e3, st);
        (void) hipEventSynchronize(e3);
        float d = 0, u = 0, nm = 0;
        (void) hipEventElapsedTime(&d, e1, e2);
        (void) hipEventElapsedTime(&u, e2, e3);
        if (prof) (void) hipEventElapsedTime(&nm, en0, en1);
        basalt::log::info("basalt hc8", "read T=%d: norm %.1f us, down %.1f us, up %.1f us", n_tok, nm * 1000.0,
                          d * 1000.0, u * 1000.0);
        if (prof) { (void) hipEventDestroy(en0); (void) hipEventDestroy(en1); }
        (void) hipEventDestroy(e1); (void) hipEventDestroy(e2); (void) hipEventDestroy(e3);
    } else {
        down_launch(false);
        up_launch();
    }
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        basalt::log::error("basalt", "hc8_gr_read: %s", hipGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace basalt::kernels
