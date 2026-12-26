// src/models/museglimmer/kernels/attn.cu - see include/basalt/models/museglimmer/kernels.hpp.
//
// Causal attention of Muse Glimmer's shape: 32 query heads over 2 key/value heads of 128 values, row t at position
// pos0 + t seeing [max(0, pos_t - window + 1), pos_t], position p in cache cell p % cap (a sliding layer's ring of its
// window, a global layer's whole context).  One native Wave64 per (head, row block): every lane holds two of the head's
// 128 values (lane and lane + 64), so a key row is one coalesced 128-byte read per half and the dot products reduce
// over the wave with six shuffles.  The shared gqa_decode_attn / gqa_window_attn take at most 8 query heads per KV
// head (GMAX) and head width 256 for the decode form; this model has 16 per KV head, so its own kernels live here.
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/models/museglimmer/shape.hpp"

#include "basalt/kernels/hip_ops.hpp"
#include "basalt/kernels/pdl.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::models::museglimmer {
namespace {

constexpr int kWave = 64;          // GFX900 is wave64: lane l holds dims l and l + 64
constexpr unsigned long long kMask = 0xffffffffffffffffull;
constexpr int kMaxSplits = 8;      // decode: a long context is split over at most this many blocks a head
constexpr int kRowsPerBlock = 8;   // prompt: query rows one block of one head serves together (one key read each)

void check(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        basalt::log::error("basalt", "museglimmer %s: %s", what, hipGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = kWave / 2; o > 0; o >>= 1) v += __shfl_xor_sync(kMask, v, o, kWave);
    return v;
}

__device__ __forceinline__ float half_at(const uint16_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}

// ---- decode: one block per (head, row, split); the partials merge in a second launch when the head is split
// work: [T][kHeads][splits][kHeadDim + 2] (the head's 128 partial accumulators, then its max and sum)
__global__ void __launch_bounds__(64) attn_decode_kernel(const float* __restrict__ q,
                                                         const uint16_t* __restrict__ k_cache,
                                                         const uint16_t* __restrict__ v_cache, int64_t pos0, int T,
                                                         int64_t window, int64_t cap, int splits,
                                                         float* __restrict__ work, float* __restrict__ out) {
    basalt::kernels::pdl_wait();
    const int lane = (int) threadIdx.x;
    const int h = (int) blockIdx.x, t = (int) blockIdx.y, s = (int) blockIdx.z;
    const int kvh = h / (kHeads / kKvHeads);
    const int64_t pos = pos0 + t;
    const int64_t lo = max((int64_t) 0, pos - window + 1), hi = pos + 1;
    const int64_t per = (hi - lo + splits - 1) / splits;
    const int64_t b = lo + per * s, e = min(hi, b + per);
    const float* qr = q + ((int64_t) t * kHeads + h) * kHeadDim;
    const float q0 = qr[lane], q1 = qr[lane + 64];
    float m = -INFINITY, l = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int64_t p = b; p < e; ++p) {
        const int64_t cell = p % cap;
        const int64_t at = (cell * kKvHeads + kvh) * kHeadDim;
        const float dot = wave_sum(q0 * half_at(k_cache + at + lane) + q1 * half_at(k_cache + at + lane + 64));
        const float sc = dot * kAttnScale;
        const float mn = fmaxf(m, sc);
        const float corr = expf(m - mn), w = expf(sc - mn);
        l = l * corr + w;
        a0 = a0 * corr + w * half_at(v_cache + at + lane);
        a1 = a1 * corr + w * half_at(v_cache + at + lane + 64);
        m = mn;
    }
    if (splits == 1) {
        float* o = out + ((int64_t) t * kHeads + h) * kHeadDim;
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        o[lane] = a0 * inv;
        o[lane + 64] = a1 * inv;
        return;
    }
    float* wp = work + (((int64_t) t * kHeads + h) * splits + s) * (kHeadDim + 2);
    wp[lane] = a0;
    wp[lane + 64] = a1;
    if (lane == 0) {
        wp[kHeadDim] = m;
        wp[kHeadDim + 1] = l;
    }
}

// Merge of the decode head's partials: one wave per (head, row).
__global__ void __launch_bounds__(64) attn_decode_merge_kernel(const float* __restrict__ work, int splits, int T,
                                                               float* __restrict__ out) {
    basalt::kernels::pdl_wait();
    const int lane = (int) threadIdx.x;
    const int h = (int) blockIdx.x, t = (int) blockIdx.y;
    const int64_t base = ((int64_t) t * kHeads + h) * splits * (kHeadDim + 2);
    float m = -INFINITY;
    for (int s = 0; s < splits; ++s) {
        const float* wp = work + base + (int64_t) s * (kHeadDim + 2);
        if (wp[kHeadDim + 1] > 0.0f) m = fmaxf(m, wp[kHeadDim]);
    }
    float l = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float* wp = work + base + (int64_t) s * (kHeadDim + 2);
        if (wp[kHeadDim + 1] <= 0.0f) continue;
        const float k = expf(wp[kHeadDim] - m);
        l += wp[kHeadDim + 1] * k;
        a0 += wp[lane] * k;
        a1 += wp[lane + 64] * k;
    }
    float* o = out + ((int64_t) t * kHeads + h) * kHeadDim;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    o[lane] = a0 * inv;
    o[lane + 64] = a1 * inv;
}

// ---- prompt: one block per (head, block of up to kRowsPerBlock rows); the key row is read once for all its rows
__global__ void __launch_bounds__(64) attn_prompt_kernel(const float* __restrict__ q,
                                                         const uint16_t* __restrict__ k_cache,
                                                         const uint16_t* __restrict__ v_cache, int64_t pos0, int T,
                                                         int64_t window, int64_t cap, float* __restrict__ out) {
    basalt::kernels::pdl_wait();
    const int lane = (int) threadIdx.x;
    const int h = (int) blockIdx.x;
    const int t0 = (int) blockIdx.y * kRowsPerBlock;
    const int kvh = h / (kHeads / kKvHeads);
    const int nrows = min(kRowsPerBlock, T - t0);
    float q0[kRowsPerBlock], q1[kRowsPerBlock];
    float m[kRowsPerBlock], l[kRowsPerBlock], a0[kRowsPerBlock], a1[kRowsPerBlock];
    for (int r = 0; r < kRowsPerBlock; ++r) {
        m[r] = -INFINITY;
        l[r] = a0[r] = a1[r] = 0.0f;
        if (r >= nrows) {
            q0[r] = q1[r] = 0.0f;
            continue;
        }
        const float* qr = q + ((int64_t) (t0 + r) * kHeads + h) * kHeadDim;
        q0[r] = qr[lane];
        q1[r] = qr[lane + 64];
    }
    // row r at position pos0 + t0 + r: its first key is max(0, pos - window + 1), its last is pos
    const int64_t lo = max((int64_t) 0, pos0 + t0 - window + 1);
    const int64_t hi = pos0 + t0 + nrows;
    for (int64_t p = lo; p < hi; ++p) {
        const int64_t cell = p % cap;
        const int64_t at = (cell * kKvHeads + kvh) * kHeadDim;
        const float k0 = half_at(k_cache + at + lane), k1 = half_at(k_cache + at + lane + 64);
        const float v0 = half_at(v_cache + at + lane), v1 = half_at(v_cache + at + lane + 64);
        for (int r = 0; r < nrows; ++r) {
            const int64_t pos = pos0 + t0 + r;
            if (p > pos || p < pos - window + 1) continue;   // causal, and inside the row's own window
            const float sc = wave_sum(q0[r] * k0 + q1[r] * k1) * kAttnScale;
            const float mn = fmaxf(m[r], sc);
            const float corr = expf(m[r] - mn), w = expf(sc - mn);
            l[r] = l[r] * corr + w;
            a0[r] = a0[r] * corr + w * v0;
            a1[r] = a1[r] * corr + w * v1;
            m[r] = mn;
        }
    }
    for (int r = 0; r < nrows; ++r) {
        float* o = out + ((int64_t) (t0 + r) * kHeads + h) * kHeadDim;
        const float inv = l[r] > 0.0f ? 1.0f / l[r] : 0.0f;
        o[lane] = a0[r] * inv;
        o[lane + 64] = a1[r] * inv;
    }
}

int splits_for(int64_t span) { return span <= 1536 ? 1 : (int) std::min<int64_t>(kMaxSplits, (span + 1023) / 1024); }

}  // namespace

int64_t decode_work_floats(int T) { return (int64_t) T * kHeads * kMaxSplits * (kHeadDim + 2); }

int64_t prompt_work_floats(int) { return 0; }

void attn_decode(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int64_t pos0, int T, int64_t window,
                 int64_t cap, float* work, float* out, void* stream) {
    if (T <= 0) return;
    int64_t span = 0;
    for (int t = 0; t < T; ++t) {
        const int64_t pos = pos0 + t;
        span = std::max(span, std::min<int64_t>(pos + 1, window));
    }
    const int splits = splits_for(span);
    const hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    basalt::kernels::launch_pdl(attn_decode_kernel, dim3(kHeads, (unsigned) T, (unsigned) splits), dim3(64), 0, st, q,
                                k_cache, v_cache, pos0, T, window, cap, splits, work, out);
    if (splits > 1)
        basalt::kernels::launch_pdl(attn_decode_merge_kernel, dim3(kHeads, (unsigned) T), dim3(64), 0, st, work, splits,
                                    T, out);
    check("attn_decode");
}

void attn_prompt(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int64_t pos0, int T, int64_t window,
                 int64_t cap, float* /*work*/, float* out, void* stream) {
    if (T <= 0) return;
    const int row_blocks = (T + kRowsPerBlock - 1) / kRowsPerBlock;
    basalt::kernels::launch_pdl(attn_prompt_kernel, dim3(kHeads, (unsigned) row_blocks), dim3(64), 0,
                                reinterpret_cast<hipStream_t>(stream), q, k_cache, v_cache, pos0, T, window, cap, out);
    check("attn_prompt");
}

}  // namespace basalt::models::museglimmer
