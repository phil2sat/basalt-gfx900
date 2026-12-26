// src/models/museglimmer/kernels/attn.cu - see include/basalt/models/museglimmer/kernels.hpp.
//
// Causal attention of Muse Glimmer's shape: 32 query heads over 2 key/value heads of 128 values, row t at position
// pos0 + t seeing [max(0, pos_t - window + 1), pos_t], position p in cache cell p % cap (a sliding layer's ring of its
// window, a global layer's whole context).  The shared gqa_decode_attn / gqa_window_attn take at most 8 query heads per
// KV head (GMAX) and head width 256 for the decode form; this model has 16 per KV head, so its own kernels live here.
//
// One native Wave64 per (group of 4 query heads sharing a KV head, row, key split): lane l holds the head's dims 2l and
// 2l + 1, so a key row is one 32-bit half2 load a lane (256 contiguous bytes a wave), and the 16 query heads of a KV
// head read the KV rows four at a time instead of sixteen.  The decode loop takes four keys a step: their dots reduce
// over the wave as four independent shuffle chains, and the two exp() of the online softmax run on exp2f.
#include "basalt/models/museglimmer/kernels/attn.hpp"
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

constexpr int kWave = 64;             // GFX900 is wave64
constexpr unsigned long long kMask = 0xffffffffffffffffull;
constexpr int kHeadGroup = 4;         // query heads one decode block serves over one KV head
constexpr int kGroups = kHeads / kHeadGroup;
constexpr int kMaxSplits = 128;        // decode: a long context is split over at most this many blocks per group
constexpr int kRowsPerBlock = 8;      // prompt: query rows one block of one head serves together
constexpr float kLog2e = 1.4426950408889634f;

void check(const char* what) {
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        basalt::log::error("basalt", "museglimmer %s: %s", what, hipGetErrorString(e));
        std::exit(1);
    }
}

// dims 2*lane and 2*lane + 1 of a row (4-byte aligned: a half2)
__device__ __forceinline__ float2 pair_at(const uint16_t* p) {
    return __half22float2(*reinterpret_cast<const __half2*>(p));
}
__device__ __forceinline__ int64_t cell_of(int64_t p, int64_t cap, int64_t cap_mask) {
    return cap_mask >= 0 ? (p & cap_mask) : p % cap;
}
// THE KV POOLS ARE QWEN4EXP'S PAGED ONES: [page][kv_head][page_size][head_dim], the page table mapping a cell's
// logical page to its physical page (the identity while every page is resident, and a moved page when the elastic
// arena grows or a streamed layer swaps it in).  Reading a key therefore goes table -> page -> row, exactly as
// qsa.cu's own readers do; the ring is only the CELL's modulo of the position.
__device__ __forceinline__ int64_t kv_row(const int32_t* __restrict__ table, int64_t cell, int page_size, int kvh) {
    const int64_t page = table != nullptr ? (int64_t) table[cell / page_size] : cell / page_size;
    return (page * kKvHeads + kvh) * page_size + (cell % page_size);
}
__device__ __forceinline__ float exp_fast(float x) { return exp2f(x * kLog2e); }

// ---- decode: one block per (group, row, split); the partials merge in a second launch when the keys are split
// work: [T][kHeads][splits][kHeadDim + 2] (the head's 128 partial accumulators, then its max and sum)
__global__ void __launch_bounds__(64) attn_decode_kernel(const float* __restrict__ q,
                                                         const uint16_t* __restrict__ k_cache,
                                                         const uint16_t* __restrict__ v_cache,
                                                         const int32_t* __restrict__ pos_dev,
                                                         const int32_t* __restrict__ k_table,
                                                         const int32_t* __restrict__ v_table, int page_size, int T,
                                                         int64_t window, int64_t cap, int64_t cap_mask, int splits,
                                                         float* __restrict__ work, float* __restrict__ out) {
    basalt::kernels::pdl_wait();
    const int64_t pos0 = (int64_t) pos_dev[0];   // per token: a captured graph must not bake the position
    const int lane = (int) threadIdx.x;
    const int group = (int) blockIdx.x;
    const int t = (int) blockIdx.y, s = (int) blockIdx.z;
    const int kvh = group / (kGroups / kKvHeads);
    const int h0 = group * kHeadGroup;
    const int64_t pos = pos0 + t;
    const int64_t lo = max((int64_t) 0, pos - window + 1), hi = pos + 1;
    const int64_t per = (hi - lo + splits - 1) / splits;
    const int64_t b = lo + per * s, e = min(hi, b + per);
    float q0[kHeadGroup], q1[kHeadGroup];
    float m[kHeadGroup], l[kHeadGroup], a0[kHeadGroup], a1[kHeadGroup];
#pragma unroll
    for (int h = 0; h < kHeadGroup; ++h) {
        const float* qr = q + ((int64_t) t * kHeads + h0 + h) * kHeadDim + 2 * lane;
        q0[h] = qr[0];
        q1[h] = qr[1];
        m[h] = -INFINITY;
        l[h] = a0[h] = a1[h] = 0.0f;
    }
    for (int64_t p = b; p < e; p += 4) {
        const int n = (int) min((int64_t) 4, e - p);
        float sc[kHeadGroup][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int64_t kj = j < n ? cell_of(p + j, cap, cap_mask) : 0;
            const float2 kk = j < n ? pair_at(k_cache + kv_row(k_table, kj, page_size, kvh) * kHeadDim + 2 * lane)
                                    : make_float2(0.0f, 0.0f);
#pragma unroll
            for (int h = 0; h < kHeadGroup; ++h) sc[h][j] = q0[h] * kk.x + q1[h] * kk.y;
        }
        // the four dots of each head reduce together: the independent shuffle chains overlap
#pragma unroll
        for (int o = kWave / 2; o > 0; o >>= 1)
#pragma unroll
            for (int h = 0; h < kHeadGroup; ++h)
#pragma unroll
                for (int j = 0; j < 4; ++j) sc[h][j] += __shfl_xor_sync(kMask, sc[h][j], o, kWave);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j >= n) break;
            const float2 vv = pair_at(v_cache + kv_row(v_table, cell_of(p + j, cap, cap_mask), page_size, kvh) * kHeadDim + 2 * lane);
#pragma unroll
            for (int h = 0; h < kHeadGroup; ++h) {
                const float scv = sc[h][j] * kAttnScale;
                const float mn = fmaxf(m[h], scv);
                const float corr = exp_fast(m[h] - mn), w = exp_fast(scv - mn);
                l[h] = l[h] * corr + w;
                a0[h] = a0[h] * corr + w * vv.x;
                a1[h] = a1[h] * corr + w * vv.y;
                m[h] = mn;
            }
        }
    }
    if (splits == 1) {
#pragma unroll
        for (int h = 0; h < kHeadGroup; ++h) {
            float* o = out + ((int64_t) t * kHeads + h0 + h) * kHeadDim + 2 * lane;
            const float inv = l[h] > 0.0f ? 1.0f / l[h] : 0.0f;
            o[0] = a0[h] * inv;
            o[1] = a1[h] * inv;
        }
        return;
    }
#pragma unroll
    for (int h = 0; h < kHeadGroup; ++h) {
        float* wp = work + (((int64_t) t * kHeads + h0 + h) * splits + s) * (kHeadDim + 2);
        wp[2 * lane] = a0[h];
        wp[2 * lane + 1] = a1[h];
        if (lane == 0) {
            wp[kHeadDim] = m[h];
            wp[kHeadDim + 1] = l[h];
        }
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
        const float k = exp_fast(wp[kHeadDim] - m);
        l += wp[kHeadDim + 1] * k;
        a0 += wp[2 * lane] * k;
        a1 += wp[2 * lane + 1] * k;
    }
    float* o = out + ((int64_t) t * kHeads + h) * kHeadDim + 2 * lane;
    const float inv = l > 0.0f ? 1.0f / l : 0.0f;
    o[0] = a0 * inv;
    o[1] = a1 * inv;
}

// ---- prompt: one block per (head, block of up to kRowsPerBlock rows); the key row is read once for all its rows
__global__ void __launch_bounds__(64) attn_prompt_kernel(const float* __restrict__ q,
                                                         const uint16_t* __restrict__ k_cache,
                                                         const uint16_t* __restrict__ v_cache, int64_t pos0,
                                                         const int32_t* __restrict__ k_table,
                                                         const int32_t* __restrict__ v_table, int page_size, int T,
                                                         int64_t window, int64_t cap, int64_t cap_mask,
                                                         float* __restrict__ out) {
    basalt::kernels::pdl_wait();
    const int lane = (int) threadIdx.x;
    const int h = (int) blockIdx.x;
    const int t0 = (int) blockIdx.y * kRowsPerBlock;
    const int kvh = h / (kHeads / kKvHeads);
    const int nrows = min(kRowsPerBlock, T - t0);
    float q0[kRowsPerBlock], q1[kRowsPerBlock];
    float m[kRowsPerBlock], l[kRowsPerBlock], a0[kRowsPerBlock], a1[kRowsPerBlock];
#pragma unroll
    for (int r = 0; r < kRowsPerBlock; ++r) {
        m[r] = -INFINITY;
        l[r] = a0[r] = a1[r] = 0.0f;
        if (r >= nrows) {
            q0[r] = q1[r] = 0.0f;
            continue;
        }
        const float* qr = q + ((int64_t) (t0 + r) * kHeads + h) * kHeadDim + 2 * lane;
        q0[r] = qr[0];
        q1[r] = qr[1];
    }
    const int64_t lo = max((int64_t) 0, pos0 + t0 - window + 1);
    const int64_t hi = pos0 + t0 + nrows;
    for (int64_t p = lo; p < hi; ++p) {
        const int64_t cell = cell_of(p, cap, cap_mask);
        const float2 kk = pair_at(k_cache + kv_row(k_table, cell, page_size, kvh) * kHeadDim + 2 * lane);
        float sc[kRowsPerBlock];
#pragma unroll
        for (int r = 0; r < kRowsPerBlock; ++r) sc[r] = q0[r] * kk.x + q1[r] * kk.y;
#pragma unroll
        for (int o = kWave / 2; o > 0; o >>= 1)
#pragma unroll
            for (int r = 0; r < kRowsPerBlock; ++r) sc[r] += __shfl_xor_sync(kMask, sc[r], o, kWave);
        const float2 vv = pair_at(v_cache + kv_row(v_table, cell, page_size, kvh) * kHeadDim + 2 * lane);
#pragma unroll
        for (int r = 0; r < kRowsPerBlock; ++r) {
            if (r >= nrows) break;
            const int64_t pos = pos0 + t0 + r;
            if (p > pos || p < pos - window + 1) continue;   // causal, and inside the row's own window
            const float s = sc[r] * kAttnScale;
            const float mn = fmaxf(m[r], s);
            const float corr = exp_fast(m[r] - mn), w = exp_fast(s - mn);
            l[r] = l[r] * corr + w;
            a0[r] = a0[r] * corr + w * vv.x;
            a1[r] = a1[r] * corr + w * vv.y;
            m[r] = mn;
        }
    }
#pragma unroll
    for (int r = 0; r < kRowsPerBlock; ++r) {
        if (r >= nrows) break;
        float* o = out + ((int64_t) (t0 + r) * kHeads + h) * kHeadDim + 2 * lane;
        const float inv = l[r] > 0.0f ? 1.0f / l[r] : 0.0f;
        o[0] = a0[r] * inv;
        o[1] = a1[r] * inv;
    }
}

// A split every ~128 keys: a 2048 window starts 16 blocks a group (128 blocks over the card), a 4K global layer 32,
// a long context 64.  Splitting the span partitions the keys (no extra KV read); only the partials grow.
int splits_for(int64_t span) {
    return (int) std::min<int64_t>(kMaxSplits, std::max<int64_t>(1, (span + 63) / 64));
}

// p % cap is an AND when the capacity is a power of two (the window 2048, a power-of-two context)
int64_t mask_of(int64_t cap) { return (cap > 0 && (cap & (cap - 1)) == 0) ? cap - 1 : -1; }

}  // namespace

int64_t decode_work_floats(int T) { return (int64_t) T * kHeads * kMaxSplits * (kHeadDim + 2); }

int64_t prompt_work_floats(int) { return 0; }

void attn_decode(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* pos_dev, int T,
                 int64_t window, int64_t cap, int splits, const int32_t* k_table, const int32_t* v_table,
                 int page_size, float* work, float* out, void* stream) {
    if (T <= 0) return;
    // `splits` is a CAPACITY from the caller (the layer's window or context), not a count read from the position:
    // a graph is captured once and replayed at every position, so the grid must not follow the token.  A split with
    // no keys leaves sum 0 and the merge skips it.
    splits = (int) std::min<int64_t>(kMaxSplits, std::max<int64_t>(1, splits));
    const int64_t cm = mask_of(cap);
    const hipStream_t st = reinterpret_cast<hipStream_t>(stream);
    basalt::kernels::launch_pdl(attn_decode_kernel, dim3(kGroups, (unsigned) T, (unsigned) splits), dim3(64), 0, st, q,
                                k_cache, v_cache, pos_dev, k_table, v_table, page_size, T, window, cap, cm, splits,
                                work, out);
    if (splits > 1)
        basalt::kernels::launch_pdl(attn_decode_merge_kernel, dim3(kHeads, (unsigned) T), dim3(64), 0, st, work, splits,
                                    T, out);
    check("attn_decode");
}

void attn_prompt(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int64_t pos0, int T, int64_t window,
                 int64_t cap, const int32_t* k_table, const int32_t* v_table, int page_size, float* /*work*/,
                 float* out, void* stream) {
    if (T <= 0) return;
    const int row_blocks = (T + kRowsPerBlock - 1) / kRowsPerBlock;
    basalt::kernels::launch_pdl(attn_prompt_kernel, dim3(kHeads, (unsigned) row_blocks), dim3(64), 0,
                                reinterpret_cast<hipStream_t>(stream), q, k_cache, v_cache, pos0, k_table, v_table,
                                page_size, T, window, cap, mask_of(cap), out);
    check("attn_prompt");
}

}  // namespace basalt::models::museglimmer
