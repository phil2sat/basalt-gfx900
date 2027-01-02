// src/models/mistral5/kernels/ops.cu - see ops.hpp.
#include "models/mistral5/kernels/ops.hpp"

#include "basalt/log.hpp"

#include <hip/hip_runtime.h>

#include <cmath>

namespace basalt::models::mistral5 {
namespace {

constexpr int kMaxStreams = 8;
constexpr unsigned long long kMask = 0xffffffffffffffffull;

// Every warp primitive in this file names its width in lanes.  gfx900 is a wave64 card and HIP's default width is
// warpSize = 64: without the 32 a `__shfl_up`/`__shfl_sync` makes lane >= 16 of a 32-lane group read the OTHER group's
// lanes, and `total = __shfl_sync(..., 31)` then takes the other group's last lane.  What that cost here: the indexer
// top-k selector (warp_scan_incl below) emitted garbage cell ids for every second group, so every prompt beyond the
// 2048 dense-window (prefill indexer path) and every decode step past position 2048 attended to junk cells, and the
// decode router (k_router below) picked wrong / duplicated experts in its top-10.
__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kMask, v, o, 32);
    return v;
}

__global__ void k_stream_read(float* out, const float* streams, const float* w, int n_embd, int n_stream) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float v = 0.f;
    for (int s = 0; s < n_stream; ++s) v += w[s] * streams[(size_t) s * n_embd + i];
    out[i] = v;
}

__global__ void k_stream_write(float* streams, const float* mix, const float* w, const float* update, int n_embd,
                               int n_stream) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float old[kMaxStreams];
    for (int s = 0; s < n_stream; ++s) old[s] = streams[(size_t) s * n_embd + i];
    for (int s = 0; s < n_stream; ++s) {
        float v = w[s] * update[i];
        for (int k = 0; k < n_stream; ++k) v += mix[s * n_stream + k] * old[k];
        streams[(size_t) s * n_embd + i] = v;
    }
}

__global__ void k_add_scaled(float* dst, const float* src, float w, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] += w * src[i];
}

__global__ void k_relu2(const float* x, float* y, int64_t n, float cap) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float c = cap * tanhf(x[i] / cap);
    const float r = c > 0.f ? c : 0.f;
    y[i] = r * r;
}

/// One block: probs and scores in shared memory, thread 0 takes the top-k (n_expert up to 4096).
__global__ void k_router(const float* logits, const float* bias, int32_t* ids, float* weights, int n_expert, int k,
                         float scale) {
    extern __shared__ float sh[];
    float* probs = sh;                   // n_expert
    float* scores = sh + n_expert;       // n_expert: prob + bias
    __shared__ float red_v[32];
    __shared__ int red_i[32];
    for (int i = threadIdx.x; i < n_expert; i += blockDim.x) {
        const float p = 1.f / (1.f + expf(-logits[i]));
        probs[i] = p;
        scores[i] = p + bias[i];
    }
    __syncthreads();
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nwarp = (blockDim.x + 31) >> 5;
    float sum = 0.f;
    // k rounds of a parallel argmax (the single-thread scan this replaces cost half a millisecond per layer)
    for (int j = 0; j < k; ++j) {
        float bv = -1e30f;
        int bi = 0;
        for (int i = threadIdx.x; i < n_expert; i += blockDim.x) {
            const float sc = scores[i];
            if (sc > bv) {
                bv = sc;
                bi = i;
            }
        }
        // width 32: a wave64 shuffle with the default width would reduce across the two 32-lane groups of a wave,
        // so the first half reported the second half's expert (duplicates and wrong experts in the top-10)
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_down_sync(kMask, bv, o, 32);
            const int oi = __shfl_down_sync(kMask, bi, o, 32);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0) {
            red_v[warp] = bv;
            red_i[warp] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float bestv = red_v[0];
            int besti = red_i[0];
            for (int w = 1; w < nwarp; ++w)
                if (red_v[w] > bestv || (red_v[w] == bestv && red_i[w] < besti)) {
                    bestv = red_v[w];
                    besti = red_i[w];
                }
            ids[j] = besti;
            scores[besti] = -1e30f;
            sum += probs[besti];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float inv = scale / (sum > 6.103515625e-5f ? sum : 6.103515625e-5f);
        for (int j = 0; j < k; ++j) weights[j] = probs[ids[j]] * inv;
    }
}

/// One block per head (cols threads, cols <= 1024): y[h] = rms(o[h] * silu(z[h]), eps) * ssm_norm[h].
__global__ void k_gdp_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int64_t cols,
                               float eps) {
    const int64_t h = blockIdx.x;
    const int c = threadIdx.x;
    const float* oh = o + h * cols;
    const float* zh = z + h * cols;
    const float* nh = ssm_norm + h * cols;
    float* yh = y + h * cols;
    __shared__ float red[32];
    __shared__ float scale_shared;
    float s = 0.f;
    for (int64_t j = c; j < cols; j += blockDim.x) {
        const float gv = oh[j] * (zh[j] / (1.f + expf(-zh[j])));
        s += gv * gv;
    }
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(kMask, s, off, 32);
    if ((c & 31) == 0) red[c >> 5] = s;
    __syncthreads();
    if (c == 0) {
        float t = 0.f;
        for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];
        scale_shared = rsqrtf(t / (float) cols + eps);
    }
    __syncthreads();
    const float r = scale_shared;
    for (int64_t j = c; j < cols; j += blockDim.x) {
        const float gv = oh[j] * (zh[j] / (1.f + expf(-zh[j])));
        yh[j] = gv * r * nh[j];
    }
}

/// One block per row (cols threads, cols <= 1024): LayerNorm with weight and bias.
__global__ void k_layernorm(const float* x, const float* w, const float* b, float* y, int64_t cols, float eps) {
    const int64_t r = blockIdx.x;
    const int c = threadIdx.x;
    const float* xr = x + r * cols;
    float* yr = y + r * cols;
    __shared__ float red_s[32];
    __shared__ float red_q[32];
    __shared__ float mean_shared, inv_shared;
    float s = 0.f, q = 0.f;
    for (int64_t j = c; j < cols; j += blockDim.x) {
        const float v = xr[j];
        s += v;
        q += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(kMask, s, off, 32);
        q += __shfl_xor_sync(kMask, q, off, 32);
    }
    if ((c & 31) == 0) {
        red_s[c >> 5] = s;
        red_q[c >> 5] = q;
    }
    __syncthreads();
    if (c == 0) {
        float ts = 0.f, tq = 0.f;
        const int nw = (int) (blockDim.x >> 5);
        for (int i = 0; i < nw; ++i) {
            ts += red_s[i];
            tq += red_q[i];
        }
        const float mean = ts / (float) cols;
        float var = tq / (float) cols - mean * mean;
        if (var < 0.f) var = 0.f;
        mean_shared = mean;
        inv_shared = rsqrtf(var + eps);
    }
    __syncthreads();
    const float mean = mean_shared, inv = inv_shared;
    for (int64_t j = c; j < cols; j += blockDim.x) yr[j] = (xr[j] - mean) * inv * w[j] + b[j];
}

/// Flash attention over the allowed keys, a warp per head: lane l holds head_dim/32 values of the query and of the
/// running output, the key's dot product is a warp shuffle - no shared memory and no per-key barrier.  Two heads a
/// block (64 threads = one wave on wave64).
// Sparse MQA attention over the selected cells, in chunks per head (qwen4's split-K decode attention: many blocks
// over the cell range, each with its own softmax state, then a merge).  One warp per (head, chunk); the head's
// V = head_dim / 32 registers per lane are a compile-time constant so they stay in registers.
constexpr int kSdsaChunk = 128;

template <int V>
__global__ void __launch_bounds__(32) k_sdsa_attend_split(const float* q, const float* kc, const float* vc, int64_t count,
                                                          const int32_t* ids, float* part, int64_t chunk_cells,
                                                          float scale) {
    const int h = blockIdx.y;
    const int lane = threadIdx.x;
    const int64_t j0 = (int64_t) blockIdx.x * chunk_cells;
    const int64_t j1 = j0 + chunk_cells < count ? j0 + chunk_cells : count;
    constexpr int W = V * 32;
    const float* qh = q + (int64_t) h * W;
    float qreg[V], oreg[V];
#pragma unroll
    for (int i = 0; i < V; ++i) {
        qreg[i] = qh[lane + 32 * i];
        oreg[i] = 0.f;
    }
    float m = -1e30f, l = 0.f;
    for (int64_t jj = j0; jj < j1; ++jj) {
        const int64_t row = ids ? (int64_t) ids[jj] : jj;
        const float* kj = kc + row * W;
        const float* vj = vc + row * W;
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < V; ++i) p = fmaf(qreg[i], kj[lane + 32 * i], p);
        p = warp_sum_f32(p) * scale;
        const float new_m = p > m ? p : m;
        const float alpha = expf(m - new_m), pw = expf(p - new_m);
        l = l * alpha + pw;
#pragma unroll
        for (int i = 0; i < V; ++i) oreg[i] = oreg[i] * alpha + pw * vj[lane + 32 * i];
        m = new_m;
    }
    float* ph = part + ((size_t) h * gridDim.x + (size_t) blockIdx.x) * (size_t) (W + 2);
#pragma unroll
    for (int i = 0; i < V; ++i) ph[lane + 32 * i] = oreg[i];
    if (lane == 0) {
        ph[W] = m;
        ph[W + 1] = l;
    }
}

template <int V>
__global__ void __launch_bounds__(32) k_sdsa_merge(const float* part, int n_chunk, float* out) {
    constexpr int W = V * 32;
    const int h = blockIdx.x, lane = threadIdx.x;
    float m = -1e30f;
    for (int c = 0; c < n_chunk; ++c) {
        const float* ph = part + ((size_t) h * n_chunk + (size_t) c) * (size_t) (W + 2);
        if (ph[W + 1] > 0.f && ph[W] > m) m = ph[W];
    }
    float acc[V], l = 0.f;
#pragma unroll
    for (int i = 0; i < V; ++i) acc[i] = 0.f;
    for (int c = 0; c < n_chunk; ++c) {
        const float* ph = part + ((size_t) h * n_chunk + (size_t) c) * (size_t) (W + 2);
        const float lc = ph[W + 1];
        if (lc <= 0.f) continue;
        const float w = expf(ph[W] - m);
        l += w * lc;
#pragma unroll
        for (int i = 0; i < V; ++i) acc[i] += w * ph[lane + 32 * i];
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    float* oh = out + (int64_t) h * W;
#pragma unroll
    for (int i = 0; i < V; ++i) oh[lane + 32 * i] = acc[i] * inv;
}

/// One warp per key row, all indexer heads at once (no atomics): score[j] = sum_h w[h] * wscale * relu(q_idx[h] .
/// k_idx[j]).
__global__ void __launch_bounds__(32) k_indexer_scores_warp(const float* q_idx, const float* w, const float* k_idx,
                                                            int n_head, int dim, float wscale, float* scores) {
    const int64_t j = blockIdx.x;
    const int lane = threadIdx.x;
    const float* kj = k_idx + j * dim;
    float acc[8];
    const int nh = n_head < 8 ? n_head : 8;
    for (int h = 0; h < nh; ++h) acc[h] = 0.f;
    for (int i = lane; i < dim; i += 32) {
        const float kv = kj[i];
        for (int h = 0; h < nh; ++h) acc[h] = fmaf(q_idx[(int64_t) h * dim + i], kv, acc[h]);
    }
    float tot = 0.f;
    for (int h = 0; h < nh; ++h) {
        const float d = warp_sum_f32(acc[h]);
        if (lane == 0) tot = fmaf(w[h] * wscale, d > 0.f ? d : 0.f, tot);
    }
    if (lane == 0) scores[j] = tot;
}

// ---- the indexer's top-k on the device (qwen4's radix selection): the K highest scores, ties to the lower index, the
// ids ascending.  One block; 4 bit-serial radix passes find the K-th score, then an ordered block scan emits the ids.
__device__ __forceinline__ uint32_t f32_order_key(float v) {
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// width 32 in every step and in the total: with HIP's default width (64) the prefix sums of the second 32-lane
// group started from the first group's lanes and `total` read lane 31 of the whole wave instead of the group's, so
// the top-k selector below wrote duplicate and missing ids (junk attention for context > 2048)
__device__ __forceinline__ uint32_t warp_scan_incl(uint32_t v, int lane, uint32_t& total) {
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const uint32_t u = __shfl_up_sync(kMask, v, o, 32);
        if (lane >= o) v += u;
    }
    total = __shfl_sync(kMask, v, 31, 32);
    return v;
}

__device__ void topk_select_body(const float* scores, int64_t n_kv, int topk, int32_t* ids) {
    const int tid = threadIdx.x, nthr = blockDim.x, nb = nthr / 32, warp = tid >> 5, lane = tid & 31;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t sh_pfx[2][32], sh_tot[2], sh_base[2];
    __shared__ uint32_t sh_thresh, sh_above;
    uint32_t prefix = 0, above = 0;
    const int K = topk;
    // a row with at most topk visible keys selects all of them (the rest of the ids repeat n_kv, past every key, so
    // a consumer that walks the ids stops at the count)
    if (n_kv <= (int64_t) topk) {
        for (int64_t j = tid; j < (int64_t) topk; j += nthr) ids[j] = (int32_t) (j < n_kv ? j : n_kv);
        return;
    }
    for (int pass = 3; pass >= 0; --pass) {
        const int shift = pass * 8;
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();
        for (int64_t j = tid; j < n_kv; j += nthr) {
            const uint32_t k = f32_order_key(scores[j]);
            // the first pass counts every key: a shift by 32 is undefined (the GPU shifts by 0, which matched no key,
            // and the selection then took the first topk positions instead of the best ones)
            if (pass == 3 || (k >> (shift + 8)) == (prefix >> (shift + 8))) atomicAdd(&hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            const uint32_t remaining = (uint32_t) K - above;
            uint32_t cum = 0u;
            int dig = 0;
            for (int d = 255; d >= 0; --d) {
                const uint32_t c = hist[d];
                if (c && cum + c >= remaining) {
                    dig = d;
                    break;
                }
                cum += c;
            }
            above += cum;
            sh_thresh = prefix | ((uint32_t) dig << shift);
        }
        __syncthreads();
        prefix = sh_thresh;
    }
    if (tid == 0) sh_above = above;
    __syncthreads();
    const uint32_t thresh = prefix;
    uint32_t eq_left = (uint32_t) K - sh_above;   // how many == thresh are taken, in ascending index order
    uint32_t base = 0;
    for (int64_t j0 = 0; j0 < n_kv; j0 += nthr) {
        const int64_t j = j0 + tid;
        uint32_t a = 0, b = 0;
        if (j < n_kv) {
            const uint32_t k = f32_order_key(scores[j]);
            a = k > thresh ? 1u : 0u;
            b = k == thresh ? 1u : 0u;
        }
        uint32_t ta = 0, tb = 0;
        const uint32_t ia = warp_scan_incl(a, lane, ta);
        const uint32_t ib = warp_scan_incl(b, lane, tb);
        const uint32_t pa_w = ia - a, pb_w = ib - b;
        if (lane == 31) {
            sh_pfx[0][warp] = ta;
            sh_pfx[1][warp] = tb;
        }
        __syncthreads();
        if (warp == 0) {
            const uint32_t va = lane < nb ? sh_pfx[0][lane] : 0u;
            const uint32_t vb = lane < nb ? sh_pfx[1][lane] : 0u;
            uint32_t t1 = 0, t2 = 0;
            const uint32_t xa = warp_scan_incl(va, lane, t1);
            const uint32_t xb = warp_scan_incl(vb, lane, t2);
            if (lane < nb) {
                sh_pfx[0][lane] = xa - va;   // exclusive prefix of the warps
                sh_pfx[1][lane] = xb - vb;
            }
            if (lane == nb - 1) {
                sh_tot[0] = t1;
                sh_tot[1] = t2;
            }
        }
        __syncthreads();
        const uint32_t pa = pa_w + sh_pfx[0][warp], pb = pb_w + sh_pfx[1][warp];
        const uint32_t sa = sh_tot[0], sb = sh_tot[1];
        const uint32_t take_b = eq_left < sb ? eq_left : sb;
        const bool take = a || (b && pb < take_b);
        if (take) {
            const uint32_t pos = base + pa + (pb < take_b ? pb : take_b);
            if (pos < (uint32_t) K) ids[pos] = (int32_t) j;
        }
        base += sa + take_b;
        eq_left -= take_b;
        __syncthreads();
    }
}

__global__ void k_topk_select(const float* scores, int64_t n_kv, int topk, int32_t* ids) {
    topk_select_body(scores, n_kv, topk, ids);
}

/// One block per prompt row r: its keys are scores[r * stride + 0 .. n_base + r); its ids go to ids + r * topk.
__global__ void k_topk_select_rows(const float* scores, int64_t stride, int64_t n_base, int topk, int32_t* ids) {
    const int64_t r = blockIdx.x;
    topk_select_body(scores + r * stride, n_base + r + 1, topk, ids + r * topk);
}

__global__ void k_gdp_pad_v(float* vpad, const float* vraw, int64_t steps, int64_t heads, int64_t v, int64_t d) {
    const int64_t total = steps * heads * d;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int64_t c = i % d;
    const int64_t sh = i / d;              // step * heads + head
    vpad[i] = c < v ? vraw[sh * v + c] : 0.f;
}

__global__ void k_gdp_take_v(float* out, const float* o128, int64_t heads, int64_t v, int64_t d) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= heads * v) return;
    const int64_t h = i / v, c = i % v;
    out[i] = o128[h * d + c];
}

// out[i] = sum_j w[j] * rows[j][i] - the weighted sum of a layer's VRAM-hit expert outputs (one launch for all)
__global__ void k_combine_weighted_rows(float* __restrict__ out, const float* __restrict__ rows,
                                        const float* __restrict__ w, int n_rows, int n_embd) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_embd) return;
    float s = 0.f;
    for (int j = 0; j < n_rows; ++j) s += w[j] * rows[(size_t) j * (size_t) n_embd + i];
    out[i] = s;
}

}  // namespace

void gdp_pad_v(float* vpad, const float* vraw, int64_t steps, int64_t heads, int64_t v, int64_t d, void* stream) {
    const int64_t total = steps * heads * d;
    k_gdp_pad_v<<<(unsigned) ((total + 255) / 256), 256, 0, static_cast<hipStream_t>(stream)>>>(
        vpad, vraw, steps, heads, v, d);
}

void gdp_take_v(float* out, const float* o128, int64_t heads, int64_t v, int64_t d, void* stream) {
    const int64_t total = heads * v;
    k_gdp_take_v<<<(unsigned) ((total + 255) / 256), 256, 0, static_cast<hipStream_t>(stream)>>>(
        out, o128, heads, v, d);
}

void stream_read(float* out, const float* streams, const float* w, int64_t n_embd, int n_stream, void* stream) {
    k_stream_read<<<(unsigned) ((n_embd + 255) / 256), 256, 0, static_cast<hipStream_t>(stream)>>>(
        out, streams, w, (int) n_embd, n_stream);
}

void stream_write(float* streams, const float* mix, const float* w, const float* update, int64_t n_embd,
                  int n_stream, void* stream) {
    k_stream_write<<<(unsigned) ((n_embd + 255) / 256), 256, 0, static_cast<hipStream_t>(stream)>>>(
        streams, mix, w, update, (int) n_embd, n_stream);
}

void add_scaled(float* dst, const float* src, float w, int64_t n, void* stream) {
    k_add_scaled<<<(unsigned) ((n + 255) / 256), 256, 0, static_cast<hipStream_t>(stream)>>>(dst, src, w, n);
}

void relu2(const float* x, float* y, int64_t n, float cap, void* stream) {
    k_relu2<<<(unsigned) ((n + 255) / 256), 256, 0, static_cast<hipStream_t>(stream)>>>(x, y, n, cap);
}

void router_sigmoid_topk(const float* logits, const float* bias, int32_t* ids, float* weights, int n_expert, int k,
                         float scale, void* stream) {
    const size_t sh = (size_t) 2 * (size_t) n_expert * sizeof(float);
    const int threads = n_expert < 512 ? 256 : 512;
    k_router<<<1, threads, sh, static_cast<hipStream_t>(stream)>>>(logits, bias, ids, weights, n_expert, k, scale);
}

// A block of `cols` threads at most, rounded up to whole warps: the kernels loop over the columns with their stride,
// and a block past the device's thread limit is an invalid launch (a 3072-wide row, the indexer's q norm).
unsigned row_threads(int64_t cols) {
    const int64_t t = cols < 256 ? cols : 256;
    return (unsigned) ((t + 31) / 32 * 32);
}

void gdp_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int64_t heads, int64_t cols,
                  float eps, void* stream) {
    k_gdp_out_norm<<<(unsigned) heads, row_threads(cols), 0, static_cast<hipStream_t>(stream)>>>(o, z, ssm_norm, y,
                                                                                                  cols, eps);
}

void layernorm(const float* x, const float* w, const float* b, float* y, int64_t rows, int64_t cols, float eps,
               void* stream) {
    k_layernorm<<<(unsigned) rows, row_threads(cols), 0, static_cast<hipStream_t>(stream)>>>(x, w, b, y, cols, eps);
}

int64_t sdsa_scratch_floats(int n_head, int head_dim, int64_t cells) {
    const int n_chunk = (int) ((cells + kSdsaChunk - 1) / kSdsaChunk);
    return (int64_t) n_head * (int64_t) n_chunk * (int64_t) (head_dim + 2);
}

template <int V>
static void sdsa_run(const float* q, const float* kc, const float* vc, int64_t count, const int32_t* ids,
                     float* out, float* scratch, int n_head, float scale, hipStream_t st) {
    const int64_t n_chunk = (count + kSdsaChunk - 1) / kSdsaChunk;
    if (n_chunk <= 0) return;
    dim3 grid((unsigned) n_chunk, (unsigned) n_head);
    k_sdsa_attend_split<V><<<grid, 32, 0, st>>>(q, kc, vc, count, ids, scratch, kSdsaChunk, scale);
    k_sdsa_merge<V><<<(unsigned) n_head, 32, 0, st>>>(scratch, (int) n_chunk, out);
}

void sdsa_attend(const float* q, const float* kc, const float* vc, int64_t n_kv, const int32_t* ids, int64_t n_ids,
                 float* out, float* scratch, int n_head, int head_dim, float scale, void* stream) {
    if (head_dim <= 0 || head_dim > 256 || head_dim % 32) {
        basalt::log::error("basalt", "sdsa_attend: head_dim %d (a multiple of 32 up to 256)", head_dim);
        std::exit(1);
    }
    const int64_t count = ids ? n_ids : n_kv;
    auto st = static_cast<hipStream_t>(stream);
    switch (head_dim / 32) {
        case 1: sdsa_run<1>(q, kc, vc, count, ids, out, scratch, n_head, scale, st); break;
        case 2: sdsa_run<2>(q, kc, vc, count, ids, out, scratch, n_head, scale, st); break;
        case 3: sdsa_run<3>(q, kc, vc, count, ids, out, scratch, n_head, scale, st); break;
        case 4: sdsa_run<4>(q, kc, vc, count, ids, out, scratch, n_head, scale, st); break;
        case 5: sdsa_run<5>(q, kc, vc, count, ids, out, scratch, n_head, scale, st); break;
        case 6: sdsa_run<6>(q, kc, vc, count, ids, out, scratch, n_head, scale, st); break;
        case 7: sdsa_run<7>(q, kc, vc, count, ids, out, scratch, n_head, scale, st); break;
        default: sdsa_run<8>(q, kc, vc, count, ids, out, scratch, n_head, scale, st); break;
    }
}

void sdsa_topk(const float* scores, int64_t n_kv, int topk, int32_t* ids, void* stream) {
    if (n_kv <= 0 || topk <= 0) return;
    k_topk_select<<<1, 1024, 0, static_cast<hipStream_t>(stream)>>>(scores, n_kv, topk, ids);
}

void sdsa_topk_rows(const float* scores, int64_t stride, int64_t n_base, int rows, int topk, int32_t* ids,
                    void* stream) {
    if (rows <= 0 || topk <= 0 || stride <= 0) return;
    k_topk_select_rows<<<(unsigned) rows, 1024, 0, static_cast<hipStream_t>(stream)>>>(scores, stride, n_base, topk,
                                                                                       ids);
}

void combine_weighted_rows(float* out, const float* rows, const float* w, int n_rows, int n_embd, void* stream) {
    if (n_rows <= 0) return;
    k_combine_weighted_rows<<<(unsigned) ((n_embd + 255) / 256), 256, 0, static_cast<hipStream_t>(stream)>>>(
        out, rows, w, n_rows, n_embd);
}

void indexer_scores(const float* q_idx, const float* w, const float* k_idx, int64_t n_kv, int n_head, int dim,
                    float wscale, float* scores, void* stream) {
    if (n_kv <= 0) return;
    if (n_head > 8) {
        basalt::log::error("basalt", "indexer_scores: %d heads (8 at most)", n_head);
        std::exit(1);
    }
    k_indexer_scores_warp<<<(unsigned) n_kv, 32, 0, static_cast<hipStream_t>(stream)>>>(q_idx, w, k_idx, n_head, dim,
                                                                                        wscale, scores);
}

}  // namespace basalt::models::mistral5
