// src/models/mistral5/kernels/prefill_ops.cu - the batched (prompt chunk) forms of ops.hpp: T tokens per launch.
#include "models/mistral5/kernels/ops.hpp"

#include "basalt/log.hpp"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdlib>

namespace basalt::models::mistral5 {
namespace {

constexpr int kMaxStreams = 8;
constexpr unsigned long long kMask = 0xffffffffffffffffull;

// width 32: gfx900 is wave64 and HIP's default shuffle width is warpSize = 64 (see kernels/ops.cu for what the
// missing width did to the top-k selector and the router)
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(kMask, v, o, 32);
    return v;
}

__global__ void k_stream_read_rows(float* out, const float* streams, const float* w, int64_t T, int64_t n_embd,
                                   int n_stream) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = (int64_t) blockIdx.y;
    if (i >= n_embd || t >= T) return;
    const float* st = streams + t * (int64_t) n_stream * n_embd;
    float v = 0.f;
    for (int s = 0; s < n_stream; ++s) v += w[s] * st[(int64_t) s * n_embd + i];
    out[t * n_embd + i] = v;
}

__global__ void k_stream_write_rows(float* streams, const float* mix, const float* w, const float* update, int64_t T,
                                    int64_t n_embd, int n_stream) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = (int64_t) blockIdx.y;
    if (i >= n_embd || t >= T) return;
    float* st = streams + t * (int64_t) n_stream * n_embd;
    float old[kMaxStreams];
    for (int s = 0; s < n_stream; ++s) old[s] = st[(int64_t) s * n_embd + i];
    const float u = update[t * n_embd + i];
    for (int s = 0; s < n_stream; ++s) {
        float v = w[s] * u;
        for (int k = 0; k < n_stream; ++k) v += mix[s * n_stream + k] * old[k];
        st[(int64_t) s * n_embd + i] = v;
    }
}

/// One thread per channel, walking the chunk: the 3-tap history lives in registers, the state is written back.
__global__ void k_gdp_conv_rows(float* history, const float* qkv, const float* conv_w, float* silu_out, int64_t T,
                                int64_t channels) {
    const int64_t c = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= channels) return;
    float h0 = history[c * 3 + 0], h1 = history[c * 3 + 1], h2 = history[c * 3 + 2];
    const float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    for (int64_t t = 0; t < T; ++t) {
        const float x = qkv[t * channels + c];
        const float sum = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        silu_out[t * channels + c] = sum / (1.f + expf(-sum));
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
    history[c * 3 + 0] = h0;
    history[c * 3 + 1] = h1;
    history[c * 3 + 2] = h2;
}

__global__ void k_gdp_unpack_rows(const float* mixed, float* q, float* k, float* vpad, int64_t T, int64_t heads,
                                  int64_t d, int64_t v_dim, int64_t steps) {
    const int64_t channels = heads * (d + steps * (d + v_dim));
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t t = (int64_t) blockIdx.y;
    if (t >= T) return;
    const int64_t qn = heads * d, kn = steps * heads * d, vn = steps * heads * v_dim;
    if (i < qn) {
        q[t * qn + i] = mixed[t * channels + i];
    } else if (i < qn + kn) {
        k[t * kn + (i - qn)] = mixed[t * channels + i];
    } else if (i < qn + kn + steps * heads * d) {
        const int64_t r = i - qn - kn;           // r in [0, steps*heads*d): the padded v
        const int64_t c = r % d;                 // column inside the padded head row
        const int64_t sh = r / d;                // step * heads + head
        vpad[t * steps * heads * d + r] = c < v_dim ? mixed[t * channels + heads * d + steps * heads * d + sh * v_dim + c] : 0.f;
    }
    (void) vn;
}

__global__ void k_gdp_gate_rows(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t T,
                                int64_t heads) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * heads) return;
    const int64_t h = i % heads;
    const float a = alpha[i] + dt[h];
    const float sp = a > 20.f ? a : log1pf(expf(a));
    gate[i] = sp * ssm_a[h];
}

/// The DeltaProduct recurrence over T tokens: r steps each, decay at step 0, read at step r-1, state [i][head][j].
/// A block per head, 16 warps: each warp owns d/16 value columns and each lane d/32 of the state's rows (d = 128:
/// 8 columns and 4 rows, 32 floats in registers - no spills), the dot products are warp shuffles.
__global__ void __launch_bounds__(512) k_gdp_scan_rows(float* state, const float* q, const float* k, const float* v,
                                                      const float* gate, const float* beta, float* out, int64_t T,
                                                      int64_t heads, int64_t d, int64_t v_dim, int64_t steps) {
    const int64_t h = blockIdx.x;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int cols_per_warp = (int) (d >> 4);   // 16 warps cover d
    constexpr int kNr = 4;                      // d = 128: four rows a lane
    float s[kNr][8];
#pragma unroll
    for (int r = 0; r < kNr; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c)
            if (c < cols_per_warp) {
                const int64_t i = lane + 32 * r, j = warp * cols_per_warp + c;
                s[r][c] = state[(i * heads + h) * d + j];
            }
    const float qscale = 1.f / sqrtf((float) d);
    for (int64_t t = 0; t < T; ++t) {
        const float g0 = expf(gate[t * heads + h]);
        float kk[kNr], qq[kNr];
        for (int64_t step = 0; step < steps; ++step) {
            const float g = step == 0 ? g0 : 1.f;
            const float b = beta[(t * steps + step) * heads + h];
            const float* kb = k + ((t * steps + step) * heads + h) * d;
            const float* vb = v + ((t * steps + step) * heads + h) * d;
#pragma unroll
            for (int r = 0; r < kNr; ++r) kk[r] = kb[lane + 32 * r];
            if (step == steps - 1) {
                const float* qb = q + (t * heads + h) * d;
#pragma unroll
                for (int r = 0; r < kNr; ++r) qq[r] = qb[lane + 32 * r];
            }
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c >= cols_per_warp) break;
                const int64_t j = warp * cols_per_warp + c;
                float kvs = 0.f;
#pragma unroll
                for (int r = 0; r < kNr; ++r) kvs = fmaf(s[r][c], kk[r], kvs);
                const float kv = warp_sum(kvs);
                const float delta = (vb[j] - g * kv) * b;
#pragma unroll
                for (int r = 0; r < kNr; ++r) s[r][c] = g * s[r][c] + kk[r] * delta;
                if (step == steps - 1 && j < v_dim) {
                    float os = 0.f;
#pragma unroll
                    for (int r = 0; r < kNr; ++r) os = fmaf(s[r][c], qq[r], os);
                    const float o = warp_sum(os) * qscale;
                    if (lane == 0) out[(t * heads + h) * v_dim + j] = o;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < kNr; ++r)
#pragma unroll
        for (int c = 0; c < 8; ++c)
            if (c < cols_per_warp) {
                const int64_t i = lane + 32 * r, j = warp * cols_per_warp + c;
                state[(i * heads + h) * d + j] = s[r][c];
            }
}

__global__ void k_gdp_out_norm_rows(const float* o, const float* z, const float* ssm_norm, float* y, int64_t heads,
                                    int64_t cols, float eps) {
    const int64_t row = blockIdx.x;   // t * heads + h
    const int64_t h = row % heads;
    const int c = threadIdx.x;
    const float* orow = o + row * cols;
    const float* zrow = z + row * cols;
    const float* nrow = ssm_norm + h * cols;
    float* yrow = y + row * cols;
    __shared__ float red[32];
    __shared__ float scale_shared;
    float s = 0.f;
    for (int64_t j = c; j < cols; j += blockDim.x) {
        const float gv = orow[j] * (zrow[j] / (1.f + expf(-zrow[j])));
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
    const float rr = scale_shared;
    for (int64_t j = c; j < cols; j += blockDim.x) {
        const float gv = orow[j] * (zrow[j] / (1.f + expf(-zrow[j])));
        yrow[j] = gv * rr * nrow[j];
    }
}

__global__ void k_layernorm_rows(const float* x, const float* w, const float* b, float* y, int64_t cols, float eps) {
    const int64_t r = blockIdx.x;
    const int c = threadIdx.x;
    const float* xr = x + r * cols;
    float* yr = y + r * cols;
    __shared__ float red_s[32], red_q[32], mean_shared, inv_shared;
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

__global__ void k_router_rows(const float* logits, const float* bias, int32_t* ids, float* weights, int n_expert,
                              int k, float scale) {
    const int64_t t = blockIdx.x;
    extern __shared__ float sh[];
    float* probs = sh;
    float* scores = sh + n_expert;
    const float* lg = logits + t * n_expert;
    for (int i = threadIdx.x; i < n_expert; i += blockDim.x) {
        const float p = 1.f / (1.f + expf(-lg[i]));
        probs[i] = p;
        scores[i] = p + bias[i];
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    int32_t* idr = ids + t * k;
    float* wr = weights + t * k;
    float sum = 0.f;
    for (int j = 0; j < k; ++j) {
        int best = 0;
        float bs = -1e30f;
        for (int i = 0; i < n_expert; ++i)
            if (scores[i] > bs) {
                bs = scores[i];
                best = i;
            }
        idr[j] = best;
        scores[best] = -1e30f;
        sum += probs[best];
    }
    const float inv = scale / (sum > 6.103515625e-5f ? sum : 6.103515625e-5f);
    for (int j = 0; j < k; ++j) wr[j] = probs[idr[j]] * inv;
}

/// Flash attention over the visible keys, a warp per (query row, head): lane l holds head_dim/32 values of the query
/// and of the running output, the key's dot product is a warp shuffle - no shared memory and no barriers, so the key
/// loop runs at full issue rate.  A block (128 threads, 4 warps) takes 4 consecutive query rows of one head; the query
/// at row t sits at position pos0 + t and sees keys 0..pos0+t.
__global__ void __launch_bounds__(128) k_sdsa_attend_rows(const float* q, const float* kc, const float* vc, int64_t n_kv,
                                                         int64_t pos0, const int32_t* ids, int64_t n_ids, float* out,
                                                         int64_t T, int head_dim, float scale) {
    const int64_t h = blockIdx.y;
    const int64_t t = (int64_t) blockIdx.x * 4 + (threadIdx.x >> 5);
    if (t >= T) return;
    const int lane = threadIdx.x & 31;
    const int V = head_dim >> 5;
    const int64_t heads = gridDim.y;
    const float* qh = q + (t * heads + h) * head_dim;
    float* oh = out + (t * heads + h) * head_dim;
    float qreg[8], oreg[8];
    for (int i = 0; i < V; ++i) {
        qreg[i] = qh[lane + 32 * i];
        oreg[i] = 0.f;
    }
    const int64_t bound = pos0 + t + 1;
    const int64_t n_vis = bound < n_kv ? bound : n_kv;
    const int64_t n = ids ? n_ids : n_vis;
    float m = -1e30f, l = 0.f;
    for (int64_t jj = 0; jj < n; ++jj) {
        const int64_t row = ids ? (int64_t) ids[jj] : jj;
        // Treat selected ids as untrusted cache offsets. A negative or out-of-range id must never form a
        // device pointer outside the session's K/V allocation.
        if (ids && (row < 0 || row >= n_vis)) continue;
        const float* kj = kc + row * head_dim;
        const float* vj = vc + row * head_dim;
        float p = 0.f;
        for (int i = 0; i < V; ++i) p = fmaf(qreg[i], kj[lane + 32 * i], p);
        p = warp_sum(p) * scale;
        const float new_m = p > m ? p : m;
        const float alpha = expf(m - new_m), pw = expf(p - new_m);
        l = l * alpha + pw;
        for (int i = 0; i < V; ++i) oreg[i] = oreg[i] * alpha + pw * vj[lane + 32 * i];
        m = new_m;
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    for (int i = 0; i < V; ++i) oh[lane + 32 * i] = oreg[i] * inv;
}

/// Grid (key groups, query rows), a warp each: 8 keys in turn, all indexer heads (8 at most) at once, no barriers.
constexpr int kIdxKeys = 8;
__global__ void __launch_bounds__(32) k_indexer_scores_rows(const float* q_idx, const float* w, const float* k_idx,
                                                            int64_t n_kv, int n_head, int dim, float wscale,
                                                            float* scores) {
    const int64_t t = blockIdx.y;
    const int lane = threadIdx.x;
    const float* qt = q_idx + t * n_head * dim;
    const int64_t j0 = (int64_t) blockIdx.x * kIdxKeys;
    for (int64_t j = j0; j < j0 + kIdxKeys && j < n_kv; ++j) {
        const float* kj = k_idx + j * dim;
        float acc[8] = {};
        for (int i = lane; i < dim; i += 32) {
            const float kv = kj[i];
            for (int h = 0; h < n_head; ++h) acc[h] = fmaf(qt[(int64_t) h * dim + i], kv, acc[h]);
        }
        float total = 0.f;
        for (int h = 0; h < n_head; ++h) {
            const float d = warp_sum(acc[h]);
            if (lane == 0) total += w[t * n_head + h] * wscale * (d > 0.f ? d : 0.f);
        }
        if (lane == 0) scores[t * n_kv + j] = total;
    }
}

/// The attention over each row's own selected keys. Grid (chunk, head, row), a warp each: online softmax over
/// kSelChunk of the row's ids; the chunk's output, max and sum go to `part`. Row r sees keys below n_base + r + 1.
constexpr int kSelChunk = 128;
constexpr int kSelHead = 256;   // head_dim
constexpr int kSelV = kSelHead / 32;
__global__ void __launch_bounds__(32) k_sdsa_sel_chunk(const float* q, const float* kc, const float* vc,
                                                       const int32_t* ids, int topk, int64_t n_base, float* part,
                                                       float scale) {
    const int c = blockIdx.x, h = blockIdx.y, r = blockIdx.z, lane = threadIdx.x;
    const int heads = gridDim.y;
    const float* qh = q + ((size_t) r * heads + h) * kSelHead;
    float qreg[kSelV], oreg[kSelV];
#pragma unroll
    for (int i = 0; i < kSelV; ++i) {
        qreg[i] = qh[lane + 32 * i];
        oreg[i] = 0.f;
    }
    const int64_t n_vis = n_base + r + 1;
    const int j1 = (c + 1) * kSelChunk < topk ? (c + 1) * kSelChunk : topk;
    float m = -1e30f, l = 0.f;
    for (int jj = c * kSelChunk; jj < j1; ++jj) {
        const int64_t row = ids[(size_t) r * topk + jj];
        if (row < 0 || row >= n_vis) continue;
        const float* kj = kc + row * kSelHead;
        const float* vj = vc + row * kSelHead;
        float p = 0.f;
#pragma unroll
        for (int i = 0; i < kSelV; ++i) p = fmaf(qreg[i], kj[lane + 32 * i], p);
        p = warp_sum(p) * scale;
        const float new_m = p > m ? p : m;
        const float alpha = expf(m - new_m), pw = expf(p - new_m);
        l = l * alpha + pw;
#pragma unroll
        for (int i = 0; i < kSelV; ++i) oreg[i] = oreg[i] * alpha + pw * vj[lane + 32 * i];
        m = new_m;
    }
    float* ph = part + (((size_t) r * heads + h) * gridDim.x + c) * (size_t) (kSelHead + 2);
#pragma unroll
    for (int i = 0; i < kSelV; ++i) ph[lane + 32 * i] = oreg[i];
    if (lane == 0) {
        ph[kSelHead] = m;
        ph[kSelHead + 1] = l;
    }
}

/// Grid (head, row): the chunks of one head's output merged.
__global__ void __launch_bounds__(32) k_sdsa_sel_merge(const float* part, int n_chunk, float* out) {
    const int h = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
    const size_t at = (size_t) r * gridDim.x + h;
    const float* base = part + at * n_chunk * (size_t) (kSelHead + 2);
    float m = -1e30f;
    for (int c = 0; c < n_chunk; ++c) {
        const float* ph = base + (size_t) c * (kSelHead + 2);
        if (ph[kSelHead + 1] > 0.f && ph[kSelHead] > m) m = ph[kSelHead];
    }
    float acc[kSelV], l = 0.f;
#pragma unroll
    for (int i = 0; i < kSelV; ++i) acc[i] = 0.f;
    for (int c = 0; c < n_chunk; ++c) {
        const float* ph = base + (size_t) c * (kSelHead + 2);
        const float lc = ph[kSelHead + 1];
        if (lc <= 0.f) continue;
        const float w = expf(ph[kSelHead] - m);
        l += w * lc;
#pragma unroll
        for (int i = 0; i < kSelV; ++i) acc[i] += w * ph[lane + 32 * i];
    }
    const float inv = l > 0.f ? 1.f / l : 0.f;
    float* oh = out + at * kSelHead;
#pragma unroll
    for (int i = 0; i < kSelV; ++i) oh[lane + 32 * i] = acc[i] * inv;
}

__global__ void k_gather_rows(float* dst, const float* src, const int32_t* ids, int64_t m, int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t r = blockIdx.y;
    if (r >= m || i >= width) return;
    dst[r * width + i] = src[(int64_t) ids[r] * width + i];
}

__global__ void k_scatter_add_rows(float* dst, const float* src, const int32_t* ids, const float* weights, int64_t m,
                                   int64_t width) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t r = blockIdx.y;
    if (r >= m || i >= width) return;
    atomicAdd(&dst[(int64_t) ids[r] * width + i], weights[r] * src[r * width + i]);
}

}  // namespace

void gather_rows(float* dst, const float* src, const int32_t* ids, int64_t m, int64_t width, void* stream) {
    dim3 grid((unsigned) ((width + 255) / 256), (unsigned) m);
    k_gather_rows<<<grid, 256, 0, static_cast<hipStream_t>(stream)>>>(dst, src, ids, m, width);
}

void scatter_add_rows(float* dst, const float* src, const int32_t* ids, const float* weights, int64_t m,
                      int64_t width, void* stream) {
    dim3 grid((unsigned) ((width + 255) / 256), (unsigned) m);
    k_scatter_add_rows<<<grid, 256, 0, static_cast<hipStream_t>(stream)>>>(dst, src, ids, weights, m, width);
}

void stream_read_rows(float* out, const float* streams, const float* w, int64_t T, int64_t n_embd, int n_stream,
                      void* stream) {
    dim3 grid((unsigned) ((n_embd + 255) / 256), (unsigned) T);
    k_stream_read_rows<<<grid, 256, 0, static_cast<hipStream_t>(stream)>>>(out, streams, w, T, n_embd, n_stream);
}

void stream_write_rows(float* streams, const float* mix, const float* w, const float* update, int64_t T,
                       int64_t n_embd, int n_stream, void* stream) {
    dim3 grid((unsigned) ((n_embd + 255) / 256), (unsigned) T);
    k_stream_write_rows<<<grid, 256, 0, static_cast<hipStream_t>(stream)>>>(streams, mix, w, update, T, n_embd,
                                                                            n_stream);
}

void gdp_conv_rows(float* history, const float* qkv, const float* conv_w, float* silu_out, int64_t T,
                   int64_t channels, void* stream) {
    k_gdp_conv_rows<<<(unsigned) ((channels + 255) / 256), 256, 0, static_cast<hipStream_t>(stream)>>>(
        history, qkv, conv_w, silu_out, T, channels);
}

void gdp_unpack_rows(const float* mixed, float* q, float* k, float* vpad, int64_t T, int64_t heads, int64_t d,
                     int64_t v_dim, int64_t steps, void* stream) {
    const int64_t qn = heads * d, kn = steps * heads * d, total = qn + kn + steps * heads * d;
    dim3 grid((unsigned) ((total + 255) / 256), (unsigned) T);
    k_gdp_unpack_rows<<<grid, 256, 0, static_cast<hipStream_t>(stream)>>>(mixed, q, k, vpad, T, heads, d, v_dim,
                                                                            steps);
}

void gdp_gate_rows(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t T, int64_t heads,
                   void* stream) {
    k_gdp_gate_rows<<<(unsigned) ((T * heads + 255) / 256), 256, 0, static_cast<hipStream_t>(stream)>>>(
        alpha, dt, ssm_a, gate, T, heads);
}

void gdp_scan_rows(float* state, const float* q, const float* k, const float* v, const float* gate,
                   const float* beta, float* out, int64_t T, int64_t heads, int64_t d, int64_t v_dim,
                   int64_t steps, void* stream) {
    if (d != 128) {
        basalt::log::error("basalt", "gdp_scan_rows: state width %lld (the kernel runs 128)", (long long) d);
        std::exit(1);
    }
    k_gdp_scan_rows<<<(unsigned) heads, 512, 0, static_cast<hipStream_t>(stream)>>>(
        state, q, k, v, gate, beta, out, T, heads, d, v_dim, steps);
}

// A block of at most 256 threads, whole warps: the kernels loop over the columns with their stride, and a block past
// the device's thread limit (a 3072-wide row) is an invalid launch.
static unsigned pf_row_threads(int64_t cols) {
    const int64_t t = cols < 256 ? cols : 256;
    return (unsigned) ((t + 31) / 32 * 32);
}

void gdp_out_norm_rows(const float* o, const float* z, const float* ssm_norm, float* y, int64_t T, int64_t heads,
                       int64_t cols, float eps, void* stream) {
    k_gdp_out_norm_rows<<<(unsigned) (T * heads), pf_row_threads(cols), 0, static_cast<hipStream_t>(stream)>>>(
        o, z, ssm_norm, y, heads, cols, eps);
}

void layernorm_rows(const float* x, const float* w, const float* b, float* y, int64_t T, int64_t cols, float eps,
                    void* stream) {
    k_layernorm_rows<<<(unsigned) T, pf_row_threads(cols), 0, static_cast<hipStream_t>(stream)>>>(x, w, b, y, cols,
                                                                                                    eps);
}

void router_sigmoid_topk_rows(const float* logits, const float* bias, int32_t* ids, float* weights, int64_t T,
                              int n_expert, int k, float scale, void* stream) {
    const size_t sh = (size_t) 2 * (size_t) n_expert * sizeof(float);
    const int threads = n_expert < 512 ? 256 : 512;
    k_router_rows<<<(unsigned) T, threads, sh, static_cast<hipStream_t>(stream)>>>(logits, bias, ids, weights,
                                                                                    n_expert, k, scale);
}

void sdsa_attend_rows(const float* q, const float* kc, const float* vc, int64_t n_kv, int64_t pos0,
                      const int32_t* ids, int64_t n_ids, float* out, int64_t T, int n_head, int head_dim, float scale,
                      void* stream) {
    if (head_dim <= 0 || head_dim > 256 || head_dim % 32) {
        basalt::log::error("basalt", "sdsa_attend_rows: head_dim %d (a multiple of 32 up to 256)", head_dim);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((T + 3) / 4), (unsigned) n_head);
    k_sdsa_attend_rows<<<grid, 128, 0, static_cast<hipStream_t>(stream)>>>(
        q, kc, vc, n_kv, pos0, ids, n_ids, out, T, head_dim, scale);
}

size_t sdsa_selected_scratch_floats(int64_t rows, int n_head, int topk) {
    return (size_t) rows * (size_t) n_head * (size_t) ((topk + kSelChunk - 1) / kSelChunk) * (size_t) (kSelHead + 2);
}

void sdsa_attend_selected(const float* q, const float* kc, const float* vc, const int32_t* ids, int topk,
                          int64_t n_base, float* scratch, float* out, int64_t rows, int n_head, int head_dim,
                          float scale, void* stream) {
    if (rows <= 0 || topk <= 0) return;
    if (head_dim != kSelHead) {
        basalt::log::error("basalt", "sdsa_attend_selected: head_dim %d (%d)", head_dim, kSelHead);
        std::exit(1);
    }
    const int n_chunk = (topk + kSelChunk - 1) / kSelChunk;
    auto st = static_cast<hipStream_t>(stream);
    const dim3 grid((unsigned) n_chunk, (unsigned) n_head, (unsigned) rows);
    k_sdsa_sel_chunk<<<grid, 32, 0, st>>>(q, kc, vc, ids, topk, n_base, scratch, scale);
    k_sdsa_sel_merge<<<dim3((unsigned) n_head, (unsigned) rows), 32, 0, st>>>(scratch, n_chunk, out);
}

void indexer_scores_rows(const float* q_idx, const float* w, const float* k_idx, int64_t T, int64_t n_kv,
                         int n_head, int dim, float wscale, float* scores, void* stream) {
    if (T <= 0 || n_kv <= 0) return;
    if (n_head > 8 || dim % 32) {
        basalt::log::error("basalt", "indexer_scores_rows: %d heads of %d (8 at most, a multiple of 32)", n_head, dim);
        std::exit(1);
    }
    const dim3 grid((unsigned) ((n_kv + kIdxKeys - 1) / kIdxKeys), (unsigned) T);
    k_indexer_scores_rows<<<grid, 32, 0, static_cast<hipStream_t>(stream)>>>(
        q_idx, w, k_idx, n_kv, n_head, dim, wscale, scores);
}

}  // namespace basalt::models::mistral5
