// src/models/mistral5/kernels/prefill_ops.cu - the batched (prompt chunk) forms of ops.hpp: T tokens per launch.
#include "models/mistral5/kernels/ops.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::models::mistral5 {
namespace {

constexpr int kMaxStreams = 8;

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

/// One block per head, one thread per column (d threads): the column's state (all d i-entries) lives in its thread,
/// so no reduction crosses threads.  Steps and tokens run in order; decay at step 0, the read at step r-1.
__global__ void k_gdp_scan_rows(float* state, const float* q, const float* k, const float* v, const float* gate,
                                const float* beta, float* out, int64_t T, int64_t heads, int64_t d, int64_t v_dim,
                                int64_t steps) {
    const int64_t h = blockIdx.x;
    const int64_t j = threadIdx.x;   // the value column
    if (j >= d) return;
    const int64_t stride = heads * d;   // i's stride across the state
    float* S = state + h * d + j;
    float s[128];
    for (int64_t i = 0; i < d; ++i) s[i] = S[i * stride];
    const float qscale = 1.f / sqrtf((float) d);
    for (int64_t t = 0; t < T; ++t) {
        bool wrote = false;
        for (int64_t step = 0; step < steps; ++step) {
            const float g = step == 0 ? expf(gate[t * heads + h]) : 1.f;
            const float b = beta[(t * steps + step) * heads + h];
            const float* kk = k + ((t * steps + step) * heads + h) * d;
            const float* vv = v + ((t * steps + step) * heads + h) * d;
            float kv = 0.f;
            for (int64_t i = 0; i < d; ++i) kv += s[i] * kk[i];
            const float delta = (vv[j] - g * kv) * b;
            for (int64_t i = 0; i < d; ++i) s[i] = g * s[i] + kk[i] * delta;
            if (step == steps - 1) {
                if (j < v_dim) {
                    const float* qh = q + (t * heads + h) * d;
                    float acc = 0.f;
                    for (int64_t i = 0; i < d; ++i) acc += s[i] * qh[i];
                    out[t * heads * v_dim + h * v_dim + j] = acc * qscale;
                    wrote = true;
                }
            }
        }
        (void) wrote;
    }
    for (int64_t i = 0; i < d; ++i) S[i * stride] = s[i];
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
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off, 32);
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
        s += __shfl_xor_sync(0xffffffffu, s, off, 32);
        q += __shfl_xor_sync(0xffffffffu, q, off, 32);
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

/// One block per (query row, head): the query at row t sits at position pos0 + t and sees keys 0..pos0+t.
__global__ void k_sdsa_attend_rows(const float* q, const float* kc, const float* vc, int64_t n_kv, int64_t pos0,
                                   const int32_t* ids, int64_t n_ids, float* out, int head_dim, float scale) {
    const int64_t t = blockIdx.x;
    const int64_t h = blockIdx.y;
    const int d = threadIdx.x;
    const int64_t bound = pos0 + t + 1;   // exclusive
    const int64_t n_vis = bound < n_kv ? bound : n_kv;
    const float* qh = q + (t * gridDim.y + h) * head_dim;
    float* oh = out + (t * gridDim.y + h) * head_dim;
    __shared__ float red[32];
    __shared__ float dot_shared;
    const float qv = d < head_dim ? qh[d] : 0.f;
    if (d < head_dim) oh[d] = 0.f;
    __syncthreads();
    float m = -1e30f, l = 0.f;
    const int64_t n = ids ? n_ids : n_vis;
    for (int64_t jj = 0; jj < n; ++jj) {
        const int64_t row = ids ? (int64_t) ids[jj] : jj;
        if (ids && row >= n_vis) break;   // the selection is ascending: everything after is past the bound too
        const float* kj = kc + row * head_dim;
        const float* vj = vc + row * head_dim;
        float p = d < head_dim ? qv * kj[d] : 0.f;
        for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off, 32);
        if ((d & 31) == 0) red[d >> 5] = p;
        __syncthreads();
        if (d == 0) {
            float tt = 0.f;
            for (int w = 0; w < (int) (blockDim.x >> 5); ++w) tt += red[w];
            dot_shared = tt * scale;
        }
        __syncthreads();
        const float sv = dot_shared;
        const float new_m = sv > m ? sv : m;
        const float alpha = expf(m - new_m);
        const float pw = expf(sv - new_m);
        l = l * alpha + pw;
        m = new_m;
        if (d < head_dim) oh[d] = oh[d] * alpha + pw * vj[d];
        __syncthreads();
    }
    if (d < head_dim) oh[d] = l > 0.f ? oh[d] / l : 0.f;
}

__global__ void k_indexer_scores_rows(const float* q_idx, const float* w, const float* k_idx, int64_t T, int64_t n_kv,
                                      int n_head, int dim, float wscale, float* scores) {
    const int64_t j = blockIdx.x;   // the key row
    const int64_t t = blockIdx.y;   // the query row
    if (j >= n_kv || t >= T) return;
    const int tid = threadIdx.x;
    const float* kj = k_idx + j * dim;
    __shared__ float red[32];
    float total = 0.f;
    for (int h = 0; h < n_head; ++h) {
        const float* qh = q_idx + (t * n_head + h) * dim;
        float p = 0.f;
        for (int i = tid; i < dim; i += blockDim.x) p += qh[i] * kj[i];
        for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off, 32);
        if ((tid & 31) == 0) red[tid >> 5] = p;
        __syncthreads();
        float dsum = 0.f;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) dsum += red[i];
        __syncthreads();
        const float relu = dsum > 0.f ? dsum : 0.f;
        if (tid == 0) total += w[t * n_head + h] * wscale * relu;
    }
    if (tid == 0) scores[t * n_kv + j] = total;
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
    k_gather_rows<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, src, ids, m, width);
}

void scatter_add_rows(float* dst, const float* src, const int32_t* ids, const float* weights, int64_t m,
                      int64_t width, void* stream) {
    dim3 grid((unsigned) ((width + 255) / 256), (unsigned) m);
    k_scatter_add_rows<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, src, ids, weights, m, width);
}

void stream_read_rows(float* out, const float* streams, const float* w, int64_t T, int64_t n_embd, int n_stream,
                      void* stream) {
    dim3 grid((unsigned) ((n_embd + 255) / 256), (unsigned) T);
    k_stream_read_rows<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(out, streams, w, T, n_embd, n_stream);
}

void stream_write_rows(float* streams, const float* mix, const float* w, const float* update, int64_t T,
                       int64_t n_embd, int n_stream, void* stream) {
    dim3 grid((unsigned) ((n_embd + 255) / 256), (unsigned) T);
    k_stream_write_rows<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(streams, mix, w, update, T, n_embd,
                                                                            n_stream);
}

void gdp_conv_rows(float* history, const float* qkv, const float* conv_w, float* silu_out, int64_t T,
                   int64_t channels, void* stream) {
    k_gdp_conv_rows<<<(unsigned) ((channels + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        history, qkv, conv_w, silu_out, T, channels);
}

void gdp_unpack_rows(const float* mixed, float* q, float* k, float* vpad, int64_t T, int64_t heads, int64_t d,
                     int64_t v_dim, int64_t steps, void* stream) {
    const int64_t qn = heads * d, kn = steps * heads * d, total = qn + kn + steps * heads * d;
    dim3 grid((unsigned) ((total + 255) / 256), (unsigned) T);
    k_gdp_unpack_rows<<<grid, 256, 0, static_cast<cudaStream_t>(stream)>>>(mixed, q, k, vpad, T, heads, d, v_dim,
                                                                            steps);
}

void gdp_gate_rows(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t T, int64_t heads,
                   void* stream) {
    k_gdp_gate_rows<<<(unsigned) ((T * heads + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        alpha, dt, ssm_a, gate, T, heads);
}

void gdp_scan_rows(float* state, const float* q, const float* k, const float* v, const float* gate,
                   const float* beta, float* out, int64_t T, int64_t heads, int64_t d, int64_t v_dim,
                   int64_t steps, void* stream) {
    k_gdp_scan_rows<<<(unsigned) heads, (unsigned) d, 0, static_cast<cudaStream_t>(stream)>>>(
        state, q, k, v, gate, beta, out, T, heads, d, v_dim, steps);
}

void gdp_out_norm_rows(const float* o, const float* z, const float* ssm_norm, float* y, int64_t T, int64_t heads,
                       int64_t cols, float eps, void* stream) {
    k_gdp_out_norm_rows<<<(unsigned) (T * heads), (unsigned) cols, 0, static_cast<cudaStream_t>(stream)>>>(
        o, z, ssm_norm, y, heads, cols, eps);
}

void layernorm_rows(const float* x, const float* w, const float* b, float* y, int64_t T, int64_t cols, float eps,
                    void* stream) {
    k_layernorm_rows<<<(unsigned) T, (unsigned) cols, 0, static_cast<cudaStream_t>(stream)>>>(x, w, b, y, cols, eps);
}

void router_sigmoid_topk_rows(const float* logits, const float* bias, int32_t* ids, float* weights, int64_t T,
                              int n_expert, int k, float scale, void* stream) {
    const size_t sh = (size_t) 2 * (size_t) n_expert * sizeof(float);
    const int threads = n_expert < 512 ? 256 : 512;
    k_router_rows<<<(unsigned) T, threads, sh, static_cast<cudaStream_t>(stream)>>>(logits, bias, ids, weights,
                                                                                    n_expert, k, scale);
}

void sdsa_attend_rows(const float* q, const float* kc, const float* vc, int64_t n_kv, int64_t pos0,
                      const int32_t* ids, int64_t n_ids, float* out, int64_t T, int n_head, int head_dim, float scale,
                      void* stream) {
    dim3 grid((unsigned) T, (unsigned) n_head);
    k_sdsa_attend_rows<<<grid, (unsigned) head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q, kc, vc, n_kv, pos0, ids, n_ids, out, head_dim, scale);
}

void indexer_scores_rows(const float* q_idx, const float* w, const float* k_idx, int64_t T, int64_t n_kv,
                         int n_head, int dim, float wscale, float* scores, void* stream) {
    dim3 grid((unsigned) n_kv, (unsigned) T);
    k_indexer_scores_rows<<<grid, (unsigned) dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q_idx, w, k_idx, T, n_kv, n_head, dim, wscale, scores);
}

}  // namespace basalt::models::mistral5
