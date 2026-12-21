// src/models/mistral5/kernels/ops.cu - see ops.hpp.
#include "models/mistral5/kernels/ops.hpp"

#include <cuda_runtime.h>

#include <cmath>

namespace basalt::models::mistral5 {
namespace {

constexpr int kMaxStreams = 8;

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
    float* probs = sh;
    float* scores = sh + n_expert;
    for (int i = threadIdx.x; i < n_expert; i += blockDim.x) {
        const float p = 1.f / (1.f + expf(-logits[i]));
        probs[i] = p;
        scores[i] = p + bias[i];
    }
    __syncthreads();
    if (threadIdx.x != 0) return;
    float sum = 0.f;
    for (int j = 0; j < k; ++j) {
        int best = 0;
        float bs = -1e30f;
        for (int i = 0; i < n_expert; ++i) {
            if (scores[i] > bs) {
                bs = scores[i];
                best = i;
            }
        }
        ids[j] = best;
        scores[best] = -1e30f;
        sum += probs[best];
    }
    const float inv = scale / (sum > 6.103515625e-5f ? sum : 6.103515625e-5f);
    for (int j = 0; j < k; ++j) weights[j] = probs[ids[j]] * inv;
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
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off, 32);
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

/// One block per query head (head_dim threads, head_dim <= 1024): online softmax over the allowed key rows.
__global__ void k_sdsa_attend(const float* q, const float* kc, const float* vc, int64_t n_kv, const int32_t* ids,
                              int64_t n_ids, float* out, int head_dim, float scale) {
    const int64_t h = blockIdx.x;
    const int d = threadIdx.x;
    const float* qh = q + h * head_dim;
    float* oh = out + h * head_dim;
    __shared__ float red[32];
    __shared__ float dot_shared;
    const float qv = d < head_dim ? qh[d] : 0.f;
    if (d < head_dim) oh[d] = 0.f;
    __syncthreads();
    float m = -1e30f, l = 0.f;
    const int64_t n = ids ? n_ids : n_kv;
    for (int64_t jj = 0; jj < n; ++jj) {
        const int64_t row = ids ? (int64_t) ids[jj] : jj;
        const float* kj = kc + row * head_dim;
        const float* vj = vc + row * head_dim;
        float p = d < head_dim ? qv * kj[d] : 0.f;
        for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off, 32);
        if ((d & 31) == 0) red[d >> 5] = p;
        __syncthreads();
        if (d == 0) {
            float t = 0.f;
            for (int w = 0; w < (int) (blockDim.x >> 5); ++w) t += red[w];
            dot_shared = t * scale;
        }
        __syncthreads();
        const float s = dot_shared;
        const float new_m = s > m ? s : m;
        const float alpha = expf(m - new_m);
        const float pw = expf(s - new_m);
        l = l * alpha + pw;
        m = new_m;
        if (d < head_dim) oh[d] = oh[d] * alpha + pw * vj[d];
        __syncthreads();
    }
    if (d < head_dim) oh[d] = l > 0.f ? oh[d] / l : 0.f;
}

/// One block per (kv row, head): the dot of q_idx[h] with k_idx[j]. Blocks are (kv, head) tiles of 256 threads.
__global__ void k_indexer_scores(const float* q_idx, const float* w, const float* k_idx, int64_t n_kv, int n_head,
                                 int dim, float wscale, float* scores) {
    const int64_t j = blockIdx.x;   // one block per key row: all heads
    const int h = blockIdx.y;
    if (j >= n_kv || h >= n_head) return;
    const int t = threadIdx.x;
    const float* qh = q_idx + (int64_t) h * dim;
    const float* kj = k_idx + j * dim;
    __shared__ float red[32];
    float p = 0.f;
    for (int i = t; i < dim; i += blockDim.x) p += qh[i] * kj[i];
    for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off, 32);
    if ((t & 31) == 0) red[t >> 5] = p;
    __syncthreads();
    if (t == 0) {
        float d = 0.f;
        for (int i = 0; i < (int) (blockDim.x >> 5); ++i) d += red[i];
        const float r = d > 0.f ? d : 0.f;
        atomicAdd(&scores[j], w[h] * wscale * r);
    }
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

}  // namespace

void gdp_pad_v(float* vpad, const float* vraw, int64_t steps, int64_t heads, int64_t v, int64_t d, void* stream) {
    const int64_t total = steps * heads * d;
    k_gdp_pad_v<<<(unsigned) ((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        vpad, vraw, steps, heads, v, d);
}

void gdp_take_v(float* out, const float* o128, int64_t heads, int64_t v, int64_t d, void* stream) {
    const int64_t total = heads * v;
    k_gdp_take_v<<<(unsigned) ((total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        out, o128, heads, v, d);
}

void stream_read(float* out, const float* streams, const float* w, int64_t n_embd, int n_stream, void* stream) {
    k_stream_read<<<(unsigned) ((n_embd + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        out, streams, w, (int) n_embd, n_stream);
}

void stream_write(float* streams, const float* mix, const float* w, const float* update, int64_t n_embd,
                  int n_stream, void* stream) {
    k_stream_write<<<(unsigned) ((n_embd + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        streams, mix, w, update, (int) n_embd, n_stream);
}

void add_scaled(float* dst, const float* src, float w, int64_t n, void* stream) {
    k_add_scaled<<<(unsigned) ((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(dst, src, w, n);
}

void relu2(const float* x, float* y, int64_t n, float cap, void* stream) {
    k_relu2<<<(unsigned) ((n + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(x, y, n, cap);
}

void router_sigmoid_topk(const float* logits, const float* bias, int32_t* ids, float* weights, int n_expert, int k,
                         float scale, void* stream) {
    const size_t sh = (size_t) 2 * (size_t) n_expert * sizeof(float);
    const int threads = n_expert < 512 ? 256 : 512;
    k_router<<<1, threads, sh, static_cast<cudaStream_t>(stream)>>>(logits, bias, ids, weights, n_expert, k, scale);
}

void gdp_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int64_t heads, int64_t cols,
                  float eps, void* stream) {
    const unsigned block = (unsigned) (cols < 256 ? cols : 256);
    k_gdp_out_norm<<<(unsigned) heads, block, 0, static_cast<cudaStream_t>(stream)>>>(o, z, ssm_norm, y,
                                                                                               cols, eps);
}

void layernorm(const float* x, const float* w, const float* b, float* y, int64_t rows, int64_t cols, float eps,
               void* stream) {
    // the block strides over the columns, so cap it: cols can be the 3072-wide embedding (the indexer's q norm)
    const unsigned block = (unsigned) (cols < 256 ? cols : 256);
    k_layernorm<<<(unsigned) rows, block, 0, static_cast<cudaStream_t>(stream)>>>(x, w, b, y, cols, eps);
}

void sdsa_attend(const float* q, const float* kc, const float* vc, int64_t n_kv, const int32_t* ids, int64_t n_ids,
                 float* out, int n_head, int head_dim, float scale, void* stream) {
    k_sdsa_attend<<<(unsigned) n_head, (unsigned) head_dim, 0, static_cast<cudaStream_t>(stream)>>>(
        q, kc, vc, n_kv, ids, n_ids, out, head_dim, scale);
}

void indexer_scores(const float* q_idx, const float* w, const float* k_idx, int64_t n_kv, int n_head, int dim,
                    float wscale, float* scores, void* stream) {
    k_indexer_scores<<<dim3((unsigned) n_kv, (unsigned) n_head), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        q_idx, w, k_idx, n_kv, n_head, dim, wscale, scores);
}

}  // namespace basalt::models::mistral5
