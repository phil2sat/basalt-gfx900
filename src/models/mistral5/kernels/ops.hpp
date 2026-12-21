// src/models/mistral5/kernels/ops.hpp - the Mistral 5 glue kernels that the fork's shared kernels do not carry:
// the three-stream residual (the GGUF's linear form: read = sum_s w[s] streams[s], write = mix @ streams + w (x) u),
// the squared ReLU of the dense MLP and the shared expert, the sigmoid router with its bias on the scores, the
// DeltaProduct's closing norm (SiLU gate, not the sigmoid), the indexer's LayerNorm, the sparse MQA attention and the
// indexer's scores.
//
// Every activation is an f32 row; f16 is never computed with anywhere (the fork's HIP rule). All calls enqueue on the
// given non-null stream and never allocate or wait.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

/// out[i] = sum_s w[s] * streams[s * n_embd + i]  (`streams` is [n_stream][n_embd]).
void stream_read(float* out, const float* streams, const float* w, int64_t n_embd, int n_stream, void* stream);

/// streams_new[s][i] = sum_k mix[s * n_stream + k] * streams[k][i] + w[s] * update[i]  (in place on `streams`).
void stream_write(float* streams, const float* mix, const float* w, const float* update, int64_t n_embd,
                  int n_stream, void* stream);

/// dst[i] += w * src[i]  (the routed experts' weighted sum, slot by slot).
void add_scaled(float* dst, const float* src, float w, int64_t n, void* stream);

/// y[i] = relu(cap * tanh(x[i] / cap))^2 (the soft-clamped squared ReLU of both FFNs).
void relu2(const float* x, float* y, int64_t n, float cap, void* stream);

/// The MoE router: probs = sigmoid(logits); the top-k of probs + bias (the bias in score space); the weights are the
/// unbiased probs of the chosen, divided by max(sum, 6.103515625e-5) and multiplied by `scale`.
void router_sigmoid_topk(const float* logits, const float* bias, int32_t* ids, float* weights, int n_expert, int k,
                         float scale, void* stream);

/// The DeltaProduct's closing norm, one RMS per head over `cols`:
///   y[h][j] = rms_norm(o[h] * silu(z[h]), eps) * ssm_norm[h * cols + j]
void gdp_out_norm(const float* o, const float* z, const float* ssm_norm, float* y, int64_t heads, int64_t cols,
                  float eps, void* stream);

/// vpad[step][head][d] = vraw[step][head][0..v) zero-padded to d (the DeltaProduct's value rows).
void gdp_pad_v(float* vpad, const float* vraw, int64_t steps, int64_t heads, int64_t v, int64_t d, void* stream);

/// out[head][v] = o128[head][0..v) (the state's first v columns, the padded ones dropped).
void gdp_take_v(float* out, const float* o128, int64_t heads, int64_t v, int64_t d, void* stream);

/// y[r][c] = (x - mean) / sqrt(var + eps) * w[c] + b[c]  (LLM_NORM, the indexer's norms).
void layernorm(const float* x, const float* w, const float* b, float* y, int64_t rows, int64_t cols, float eps,
               void* stream);

/// Sparse MQA attention over f32 cache rows: `q` is [n_head][head_dim], each `k`/`v` row is [head_dim]. With `ids`
/// the attended rows are ids[0.0..n_ids) (ascending positions), else rows 0..n_kv-1. Softmax in f32, `scale` on the
/// scores, `out` is [n_head][head_dim].
void sdsa_attend(const float* q, const float* kc, const float* vc, int64_t n_kv, const int32_t* ids, int64_t n_ids,
                 float* out, int n_head, int head_dim, float scale, void* stream);

/// The indexer's scores for one query against `n_kv` cached key rows:
///   score[j] = sum_h w[h] * wscale * relu(dot(q_idx[h], k_idx[j]))
/// (ggml_lightning_indexer; `wscale` is 1/sqrt(n_head * dim)).
void indexer_scores(const float* q_idx, const float* w, const float* k_idx, int64_t n_kv, int n_head, int dim,
                    float wscale, float* scores, void* stream);

}  // namespace basalt::models::mistral5
