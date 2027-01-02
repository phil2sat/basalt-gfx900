// src/models/mistral5/kernels/ops.hpp - the Mistral 5 glue kernels that the fork's shared kernels do not carry:
// the three-stream residual (the GGUF's linear form: read = sum_s w[s] streams[s], write = mix @ streams + w (x) u),
// the squared ReLU of the dense MLP and the shared expert, the sigmoid router with its bias on the scores, the
// DeltaProduct's closing norm (SiLU gate, not the sigmoid), the indexer's LayerNorm, the sparse MQA attention and the
// indexer's scores.
//
// Every activation is an f32 row; f16 is never computed with anywhere (the fork's HIP rule). All calls enqueue on the
// given non-null stream and never allocate or wait.
#pragma once

#include <cstddef>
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
                 float* out, float* scratch, int n_head, int head_dim, float scale, void* stream);

/// The floats the split-K attention's scratch needs for `cells` attended positions.
int64_t sdsa_scratch_floats(int n_head, int head_dim, int64_t cells);

/// The indexer's top-k on the device: the `topk` highest scores (ties to the lower index), the ids ascending.
void sdsa_topk(const float* scores, int64_t n_kv, int topk, int32_t* ids, void* stream);
/// The same for `rows` prompt rows in one launch: row r (0..rows-1) is scores + r*stride over its `n_base + r + 1`
/// visible keys, its ids go to ids + r*topk.
void sdsa_topk_rows(const float* scores, int64_t stride, int64_t n_base, int rows, int topk, int32_t* ids,
                    void* stream);

/// The indexer's scores for one query against `n_kv` cached key rows:
///   score[j] = sum_h w[h] * wscale * relu(dot(q_idx[h], k_idx[j]))
/// (ggml_lightning_indexer; `wscale` is 1/sqrt(n_head * dim)).
void combine_weighted_rows(float* out, const float* rows, const float* w, int n_rows, int n_embd, void* stream);
void indexer_scores(const float* q_idx, const float* w, const float* k_idx, int64_t n_kv, int n_head, int dim,
                    float wscale, float* scores, void* stream);

/// dst[r] = src[ids[r]]  (rows of `width` floats), the grouped experts' activation gather.
void gather_rows(float* dst, const float* src, const int32_t* ids, int64_t m, int64_t width, void* stream);
/// dst[ids[r]] += weights[r] * src[r]  (atomic per element: a row may be routed to several experts).
void scatter_add_rows(float* dst, const float* src, const int32_t* ids, const float* weights, int64_t m,
                      int64_t width, void* stream);

}  // namespace basalt::models::mistral5

namespace basalt::models::mistral5 {

// ---- the batched (prompt chunk) forms: T tokens, row-major, the token the slow index ----------------

/// out[t][i] = sum_s w[s] * streams[t][s * n_embd + i]  (streams is [T][n_stream][n_embd]).
void stream_read_rows(float* out, const float* streams, const float* w, int64_t T, int64_t n_embd, int n_stream,
                      void* stream);
/// streams_new[t][s][i] = sum_k mix[s * n_stream + k] * streams[t][k][i] + w[s] * update[t][i]  (in place).
void stream_write_rows(float* streams, const float* mix, const float* w, const float* update, int64_t T,
                       int64_t n_embd, int n_stream, void* stream);

/// The DeltaProduct's 4-tap conv over T tokens with the carried history ([channels][3], oldest first), then SiLU.
/// qkv is [T][channels]; the history is updated to the chunk's last three inputs.
void gdp_conv_rows(float* history, const float* qkv, const float* conv_w, float* silu_out, int64_t T,
                   int64_t channels, void* stream);

/// Splits the mixed conv rows [T][channels] into contiguous q [T][h*d], k [T][r*h*d] and v [T][r*h*d] (v zero-padded
/// from v_dim to d).
void gdp_unpack_rows(const float* mixed, float* q, float* k, float* vpad, int64_t T, int64_t heads, int64_t d,
                     int64_t v_dim, int64_t steps, void* stream);

/// gate[t][h] = softplus(alpha[t][h] + dt[h]) * ssm_a[h]  over T tokens.
void gdp_gate_rows(const float* alpha, const float* dt, const float* ssm_a, float* gate, int64_t T, int64_t heads,
                   void* stream);

/// The DeltaProduct recurrence over T tokens: r steps each, decay at step 0, read at step r-1, state [h][d][d].
/// q/k: [T][h*d] (and [T][r*h*d] for k), v: [T][r*h*d] (padded), beta: [T][r*h], gate: [T][h], out: [T][h*d]
/// (the state's first v_dim columns copied to the first v_dim of each head's row, zeroed past it).
void gdp_scan_rows(float* state, const float* q, const float* k, const float* v, const float* gate,
                   const float* beta, float* out, int64_t T, int64_t heads, int64_t d, int64_t v_dim,
                   int64_t steps, void* stream);

/// out[t][h][j] = rms(o[t][h] * silu(z[t][h]), eps) * ssm_norm[h][j]  (T rows of `heads` groups of `cols`).
void gdp_out_norm_rows(const float* o, const float* z, const float* ssm_norm, float* y, int64_t T, int64_t heads,
                       int64_t cols, float eps, void* stream);

/// y[t][c] = (x - mean) / sqrt(var + eps) * w[c] + b[c] over T rows of `cols`.
void layernorm_rows(const float* x, const float* w, const float* b, float* y, int64_t T, int64_t cols, float eps,
                    void* stream);

/// The MoE router over T rows: probs = sigmoid(logits t), top-k of probs + bias, weights as router_sigmoid_topk.
void router_sigmoid_topk_rows(const float* logits, const float* bias, int32_t* ids, float* weights, int64_t T,
                              int n_expert, int k, float scale, void* stream);

/// Sparse MQA attention for T queries at positions pos0..pos0+T-1 against a cache of n_kv rows (rows 0..pos0+t are
/// visible to query t).  `ids` (optional, [n_ids] shared by all queries): the selected key rows per query are
/// intersected with the causal bound.  q is [T][n_head][head_dim], out the same.
void sdsa_attend_rows(const float* q, const float* kc, const float* vc, int64_t n_kv, int64_t pos0,
                      const int32_t* ids, int64_t n_ids, float* out, int64_t T, int n_head, int head_dim, float scale,
                      void* stream);

/// The prompt path's attention past top_k keys: `rows` queries (query r sits at position n_base + r), each over its
/// own `topk` selected ids (ids + r * topk). q and out are [rows][n_head][head_dim]; head_dim is 256. `scratch` holds
/// sdsa_selected_scratch_floats(rows, n_head, topk) floats.
size_t sdsa_selected_scratch_floats(int64_t rows, int n_head, int topk);
void sdsa_attend_selected(const float* q, const float* kc, const float* vc, const int32_t* ids, int topk,
                          int64_t n_base, float* scratch, float* out, int64_t rows, int n_head, int head_dim,
                          float scale, void* stream);

/// The indexer scores for T queries against the cached key rows:
/// scores[t][j] = sum_h w[t][h] * wscale * relu(dot(q_idx[t][h], k_idx[j]))  (j in 0..n_kv-1)
void indexer_scores_rows(const float* q_idx, const float* w, const float* k_idx, int64_t T, int64_t n_kv,
                         int n_head, int dim, float wscale, float* scores, void* stream);

/// dst[r] = src[ids[r]]  (rows of `width` floats), the grouped experts' activation gather.
void gather_rows(float* dst, const float* src, const int32_t* ids, int64_t m, int64_t width, void* stream);
/// dst[ids[r]] += weights[r] * src[r]  (atomic per element: a row may be routed to several experts).
void scatter_add_rows(float* dst, const float* src, const int32_t* ids, const float* weights, int64_t m,
                      int64_t width, void* stream);

}  // namespace basalt::models::mistral5
