// include/basalt/models/museglimmer/kernels/attn.hpp - Muse Glimmer's own kernels (the .bak versions, verified against llama.cpp): the causal window/global attention (decode and prompt forms) and three glue ops.
//
// The projections, the norms, the rotary positions and the KV writes are the shared ones (`native_mmvq` and
// `basalt::prefill::mmq` for the products, `rms_norm_rows`, `add_scaled`, `swiglu_scaled`, `attn_qk_prepare`,
// `dequant_f32`).  Here: the attention itself (32 query heads over 2 KV heads of 128, causal, a 2048 ring or the whole
// context) and the three element-wise steps of the layer (`glue.cu`: the weightless norm of the embedding rows, the
// sigmoid gate on the attention output, the head's scale and softcap).
//
// All activations are fp32 rows ([rows][width], row-major) and every pointer is device memory; `stream` is a HIP
// stream (null: the default stream).
#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"

#include <cstdint>

namespace basalt::models::museglimmer {

/// `out[r][c] = x[r][c] * rsqrt(mean_c x[r]^2 + eps)` — the weightless RMS norm (the embedding rows). `rows` rows of
/// `cols` values.
void rms_norm_rows_noweight(const float* x, float* out, int64_t rows, int64_t cols, float eps, void* stream);

/// `attn[i] *= sigmoid(gate[i])` over `n` values (`n` = rows * 32 * 128); `attn` in place.
void attn_gate_mul(float* attn, const float* gate, int64_t n, void* stream);

/// `logits[i] = cap * tanh(scale * logits[i] / cap)` over `n` values, in place.
void logit_softcap(float* logits, int64_t n, float scale, float cap, void* stream);

/// One decode window's attention: `T` rows (1 .. 8) of one sequence, row t at position `pos_dev[0] + t` READ FROM THE
/// DEVICE (the layer runs inside a captured graph, so no argument may carry the token), head width 128, `n_head` 32
/// query heads over `n_kv` 2 KV heads, scale 1/sqrt(128).  Row t sees the positions [max(0, pos_t - window + 1),
/// pos_t] (causal), position p in cache cell p % cap (`cap` the ring's capacity: the window on a sliding layer, the
/// context on a global one), the cell's pool row resolved through the page table (`k_table`/`v_table`, null: paged by
/// the cell itself; `page_size` cells a page, the pools [page][n_kv][page_size][head_dim] fp16).  `q` and `out` are
/// [T][n_head][128] fp32.  `splits` is the caller's key-split CAPACITY (1..kMaxSplits).  `work` is
/// `decode_work_floats(T)` floats of scratch.
void attn_decode(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, const int32_t* pos_dev, int T,
                 int64_t window, int64_t cap, int splits, const int32_t* k_table, const int32_t* v_table,
                 int page_size, float* work, float* out, void* stream);
/// The key-split CAPACITY a layer passes to `attn_decode`: the 2048 window over ~64 keys a split = 32 blocks a head
/// group (256 blocks over the card for the eight groups), and the split count is a capacity rather than a count read
/// from the position so a captured graph never changes its grid.
inline constexpr int kDecodeSplits = 32;

/// Scratch floats `attn_decode` takes.
int64_t decode_work_floats(int T);

/// One prompt chunk's attention: `T` rows (1 .. kChunk) of one sequence, row t at position `pos0 + t`, the same
/// geometry.  Every row is what attn_decode gives at its position (a row's bits do not depend on the rows beside it).
/// The cache holds the chunk's own cells already (attn_qk_prepare wrote them).  `work` is `prompt_work_floats(T)`.
void attn_prompt(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, int64_t pos0, int T, int64_t window,
                 int64_t cap, const int32_t* k_table, const int32_t* v_table, int page_size, float* work, float* out,
                 void* stream);
/// Scratch floats `attn_prompt` takes (its partial accumulators per (row, head) block).
int64_t prompt_work_floats(int T);

}  // namespace basalt::models::museglimmer
