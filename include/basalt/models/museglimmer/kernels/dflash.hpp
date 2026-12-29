#pragma once

#include <cstdint>

namespace basalt::models::museglimmer::kernels {

/// Scale a device float buffer by one scalar.
void dflash_scale(float* values, int64_t count, float scale, void* stream);

/// Copy one target hidden-state tap into the row-major [row][tap][hidden] feature tensor.
void dflash_capture_tap(const float* hidden_rows, float* features, int rows, int hidden,
                        int tap, int tap_count, void* stream);

/// Transpose accepted verifier taps [tap][verify row][hidden] into [accepted row][tap][hidden].
void dflash_ingest_verify_taps(const float* verify_taps, float* features, int verify_stride,
                               int source_row, int rows, int hidden, int tap_count, void* stream);

/// Apply the assistant's per-head RMS K norm, NeoX RoPE, and write fp16 K/V rows to its sliding ring.
void dflash_store_kv(const float* key_rows, const float* value_rows, const float* key_norm,
                     uint16_t* key_cache, uint16_t* value_cache, int rows, int kv_heads, int head_dim,
                     int64_t pos0, int64_t cache_capacity, int rope_dims, float theta, float rope_scale,
                     float rms_epsilon, void* stream);

/// DFlash-2's two-side, two-tap dynamic convolution.
/// Input/dynamic/output rows are contiguous; dynamic layout is [row][group][tap][side].
void dflash_conv2(const float* x, const float* dynamic, const float* base, float* out,
                  int rows, int hidden, int group_size, int kernel_size, int side, void* stream);

/// Build the DFlash-2 selector lattice for block positions [1, rows).
/// Each lattice row contains top-k token IDs (as exact float integers), followed by the
/// top-k x top-k transition scores. The stride must be at least top_k + top_k * top_k.
// The lattice's first phase alone: lattice[row * stride + k], k < top_k, rows 1..rows-1.  `reference`: the previous
// one-block-per-row kernel (for the bench).
void dflash_selector_topk(const float* logits, float* lattice, int rows, int vocab, int stride, int top_k,
                          float logit_scale, float softcap, bool softcap_after_correction, bool reference, void* stream);

void dflash_selector_lattice(const float* logits, const float* selector_gate,
                             const uint16_t* predecessor, const uint16_t* successor,
                             const int32_t* anchor, float* lattice,
                             int rows, int vocab, int stride, int top_k, int rank,
                             float logit_scale, float softcap, bool softcap_after_correction, void* stream);

/// Walk the DFlash2 selector lattice, optionally sampling each conditional top-k distribution.
/// When sampling, q_ids and q_p receive rows-1 contiguous proposal distributions for target rejection sampling.
void dflash_selector_walk(const float* lattice, int rows, int stride, int top_k,
                          bool sample, bool collect_q, float temperature, float p_min, uint64_t seed, int64_t pos0,
                          int32_t* tokens, int32_t* q_ids, float* q_p, void* stream);


/// Run DFlash-2's non-causal block attention over one shared anchor window.
/// Queries are [rows][query_heads][head_dim], the fp16 cache is [cell][kv_heads][head_dim],
/// and every query row attends [max(0, pos0 - window + 1), hi).
/// The kernel is specialized for gfx900 wave64 and head_dim 128; it needs no scratch storage.
void dflash_block_attn(const float* q, const uint16_t* key_cache, const uint16_t* value_cache,
                       int rows, int query_heads, int kv_heads, int head_dim,
                       int64_t pos0, int64_t hi, int64_t window, int64_t cache_capacity,
                       float* out, void* stream);

}  // namespace basalt::models::museglimmer::kernels
