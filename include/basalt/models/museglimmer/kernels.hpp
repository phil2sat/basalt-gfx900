// Native GFX900 Muse Glimmer attention and post-operation kernels.
#pragma once
#include <cstdint>

namespace basalt::models::museglimmer::kernels {

// Apply NeoX half-rotation RoPE to contiguous query and key heads. The model path uses the shared
// Qwen4 attn_qk_prepare implementation; this entry point remains as a standalone parity target.
void rope_qk(float* q, float* k, int n_heads, int n_kv_heads, int head_dim,
             int64_t position, float theta, void* stream);

// Single-token GQA over the F16 K/V cache written by basalt::kernels::attn_qk_prepare.
// Cache layout is [capacity][n_kv_heads][head_dim], separately for K and V.
void gqa_decode(const float* q, const uint16_t* k_cache, const uint16_t* v_cache, float* output,
                int n_heads, int n_kv_heads, int head_dim, int capacity,
                int key_begin, int key_end, float scale, void* stream);

// values[i] *= sigmoid(gate[i]).
void sigmoid_mul(float* values, const float* gate, int64_t n, void* stream);

// Convert the official GGUF interleaved Q/K projection layout to the NeoX layout consumed by attn_qk_prepare.
void interleaved_to_neox(const float* interleaved, float* neox, int n_heads, int head_dim, void* stream);

// Apply the source converter's norm-weight offset without rewriting the original GGUF tensor blocks.
void offset_values(float* values, int64_t n, float offset, void* stream);

// logits[i] = multiplier * logits[i], optionally followed by softcap * tanh(logits / softcap).
void transform_logits(float* logits, int64_t n, float multiplier, float softcap, void* stream);

}  // namespace basalt::models::museglimmer::kernels
