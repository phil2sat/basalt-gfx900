// Native GFX900 Muse Glimmer attention primitives.
#pragma once
#include <cstdint>
namespace basalt::models::museglimmer::kernels {
void rope_qk(float* q, float* k, int n_heads, int n_kv_heads, int head_dim,
             int64_t position, float theta, void* stream);
void cache_kv(const float* k, const float* v, float* k_cache, float* v_cache,
              int n_kv_heads, int head_dim, int capacity, int position, void* stream);
void gqa_decode(const float* q, const float* k_cache, const float* v_cache, float* output,
                int n_heads, int n_kv_heads, int head_dim, int capacity,
                int key_begin, int key_end, float scale, void* stream);
}  // namespace basalt::models::museglimmer::kernels
