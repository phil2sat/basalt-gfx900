// src/models/mistral5/pack.hpp - what a mistral5 (nemochonk) pack holds: the geometry its `nemochonk.*` metadata
// states and, per block, which mixer and which FFN its tensors name (ARCHITECTURE.md).
#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

/// The mixer of a block: the DeltaProduct (a gated delta-net with r Householder steps) or the sparse attention.
enum class Mixer { Gdp, Attn };
/// The block's FFN: none, a dense MLP (relu^2) or the latent mixture of experts.
enum class Ffn { None, Dense, Moe };

struct Block {
    Mixer mixer = Mixer::Gdp;
    Ffn ffn = Ffn::None;
};

/// The model's geometry: the pack's `nemochonk.*` metadata (llama.cpp's names) and the constants the architecture fixes.
struct Geometry {
    int64_t n_block = 0;          ///< llama.cpp's blocks: 40
    int64_t n_embd = 0;           ///< 3072
    int64_t n_head = 0;           ///< 16 sparse-attention query heads
    int64_t head_dim = 0;         ///< 256
    int64_t n_head_kv = 1;        ///< one key/value row a position
    int64_t idx_head = 0;         ///< 4
    int64_t idx_dim = 0;          ///< 128
    int64_t idx_topk = 0;         ///< 2048
    int64_t n_expert = 0;         ///< 512
    int64_t n_expert_used = 0;    ///< 10
    int64_t n_expert_shared = 0;  ///< 1
    int64_t n_ff_exp = 0;         ///< 4096
    int64_t latent = 0;           ///< 768
    int64_t n_ff_dense = 0;       ///< 12288
    int64_t n_stream = 0;         ///< 3 residual streams
    int64_t gdp_head = 0;         ///< 24
    int64_t gdp_d = 0;            ///< 128 (state size)
    int64_t gdp_v = 0;            ///< 64
    int64_t gdp_r = 0;            ///< 3 Householder steps
    int64_t gdp_conv = 0;         ///< 4
    int64_t n_vocab = 0;          ///< 262144
    int64_t context_length = 0;   ///< 1048576
    float rms_eps = 1e-5f;
    float idx_eps = 1e-6f;
    float expert_scale = 0.f;     ///< 3.16
    float relu_cap = 16.f;
    int64_t img_token = -1;
    int64_t img_break = -1;
    int64_t img_end = -1;
};

struct Pack {
    core::ModelFile file;
    Geometry g;
    std::vector<Block> blocks;     ///< g.n_block entries, in the pack's block order (0 .. n_block-1)
    bool open(const std::string& path, std::string& err);
};

}  // namespace basalt::models::mistral5
