// src/models/mistral5/pack.hpp - the Mistral 5 .basalt pack as the loader sees it: the pack tools/convert/arch/mistral5.py
// writes from the llama.cpp GGUF (every tensor under its GGUF name and type in `gguf`, the routed experts by block in
// `experts`).  Geometry from the meta's gguf_kv, the blocks from the tensor table.
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/mistral5/kernels.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

/// A sublayer's mixer: a DeltaProduct, a sparse attention, or a dense MLP.
enum class Kind : int { Gdp, Sdsa, Mlp };

/// One sublayer of the forward: a mixer (with its block's shortcut MoE, if any) or a block's dense MLP. `layer` is the
/// GGUF block the tensors are named by (blk.<layer>.*): a block with a dense MLP is two sublayers of one `layer`.
struct Block {
    int layer = 0;
    Kind kind = Kind::Gdp;
    int moe = -1;   ///< the MoE layer's index among the experts' layers (-1: none)
};

struct Geometry {
    std::vector<Block> blocks;
    int n_embd = 0, n_ff = 0, n_vocab = 0;
    int64_t context_length = 0;
    float rms_eps = 1e-5f;
    // SDSA
    int n_head = 16, head_dim = 256, idx_heads = 4, idx_dim = 128, top_k = 2048;
    float idx_eps = 1e-6f;
    // GDP
    GdpShape gdp;
    // the wide residual
    float max_forget = 0.1f;   ///< unused: the GGUF carries the mixing matrices themselves
    // MoE
    int n_expert = 0, n_used = 0, n_ff_exp = 0, n_latent = 0, n_moe = 0;
    float routed_scale = 1.f, clamp = 16.f;
    // MTP
    int mtp_layers = 0, mtp_depth = 0;
    // vision
    bool vision = false;
    int v_layers = 0, v_width = 0, v_ff = 0, v_heads = 0, v_patch = 0, v_image = 0, v_merge = 0;
    float v_theta = 10000.f;
    int img_token = 10, img_break = 12, img_end = 13;

    int sdsa_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == Kind::Sdsa;
        return n;
    }
    int gdp_layers() const {
        int n = 0;
        for (const Block& b : blocks) n += b.kind == Kind::Gdp;
        return n;
    }
};

struct TensorRef {
    std::string name;
    int type = 0;
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
};

struct ExpertLayer {
    int gu_type = 0, d_type = 0;
    uint64_t offset = 0, blob_bytes = 0;   ///< offset inside the experts section
};

struct Pack {
    core::ModelFile file;
    Geometry geo;
    std::map<std::string, TensorRef> tensors;
    std::vector<ExpertLayer> experts;      ///< per MoE layer, the MTP block's last when it has one
    core::FileRange experts_range;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a Mistral 5 pack, is malformed or has a layout this engine
/// does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::mistral5
