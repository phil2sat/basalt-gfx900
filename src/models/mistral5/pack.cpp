// src/models/mistral5/pack.cpp - reads the Mistral 5 pack's meta section and experts layout.
#include "models/mistral5/pack.hpp"

#include <algorithm>
#include <sstream>
#include <utility>

namespace basalt::models::mistral5 {
namespace {

using core::Json;

constexpr int kTypeMxfp4 = 39;

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || arch->s != "mistral5") {
        err = path + ": not a mistral5 pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    const auto find_key = [&](const std::string& s) {
        const Json* j = kv->get("mistral5." + s);
        return j ? j : kv->get("nemochonk." + s);
    };
    std::string missing;
    // a number, or the largest entry of a per-block array
    const auto opt = [&](const std::string& s, double d) {
        const Json* j = find_key(s);
        if (!j) return d;
        if (j->is_number()) return j->num();
        if (!j->is_array()) return d;
        double m = 0;
        for (const Json& x : j->items)
            if (x.is_number()) m = std::max(m, x.num());
        return m;
    };
    const auto num = [&](const std::string& s) {
        if (!find_key(s) && missing.empty()) missing = "mistral5." + s;
        return opt(s, 0.0);
    };
    const core::ModelFile::Section* sec = p.file.find("gguf");
    if (!sec) {
        err = path + ": the pack has no gguf section";
        return false;
    }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        if (!t.get("offset")) {
            err = path + ": tensor " + name + " has no place in the gguf section";
            return false;
        }
        r.offset = sec->offset + t.get("offset")->u64();
        p.tensors.emplace(name, std::move(r));
    }

    Geometry& g = p.geo;
    const int n_block = (int) num("block_count");
    g.n_embd = (int) num("embedding_length");
    g.context_length = (int64_t) num("context_length");
    g.rms_eps = (float) opt("attention.layer_norm_rms_epsilon", 1e-5);
    g.n_head = (int) num("attention.head_count");
    g.head_dim = (int) num("attention.key_length");
    g.idx_heads = (int) num("attention.indexer.head_count");
    g.idx_dim = (int) num("attention.indexer.key_length");
    g.top_k = (int) num("attention.indexer.top_k");
    g.idx_eps = (float) opt("attention.layer_norm_epsilon", 1e-6);
    g.gdp.heads = (int) num("ssm.group_count");
    g.gdp.n = 3;   // Householder steps a token: llama.cpp fixes 3
    g.gdp.conv = (int) num("ssm.conv_kernel");
    const int gk = (int) num("ssm.state_size"), inner = (int) num("ssm.inner_size");
    const int gv = g.gdp.heads > 0 ? inner / g.gdp.heads : 0;
    const int streams = (int) num("hyper_connection.count");
    g.n_expert = (int) num("expert_count");
    g.n_used = (int) num("expert_used_count");
    g.n_ff_exp = (int) num("expert_feed_forward_length");
    g.n_latent = (int) num("moe_latent_size");
    g.routed_scale = (float) opt("expert_weights_scale", 1.0);
    g.clamp = (float) opt("activation_clamp", 16.0);
    g.mtp_layers = 0;   // the drafter is a separate GGUF: not loaded
    g.mtp_depth = 0;
    g.vision = false;   // the pack's projector GGUF (vision/mmproj) has no encoder in this engine yet
    if (!missing.empty()) {
        err = path + ": meta.gguf_kv lacks " + missing;
        return false;
    }
    if (const TensorRef* t = p.find("token_embd.weight"); t && t->shape.size() == 2) g.n_vocab = (int) t->shape[1];

    // the sublayers, by the tensors each block carries; the widest dense product outside the experts sizes the scratch
    g.blocks.clear();
    g.n_moe = 0;
    g.n_ff = 0;
    std::vector<int> moe_block;
    for (int l = 0; l < n_block; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        Block mixer;
        mixer.layer = l;
        if (p.find(b + "indexer.attn_k.weight")) mixer.kind = Kind::Sdsa;
        else if (p.find(b + "ssm_conv1d.weight")) mixer.kind = Kind::Gdp;
        else {
            err = path + ": block " + std::to_string(l) + " has neither DeltaProduct nor indexer tensors";
            return false;
        }
        if (p.find(b + "ffn_gate_inp.weight")) {
            mixer.moe = g.n_moe++;
            moe_block.push_back(l);
        }
        g.blocks.push_back(mixer);
        for (const char* n : {"ffn_up.weight", "ffn_up_shexp.weight"})
            if (const TensorRef* t = p.find(b + n); t && t->shape.size() == 2) g.n_ff = std::max(g.n_ff, (int) t->shape[1]);
        if (mixer.moe < 0 && p.find(b + "ffn_up.weight")) g.blocks.push_back({l, Kind::Mlp, -1});
    }

    if (g.n_embd % 256 || g.n_vocab <= 0 || g.n_ff <= 0 || g.n_ff % 256 || streams != kStreams || gk != kGdpK ||
        gv != kGdpV || g.gdp.n > kGdpMaxN || g.head_dim != kSdsaHeadDim || g.n_head > kSdsaMaxHeads ||
        g.idx_dim != kIdxDim || g.idx_heads > kIdxMaxHeads || g.n_expert > 512 || g.n_used > 16 || g.n_latent % 256 ||
        g.n_ff_exp % 256 || g.top_k <= 0 || g.top_k % 128) {
        err = path + ": a Mistral 5 geometry this engine does not run (width " + std::to_string(g.n_embd) + ", vocab " +
              std::to_string(g.n_vocab) + ", ffn " + std::to_string(g.n_ff) + ", streams " + std::to_string(streams) +
              ", state " + std::to_string(gk) + "/" + std::to_string(gv) + ", head " + std::to_string(g.head_dim) +
              ", top_k " + std::to_string(g.top_k) + ")";
        return false;
    }

    p.experts_range = p.file.range("experts");
    std::vector<uint8_t> text;
    if (!p.file.read("experts.layout", text, err)) return false;
    std::istringstream in(std::string(text.begin(), text.end()));
    std::string line;
    p.experts.assign((size_t) g.n_moe, ExpertLayer{});
    std::vector<bool> seen((size_t) g.n_moe, false);
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream ls(line);
        long long block, gu, dt;
        unsigned long long off, by;
        if (!(ls >> block >> gu >> dt >> off >> by)) {
            err = "experts.layout: bad line '" + line + "'";
            return false;
        }
        if (gu != kTypeMxfp4 || dt != kTypeMxfp4) {
            err = "experts.layout: this engine runs MXFP4 experts only, not types " + std::to_string(gu) + "/" +
                  std::to_string(dt);
            return false;
        }
        const auto it = std::find(moe_block.begin(), moe_block.end(), (int) block);
        if (it == moe_block.end() || seen[(size_t) (it - moe_block.begin())]) {
            err = "experts.layout: block " + std::to_string(block) + " has no router or is listed twice";
            return false;
        }
        const size_t l = (size_t) (it - moe_block.begin());
        p.experts[l] = {(int) gu, (int) dt, off, by};
        seen[l] = true;
    }
    for (int l = 0; l < g.n_moe; ++l)
        if (!seen[(size_t) l]) {
            err = "experts.layout lists no experts for block " + std::to_string(moe_block[(size_t) l]);
            return false;
        }
    return true;
}

}  // namespace basalt::models::mistral5
