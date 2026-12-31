// src/models/mistral5/pack.cpp - reading the pack's geometry and its block table.
#include "models/mistral5/pack.hpp"
#include "basalt/artifact/gguf_reader.hpp"

#include <exception>
#include <map>

namespace basalt::models::mistral5 {
namespace {

// The pack's keys carry the model's own name (tools/convert/arch/mistral5.py renames the GGUF's `nemochonk.*`);
// an unconverted pack is still read behind it.
const core::Json* kv(const core::Json& gguf_kv, const std::string& key) {
    const core::Json* v = gguf_kv.get("mistral5." + key);
    return v ? v : gguf_kv.get("nemochonk." + key);
}

int64_t kv_int(const core::Json& gguf_kv, const std::string& key, int64_t dflt = 0) {
    const core::Json* v = kv(gguf_kv, key);
    return v && v->is_number() ? v->i64() : dflt;
}

double kv_flt(const core::Json& gguf_kv, const std::string& key, double dflt = 0.0) {
    const core::Json* v = kv(gguf_kv, key);
    return v && v->is_number() ? v->num() : dflt;
}

/// The widest entry of an array-valued key (expert_feed_forward_length / feed_forward_length are per block).
int64_t kv_arr_max(const core::Json& gguf_kv, const std::string& key) {
    const core::Json* v = kv(gguf_kv, key);
    if (!v || !v->is_array()) return v && v->is_number() ? v->i64() : 0;
    int64_t m = 0;
    for (const core::Json& x : v->items) m = x.is_number() && x.i64() > m ? x.i64() : m;
    return m;
}

}  // namespace

bool Pack::open(const std::string& path, std::string& err) {
    if (!file.open(path, err)) return false;
    if (!file.load_meta(err)) return false;
    if (!file.register_gguf_view(err)) return false;
    const core::Json& meta = file.meta();
    const core::Json* arch = meta.get("arch");
    if (!arch || arch->s != "mistral5") {
        err = "not a mistral5 pack (meta.arch is " + (arch ? "'" + arch->s + "'" : std::string("missing")) + ")";
        return false;
    }
    const core::Json* gguf = meta.get("gguf_kv");
    if (!gguf || !gguf->is_object()) {
        err = "the pack has no gguf_kv metadata";
        return false;
    }
    Geometry& g = this->g;
    g.n_block = kv_int(*gguf, "block_count");
    g.n_embd = kv_int(*gguf, "embedding_length");
    g.n_head = kv_int(*gguf, "attention.head_count");
    g.head_dim = kv_int(*gguf, "attention.key_length");
    g.n_head_kv = 1;
    g.idx_head = kv_int(*gguf, "attention.indexer.head_count");
    g.idx_dim = kv_int(*gguf, "attention.indexer.key_length");
    g.idx_topk = kv_int(*gguf, "attention.indexer.top_k");
    g.n_expert = kv_int(*gguf, "expert_count");
    g.n_expert_used = kv_int(*gguf, "expert_used_count");
    g.n_expert_shared = kv_int(*gguf, "expert_shared_count");
    g.n_ff_exp = kv_arr_max(*gguf, "expert_feed_forward_length");
    g.latent = kv_int(*gguf, "moe_latent_size");
    g.n_ff_dense = kv_arr_max(*gguf, "feed_forward_length");
    g.n_stream = (int64_t) kv_int(*gguf, "hyper_connection.count");
    g.gdp_head = kv_int(*gguf, "ssm.group_count");
    g.gdp_d = kv_int(*gguf, "ssm.state_size");
    g.gdp_conv = kv_int(*gguf, "ssm.conv_kernel");
    g.gdp_r = 3;                                    // Householder steps: llama.cpp fixes 3 (ssm_householder_count)
    g.gdp_v = g.gdp_head > 0 ? kv_int(*gguf, "ssm.inner_size") / g.gdp_head : 0;
    if (const core::Json* t = gguf->get("tokenizer.ggml.tokens")) g.n_vocab = t->is_array() ? (int64_t) t->count : 0;
    {
        try {
            // The .basalt GGUF section contains tensor payloads, not a standalone GGUF header.
            // ModelFile registers a virtual GGUF view backed by meta.gguf_kv and meta.tensors.
            basalt::GgufFile source(file.path());
            const basalt::MetaValue* tokens = source.get("tokenizer.ggml.tokens");
            if (tokens != nullptr && tokens->type == basalt::MetaType::ARRAY &&
                tokens->elem == basalt::MetaType::STRING && tokens->items.size() == tokens->count) {
                for (size_t i = 0; i < tokens->items.size(); ++i) {
                    const std::string& token = tokens->items[i].s;
                    if (token == "[IMG]") g.img_token = (int64_t) i;
                    else if (token == "[IMG_BREAK]") g.img_break = (int64_t) i;
                    else if (token == "[IMG_END]") g.img_end = (int64_t) i;
                }
            }
        } catch (const std::exception& e) {
            err = std::string("cannot read tokenizer metadata from the .basalt GGUF view: ") + e.what();
            return false;
        }
    }
    g.context_length = kv_int(*gguf, "context_length");
    g.rms_eps = (float) kv_flt(*gguf, "attention.layer_norm_rms_epsilon", 1e-5);
    g.idx_eps = (float) kv_flt(*gguf, "attention.layer_norm_epsilon", 1e-6);
    g.expert_scale = (float) kv_flt(*gguf, "expert_weights_scale", 1.0);
    g.relu_cap = 16.f;
    if (g.n_block <= 0 || g.n_embd != 3072 || g.n_expert != 512 || g.n_expert_used != 10 || g.latent != 768 ||
        g.n_stream != 3 || g.gdp_head != 24 || g.gdp_d != 128 || g.gdp_v != 64 || g.gdp_conv != 4 ||
        g.n_head != 16 || g.head_dim != 256 || g.idx_head != 4 || g.idx_dim != 128 || g.n_ff_exp != 4096) {
        err = "the pack's nemochonk geometry is not Mistral 5 Nano's (see ARCHITECTURE.md)";
        return false;
    }
    // the block table: which tensors the block carries
    const core::Json* tensors = meta.get("tensors");
    if (!tensors || !tensors->is_object()) {
        err = "the pack has no tensor table (meta.tensors)";
        return false;
    }
    blocks.assign((size_t) g.n_block, Block{});
    std::vector<bool> has_ssm((size_t) g.n_block, false), has_idx((size_t) g.n_block, false),
                      has_moe((size_t) g.n_block, false), has_mlp((size_t) g.n_block, false);
    for (const auto& [name, _] : tensors->members) {
        if (name.rfind("blk.", 0) != 0) continue;
        const size_t dot = name.find('.', 5);
        int64_t blk = 0;
        try { blk = std::stoll(name.substr(4, dot - 4)); } catch (...) { continue; }
        if (blk < 0 || blk >= g.n_block) continue;
        const std::string rest = name.substr(dot + 1);
        if (rest.rfind("ssm_", 0) == 0) has_ssm[(size_t) blk] = true;
        else if (rest.rfind("indexer.", 0) == 0) has_idx[(size_t) blk] = true;
        else if (rest == "ffn_gate_inp.weight") has_moe[(size_t) blk] = true;
        else if (rest == "ffn_up.weight") has_mlp[(size_t) blk] = true;
    }
    for (int64_t l = 0; l < g.n_block; ++l) {
        Block& b = blocks[(size_t) l];
        b.mixer = has_idx[(size_t) l] ? Mixer::Attn : Mixer::Gdp;
        b.ffn = has_moe[(size_t) l] ? Ffn::Moe : has_mlp[(size_t) l] ? Ffn::Dense : Ffn::None;
        if (b.mixer == Mixer::Attn && b.ffn != Ffn::Moe) {
            err = "block " + std::to_string(l) + " is a sparse-attention block without experts";
            return false;
        }
        if (b.mixer == Mixer::Gdp && !has_ssm[(size_t) l]) {
            err = "block " + std::to_string(l) + " has neither DeltaProduct nor indexer tensors";
            return false;
        }
    }
    return true;
}

}  // namespace basalt::models::mistral5
