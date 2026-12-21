// src/models/mistral5/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test can
// check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <string>

namespace basalt::models::mistral5 {

/// The architecture name the GGUF metadata (and so the pack's `gguf_kv`) carries.
inline constexpr const char* kGgufArch = "nemochonk";
/// The id of the model (the converter's pack carries it in `meta.arch`).
inline constexpr const char* kArch = "mistral5";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kGgufArch) + "." + suffix);   // the keys keep the GGUF's prefix in both
    return v ? v->u : 0;
}

/// A key's value: an array counts as present when it has entries (expert_feed_forward_length is one).
inline bool key_present(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kGgufArch) + "." + suffix);
    if (!v) return false;
    return v->type == MetaType::ARRAY ? v->count > 0 : v->u != 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kGgufArch && arch->s != kArch)
        return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "' (or '" + kGgufArch + "' as the GGUF names it)";
    for (const char* k : {"block_count", "embedding_length", "expert_count", "expert_used_count",
                          "expert_feed_forward_length", "moe_latent_size", "attention.head_count",
                          "attention.indexer.top_k", "ssm.conv_kernel", "ssm.state_size", "hyper_connection.count"})
        if (!key_present(g, k)) return std::string("missing or zero ") + kGgufArch + "." + k;
    if (key_u(g, "embedding_length") != 3072) return "mistral5 is 3072 wide";
    if (key_u(g, "expert_count") != 512 || key_u(g, "expert_used_count") != 10)
        return "mistral5 routes 10 of 512 experts a layer";
    if (key_u(g, "moe_latent_size") != 768) return "mistral5's experts work in a latent of 768 values";
    if (key_u(g, "hyper_connection.count") != 3) return "mistral5 keeps three residual streams";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = (int64_t) key_u(g, "block_count");
    d.n_embd = (int64_t) key_u(g, "embedding_length");
    d.n_expert = (int64_t) key_u(g, "expert_count");
    d.n_expert_used = (int64_t) key_u(g, "expert_used_count");
    d.n_expert_shared = (int64_t) key_u(g, "expert_shared_count");
    d.context_length = (int64_t) key_u(g, "context_length");
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens")) d.n_vocab = (int64_t) t->count;
    // the expert width is per layer in the metadata (0 on a layer without experts): the widest one is the model's
    if (const MetaValue* ff = g.get(std::string(kGgufArch) + ".expert_feed_forward_length")) {
        for (const MetaValue& v : ff->items) d.n_ff_exp = d.n_ff_exp > (int64_t) v.u ? d.n_ff_exp : (int64_t) v.u;
    }
    return d;
}

}  // namespace basalt::models::mistral5
