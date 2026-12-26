// src/models/museglimmer/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test
// can check it without linking the model.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/museglimmer/shape.hpp"

#include <string>

namespace basalt::models::museglimmer {

/// The architecture name the GGUF metadata (and so the pack's `gguf_kv`) carries.
inline constexpr const char* kGgufArch = "muse-glimmer";
/// The id the pack's `meta.arch` carries.
inline constexpr const char* kArch = "museglimmer";

inline uint64_t key_u(const GgufFile& g, const char* suffix) {
    const MetaValue* v = g.get(std::string(kGgufArch) + "." + suffix);
    return v ? v->u : 0;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kGgufArch && arch->s != kArch)
        return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "' (or '" + kGgufArch +
               "' as the GGUF names it)";
    for (const char* k : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                          "attention.head_count_kv", "attention.key_length", "attention.sliding_window"})
        if (key_u(g, k) == 0) return std::string("missing or zero ") + kGgufArch + "." + k;
    if (key_u(g, "block_count") != (uint64_t) kLayers) return "museglimmer has 52 layers";
    if (key_u(g, "embedding_length") != (uint64_t) kEmbd) return "museglimmer is 6656 wide";
    if (key_u(g, "feed_forward_length") != (uint64_t) kFf) return "museglimmer's FFN is 19968 wide";
    if (key_u(g, "attention.head_count") != (uint64_t) kHeads ||
        key_u(g, "attention.head_count_kv") != (uint64_t) kKvHeads)
        return "museglimmer has 32 query heads over 2 key/value heads";
    if (key_u(g, "attention.key_length") != (uint64_t) kHeadDim) return "museglimmer's heads are 128 wide";
    if (key_u(g, "attention.sliding_window") != (uint64_t) kWindow) return "museglimmer's window is 2048";
    if (key_u(g, "expert_count") != 0) return "museglimmer is dense (no routed experts)";
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens"); t && t->type == MetaType::ARRAY &&
                                           t->count != (uint64_t) kVocab)
        return "museglimmer's vocabulary is 202048 tokens";
    return {};
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = kLayers;
    d.n_embd = kEmbd;
    d.n_vocab = kVocab;
    d.context_length = (int64_t) key_u(g, "context_length");
    return d;
}

}  // namespace basalt::models::museglimmer
