// src/models/museglimmer/meta.hpp - what the file's metadata says about the model: free of the runtime, so a CPU test
// can check it without linking the model.
//
// qwen4exp's reader, adapted to Muse Glimmer's keys: the pack carries the GGUF's `muse-glimmer.*` keys verbatim in its
// `geometry` section (see tools/convert/arch/museglimmer.py).  The widths that ARE the shape - hidden size, heads, head
// width, FFN width, window - are checked against the built shape together; the layer count, the context and the norms'
// numbers are the pack's own.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/museglimmer/decode/layout.hpp"
#include "basalt/models/museglimmer/shape.hpp"

#include <string>

namespace basalt::models::museglimmer {

/// The architecture name the pack's `gguf_kv` carries: the engine's model id `museglimmer` (upstream basalt's id).  The
/// converter renames llama.cpp's GGUF name `muse-glimmer` to it (tools/convert/arch/museglimmer.py:pack_kv).
inline constexpr const char* kGgufArch = "museglimmer";
/// The id the pack's `meta.arch` carries.
inline constexpr const char* kArch = "museglimmer";

/// A `muse-glimmer.<suffix>` metadata key: the GGUF's own name for it, which the pack carries in its `geometry`.
inline std::string kkey(const char* suffix) { return std::string(kGgufArch) + "." + suffix; }

/// The index of the shape a geometry's widths make, or -1 when they are none of them (there is one built shape).
inline int shape_of(const core::ModelGeometry& g) {
    for (int i = 0; i < kShapeCount; ++i) {
        const Shape& s = kShapes[i];
        if (s.embd == g.n_embd && s.heads == g.n_head && s.kv_heads == g.n_head_kv && s.ff == g.n_ff &&
            s.window == g.window && s.head_dim() == g.head_dim)
            return i;
    }
    return -1;
}

/// Makes the geometry's shape the one the kernels and planners run on (after `geometry_from_meta` accepted it).
inline void select_shape(const core::ModelGeometry& g) {
    if (const int i = shape_of(g); i >= 0) active_shape_index_ref() = i;
}

/// The geometry a pack's metadata states.  Every width a kernel depends on is read from the `muse-glimmer.*` keys and
/// checked against the built shape (`shape_of`); a pack whose metadata names another width is refused here with the
/// key and the width the kernels are built for, instead of running a kernel on a shape it does not take.  A key the
/// pack leaves out keeps the model's own value.
template <class Meta>   // a GgufFile, or anything with `const MetaValue* get(const char*) const`
inline std::string geometry_from_meta(const Meta& g, core::ModelGeometry& out) {
    const core::ModelGeometry built;   // what the kernels are built for
    out = built;
    struct Field {
        std::string key;
        int64_t* into;
        int64_t builtin;
        bool free;                     // the pack's own, or part of the shape (checked together below)
    };
    const Field fields[] = {
        {kkey("block_count"), &out.n_layers, built.n_layers, true},
        {kkey("expert_count"), &out.n_expert, built.n_expert, true},
        {kkey("embedding_length"), &out.n_embd, built.n_embd, false},
        {kkey("feed_forward_length"), &out.n_ff, built.n_ff, false},
        {kkey("attention.head_count"), &out.n_head, built.n_head, false},
        {kkey("attention.head_count_kv"), &out.n_head_kv, built.n_head_kv, false},
        {kkey("attention.key_length"), &out.head_dim, built.head_dim, false},
        {kkey("attention.sliding_window"), &out.window, built.window, false},
        {kkey("rope.dimension_count"), &out.n_rot, built.n_rot, false},
        {kkey("full_attention_interval"), &out.qsa_interval, built.qsa_interval, false},
    };
    std::string refused;
    for (const Field& f : fields) {
        const MetaValue* v = g.get(f.key);
        if (!v) continue;
        *f.into = (int64_t) v->u;
        if (!f.free && *f.into != f.builtin)
            refused += std::string(refused.empty() ? "" : "; ") + f.key + " = " + std::to_string(*f.into) +
                       ", the kernels are built for " + std::to_string(f.builtin);
    }
    // a dense model: no expert_count (llama.cpp writes none)
    if (!g.get(kkey("expert_count"))) out.n_expert = 0;
    // the norms' and the head's numbers: the pack's own (they are kernel arguments, not compile-time widths)
    auto read_f = [&](const char* suffix, double* into) {
        if (const MetaValue* v = g.get(std::string(kGgufArch) + "." + suffix)) {
            *into = v->type == MetaType::F64 ? v->f : (double) v->u;
        }
    };
    read_f("attention.layer_norm_rms_epsilon", &out.rms_eps);
    read_f("rope.freq_base", &out.rope_theta);
    read_f("final_logit_softcapping", &out.softcap);
    read_f("logit_scale", &out.logit_scale);
    read_f("post_attention_norm_epsilon", &out.post_eps);
    // the sliding-window pattern: llama.cpp writes one bool per layer, and the engine runs global layers every
    // `qsa_interval`th only (the predicate `is_global_layer`) - a pack whose pattern disagrees is refused here
    if (const MetaValue* v = g.get(kkey("attention.sliding_window_pattern"))) {
        const int64_t n = (int64_t) v->items.size();
        if (n != out.n_layers) {
            refused += std::string(refused.empty() ? "" : "; ") + kkey("attention.sliding_window_pattern") +
                       " names " + std::to_string(n) + " layers, the pack has " + std::to_string(out.n_layers);
        } else {
            for (int64_t l = 0; l < n; ++l) {
                const bool sliding = v->items[(size_t) l].u != 0;
                if (sliding == is_global_layer(out, l))
                    refused += std::string(refused.empty() ? "" : "; ") + kkey("attention.sliding_window_pattern") +
                               ": layer " + std::to_string(l) + " is " + (sliding ? "sliding" : "global") +
                               ", the engine runs global layers every " + std::to_string(out.qsa_interval) + "th only";
            }
        }
    }
    if (shape_of(out) < 0) {
        refused += std::string(refused.empty() ? "" : "; ") + "the widths (hidden, heads, key/value heads, FFN, window, head) (" +
                   std::to_string(out.n_embd) + ", " + std::to_string(out.n_head) + ", " + std::to_string(out.n_head_kv) + ", " +
                   std::to_string(out.n_ff) + ", " + std::to_string(out.window) + ", " + std::to_string(out.head_dim) +
                   ") are none of the built shapes: (" + std::to_string(built.n_embd) + ", " + std::to_string(built.n_head) +
                   ", " + std::to_string(built.n_head_kv) + ", " + std::to_string(built.n_ff) + ", " +
                   std::to_string(built.window) + ", " + std::to_string(built.head_dim) + ")";
    }
    // the rotated dims are the head width on the sliding layers (the global ones carry no rotary positions at all)
    if (out.n_rot != out.head_dim)
        refused += std::string(refused.empty() ? "" : "; ") + kkey("rope.dimension_count") + " = " +
                   std::to_string(out.n_rot) + ", the sliding layers rotate the whole head (" + std::to_string(out.head_dim) + ")";
    if (out.n_layers % out.qsa_interval != 0)
        refused += std::string(refused.empty() ? "" : "; ") + "the layer count is not whole groups of " +
                   std::to_string(out.qsa_interval);
    if (!out.dense())
        refused += std::string(refused.empty() ? "" : "; ") + kkey("expert_count") + " = " +
                   std::to_string(out.n_expert) + ", Muse Glimmer is dense (no routed experts)";
    return refused;
}

inline std::string validate_meta(const GgufFile& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch) return "missing general.architecture";
    if (arch->s != kGgufArch && arch->s != kArch)
        return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "' (or '" + kGgufArch +
               "' as the GGUF names it)";
    for (const char* key : {"muse-glimmer.block_count", "muse-glimmer.embedding_length",
                            "muse-glimmer.feed_forward_length", "muse-glimmer.attention.head_count",
                            "muse-glimmer.attention.head_count_kv", "muse-glimmer.attention.key_length",
                            "muse-glimmer.attention.sliding_window"})
        if (!g.get(key)) return std::string("missing ") + key;
    if (const MetaValue* t = g.get("tokenizer.ggml.tokens");
        t && t->type == MetaType::ARRAY && t->count != (uint64_t) kVocab)
        return "museglimmer's vocabulary is 202048 tokens";
    core::ModelGeometry geometry;
    return geometry_from_meta(g, geometry);
}

inline model::ModelDesc describe_meta(const GgufFile& g) {
    core::ModelGeometry geometry;
    geometry_from_meta(g, geometry);
    model::ModelDesc d;
    d.arch = kArch;
    d.n_layers = geometry.n_layers;
    d.n_embd = geometry.n_embd;
    d.n_expert = geometry.n_expert;
    d.n_expert_used = geometry.dense() ? 0 : geometry.n_expert_used;
    d.n_ff_exp = geometry.n_ff;
    d.n_vocab = kVocab;
    if (const MetaValue* v = g.get("muse-glimmer.context_length")) d.context_length = (int64_t) v->u;
    return d;
}

}  // namespace basalt::models::museglimmer
