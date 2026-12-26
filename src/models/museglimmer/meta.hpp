// Native Muse Glimmer GGUF metadata contract for GFX900.
#pragma once

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/model/adapter.hpp"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

inline constexpr const char* kArch = "muse-glimmer";
inline constexpr int kLayers = 52;
inline constexpr int kHidden = 6656;
inline constexpr int kFfn = 19968;
inline constexpr int kHeads = 32;
inline constexpr int kKvHeads = 2;
inline constexpr int kHeadDim = 128;
inline constexpr int kSlidingWindow = 2048;
inline constexpr int kVocab = 202048;

struct Geometry {
    int n_layers = kLayers;
    int n_embd = kHidden;
    int n_ff = kFfn;
    int n_head = kHeads;
    int n_kv = kKvHeads;
    int head_dim = kHeadDim;
    int n_vocab = kVocab;
    int64_t context_length = 0;
    float rms_eps = 1e-5f;
    float post_norm_eps = 1e-8f;
    float rope_theta = 10000.0f;
    float rope_theta_swa = 10000.0f;
    float output_multiplier = 1.0f;
    float logit_softcap = 0.0f;
    int sliding_window = kSlidingWindow;
    std::vector<uint8_t> sliding;
    // A zero theta denotes a global-attention layer without rotary positions.
    std::vector<float> layer_rope_theta;
};

template <class Meta>
inline const MetaValue* value(const Meta& g, const std::string& suffix) {
    const std::string key = std::string(kArch) + "." + suffix;
    return g.get(key.c_str());
}

template <class Meta>
inline uint64_t value_u(const Meta& g, const std::string& suffix, uint64_t fallback = 0) {
    const MetaValue* v = value(g, suffix);
    return v && v->is_num() ? v->u : fallback;
}

template <class Meta>
inline float value_f(const Meta& g, const std::string& suffix, float fallback) {
    const MetaValue* v = value(g, suffix);
    return v && v->is_num() ? static_cast<float>(v->num()) : fallback;
}

template <class Meta>
inline std::string validate_meta(const Meta& g) {
    const MetaValue* arch = g.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING) return "missing general.architecture";
    if (arch->s != kArch) return "architecture is '" + arch->s + "', this adapter requires '" + kArch + "'";

    struct Field {
        const char* key;
        uint64_t expected;
    };
    constexpr Field fields[] = {
        {"block_count", kLayers},
        {"embedding_length", kHidden},
        {"feed_forward_length", kFfn},
        {"attention.head_count", kHeads},
        {"attention.head_count_kv", kKvHeads},
        {"attention.key_length", kHeadDim},
        {"attention.sliding_window", kSlidingWindow},
    };
    for (const Field& field : fields) {
        const MetaValue* v = value(g, field.key);
        if (!v || !v->is_num()) return std::string(kArch) + "." + field.key + " is missing";
        if (v->u != field.expected) {
            return std::string(kArch) + "." + field.key + " is " + std::to_string(v->u) +
                   "; this GFX900 port requires " + std::to_string(field.expected);
        }
    }

    if (const MetaValue* v = value(g, "attention.value_length"); v && (!v->is_num() || v->u != kHeadDim)) {
        return "muse-glimmer.attention.value_length must be 128";
    }

    const MetaValue* pattern = value(g, "attention.sliding_window_pattern");
    if (!pattern || pattern->type != MetaType::ARRAY || pattern->elem != MetaType::BOOL ||
        pattern->count != kLayers || pattern->items.size() < kLayers) {
        return "missing or malformed muse-glimmer.attention.sliding_window_pattern";
    }
    for (int i = 0; i < kLayers; ++i) {
        const bool expected = (i % 4) != 3;
        if ((pattern->items[static_cast<size_t>(i)].u != 0) != expected) {
            return "muse-glimmer.attention.sliding_window_pattern must be "
                   "[sliding, sliding, sliding, global] repeating";
        }
    }

    const MetaValue* tokens = g.get("tokenizer.ggml.tokens");
    if (!tokens || tokens->type != MetaType::ARRAY || tokens->count != kVocab) {
        return "Muse Glimmer requires its 202048-token GPT-2 BPE vocabulary";
    }
    const MetaValue* tokenizer_model = g.get("tokenizer.ggml.model");
    if (!tokenizer_model || tokenizer_model->type != MetaType::STRING || tokenizer_model->s != "gpt2") {
        return "Muse Glimmer requires tokenizer.ggml.model='gpt2'";
    }
    const MetaValue* tokenizer_pre = g.get("tokenizer.ggml.pre");
    if (!tokenizer_pre || tokenizer_pre->type != MetaType::STRING ||
        (tokenizer_pre->s != "gpt-4o" && tokenizer_pre->s != "llama4")) {
        return "Muse Glimmer requires the GPT-4o/o200k tokenizer pre-tokenizer ('gpt-4o' or 'llama4')";
    }

    if (const MetaValue* experts = value(g, "expert_count"); experts && experts->is_num() && experts->u != 0) {
        return "this Muse Glimmer port supports the dense text model, not an MoE variant";
    }

    for (const char* key : {"rope.freq_base", "rope.freq_base_swa"}) {
        const MetaValue* v = value(g, key);
        if (v && (!v->is_num() || !std::isfinite(v->num()) || v->num() <= 0.0)) {
            return std::string(kArch) + "." + key + " must be finite and positive";
        }
    }
    for (const char* key : {"attention.layer_norm_rms_epsilon", "attention.post_norm_epsilon", "logit_scale",
                            "final_logit_softcapping"}) {
        const MetaValue* v = value(g, key);
        if (v && (!v->is_num() || !std::isfinite(v->num()) ||
                  (std::string(key) != "final_logit_softcapping" && v->num() <= 0.0) ||
                  (std::string(key) == "final_logit_softcapping" && v->num() < 0.0))) {
            return std::string(kArch) + "." + key + " has an invalid value";
        }
    }
    return {};
}

template <class Meta>
inline Geometry geometry_from_meta(const Meta& g) {
    Geometry geo;
    geo.context_length = static_cast<int64_t>(value_u(g, "context_length", 0));
    geo.rms_eps = value_f(g, "attention.layer_norm_rms_epsilon", geo.rms_eps);
    geo.post_norm_eps = value_f(g, "attention.post_norm_epsilon", geo.post_norm_eps);
    geo.rope_theta = value_f(g, "rope.freq_base", geo.rope_theta);
    // llama.cpp defaults the SWA base to the ordinary base when the optional key is absent.
    geo.rope_theta_swa = value_f(g, "rope.freq_base_swa", geo.rope_theta);
    geo.output_multiplier = value_f(g, "logit_scale", geo.output_multiplier);
    geo.logit_softcap = value_f(g, "final_logit_softcapping", geo.logit_softcap);
    geo.sliding_window = static_cast<int>(value_u(g, "attention.sliding_window", kSlidingWindow));

    const MetaValue* pattern = value(g, "attention.sliding_window_pattern");
    if (pattern) {
        geo.sliding.reserve(kLayers);
        geo.layer_rope_theta.reserve(kLayers);
        for (int i = 0; i < kLayers; ++i) {
            const bool local = pattern->items[static_cast<size_t>(i)].u != 0;
            geo.sliding.push_back(local ? 1 : 0);
            geo.layer_rope_theta.push_back(local ? geo.rope_theta_swa : 0.0f);
        }
    }
    return geo;
}

template <class Meta>
inline model::ModelDesc describe_meta(const Meta& g) {
    model::ModelDesc desc;
    desc.arch = kArch;
    desc.n_layers = kLayers;
    desc.n_embd = kHidden;
    desc.n_vocab = kVocab;
    desc.context_length = static_cast<int64_t>(value_u(g, "context_length", 0));
    return desc;
}

}  // namespace basalt::models::museglimmer
