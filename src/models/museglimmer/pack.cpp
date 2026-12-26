// src/models/museglimmer/pack.cpp - reads the Muse Glimmer pack's meta section, its tensor table (the `gguf` section's
// tensors from meta.tensors) and checks the geometry and every shape.
#include "models/museglimmer/pack.hpp"
#include "models/museglimmer/meta.hpp"

#include <cstdio>
#include <sstream>

namespace basalt::models::museglimmer {
namespace {

using core::Json;

constexpr int kTypeF32 = 0, kTypeQ4_0 = 2, kTypeQ5_0 = 6, kTypeQ8_0 = 8, kTypeQ3_K = 11, kTypeQ4_K = 12, kTypeQ5_K = 13,
              kTypeQ6_K = 14, kTypeIQ4_NL = 20, kTypeIQ4_XS = 23;

/// Bytes one row of `cols` values of `type` takes in the GGUF block layout; 0 for a type this engine does not multiply.
uint64_t row_bytes(int type, int64_t cols) {
    const auto blocks = [&](int64_t per) -> int64_t { return cols % per == 0 ? cols / per : -1; };
    switch (type) {
        case kTypeQ4_0: return blocks(32) < 0 ? 0 : (uint64_t) blocks(32) * 18;
        case kTypeQ5_0: return blocks(32) < 0 ? 0 : (uint64_t) blocks(32) * 22;
        case kTypeQ8_0: return blocks(32) < 0 ? 0 : (uint64_t) blocks(32) * 34;
        case kTypeQ3_K: return blocks(256) < 0 ? 0 : (uint64_t) blocks(256) * 110;
        case kTypeQ4_K: return blocks(256) < 0 ? 0 : (uint64_t) blocks(256) * 144;
        case kTypeQ5_K: return blocks(256) < 0 ? 0 : (uint64_t) blocks(256) * 176;
        case kTypeQ6_K: return blocks(256) < 0 ? 0 : (uint64_t) blocks(256) * 210;
        case kTypeIQ4_NL: return blocks(32) < 0 ? 0 : (uint64_t) blocks(32) * 18;
        case kTypeIQ4_XS: return blocks(256) < 0 ? 0 : (uint64_t) blocks(256) * 136;
        default: return 0;
    }
}

const char* type_name(int type) {
    switch (type) {
        case kTypeF32: return "F32";
        case kTypeQ4_0: return "Q4_0";
        case kTypeQ5_0: return "Q5_0";
        case kTypeQ8_0: return "Q8_0";
        case kTypeQ3_K: return "Q3_K";
        case kTypeQ4_K: return "Q4_K";
        case kTypeQ5_K: return "Q5_K";
        case kTypeQ6_K: return "Q6_K";
        case kTypeIQ4_NL: return "IQ4_NL";
        case kTypeIQ4_XS: return "IQ4_XS";
        default: return "an unsupported type";
    }
}

}  // namespace

bool open_pack(const std::string& path, Pack& p, std::string& err) {
    if (!p.file.open(path, err) || !p.file.load_meta(err)) return false;
    const Json& meta = p.file.meta();
    const Json* arch = meta.get("arch");
    if (!arch || !arch->is_string() || (arch->s != kArch && arch->s != kGgufArch)) {
        err = path + ": not a museglimmer pack";
        return false;
    }
    const Json* kv = meta.get("gguf_kv");
    const Json* tj = meta.get("tensors");
    if (!kv || !kv->is_object() || !tj || !tj->is_object()) {
        err = path + ": meta has no gguf_kv / tensors";
        return false;
    }
    const std::string pre = std::string(kGgufArch) + ".";
    auto num = [&](const char* key) {
        const Json* j = kv->get(pre + key);
        return j && j->is_number() ? j->num() : 0.0;
    };
    const int layers = (int) num("block_count"), embd = (int) num("embedding_length"), ff = (int) num("feed_forward_length");
    if (layers != kLayers || embd != kEmbd || ff != kFf) {
        err = path + ": a Muse Glimmer geometry this engine does not run (layers " + std::to_string(layers) + ", width " +
              std::to_string(embd) + ", ff " + std::to_string(ff) + ")";
        return false;
    }
    if ((int) num("attention.head_count") != kHeads || (int) num("attention.head_count_kv") != kKvHeads ||
        (int) num("attention.key_length") != kHeadDim || (int) num("attention.sliding_window") != kWindow) {
        err = path + ": attention geometry differs from Muse Glimmer's (32 heads, 2 KV heads, 128 wide, window 2048)";
        return false;
    }
    if (num("expert_count") != 0.0) {
        err = path + ": museglimmer is dense; the pack carries routed experts";
        return false;
    }
    p.context_length = (int64_t) num("context_length");
    p.rms_eps = (float) num("attention.layer_norm_rms_epsilon");
    if (!(p.rms_eps > 0.0f)) p.rms_eps = kRmsEps;
    const float softcap = (float) num("final_logit_softcapping");
    p.softcap = softcap > 0.0f ? softcap : kSoftcap;
    float scale = (float) num("logit_scale");
    if (!(scale > 0.0f)) scale = kLogitScale;
    p.logit_scale = scale;
    if (const Json* pat = kv->get(pre + "attention.sliding_window_pattern")) {
        for (int l = 0; l < kLayers; ++l) {
            const bool want = !is_global(l);
            const bool got = l < (int) pat->items.size() && pat->items[(size_t) l].b;
            if (!got && want) {
                err = path + ": the sliding-window pattern is not Muse Glimmer's (global every fourth layer)";
                return false;
            }
            if (got && !want) {
                err = path + ": the sliding-window pattern is not Muse Glimmer's (global every fourth layer)";
                return false;
            }
        }
    }

    // the `gguf` section's tensors: meta.tensors names the offset inside the section
    const core::ModelFile::Section* gsec = p.file.find("gguf");
    if (!gsec) {
        err = path + ": no gguf section";
        return false;
    }
    for (const auto& [name, t] : tj->members) {
        TensorRef r;
        r.name = name;
        r.type = t.get("type_id") ? (int) t.get("type_id")->num() : 0;
        if (const Json* sh = t.get("shape"))
            for (const Json& dd : sh->items) r.shape.push_back(dd.u64());
        r.bytes = t.get("bytes") ? (uint64_t) t.get("bytes")->num() : 0;
        r.offset = gsec->offset + (t.get("offset") ? t.get("offset")->u64() : 0);
        p.tensors.emplace(name, std::move(r));
    }
    // the F32 norms are in meta.tensors too (the converter puts every non-expert tensor in the gguf section as
    // stored; the dense pool holds a second copy of the float ones)
    // every tensor the model runs, with its type, shape and size
    std::string bad;
    auto mat = [&](const std::string& n, int64_t rows, int64_t cols) {
        const TensorRef* t = p.find(n);
        if (!t) return bad = n + " is missing", false;
        if (t->shape.size() < 2 || (int64_t) t->shape[0] != cols || (int64_t) t->shape[1] != rows)
            return bad = n + " is not [" + std::to_string(cols) + ", " + std::to_string(rows) + "]", false;
        const uint64_t per = row_bytes(t->type, cols);
        if (per == 0) return bad = n + " is " + type_name(t->type) + ", which this engine does not multiply", false;
        if (t->bytes != per * (uint64_t) rows) return bad = n + " holds " + std::to_string(t->bytes) + " bytes, not " +
                                                              std::to_string(per * (uint64_t) rows), false;
        return true;
    };
    auto vec = [&](const std::string& n, int64_t len) {
        const TensorRef* t = p.find(n);
        if (!t) return bad = n + " is missing", false;
        if (t->type != kTypeF32 || t->bytes != (uint64_t) len * 4) return bad = n + " is not F32 of " + std::to_string(len) + " values", false;
        return true;
    };
    if (!mat("token_embd.weight", kVocab, kEmbd) || !mat("output.weight", kVocab, kEmbd) ||
        !vec("output_norm.weight", kEmbd)) {
        err = path + ": " + bad;
        return false;
    }
    for (int l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        if (!vec(b + "attn_norm.weight", kEmbd) || !vec(b + "post_attention_norm.weight", kEmbd) ||
            !vec(b + "ffn_norm.weight", kEmbd) || !vec(b + "post_ffw_norm.weight", kEmbd) ||
            !vec(b + "attn_q_norm.weight", kHeadDim) || !vec(b + "attn_k_norm.weight", kHeadDim) ||
            !mat(b + "attn_q.weight", kQDim, kEmbd) || !mat(b + "attn_k.weight", kKvDim, kEmbd) ||
            !mat(b + "attn_v.weight", kKvDim, kEmbd) || !mat(b + "attn_output.weight", kEmbd, kQDim) ||
            !mat(b + "attn_gate.weight", kQDim, kEmbd) || !mat(b + "ffn_gate.weight", kFf, kEmbd) ||
            !mat(b + "ffn_up.weight", kFf, kEmbd) || !mat(b + "ffn_down.weight", kEmbd, kFf)) {
            err = path + ": " + bad;
            return false;
        }
    }
    return true;
}

}  // namespace basalt::models::museglimmer
