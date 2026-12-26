// CPU-only tests for the Muse Glimmer 1.5 GGUF metadata contract.
#include "models/museglimmer/meta.hpp"

#include <cstdio>
#include <map>
#include <string>

using namespace basalt;
using namespace basalt::models::museglimmer;

static int failures = 0;

static void check(bool passed, const char* message) {
    std::printf("%s   %s\n", passed ? "ok" : "FAIL", message);
    if (!passed) ++failures;
}

struct FakeMeta {
    std::map<std::string, MetaValue> values;

    const MetaValue* get(const char* key) const {
        const auto it = values.find(key);
        return it == values.end() ? nullptr : &it->second;
    }

    FakeMeta& number(const char* key, uint64_t number) {
        MetaValue value;
        value.type = MetaType::U32;
        value.u = number;
        values[key] = value;
        return *this;
    }

    FakeMeta& floating(const char* key, double number) {
        MetaValue value;
        value.type = MetaType::F32;
        value.f = number;
        values[key] = value;
        return *this;
    }

    FakeMeta& string(const char* key, const char* text) {
        MetaValue value;
        value.type = MetaType::STRING;
        value.s = text;
        values[key] = value;
        return *this;
    }

    FakeMeta& pattern() {
        MetaValue value;
        value.type = MetaType::ARRAY;
        value.elem = MetaType::BOOL;
        value.count = kLayers;
        for (int i = 0; i < kLayers; ++i) {
            MetaValue item;
            item.type = MetaType::BOOL;
            item.u = (i % 4) != 3;
            value.items.push_back(item);
        }
        values["muse-glimmer.attention.sliding_window_pattern"] = value;
        return *this;
    }

    FakeMeta& vocab(uint64_t count = kVocab) {
        MetaValue value;
        value.type = MetaType::ARRAY;
        value.elem = MetaType::STRING;
        value.count = count;
        values["tokenizer.ggml.tokens"] = value;
        return *this;
    }
};

static FakeMeta source(bool include_swa_base = true) {
    FakeMeta meta;
    meta.string("general.architecture", kArch)
        .string("tokenizer.ggml.model", "gpt2")
        .string("tokenizer.ggml.pre", "gpt-4o")
        .number("muse-glimmer.block_count", kLayers)
        .number("muse-glimmer.embedding_length", kHidden)
        .number("muse-glimmer.feed_forward_length", kFfn)
        .number("muse-glimmer.attention.head_count", kHeads)
        .number("muse-glimmer.attention.head_count_kv", kKvHeads)
        .number("muse-glimmer.attention.key_length", kHeadDim)
        .number("muse-glimmer.attention.value_length", kHeadDim)
        .number("muse-glimmer.attention.sliding_window", kSlidingWindow)
        .floating("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
        .floating("muse-glimmer.attention.post_norm_epsilon", 1e-8)
        .floating("muse-glimmer.rope.freq_base", 10000.0)
        .floating("muse-glimmer.logit_scale", 0.19611613513818404)
        .floating("muse-glimmer.final_logit_softcapping", 20.0)
        .pattern()
        .vocab();
    if (include_swa_base) meta.floating("muse-glimmer.rope.freq_base_swa", 500000.0);
    return meta;
}

int main() {
    FakeMeta meta = source();
    check(validate_meta(meta).empty(), "the native muse-glimmer GGUF metadata is accepted");

    Geometry geometry = geometry_from_meta(meta);
    check(geometry.n_layers == 52 && geometry.n_embd == 6656 && geometry.n_ff == 19968,
          "layer, hidden and FFN geometry");
    check(geometry.n_head == 32 && geometry.n_kv == 2 && geometry.head_dim == 128,
          "GQA geometry is 32:2 with 128-wide heads");
    check(geometry.sliding.size() == 52 && geometry.sliding[0] && geometry.sliding[1] &&
              geometry.sliding[2] && !geometry.sliding[3],
          "three sliding layers are followed by one global layer");
    check(geometry.layer_rope_theta.size() == 52 && geometry.layer_rope_theta[0] == 500000.0f &&
              geometry.layer_rope_theta[3] == 0.0f,
          "SWA layers use the optional SWA base and global layers disable RoPE");
    check(geometry.output_multiplier > 0.0f && geometry.logit_softcap == 20.0f &&
              geometry.post_norm_eps == 1e-8f,
          "logit multiplier, final softcap and post-norm epsilon are loaded");

    FakeMeta without_swa = source(false);
    Geometry fallback = geometry_from_meta(without_swa);
    check(fallback.layer_rope_theta[0] == fallback.rope_theta && fallback.layer_rope_theta[3] == 0.0f,
          "the optional SWA base defaults to the regular RoPE base");

    FakeMeta wrong = source();
    wrong.values["muse-glimmer.embedding_length"].u = 4096;
    check(!validate_meta(wrong).empty(), "a non-native hidden width is rejected");
    wrong = source();
    wrong.values["muse-glimmer.attention.head_count_kv"].u = 4;
    check(!validate_meta(wrong).empty(), "a different KV-head count is rejected");
    wrong = source();
    wrong.values["muse-glimmer.attention.sliding_window_pattern"].items[3].u = 1;
    check(!validate_meta(wrong).empty(), "a non-standard sliding/global pattern is rejected");
    wrong = source();
    wrong.values["tokenizer.ggml.pre"].s = "qwen35";
    check(!validate_meta(wrong).empty(), "a non-GPT-4o tokenizer pre-type is rejected");
    wrong = source();
    wrong.values["tokenizer.ggml.tokens"].count = 32000;
    check(!validate_meta(wrong).empty(), "a wrong vocabulary is rejected");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
