// tests/models/museglimmer/meta_test.cpp - Muse Glimmer's fixed text geometry and local/global pattern.
#include "models/museglimmer/meta.hpp"

#include <cstdio>
#include <map>
#include <string>

using namespace basalt;
using namespace basalt::models::museglimmer;

static int failures = 0;
static void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

struct FakeMeta {
    std::map<std::string, MetaValue> values;
    const MetaValue* get(const char* key) const {
        const auto it = values.find(key);
        return it == values.end() ? nullptr : &it->second;
    }
    FakeMeta& number(const char* key, uint64_t n) {
        MetaValue v;
        v.type = MetaType::U32;
        v.u = n;
        values[key] = v;
        return *this;
    }
    FakeMeta& floating(const char* key, double n) {
        MetaValue v;
        v.type = MetaType::F32;
        v.f = n;
        values[key] = v;
        return *this;
    }
    FakeMeta& string(const char* key, const char* s) {
        MetaValue v;
        v.type = MetaType::STRING;
        v.s = s;
        values[key] = v;
        return *this;
    }
    FakeMeta& pattern() {
        MetaValue v;
        v.type = MetaType::ARRAY;
        v.elem = MetaType::BOOL;
        v.count = kLayers;
        for (int i = 0; i < kLayers; ++i) {
            MetaValue item;
            item.type = MetaType::BOOL;
            item.u = (i % 4) != 3;
            v.items.push_back(item);
        }
        values["muse-glimmer.attention.sliding_window_pattern"] = v;
        return *this;
    }
    FakeMeta& vocab(uint64_t count = kVocab) {
        MetaValue v;
        v.type = MetaType::ARRAY;
        v.elem = MetaType::STRING;
        v.count = count;
        values["tokenizer.ggml.tokens"] = v;
        return *this;
    }
};

static FakeMeta source() {
    FakeMeta m;
    m.string("general.architecture", kArch)
        .number("muse-glimmer.block_count", kLayers)
        .number("muse-glimmer.embedding_length", kHidden)
        .number("muse-glimmer.feed_forward_length", kFfn)
        .number("muse-glimmer.attention.head_count", kHeads)
        .number("muse-glimmer.attention.head_count_kv", kKvHeads)
        .number("muse-glimmer.attention.key_length", kHeadDim)
        .number("muse-glimmer.attention.sliding_window", kSlidingWindow)
        .floating("muse-glimmer.attention.layer_norm_rms_epsilon", 1e-5)
        .floating("muse-glimmer.rope.freq_base", 10000.0)
        .floating("muse-glimmer.rope.freq_base_swa", 500000.0)
        .floating("muse-glimmer.logit_scale", 0.19611613513818404)
        .floating("muse-glimmer.final_logit_softcapping", 20.0)
        .pattern()
        .vocab();
    return m;
}

int main() {
    FakeMeta m = source();
    check(validate_meta(m).empty(), "Muse Glimmer text geometry is accepted");
    Geometry g = geometry_from_meta(m);
    check(g.n_layers == 52 && g.n_embd == 6656 && g.n_ff == 19968, "layer, hidden and FFN geometry");
    check(g.n_head == 32 && g.n_kv == 2 && g.head_dim == 128, "GQA geometry is 32:2 with 128-wide heads");
    check(g.sliding.size() == 52 && g.sliding[0] && g.sliding[1] && g.sliding[2] && !g.sliding[3],
          "local/global pattern is three sliding layers followed by one global layer");
    check(g.layer_rope_theta.size() == 52 && g.layer_rope_theta[0] == 500000.0f &&
              g.layer_rope_theta[3] == 10000.0f,
          "sliding and global layers use their respective RoPE bases");
    check(g.output_multiplier > 0.0f && g.logit_softcap == 20.0f, "logit scale and final softcap are loaded");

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
    wrong.values["tokenizer.ggml.tokens"].count = 32000;
    check(!validate_meta(wrong).empty(), "a wrong vocabulary is rejected");

    std::printf("%s\n", failures ? "FAILED" : "all passed");
    return failures ? 1 : 0;
}
