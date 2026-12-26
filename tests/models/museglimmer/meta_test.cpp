// tests/models/museglimmer/meta_test.cpp - what the pack's metadata must say about Muse Glimmer: the geometry the adapter
// accepts, and the values it refuses (host only: a synthetic GGUF v3 of metadata, no weights, no GPU).
#include "models/museglimmer/meta.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using namespace basalt;
using namespace basalt::models::museglimmer;

namespace {

template <class T> void put(std::vector<uint8_t>& b, T v) {
    const auto n = b.size();
    b.resize(n + sizeof(T));
    std::memcpy(b.data() + n, &v, sizeof(T));
}
void put_str(std::vector<uint8_t>& b, const std::string& s) {
    put<uint64_t>(b, s.size());
    b.insert(b.end(), s.begin(), s.end());
}

struct Kv {
    std::string key;
    bool is_str = false;
    uint64_t u = 0;
    std::string s;
};

// A GGUF v3 file holding metadata only.
std::filesystem::path write_meta(const std::vector<Kv>& kvs, const char* name) {
    std::vector<uint8_t> b;
    put<uint32_t>(b, 0x46554747u);   // "GGUF"
    put<uint32_t>(b, 3);
    put<uint64_t>(b, 0);             // n_tensors
    put<uint64_t>(b, kvs.size());    // n_kv
    for (const Kv& kv : kvs) {
        put_str(b, kv.key);
        if (kv.is_str) {
            put<uint32_t>(b, 8);     // STRING
            put_str(b, kv.s);
        } else {
            put<uint32_t>(b, 4);     // U32
            put<uint32_t>(b, (uint32_t) kv.u);
        }
    }
    b.resize((b.size() + 63) / 64 * 64 + 64, 0);   // the reader aligns the data section start
    const auto path = std::filesystem::temp_directory_path() / name;
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<const char*>(b.data()), (std::streamsize) b.size());
    return path;
}

uint64_t kv(const char* suffix) {
    const std::string p = std::string("muse-glimmer.") + suffix;
    if (p == "muse-glimmer.block_count") return kLayers;
    if (p == "muse-glimmer.embedding_length") return kEmbd;
    if (p == "muse-glimmer.feed_forward_length") return kFf;
    if (p == "muse-glimmer.attention.head_count") return kHeads;
    if (p == "muse-glimmer.attention.head_count_kv") return kKvHeads;
    if (p == "muse-glimmer.attention.key_length") return kHeadDim;
    if (p == "muse-glimmer.attention.sliding_window") return kWindow;
    if (p == "muse-glimmer.context_length") return 1048576;
    return 0;
}

std::vector<Kv> good(const char* arch = "muse-glimmer") {
    std::vector<Kv> v;
    v.push_back({"general.architecture", true, 0, arch});
    for (const char* s : {"block_count", "embedding_length", "feed_forward_length", "attention.head_count",
                          "attention.head_count_kv", "attention.key_length", "attention.sliding_window",
                          "context_length"})
        v.push_back({std::string("muse-glimmer.") + s, false, kv(s), ""});
    return v;
}

int failures = 0;
void check(bool ok, const char* what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what);
    if (!ok) ++failures;
}

}  // namespace

int main() {
    {
        const auto p = write_meta(good(), "mg_meta_good.gguf");
        const GgufFile g(p.string());
        check(validate_meta(g).empty(), "a Muse Glimmer pack's metadata is accepted");
        const model::ModelDesc d = describe_meta(g);
        check(d.arch == kArch && d.n_layers == kLayers && d.n_embd == kEmbd && d.n_vocab == kVocab,
              "describe: arch museglimmer, 52 layers, 6656 wide");
        std::filesystem::remove(p);
    }
    {   // the pack's own id is accepted as the architecture too
        const auto p = write_meta(good("museglimmer"), "mg_meta_arch.gguf");
        const GgufFile g(p.string());
        check(validate_meta(g).empty(), "'museglimmer' as general.architecture is accepted");
        std::filesystem::remove(p);
    }
    {   // another model's file is refused
        const auto p = write_meta(good("qwen4exp"), "mg_meta_other.gguf");
        const GgufFile g(p.string());
        const std::string e = validate_meta(g);
        check(!e.empty() && e.find("qwen4exp") != std::string::npos, "another architecture is refused by name");
        std::filesystem::remove(p);
    }
    {   // every geometry value is checked
        struct Case { const char* suffix; uint64_t bad; const char* what; };
        const Case cases[] = {
            {"block_count", 40, "40 layers"},
            {"embedding_length", 4096, "4096 wide"},
            {"feed_forward_length", 11008, "FFN 11008"},
            {"attention.head_count", 40, "40 query heads"},
            {"attention.head_count_kv", 8, "8 KV heads"},
            {"attention.key_length", 64, "64-wide heads"},
            {"attention.sliding_window", 4096, "a 4096 window"},
        };
        for (const Case& c : cases) {
            auto kvs = good();
            for (Kv& x : kvs)
                if (x.key == std::string("muse-glimmer.") + c.suffix) x.u = c.bad;
            const auto p = write_meta(kvs, "mg_meta_bad.gguf");
            const GgufFile g(p.string());
            char what[160];
            std::snprintf(what, sizeof what, "refused: %s", c.what);
            check(!validate_meta(g).empty(), what);
            std::filesystem::remove(p);
        }
    }
    {   // routed experts are not this model
        auto kvs = good();
        kvs.push_back({"muse-glimmer.expert_count", false, 256, ""});
        const auto p = write_meta(kvs, "mg_meta_moe.gguf");
        const GgufFile g(p.string());
        check(validate_meta(g) == "museglimmer is dense (no routed experts)", "a pack with routed experts is refused");
        std::filesystem::remove(p);
    }
    {   // a modern vocabulary count is checked
        auto kvs = good();
        kvs.push_back({"tokenizer.ggml.tokens", true, 0, "not-an-array"});
        const auto p = write_meta(kvs, "mg_meta_tok.gguf");
        const GgufFile g(p.string());
        check(validate_meta(g).empty(), "a non-array token list is not read as a vocabulary count");
        std::filesystem::remove(p);
    }
    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
