// src/models/mistral5/cpu/ref_tool.cpp - runs the mistral5 CPU reference on a token list: the parity oracle's own
// logits (compare with llama.cpp's `--logits-all`), and a place to read the intermediate values from.
//
//   mistral5_ref <pack> <token,ids> [--all] [--dump <file>]
#include "models/mistral5/cpu/reference.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using basalt::models::mistral5::cpu::Reference;

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: mistral5_ref <pack> <token,ids> [--all] [--dump file]\n");
        return 2;
    }
    std::vector<int32_t> tokens;
    {
        const std::string s = argv[2];
        size_t at = 0;
        while (at < s.size()) {
            size_t comma = s.find(',', at);
            if (comma == std::string::npos) comma = s.size();
            if (comma > at) tokens.push_back((int32_t) std::strtol(s.substr(at, comma - at).c_str(), nullptr, 10));
            at = comma + 1;
        }
    }
    bool all = false;
    const char* dump = nullptr;
    for (int i = 3; i < argc; ++i) {
        if (std::strcmp(argv[i], "--all") == 0) all = true;
        else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) dump = argv[++i];
    }
    Reference ref;
    std::string err;
    if (!ref.open(argv[1], err)) {
        std::fprintf(stderr, "open: %s\n", err.c_str());
        return 1;
    }
    std::vector<std::vector<float>> logits;
    const auto t0 = std::chrono::steady_clock::now();
    const bool ok = all ? ref.forward_all(tokens, logits, err) : ref.forward(tokens, &logits.emplace_back(), err);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!ok) {
        std::fprintf(stderr, "forward: %s\n", err.c_str());
        return 1;
    }
    std::printf("# %zu positions in %.2f s\n", logits.size(), secs);
    for (size_t p = 0; p < logits.size(); ++p) {
        const std::vector<float>& lg = logits[p];
        std::vector<int32_t> order(lg.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = (int32_t) i;
        std::partial_sort(order.begin(), order.begin() + 8, order.end(),
                          [&](int32_t a, int32_t b) { return lg[(size_t) a] > lg[(size_t) b]; });
        std::printf("pos %zu: argmax %d top:", p, order[0]);
        for (int j = 0; j < 8; ++j) std::printf(" %d=%.4f", order[(size_t) j], lg[(size_t) order[(size_t) j]]);
        std::printf("\n");
    }
    if (dump) {
        FILE* f = std::fopen(dump, "wb");
        if (!f) {
            std::fprintf(stderr, "cannot write %s\n", dump);
            return 1;
        }
        for (const auto& lg : logits) std::fwrite(lg.data(), 4, lg.size(), f);
        std::fclose(f);
        std::printf("# wrote %zu x %zu logits to %s\n", logits.size(), logits[0].size(), dump);
    }
    return 0;
}
