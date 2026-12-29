// tools/muse_topk_bench.cpp - the DFlash selector's top-16 over the vocabulary: previous kernel against the parallel one.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "basalt/models/museglimmer/kernels/dflash.hpp"

namespace {

void ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

int main() {
    const int vocab = 201088, stride = 272, top_k = 16;
    hipStream_t s;
    ok(hipStreamCreate(&s), "stream");
    hipEvent_t a, b;
    ok(hipEventCreate(&a), "event");
    ok(hipEventCreate(&b), "event");
    std::mt19937 rng(47);
    std::normal_distribution<float> nd(0.0f, 4.0f);
    std::printf("ms (median of 7)\n%4s %6s %9s %9s %8s\n", "rows", "ties", "old", "new", "differ");
    for (const int rows : {2, 4, 16}) {
        for (const int ties : {0, 1}) {   // ties: many equal logits, so the id order decides
            std::vector<float> h((size_t) rows * vocab);
            for (auto& v : h) v = ties ? (float) (int) (rng() % 8) : nd(rng);
            float *logits, *lat;
            const size_t nl = (size_t) rows * stride;
            ok(hipMalloc(&logits, h.size() * 4), "logits");
            ok(hipMalloc(&lat, nl * 4), "lattice");
            ok(hipMemcpy(logits, h.data(), h.size() * 4, hipMemcpyHostToDevice), "upload");
            auto run = [&](bool reference) {
                basalt::models::museglimmer::kernels::dflash_selector_topk(logits, lat, rows, vocab, stride, top_k,
                                                                           1.0f, 30.0f, false, reference, s);
            };
            std::vector<float> out[2];
            std::vector<float> t[2];
            for (int v = 0; v < 2; ++v) {
                out[v].resize(nl);
                ok(hipMemset(lat, 0, nl * 4), "clear");
                run(v == 0);
                ok(hipStreamSynchronize(s), "sync");
                ok(hipMemcpy(out[v].data(), lat, nl * 4, hipMemcpyDeviceToHost), "read");
            }
            for (int r = 0; r < 7; ++r) {
                for (int v = 0; v < 2; ++v) {
                    ok(hipEventRecord(a, s), "event");
                    run(v == 0);
                    ok(hipEventRecord(b, s), "event");
                    ok(hipEventSynchronize(b), "sync");
                    float ms = 0;
                    ok(hipEventElapsedTime(&ms, a, b), "elapsed");
                    t[v].push_back(ms);
                }
            }
            for (auto& v : t) std::sort(v.begin(), v.end());
            int differ = 0;
            for (size_t i = 0; i < nl; ++i) differ += out[0][i] != out[1][i];
            std::printf("%4d %6d %9.3f %9.3f %8d\n", rows, ties, t[0][3], t[1][3], differ);
            ok(hipFree(logits), "free");
            ok(hipFree(lat), "free");
        }
    }
    return 0;
}
