// tools/muse_mmvq_bench.cpp - the multi-column matvec of Muse Glimmer's verify window on random data, without a model:
// the exact layout with 1 (current), 2 and 4 rows per block, and llama.cpp's "upstream" layout.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "basalt/kernels/native_mmvq.hpp"

namespace {

void ok(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "%s: %s\n", what, hipGetErrorString(e));
        std::exit(1);
    }
}

struct Case { const char* name; int type, n_in, n_out; };

const Case kCase[] = {
    {"q3k q/gate", 11, 6656, 4096},  {"q3k ffn_up", 11, 6656, 19968},  {"q4k attn_out", 12, 4096, 6656},
    {"q4k ffn_down", 12, 19968, 6656}, {"q6k head", 14, 6656, 201088},
};

// random GGUF blocks with a fixed small scale, so every value is finite
void* random_blocks(int type, size_t bytes, std::mt19937& rng) {
    std::vector<uint8_t> h(bytes);
    for (auto& b : h) b = (uint8_t) rng();
    const size_t bb = type == 11 ? 110 : type == 12 ? 144 : 210;
    const uint16_t scale = 0x1C00;   // 2^-8
    for (size_t o = 0; o < bytes; o += bb) {
        if (type == 11) std::memcpy(&h[o + 108], &scale, 2);
        else if (type == 14) std::memcpy(&h[o + 208], &scale, 2);
        else {
            std::memcpy(&h[o], &scale, 2);
            std::memcpy(&h[o + 2], &scale, 2);
        }
    }
    void* d = nullptr;
    ok(hipMalloc(&d, bytes), "hipMalloc weights");
    ok(hipMemcpy(d, h.data(), bytes, hipMemcpyHostToDevice), "upload weights");
    return d;
}

float median(std::vector<float> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

}  // namespace

int main() {
    hipStream_t s;
    ok(hipStreamCreate(&s), "stream");
    hipEvent_t a, b;
    ok(hipEventCreate(&a), "event");
    ok(hipEventCreate(&b), "event");
    std::mt19937 rng(47);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const char* var[4] = {"rows1", "rows2", "rows4", "upstream"};
    auto select = [](int v) {
        basalt::kernels::native_mmvq_set_multi_exact(v != 3);
        basalt::kernels::native_mmvq_set_multi_rows(v == 1 ? 2 : v == 2 ? 4 : 1);
    };

    std::printf("ms (median of 7); diff: max |y - rows1| / rms(rows1)\n%-14s %2s %9s %9s %9s %9s %10s %10s %10s\n",
                "case", "T", var[0], var[1], var[2], var[3], "diff_r2", "diff_r4", "diff_up");
    for (const Case& c : kCase) {
        void* W = random_blocks(c.type, basalt::kernels::native_mmvq_weight_bytes(c.type, c.n_in, c.n_out), rng);
        for (const int T : {2, 4}) {
            std::vector<float> hx((size_t) c.n_in * T);
            for (auto& v : hx) v = nd(rng);
            float* xf;
            void* xq;
            float* y;
            ok(hipMalloc(&xf, hx.size() * 4), "x");
            ok(hipMalloc(&xq, basalt::kernels::native_q8_1_bytes(c.n_in, T)), "xq");
            const size_t ny = (size_t) c.n_out * T;
            ok(hipMalloc(&y, ny * 4), "y");
            ok(hipMemcpy(xf, hx.data(), hx.size() * 4, hipMemcpyHostToDevice), "upload x");
            basalt::kernels::native_quantize_q8_1(xf, xq, c.n_in, T, s);

            std::vector<float> ref(ny), got(ny);
            double diff[4] = {0, 0, 0, 0};
            std::vector<float> t[4];
            for (int v = 0; v < 4; ++v) {   // warm-up and correctness
                select(v);
                ok(hipMemset(y, 0xff, ny * 4), "poison");
                basalt::kernels::native_mmvq(c.type, W, xq, y, c.n_in, c.n_out, T, s);
                ok(hipStreamSynchronize(s), "sync");
                ok(hipMemcpy(got.data(), y, ny * 4, hipMemcpyDeviceToHost), "read y");
                if (v == 0) { ref = got; continue; }
                double sr = 0, mx = 0;
                for (size_t i = 0; i < ny; ++i) {
                    sr += (double) ref[i] * ref[i];
                    const double d = std::fabs((double) got[i] - ref[i]);
                    if (!(d <= mx)) mx = d;   // keeps a NaN
                }
                diff[v] = mx / std::sqrt(sr / (double) ny);
            }
            for (int r = 0; r < 7; ++r) {   // interleaved: the clock moves under the 110 W cap
                for (int v = 0; v < 4; ++v) {
                    select(v);
                    ok(hipEventRecord(a, s), "event");
                    basalt::kernels::native_mmvq(c.type, W, xq, y, c.n_in, c.n_out, T, s);
                    ok(hipEventRecord(b, s), "event");
                    ok(hipEventSynchronize(b), "sync");
                    float ms = 0;
                    ok(hipEventElapsedTime(&ms, a, b), "elapsed");
                    t[v].push_back(ms);
                }
            }
            std::printf("%-14s %2d %9.3f %9.3f %9.3f %9.3f %10.2e %10.2e %10.2e\n", c.name, T, median(t[0]),
                        median(t[1]), median(t[2]), median(t[3]), diff[1], diff[2], diff[3]);
            ok(hipFree(xf), "free"); ok(hipFree(xq), "free"); ok(hipFree(y), "free");
        }
        ok(hipFree(W), "free");
    }
    return 0;
}
