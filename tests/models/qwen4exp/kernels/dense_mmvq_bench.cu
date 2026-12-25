// tests/models/qwen4exp/kernels/dense_mmvq_bench.cu - the dense Q8_0 projections of a decode step on gfx900:
// the production `native_mmvq` at the shapes of the QSA query projection (2048 x 8192), the GDN out projection
// (4096 x 2048) and the indexer query (2048 x 128), cold (8 rotated weight copies, 256 MB flush), plus the bf16
// GEMV at the same shapes for reference and the event cost of 1..32 empty launches.
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/bf16_bits.hpp"

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <random>
#include <vector>

__global__ void empty_kernel() {}

namespace {
void ck(hipError_t e, const char* w) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error in %s: %s\n", w, hipGetErrorString(e));
        std::exit(2);
    }
}
}  // namespace

int main(int argc, char** argv) {
    namespace k = basalt::kernels;
    const int iters = argc > 1 ? std::atoi(argv[1]) : 40;
    const size_t flush_mb = argc > 2 ? (size_t) std::atoi(argv[2]) : 256;
    const char* dump = argc > 3 ? argv[3] : nullptr;   // write every output buffer here for a bitwise diff
    const int NL = 8;
    hipStream_t st = nullptr;
    ck(hipStreamCreateWithFlags(&st, hipStreamNonBlocking), "stream");

    // one activation row (2048 floats -> q8_1 plane)
    const int NIN = 2048;
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(NIN);
    for (auto& v : x) v = nd(rng);
    float* dx = nullptr;
    ck(hipMalloc(&dx, NIN * 4), "x");
    ck(hipMemcpy(dx, x.data(), NIN * 4, hipMemcpyHostToDevice), "x");
    void* dq = nullptr;
    const size_t qbytes = (size_t) (NIN / 32) * 34 + 256;
    ck(hipMalloc(&dq, qbytes), "q");
    ck(hipMemset(dq, 0, qbytes), "q");
    k::native_quantize_q8_1(dx, dq, NIN, 1, (void*) st);
    ck(hipStreamSynchronize(st), "sync");

    const struct { const char* name; int n_in; int n_out; } shapes[] = {
        {"QSA q+gate 2048x8192", 2048, 8192},
        {"GDN out    4096x2048", 2048, 4096},
        {"GDN q/k    2048x2048", 2048, 2048},
        {"shared up  2048x512", 2048, 512},
        {"shared dn  512x2048", 512, 2048},
        {"indexer q  2048x128", 2048, 128},
    };
    const int NS = (int) (sizeof shapes / sizeof shapes[0]);
    std::vector<void*> w(NS * NL);
    std::vector<float*> y(NS * NL);
    for (int s = 0; s < NS; ++s) {
        const size_t bytes = k::native_mmvq_weight_bytes(8, shapes[s].n_in, shapes[s].n_out);
        std::vector<uint8_t> h(bytes);
        for (size_t i = 0; i < bytes; i += 34) {   // Q8_0 block: half d, then 32 int8 codes
            const uint16_t d = 0x2000;             // ~0.03125 in half
            std::memcpy(&h[i], &d, 2);
            for (int j = 0; j < 32 && i + 2 + j < bytes; ++j) h[i + 2 + j] = (uint8_t) ((int) (rng() % 255) - 127);
        }
        for (int c = 0; c < NL; ++c) {
            ck(hipMalloc(&w[s * NL + c], bytes), "w");
            ck(hipMemcpy(w[s * NL + c], h.data(), bytes, hipMemcpyHostToDevice), "w");
        }
        ck(hipMalloc(&y[s * NL], (size_t) shapes[s].n_out * 4), "y");
    }

    void* evict = nullptr;
    const size_t eb = flush_mb << 20;
    ck(hipMalloc(&evict, eb), "evict");
    hipEvent_t e0, e1;
    ck(hipEventCreate(&e0), "ev");
    ck(hipEventCreate(&e1), "ev");

    auto timeit = [&](const char* name, auto&& fn) {
        for (int i = 0; i < 3; ++i) fn(i);
        ck(hipStreamSynchronize(st), "sync");
        std::vector<double> v;
        for (int i = 0; i < iters; ++i) {
            ck(hipMemsetAsync(evict, i & 0xff, eb, st), "flush");
            ck(hipEventRecord(e0, st), "rec");
            fn(i);
            ck(hipEventRecord(e1, st), "rec");
            ck(hipEventSynchronize(e1), "sync");
            float ms = 0;
            ck(hipEventElapsedTime(&ms, e0, e1), "el");
            v.push_back(ms * 1e3);
        }
        std::sort(v.begin(), v.end());
        std::printf("%-34s p50 %8.2f  p90 %8.2f  min %7.2f us\n", name, v[v.size() / 2], v[v.size() * 9 / 10],
                    v.front());
    };

    std::printf("dense Q8_0 projection, ncols=1, %zu MB flush, %d iterations, gfx900\n", flush_mb, iters);
    timeit("(calibration) one empty kernel", [&](int) { empty_kernel<<<1, 32, 0, st>>>(); });
    for (int n : {1, 2, 4, 8, 16, 32}) {
        char nm[64];
        std::snprintf(nm, sizeof nm, "(%d empty kernels back to back)", n);
        timeit(nm, [&](int) {
            for (int j = 0; j < n; ++j) empty_kernel<<<1, 32, 0, st>>>();
        });
    }
    for (int s = 0; s < NS; ++s) {
        const int n_out = shapes[s].n_out;
        const double bytes = (double) k::native_mmvq_weight_bytes(8, shapes[s].n_in, n_out);
        double us = 0;
        {
            for (int i = 0; i < 3; ++i)
                k::native_mmvq(8, w[s * NL], dq, y[s * NL], shapes[s].n_in, n_out, 1, (void*) st);
            ck(hipStreamSynchronize(st), "sync");
            std::vector<double> v;
            for (int i = 0; i < iters; ++i) {
                ck(hipMemsetAsync(evict, i & 0xff, eb, st), "flush");
                ck(hipEventRecord(e0, st), "rec");
                k::native_mmvq(8, w[s * NL + (i % NL)], dq, y[s * NL], shapes[s].n_in, n_out, 1, (void*) st);
                ck(hipEventRecord(e1, st), "rec");
                ck(hipEventSynchronize(e1), "sync");
                float ms = 0;
                ck(hipEventElapsedTime(&ms, e0, e1), "el");
                v.push_back(ms * 1e3);
            }
            std::sort(v.begin(), v.end());
            us = v[v.size() / 2];
            // hash of the output of a fixed weight copy: equal across BASALT_Q80_ROWS settings if the change kept the bits
            k::native_mmvq(8, w[s * NL], dq, y[s * NL], shapes[s].n_in, n_out, 1, (void*) st);
            ck(hipStreamSynchronize(st), "sync");
            std::vector<float> hy(n_out);
            ck(hipMemcpy(hy.data(), y[s * NL], (size_t) n_out * 4, hipMemcpyDeviceToHost), "d2h");
            uint64_t hsh = 1469598103934665603ull;
            for (float x : hy) {
                uint32_t b;
                std::memcpy(&b, &x, 4);
                hsh = (hsh ^ b) * 1099511628211ull;
            }
            std::printf("%-34s p50 %8.2f  p90 %8.2f  min %7.2f  -> %6.1f GB/s (%.1f MB)  out %016llx\n",
                        shapes[s].name, us, v[v.size() * 9 / 10], v.front(), bytes / (us * 1e3), bytes / 1e6,
                        (unsigned long long) hsh);
            if (dump) {
                std::string path = std::string(dump) + "." + std::to_string(s);
                FILE* f = std::fopen(path.c_str(), "wb");
                if (f) {
                    std::fwrite(hy.data(), 4, (size_t) n_out, f);
                    std::fclose(f);
                }
            }
        }
        // bf16 GEMV of the same shape for reference
        void* wb = nullptr;
        ck(hipMalloc(&wb, (size_t) shapes[s].n_in * n_out * 2), "wb");
        ck(hipMemset(wb, 0x3c, (size_t) shapes[s].n_in * n_out * 2), "wb");
        std::vector<double> vb;
        for (int i = 0; i < iters; ++i) {
            ck(hipMemsetAsync(evict, i & 0xff, eb, st), "flush");
            ck(hipEventRecord(e0, st), "rec");
            k::bf16_gemv_fp32_mmvf_multi(dx, shapes[s].n_in, (const uint16_t*) wb, y[s * NL], n_out, shapes[s].n_in, n_out, 1, (void*) st);
            ck(hipEventRecord(e1, st), "rec");
            ck(hipEventSynchronize(e1), "sync");
            float ms = 0;
            ck(hipEventElapsedTime(&ms, e0, e1), "el");
            vb.push_back(ms * 1e3);
        }
        std::sort(vb.begin(), vb.end());
        const double usb = vb[vb.size() / 2];
        const double bytesb = (double) shapes[s].n_in * n_out * 2;
        std::printf("%-34s p50 %8.2f  p90 %8.2f  min %7.2f  -> %6.1f GB/s (bf16, %.1f MB)\n", shapes[s].name, usb,
                    vb[vb.size() * 9 / 10], vb.front(), bytesb / (usb * 1e3), bytesb / 1e6);
        ck(hipFree(wb), "free");
    }
    return 0;
}
