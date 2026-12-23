// The decode router's two kernels at the pack's shape: the BF16 MMVF projection (n_embd 2048 -> n_expert 256)
// with 1..4 columns, and router_top10 (256 experts, k 8).  8 distinct router matrices rotated, 30 timed calls.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/models/qwen4exp/kernels/router_top10.hpp"
#include "basalt/models/qwen4exp/kernels/native_router.hpp"

int main(int argc, char** argv) {
    const int n_in = 2048, n_expert = argc > 1 ? atoi(argv[1]) : 256, k = argc > 2 ? atoi(argv[2]) : 8;
    hipStream_t s; hipStreamCreate(&s);
    const int NL = 8, reps = 30;
    const size_t wbytes = (size_t) n_expert * n_in * 2;
    uint16_t* W[NL]; float *x, *logits, *weights; int* ids;
    for (int i = 0; i < NL; ++i) { hipMalloc(&W[i], wbytes); hipMemset(W[i], 0x3c, wbytes); }
    hipMalloc(&x, (size_t) 4 * n_in * 4); hipMalloc(&logits, (size_t) 4 * n_expert * 4);
    hipMalloc(&ids, (size_t) 4 * k * 4); hipMalloc(&weights, (size_t) 4 * k * 4);
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    auto timeit = [&](const char* what, auto&& fn) {
        for (int i = 0; i < 20; ++i) fn();
        hipStreamSynchronize(s);
        hipEventRecord(e0, s);
        for (int i = 0; i < reps; ++i) fn();
        hipEventRecord(e1, s); hipEventSynchronize(e1);
        float ms; hipEventElapsedTime(&ms, e0, e1);
        printf("%-34s %8.2f us\n", what, ms * 1000.0 / reps);
    };
    char buf[96];
    for (int nc = 1; nc <= 4; ++nc) {
        int rot = 0;
        std::snprintf(buf, sizeof buf, "mmvf_cols %dx%d ncols %d", n_in, n_expert, nc);
        timeit(buf, [&]{ basalt::kernels::bf16_gemv_fp32_mmvf_cols(x, W[(rot++) % NL], logits, n_in, n_expert, nc, s); });
    }
    for (int n = 1; n <= 4; ++n) {
        std::snprintf(buf, sizeof buf, "router_top10 n %d experts %d k %d", n, n_expert, k);
        timeit(buf, [&]{ basalt::kernels::router_top10(logits, n, n_expert, k, ids, weights, s); });
    }
    if (basalt::kernels::native_router_supported(n_expert, k))
        for (int n = 1; n <= 4; ++n) {
            std::snprintf(buf, sizeof buf, "native_router x %d (experts %d k %d)", n, n_expert, k);
            timeit(buf, [&]{ for (int t = 0; t < n; ++t)
                basalt::kernels::native_router(logits + (size_t) t * n_expert, ids + (size_t) t * k,
                                               weights + (size_t) t * k, n_expert, k, s); });
        }
    return 0;
}
