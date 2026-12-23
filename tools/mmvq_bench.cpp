#include <hip/hip_runtime.h>
#include <cstdio>
#include <vector>
#include "basalt/kernels/native_mmvq.hpp"

int main(int argc, char** argv) {
    hipStream_t s; hipStreamCreate(&s);
    auto run = [&](int n_in, int n_out, int ncols, const char* name) {
        const size_t wbytes = (size_t) n_out * (n_in / 32) * 34;      // Q8_0 blocks
        const int NL = 8;   // the engine's layers: distinct matrices, so nothing stays in L2 across calls
        void* W[NL]; void* X; float* y;
        for (int i = 0; i < NL; ++i) { hipMalloc(&W[i], wbytes); hipMemset(W[i], 0x11 + i, wbytes); }
        hipMalloc(&X, (size_t) basalt::kernels::native_q8_1_bytes(n_in, ncols)); hipMalloc(&y, (size_t) n_out * ncols * 4);
        std::vector<float> xf((size_t) n_in * ncols, 0.01f);
        // quantize the activations through the library (so the layout is the library's)
        std::vector<float> xin((size_t) n_in * ncols, 0.01f);
        float* xd; hipMalloc(&xd, xin.size() * 4); hipMemcpy(xd, xin.data(), xin.size() * 4, hipMemcpyHostToDevice);
        basalt::kernels::native_quantize_q8_1(xd, X, n_in, ncols, s);
        hipFree(xd);
        hipStreamSynchronize(s);
        for (int i = 0; i < 20; ++i) basalt::kernels::native_q8_0_mmvq(W[i % NL], X, y, n_in, n_out, ncols, s);
        hipStreamSynchronize(s);
        hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
        const int reps = 30;
        hipEventRecord(e0, s);
        for (int i = 0; i < reps; ++i) basalt::kernels::native_q8_0_mmvq(W[i % NL], X, y, n_in, n_out, ncols, s);
        hipEventRecord(e1, s); hipEventSynchronize(e1);
        float ms; hipEventElapsedTime(&ms, e0, e1);
        const double us = ms * 1000.0 / reps;
        printf("%-22s n_in %5d n_out %6d ncols %d : %8.2f us   %7.1f GB/s\n", name, n_in, n_out, ncols, us,
               wbytes / (us * 1e-6) / 1e9);
        for (int i = 0; i < NL; ++i) hipFree(W[i]); hipFree(X); hipFree(y);
        hipEventDestroy(e0); hipEventDestroy(e1);
    };
    const int ni = argc > 1 ? atoi(argv[1]) : 2048, no = argc > 2 ? atoi(argv[2]) : 2048;
    const int nc = argc > 3 ? atoi(argv[3]) : 1;
    run(ni, no, nc, "single");
    return 0;
}
