// bf16_gemv at the decode shapes: n_in n_out [reps], 8 distinct weight matrices rotated so nothing stays in L2
// across calls (the engine's layers).  Prints microseconds and the weight bytes' rate.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include "basalt/kernels/bf16_gemv.hpp"

int main(int argc, char** argv) {
    const int n_in = argc > 1 ? atoi(argv[1]) : 2048, n_out = argc > 2 ? atoi(argv[2]) : 2048;
    hipStream_t s; hipStreamCreate(&s);
    const size_t wbytes = (size_t) n_out * n_in * 2;
    const int NL = 8;
    const int reps = argc > 3 ? atoi(argv[3]) : 30;
    uint16_t* W[NL]; uint16_t* x; float* y;
    for (int i = 0; i < NL; ++i) { hipMalloc(&W[i], wbytes); hipMemset(W[i], 0x3c, wbytes); }
    hipMalloc(&x, (size_t) n_in * 2); hipMemset(x, 0x3c, (size_t) n_in * 2);
    hipMalloc(&y, (size_t) n_out * 4);
    for (int i = 0; i < 20; ++i) basalt::kernels::bf16_gemv(x, W[i % NL], y, n_in, n_out, s);
    hipStreamSynchronize(s);
    hipEvent_t e0, e1; hipEventCreate(&e0); hipEventCreate(&e1);
    hipEventRecord(e0, s);
    for (int i = 0; i < reps; ++i) basalt::kernels::bf16_gemv(x, W[i % NL], y, n_in, n_out, s);
    hipEventRecord(e1, s); hipEventSynchronize(e1);
    float ms; hipEventElapsedTime(&ms, e0, e1);
    const double us = ms * 1000.0 / reps;
    printf("bf16_gemv n_in %5d n_out %6d : %8.2f us   %7.1f GB/s\n", n_in, n_out, us, wbytes / (us * 1e-6) / 1e9);
    return 0;
}
