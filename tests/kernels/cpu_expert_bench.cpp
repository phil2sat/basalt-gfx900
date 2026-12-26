// tests/kernels/cpu_expert_bench.cpp - one Q8_0/Q8_0 expert on the CPU, the shape of a Qwen4-35B-A3B expert
// (gate 512x2048, up 512x2048, down 2048x512), single thread: GB/s of the path the CPU pool runs.
#include "basalt/kernels/cpu/native_expert.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char** argv) {
    namespace cpu = basalt::kernels::cpu;
    const int iters = argc > 1 ? std::atoi(argv[1]) : 200;
    const int64_t N = 2048, FF = 512;

    cpu::NativeFmt f;
    std::string err;
    if (!cpu::native_fmt(8, 8, N, FF, f, err, 0.f, -1)) {   // 8 = Q8_0
        std::printf("native_fmt failed: %s\n", err.c_str());
        return 1;
    }
    std::printf("Q8_0/Q8_0 expert: bytes %zu (gu_row %zu, d_row %zu), act %zu, h %zu\n", f.bytes, f.gu_row, f.d_row,
                f.act_bytes, f.h_bytes);

    std::mt19937 rng(11);
    // 16 Kopien (53 MB): mehr als der L3 (8 MB), damit der Lauf aus dem DDR3 kommt wie im Motor
    const int NB = 16;
    std::vector<std::vector<uint8_t>> blobs(NB, std::vector<uint8_t>(f.bytes));
    for (auto& blob : blobs)
        for (size_t i = 0; i < blob.size(); i += 34) {   // Q8_0 block: half d, then 32 int8 codes
            const uint16_t d = 0x2000;                   // 0.03125 in half
            std::memcpy(&blob[i], &d, 2);
            for (int j = 0; j < 32 && i + 2 + j < blob.size(); ++j)
                blob[i + 2 + j] = (uint8_t) ((int) (rng() % 255) - 127);
        }
    std::vector<uint8_t>& blob = blobs[0];
    std::vector<float> x(N);
    for (auto& v : x) v = (float) ((int) (rng() % 2001) - 1000) / 1000.0f;

    std::vector<uint8_t> act(f.act_bytes), hq(f.h_bytes);
    cpu::native_quant_act(f, x.data(), act.data());
    std::vector<float> ff(FF), out(N);
    for (int i = 0; i < FF; ++i) ff[i] = 0.01f * (float) (i % 37);
    cpu::native_quant_h(f, ff.data(), hq.data());

    const void* acts[1] = {act.data()};
    float* ffs[1] = {ff.data()};
    const void* hqs[1] = {hq.data()};
    float* outs[1] = {out.data()};

    auto bench = [&](const char* name, double bytes, auto&& fn) {
        for (int i = 0; i < 5; ++i) fn();
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        const auto t1 = std::chrono::steady_clock::now();
        const double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
        std::printf("%-22s %8.1f us  %6.1f GB/s\n", name, us, bytes / (us * 1e3));
    };
    const double gu_bytes = (double) f.gu_row * 2 * FF;   // gate + up rows
    const double d_bytes = (double) f.d_row * N;
    bench("gate+up 1024 rows (L3)", gu_bytes, [&] { cpu::native_gu_rows(f, blob.data(), acts, 1, ffs, 0, (int) FF); });
    bench("down 2048 rows (L3)", d_bytes, [&] { cpu::native_down_rows(f, blob.data(), hqs, 1, outs, 0, (int) N); });
    bench("whole expert (L3)", gu_bytes + d_bytes, [&] {
        cpu::native_gu_rows(f, blob.data(), acts, 1, ffs, 0, (int) FF);
        cpu::native_quant_h(f, ff.data(), hq.data());
        cpu::native_down_rows(f, blob.data(), hqs, 1, outs, 0, (int) N);
    });
    int bi = 0;
    bench("whole expert (DDR3, 16)", gu_bytes + d_bytes, [&] {
        const uint8_t* b = blobs[(bi++) % NB].data();
        cpu::native_gu_rows(f, b, acts, 1, ffs, 0, (int) FF);
        cpu::native_quant_h(f, ff.data(), hq.data());
        cpu::native_down_rows(f, b, hqs, 1, outs, 0, (int) N);
    });
    std::printf("out[0] %.6f ff[0] %.6f\n", out[0], ff[0]);
    return 0;
}
