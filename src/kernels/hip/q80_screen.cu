// src/kernels/hip/q80_screen.cu - see include/basalt/kernels/q80_screen.hpp.
//
// Built with --use_fast_math like native_mmvq.cu, whose one-column Q8_0 arithmetic the exact rows repeat.
#include "basalt/kernels/q80_screen.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/head_proxy.cuh"
#include "basalt/kernels/pdl.hpp"
#include "basalt/log.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace basalt::kernels {
namespace {

constexpr int kScreenWave = 64;
constexpr unsigned long long kScreenMask = 0xffffffffffffffffull;
constexpr int kRowsPerFinalBlock = 512 / kScreenWave;

struct Q80B {
    __half d;
    int8_t qs[32];
};
struct Q81B {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q80B) == 34 && sizeof(Q81B) == 36);

__device__ __forceinline__ float wave_sum(float x) {
#pragma unroll
    for (int offset = kScreenWave / 2; offset > 0; offset >>= 1)
        x += __shfl_xor_sync(kScreenMask, x, offset, kScreenWave);
    return x;
}

// A Q8_0 word of a block's codes (the blocks are 2-byte aligned).
__device__ __forceinline__ int q80_word(const int8_t* qs, int i32) {
    const auto* x = reinterpret_cast<const uint16_t*>(qs);
    return (int) x[2 * i32] | ((int) x[2 * i32 + 1] << 16);
}

// One thread per 32-weight group: the group's Q8_0 values fitted into the copy.
template <int N_IN>
__global__ void q80_screen_pack_kernel(const Q80B* __restrict__ head, int64_t n_rows, uint4* __restrict__ wq,
                                       uint16_t* __restrict__ sc) {
    constexpr int NB = N_IN / 32;
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_rows * NB) return;
    const int64_t row = i / NB;
    const int g = (int) (i % NB);
    const Q80B* b = head + (size_t) row * NB + g;
    const float d = __half2float(b->d);
    float w[32];
    for (int l = 0; l < 32; ++l) w[l] = d * (float) b->qs[l];
    px::pack_group<N_IN, true>(w, row, g, wq, sc);
}

template <int N_IN>
__global__ void __launch_bounds__(256) q80_screen_score_kernel(const uint4* __restrict__ wq,
                                                               const uint32_t* __restrict__ sc,
                                                               const px::X81* __restrict__ x, int n_rows,
                                                               float2* __restrict__ cand, float2* __restrict__ part) {
    __shared__ px::ScoreShared<N_IN> sh;
    px::score_tile<N_IN, false>(sh, (int) blockIdx.x, wq, sc, x, n_rows, nullptr, cand, part);
}

// One native wave64 computes one Q8_0 output row. Each lane keeps four ordered partials,
// preserving the original v=0..3 accumulation sequence while covering 64 Q8_0 blocks per iteration.
template <int NB>
__device__ __forceinline__ float q80_row_dot(const Q80B* __restrict__ w, const int4* __restrict__ xe,
                                              int lane) {
    const int kqs = 2 * (lane & 3);
    float sums[4];
#pragma unroll
    for (int v = 0; v < 4; ++v) {
        sums[v] = 0.0f;
        for (int kbx = 16 * v + lane / 4; kbx < NB; kbx += kScreenWave) {
            const Q80B* weight = w + kbx;
            const int4 activation = xe[kbx * 4 + (lane & 3)];
            int sumi = DP4A(q80_word(weight->qs, kqs), activation.x, 0);
            sumi = DP4A(q80_word(weight->qs, kqs + 1), activation.y, sumi);
            const float d = __half2float(weight->d);
            sums[v] += d * __int_as_float(activation.z) * float(sumi);
        }
    }
    const float total = ((sums[0] + sums[1]) + sums[2]) + sums[3];
    return wave_sum(total);
}

// One native Wave64 scores one candidate row; eight candidate rows are processed per 512-thread block.
template <int N_IN>
__global__ void __launch_bounds__(512) q80_screen_final_kernel(const Q80B* __restrict__ head,
                                                               const Q81B* __restrict__ x, int n_tiles,
                                                               const float2* __restrict__ cand,
                                                               int32_t* __restrict__ out_id, float* __restrict__ out_logit) {
    constexpr int NB = N_IN / 32;
    static_assert(NB >= 32, "the one-column layout of rows of 32 blocks or more");
    __shared__ __align__(16) int4 xe[NB * 4];
    __shared__ px::Final f;
    const int tid = threadIdx.x;
    const int lane = tid % kScreenWave;
    const int wave = tid / kScreenWave;
    pdl_wait();
    if (tid == 0) f.cnt = 0;
    for (int i = tid; i < NB * 4; i += blockDim.x) {
        const Q81B* blk = x + i / 4;
        const int* q8 = reinterpret_cast<const int*>(blk->qs) + 2 * (i % 4);
        const unsigned dsb = __ldg(reinterpret_cast<const unsigned*>(&blk->ds));
        xe[i] = make_int4(__ldg(q8), __ldg(q8 + 1), __float_as_int(__low2float(*reinterpret_cast<const half2*>(&dsb))), 0);
    }
    const int n = px::collect<false, false>(f, n_tiles, nullptr, cand, out_id, nullptr);
    if (n == 0) {
        if (out_logit && tid == 0) *out_logit = __int_as_float(0xff800000);
        return;
    }
    const int batches = (n + kRowsPerFinalBlock - 1) / kRowsPerFinalBlock;
    for (int batch = 0; batch < batches; ++batch) {
        const int candidate = wave + batch * kRowsPerFinalBlock;
        if (candidate < n) {
            const Q80B* row = head + (size_t) f.list[candidate] * NB;
            const float score = q80_row_dot<NB>(row, xe, lane);
            if (lane == 0) f.ex[candidate] = score;
        }
        __syncthreads();
    }
    // the top-1 path has no probabilities: px::pick<false,false> never touches `part` (px::pick_block would
    // dereference the null `part` in its tile loop); main's CUDA kernel calls the same pick from warp 0
    if (tid < 32) px::pick<false, false>(f, n, n_tiles, nullptr, nullptr, out_id, nullptr);
    if (out_logit && tid == 0) {
        float best = __int_as_float(0xff800000);
        const int32_t picked = *out_id;
        for (int candidate = 0; candidate < n; ++candidate)
            if (f.list[candidate] == picked) { best = f.ex[candidate]; break; }
        *out_logit = best;
    }
}

void check(hipError_t status, const char* what) {
    if (status != hipSuccess) {
        basalt::log::error("basalt", "%s: %s", what, hipGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

void check(const char* what) {
    check(hipGetLastError(), what);
}

void check_width(int n_in, const char* what) {
    if (!q80_screen_supported(n_in)) {
        basalt::log::error("basalt", "%s: no screen for rows of %d values", what, n_in);
        std::exit(1);
    }
}

}  // namespace

bool q80_screen_supported(int n_in) noexcept { return n_in == 3072; }

size_t q80_screen_bytes(int n_in, int64_t n_rows) { return px::bytes(n_rows, n_in); }

size_t q80_screen_scratch_bytes(int64_t n_rows) { return px::scratch_bytes(n_rows); }

void q80_screen_pack(const void* head_q8_0, int n_in, int64_t n_rows, void* screen, void* stream) {
    check_width(n_in, "q80_screen_pack");
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    check(hipMemsetAsync(screen, 0, px::bytes(n_rows, n_in), s), "q80_screen_pack memset");
    const int64_t total = n_rows * (n_in / 32);
    q80_screen_pack_kernel<3072><<<(unsigned) ((total + 127) / 128), 128, 0, s>>>(
        (const Q80B*) head_q8_0, n_rows, (uint4*) screen, px::scales(screen, n_rows, n_in));
    check("q80_screen_pack");
}

void q80_screen_top1(const void* screen, const void* head_q8_0, const void* x_q8_1, int n_in, int64_t n_rows,
                     void* scratch, int32_t* out_id, void* stream, float* out_logit) {
    check_width(n_in, "q80_screen_top1");
    const hipStream_t s = reinterpret_cast<hipStream_t>(stream);
    const int tiles = (int) px::tiles(n_rows);
    float2* cand = (float2*) scratch;
    float2* part = cand + (size_t) tiles * px::kPer;
    launch_pdl(q80_screen_score_kernel<3072>, dim3((unsigned) tiles), dim3(256), 0, s, (const uint4*) screen,
               (const uint32_t*) px::scales(const_cast<void*>(screen), n_rows, n_in), (const px::X81*) x_q8_1,
               (int) n_rows, cand, part);
    launch_pdl(q80_screen_final_kernel<3072>, dim3(1), dim3(512), 0, s, (const Q80B*) head_q8_0, (const Q81B*) x_q8_1,
               tiles, (const float2*) cand, out_id, out_logit);
    check("q80_screen_top1");
}

}  // namespace basalt::kernels
