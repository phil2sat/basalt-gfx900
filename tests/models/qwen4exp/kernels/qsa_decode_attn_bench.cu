// tests/models/qwen4exp/kernels/qsa_decode_attn_bench.cu - QSA decode attention on GFX900: the production kernel
// (included as-is) against geometry variants, timed per launch with hipEvents.
//
//   ./qsa_decode_attn_bench [cells] [iterations]
//
// Reports, per KV mode (0 = 16-bit pool, 1 = int8, 2 = rotated q4_0, 3 = hybrid), the chunk kernel, the merge kernel
// and the whole call, then the variants of the mode 0 (bf16, the configured cache) chunk kernel.
#include "basalt/models/qwen4exp/kernels/qsa_decode_attn.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q8.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/kernels/kv_fp4.cuh"
#include "basalt/log.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/models/qwen4exp/shape.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cfloat>
#include <functional>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace bk = basalt::kernels;
using basalt::models::qwen4exp::kA3b;

// the production code, the same way src/models/qwen4exp/kernels/qsa_decode_attn.cu builds it
namespace basalt::kernels {
#define Q4_NS bench_a3b
#define Q4_SHAPE kA3b
#include "qsa_decode_attn_body.inc"
#undef Q4_NS
#undef Q4_SHAPE
}  // namespace basalt::kernels

namespace {

void ck(hipError_t e, const char* w) {
    if (e != hipSuccess) {
        std::fprintf(stderr, "HIP error in %s: %s\n", w, hipGetErrorString(e));
        std::exit(2);
    }
}
template <typename T>
T* dalloc(size_t n) {
    T* p = nullptr;
    ck(hipMalloc(&p, n * sizeof(T)), "malloc");
    ck(hipMemset(p, 0, n * sizeof(T)), "memset");
    return p;
}

// ---- variant B: the production mode 0 chunk kernel with the value loop unrolled and branch-free ----------------
// Same math, same thread->dimension mapping (thread t owns dimension t, all G heads). The masked cells keep weight
// 0 in sp, so the row is clamped to 0 instead of skipping the iteration; 4 cells are loaded at a time so the loads
// overlap.
constexpr int kHD = bk::bench_a3b::HD, kG = bk::bench_a3b::G, kChunk = bk::bench_a3b::CHUNK;
constexpr int kThreads = bk::bench_a3b::THREADS, kWarps = bk::bench_a3b::WARPS;

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += basalt::kernels::__shfl_xor_w32(v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, basalt::kernels::__shfl_xor_w32(v, o));
    return v;
}

template <int THREADS, int CELL_SPLIT>
__global__ void __launch_bounds__(THREADS) attn_chunk_v0(const float* __restrict__ q, bk::QsaAttnPools p,
                                                         const int32_t* __restrict__ ids,
                                                         const int32_t* __restrict__ step, int n_kv_heads,
                                                         int page_size, float scale, float* __restrict__ part_acc,
                                                         float* __restrict__ part_m, float* __restrict__ part_l,
                                                         int n_chunks, int cap = 0, long long scratch_stride = 0) {
    constexpr int WPB = THREADS / 32;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * kG) * kHD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * bk::kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[kG][kHD];
    __shared__ float sp[kG][kChunk];
    __shared__ long long srow[kChunk];
    const int n_ids = __ldg(step + bk::kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * kChunk;
    const int n_here = min(kChunk, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < kG) { part_m[slot * kG + t] = -FLT_MAX; part_l[slot * kG + t] = 0.0f; }
        return;
    }
    for (int i = t; i < kG * kHD; i += THREADS) sq[i / kHD][i % kHD] = q[(size_t) (kvh * kG) * kHD + i];
    if (t < kChunk) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    for (int c = warp; c < kChunk; c += WPB) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < kG) sp[lane][c] = -FLT_MAX;
            continue;
        }
        float k8[8];
        bk::bench_a3b::load8_f16(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < kG; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = wsum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();
    for (int h = warp; h < kG; h += WPB) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = wmax(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = wsum(ea + eb);
        if (lane == 0) { part_m[slot * kG + h] = m; part_l[slot * kG + h] = l; }
    }
    __syncthreads();
    const int dim = CELL_SPLIT == 1 ? t : (t % kHD);
    const int part = CELL_SPLIT == 1 ? 0 : (t / kHD);
    float acc[kG];
#pragma unroll
    for (int h = 0; h < kG; ++h) acc[h] = 0.0f;
    for (int c = part; c < n_here; c += CELL_SPLIT * 4) {
        long long rows[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int cc = c + u * CELL_SPLIT;
            rows[u] = (cc < n_here && srow[cc] >= 0) ? srow[cc] : 0;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int cc = c + u * CELL_SPLIT;
            if (cc >= n_here) break;
            const float vv = bk::kv16_to_f32(p.v_pool[rows[u] * kHD + dim]);
            float* w = &sp[0][cc];
#pragma unroll
            for (int h = 0; h < kG; ++h) acc[h] = fmaf(w[h * kChunk], vv, acc[h]);
        }
    }
    if constexpr (CELL_SPLIT == 1) {
#pragma unroll
        for (int h = 0; h < kG; ++h) part_acc[((size_t) slot * kG + h) * kHD + dim] = acc[h];
    } else {
        __shared__ float sjoin[CELL_SPLIT][kG][kHD];
        if (part > 0) {
#pragma unroll
            for (int h = 0; h < kG; ++h) sjoin[part][h][dim] = acc[h];
        }
        __syncthreads();
        if (part == 0) {
#pragma unroll
            for (int h = 0; h < kG; ++h) {
                float s = acc[h];
                for (int pp = 1; pp < CELL_SPLIT; ++pp) s += sjoin[pp][h][dim];
                part_acc[((size_t) slot * kG + h) * kHD + dim] = s;
            }
        }
    }
}


// ---- variant H: split the G heads over NGROUPS thread groups of 256 (dim = t & 255) ----------------------------
// Identical mathematics: every head keeps its own cell loop in the same order, only different threads compute the
// heads. No cross-thread reduction, no extra LDS.
template <int NGROUPS>
__global__ void __launch_bounds__(256 * NGROUPS) attn_chunk_hsplit(const float* __restrict__ q, bk::QsaAttnPools p,
                                                                  const int32_t* __restrict__ ids,
                                                                  const int32_t* __restrict__ step, int n_kv_heads,
                                                                  int page_size, float scale, float* __restrict__ part_acc,
                                                                  float* __restrict__ part_m, float* __restrict__ part_l,
                                                                  int n_chunks, int cap = 0, long long scratch_stride = 0) {
    constexpr int THREADS = 256 * NGROUPS, WPB = THREADS / 32, HG = kG / NGROUPS;
    static_assert(kG % NGROUPS == 0, "head split must divide G");
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * kG) * kHD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * bk::kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[kG][kHD];
    __shared__ float sp[kG][kChunk];
    __shared__ long long srow[kChunk];
    const int n_ids = __ldg(step + bk::kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int grp = t >> 8, dim = t & 255;
    const int c0 = chunk * kChunk;
    const int n_here = min(kChunk, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < kG) { part_m[slot * kG + t] = -FLT_MAX; part_l[slot * kG + t] = 0.0f; }
        return;
    }
    for (int i = t; i < kG * kHD; i += THREADS) sq[i / kHD][i % kHD] = q[(size_t) (kvh * kG) * kHD + i];
    if (t < kChunk) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    for (int c = warp; c < kChunk; c += WPB) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < kG) sp[lane][c] = -FLT_MAX;
            continue;
        }
        float k8[8];
        bk::bench_a3b::load8_f16(p, false, srow[c], lane * 8, k8);
#pragma unroll
        for (int h = 0; h < kG; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            float s = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            s = wsum(s);
            if (lane == 0) sp[h][c] = s * scale;
        }
    }
    __syncthreads();
    for (int h = warp; h < kG; h += WPB) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = wmax(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        sp[h][lane] = ea;
        sp[h][lane + 32] = eb;
        const float l = wsum(ea + eb);
        if (lane == 0) { part_m[slot * kG + h] = m; part_l[slot * kG + h] = l; }
    }
    __syncthreads();
    float acc[HG];
#pragma unroll
    for (int h = 0; h < HG; ++h) acc[h] = 0.0f;
    for (int c = 0; c < kChunk; ++c) {
        const long long r = srow[c] >= 0 ? srow[c] : 0;
        const float v = bk::kv16_to_f32(p.v_pool[r * kHD + dim]);
#pragma unroll
        for (int h = 0; h < HG; ++h) acc[h] = fmaf(sp[grp * HG + h][c], v, acc[h]);
    }
#pragma unroll
    for (int h = 0; h < HG; ++h) part_acc[((size_t) slot * kG + grp * HG + h) * kHD + dim] = acc[h];
}

double timeit(hipEvent_t t0, hipEvent_t t1, int iters, const std::function<void()>& fn) {
    for (int i = 0; i < 10; ++i) fn();
    ck(hipDeviceSynchronize(), "sync");
    ck(hipEventRecord(t0), "rec");
    for (int i = 0; i < iters; ++i) fn();
    ck(hipEventRecord(t1), "rec");
    ck(hipEventSynchronize(t1), "sync");
    float ms = 0.0f;
    ck(hipEventElapsedTime(&ms, t0, t1), "elapsed");
    return (double) ms * 1000.0 / iters;   // us per call
}

}  // namespace

int main(int argc, char** argv) {
    const int cells = argc > 1 ? std::atoi(argv[1]) : 2048;
    const int iters = argc > 2 ? std::atoi(argv[2]) : 200;
    bk::QsaShapes s = bk::qsa_real_shapes();
    s.page_size = 64;
    const int H = (int) s.n_head_kv, D = (int) s.head_dim, G = D / bk::KV_Q8_GROUP;
    const int q4row = (int) bk::kv_q4_bytes_per_head(D);

    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q((size_t) s.n_head * D);
    for (auto& x : q) x = nd(rng);

    int32_t* d_ids = dalloc<int32_t>(cells);
    std::vector<int32_t> ids(cells);
    for (int i = 0; i < cells; ++i) ids[i] = i;
    ck(hipMemcpy(d_ids, ids.data(), cells * 4, hipMemcpyHostToDevice), "ids");
    int32_t step[bk::kStepCount];
    bk::qsa_step_fill(step, cells - 1, s);
    step[bk::kStepWidth] = cells;
    int32_t* d_step = dalloc<int32_t>(bk::kStepCount);
    ck(hipMemcpy(d_step, step, sizeof step, hipMemcpyHostToDevice), "step");

    const int64_t pages = (cells + s.page_size - 1) / s.page_size;
    int32_t* d_table = dalloc<int32_t>(pages);
    std::vector<int32_t> table(pages);
    for (int i = 0; i < (int) pages; ++i) table[i] = i;
    ck(hipMemcpy(d_table, table.data(), pages * 4, hipMemcpyHostToDevice), "table");

    float* d_q = dalloc<float>(q.size());
    ck(hipMemcpy(d_q, q.data(), q.size() * 4, hipMemcpyHostToDevice), "q");
    float* d_scr = dalloc<float>(bk::qsa_decode_attn_scratch_floats(cells, s) + 64);
    float* d_attn = dalloc<float>((size_t) s.n_head * D);

    const size_t rows = (size_t) pages * H * s.page_size;
    uint16_t* d_16 = dalloc<uint16_t>(rows * D * 2);
    int8_t* d_q8 = dalloc<int8_t>(rows * D * 2);
    uint16_t* d_s8 = dalloc<uint16_t>(rows * G * 2);
    uint8_t* d_q4 = dalloc<uint8_t>(rows * q4row * 2);

    bk::QsaAttnPools p0, p1, p2, p3;
    p0.k_pool = d_16; p0.v_pool = d_16 + rows * D; p0.page_table = d_table;
    p1.k_q = d_q8; p1.v_q = d_q8 + rows * D; p1.k_scale = d_s8; p1.v_scale = d_s8 + rows * G;
    p1.page_table = d_table;
    p2.k_q4 = d_q4; p2.v_q4 = d_q4 + rows * q4row; p2.page_table = d_table;
    p3.k_q = d_q8; p3.k_scale = d_s8; p3.v_q4 = d_q4; p3.page_table = d_table;

    hipEvent_t t0, t1;
    ck(hipEventCreate(&t0), "ev");
    ck(hipEventCreate(&t1), "ev");

    const int n_chunks = (int) ((cells + kChunk - 1) / kChunk);
    const float scale = 1.0f / sqrtf((float) kHD);
    const long long stride = (long long) bk::qsa_decode_attn_scratch_floats(cells, s);
    float* part_acc = d_scr;
    float* part_m = d_scr + (size_t) n_chunks * s.n_head * kHD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const dim3 chunk_grid((unsigned) n_chunks, (unsigned) s.n_head_kv, 1);
    const dim3 merge_grid((unsigned) s.n_head, 1);

    const struct { const char* name; bk::QsaAttnPools* p; int mode; } modes[4] = {
        {"bf16 pool (mode 0)", &p0, 0}, {"int8 (mode 1)", &p1, 1}, {"rot q4_0 (mode 2)", &p2, 2}, {"hybrid (mode 3)", &p3, 3}};

    std::printf("QSA decode attention, %d cells (%d chunks x %d kv heads), %d iterations, one query, GFX900\n",
                cells, n_chunks, H, iters);
    std::printf("%-20s %8s %8s %8s\n", "variant", "chunk us", "merge us", "total us");
    for (int m = 0; m < 4; ++m) {
        bk::QsaAttnPools p = *modes[m].p;
        auto chunks = [&] {
            switch (modes[m].mode) {
                case 0: bk::bench_a3b::ATTN_CHUNK(0)<<<chunk_grid, kThreads>>>(d_q, p, d_ids, d_step, H, (int) s.page_size,
                        scale, part_acc, part_m, part_l, n_chunks, cells, stride); break;
                case 1: bk::bench_a3b::ATTN_CHUNK(1)<<<chunk_grid, kThreads>>>(d_q, p, d_ids, d_step, H, (int) s.page_size,
                        scale, part_acc, part_m, part_l, n_chunks, cells, stride); break;
                case 2: bk::bench_a3b::ATTN_CHUNK(2)<<<chunk_grid, kThreads>>>(d_q, p, d_ids, d_step, H, (int) s.page_size,
                        scale, part_acc, part_m, part_l, n_chunks, cells, stride); break;
                default: bk::bench_a3b::ATTN_CHUNK(3)<<<chunk_grid, kThreads>>>(d_q, p, d_ids, d_step, H, (int) s.page_size,
                        scale, part_acc, part_m, part_l, n_chunks, cells, stride); break;
            }
        };
        auto merge = [&] {
            bk::bench_a3b::attn_merge_kernel<<<merge_grid, kHD>>>(part_acc, part_m, part_l, n_chunks, d_attn, stride);
        };
        const double tc = timeit(t0, t1, iters, chunks);
        const double tm = timeit(t0, t1, iters, merge);
        const double tt = timeit(t0, t1, iters, [&] { chunks(); merge(); });
        std::printf("%-20s %8.1f %8.1f %8.1f\n", modes[m].name, tc, tm, tt);
    }

    // variants of the mode 0 chunk kernel
    std::printf("\n%s\n", "mode 0 chunk kernel variants (same math, geometry only)");
    std::printf("%-28s %8s\n", "variant", "chunk us");
    {
        auto b = [&] {
            bk::bench_a3b::ATTN_CHUNK(0)<<<chunk_grid, kThreads>>>(d_q, p0, d_ids, d_step, H, (int) s.page_size, scale,
                                                               part_acc, part_m, part_l, n_chunks, cells, stride);
        };
        std::printf("%-28s %8.1f\n", "production 256 thr, 64 cells", timeit(t0, t1, iters, b));
    }
    {
        auto b = [&] {
            attn_chunk_v0<256, 1><<<chunk_grid, 256>>>(d_q, p0, d_ids, d_step, H, (int) s.page_size, scale, part_acc,
                                                        part_m, part_l, n_chunks, cells, stride);
        };
        std::printf("%-28s %8.1f\n", "V unroll4 256 thr", timeit(t0, t1, iters, b));
    }
    {
        auto b = [&] {
            attn_chunk_v0<512, 2><<<chunk_grid, 512>>>(d_q, p0, d_ids, d_step, H, (int) s.page_size, scale, part_acc,
                                                        part_m, part_l, n_chunks, cells, stride);
        };
        std::printf("%-28s %8.1f\n", "V unroll4 512 thr splits 2", timeit(t0, t1, iters, b));
    }
    {
        auto b = [&] {
            attn_chunk_hsplit<2><<<chunk_grid, 512>>>(d_q, p0, d_ids, d_step, H, (int) s.page_size, scale, part_acc,
                                                       part_m, part_l, n_chunks, cells, stride);
        };
        std::printf("%-28s %8.1f\n", "head split 2 (512 thr)", timeit(t0, t1, iters, b));
    }
    {
        auto b = [&] {
            attn_chunk_hsplit<4><<<chunk_grid, 1024>>>(d_q, p0, d_ids, d_step, H, (int) s.page_size, scale, part_acc,
                                                        part_m, part_l, n_chunks, cells, stride);
        };
        std::printf("%-28s %8.1f\n", "head split 4 (1024 thr)", timeit(t0, t1, iters, b));
    }
    // bit-exactness of the variants against the production chunk kernel (same math, different thread mapping)
    {
        const size_t n_acc = (size_t) n_chunks * s.n_head * kHD, n_ml = (size_t) n_chunks * s.n_head;
        auto grab = [&](std::vector<float>& a, std::vector<float>& m, std::vector<float>& l) {
            a.assign(n_acc, 0.0f); m.assign(n_ml, 0.0f); l.assign(n_ml, 0.0f);
            ck(hipMemcpy(a.data(), part_acc, n_acc * 4, hipMemcpyDeviceToHost), "d2h");
            ck(hipMemcpy(m.data(), part_m, n_ml * 4, hipMemcpyDeviceToHost), "d2h");
            ck(hipMemcpy(l.data(), part_l, n_ml * 4, hipMemcpyDeviceToHost), "d2h");
        };
        std::vector<float> a0, m0, l0, a1, m1, l1;
        // the pools hold zeros here, so fill the 16-bit pool and the query with random bits to make the check mean something
        std::vector<uint16_t> h16((size_t) rows * D * 2);
        for (auto& v : h16) v = (uint16_t) ((rng() & 0x3FFF) + 0x3800);
        ck(hipMemcpy(d_16, h16.data(), h16.size() * 2, hipMemcpyHostToDevice), "pool");
        bk::bench_a3b::ATTN_CHUNK(0)<<<chunk_grid, kThreads>>>(d_q, p0, d_ids, d_step, H, (int) s.page_size, scale,
                                                           part_acc, part_m, part_l, n_chunks, cells, stride);
        ck(hipDeviceSynchronize(), "sync");
        grab(a0, m0, l0);
        struct { const char* name; std::function<void()> run; } vars[2] = {
            {"V unroll4 512 thr splits 2", [&] {
                 attn_chunk_v0<512, 2><<<chunk_grid, 512>>>(d_q, p0, d_ids, d_step, H, (int) s.page_size, scale,
                                                             part_acc, part_m, part_l, n_chunks, cells, stride); }},
            {"head split 2 (512 thr)", [&] {
                 attn_chunk_hsplit<2><<<chunk_grid, 512>>>(d_q, p0, d_ids, d_step, H, (int) s.page_size, scale,
                                                            part_acc, part_m, part_l, n_chunks, cells, stride); }},
        };
        std::printf("\n%s\n", "bit-exactness against the production kernel (part_acc, part_m, part_l)");
        for (auto& v : vars) {
            ck(hipMemset(d_scr, 0, (n_acc + 2 * n_ml) * 4), "memset");
            v.run();
            ck(hipDeviceSynchronize(), "sync");
            grab(a1, m1, l1);
            int bad = 0;
            for (size_t i = 0; i < n_acc; ++i) bad += std::memcmp(&a0[i], &a1[i], 4) != 0;
            for (size_t i = 0; i < n_ml; ++i) bad += std::memcmp(&m0[i], &m1[i], 4) != 0;
            for (size_t i = 0; i < n_ml; ++i) bad += std::memcmp(&l0[i], &l1[i], 4) != 0;
            std::printf("  %-28s %s (%d of %zu values differ)\n", v.name, bad == 0 ? "bitwise identical" : "DIFFERS",
                        bad, n_acc + 2 * n_ml);
        }
    }
    return 0;
}
