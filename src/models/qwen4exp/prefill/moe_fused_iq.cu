// src/models/qwen4exp/prefill/moe_fused_iq.cu - see include/basalt/models/qwen4exp/prefill/moe_fused_iq.hpp (the native prompt experts on
// the fused int8 kernels of moe_fused.cu).
//
// The arithmetic.  An activation block of 32 values is x = d_x * a, a = round(x / d_x) in -127..127, stored in natural
// order (per 64 values: 64 codes, then {d_0, d_1} and 8 unused bytes - 80 bytes, the Q2_0 path's size).  A weight
// block of 32 (or 16) values is w = d_w * q with q an int8: the i-quants' codebook entries with their signs applied
// (IQ2_XXS / IQ2_XS / IQ2_S: 0..43, IQ3_XXS: 0..62, IQ3_S: 0..15, IQ4_XS / IQ4_NL: -127..113), Q2_0's code - 1.  So
//     sum w x = d_w * d_x * sum q a,     |sum q a| <= 32 * 127 * 127 < 2^22,
// and the int32 dot becomes a float exactly with one float add: the mma starts from C = 0x4B400000 (the bits of
// 1.5 * 2^23), so as_float(D) - 1.5 * 2^23 is the dot.  Per output and 32 values: that add, d_w * d_x, one fma (the
// formats with a scale per 16 values: two dots, each times its d_w, then d_x).  d_w is llama.cpp's own: IQ2_XXS
// d (2s + 1) / 8, IQ2_XS / IQ2_S d (2s + 1) / 8 per 16, IQ3_XXS d (2s + 1) / 4, IQ3_S d (2s + 1), IQ4_XS d (s - 32),
// IQ4_NL and Q2_0 d (dequantize_row_* in ggml-quants.c, mmq-load-tiles.cuh).
//
// The load stage.  Per 64 values of K (a stage), a thread decodes one 32-value sub-block of one of the work item's
// weight rows: its block bytes are read from the blob with 16-bit loads (the GGUF blocks are 2-byte aligned: 66 / 74 /
// 82 / 98 / 110 / 136 / 18 bytes) one stage ahead into registers (and two 256-value blocks ahead into L2), then turned
// into 32 int8 and the sub-block's scales in shared memory, double-buffered.  The codebooks live in shared memory (up
// to 8 KB, IQ2_S).  The activations arrive by cp.async, four stages deep, as in moe_fused.cu; the fragments come by
// ldmatrix.  The products are mma.sync m16n8k32 (m16n8k16 for the formats with a scale per 16 values); the epilogues
// (SwiGLU, H to int8 per 32 features; down into the per-slot rows) are moe_fused.cu's.
//
// v2 (IQ3_XXS gate/up, IQ4_NL down).  The kernels above decode a stage's weights into shared
// memory for 64 routed rows, read each weight from global memory with 16-bit loads that touch one line per row, and
// pay three float operations per output and 32 values.  v2 instead:
//   - copies each weight row's raw GGUF bytes with 16-byte cp.async (from the 16-byte aligned chunks around them;
//     the bytes keep their offset within 16) - coalesced, no decode stage in between;
//   - decodes the weights straight into the mma A fragments (lane (g, t) needs entries t and 4 + t of rows g and
//     g + 8 of a 32-value sub-block: two codebook words with their signs, or one IQ4_NL word through the table);
//   - gives every warp its own 32 weight rows against all the item's routed rows (up to 128, 16 n8 tiles), so each
//     weight is decoded once per item and no warp waits for another's decode;
//   - takes the dot's scale in one fma: d_w is a half times a small integer, so 1.5 * 2^23 * d_w is exact and
//     fma(as_float(D), d_w, -1.5 * 2^23 * d_w) is round(dot * d_w); then acc = fma(that, d_x, acc);
//   - hands out items through an atomic counter (items differ in size: their routed rows), and prefetches the next
//     item's first weights into L2 while the current one runs.
// Same math as above, rounded in another order: the products agree to the last bits, H's int8 codes almost always.
#include "basalt/models/qwen4exp/prefill/moe_fused_iq.hpp"

#include <cuda_fp16.h>
#include <hip/hip_runtime.h>

#include "basalt/ggml/ggml.h"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include "basalt/log.hpp"

namespace basalt::prefill::fused {
namespace {

void ck(hipError_t e, const char* what) {
    if (e != hipSuccess) {
        basalt::log::error("basalt", "prefill fused experts (native): %s: %s", what, hipGetErrorString(e));
        std::exit(1);
    }
}

constexpr int AB = 80;                  // activation bytes per 64 values: 64 codes, {d0, d1}, 8 unused
constexpr int MAGIC = 0x4B400000;       // the bits of 1.5 * 2^23
constexpr float MAGICF = 12582912.0f;
// 16 warps, each 64 weight rows x 16 routed rows; WW of them along the weight rows and 16 / WW along the routed rows: a
// work item is (WR = 64 WW weight rows) x (TR = 256 / WW routed rows of one expert) - 256 x 64 or 128 x 128, chosen
// per launch by the rows per expert (pick_ww)
constexpr int THREADS = 512;
constexpr int WLD = 80;                 // bytes per decoded weight row of a stage: 64 int8 + 16 (no bank conflicts)
__host__ __device__ constexpr int tile_rows(int ww) { return 256 / ww; }
__host__ __device__ constexpr int weight_rows(int ww) { return 64 * ww; }
constexpr int ASTAGES = 4;              // cp.async depth of the activations (64 values of K a stage)
constexpr int GU_ROWS_K = 2560, D_ROWS_K = 640;   // K of gate/up (n_embd) and of down (n_ff)

// the formats (ggml type ids)
constexpr int T_IQ2_XXS = GGML_TYPE_IQ2_XXS, T_IQ2_XS = GGML_TYPE_IQ2_XS, T_IQ2_S = GGML_TYPE_IQ2_S,
              T_IQ3_XXS = GGML_TYPE_IQ3_XXS, T_IQ3_S = GGML_TYPE_IQ3_S, T_IQ4_XS = GGML_TYPE_IQ4_XS,
              T_IQ4_NL = GGML_TYPE_IQ4_NL, T_Q2_0 = GGML_TYPE_Q2_0;
static_assert(sizeof(block_iq2_xxs) == 66 && sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 &&
              sizeof(block_iq3_xxs) == 98 && sizeof(block_iq3_s) == 110 && sizeof(block_iq4_xs) == 136 &&
              sizeof(block_iq4_nl) == 18 && sizeof(block_q2_0) == 18, "the block layouts this file decodes");

// block bytes, scale per 16 values, codebook bytes in shared memory
__host__ __device__ constexpr int block_bytes(int t) {
    return t == T_IQ2_XXS ? 66 : t == T_IQ2_XS ? 74 : t == T_IQ2_S ? 82 : t == T_IQ3_XXS ? 98 : t == T_IQ3_S ? 110
         : t == T_IQ4_XS ? 136 : 18;
}
__host__ __device__ constexpr bool per16(int t) { return t == T_IQ2_XS || t == T_IQ2_S; }
__host__ __device__ constexpr int grid_bytes(int t) {
    return t == T_IQ2_XXS ? 256 * 8 : t == T_IQ2_XS ? 512 * 8 : t == T_IQ2_S ? 1024 * 8 : t == T_IQ3_XXS ? 256 * 4
         : t == T_IQ3_S ? 512 * 4 : 0;
}
__host__ __device__ constexpr size_t smem_bytes(int t, int ww, int tu = -1) {
    return (size_t) 2 * weight_rows(ww) * (WLD + 16) + (size_t) ASTAGES * tile_rows(ww) * AB +
           (size_t) tile_rows(ww) * 4 + grid_bytes(t) + (tu >= 0 && tu != t ? grid_bytes(tu) : 0);
}

// moe_fused.cu's grouping tables (the same layout: fused::group writes them)
struct Tables {
    int32_t *cnt, *off, *fill, *ts;
    int2* tiles;
};
size_t tiles_at(int n_expert) { return ((size_t) (4 * n_expert + 2) * 4 + 15) / 16 * 16; }
Tables tables(void* scratch, int n_expert) {
    int32_t* p = (int32_t*) scratch;
    return {p, p + n_expert, p + 2 * n_expert + 1, p + 3 * n_expert + 1,
            (int2*) ((uint8_t*) scratch + tiles_at(n_expert))};
}

// ---- activations in natural order: one warp per 64 values
__global__ void quant_act_nat_kernel(const float* __restrict__ x, int64_t nblk, uint8_t* __restrict__ xa) {
    const int64_t w = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    if (w >= nblk) return;
    const float v0 = x[w * 64 + lane], v1 = x[w * 64 + 32 + lane];
    float a0 = fabsf(v0), a1 = fabsf(v1);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        a0 = fmaxf(a0, __shfl_xor_sync(0xffffffffu, a0, o));
        a1 = fmaxf(a1, __shfl_xor_sync(0xffffffffu, a1, o));
    }
    uint8_t* out = xa + w * AB;
    out[lane] = (uint8_t) (int8_t) (a0 > 0.0f ? __float2int_rn(v0 * (127.0f / a0)) : 0);
    out[32 + lane] = (uint8_t) (int8_t) (a1 > 0.0f ? __float2int_rn(v1 * (127.0f / a1)) : 0);
    if (lane == 0) *(float4*) (out + 64) = make_float4(a0 / 127.0f, a1 / 127.0f, 0.0f, 0.0f);
}


// One work item = (TR routed rows of expert e - one or two of group()'s 64-row tiles -, a block of WR weight rows);
// a persistent grid walks the batch's items.  GU: gate/up rows of WR / 2 features (format WT) against the rows'
// tokens' activations, SwiGLU, H to int8 per 32 features into `out`.  !GU: down rows (format WT) against H, FP32 into
// `dm`.  Warp (wf, wt): weight rows 64 wf.. as four m16 tiles (GU: a tile = 8 features, gate rows as mma rows 0-7 and
// up rows as 8-15, so a lane holds gate and up of one feature), routed rows 16 wt.. as two n8.  WU (GU): the up rows'
// format when it differs from the gate's: a decode thread takes its row's format, both codebooks sit in shared
// memory, and the products run at m16n8k16 if either format has a scale per 16 values (a per-32 scale is both halves').
template <int WT, bool GU, int WW, int WU = WT>
__global__ void __launch_bounds__(THREADS, 1)
native_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
              const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm) {
}

// ---- v2 (see the top of the file).  A work item: 256 weight rows (gate/up: 128 features, the gate and up rows of 8
// features per m16 tile as above; down: 256 outputs) x up to 128 routed rows of one expert (group()'s 64-row tiles
// in pairs).  8 warps, warp w: weight rows 32 w.. (two m16 tiles) x all the item's routed rows (16 n8 tiles).  Along
// K: chunks of 128 values (the activations: codes and d_x per 32, two stages) and units of raw weight bytes (an
// IQ3_XXS super-block = two chunks, or four IQ4_NL blocks = one chunk, two buffers), one barrier per chunk.
constexpr int V2_THREADS = 256;
constexpr int V2_WR = 256;                                  // weight rows per item
constexpr int V2_NR = 128;                                  // routed rows per item
constexpr int V2_CSTR = 144;                                // bytes per routed row of a chunk: 128 codes + 16
constexpr int V2_ACT = V2_NR * V2_CSTR + 4 * V2_NR * 4;     // a chunk: codes [NR][CSTR], then d_x [4][NR]
constexpr int V2_PF = 2;                                    // raw units into L2 ahead
static_assert(V2_THREADS == V2_WR, "a thread per weight row for the L2 prefetches");
template <bool GU> struct V2 {
    static constexpr int K = GU ? GU_ROWS_K : D_ROWS_K;
    static constexpr int NC = K / 128;                      // chunks
    static constexpr int RB = GU ? 98 : 72;                 // raw bytes of a row per unit
    static constexpr int CPR = GU ? 2 : 1;                  // chunks per unit
    static constexpr int NU = NC / CPR;
    // bytes per row of a raw buffer: >= 14 + RB (the offset within 16), a multiple of 16, 28 words (rows g = 0..7
    // of a decode load fall in distinct banks)
    static constexpr int SLOT = 112;
    static constexpr int NP = SLOT / 16;
    static constexpr int NFB = (GU ? 1280 : 2560) / V2_WR;  // items per routed-row pair of tiles
    static constexpr int ACT_LD = K / 64 * AB;              // bytes per activation row (a token, or a row of H)
    static constexpr int OFF_RAW = 2 * V2_ACT;
    static constexpr int RAWBUF = V2_WR * SLOT;
    static constexpr int OFF_SROW = OFF_RAW + 2 * RAWBUF;
    static constexpr int OFF_GRID = OFF_SROW + V2_NR * 4;
    static constexpr int OFF_MISC = OFF_GRID + (GU ? 1024 : 0);
    static constexpr int SMEM = OFF_MISC + 16;
    static_assert(SLOT >= 14 + RB && SLOT % 16 == 0 && NC % CPR == 0, "v2 layout");
    static_assert(V2_WR * NP % V2_THREADS == 0 && V2_NR * 12 % V2_THREADS == 0, "v2 copy loops");
    static_assert(8 * V2_NR * 4 <= V2_ACT, "the H scale exchange fits in a chunk stage");
};

// GU: IQ3_XXS gate/up against the tokens' activations, SwiGLU, H to int8 per 32 features into `out`.  !GU: IQ4_NL
// down against H, FP32 into `dm`.  `ctr`: the launch's item counter, zero at the start.
template <bool GU>
__global__ void __launch_bounds__(V2_THREADS, 1)
v2_kernel(const Batch b, const NativeGeom geo, const Tables tb, const uint8_t* __restrict__ act,
          const int32_t* __restrict__ src, uint8_t* __restrict__ out, float* __restrict__ dm, int* __restrict__ ctr) {
}

unsigned blocks(int64_t n, int per) { return (unsigned) ((n + per - 1) / per); }

// per device: whether every kernel here runs (int8 tensor cores, device code in this build, fits), and their occupancy
// the mixed gate/up layers' (gate, up) formats the kernels are built for
#define FUSED_MIX(X) X(T_IQ2_S, T_IQ2_XXS)

struct DevInfo {
    bool done = false, ok = false;
    int sms = 0, occ = 1;
    bool mix_ok = false;   // the FUSED_MIX kernels run here
    int mix_occ = 1;
    int v2 = -1, v2_occ = 1;   // the v2 kernels: -1 not set up yet, 0 unavailable, 1 ready
};
std::mutex g_mu;
DevInfo g_dev[32];

template <int T, bool GU, int WW, int TU = T> bool setup_ww(int& occ) {
    hipFuncAttributes fa{};
    if (hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(native_kernel<T, GU, WW, TU>)) != hipSuccess || fa.ptxVersion < 80) return false;
    if (hipFuncSetAttribute(reinterpret_cast<const void*>(native_kernel<T, GU, WW, TU>), hipFuncAttributeMaxDynamicSharedMemorySize,
                             (int) smem_bytes(T, WW, TU)) != hipSuccess)
        return false;
    int o = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, reinterpret_cast<const void*>(native_kernel<T, GU, WW, TU>), THREADS, smem_bytes(T, WW, TU)) !=
            hipSuccess || o < 1)
        return false;
    occ = std::min(occ, o);
    return true;
}
template <int T, bool GU, int TU = T> bool setup_one(int& occ) {
    return setup_ww<T, GU, 4, TU>(occ) && setup_ww<T, GU, 2, TU>(occ);
}
template <bool GU> bool setup_v2(int& occ) {
    hipFuncAttributes fa{};
    if (hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(v2_kernel<GU>)) != hipSuccess || fa.ptxVersion < 80) return false;
    if (hipFuncSetAttribute(reinterpret_cast<const void*>(v2_kernel<GU>), hipFuncAttributeMaxDynamicSharedMemorySize, V2<GU>::SMEM) != hipSuccess)
        return false;
    int o = 0;
    if (hipOccupancyMaxActiveBlocksPerMultiprocessor(&o, reinterpret_cast<const void*>(v2_kernel<GU>), V2_THREADS, V2<GU>::SMEM) != hipSuccess ||
        o < 1)
        return false;
    occ = std::min(occ, o);
    basalt::log::info("basalt", "prompt experts, v2 %s kernel: %d registers, %zu bytes local, %d bytes shared",
                 GU ? "gate/up" : "down", fa.numRegs, (size_t) fa.localSizeBytes, V2<GU>::SMEM);
    return true;
}

const DevInfo& dev_info() {
    int dev = 0;
    hipGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev & 31];
    if (d.done) return d;
    d.done = true;
    int major = 0;
    hipDeviceGetAttribute(&major, hipDeviceAttributeComputeCapabilityMajor, dev);
    hipDeviceGetAttribute(&d.sms, hipDeviceAttributeMultiprocessorCount, dev);
    if (major < 8) return d;
    int occ = 1 << 20;
    d.ok = setup_one<T_IQ2_XXS, true>(occ) && setup_one<T_IQ2_XS, true>(occ) && setup_one<T_IQ2_S, true>(occ) &&
           setup_one<T_IQ3_XXS, true>(occ) && setup_one<T_IQ3_S, true>(occ) && setup_one<T_IQ4_XS, true>(occ) &&
           setup_one<T_Q2_0, false>(occ) && setup_one<T_IQ4_NL, false>(occ);
    d.occ = d.ok ? occ : 1;
    int mocc = 1 << 20;
    d.mix_ok = d.ok;
#define MIX_SETUP(TG, TU) d.mix_ok = d.mix_ok && setup_one<TG, true, TU>(mocc);
    FUSED_MIX(MIX_SETUP)
#undef MIX_SETUP
    d.mix_occ = d.mix_ok ? mocc : 1;
    hipGetLastError();
    return d;
}

// the v2 kernels are used unless a test overrides it
std::atomic<int> g_v2_override{-1};
bool v2_wanted() {
    const int o = g_v2_override.load();
    return o >= 0 ? o == 1 : true;
}
// the v2 kernels' blocks per SM when they are wanted and run on the current device, else 0
int v2_occ() {
    if (!v2_wanted() || !dev_info().ok) return 0;
    int dev = 0;
    hipGetDevice(&dev);
    std::lock_guard<std::mutex> lk(g_mu);
    DevInfo& d = g_dev[dev & 31];
    if (d.v2 < 0) {
        d.v2 = 0;
        int occ = 1 << 20;
        if (setup_v2<true>(occ) && setup_v2<false>(occ)) {
            d.v2 = 1;
            d.v2_occ = occ;
        } else {
            basalt::log::warn("basalt", "the v2 fused prompt kernels do not run on this device; the native kernels stay");
        }
        hipGetLastError();
    }
    return d.v2 == 1 ? d.v2_occ : 0;
}
// the v2 kernels' item counters, past the grouping tables (group_bytes() leaves 64 bytes for them)
int* v2_counters(const void* scratch, int64_t n, int n_expert) {
    const size_t tiles = (size_t) (n + kTileRows - 1) / kTileRows + (size_t) n_expert;
    const size_t at = (tiles_at(n_expert) + tiles * sizeof(int2) + 15) / 16 * 16;
    return (int*) ((uint8_t*) const_cast<void*>(scratch) + at);
}

bool gu_covered(int t) {
    return t == T_IQ2_XXS || t == T_IQ2_XS || t == T_IQ2_S || t == T_IQ3_XXS || t == T_IQ3_S || t == T_IQ4_XS;
}
bool d_covered(int t) { return t == T_Q2_0 || t == T_IQ4_NL; }

template <int T, bool GU, int TU = T>
void launch(int ww, unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
            const int32_t* src, void* out, float* dm, hipStream_t s) {
    const uint8_t* a = (const uint8_t*) act;
    uint8_t* o = (uint8_t*) out;
    if (ww == 4) native_kernel<T, GU, 4, TU><<<grid, THREADS, smem_bytes(T, 4, TU), s>>>(b, g, tb, a, src, o, dm);
    else native_kernel<T, GU, 2, TU><<<grid, THREADS, smem_bytes(T, 2, TU), s>>>(b, g, tb, a, src, o, dm);
}

bool mix_covered(int tg, int tu) {
    switch (tg * 100 + tu) {
#define MIX_OK(TG, TU) case TG * 100 + TU: return true;
        FUSED_MIX(MIX_OK)
#undef MIX_OK
        default: return false;
    }
}

template <bool GU>
void launch_v2(unsigned grid, const Batch& b, const NativeGeom& g, const Tables& tb, const void* act,
               const int32_t* src, void* out, float* dm, int* ctr, hipStream_t s) {
    v2_kernel<GU><<<grid, V2_THREADS, V2<GU>::SMEM, s>>>(b, g, tb, (const uint8_t*) act, src, (uint8_t*) out, dm, ctr);
}

// The work item's shape for a layer of `n` routed rows over `n_expert` experts: 128 routed rows when an expert has
// about one such tile (56 to 112 rows on average), else 64.
int pick_ww(int64_t n, int n_expert) {
    const double avg = (double) n / std::max(n_expert, 1);
    return avg > 56.0 && avg <= 112.0 ? 2 : 4;
}

}  // namespace

bool native_supported(int gu_type, int d_type, int up_type) {
    if (up_type >= 0 && up_type != gu_type)
        return requested() && mix_covered(gu_type, up_type) && d_covered(d_type) && dev_info().mix_ok;
    return requested() && gu_covered(gu_type) && d_covered(d_type) && dev_info().ok;
}

void native_v2_override(int mode) { g_v2_override.store(mode); }
bool native_v2_ready() { return v2_occ() > 0; }

void quantize_act_native(const float* x, int64_t rows, int64_t cols, void* xa, void* stream) {
    if (rows <= 0) return;
    const int64_t nblk = rows * (cols / 64);
    quant_act_nat_kernel<<<blocks(nblk, 8), 256, 0, (hipStream_t) stream>>>(x, nblk, (uint8_t*) xa);
    ck(hipGetLastError(), "quantize_act_native");
}

void experts_native(const Batch& b, const NativeGeom& g_in, int n_expert, int64_t n, const void* scratch, const void* xa,
                    const int32_t* src, void* ha, float* dm, void* stream) {
    if (b.e1 <= b.e0 || n <= 0) return;
    const DevInfo& d = dev_info();
    NativeGeom g = g_in;
    if (g.up_type < 0) {
        g.up_type = g.gu_type;
        g.up_row = g.gu_row;
    }
    const bool mix = g.up_type != g.gu_type;
    if (!d.ok || !(mix ? d.mix_ok && mix_covered(g.gu_type, g.up_type) : gu_covered(g.gu_type)) || !d_covered(g.d_type)) {
        basalt::log::error("basalt", "prefill fused experts (native): types %d / %d / %d are not covered here", g.gu_type,
                           g.up_type, g.d_type);
        std::exit(1);
    }
    const hipStream_t s = (hipStream_t) stream;
    const Tables tb = tables(const_cast<void*>(scratch), n_expert);
    const int ww = pick_ww(n, n_expert);
    // the most 64-row tiles the batch can have (every row in it, plus a partial tile per expert) - the items of the
    // ones inside a larger item end at once
    const int64_t tiles = (n + kTileRows - 1) / kTileRows + (b.e1 - b.e0);
    const unsigned g_gu = (unsigned) std::min<int64_t>(tiles * (1280 / weight_rows(ww)), (int64_t) d.sms * (mix ? d.mix_occ : d.occ));
    const unsigned g_d = (unsigned) std::min<int64_t>(tiles * (2560 / weight_rows(ww)), (int64_t) d.sms * d.occ);
    // v2: IQ3_XXS gate/up and IQ4_NL down, each on its own (H is the same either way)
    const int occ2 = (g.gu_type == T_IQ3_XXS || g.d_type == T_IQ4_NL) ? v2_occ() : 0;
    const bool v2_gu = occ2 > 0 && g.gu_type == T_IQ3_XXS && !mix, v2_d = occ2 > 0 && g.d_type == T_IQ4_NL;
    int* ctr = nullptr;
    if (occ2 > 0) {
        ctr = v2_counters(scratch, n, n_expert);
        ck(hipMemsetAsync(ctr, 0, 2 * sizeof(int), s), "v2 counters");
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            basalt::log::info("basalt", "prompt experts on the v2 native kernels");
    }
    if (v2_gu) {
        const unsigned gr = (unsigned) std::min<int64_t>(tiles * V2<true>::NFB, (int64_t) d.sms * occ2);
        launch_v2<true>(gr, b, g, tb, xa, src, ha, nullptr, ctr, s);
    } else if (mix) {
        switch (g.gu_type * 100 + g.up_type) {
#define MIX_GO(TG, TU) case TG * 100 + TU: launch<TG, true, TU>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
            FUSED_MIX(MIX_GO)
#undef MIX_GO
            default: break;
        }
    } else switch (g.gu_type) {
        case T_IQ2_XXS: launch<T_IQ2_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_XS: launch<T_IQ2_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ2_S: launch<T_IQ2_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_XXS: launch<T_IQ3_XXS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        case T_IQ3_S: launch<T_IQ3_S, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
        default: launch<T_IQ4_XS, true>(ww, g_gu, b, g, tb, xa, src, ha, nullptr, s); break;
    }
    if (v2_d) {
        const unsigned gr = (unsigned) std::min<int64_t>(tiles * V2<false>::NFB, (int64_t) d.sms * occ2);
        launch_v2<false>(gr, b, g, tb, ha, src, nullptr, dm, ctr + 1, s);
    } else if (g.d_type == T_Q2_0) launch<T_Q2_0, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    else launch<T_IQ4_NL, false>(ww, g_d, b, g, tb, ha, src, nullptr, dm, s);
    ck(hipGetLastError(), "experts_native");
}

}  // namespace basalt::prefill::fused
