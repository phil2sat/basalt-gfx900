#pragma once
// Internal IQ device module. Include through iq_kernels.cu to preserve dependencies and order.
namespace basalt::kernels {
namespace {
// ---------------------------------------------------------------- grouped native experts
constexpr int GU_ROWS = 256 / kIqWave;  // rows per block (one native wave per row)

// Group g is computed by block row g % gridDim.y: rows y, y + gridDim.y, ... < *n_groups.  The callers size the
// launch for the most groups a call can have (cap: every entry its own expert), but the count is only known on the
// device, and a verify window's PCIe call usually has no group at all: with one block row per possible group every
// unused one was cap x (2 n_ff / 8 + n_embd / 8) blocks that started only to return.  A smaller gridDim.y strides
// instead.  Each group's rows are computed by the same warp code in the same order either way, so the results do
// not depend on gridDim.y (gridDim.y = cap_groups is the one-row-per-group launch).
template<int TG>
__global__ void __launch_bounds__(256) native_gu_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                        const int32_t* __restrict__ grp_start,
                                                        const int32_t* __restrict__ n_groups,
                                                        const int32_t* __restrict__ ent_tok,
                                                        const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                        float* __restrict__ gate, float* __restrict__ up) {
    const int wave = threadIdx.x / kIqWave, lane = threadIdx.x % kIqWave;
    const int row = blockIdx.x * GU_ROWS + wave;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = as_global_u8(grp_ptr[g], off);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] float sc = 1.0f;
        if constexpr (TG == 40) sc = as_global_f32(grp_ptr[g], L.bytes - kNvfp4Tail)[is_up ? 1 : 0];
        for (int e = e0; e < e1; ++e) {
            float s = row_dot<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if constexpr (TG == 40) s *= sc;
            if (lane == 0) (is_up ? up : gate)[(size_t) e * L.n_ff + r] = s;
        }
    }
}

// native_gu_kernel with the group's entries taken GRP_NC at a time, each weight part decoded once per pass.
// A group has at most one entry per token of the window (kVerifyMaxT = 8; a --spec 5 window carries up to 6 tokens),
// so 6 takes such windows in one pass; 8 would take ~64-80 registers.
constexpr int GRP_NC = 6;
template<int T> inline constexpr int kGrpNc = GRP_NC;

// KC > 0: rows of KC calls (row_dot_multi's KC), and when every group has its own block row (no group stride) the
// dependents (the SwiGLU, then down) are let in at the start, so their launches and down's weight prefetch overlap the
// last wave; with the stride the waiting blocks would hold their slots through several waves.
template<int TG, bool STAGE_GRID = kStageIqGrid<TG>, int KC = 0, bool SKIP_HOT = false, int NC = kGrpNc<TG>>
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(256, 4) native_gu_multi_kernel(const unsigned long long* __restrict__ grp_ptr,
#else
__global__ void __launch_bounds__(256) native_gu_multi_kernel(const unsigned long long* __restrict__ grp_ptr,
#endif
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent_tok,
                                                              const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                              float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if constexpr (KC > 0) {
        if (ng <= (int) gridDim.y) pdl_launch_dependents();   // one pass of groups: the dependents wait out one wave
    }
    if (blockIdx.y >= ng) return;
    __shared__ alignas(16) uint32_t s_grid_buf[IqGridWords<TG, STAGE_GRID>::value];
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    const int wave = threadIdx.x / kIqWave, lane = threadIdx.x % kIqWave;
    const int row = blockIdx.x * GU_ROWS + wave;             // 0 .. 2*n_ff
    if (row >= 2 * L.n_ff) return;
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r * L.gu_row;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    float* dst = is_up ? up : gate;
    constexpr int kNc = NC;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_gu_kernel
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if constexpr (SKIP_HOT) {
            if (e1 - e0 >= 5) continue;
        }
        const uint8_t* wr = as_global_u8(grp_ptr[g], w_off);
        [[maybe_unused]] const float sc = expert_out_scale<TG>(grp_ptr[g], L, is_up ? 1 : 0);
        for (int e = e0; e < e1; e += kNc) {
            if constexpr (kNc == 1) {
                const int off1[1] = { ent_tok[e] * xb };
                float s1[1];
                row_dot_multi<TG, 1, true, STAGE_GRID, KC>(wr, xq, off1, 1, nb, lane, s1, s_grid);
                tail_scale<TG>(s1, sc);
                if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0];
            } else {
                const int n = min(kNc, e1 - e);
#if defined(__HIP_PLATFORM_AMD__)
                int off[kNc];
#pragma unroll
                for (int c = 0; c < kNc; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
                float s[kNc];
                row_dot_multi<TG, kNc, false, STAGE_GRID, KC>(wr, xq, off, n, nb, lane, s, s_grid);
                tail_scale<TG>(s, sc);
#pragma unroll
                for (int c = 0; c < kNc; ++c)
                    if (c < n && lane == c) dst[(size_t) (e + c) * L.n_ff + r] = s[c];
#else
                if (n == 1) {
                    const int off1[1] = { ent_tok[e] * xb };
                    float s1[1];
                    row_dot_multi<TG, 1, true, STAGE_GRID, KC>(wr, xq, off1, 1, nb, lane, s1, s_grid);
                    tail_scale<TG>(s1, sc);
                    if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0];
                } else if (n == 2) {
                    const int off2[2] = { ent_tok[e] * xb, ent_tok[e + 1] * xb };
                    float s2[2];
                    row_dot_multi<TG, 2, true, STAGE_GRID, KC>(wr, xq, off2, 2, nb, lane, s2, s_grid);
                    tail_scale<TG>(s2, sc);
                    if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = s2[lane];
                } else {
                    int off[kNc];
#pragma unroll
                    for (int c = 0; c < kNc; ++c) off[c] = ent_tok[e + min(c, n - 1)] * xb;
                    float s[kNc];
                    row_dot_multi<TG, kNc, false, STAGE_GRID, KC>(wr, xq, off, n, nb, lane, s, s_grid);
                    tail_scale<TG>(s, sc);
#pragma unroll
                    for (int c = 0; c < kNc; ++c)
                        if (c < n && lane == c) dst[(size_t) (e + c) * L.n_ff + r] = s[c];
                }
#endif
            }
        }
    }
}

// native_gu_multi_kernel with the group's activations in shared memory, kGuStageT entries at a time: a q8_1 block
// is 9 words, so the lanes' block-strided reads fall in distinct banks instead of spanning ~9 cache lines per load.
// The same loads in the same order from shared memory, so the same bits.
constexpr int kGuStageT = 8;

template<int TG, bool STAGE_GRID = kStageIqGrid<TG>>
__global__ void __launch_bounds__(256) native_gu_multi_sx_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                 const int32_t* __restrict__ grp_start,
                                                                 const int32_t* __restrict__ n_groups,
                                                                 const int32_t* __restrict__ ent_tok,
                                                                 const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                                 float* __restrict__ gate, float* __restrict__ up) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    __shared__ alignas(16) uint32_t s_grid_buf[IqGridWords<TG, STAGE_GRID>::value];
    extern __shared__ __align__(16) uint32_t s_x[];
    const uint32_t* s_grid = stage_iq_grid<TG, STAGE_GRID>(s_grid_buf, threadIdx.x, 256);
    const int wave = threadIdx.x / kIqWave, lane = threadIdx.x % kIqWave;
    const int row = blockIdx.x * GU_ROWS + wave;             // 0 .. 2*n_ff
    const bool valid = row < 2 * L.n_ff;                     // every thread stages, so none returns early
    const bool is_up = row >= L.n_ff;
    const int r = is_up ? row - (int) L.n_ff : row;
    const size_t w_off = valid ? (is_up ? L.up_off : 0) + (size_t) r * L.gu_row : 0;
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int xw = xb * (int) (sizeof(block_q8_1) / sizeof(uint32_t));   // words per entry
    const block_q8_1* sx = reinterpret_cast<const block_q8_1*>(s_x);
    float* dst = is_up ? up : gate;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const uint8_t* wr = as_global_u8(grp_ptr[g], w_off);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] const float sc = expert_out_scale<TG>(grp_ptr[g], L, is_up ? 1 : 0);
        for (int c0 = e0; c0 < e1; c0 += kGuStageT) {
            const int nc = min(kGuStageT, e1 - c0);
            lds_barrier();                                 // the previous entries' reads are done
            for (int i = threadIdx.x; i < nc * xw; i += 256) {
                const int c = i / xw, w = i - c * xw;
                s_x[i] = reinterpret_cast<const uint32_t*>(xq + (size_t) ent_tok[c0 + c] * xb)[w];
            }
            lds_barrier();
            if (!valid) continue;
            for (int e = c0; e < c0 + nc; e += GRP_NC) {     // the GRP_NC passes of native_gu_multi_kernel
                const int n = min(GRP_NC, c0 + nc - e), b = e - c0;
                if (n == 1) {
                    const int off1[1] = { b * xb };
                    float s1[1];
                    row_dot_multi<TG, 1, true, STAGE_GRID>(wr, sx, off1, 1, nb, lane, s1, s_grid);
                    tail_scale<TG>(s1, sc);
                    if (lane == 0) dst[(size_t) e * L.n_ff + r] = s1[0];
                } else if (n == 2) {
                    const int off2[2] = { b * xb, (b + 1) * xb };
                    float s2[2];
                    row_dot_multi<TG, 2, true, STAGE_GRID>(wr, sx, off2, 2, nb, lane, s2, s_grid);
                    tail_scale<TG>(s2, sc);
                    if (lane < 2) dst[(size_t) (e + lane) * L.n_ff + r] = s2[lane];
                } else {
                    int off[GRP_NC];
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c) off[c] = (b + min(c, n - 1)) * xb;
                    float sm[GRP_NC];
                    row_dot_multi<TG, GRP_NC, false, STAGE_GRID>(wr, sx, off, n, nb, lane, sm, s_grid);
                    tail_scale<TG>(sm, sc);
#pragma unroll
                    for (int c = 0; c < GRP_NC; ++c)
                        if (c < n && lane == c) dst[(size_t) (e + c) * L.n_ff + r] = sm[c];
                }
            }
        }
    }
}

// ---------------------------------------------------------------- IQ3_XXS gate/up on int8 tensor cores
// Per 32-value sub-block k the integer dot of a weight row and an entry's q8_1 block is exact in int32 whichever
// instruction computes it, so mma.sync m16n8k32 s8 takes it for 16 rows x 8 entries at once (A: the signed grid
// values, decoded once per row and sub-block straight into fragments; B: the entries' q8_1 codes; C starts at 0).
// The rest is Split<18>::apply's arithmetic on that integer, and the float terms are summed in row_dot_multi's
// order: the reference's lane L adds the terms k = L, L + 32, L + 64 in turn and the warp butterfly then adds the
// lanes' sums.  Here warp w holds lanes L = w, w + 8, w + 16, w + 24 (the sub-blocks k with k % 8 == w), adds each
// lane's terms in the same order with the same expression, and does the butterfly's first two steps; the block does
// the last three.  So the output is BITWISE native_gu_multi_kernel's (native_grouped_parity checks it).
//
// A block owns 32 consecutive gate or up rows of one group at a time and walks K in chunks of two 256-value blocks
// (196 bytes per row), cp.async'd kGmStages - 1 chunks ahead; the group's entries are staged 8 at a time with each
// q8_1 scale already a float.
constexpr int kGmRows = 32;                           // gate or up rows per block: two m16 tiles
constexpr int kGmCols = 8;                            // entries per pass: the mma's n8
constexpr int kGmStages = 3;                          // weight chunks in the ring
constexpr int kGmSeg = 2 * 98;                        // bytes of a row per chunk: two IQ3_XXS blocks
constexpr int kGmChunk = kGmRows * kGmSeg;            // bytes per ring slot
static_assert(sizeof(block_iq3_xxs) == 98, "the IQ3_XXS block this decodes");
static_assert(kGmCols * kGmRows * 9 * 4 <= kGmStages * kGmChunk, "the partial sums reuse the ring");

// shared memory: the ring, the grid, then kGmCols entries of 9 * n_embd / 32 words each + 4 (no bank conflicts on
// the B fragment loads: the entries' strides fall 4 banks apart)
size_t gu_mma_smem(int64_t n_embd) {
    return (size_t) kGmStages * kGmChunk + 256 * sizeof(uint32_t) +
           (size_t) kGmCols * (size_t) (9 * (n_embd / 32) + 4) * sizeof(uint32_t);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gm_cp4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)), "l"(src)
                 : "memory");
}
__device__ __forceinline__ void gm_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template<int N> __device__ __forceinline__ void gm_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
// d = A (16 x 32 s8, row) * B (32 x 8 s8, col), C = 0: the exact int32 dots
__device__ __forceinline__ void gm_mma(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0));
}
// the 4 sign bits of grid word w (0..7) of a sub-block: group w / 2's 7 bits with their parity as bit 7
// (unpack_ksigns), bits 4 (w & 1) .. 4 (w & 1) + 3
__device__ __forceinline__ uint32_t gm_sign_nib(uint32_t aux, int w) {
    const uint32_t v = (aux >> (7 * (w >> 1))) & 127u;
    const uint32_t s = v ^ ((__popc(v) & 1u) << 7);
    return (s >> (4 * (w & 1))) & 15u;
}
// a grid word with byte j negated where bit j of `nib` is set: (g ^ 0xff) + 1 per byte, no carry out of a byte as
// every grid value is >= 1 - the bytes __vsub4(g ^ m, m) gives
__device__ __forceinline__ uint32_t gm_signed(uint32_t g, uint32_t nib) {
    const uint32_t b = (nib * 0x204081u) & 0x01010101u;   // bit j of nib to bit 0 of byte j
    const uint32_t m = (b << 8) - b;                      // 0xff in those bytes
    return (g ^ m) + b;
}
// Row `bp` (an IQ3_XXS block in shared memory, 2-byte aligned), sub-block ib: grid words t and 4 + t (values
// 4t..4t+3 and 16+4t..16+4t+3, the A fragment's), the 4-bit scale and the block scale
__device__ __forceinline__ void gm_decode(const uint8_t* bp, int ib, int t, const uint32_t* grid, uint32_t& lo,
                                          uint32_t& hi, int& ls, float& dw) {
    const uint16_t* a16 = (const uint16_t*) (bp + 66 + 4 * ib);
    const uint32_t aux = (uint32_t) a16[0] | ((uint32_t) a16[1] << 16);
    lo = gm_signed(grid[bp[2 + 8 * ib + t]], gm_sign_nib(aux, t));
    hi = gm_signed(grid[bp[6 + 8 * ib + t]], gm_sign_nib(aux, 4 + t));
    ls = (int) (aux >> 28);
    dw = __half2float(*(const __half*) bp);
}
// Chunk c (ring slot `ring`) for warp w: sub-blocks k = 16c + w and 16c + 8 + w, i.e. the reference lanes
// L = k % 32 = w + 8 ((2c + s) % 4), held in acc[.][IIB + s] (IIB = 2 (c & 1)).
template<int IIB>
__device__ __forceinline__ void gm_chunk(float (&acc)[2][4][4], const uint8_t* ring, const uint32_t* s_grid,
                                         const uint32_t* s_x, int xs, int c, int ne, int w, int g, int t) {
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k = 16 * c + 8 * s + w;
        uint32_t b0 = 0, b1 = 0;
        if (g < ne) {
            const uint32_t* xp = s_x + g * xs + 9 * k;
            b0 = xp[1 + t];
            b1 = xp[5 + t];
        }
        const float d8a = 2 * t < ne ? __uint_as_float(s_x[(2 * t) * xs + 9 * k]) : 0.0f;
        const float d8b = 2 * t + 1 < ne ? __uint_as_float(s_x[(2 * t + 1) * xs + 9 * k]) : 0.0f;
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            uint32_t a[4];
            int ls[2];
            float dw[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
                gm_decode(ring + (16 * mt + 8 * h + g) * kGmSeg + 98 * s, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
            int si[4];
            gm_mma(si, a, b0, b1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {   // C: rows g (q < 2) and g + 8, entries 2t + (q & 1)
                int sumi = si[q];
                sumi = (ls[q >> 1] * sumi + sumi / 2) / 2;
                const float d = dw[q >> 1] * ((q & 1) ? d8b : d8a);
                acc[mt][IIB + s][q] += d * sumi;
            }
        }
    }
}
#endif

__global__ void __launch_bounds__(256, 2) native_gu_mma_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                               const int32_t* __restrict__ grp_start,
                                                               const int32_t* __restrict__ n_groups,
                                                               const int32_t* __restrict__ ent_tok,
                                                               const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                               float* __restrict__ gate, float* __restrict__ up) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    extern __shared__ __align__(16) uint8_t s_gm[];
    uint8_t* s_ring = s_gm;
    uint32_t* s_grid = (uint32_t*) (s_gm + kGmStages * kGmChunk);
    uint32_t* s_x = s_grid + 256;
    float* s_part = (float*) s_gm;   // after a pass's K loop: [entry][row][9] (warp w's sum at w)
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    s_grid[tid] = iq3xxs_grid[tid];  // visible from the first barrier of the K loop
    const int row0 = blockIdx.x * kGmRows;                   // 0 .. 2*n_ff, a tile of gate or of up rows
    const bool is_up = row0 >= (int) L.n_ff;
    const int r0 = is_up ? row0 - (int) L.n_ff : row0;
    float* dst = is_up ? up : gate;
    const size_t w_off = (is_up ? L.up_off : 0) + (size_t) r0 * L.gu_row;
    const int xb = (int) (L.n_embd / 32), xw = 9 * xb, xs = xw + 4;
    const int nch = (int) (L.n_embd / 512);
    for (int gi = blockIdx.y; gi < ng; gi += gridDim.y) {   // the group stride, as native_gu_kernel
        const uint8_t* wbase = (const uint8_t*) grp_ptr[gi] + w_off;
        const bool al4 = ((size_t) wbase & 3) == 0;
        const int e0 = grp_start[gi], e1 = grp_start[gi + 1];
        for (int e = e0; e < e1; e += kGmCols) {
            const int ne = min(kGmCols, e1 - e);
            // chunk c into its ring slot: 4-byte cp.async (the rows are 4-byte aligned when the blob is), else
            // 2-byte copies
            auto issue = [&](int c) {
                uint8_t* d = s_ring + (c % kGmStages) * kGmChunk;
                const uint8_t* src = wbase + (size_t) c * kGmSeg;
                if (al4) {
                    for (int q = tid; q < kGmRows * (kGmSeg / 4); q += 256) {
                        const int rr = q / (kGmSeg / 4), wq = q - rr * (kGmSeg / 4);
                        gm_cp4(d + rr * kGmSeg + 4 * wq, src + (size_t) rr * L.gu_row + 4 * wq);
                    }
                } else {
                    for (int q = tid; q < kGmRows * (kGmSeg / 2); q += 256) {
                        const int rr = q / (kGmSeg / 2), wq = q - rr * (kGmSeg / 2);
                        *(uint16_t*) (d + rr * kGmSeg + 2 * wq) =
                            *(const uint16_t*) (src + (size_t) rr * L.gu_row + 2 * wq);
                    }
                }
            };
#pragma unroll
            for (int c = 0; c < kGmStages - 1; ++c) {
                if (c < nch) issue(c);
                gm_commit();
            }
            for (int c = 0; c < ne; ++c) {   // the entries' q8_1 rows, the scale word as the float __low2float gives
                const uint32_t* xsrc = (const uint32_t*) (xq + (size_t) ent_tok[e + c] * xb);
                uint32_t* xd = s_x + c * xs;
                for (int i = tid; i < xw; i += 256) {
                    uint32_t v = xsrc[i];
                    if (i % 9 == 0) v = __float_as_uint(__half2float(__ushort_as_half((unsigned short) (v & 0xFFFFu))));
                    xd[i] = v;
                }
            }
            float acc[2][4][4];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int i = 0; i < 4; ++i)
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[mt][i][q] = 0.0f;
            for (int c = 0; c < nch; ++c) {
                gm_wait<kGmStages - 2>();   // chunk c is here (this thread's copies) ...
                __syncthreads();            // ... and everyone's; slot (c - 1) % kGmStages is free again
                if (c + kGmStages - 1 < nch) issue(c + kGmStages - 1);
                gm_commit();
                const uint8_t* ring = s_ring + (c % kGmStages) * kGmChunk;
                if (c & 1) gm_chunk<2>(acc, ring, s_grid, s_x, xs, c, ne, w, g, t);
                else gm_chunk<0>(acc, ring, s_grid, s_x, xs, c, ne, w, g, t);
            }
            gm_wait<0>();
            __syncthreads();
            // the butterfly's first two steps in the warp: (L + (L + 16)) for L = w and L = w + 8, then their sum
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const int row = 16 * mt + 8 * (q >> 1) + g, col = 2 * t + (q & 1);
                    const float lo = acc[mt][0][q] + acc[mt][2][q];
                    const float hi = acc[mt][1][q] + acc[mt][3][q];
                    s_part[(col * kGmRows + row) * 9 + w] = lo + hi;
                }
            __syncthreads();
            {   // its last three: lanes 0..7 -> 0..3 -> 0..1 -> 0
                const int row = tid & (kGmRows - 1), col = tid / kGmRows;
                if (col < ne) {
                    const float* p = s_part + (col * kGmRows + row) * 9;
                    const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
                    const float d0 = c0 + c2, d1 = c1 + c3;
                    dst[(size_t) (e + col) * L.n_ff + r0 + row] = d0 + d1;
                }
            }
            __syncthreads();   // the ring and the entries are free for the next pass
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();   // the host launches it only where device code for the tensor-core instructions was built
#endif
}

// ---------------------------------------------------------------- IQ3_S mmvq columns on int8 tensor cores
// mmvq_multi_kernel<21> with the 32-value integer dots on mma.sync m16n8k32 s8, as native_gu_mma_kernel does for
// IQ3_XXS: Split<21>::apply's arithmetic on each integer, the float terms summed in row_dot_multi's order (lane L adds
// k = L, L + 32, ... in turn, then warp_sum).  Warp w takes sub-block w of every block, i.e. the lanes
// L = 8 (kbx % 4) + w; walking the blocks in order it keeps one sum per such lane (acc[.][kbx % 4]), does the
// butterfly's first two steps, and the block does the last three.  So every column is BITWISE mmvq_multi_kernel's
// (iq_multi_parity checks it).
//
// A block owns 16 MT consecutive rows and walks K two blocks (220 bytes per row) at a time; a ring slot holds those
// and the columns' sixteen q8_1 blocks, cp.async'd STAGES - 1 slots ahead.
constexpr int kM3Seg = 2 * 110;    // bytes of a row per slot: two IQ3_S blocks
constexpr int kM3ColWords = 148;   // a staged column: sixteen 9-word q8_1 blocks, padded (conflict-free B loads)
template<int MT> struct M3Cfg {
    static constexpr int R = 16 * MT;                              // rows per block
    static constexpr int STAGES = MT == 1 ? 5 : 3;
    static constexpr int WBYTES = R * kM3Seg;                      // weight bytes of a slot
    static constexpr int SLOT = WBYTES + kGmCols * kM3ColWords * 4;
    static constexpr int RING = STAGES * SLOT;
    static constexpr int SMEM = RING + 512 * 4;                    // and the grid
};
static_assert(sizeof(block_iq3_s) == 110 && sizeof(block_q8_1) == 36, "the blocks this stages");
static_assert(M3Cfg<1>::SMEM <= 48 * 1024 && M3Cfg<2>::SMEM <= 48 * 1024, "static shared memory");
static_assert(M3Cfg<1>::SLOT % 16 == 0 && M3Cfg<2>::SLOT % 16 == 0 && M3Cfg<1>::WBYTES % 16 == 0 &&
              M3Cfg<2>::WBYTES % 16 == 0, "16-byte copies into the column part");
static_assert(kGmCols * M3Cfg<1>::R * 9 * 4 <= M3Cfg<1>::RING && kGmCols * M3Cfg<2>::R * 9 * 4 <= M3Cfg<2>::RING,
              "the partial sums reuse the ring");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gm_cp16(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"((unsigned) __cvta_generic_to_shared(dst)),
                 "l"(src) : "memory");
}
// Row `bp` (an IQ3_S block in shared memory, 2-byte aligned), sub-block ib: the signed grid words t and 4 + t (values
// 4t..4t+3 and 16+4t..16+4t+3, the A fragment's; sign bit v of the sub-block's 32 is value v's), the integer scale
// and the block scale
__device__ __forceinline__ void m3_decode(const uint8_t* bp, int ib, int t, const uint32_t* grid, uint32_t& lo,
                                          uint32_t& hi, int& ls, float& dw) {
    const uint32_t qh = bp[66 + ib];
    const uint16_t* s16 = (const uint16_t*) (bp + 74 + 4 * ib);
    const uint32_t sg = (uint32_t) s16[0] | ((uint32_t) s16[1] << 16);
    lo = gm_signed(grid[bp[2 + 8 * ib + t] | (((qh >> t) & 1u) << 8)], (sg >> (4 * t)) & 15u);
    hi = gm_signed(grid[bp[6 + 8 * ib + t] | (((qh >> (4 + t)) & 1u) << 8)], (sg >> (16 + 4 * t)) & 15u);
    ls = 1 + 2 * ((bp[106 + ib / 2] >> (4 * (ib & 1))) & 0x0F);
    dw = __half2float(*(const __half*) bp);
}
// One slot for warp w: blocks 2c and 2c + 1, sub-block w of each, i.e. the lanes L = w + 8 (kbx % 4) held in
// acc[.][IIB + s] (IIB = 2 (c & 1)).  C fragment q: row 16 mt + g (q < 2) or + 8, column 2 t + (q & 1).
template<int MT, int IIB>
__device__ __forceinline__ void m3_slot(float (&acc)[MT][4][4], const uint8_t* slot, const uint32_t* s_grid,
                                        int ncols, int w, int g, int t) {
    const uint32_t* sx = (const uint32_t*) (slot + M3Cfg<MT>::WBYTES);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
        const int k = 8 * s + w;   // the slot's q8_1 block
        uint32_t b0 = 0, b1 = 0;
        if (g < ncols) {
            const uint32_t* xp = sx + g * kM3ColWords + 9 * k;
            b0 = xp[1 + t];
            b1 = xp[5 + t];
        }
        const float d8a = 2 * t < ncols ? __low2float(*(const half2*) (sx + (2 * t) * kM3ColWords + 9 * k)) : 0.0f;
        const float d8b =
            2 * t + 1 < ncols ? __low2float(*(const half2*) (sx + (2 * t + 1) * kM3ColWords + 9 * k)) : 0.0f;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
            uint32_t a[4];
            int ls[2];
            float dw[2];
#pragma unroll
            for (int h = 0; h < 2; ++h)
                m3_decode(slot + (16 * mt + 8 * h + g) * kM3Seg + 110 * s, w, t, s_grid, a[h], a[2 + h], ls[h], dw[h]);
            int si[4];
            gm_mma(si, a, b0, b1);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                int sumi = si[q];
                sumi *= ls[q >> 1];
                const float d = dw[q >> 1] * ((q & 1) ? d8b : d8a);
                acc[mt][IIB + s][q] += d * sumi;
            }
        }
    }
}
#endif

template<int MT>
__global__ void __launch_bounds__(256, 2) mmvq_iq3s_mma_kernel(const uint8_t* __restrict__ W, size_t rb,
                                                               const block_q8_1* __restrict__ X, float* __restrict__ y,
                                                               int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using C = M3Cfg<MT>;
    __shared__ __align__(16) uint8_t s_m3[C::SMEM];
    uint32_t* s_grid = (uint32_t*) (s_m3 + C::RING);
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    for (int i = tid; i < 512; i += 256) s_grid[i] = iq3s_grid[i];   // visible from the first barrier of the K loop
    const int row0 = blockIdx.x * C::R;
    const int nch = n_in / 512;
    const int last = n_out - 1;   // rows past n_out stage a valid row, never stored
    const uint8_t* xb = (const uint8_t*) X;
    const size_t col_bytes = (size_t) (n_in / 32) * 36;
    const bool w4 = (((size_t) W | rb) & 3) == 0;   // every row 4-byte aligned (rb is a multiple of 4 here)
    const bool x16 = ((size_t) xb & 15) == 0;      // then so is every run of 16 q8_1 blocks
    auto issue_w = [&](int c) {
        uint8_t* d = s_m3 + (c % C::STAGES) * C::SLOT;
        const uint8_t* src = W + (size_t) c * kM3Seg;
        if (w4) {
            for (int q = tid; q < C::R * (kM3Seg / 4); q += 256) {
                const int rr = q / (kM3Seg / 4), wq = q - rr * (kM3Seg / 4);
                gm_cp4(d + rr * kM3Seg + 4 * wq, src + (size_t) min(row0 + rr, last) * rb + 4 * wq);
            }
        } else {
            for (int q = tid; q < C::R * (kM3Seg / 2); q += 256) {
                const int rr = q / (kM3Seg / 2), wq = q - rr * (kM3Seg / 2);
                *(uint16_t*) (d + rr * kM3Seg + 2 * wq) =
                    *(const uint16_t*) (src + (size_t) min(row0 + rr, last) * rb + 2 * wq);
            }
        }
    };
    auto issue_x = [&](int c) {
        uint8_t* d = s_m3 + (c % C::STAGES) * C::SLOT + C::WBYTES;
        const uint8_t* src = xb + (size_t) c * 576;
        if (x16) {
            for (int q = tid; q < ncols * 36; q += 256) {
                const int cc = q / 36, wq = q - cc * 36;
                gm_cp16(d + cc * (kM3ColWords * 4) + 16 * wq, src + cc * col_bytes + 16 * wq);
            }
        } else {
            for (int q = tid; q < ncols * 144; q += 256) {
                const int cc = q / 144, wq = q - cc * 144;
                gm_cp4(d + cc * (kM3ColWords * 4) + 4 * wq, src + cc * col_bytes + 4 * wq);
            }
        }
    };
    // weights (constant) before pdl_wait, activations after it; group 0 holds all of the first weights
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c)
        if (c < nch) issue_w(c);
    pdl_wait();
#pragma unroll
    for (int c = 0; c < C::STAGES - 1; ++c) {
        if (c < nch) issue_x(c);
        gm_commit();
    }
    float acc[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[mt][i][q] = 0.0f;
    for (int c = 0; c < nch; ++c) {
        gm_wait<C::STAGES - 2>();   // slot c is here (this thread's copies) ...
        __syncthreads();            // ... and everyone's; slot (c - 1) % STAGES is free again
        if (c + C::STAGES - 1 < nch) {
            issue_w(c + C::STAGES - 1);
            issue_x(c + C::STAGES - 1);
        }
        gm_commit();
        const uint8_t* slot = s_m3 + (c % C::STAGES) * C::SLOT;
        if (c & 1) m3_slot<MT, 2>(acc, slot, s_grid, ncols, w, g, t);
        else m3_slot<MT, 0>(acc, slot, s_grid, ncols, w, g, t);
    }
    gm_wait<0>();
    __syncthreads();
    float* s_part = (float*) s_m3;   // [column][row][9]: warp w's sum at w
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int q = 0; q < 4; ++q) {   // the butterfly's steps 16 (L and L + 16) and 8
            const int row = 16 * mt + 8 * (q >> 1) + g, col = 2 * t + (q & 1);
            const float lo = acc[mt][0][q] + acc[mt][2][q];
            const float hi = acc[mt][1][q] + acc[mt][3][q];
            s_part[(col * C::R + row) * 9 + w] = lo + hi;
        }
    __syncthreads();
    {   // steps 4, 2 and 1: lanes 0..7 -> 0..3 -> 0..1 -> 0
        const int row = tid % C::R, col = tid / C::R;
        if (col < ncols && row0 + row < n_out) {
            const float* p = s_part + (col * C::R + row) * 9;
            const float c0 = p[0] + p[4], c1 = p[1] + p[5], c2 = p[2] + p[6], c3 = p[3] + p[7];
            const float d0 = c0 + c2, d1 = c1 + c3;
            y[(size_t) col * n_out + row0 + row] = d0 + d1;
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();   // the host launches it only where device code for the tensor-core instructions was built
#endif
}

__global__ void swiglu_entries_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ h,
                                      long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    h[i] = (g / (1.0f + __expf(-g))) * up[i];
}

template<int TD>
__global__ void __launch_bounds__(256) native_down_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                          const int32_t* __restrict__ grp_start,
                                                          const int32_t* __restrict__ n_groups,
                                                          const int32_t* __restrict__ ent_dst,
                                                          const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                          float* __restrict__ out) {
    const int wave = threadIdx.x / kIqWave, lane = threadIdx.x % kIqWave;
    const int r = blockIdx.x * kIqDownRows + wave;
    if (r >= L.n_embd) return;
    const size_t off = L.down_off + (size_t) r * L.d_row;
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int ng = *n_groups;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // as native_gu_kernel
        const uint8_t* wr = as_global_u8(grp_ptr[g], off);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] float sc = 1.0f;
        if constexpr (TD == 40) sc = as_global_f32(grp_ptr[g], L.bytes - kNvfp4Tail)[2];
        for (int e = e0; e < e1; ++e) {
            float s = row_dot<TD>(wr, hq + (size_t) e * hb, nb, lane);
            if constexpr (TD == 40) s *= sc;
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s;
        }
    }
}

// native_down_kernel with the entries taken GRP_NC at a time.  DEP: launched as a programmatic dependent - the
// block's first group's weight rows are prefetched into L2 before the wait (and, for IQ4_NL, loaded into registers).
template<int TD, bool DEP = false>
__global__ void __launch_bounds__(256) native_down_multi_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                const int32_t* __restrict__ grp_start,
                                                                const int32_t* __restrict__ n_groups,
                                                                const int32_t* __restrict__ ent_dst,
                                                                const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                                float* __restrict__ out) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    constexpr bool PRE = DEP && TD == 20;
    // PRE: this thread's weight words for the block's first group are loaded before the wait (the weights do not
    // depend on the previous kernel), so the first entry batch starts with them in registers
    typename Split<TD>::W pre[5];
    bool pre_ok = false;
    if constexpr (DEP && PRE && TD == 20) {
        if (L.n_ff == 640) {
            const int r = blockIdx.x * 32 + (threadIdx.x >> 3), t = threadIdx.x & 7;
            if (r < L.n_embd) {
                const uint8_t* wr = as_global_u8(grp_ptr[blockIdx.y], L.down_off + (size_t) r * L.d_row);
                using F = Fmt<TD>;
                constexpr int ks[5] = { 0, 32, 16, 8, 24 };
#pragma unroll
                for (int i = 0; i < 5; ++i) {
                    const int k = t + ks[i];
                    pre[i] = Split<TD>::load(wr, k / F::ipb, F::step * (k % F::ipb));
                }
                pre_ok = true;
            }
        }
    }
    if constexpr (DEP) {
        const int rows = L.n_ff == 640 ? (kDown40<TD> ? 32 : TD == 42 ? 16 : 8) : 8;
        const int r0 = blockIdx.x * rows, nr = min(rows, (int) L.n_embd - r0);
#if !defined(__HIP_PLATFORM_AMD__)
        const uint8_t* p = (const uint8_t*) grp_ptr[blockIdx.y] + L.down_off + (size_t) r0 * L.d_row;
        for (int o = threadIdx.x * 128; o < nr * (int) L.d_row; o += 256 * 128)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
#else
        (void) nr;
#endif
        pdl_wait();
        pdl_launch_dependents();   // the tail wait may start polling the tiers once every block is past its wait
    }
    __shared__ uint32_t s_hq_buf[GRP_NC * 20 * 9];
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    if constexpr (kDown40<TD>) {   // K = 40 calls per row either way: 8 lanes a row
        if (hb == 20) {
            const int r = blockIdx.x * 32 + (threadIdx.x >> 3);
            const int t = threadIdx.x & 7;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* wr = as_global_u8(grp_ptr[g], w_off);
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                [[maybe_unused]] const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const bool use_pre = PRE && pre_ok && g == blockIdx.y && e == e0;
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    lds_barrier();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    lds_barrier();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            if constexpr (PRE) {
                                if (use_pre) row_dot_40_sub8<TD, 1, true, true>(wr, s_hq, off1, 1, t, s1, pre);
                                else row_dot_40_sub8<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            } else row_dot_40_sub8<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            tail_scale<TD>(s1, sc);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            if constexpr (PRE) {
                                if (use_pre) row_dot_40_sub8<TD, 2, true, true>(wr, s_hq, off2, 2, t, s2, pre);
                                else row_dot_40_sub8<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            } else row_dot_40_sub8<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            tail_scale<TD>(s2, sc);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
                        } else {
                            int off[GRP_NC];
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * 20;
                            float s[GRP_NC];
                            if constexpr (PRE) {
                                if (use_pre) row_dot_40_sub8<TD, GRP_NC, false, true>(wr, s_hq, off, n, t, s, pre);
                                else row_dot_40_sub8<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                            } else row_dot_40_sub8<TD, GRP_NC>(wr, s_hq, off, n, t, s);
                            tail_scale<TD>(s, sc);
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c)
                                if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                        }
                    }
                }
            }
            return;
        }
    } else if constexpr (TD == 42) {
        if (hb == 20) {
            const int r = blockIdx.x * 16 + (threadIdx.x >> 4);
            const int t = threadIdx.x & 15;
            const bool valid_r = (r < L.n_embd);
            const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int g = blockIdx.y; g < ng; g += gridDim.y) {
                const uint8_t* wr = as_global_u8(grp_ptr[g], w_off);
                const int e0 = grp_start[g], e1 = grp_start[g + 1];
                for (int e = e0; e < e1; e += GRP_NC) {
                    const int n = min(GRP_NC, e1 - e);
                    const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                    const int words = n * (20 * 9);
                    lds_barrier();
                    for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                    lds_barrier();
                    if (valid_r) {
                        if (n == 1) {
                            const int off1[1] = { 0 };
                            float s1[1];
                            row_dot_20_sub16<TD, 1, true>(wr, s_hq, off1, 1, t, s1);
                            if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                        } else if (n == 2) {
                            const int off2[2] = { 0, 20 };
                            float s2[2];
                            row_dot_20_sub16<TD, 2, true>(wr, s_hq, off2, 2, t, s2);
                            if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
                        } else {
                            int off[GRP_NC];
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * 20;
                            float s[GRP_NC];
                            row_dot_20_sub16<TD, GRP_NC>(wr, s_hq, off, n, t, s);
#pragma unroll
                            for (int c = 0; c < GRP_NC; ++c)
                                if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                        }
                    }
                }
            }
            return;
        }
    }
    const int wave = threadIdx.x / kIqWave, lane = threadIdx.x % kIqWave;
    const int r = blockIdx.x * kIqDownRows + wave;
    const bool valid_r = (r < L.n_embd);
    const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {   // the group stride, as native_gu_kernel
        const uint8_t* wr = as_global_u8(grp_ptr[g], w_off);
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        [[maybe_unused]] const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
        if (hb == 20) {
            const block_q8_1* s_hq = reinterpret_cast<const block_q8_1*>(s_hq_buf);
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 20);
                const int words = n * (20 * 9);
                lds_barrier();
                for (int i = threadIdx.x; i < words; i += 256) s_hq_buf[i] = src[i];
                lds_barrier();
                if (valid_r) {
                    if (n == 1) {
                        const int off1[1] = { 0 };
                        float s1[1];
                        row_dot_multi<TD, 1, true>(wr, s_hq, off1, 1, nb, lane, s1);
                        tail_scale<TD>(s1, sc);
                        if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
                    } else if (n == 2) {
                        const int off2[2] = { 0, 20 };
                        float s2[2];
                        row_dot_multi<TD, 2, true>(wr, s_hq, off2, 2, nb, lane, s2);
                        tail_scale<TD>(s2, sc);
                        if (lane < 2) out[(size_t) ent_dst[e + lane] * L.n_embd + r] = s2[lane];
                    } else {
                        int off[GRP_NC];
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c) off[c] = min(c, n - 1) * 20;
                        float s[GRP_NC];
                        row_dot_multi<TD, GRP_NC>(wr, s_hq, off, n, nb, lane, s);
                        tail_scale<TD>(s, sc);
#pragma unroll
                        for (int c = 0; c < GRP_NC; ++c)
                            if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
                    }
                }
            }
        } else if (valid_r) {
            for (int e = e0; e < e1; e += GRP_NC) {
                const int n = min(GRP_NC, e1 - e);
                int off[GRP_NC];
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c) off[c] = (e + min(c, n - 1)) * hb;
                float s[GRP_NC];
                row_dot_multi<TD, GRP_NC>(wr, hq, off, n, nb, lane, s);
                tail_scale<TD>(s, sc);
#pragma unroll
                for (int c = 0; c < GRP_NC; ++c)
                    if (c < n && lane == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
            }
        }
    }
}

// 8-lane sub-warp row dot for any K = nb * ipb calls: lane t of the eight stands for the warp lanes t, t + 8, t + 16
// and t + 24 of row_dot_multi, each one's calls lane-strided by 32 and summed in the same order, then warp_sum's tree:
// the xor-16 and xor-8 steps inside the lane, the last three across the eight.  The same bits as row_dot_multi with
// every lane busy (a K of 72, n_ff 2304, leaves 24 of 32 lanes idle in row_dot_multi's third pass).
// KC > 0: K == KC at compile time (unrolled, as row_dot_multi's KC).
template<int TY, int NC, bool EXACT_N = false, int KC = 0, int CONST_STRIDE = 0>
__device__ __forceinline__ void row_dot_sub8(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                             int K, int t, float (&s)[NC]) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#if defined(__HIP_PLATFORM_AMD__)
    if constexpr (TY == 40 || TY == 8) {
        const int k_limit = KC > 0 ? KC : K;
        const int iqs = F::step * (t % F::ipb);
        constexpr int kbx_step = 32 / F::ipb;
        float a02[NC], a1[NC];
#pragma clang loop unroll(disable)
        for (int qi = 0; qi < 4; ++qi) {
            const int q = ((qi & 1) << 1) | (qi >> 1);   // 0, 2, 1, 3
            float acc[NC];
#pragma unroll
            for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
            const int k0 = t + 8 * q;
            int kbx = k0 / F::ipb;
#pragma clang loop unroll(disable)
            for (int k = k0; k < k_limit; k += 32, kbx += kbx_step) {
                const typename S::W w = S::load(row, kbx, iqs);
                const block_q8_1* xk = x + kbx * (F::qk / 32);
#pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if constexpr (!EXACT_N) {
                        if (c >= n) break;
                    }
                    if constexpr (CONST_STRIDE > 0) acc[c] += S::apply(w, xk + c * CONST_STRIDE, iqs);
                    else acc[c] += S::apply(w, xk + off[c], iqs);
                }
            }
            if (qi == 0) {
#pragma unroll
                for (int c = 0; c < NC; ++c) a02[c] = acc[c];
            } else if (qi == 1) {
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (EXACT_N || c < n) a02[c] = __fadd_rn(a02[c], acc[c]);
            } else if (qi == 2) {
#pragma unroll
                for (int c = 0; c < NC; ++c) a1[c] = acc[c];
            } else {
#pragma unroll
                for (int c = 0; c < NC; ++c)
                    if (EXACT_N || c < n) s[c] = __fadd_rn(a02[c], __fadd_rn(a1[c], acc[c]));
            }
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            if (EXACT_N || c < n) {
#pragma unroll
                for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(iq_subwave_mask(8), s[c], o, 8);
            }
        }
        return;
    }
#endif
    auto run_quarter = [&](int i, float (&acc)[NC]) {
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
        const auto call = [&](int k) {
            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
            const typename S::W w = S::load(row, kbx, iqs);
            const block_q8_1* xk = x + kbx * (F::qk / 32);
#pragma unroll
            for (int c = 0; c < NC; ++c)
                if (EXACT_N || c < n) {
                    if constexpr (CONST_STRIDE > 0) acc[c] += S::apply(w, xk + c * CONST_STRIDE, iqs);
                    else acc[c] += S::apply(w, xk + off[c], iqs);
                }
        };
        if constexpr (KC > 0) {
#if defined(__HIP_PLATFORM_AMD__)
#pragma clang loop unroll(disable)
            for (int k = t + 8 * i; k < KC; k += 32) call(k);
#else
#pragma unroll
            for (int k = t + 8 * i; k < KC; k += 32) call(k);
#endif
        } else {
            for (int k = t + 8 * i; k < K; k += 32) call(k);
        }
    };
    float a02[NC], cur[NC];
    run_quarter(0, a02);
    run_quarter(2, cur);
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (EXACT_N || c < n) a02[c] = __fadd_rn(a02[c], cur[c]);
    float a1[NC];
    run_quarter(1, a1);
    run_quarter(3, cur);
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (EXACT_N || c < n) {
            s[c] = __fadd_rn(a02[c], __fadd_rn(a1[c], cur[c]));
#pragma unroll
            for (int o = 4; o > 0; o >>= 1) s[c] += __shfl_xor_sync(iq_subwave_mask(8), s[c], o, 8);
        }
    }
}

// native_down_multi_kernel's generic path with four rows a warp (32 a block, or 16 for small cap_groups) through
// row_dot_sub8, for a down row of kDownSub8Calls calls: the same bits.  STAGE_HQ stages n <= NC entries of hb == 36
// q8_1 blocks (1296 B/entry, <= 10.4 KB) into LDS so all rows in the block reuse hq without re-reading L1/L2.
constexpr int kDownSub8Calls = 72;
constexpr int kDownSub8Rows = 32;
template<int TD, bool DEP = false, bool SKIP_HOT = false, int NC = kGrpNc<TD>, int ROWS = kDownSub8Rows,
         bool STAGE_HQ = false>
#if defined(__HIP_PLATFORM_AMD__)
__global__ void __launch_bounds__(ROWS * 8, (STAGE_HQ && ROWS == 32) ? 4 : ((STAGE_HQ && ROWS == 16) ? 8 : 1))
#else
__global__ void __launch_bounds__(ROWS * 8)
#endif
native_down_sub8_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                                    const int32_t* __restrict__ grp_start,
                                                                    const int32_t* __restrict__ n_groups,
                                                                    const int32_t* __restrict__ ent_dst,
                                                                    const block_q8_1* __restrict__ hq,
                                                                    NativeExpertLayout L, float* __restrict__ out) {
    const int ng = *n_groups;
    if (blockIdx.y >= ng) return;
    if constexpr (DEP) {
        const int r0 = blockIdx.x * ROWS, nr = min(ROWS, (int) L.n_embd - r0);
#if !defined(__HIP_PLATFORM_AMD__)
        const uint8_t* p = (const uint8_t*) grp_ptr[blockIdx.y] + L.down_off + (size_t) r0 * L.d_row;
        for (int o = threadIdx.x * 128; o < nr * (int) L.d_row; o += (ROWS * 8) * 128)
            asm volatile("prefetch.global.L2 [%0];" ::"l"(p + o));
#else
        (void) r0;
        (void) nr;
#endif
        pdl_wait();
        pdl_launch_dependents();
    }
    __shared__ __align__(16) uint32_t s_hq_buf[STAGE_HQ ? (NC * 36 * 9) : 1];
    const int r = blockIdx.x * ROWS + (threadIdx.x >> 3), t = threadIdx.x & 7;
    const bool valid_r = (r < L.n_embd);
    if constexpr (!STAGE_HQ) {
        if (!valid_r) return;   // whole 8-lane groups leave together: the shuffles stay within the group
    }
    const int K = (int) (L.n_ff / Fmt<TD>::qk) * Fmt<TD>::ipb, hb = (int) (L.n_ff / 32);
    constexpr int kSub8Kc = TD == 40 ? kDownSub8Calls : (TD == 8 || TD == 46) ? 144 : 0;   // n_ff 1152 (NVFP4, Q8_0): the unrolled row
    const size_t w_off = L.down_off + (size_t) (valid_r ? r : 0) * L.d_row;
    constexpr int kNc = NC;
    constexpr int kThreads = ROWS * 8;
    constexpr int kConstStride = STAGE_HQ ? 36 : 0;
    const block_q8_1* x_src = STAGE_HQ ? reinterpret_cast<const block_q8_1*>(s_hq_buf) : hq;
    for (int g = blockIdx.y; g < ng; g += gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        if constexpr (SKIP_HOT) {
            if (e1 - e0 >= 5) continue;
        }
        const uint8_t* wr = as_global_u8(grp_ptr[g], w_off);
        [[maybe_unused]] const float sc = expert_out_scale<TD>(grp_ptr[g], L, 2);
        for (int e = e0; e < e1; e += kNc) {
            const int n = min(kNc, e1 - e);
            if constexpr (STAGE_HQ) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(hq + (size_t) e * 36);
                lds_barrier();
                if ((((uintptr_t) src) & 15u) == 0u) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(src);
                    uint4* dst4 = reinterpret_cast<uint4*>(s_hq_buf);
                    const int n4 = n * 81;   // 36 * 9 / 4 == 81 uint4 per entry
                    for (int i = threadIdx.x; i < n4; i += kThreads) dst4[i] = src4[i];
                } else {
                    const int words = n * 324;
                    for (int i = threadIdx.x; i < words; i += kThreads) s_hq_buf[i] = src[i];
                }
                lds_barrier();
                if (!valid_r) continue;
            }
            const int base_e = STAGE_HQ ? 0 : e;
            if constexpr (kNc == 1) {
                const int off1[1] = { base_e * hb };
                float s1[1];
                row_dot_sub8<TD, 1, true, kSub8Kc, kConstStride>(wr, x_src, off1, 1, K, t, s1);
                tail_scale<TD>(s1, sc);
                if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
            } else if constexpr (STAGE_HQ) {
                const int dummy_off[kNc] = {};
                float s[kNc];
                row_dot_sub8<TD, kNc, false, kSub8Kc, kConstStride>(wr, x_src, dummy_off, n, K, t, s);
                tail_scale<TD>(s, sc);
#pragma unroll
                for (int c = 0; c < kNc; ++c)
                    if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
            } else if (n == 1) {
                const int off1[1] = { base_e * hb };
                float s1[1];
                row_dot_sub8<TD, 1, true, kSub8Kc, 0>(wr, x_src, off1, 1, K, t, s1);
                tail_scale<TD>(s1, sc);
                if (t == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = s1[0];
            } else if (n == 2) {
                const int off2[2] = { base_e * hb, (base_e + 1) * hb };
                float s2[2];
                row_dot_sub8<TD, 2, true, kSub8Kc, 0>(wr, x_src, off2, 2, K, t, s2);
                tail_scale<TD>(s2, sc);
                if (t < 2) out[(size_t) ent_dst[e + t] * L.n_embd + r] = t == 0 ? s2[0] : s2[1];
            } else {
                int off[kNc];
#pragma unroll
                for (int c = 0; c < kNc; ++c) off[c] = (base_e + min(c, n - 1)) * hb;
                float s[kNc];
                row_dot_sub8<TD, kNc, false, kSub8Kc, 0>(wr, x_src, off, n, K, t, s);
                tail_scale<TD>(s, sc);
#pragma unroll
                for (int c = 0; c < kNc; ++c)
                    if (c < n && t == c) out[(size_t) ent_dst[e + c] * L.n_embd + r] = s[c];
            }
        }
    }
}

}  // namespace
}  // namespace basalt::kernels
