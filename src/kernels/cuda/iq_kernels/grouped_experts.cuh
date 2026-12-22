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
__global__ void __launch_bounds__(256, 4) native_gu_multi_kernel(const unsigned long long* __restrict__ grp_ptr,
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

// IQ3 expert projections use the GFX900 Wave64 DP4A kernels above.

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
        (void) nr;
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
#pragma clang loop unroll(disable)
            for (int k = t + 8 * i; k < KC; k += 32) call(k);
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
__global__ void __launch_bounds__(ROWS * 8, (STAGE_HQ && ROWS == 32) ? 4 : ((STAGE_HQ && ROWS == 16) ? 8 : 1))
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
        (void) r0;
        (void) nr;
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
