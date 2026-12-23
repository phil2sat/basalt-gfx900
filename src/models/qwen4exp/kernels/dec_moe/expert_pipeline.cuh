#pragma once

#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/hip_ops.hpp"
// Internal decode-MoE fragment. Include through dec_moe.cuh to preserve dependencies and ordering.
namespace basalt::kernels {
namespace {
constexpr int kDmMaxEnt = kVerifyMaxT;   // entries of one group: at most one per token
constexpr int kDmSpan = 64;               // down rows per work item

struct DmShared {
    alignas(16) uint32_t grid[2048];                       // the format's codebook grid (stage_iq_grid)
    alignas(16) block_q8_1 hq[kDmMaxEnt * 20];             // one group's SwiGLU rows (n_ff <= 640: 20 q8_1 blocks)
    alignas(16) float out[kDmMaxEnt * kDmSpan];            // one item's rows per entry
    int32_t ids[kDmCap], kind[kDmCap], first[kDmCap], cnt[kDmCap], gstart[kDmCap], gidx[kDmCap], pos[kDmCap];
    int32_t start[kDmCap + 1], tok[kDmCap], dst[kDmCap];
    unsigned long long gptr[kDmCap];
    int32_t ng, ne;
    int32_t stop;                                          // this block left its ring (the window aborted)
};

// The peer's waits inside a window: the abort word (device), the record (mapped), the host's doorbell (its release:
// UINT32_MAX) and what a record names.
struct DmWatch {
    unsigned int* abort = nullptr;
    uint32_t* diag_m = nullptr;
    const volatile uint32_t* seq_m = nullptr;
    uint32_t* done_m = nullptr;
    uint32_t* mdone_m = nullptr;                           // the mixer's done word, or null
    uint32_t ring = 0;
    int layer = 0, n_tok = 0, n = 0;
    const int32_t* hdr_ids = nullptr;                      // the device copy of the ring's ids (the record's checksum)
};

__device__ __forceinline__ unsigned long long dm_now() {
    return dm_clock();
}

// The first block to give up raises the abort word and writes the record: reason (1 a wait past kDmWaitLimitNs,
// 2 a group of more entries than tokens, 3 released by the host), ring, layer, tokens, block, phase (1 a down wait,
// 2 a grid barrier), group, count / wanted, the block's groups / entries, the group's entries, a checksum of the ids
// the block grouped and of the device header.  Thread 0 of a block calls it.
__device__ void dm_abort(const DmWatch& w, const DmShared* sm, uint32_t reason, uint32_t phase, int g, uint32_t have,
                         uint32_t want) {
    if (atomicCAS(w.abort, 0u, 1u) != 0u) return;
    __threadfence_system();
    *(volatile uint32_t*) w.done_m = 0xffffffffu;   // ROCM0's waits on this window pass
    if (w.mdone_m != nullptr) *(volatile uint32_t*) w.mdone_m = 0xffffffffu;
    __threadfence_system();
    if (w.diag_m == nullptr) return;
    uint32_t h0 = 0, h1 = 0;
    for (int i = 0; sm != nullptr && i < w.n; ++i) {
        h0 = h0 * 16777619u ^ (uint32_t) sm->ids[i] ^ (uint32_t) sm->kind[i] << 20;
        h1 = h1 * 16777619u ^ (uint32_t) load_cg(w.hdr_ids + i) ^ (uint32_t) load_cg(w.hdr_ids + kDmCap + i) << 20;
    }
    volatile uint32_t* d = w.diag_m;
    d[1] = w.ring; d[2] = (uint32_t) w.layer; d[3] = (uint32_t) w.n_tok; d[4] = blockIdx.x; d[5] = phase;
    d[6] = (uint32_t) g; d[7] = have; d[8] = want;
    d[9] = sm != nullptr ? (uint32_t) sm->ng : 0u; d[10] = sm != nullptr ? (uint32_t) sm->ne : 0u;
    d[11] = sm != nullptr && g >= 0 && g < sm->ng ? (uint32_t) (sm->start[g + 1] - sm->start[g]) : 0u;
    d[12] = h0; d[13] = h1;
    __threadfence_system();
    d[0] = reason;
    __threadfence_system();
}

// Thread 0's spin until *word >= want (acquire): false when the window was aborted or released meanwhile (the
// release and a wait past kDmWaitLimitNs, when `limit`, abort it with a record).  Only block 0 reads the host's word:
// many blocks reading host memory queue on the bus ahead of the doorbell and the ring's rows; the others follow the
// abort word.
__device__ __forceinline__ bool dm_wait_ge(const DmWatch& w, const DmShared* sm, const unsigned int* word,
                                           unsigned int want, uint32_t phase, int g, bool limit) {
    unsigned int v, spins = 0;
    unsigned long long t0 = 0;
    while ((v = *(const volatile unsigned int*) word) < want) {
        sleep_short(20);
        if ((++spins & 255u) != 0u) continue;
        if (*(volatile unsigned int*) w.abort != 0u) return false;
        if (blockIdx.x == 0 && *w.seq_m == 0xffffffffu) { dm_abort(w, sm, 3u, phase, g, v, want); return false; }
        if (!limit) continue;
        const unsigned long long t = dm_now();
        if (t0 == 0) t0 = t;
        else if (t - t0 > kDmWaitLimitNs) { dm_abort(w, sm, 1u, phase, g, v, want); return false; }
    }
    __threadfence();
    return true;
}

// The grouped experts of sm's lists (ng groups: blob gptr[g], entries [start[g], start[g+1]) reading q8_1 row tok[e]
// and writing row dst[e] of `out`): block b of nb takes gate/up items (group, 8 rows) b, b + nb, ..., each one
// counted in done[g] when finished, then down items (group, kDmSpan rows) the same way, a group's first down item
// on a block waiting until done[g] holds all of its gate/up items.  A block never waits during its gate/up items, so
// with a co-resident grid every wait ends.  The rows are native_expert_grouped's, bit for bit.
template<int TG, int TD, bool Q2 = false, int TU = TG>
__device__ void dm_experts(DmShared& sm, const block_q8_1* __restrict__ xq, const NativeExpertLayout& L, float* gate,
                           float* up, float* out, unsigned int* done, int b, int nb, bool gu2 = false,
                           const DmWatch* watch = nullptr) {
    const int tid = threadIdx.x;
    if (tid == 0) sm.stop = 0;
    constexpr bool SG = kStageIqGrid<TG>;
    // gu2: gate/up items of GU2_ROWS rows, two a warp (native_gu2_kernel's rows, the same bits); Q2: Q2_0's too
    constexpr bool K2 = Q2 ? kGu2Q2<TG> : kGu2<TG>;
    const bool g2 = K2 && gu2 && gu2_usable(L);
    const uint32_t* s_grid;
    if constexpr (K2) s_grid = g2 ? gu2::stage_grid<TG>(sm.grid, tid) : stage_iq_grid<TG, SG>(sm.grid, tid, kDmThreads);
    else s_grid = stage_iq_grid<TG, SG>(sm.grid, tid, kDmThreads);
    const int warp = tid >> 5, lane = tid & 31;
    const int ng = sm.ng;
    const int ir = g2 ? GU2_ROWS : DM_GU_ROWS;
    const int nrb = (int) ((2 * L.n_ff + ir - 1) / ir);
    for (int it = b; it < ng * nrb; it += nb) {
        const int g = it / nrb, rb = it - g * nrb;
        if constexpr (K2) {
            const int row = rb * GU2_ROWS + 2 * warp;
            if (g2) {
                if (row < 2 * L.n_ff)
                    gu2::pair_gu<TG, TU>((const uint8_t*) sm.gptr[g], row, sm.start[g], sm.start[g + 1], sm.tok, xq, L,
                                         gate, up, s_grid, lane);
            } else {
                dm_gu_item<TG, SG, TU>((const uint8_t*) sm.gptr[g], sm.start[g], sm.start[g + 1], sm.tok, xq, L, rb,
                                       gate, up, s_grid, warp, lane);
            }
        } else {
            dm_gu_item<TG, SG, TU>((const uint8_t*) sm.gptr[g], sm.start[g], sm.start[g + 1], sm.tok, xq, L, rb, gate,
                                   up, s_grid, warp, lane);
        }
        __threadfence();
        __syncthreads();
        if (tid == 0) atomicAdd(done + g, 1u);
    }
    constexpr int R = dm_down_rows<TD>(), SUB = kDmSpan / R;
    const int nsp = (int) ((L.n_embd + kDmSpan - 1) / kDmSpan);
    int g_staged = -1;
    for (int it = b; it < ng * nsp; it += nb) {
        const int g = it / nsp, sp = it - g * nsp;
        const int e0 = sm.start[g], e1 = sm.start[g + 1];
        __syncthreads();                         // the previous item's reads of hq and out are done
        if (g != g_staged) {
            if (tid == 0) {
                if (watch == nullptr) {
                    while (*(volatile unsigned int*) (done + g) < (unsigned int) nrb) sleep_short(20);
                    __threadfence();
                } else if (!dm_wait_ge(*watch, &sm, done + g, (unsigned int) nrb, 1u, g, true)) {
                    sm.stop = 1;   // the window is aborted: its rows are not needed
                }
            }
            __syncthreads();
            if (sm.stop) return;
            dm_swiglu_q8(gate, up, e0, e1, (int) L.n_ff, sm.hq, tid);
            g_staged = g;
            __syncthreads();
        }
        for (int sb = 0; sb < SUB; ++sb)
            dm_down_item<TD>((const uint8_t*) sm.gptr[g] + L.down_off + (size_t) ((sp * SUB + sb) * R) * L.d_row, e0, e1,
                             sm.hq, L, sp * SUB + sb, sm.out + sb * R, tid, kDmSpan, sm.gptr[g]);
        __syncthreads();
        constexpr int q = kDmSpan / 4;           // kDmSpan floats per entry, 16 bytes per thread
        const int nq = (e1 - e0) * q;
        for (int i = tid; i < nq; i += kDmThreads) {
            const int e = i / q, c = i - e * q;
            const int r0 = sp * kDmSpan + c * 4;
            if (r0 < L.n_embd)
                *(float4*) (out + (size_t) sm.dst[e0 + e] * L.n_embd + r0) = *(const float4*) &sm.out[e * kDmSpan + c * 4];
        }
    }
}

#define DM_GU_FMTS(X) X(16) X(17) X(18) X(21) X(22) X(23) X(29) X(42) X(40) X(12) X(13) X(14) X(8)
#define DM_D_FMTS(X) X(20) X(42) X(40) X(7) X(6) X(8)
#define DM_PAIRS(X) \
    X(16, 20) X(17, 20) X(18, 20) X(21, 20) X(22, 20) X(23, 20) X(29, 20) X(42, 20) \
    X(16, 42) X(17, 42) X(18, 42) X(21, 42) X(22, 42) X(23, 42) X(29, 42) X(42, 42) \
    X(16, 6) X(17, 6) X(18, 6) X(21, 6) X(22, 6) X(23, 6) X(29, 6) X(42, 6) \
    X(22, 7) X(18, 7) X(21, 7) \
    X(40, 40) X(12, 7) X(12, 8) X(13, 8) X(14, 8) X(8, 8) X(21, 8) X(23, 8)   // IQ3_S / IQ4_XS gate/up, Q8_0 down
// the mixed gate/up layers (GU_MIX) as (gate, up, down)
#define DM_MIX(X) X(22, 16, 42)

template<bool Q2 = false>
__device__ void dm_experts_any(DmShared& sm, const block_q8_1* xq, const NativeExpertLayout& L, float* gate, float* up,
                               float* out, unsigned int* done, int b, int nb, bool gu2 = false,
                               const DmWatch* watch = nullptr) {
    if (L.up_type != L.gu_type) {
        switch ((L.gu_type * 100 + L.up_type) * 100 + L.d_type) {
#define DM_MIX_CASE(TG, TU, TD) \
            case (TG * 100 + TU) * 100 + TD: dm_experts<TG, TD, Q2, TU>(sm, xq, L, gate, up, out, done, b, nb, gu2, watch); break;
            DM_MIX(DM_MIX_CASE)
#undef DM_MIX_CASE
            default: break;
        }
        return;
    }
    switch (L.gu_type * 100 + L.d_type) {
#define DM_CASE(TG, TD) \
        case TG * 100 + TD: dm_experts<TG, TD, Q2>(sm, xq, L, gate, up, out, done, b, nb, gu2, watch); break;
        DM_PAIRS(DM_CASE)
#undef DM_CASE
        default: break;
    }
}

// The last block of a launch (or of a peer ring) to arrive: zero the group counters for the next one.
__device__ __forceinline__ bool dm_arrive(unsigned int* arrive, unsigned int target, unsigned int* done, int ng) {
    __syncthreads();
    bool last = false;
    if (threadIdx.x == 0) {
        __threadfence();
        last = atomicAdd(arrive, 1u) + 1u == target;
        if (last) {
            for (int g = 0; g < ng; ++g) done[g] = 0u;
            __threadfence();
        }
    }
    return last;
}

// The peer's grid barrier (the k-th waits for k * nb arrivals on `bar`): false when the window was aborted or released
// meanwhile (block 0 watches the host's word, as in dm_wait_ge).  A block that gets false leaves the kernel; the
// others follow at their next wait.
__device__ __forceinline__ bool dm_grid_sync(const DmWatch& w, unsigned int* bar, unsigned int target, int32_t* s_ok) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(bar, 1u);
        bool ok = true;
        unsigned int v, spins = 0;
        while (true) {
            v = dm_ld_acquire(bar);
            if (v >= target) break;
            spin_pause();
            if ((++spins & 255u) != 0u) continue;
            if (*(volatile unsigned int*) w.abort != 0u) { ok = false; break; }
            if (blockIdx.x == 0 && *w.seq_m == 0xffffffffu) {
                dm_abort(w, nullptr, 3u, 2u, -1, v, target);
                ok = false;
                break;
            }
        }
        *s_ok = ok;
    }
    __syncthreads();
    return *s_ok != 0;
}

// The peer's warm-up words (DmPeerArgs::arrive, zeroed per launch): the ring whose doorbell block 0 has seen, the
// predictor's arrivals, the ring whose expert list is ready, its length, a sink for the touch loads.
constexpr int kDmWarmGo = 3, kDmWarmArr = 4, kDmWarmRing = 5, kDmWarmN = 6, kDmWarmSink = 7;
constexpr int kDmWarmTok = 5;   // tokens of a ring the predictor reads

__device__ __forceinline__ unsigned int dm_ld(const unsigned int* p) { return *(const volatile unsigned int*) p; }

// Between ring `next - 1` (rows xq of n_tok tokens, layer `layer`) and ring `next` (layer + 1), on blocks 1..nb-1
// while block 0 waits for the next doorbell, once every block has left the ring: the router of layer + 1 on these
// rows (int8 rows, a prediction only), every token's top k, the predicted experts the peer holds rank by rank (logits,
// list: the scratch past the counters), then one plain-load pass over those blobs so the next ring's expert reads find
// them in the L2.  Each part is skipped or cut short once the doorbell is in (kDmWarmGo).  Writes nothing the rings
// read.  Not inlined: the rings' expert loop keeps its own register allocation.  `a` is taken by value: a reference to
// the kernel parameter makes ptxas build a local copy that the non-inlined callee reads through an unset base.
__device__ __noinline__ void dm_warm(DmPeerArgs a, DmShared& sm, const block_q8_1* xq, int n_tok, int layer,
                                     uint32_t next, float* logits, unsigned long long* list, unsigned int ring_arrivals) {
    __shared__ int32_t s_last, s_go;   // block-uniform decisions (go moves while the block reads it)
    __shared__ unsigned int s_n;
    unsigned int* go = a.arrive + kDmWarmGo;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    constexpr int WB = kDmThreads / 32;
    const int nw = (int) (gridDim.x - 1) * WB, gw = (int) (blockIdx.x - 1) * WB + warp;
    const int ne = a.n_expert, nblk = a.n_embd / 32, l1 = layer + 1;
    const bool on = n_tok > 0 && ne <= kDmPredExperts && a.k <= 32 && n_tok * a.k <= kDmCap;
    if (tid == 0) {
        if (on && ring_arrivals != 0u)   // the router pass waits until every block has left the ring
            while (dm_ld(a.arrive) < ring_arrivals && dm_ld(go) < next && dm_ld(a.arrive + 2) == 0u) sleep_short(100);
        s_go = dm_ld(go) >= next;
    }
    __syncthreads();
    // the predictor reads at most kDmWarmTok tokens' rows, staged in the block's shared memory (int8 values and the
    // block scales) over the rings' grid, SwiGLU and output buffers
    constexpr int kSx = (int) (sizeof(sm.grid) + sizeof(sm.hq) + sizeof(sm.out));
    const int pt = min(min(n_tok, kDmWarmTok), kSx / (a.n_embd + nblk * 4));
    if (on && (int) (blockIdx.x - 1) * WB < ne && !s_go) {
        int8_t* sx = (int8_t*) sm.grid;
        float* sd = (float*) (sx + (size_t) pt * a.n_embd);
        for (int i = tid; i < pt * nblk; i += kDmThreads) {
            const int* xb = (const int*) (xq + i);   // tokens' rows back to back, nblk blocks each
            sd[i] = __half2float(__ushort_as_half((unsigned short) (load_cg(xb) & 0xffff)));
            int* d = (int*) (sx + (size_t) i * 32);
#pragma unroll
            for (int j = 0; j < 8; ++j) d[j] = load_cg(xb + 1 + j);
        }
        __syncthreads();
        const int8_t* rq = a.rq + (size_t) l1 * ne * a.n_embd;
        const float* rs = a.rs + (size_t) l1 * ne * nblk;
        const int nc = a.n_embd / 16;   // 16-value chunks a row
        for (int e = gw; e < ne; e += nw) {
            float acc[kDmWarmTok];
#pragma unroll
            for (int t = 0; t < kDmWarmTok; ++t) acc[t] = 0.0f;
            const int4* wr = (const int4*) (rq + (size_t) e * a.n_embd);
            for (int c = lane; c < nc; c += 32) {
                const int4 w = load_cs(wr + c);
                const float sw = load_cs(rs + (size_t) e * nblk + c / 2);
#pragma unroll
                for (int t = 0; t < kDmWarmTok; ++t) {
                    if (t < pt) {
                        const int4 xv = ((const int4*) (sx + (size_t) t * a.n_embd))[c];
                        int si = DP4A(w.x, xv.x, 0);
                        si = DP4A(w.y, xv.y, si); si = DP4A(w.z, xv.z, si); si = DP4A(w.w, xv.w, si);
                        acc[t] += sw * sd[t * nblk + c / 2] * (float) si;
                    }
                }
            }
#pragma unroll
            for (int t = 0; t < kDmWarmTok; ++t) {
                if (t < pt) {
                    const float v = iq_wave_sum<32>(acc[t]);
                    if (lane == 0) logits[t * kDmPredExperts + e] = v;
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        s_last = atomicAdd(a.arrive + kDmWarmArr, 1u) + 1u == (next - 1u) * (gridDim.x - 1);   // once a ring
        __threadfence();
        s_go = dm_ld(go) >= next;
    }
    __syncthreads();
    if (s_last && on && !s_go) {   // the last to arrive: the list
        int32_t* first = (int32_t*) sm.grid;   // restaged by the next ring's experts
        for (int i = tid; i < kDmPredExperts; i += kDmThreads) first[i] = INT32_MAX;
        const int k = a.k, n = pt * k;
        if (warp < pt) {
            float v[kDmPredExperts / 32];
#pragma unroll
            for (int i = 0; i < kDmPredExperts / 32; ++i) {
                const int e = lane + i * 32;
                v[i] = e < ne ? load_cg(logits + warp * kDmPredExperts + e) : -INFINITY;
            }
            for (int r = 0; r < k; ++r) {
                float best = v[0];
                int ex = lane;
#pragma unroll
                for (int i = 1; i < kDmPredExperts / 32; ++i)
                    if (v[i] > best) { best = v[i]; ex = lane + i * 32; }
#pragma unroll
                for (int m = 16; m; m >>= 1) {
                    const float ob = __shfl_xor_sync(iq_subwave_mask(32), best, m, 32);
                    const int oe = __shfl_xor_sync(iq_subwave_mask(32), ex, m, 32);
                    if (ob > best || (ob == best && oe < ex)) { best = ob; ex = oe; }
                }
#pragma unroll
                for (int i = 0; i < kDmPredExperts / 32; ++i)
                    if (ex == lane + i * 32) v[i] = -INFINITY;
                if (lane == 0) sm.ids[r * pt + warp] = ex;   // rank by rank across the tokens
            }
        }
        __syncthreads();
        if (tid < n) atomicMin(first + sm.ids[tid], tid);
        __syncthreads();
        if (tid < n) {
            const int e = sm.ids[tid];
            const unsigned long long p = first[e] == tid ? a.ptr[(size_t) l1 * ne + e] : 0ull;
            sm.gptr[tid] = p;
        }
        __syncthreads();
        if (warp == 0) {
            unsigned int base = 0;
            for (int c = 0; c < n; c += 32) {
                const int i = c + lane;
                const unsigned long long p = i < n ? sm.gptr[i] : 0ull;
                const unsigned int bal = (__ballot_sync(iq_subwave_mask(32), p != 0ull) >> (threadIdx.x & 32));
                if (p != 0ull) list[base + __popc(bal & ((1u << lane) - 1u))] = p;
                base += __popc(bal);
            }
            __syncwarp();   // the lanes' list entries before the ring word
            if (lane == 0) {
                a.arrive[kDmWarmN] = base;
                __threadfence();
                atomicMax(a.arrive + kDmWarmRing, next);
            }
        }
    }
    // the touch: wait for the list or the doorbell
    if (tid == 0) {
        unsigned int spins = 0;
        while (dm_ld(a.arrive + kDmWarmRing) < next && dm_ld(go) < next) {
            sleep_short(64);
            if ((++spins & 63u) == 0u && dm_ld(a.arrive + 2) != 0u) break;
        }
        __threadfence();
        s_n = dm_ld(go) < next && dm_ld(a.arrive + kDmWarmRing) >= next ? dm_ld(a.arrive + kDmWarmN) : 0u;
    }
    __syncthreads();
    const unsigned int nh = s_n;
    if (nh == 0u) return;
    const unsigned int per = (unsigned int) (a.lay[l1].bytes / 16);   // 16-byte units a blob
    const unsigned int total = nh * per;
    unsigned int x = 0;
    for (unsigned int u = (unsigned int) gw * 32u + (unsigned int) lane; u < total; u += (unsigned int) nw * 32u) {
        const unsigned int j = u / per;
        const uint4 q = load_cg((const uint4*) load_cg(list + j) + (u - j * per));
        x ^= q.x ^ q.w;
        if (dm_ld(go) >= next) break;
    }
    if (x == 0x9e3779b9u) a.arrive[kDmWarmSink] = x;
}

// The mixer item's projections: rows [0, rows) of w (rb bytes each) against the item's nt q8_1 rows (xs blocks
// apart), one warp a row; token t's sum to out[t * ld + r].
}  // namespace
}  // namespace basalt::kernels
