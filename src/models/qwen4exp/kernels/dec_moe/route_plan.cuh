#pragma once
#include "basalt/kernels/hip_ops.hpp"
// Internal decode-MoE fragment. Include through dec_moe.cuh to preserve dependencies and ordering.
namespace basalt::kernels {
namespace {

// GFX900 executes physical Wave64. This decode path deliberately assigns two independent 32-lane subwaves per wave to preserve its quantized row layout; every subwave collective must use width 32 and its matching half-wave mask.
constexpr int kDmThreads = 256;

__device__ __forceinline__ unsigned long long dm_clock() { return wall_clock64(); }
template<typename T>
__device__ __forceinline__ void dm_prefetch_l2(const T* ptr) {
    (void) ptr;
}

// DM_WAIT_STATS: one layer's times (S[0] doorbell, S[1] ROCM0's work done, S[2] the peer landed, S[3] every
// tier landed, S[4] the CPU pool landed) into the counters; one thread, after every time is stored
__device__ void dm_stat_record(unsigned long long* S, const DmPlan* plan, int layer) {
    const int np = plan->counts[2], nc = plan->counts[3];
    const unsigned long long tr = S[0], tc = S[1];
    const unsigned long long tp = np > 0 ? S[2] : tr, tl = (np > 0 || nc > 0) ? S[3] : tc;
    if (nc > 0) {
        unsigned long long* c = S + kDmStatCpu + 2 * min(nc, 7);
        c[0] += 1; c[1] += S[4] > tr ? S[4] - tr : 0ull;
    }
    const unsigned long long w = tl > tc ? tl - tc : 0ull;
    unsigned long long* b = S + kDmStatBucket + 8 * min(np, 15);
    const unsigned long long wp = np > 0 && tp > tc ? tp - tc : 0ull, wc = nc > 0 && S[4] > tc ? S[4] - tc : 0ull;
    b[0] += 1; b[1] += w > 0; b[2] += w; b[3] += tp > tr ? tp - tr : 0ull; b[4] += tc > tr ? tc - tr : 0ull;
    b[5] += nc > 0; b[6] += wp; b[7] += wc;
    if (layer >= 0 && layer < kDmStatLayers) {
        unsigned long long* l = S + kDmStatLayer + kDmStatPerLayer * layer;
        l[0] += (unsigned long long) np; l[1] += 1; l[2] += w; l[3] += wc; l[4] += wp;
        l[5] += tc > tr ? tc - tr : 0ull; l[6] += np > 0 && tp > tr ? tp - tr : 0ull; l[7] += np > 0;
    }
}

// ---------------------------------------------------------------- tier plan
// Entry i (tid < n) of kind `want`: its group (distinct ids in routing order) and position.  s_* are block arrays.
// Writes start[0..ng], and per entry pos[i] (its place in the entry list) for entries of kind `want`, -1 else.
__device__ __forceinline__ void dm_group(const int32_t* s_ids, const int32_t* s_kind, int n, int want, int tid,
                                         int32_t* s_first, int32_t* s_cnt, int32_t* s_gstart, int32_t* s_gidx,
                                         int32_t* s_pos, int32_t* start, int32_t* s_ng, int32_t* s_ne) {
    int first = tid, rank = 0, cnt = 0;
    const bool mine = tid < n && s_kind[tid] == want;
    if (mine) {
        const int32_t e = s_ids[tid];
        for (int j = 0; j < n; ++j)
            if (s_ids[j] == e && s_kind[j] == want) {
                if (j < first) first = j;
                if (j < tid) ++rank;
                ++cnt;
            }
    }
    if (tid < kDmCap) {
        s_first[tid] = mine && first == tid;
        s_cnt[tid] = mine && first == tid ? cnt : 0;
    }
    __syncthreads();
    if (mine && first == tid) {
        int gi = 0, es = 0;
        for (int j = 0; j < tid; ++j) { gi += s_first[j]; es += s_cnt[j]; }
        s_gidx[tid] = gi;
        s_gstart[tid] = es;
        start[gi] = es;
    }
    __syncthreads();
    if (tid < kDmCap) s_pos[tid] = mine ? s_gstart[first] + rank : -1;
    if (tid == 0) {
        int ng = 0, ne = 0;
        for (int j = 0; j < n; ++j) { ng += s_first[j]; ne += s_cnt[j]; }
        start[ng] = ne;
        *s_ng = ng;
        *s_ne = ne;
    }
    __syncthreads();
}

// dm_group's plan from a key array (the id of a device entry, -1 else; padded to a multiple of four) read four
// entries at a time.  Leaves s_pos to the caller (no closing barrier): entry tid's place is s_gstart[first] + rank.
__device__ __forceinline__ void dm_group_keys(const int32_t* s_key, int n, int tid, int32_t* s_first, int32_t* s_cnt,
                                              int32_t* s_gstart, int32_t* s_gidx, int32_t* start, int32_t* s_ng,
                                              int32_t* s_ne, int& first_out, int& rank_out) {
    static_assert(kDmCap == 128, "the scan takes four entries a lane");
    int first = tid, rank = 0, cnt = 0;
    const int32_t e = tid < n ? s_key[tid] : -1;
    const bool mine = e >= 0;
    if (mine) {
        const int n4 = (n + 3) & ~3;
#pragma unroll 4
        for (int j = 0; j < n4; j += 4) {
            const int4 k4 = *(const int4*) (s_key + j);
            const bool m0 = k4.x == e, m1 = k4.y == e, m2 = k4.z == e, m3 = k4.w == e;
            first = m3 && j + 3 < first ? j + 3 : first;
            first = m2 && j + 2 < first ? j + 2 : first;
            first = m1 && j + 1 < first ? j + 1 : first;
            first = m0 && j < first ? j : first;
            rank += (m0 && j < tid) + (m1 && j + 1 < tid) + (m2 && j + 2 < tid) + (m3 && j + 3 < tid);
            cnt += (int) m0 + (int) m1 + (int) m2 + (int) m3;
        }
    }
    const bool is_first = mine && first == tid;
    if (tid < kDmCap) {
        s_first[tid] = is_first;
        s_cnt[tid] = is_first ? cnt : 0;
    }
    __syncthreads();
    if (tid < 32) {
        int f[4], c[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            f[q] = s_first[4 * tid + q];
            c[q] = s_cnt[4 * tid + q];
        }
        int fi = f[0] + f[1] + f[2] + f[3], ci = c[0] + c[1] + c[2] + c[3];
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int fu = __shfl_up_sync(iq_subwave_mask(32), fi, d, 32), cu = __shfl_up_sync(iq_subwave_mask(32), ci, d, 32);
            if (tid >= d) { fi += fu; ci += cu; }
        }
        const int ng = __shfl_sync(iq_subwave_mask(32), fi, 31, 32), ne = __shfl_sync(iq_subwave_mask(32), ci, 31, 32);
        int gi = fi - (f[0] + f[1] + f[2] + f[3]), es = ci - (c[0] + c[1] + c[2] + c[3]);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (f[q]) {
                s_gidx[4 * tid + q] = gi;
                s_gstart[4 * tid + q] = es;
                start[gi] = es;
            }
            gi += f[q];
            es += c[q];
        }
        if (tid == 0) {
            start[ng] = ne;
            *s_ng = ng;
            *s_ne = ne;
        }
    }
    __syncthreads();
    first_out = first;
    rank_out = rank;
}

// The staged share (a card without peers): of the layer's distinct CPU misses (an entry of kind -1 that is its expert's
// first such entry), the last stage_k[m] in routing order whose blob has a host-RAM address go to kind 1 with every
// entry of theirs (m: the layer's distinct CPU misses).  Every thread of the block calls it; q is kDmCap words of
// block scratch.  The ring's kinds and the staged copy (dm_stage_kernel) make the same split from the same ids and
// residency.
__device__ void dm_stage_split(const DmRouteArgs& a, const int32_t* s_ids, int32_t* s_kind, int n, int tid, int32_t* q) {
    if (a.stage_src == nullptr) return;
    const bool in = tid < n;
    const int32_t e = in ? s_ids[tid] : -1;
    const bool miss = in && s_kind[tid] < 0 && e >= 0 && e < a.n_expert;
    bool first = miss;
    for (int j = 0; first && j < tid; ++j)
        if (s_ids[j] == e && s_kind[j] < 0) first = false;
    if (tid < kDmCap) q[tid] = first;
    __syncthreads();
    int m = 0;
    for (int j = 0; j < n; ++j) m += q[j];
    const int k = a.stage_k[m];
    if (k <= 0) {
        __syncthreads();
        return;
    }
    bool el = first && a.stage_src[e] != 0ull;
    for (int j = 0; el && j < n; ++j)   // a group holds one entry per token
        if (j != tid && s_ids[j] == e && j / a.k == tid / a.k) el = false;
    __syncthreads();
    if (tid < kDmCap) q[tid] = el;
    __syncthreads();
    bool st = false;
    if (el) {
        int after = 0;
        for (int j = tid + 1; j < n; ++j) after += q[j];
        st = after < k;
    }
    __syncthreads();
    if (tid < kDmCap) q[tid] = st;
    __syncthreads();
    bool staged = false;
    for (int j = 0; miss && j < n; ++j)
        if (q[j] && s_ids[j] == e) staged = true;
    __syncthreads();
    if (staged) s_kind[tid] = 1;
    __syncthreads();
}

// The tier of expert e from ROCM0's and the peer's residency rows res0 / res1 (global or shared memory; res1 null: no
// peer) and the further peers' rows: ROCM0, the peer, a further peer (3 + q) or the CPU pool (-1).
__device__ __forceinline__ int dm_tier_rows(const DmRouteArgs& a, const int32_t* res0, const int32_t* res1, int32_t e) {
    if (res0[e] >= 0) return 0;
    if (res1 != nullptr && res1[e] >= 0) return 2;
    for (int q = 0; q < a.n_x; ++q)
        if (a.xres[q][e] >= 0) return 3 + q;
    return -1;
}
__device__ __forceinline__ int dm_tier(const DmRouteArgs& a, int32_t e) { return dm_tier_rows(a, a.res0, a.res1, e); }

// The further peers' ring headers: each holds its own entries as kind 2 and every other GPU's as 0.
__device__ void dm_xring_headers(const DmRouteArgs& a, const int32_t* ids, const int32_t* kind, int n, int tid,
                                 const int32_t* nx, int n_vram, int n_cpu) {
    for (int q = 0; q < a.n_x; ++q) {
        DmRing* r = a.xring_m[q];
        if (tid < n) {
            const int32_t kd = kind[tid];
            r->ids[tid] = ids[tid];
            r->kind[tid] = kd == 3 + q ? 2 : kd >= 0 ? 0 : -1;
        }
        if (tid == 0) {
            r->n_tok = a.n_tok;
            r->layer = a.layer;
            r->n_vram = n_vram;
            r->n_peer = nx[q];
            r->n_cpu = n_cpu;
        }
    }
}

__device__ void dm_xring_doorbells(const DmRouteArgs& a, const int32_t* nx) {
    for (int q = 0; q < a.n_x; ++q)
        *(volatile uint32_t*) a.xseq_m[q] = a.ring | (uint32_t) a.n_tok << 16 | (nx[q] > 0 ? 1u << 28 : 0u) |
                                            (a.rows ? 1u << 29 : 0u);
}

// both tiers' words polled together, each one's landing time kept (S[2] the peer, S[4] the CPU pool, S[3] both)
__device__ void dm_poll_tiers(const DmPlan* plan, const volatile uint32_t* peer_done, const volatile uint32_t* host_flag,
                              uint32_t ring, unsigned long long* S) {
    bool pd = plan->counts[2] == 0, cd = plan->counts[3] == 0;
    while (!pd || !cd) {
        if (!pd && *peer_done >= ring) { pd = true; S[2] = dm_clock(); }
        if (!cd && *host_flag >= ring) { cd = true; S[4] = dm_clock(); }
        if (!pd || !cd) sleep_short(32);
    }
    __threadfence_system();
    S[3] = dm_clock();
}

}  // namespace
}  // namespace basalt::kernels
