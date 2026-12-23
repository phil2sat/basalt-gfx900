#pragma once
#include "basalt/kernels/hip_ops.hpp"
// Internal decode-MoE fragment. Include through dec_moe.cuh to preserve dependencies and ordering.
namespace basalt::kernels {
namespace {
// ---------------------------------------------------------------- DEC_GLUE & 1: the route inside gate/up
// dm_route_kernel's mode 2 kinds (with the peer's cap) for the ring's entries r_ids (shared memory) from the
// residency rows res0 / res1 (dm_tier_rows), the counts into r_cnt (zeroed: CPU, peer, VRAM, then each further
// peer's), then the ring's header and every entry's kind (mapped, the further peers' rings, and the plan's with
// a.kinds).  Ends without a barrier after the header's stores.
__device__ void dm_ring_head(const DmRouteArgs& a, const int32_t* res0, const int32_t* res1, int tid,
                             const int32_t* r_ids, int32_t* r_kind, int32_t* r_pf, int32_t* r_cnt) {
    const int n = a.n_tok * a.k;
    if (tid < n) {
        const int32_t e = r_ids[tid];
        bool ok = e >= 0 && e < a.n_expert;
        for (int j = tid - tid % a.k; ok && j < tid; ++j) ok = r_ids[j] != e;
        r_kind[tid] = ok ? dm_tier_rows(a, res0, res1, e) : -1;
    }
    __syncthreads();
    if (a.peer_cap > 0) {   // dm_route_kernel's cap: the peer's groups past peer_cap go to the CPU pool
        int first = tid;
        const bool pe = tid < n && r_kind[tid] == 2;
        if (pe)
            for (int j = 0; j < tid; ++j)
                if (r_ids[j] == r_ids[tid] && r_kind[j] == 2) { first = j; break; }
        if (tid < kDmCap) r_pf[tid] = pe && first == tid;
        __syncthreads();
        int rank = 0;
        if (pe)
            for (int j = 0; j < first; ++j) rank += r_pf[j];
        __syncthreads();
        if (pe && rank >= a.peer_cap) r_kind[tid] = -1;
        __syncthreads();
    }
    dm_stage_split(a, r_ids, r_kind, n, tid, r_pf);
    if (tid < n) {
        if (r_kind[tid] < 0) atomicAdd(&r_cnt[0], 1);
        else if (r_kind[tid] == 2) atomicAdd(&r_cnt[1], 1);
        else if (r_kind[tid] >= 3) atomicAdd(&r_cnt[r_kind[tid]], 1);   // further peer q at 3 + q
        else atomicAdd(&r_cnt[2], 1);
    }
    __syncthreads();
    int npeers = r_cnt[1];   // every peer's entries
    for (int q = 0; q < a.n_x; ++q) npeers += r_cnt[3 + q];
    dm_xring_headers(a, r_ids, r_kind, n, tid, r_cnt + 3, r_cnt[2], r_cnt[0]);
    if (tid < n) {
        a.ring_m->ids[tid] = r_ids[tid];
        a.ring_m->kind[tid] = r_kind[tid];
        if (a.kinds) a.plan->kind[tid] = r_kind[tid];
    }
    if (tid == 0) {
        DmRing* r = a.ring_m;
        r->n_tok = a.n_tok;
        r->layer = a.layer;
        r->n_vram = r_cnt[2];
        r->n_peer = r_cnt[1];
        r->n_cpu = r_cnt[0];
        if (a.kinds) {
            a.plan->counts[2] = npeers;
            a.plan->counts[3] = r_cnt[0];
        }
    }
}

// DEC_GLUE & 2: dm_route_kernel's mode 2 (with kinds) in one block, the mapped q8_1 rows copied from `xq` (the
// same q8_1_store bits); called after the block's pdl_wait
__device__ void dm_glue_ring(const DmRouteArgs& a, const void* xq, int tid) {
    __shared__ int32_t r_ids[kDmCap], r_kind[kDmCap], r_pf[kDmCap], r_cnt[3 + kDmMaxX];
    const int n = a.n_tok * a.k;
    if (tid < 3 + kDmMaxX) r_cnt[tid] = 0;
    const int n16 = a.n_tok * (a.n_embd / 32) * 36 / 16;
    if (tid < n) r_ids[tid] = load_cg(a.ids + tid);
    __syncthreads();
    dm_ring_head(a, a.res0, a.res1, tid, r_ids, r_kind, r_pf, r_cnt);
    int npeers = r_cnt[1];
    for (int q = 0; q < a.n_x; ++q) npeers += r_cnt[3 + q];
    if (npeers > 0 || a.rows) {   // the q8_1 rows, 16 bytes at a time (a row is n_embd / 32 blocks of 36 bytes)
        for (int i = tid; i < n16; i += blockDim.x) ((uint4*) a.xq_m)[i] = load_cg((const uint4*) xq + i);
    }
    if (r_cnt[0] > 0) {
        const int n4 = a.n_tok * a.n_embd / 4;
        for (int i = tid; i < n4; i += blockDim.x) ((float4*) a.x_m)[i] = load_cg((const float4*) a.x + i);
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        if (a.stats != nullptr) a.stats[0] = dm_clock();
        __threadfence_system();
        *(volatile uint32_t*) a.peer_seq_m = a.ring | (uint32_t) a.n_tok << 16 | (r_cnt[1] > 0 ? 1u << 28 : 0u) |
                                             (a.rows ? 1u << 29 : 0u);
        dm_xring_doorbells(a, r_cnt + 3);
        *(volatile uint32_t*) a.host_seq_m = a.ring;
        __threadfence_system();
    }
}

__device__ __forceinline__ unsigned dm_ld_acquire(const unsigned* p) {
    return __scoped_atomic_load_n(p, __ATOMIC_ACQUIRE, __MEMORY_SCOPE_DEVICE);
}

// the layer's landed word, read at the kernel's start (`have`) and spun on only while it is short of `need`
__device__ __forceinline__ void dm_landed_read(const DmGlueArgs& a, unsigned& need, unsigned& have) {
    if (a.landed == nullptr) return;
    need = load_cg(a.landed_need);
    have = dm_ld_acquire(a.landed);
}
// (the mapped stop word is read once in a while: every block polling it would crowd the link the copies come over)
__device__ __forceinline__ void dm_landed_wait(const DmGlueArgs& a, unsigned need, unsigned have) {
    if (a.landed == nullptr || have >= need) return;
    for (unsigned i = 1; dm_ld_acquire(a.landed) < need; ++i) {
        if ((i & 1023u) == 0u && a.landed_stop != nullptr && *(const volatile unsigned*) a.landed_stop == 0xffffffffu) break;
        sleep_short(128);
    }
}

// The ring's block after a read that counts its progress (DmRouteArgs::pub_ctr), started with the read: the layer's
// residency rows into shared memory (s_res: 2 * n_expert words); once the up slices are through, every token's FFN
// input rows to mapped memory while the router runs; once the router items have written xq, its q8_1 rows while the
// top-10 runs; once the ids are out, the kinds and the header, then one fence and every doorbell.  It reads nothing the
// read writes before those counts, so it needs no pdl_wait; with `reset` it zeroes them for the layer's next window.
__device__ void dm_glue_ring_pub(const DmRouteArgs& a, const void* xq, int tid, int32_t* s_res, bool reset) {
    __shared__ int32_t r_ids[kDmCap], r_kind[kDmCap], r_pf[kDmCap], r_cnt[3 + kDmMaxX];
    const int n = a.n_tok * a.k;
    int32_t* const res0 = s_res;
    int32_t* const res1 = a.res1 != nullptr ? s_res + a.n_expert : nullptr;
    for (int i = tid; i < a.n_expert; i += blockDim.x) {
        res0[i] = a.res0[i];
        if (res1 != nullptr) res1[i] = a.res1[i];
    }
    if (tid < 3 + kDmMaxX) r_cnt[tid] = 0;
    if (tid == 0)
        while (dm_ld_acquire(a.pub_ctr + 2) == 0u) sleep_short(32);
    __syncthreads();
    const int n4 = a.n_tok * (a.n_embd / 4);   // the FFN input rows the CPU pool reads, 16 bytes at a time
    for (int i = tid; i < n4; i += blockDim.x) ((float4*) a.x_m)[i] = load_cg((const float4*) a.x + i);
    if (tid == 0)
        while (dm_ld_acquire(a.pub_ctr) < a.pub_target) sleep_short(32);
    __syncthreads();
    const int n16 = a.n_tok * (a.n_embd / 32) * 36 / 16;   // the q8_1 rows, 16 bytes at a time
    for (int i = tid; i < n16; i += blockDim.x) ((uint4*) a.xq_m)[i] = load_cg((const uint4*) xq + i);
    if (tid == 0) {
        while (dm_ld_acquire(a.pub_ctr + 1) == 0u) sleep_short(32);
        if (reset) {
            a.pub_ctr[0] = 0u;
            a.pub_ctr[1] = 0u;
            a.pub_ctr[2] = 0u;
        }
    }
    __syncthreads();
    if (tid < n) r_ids[tid] = load_cg(a.ids + tid);
    __syncthreads();
    dm_ring_head(a, res0, res1, tid, r_ids, r_kind, r_pf, r_cnt);
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        if (a.stats != nullptr) a.stats[0] = dm_clock();
        *(volatile uint32_t*) a.peer_seq_m = a.ring | (uint32_t) a.n_tok << 16 | (r_cnt[1] > 0 ? 1u << 28 : 0u) |
                                             (a.rows ? 1u << 29 : 0u);
        dm_xring_doorbells(a, r_cnt + 3);
        *(volatile uint32_t*) a.host_seq_m = a.ring;
        __threadfence_system();
    }
}

}  // namespace
}  // namespace basalt::kernels
