#pragma once
#include "basalt/kernels/hip_ops.hpp"
// Internal decode-MoE fragment. Include through dec_moe.cuh to preserve dependencies and ordering.
namespace basalt::kernels {
namespace {
// native_gu2_kernel's rows with the VRAM plan built in the block (dm_route_kernel's kinds and dm_group for the VRAM
// tier: an entry is ROCM0's when its id is valid, not repeated within its token and ptab holds its blob).  The blocks
// are co-resident and loop over the (row block, group) items, so each plans once.  Two blocks an SM: the row loop
// keeps its full register budget.
//
// The plan keeps one mask of tokens per expert id (shared atomics, so no pass over the other entries); each entry
// reads its rank, its group's size and whether it opens the group off that mask.  Group indices and starts come from
// warp scans and the warp totals.  Entry order, group order and places are those of dm_group_keys.
constexpr int kDmGlueExperts = 1024;   // expert ids the mask table covers
constexpr int kDmGlueTokens = 16;      // tokens a mask holds

template<int TG, int TU = TG>
__global__ void __launch_bounds__(256, 2) dm_glue_gu_kernel(DmGlueArgs a, NativeExpertLayout L,
                                                            float* __restrict__ gate, float* __restrict__ up,
                                                            block_q8_1* __restrict__ hq) {
    __shared__ int32_t s_ids[kDmCap], s_start[kDmCap + 1], s_tok[kDmCap];
    __shared__ unsigned long long s_ptr[kDmCap];
    __shared__ uint32_t s_tab[kDmGlueExperts];
    __shared__ int2 s_wtot[4];
    __shared__ int s_dup;
    __shared__ alignas(16) uint32_t s_grid_buf[gu2::Fmt2<TG>::kGridWords];
    const int tid = threadIdx.x, n = a.n_tok * a.k;
    const bool lead = blockIdx.x == 0;
    if (!lead) pdl_trigger();   // the lead block lets the SwiGLU and down launches start once the plan is out
    const int nwork = (int) gridDim.x - (a.ring_on ? 1 : 0);
    if (a.ring_on && (int) blockIdx.x == nwork) {   // the ring's block
        if (a.ring.pub_ctr != nullptr) {
            dm_glue_ring_pub(a.ring, a.xq, tid, (int32_t*) s_tab, true);
            return;
        }
        if (tid < 32 && tid * 32 < a.n_expert) {   // the layer's residency rows into L2
            dm_prefetch_l2(a.ring.res0 + tid * 32);
            if (a.ring.res1 != nullptr) dm_prefetch_l2(a.ring.res1 + tid * 32);
        }
        pdl_wait();
        dm_glue_ring(a.ring, a.xq, tid);
        return;
    }
    unsigned lw_need = 0u, lw_have = 0u;
    if (tid == 0) dm_landed_read(a, lw_need, lw_have);
    for (int i = tid; i < a.n_expert; i += 256) s_tab[i] = 0u;
    if (tid == 0) s_dup = 0;
    const uint32_t* s_grid = gu2::stage_grid<TG>(s_grid_buf, tid);
    if (tid == 0 && (int) blockIdx.x * 16 < a.n_expert)   // the layer's table into L2
        dm_prefetch_l2(a.ptab + blockIdx.x * 16);
    const int tok = tid / a.k, warp = tid >> 5, lane = tid & 31;
    __syncthreads();   // the masks are zero before any entry marks one
    pdl_wait();
    if (tid == 0) dm_landed_wait(a, lw_need, lw_have);   // before the plan: no launch after this one reads a blob early
    // the table entry is read at once; the marking and the barrier hide its latency
    const int32_t e0 = tid < n ? load_cg(a.ids + tid) : -1;
    const bool inr = e0 >= 0 && e0 < a.n_expert;
    const unsigned long long praw = inr ? a.ptab[e0] : 0ull;
    if (tid < n) s_ids[tid] = e0;
    if (inr && (atomicOr(&s_tab[e0], 1u << tok) >> tok & 1u) != 0u) s_dup = 1;   // a repeat within a token
    __syncthreads();
    // an entry counts once per token and only when ptab holds its blob (a function of the id: a mask never mixes)
    bool dup = false;
    if (s_dup != 0)
        for (int j = inr ? tok * a.k : tid; j < tid; ++j) dup |= s_ids[j] == e0;
    const bool valid = inr && praw != 0ull && !dup;
    const uint32_t bits = inr ? s_tab[e0] : 0u;
    const uint32_t low = bits & ((1u << tok) - 1u);   // the earlier tokens that route to the expert
    const bool is_first = valid && low == 0u;
    const int gcnt = is_first ? __popc(bits) : 0;
    int cinc = gcnt;
    unsigned fb = 0u;
    if (warp < 4) {   // entries are at most kDmCap
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int v = __shfl_up_sync(iq_subwave_mask(32), cinc, d, 32);
            if (lane >= d) cinc += v;
        }
        fb = (__ballot_sync(iq_subwave_mask(32), is_first) >> (threadIdx.x & 32));
        if (lane == 31) s_wtot[warp] = make_int2(__popc(fb), cinc);
    }
    __syncthreads();
    int g0 = 0, e_off = 0, ng = 0, ne = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const int2 t = s_wtot[w];
        if (w < warp) { g0 += t.x; e_off += t.y; }
        ng += t.x;
        ne += t.y;
    }
    if (is_first) {
        const int gi = g0 + __popc(fb & ((1u << lane) - 1u)), gs = e_off + cinc - gcnt;
        s_ptr[gi] = praw;
        s_start[gi] = gs;
        int r = 0;
        for (uint32_t m = bits; m != 0u; m &= m - 1u) s_tok[gs + r++] = __ffs(m) - 1;   // the group's tokens in order
        s_tab[e0] = bits | (uint32_t) gs << 16;   // the group's start, for the lead block's places
    }
    if (tid == 0) s_start[ng] = ne;
    __syncthreads();
    if (lead) {
        DmPlan* P = a.plan;
        if (valid) {
            const int pos = (int) (s_tab[e0] >> 16) + __popc(low);
            P->dst[pos] = tid;
            P->tok[pos] = tok;
        }
        if (tid < ng) P->ptr[tid] = s_ptr[tid];
        if (tid <= ng) P->start[tid] = s_start[tid];
        if (tid == 0) {
            P->counts[0] = ng;
            P->counts[1] = ne;
        }
        __threadfence();
        __syncthreads();
        pdl_trigger();
    }
    const int nx = (int) (2 * L.n_ff + GU2_ROWS - 1) / GU2_ROWS;
    const int items = nx * ng;   // one (row block, group) item each: every group's rows spread over all blocks
    const auto* xq = (const block_q8_1*) a.xq;
    for (int it = blockIdx.x; it < items; it += nwork) {
        const int bx = it % nx, g = it / nx;
        const int row = bx * GU2_ROWS + 2 * warp;   // rows row, row + 1: both gate or both up
        if (row < 2 * L.n_ff)
            gu2::pair_gu<TG, TU>((const uint8_t*) s_ptr[g], row, s_start[g], s_start[g + 1], s_tok, xq, L, gate, up,
                                 s_grid, lane);
    }
}

// co-resident blocks on the current device, an eighth of the SMs left to the side streams (shared expert, ring)
template<int TG, int TU = TG> int dm_glue_blocks() {
    static int b[64] = {};
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 64) { (void) hipGetLastError(); return 0; }
    if (b[dev] == 0) {
        int sms = 0, per = 0;
        if (hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
            hipOccupancyMaxActiveBlocksPerMultiprocessor(&per, reinterpret_cast<const void*>(dm_glue_gu_kernel<TG, TU>), 256, 0) != hipSuccess) {
            (void) hipGetLastError();
            return 0;
        }
        b[dev] = std::max(1, (sms - sms / 8) * per);
    }
    return b[dev];
}

// dm_glue_gu_kernel for gate/up formats without gu2 row pairs (NVFP4): the same VRAM plan built in the block, then
// native_gu_multi_kernel's block rows (dm_gu_item, the same calls in the same order) as the items.  Four blocks an SM:
// the row loop is latency-bound and needs the occupancy more than the registers.  The blocks stay resident until the
// items run out, so an eighth of the SMs is left to the side streams (the shared expert); the items are handed out by
// a counter as blocks free up, so the blocks finish together.  The ring's block is block 1, resident from the start.
// dm_glue_gu1_kernel's item counter and finished-block count (one gate/up launch at a time on a device)
__device__ unsigned int g_dm_glue1_work[2];

template<int TG>
__global__ void __launch_bounds__(256, 4) dm_glue_gu1_kernel(DmGlueArgs a, NativeExpertLayout L,
                                                             float* __restrict__ gate, float* __restrict__ up,
                                                             block_q8_1* __restrict__ hq);

}  // namespace
}  // namespace basalt::kernels
