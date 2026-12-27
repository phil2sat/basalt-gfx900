#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"
#include <cstdint>

#include "basalt/kernels/route_lossy.hpp"

namespace basalt::models::museglimmer::kernels {

// Pinned HIP topk-moe contract for ONE token, n_expert experts, top k, softmax,
// no selection bias, lower normalization clamp 2^-14, and scale 1.
// Reads n_expert finite F32 logits; writes k I32 IDs and k F32 weights. Equal
// computed probabilities select the lower expert index. All spans must be
// four-byte aligned and outputs disjoint from each other and the input.
// Requires a nonnull ordered HIP stream. No allocation or synchronization.
// Built for 512 or 256 experts and 10 or 8 picks (native_router_supported); anything else throws.
bool native_router_supported(int64_t n_expert, int64_t k);
void native_router(const float* logits, int32_t* ids, float* weights, int n_expert, int k, void* stream);
/// n_tok rows at once (logits [n,n_expert], ids/weights [n,k]); each row exactly as the single call.  `norm` false: the k
/// weights are the softmax probabilities as they are, not renormalised to sum to one.
void native_router_multi(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, void* stream,
                         bool norm = true);
/// The most window entries (tokens x picks) one planned routing call takes: resident_plan's block, one thread an entry
/// (kernels/resident_plan.cuh, the same plan verify's resident_plan builds).
inline constexpr int kRoutePlanMax = 128;

/// What planned routing writes: the expert arena the picks are read from, and the plan itself (the layout
/// resident_plan.cuh's `resident_plan_block` writes and the fused expert kernels consume).
struct ResidentPlanArgs {
    const int32_t* res = nullptr;                 ///< [n_expert] expert -> slot in the arena, -1 not resident
    int n_expert = 0;
    const uint8_t* cache_base = nullptr;          ///< the arena the slots lie in
    const unsigned long long* slot_off = nullptr; ///< [slots] byte offset of each slot, or null: slot * blob
    long long blob = 0;                           ///< bytes of one slot when `slot_off` is null
    int32_t* plan = nullptr;                      ///< the plan (device)
    long long capx = 0;                           ///< its capacity in entries (tokens x picks of the widest window)
    volatile uint32_t* plan_err = nullptr;        ///< set to 1 when a pick's expert is not resident, or null
    uint32_t* tally = nullptr;                    ///< [n_expert] routed counts of the expert map, added to, or null
};

/// Residency-biased routing (opt-in, changes the output): n_tok rows as native_router_multi, except that an
/// expert a GPU holds (any table of `held` has a slot for it) is picked as if its probability were exp(lambda) times
/// larger. Only the selection is biased: the weights are the router's own probabilities of the picked experts,
/// renormalised over the ten. lambda 0 gives native_router_multi's output bit for bit (512 experts, 10 picks only).
/// counts (device, optional): [3] entries, [4] entries picked only because of the bias, [5] entries no GPU holds (added to).
void route_prior_top10(const float* logits, const ResidentTabs& held, float lambda, int32_t* ids, float* weights, int n_tok,
                       unsigned long long* counts, void* stream);
/// One launch for a window's routing and its plan: n_tok rows routed as native_router_multi (with `norm`), then
/// `resident_plan_block` over the n_tok * k entries, into `plan`.  n_tok * k must not exceed kRoutePlanMax.
void native_router_plan(const float* logits, int32_t* ids, float* weights, int n_tok, int n_expert, int k, bool norm,
                        const ResidentPlanArgs& plan, void* stream);
}
