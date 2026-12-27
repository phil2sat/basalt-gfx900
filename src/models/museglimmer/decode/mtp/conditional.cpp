#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/wave32.hpp"
#include "basalt/kernels/hip_ops.hpp"
#include "common.hpp"

namespace basalt::models::museglimmer::core {

using namespace mtp_detail;

// [round, h1 <- rule(p0)] -> IF h1 [step 1, h2 <- rule(p0, p1)] -> IF h2 [...] ...  Every record
// is copied once, by the round.  The host applies the same rule to the same probabilities, so it waits only for
// the drafts the graph makes; the device side only removes the host round trip between steps.
bool MtpDrafter::prewarm(std::string& err) {
#if defined(BASALT_HIP)
    // HIP does not provide HIP conditional graph nodes; retain the per-step graph fallback.
    cond_off_ = true;
    (void) err;
    return true;
#else
    const OnDevice on_device(device_);
    const int max_steps = std::min(max_t_ - 1, max_drafts_);
    if (cond_off_ || max_steps < 2) return true;
    const int saved = tier_;
    bool ok = true;
    for (int tier = 0; ok && tier < (tier2_.empty() ? 1 : 2); ++tier) {
        tier_ = tier2_.empty() ? saved : tier;
        for (int T = 1; ok && T <= std::min(max_t_, basalt::models::museglimmer::kernels::kVerifyMaxT) && !cond_off_; ++T)
            ok = capture_cond(T, max_steps);
    }
    tier_ = saved;
    if (!ok && cond_off_) return true;   // the per-step graphs take over, as at a lazy failure
    if (!ok) err = "mtp: draft graph capture";
    return ok;
#endif
}

#if defined(BASALT_HIP)
bool MtpDrafter::capture_cond(int /*T*/, int /*steps*/) {
    cond_off_ = true;
    return false;
}
#else
bool MtpDrafter::capture_cond(int T, int steps) {
    hipGraphExec_t& exec = cond_exec_[tier_][T];
    if (exec && cond_steps_[tier_][T] == steps) return true;
    if (exec) {
        hip_check_log(hipGraphExecDestroy(exec), "hipGraphExecDestroy");
        exec = nullptr;
    }
    using namespace basalt::models::museglimmer::kernels;
    using namespace basalt::models::museglimmer::kernels;
    std::string err;
    hipGraph_t top = nullptr;
    hipGraphConditionalHandle h[kMtpChainMax] = {};
    unsigned long long hv[kMtpChainMax] = {};
    bool ok = steps >= 2 && steps <= kMtpChainMax - 1 && hipGraphCreate(&top, 0) == hipSuccess;
    for (int j = 1; ok && j < steps; ++j) {
        // reset to 0 at every launch: a skipped step leaves the next one's handle at 0
        ok = hipGraphConditionalHandleCreate(&h[j], top, 0, hipGraphCondAssignDefault) == hipSuccess;
        hv[j] = (unsigned long long) h[j];
    }
    hipGraphNode_t prev = nullptr;
    if (ok) ok = hipStreamBeginCapture(cs_, hipStreamCaptureModeThreadLocal) == hipSuccess;
    if (ok) {
        CondTail ct{};
        for (int k = 0; k + 1 < steps; ++k) ct.h[k] = hv[k + 1];
        ct.n = steps - 1;
        ctail_ = &ct;
        ctail_done_ = false;
        bool rec = record_round(T, true, err);
        ctail_ = nullptr;
        if (rec && !ctail_done_)
            rec = mtp_draft_cond(hv + 1, steps - 1, probs_, row_ + 1, row_ + 3, cs_, m_prob_, 0);
        hipGraph_t g0 = nullptr;
        const bool ended = hipStreamEndCapture(cs_, &g0) == hipSuccess;
        ok = rec && ended && g0 != nullptr && hipGraphAddChildGraphNode(&prev, top, nullptr, 0, g0) == hipSuccess;
        if (g0) hip_check_log(hipGraphDestroy(g0), "hipGraphDestroy");
    }
    for (int j = 1; ok && j < steps; ++j) {
        hipGraphNodeParams np{};
        np.type = hipGraphNodeTypeConditional;
        np.conditional.handle = h[j];
        np.conditional.type = hipGraphCondTypeIf;
        np.conditional.size = 1;
        hipGraphNode_t node = nullptr;
        ok = hipGraphAddNode(&node, top, &prev, nullptr, 1, &np) == hipSuccess;
        if (!ok) break;
        hipGraph_t body = np.conditional.phGraph_out[0];
        ok = hipStreamBeginCaptureToGraph(cs_, body, nullptr, nullptr, 0, hipStreamCaptureModeThreadLocal) ==
             hipSuccess;
        if (!ok) break;
        CondTail ct{};
        ct.h[0] = hv[j + 1];
        ct.n = 1;
        ctail_ = j + 1 < steps ? &ct : nullptr;
        ctail_done_ = false;
        bool rec = record_step(j, false, err);
        ctail_ = nullptr;
        if (rec && j + 1 < steps && !ctail_done_)
            rec = mtp_draft_cond(hv + j + 1, 1, probs_, row_ + 1, row_ + 3, cs_, m_prob_, j);
        hipGraph_t captured = nullptr;   // the body itself, owned by the node
        ok = hipStreamEndCapture(cs_, &captured) == hipSuccess && rec;
        prev = node;
    }
    if (ok) ok = hipGraphInstantiate(&exec, top, 0) == hipSuccess;
    if (top) hip_check_log(hipGraphDestroy(top), "hipGraphDestroy");
    if (ok) {
        hip_check_log(hipGraphUpload(exec, cs_), "hipGraphUpload");
        ok = hipStreamSynchronize(cs_) == hipSuccess;
    }
    if (!ok) {
        const hipError_t e = hipGetLastError();
        basalt::log::warn("basalt mtp", "the conditional draft graph failed (%s%s%s); one graph per "
                             "step from now on",
                     hipGetErrorString(e), err.empty() ? "" : ", ", err.c_str());
        if (exec) hip_check_log(hipGraphExecDestroy(exec), "hipGraphExecDestroy");
        exec = nullptr;
        cond_off_ = true;
        return false;
    }
    cond_steps_[tier_][T] = steps;
    return true;
}
#endif

}
