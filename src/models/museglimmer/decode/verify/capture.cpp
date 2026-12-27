#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "common.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/museglimmer/decode/verify.hpp"
#include "basalt/kernels/pdl.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace basalt::models::museglimmer::core {
using namespace verify_detail;

// Whether the zero-doorbell graph is right for the next window: only while every expert of [lb_, le_) is in VRAM
// now (the host table is the one the device copy was uploaded from).
void Verifier::refresh_ar() {
    if (!all_resident_ || ar_forced_ || hits_.h_res == nullptr || g_ == nullptr) return;
    const int64_t ne = g_->n_expert;
    const int32_t* r = hits_.h_res + lb_ * ne;
    const int64_t n = (le_ < 0 ? g_->n_layers : le_) * ne - lb_ * ne;
    int32_t lo = 0;
    for (int64_t i = 0; i < n; ++i) lo = std::min(lo, r[i]);
    const bool off = lo < 0;
    if (off == ar_off_) return;
    ar_off_ = off;
    basalt::log::info("basalt verify", "layers [%lld, %lld) %s", (long long) lb_,
                 (long long) (le_ < 0 ? g_->n_layers : le_),
                 off ? "have experts out of VRAM: the doorbell graph runs the windows"
                     : "are 100% VRAM resident again: the zero-doorbell graph");
}

bool Verifier::capture(int T, std::string& err) {
    hipGraphExec_t& exec_t = ar_off_ ? exec_nr_[T] : exec_[T];
    if (exec_t != nullptr) return true;
    const bool pdl_try = basalt::kernels::pdl_requested() && !pdl_off_;
    // a window that does not capture or instantiate with programmatic dependent launch is captured again without it
    auto retry_plain = [&](const std::string& why) {
        basalt::log::warn("basalt verify", "the %d-token window failed with programmatic dependent launch (%s): capturing it without", T,
                     why.c_str());
        (void) (void) hipGetLastError();
        pdl_off_ = true;
        exec_t = nullptr;
        return capture(T, err);
    };
    if (hipStreamBeginCapture(cs_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
        err = "verify: begin capture failed";
        return false;
    }
    std::string rerr;
    pdl_rec_ = pdl_try;
    basalt::kernels::pdl_count() = 0;
    const bool ok = record_window(T, cs_, rerr);
    pdl_rec_ = false;
    const long pdl_n = basalt::kernels::pdl_count();
    hipGraph_t graph = nullptr;
    const hipError_t ce = hipStreamEndCapture(cs_, &graph);
    if (!ok) {
        if (graph) hip_check_log(hipGraphDestroy(graph), "hipGraphDestroy");
        if (pdl_try) return retry_plain(rerr);
        err = rerr;
        return false;
    }
    if (ce != hipSuccess) {
        if (pdl_try) return retry_plain(hipGetErrorString(ce));
        err = std::string("verify: end capture: ") + hipGetErrorString(ce);
        return false;
    }
    const hipError_t ie = hipGraphInstantiateWithFlags(&exec_t, graph, hipGraphInstantiateFlagUseNodePriority);
    hip_check_log(hipGraphDestroy(graph), "hipGraphDestroy");
    if (ie != hipSuccess) {
        if (pdl_try) return retry_plain(hipGetErrorString(ie));
        err = std::string("verify: instantiate: ") + hipGetErrorString(ie);
        return false;
    }
    const hipError_t ue = hipGraphUpload(exec_t, cs_);
    const hipError_t us = hipStreamSynchronize(cs_);
    if (pdl_try)
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s), %ld programmatic "
                             "dependent launches", T, hipGetErrorString(ue), hipGetErrorString(us), pdl_n);
    else
        basalt::log::info("basalt verify", "captured the %d-token window (upload %s, sync %s)", T,
                     hipGetErrorString(ue), hipGetErrorString(us));
    return true;
}

}  // namespace basalt::models::museglimmer::core
