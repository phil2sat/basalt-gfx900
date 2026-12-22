#include "common.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/qwen4exp/decode/verify.hpp"
#include "basalt/kernels/pdl.hpp"
#include <algorithm>
#include <cmath>
#include <string>

namespace basalt::core {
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
    // A window that cannot be captured or instantiated with PDL is captured again without it.
    auto retry_plain = [&](const std::string& why) {
        basalt::log::warn("basalt verify", "the %d-token window failed with programmatic dependent launch (%s): capturing it without",
                          T, why.c_str());
        (void) hipGetLastError();
        pdl_off_ = true;
        exec_t = nullptr;
        return capture(T, err);
    };

    const hipError_t begin_status = hipStreamBeginCapture(cs_, hipStreamCaptureModeThreadLocal);
    if (begin_status != hipSuccess) {
        err = std::string("verify: begin capture: ") + hipGetErrorString(begin_status);
        return false;
    }

    std::string record_error;
    pdl_rec_ = pdl_try;
    basalt::kernels::pdl_count() = 0;
    const bool recorded = record_window(T, cs_, record_error);
    pdl_rec_ = false;
    const long pdl_count = basalt::kernels::pdl_count();

    hipGraph_t graph = nullptr;
    const hipError_t end_status = hipStreamEndCapture(cs_, &graph);
    if (!recorded || end_status != hipSuccess) {
        if (graph != nullptr) {
            const hipError_t cleanup_status = hipGraphDestroy(graph);
            if (cleanup_status != hipSuccess && record_error.empty())
                record_error = std::string("verify: destroying the failed graph: ") + hipGetErrorString(cleanup_status);
        }
        if (pdl_try) {
            const std::string reason = !recorded ? record_error : hipGetErrorString(end_status);
            return retry_plain(reason);
        }
        err = !recorded ? record_error : std::string("verify: end capture: ") + hipGetErrorString(end_status);
        return false;
    }

    // Use the portable HIP graph instantiation API without vendor-specific node-priority flags.
    const hipError_t instantiate_status = hipGraphInstantiate(&exec_t, graph, nullptr, nullptr, 0);
    const hipError_t graph_cleanup_status = hipGraphDestroy(graph);
    if (instantiate_status != hipSuccess) {
        exec_t = nullptr;
        const std::string instantiate_error =
            std::string("verify: instantiate: ") + hipGetErrorString(instantiate_status);
        err = graph_cleanup_status == hipSuccess
                  ? instantiate_error
                  : instantiate_error + std::string("; graph cleanup: ") + hipGetErrorString(graph_cleanup_status);
        if (pdl_try) return retry_plain(err);
        return false;
    }
    if (graph_cleanup_status != hipSuccess) {
        const hipError_t exec_cleanup_status = hipGraphExecDestroy(exec_t);
        exec_t = nullptr;
        err = std::string("verify: destroying the captured graph: ") + hipGetErrorString(graph_cleanup_status);
        if (exec_cleanup_status != hipSuccess)
            err += std::string("; executable graph cleanup: ") + hipGetErrorString(exec_cleanup_status);
        return false;
    }

    const hipError_t upload_status = hipGraphUpload(exec_t, cs_);
    const hipError_t sync_status = hipStreamSynchronize(cs_);
    if (upload_status != hipSuccess || sync_status != hipSuccess) {
        err = upload_status != hipSuccess
                  ? std::string("verify: graph upload: ") + hipGetErrorString(upload_status)
                  : std::string("verify: graph upload synchronization: ") + hipGetErrorString(sync_status);
        const hipError_t cleanup_status = hipGraphExecDestroy(exec_t);
        exec_t = nullptr;
        if (cleanup_status != hipSuccess)
            err += std::string("; executable graph cleanup: ") + hipGetErrorString(cleanup_status);
        return false;
    }

    if (pdl_try) {
        basalt::log::info("basalt verify", "captured the %d-token window (%ld programmatic dependent launches)",
                          T, pdl_count);
    } else {
        basalt::log::info("basalt verify", "captured the %d-token window", T);
    }
    return true;
}

}  // namespace basalt::core
