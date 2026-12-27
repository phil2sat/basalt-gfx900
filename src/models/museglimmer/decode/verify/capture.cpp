#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "common.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/museglimmer/decode/verify.hpp"
#include "basalt/models/museglimmer/decode/native_dense.hpp"
#include "basalt/models/museglimmer/decode/native_head.hpp"
#include "basalt/models/museglimmer/kernels/cvec.hpp"
#include "record.hpp"
#include "basalt/kernels/pdl.hpp"
#include <algorithm>
#include <cmath>
#include <string>
#include <utility>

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


bool Verifier::capture_dense_streamed(int T, std::string& err) {
    if (g_ == nullptr || ss_ == nullptr || !g_->dense() || ss_->dense_stream == nullptr ||
        !ss_->dense_stream->loaded()) {
        err = "verify: dense streamed capture requires the loaded Muse dense layer slot";
        return false;
    }
    if (lb_ != 0 || le_ != g_->n_layers || next_ != nullptr || batch_rec_) {
        err = "verify: streamed Muse dense windows require one verifier for all target layers and one sequence";
        return false;
    }
    if (dense_graphs_.find(T) != dense_graphs_.end()) return true;

    DenseWindowGraphs graphs;
    graphs.layers.resize((size_t) g_->n_layers, nullptr);
    WindowRecorder recorder(*this, T, cs_, err);
    recorder.fuse_head_gr = head_ != nullptr && head_->loaded() &&
                            !basalt::models::museglimmer::kernels::cvec().covers(g_->n_layers - 1);

    auto capture_piece = [&](const std::function<bool()>& record, hipGraphExec_t& output,
                             const std::string& label) -> bool {
        if (hipStreamBeginCapture(cs_, hipStreamCaptureModeThreadLocal) != hipSuccess) {
            err = "verify: begin streamed " + label + " capture failed";
            return false;
        }
        err.clear();
        const bool ok = record();
        hipGraph_t graph = nullptr;
        const hipError_t ended = hipStreamEndCapture(cs_, &graph);
        if (!ok) {
            if (graph != nullptr) hip_check_log(hipGraphDestroy(graph), "hipGraphDestroy");
            if (err.empty()) err = "verify: recording streamed " + label + " graph failed";
            return false;
        }
        if (ended != hipSuccess || graph == nullptr) {
            if (graph != nullptr) hip_check_log(hipGraphDestroy(graph), "hipGraphDestroy");
            err = "verify: end streamed " + label + " capture: " + hipGetErrorString(ended);
            return false;
        }
        const hipError_t instantiated = hipGraphInstantiateWithFlags(
            &output, graph, hipGraphInstantiateFlagUseNodePriority);
        hip_check_log(hipGraphDestroy(graph), "hipGraphDestroy");
        if (instantiated != hipSuccess) {
            err = "verify: instantiate streamed " + label + " graph: " + hipGetErrorString(instantiated);
            output = nullptr;
            return false;
        }
        const hipError_t uploaded = hipGraphUpload(output, cs_);
        if (uploaded != hipSuccess) {
            err = "verify: upload streamed " + label + " graph: " + hipGetErrorString(uploaded);
            (void) hipGraphExecDestroy(output);
            output = nullptr;
            return false;
        }
        return true;
    };

    pdl_rec_ = false;
    if (!capture_piece([&]() { return recorder.inputs(); }, graphs.inputs, "input")) {
        if (graphs.inputs) (void) hipGraphExecDestroy(graphs.inputs);
        return false;
    }
    for (int64_t layer = 0; layer < g_->n_layers; ++layer) {
        const std::string label = "layer-" + std::to_string(layer);
        if (!capture_piece([&]() {
                return recorder.muse_pre(layer) && recorder.muse_post(layer);
            }, graphs.layers[(size_t) layer], label)) {
            if (graphs.inputs) (void) hipGraphExecDestroy(graphs.inputs);
            for (hipGraphExec_t exec : graphs.layers) if (exec) (void) hipGraphExecDestroy(exec);
            return false;
        }
    }
    if (!capture_piece([&]() { return recorder.head(); }, graphs.head, "head")) {
        if (graphs.inputs) (void) hipGraphExecDestroy(graphs.inputs);
        for (hipGraphExec_t exec : graphs.layers) if (exec) (void) hipGraphExecDestroy(exec);
        if (graphs.head) (void) hipGraphExecDestroy(graphs.head);
        return false;
    }
    const hipError_t synchronized = hipStreamSynchronize(cs_);
    if (synchronized != hipSuccess) {
        if (graphs.inputs) (void) hipGraphExecDestroy(graphs.inputs);
        for (hipGraphExec_t exec : graphs.layers) if (exec) (void) hipGraphExecDestroy(exec);
        if (graphs.head) (void) hipGraphExecDestroy(graphs.head);
        err = std::string("verify: synchronize streamed graph uploads: ") + hipGetErrorString(synchronized);
        return false;
    }
    dense_graphs_.emplace(T, std::move(graphs));
    basalt::log::info("basalt verify", "captured streamed Muse window T=%d as input + %lld layer graphs + head",
                      T, (long long) g_->n_layers);
    return true;
}

bool Verifier::capture(int T, std::string& err) {
    if (g_ != nullptr && g_->dense() && ss_ != nullptr && ss_->dense_stream != nullptr &&
        ss_->dense_stream->loaded()) {
        return capture_dense_streamed(T, err);
    }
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
