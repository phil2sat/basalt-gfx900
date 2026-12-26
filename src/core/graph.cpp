// src/core/graph.cpp - the GraphRegistry implementation.
#include "basalt/kernels/hip_check.hpp"
#include "basalt/core/graph.hpp"

#include "basalt/platform/compiler.hpp"

#include <chrono>
#include <cstdio>

namespace basalt::core {
namespace {

/// Fills `err` from the HIP runtime, naming the call that failed.  A bare "invalid argument" with no call
/// site is the least useful error this API can produce and the easiest to avoid.
bool fail(std::string& err, const char* what, hipError_t e) {
    err = std::string(what) + ": " + hipGetErrorString(e);
    return false;
}

}  // namespace

CapturedGraph& CapturedGraph::operator=(CapturedGraph&& o) noexcept {
    if (this != &o) {
        reset();
        graph_ = o.graph_;
        exec_ = o.exec_;
        done_ = o.done_;
        nodes_ = o.nodes_;
        status_ = o.status_;
        o.graph_ = nullptr;
        o.exec_ = nullptr;
        o.done_ = nullptr;
        o.nodes_ = 0;
    }
    return *this;
}

void CapturedGraph::reset() {
    // ORDER MATTERS: destroying a graph exec BLOCKS until the launch it is destroying has completed, so
    // destroying it before the event is harmless but destroying it after a spin that was supposed to observe
    // completion would silently become the thing that caused it.  A test that destroys the exec first can
    // wrongly conclude that captured graphs make a doorbell visible and direct launches do not.
    if (exec_) { hip_check_log(hipGraphExecDestroy(exec_), "hipGraphExecDestroy"); exec_ = nullptr; }
    if (graph_) { hip_check_log(hipGraphDestroy(graph_), "hipGraphDestroy"); graph_ = nullptr; }
    if (done_) { hip_check_log(hipEventDestroy(done_), "hipEventDestroy"); done_ = nullptr; }
    nodes_ = 0;
}

bool CapturedGraph::begin(void* stream, std::string& err) {
    if (graph_ || exec_) { err = "begin: this CapturedGraph is already recorded"; return false; }
    const hipError_t e = hipStreamBeginCapture((hipStream_t) stream, hipStreamCaptureModeThreadLocal);
    if (e != hipSuccess) { status_ = e; return fail(err, "hipStreamBeginCapture", e); }
    return true;
}

bool CapturedGraph::end(void* stream, std::string& err) {
    hipError_t e = hipStreamEndCapture((hipStream_t) stream, &graph_);
    if (e != hipSuccess) { graph_ = nullptr; status_ = e; return fail(err, "hipStreamEndCapture", e); }

    nodes_ = 0;
    e = hipGraphGetNodes(graph_, nullptr, &nodes_);
    if (e != hipSuccess) { status_ = e; reset(); return fail(err, "hipGraphGetNodes", e); }
    // A capture that recorded NOTHING is a wiring mistake, and a graph that replays nothing produces no error
    // and no output - the silent kind of failure this project keeps paying for.
    if (nodes_ == 0) { err = "end: the capture recorded ZERO nodes - the body launched nothing"; reset(); return false; }

    e = hipGraphInstantiateWithFlags(&exec_, graph_, 0);
    if (e != hipSuccess) { status_ = e; reset(); return fail(err, "hipGraphInstantiate", e); }

    // The completion event is recorded ONCE and reused: `launch` records it again after each replay, which is
    // what makes `wait_ms` a query rather than a sync.
    e = hipEventCreateWithFlags(&done_, hipEventDisableTiming);
    if (e != hipSuccess) { status_ = e; reset(); return fail(err, "hipEventCreateWithFlags", e); }
    return true;
}

bool CapturedGraph::launch(void* stream, std::string& err) const {
    if (!exec_) { err = "launch: not recorded"; return false; }
    hipError_t e = hipGraphLaunch(exec_, (hipStream_t) stream);
    if (e != hipSuccess) return fail(err, "hipGraphLaunch", e);
    e = hipEventRecord(done_, (hipStream_t) stream);
    if (e != hipSuccess) return fail(err, "hipEventRecord", e);
    return true;
}

bool CapturedGraph::wait_ms(int timeout_ms) const {
    if (!done_) return false;
    // A BOUNDED wait, and the bound is the point: an unbounded spin turns a protocol bug into a hung run, and
    // a hung run says nothing about which side is stuck.  `hipEventQuery` is a QUERY - it does not block and
    // it does not synchronise - so this makes no blocking synchronization call while still giving the driver the call it needs to
    // flush the submission.  See NOTE 1 in the header: without a driver call here the work never starts.
    //
    // The deadline is a REAL CLOCK, not a count of pause instructions: `_mm_pause` is a few cycles, so
    // counting pauses as microseconds would make the timeout tens of times longer than the caller asked for -
    // a timeout that does not time out is worse than none, because it reports a hang as a pass.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const hipError_t q = hipEventQuery(done_);
        if (q == hipSuccess) return true;
        if (q != hipErrorNotReady) return false;   // a real error, not "not finished"
        if (std::chrono::steady_clock::now() >= deadline) return false;
        for (int i = 0; i < 64; ++i) basalt::platform::cpu_relax();
    }
}

bool GraphRegistry::record(LayerType type, int n_tokens, const std::function<void()>& body, std::string& err) {
    const Key k{(int) type, n_tokens};
    if (graphs_.count(k)) return true;              // already recorded: the point of a registry

    CapturedGraph g;
    if (!g.begin(stream_, err)) return false;
    body();                                        // the caller launches into the captured stream
    // The body must not have failed silently.  An error state left on the stream would make EndCapture
    // succeed with a broken graph, so it is checked and cleared first.
    const hipError_t body_err = hipGetLastError();
    if (body_err != hipSuccess) {
        // Abandon the capture without instantiating anything.
        hipGraph_t junk = nullptr;
        hip_check_log(hipStreamEndCapture((hipStream_t) stream_, &junk), "hipStreamEndCapture");
        if (junk) hip_check_log(hipGraphDestroy(junk), "hipGraphDestroy");
        return fail(err, "the capture body left a HIP error", body_err);
    }
    if (!g.end(stream_, err)) return false;

    graphs_.emplace(k, std::move(g));
    ++captures_;
    return true;
}

const CapturedGraph* GraphRegistry::find(LayerType type, int n_tokens) const {
    const auto it = graphs_.find(Key{(int) type, n_tokens});
    return it == graphs_.end() ? nullptr : &it->second;
}

bool GraphRegistry::launch(LayerType type, int n_tokens, int timeout_ms, std::string& err) const {
    const CapturedGraph* g = find(type, n_tokens);
    if (!g) {
        char buf[128];
        std::snprintf(buf, sizeof buf, "launch: no graph recorded for %s n=%d", to_string(type), n_tokens);
        err = buf;
        return false;
    }
    if (!g->launch(stream_, err)) return false;
    if (!g->wait_ms(timeout_ms)) { err = "launch: timed out waiting for the graph to complete"; return false; }
    return true;
}

}  // namespace basalt::core
