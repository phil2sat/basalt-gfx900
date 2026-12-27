#include <chrono>
#include <hip/hip_runtime.h>

#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"

#include "common.hpp"
#include "layout.hpp"
#include "basalt/models/museglimmer/prefill/prefill.hpp"
#include "basalt/models/museglimmer/decode/mtp.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/museglimmer/geometry.hpp"
#include "basalt/models/museglimmer/decode/layer.hpp"
#include "basalt/models/museglimmer/decode/native_head.hpp"
#include "basalt/models/museglimmer/prefill/gemm.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/prefill/peer_share.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <utility>
#include <vector>
#include <memory>

namespace basalt::models::museglimmer::prefill {
using namespace detail;

// multi-GPU: the peer GPU's share of a routed-only prompt chunk's experts, on the shared transport (basalt::prefill::PeerShare).
// Per MoE layer the peer computes the rows routed to the experts it holds, with the products the primary would run on
// them (MMQ from its own slots gathered into group buffers), and the rows land in the primary's Dm - the rows are laid
// out local-first, so the peer's are one contiguous block at the end.
struct PeerPrefill {
    basalt::core::PeerExperts* peer = nullptr;
    int dev = -1;
    int64_t cap_rows = 0, T_max = 0;
    // a group = up to MMQ_GROUP experts and at most G rows, one launch
    int64_t G = 0;
    std::unique_ptr<PeerShare> share;
};

// A peer group buffer: gate/up of up to MMQ_GROUP experts and a zeroed tail, then from this offset their down matrices,
// a zeroed tail and the NVFP4 scale tails (grp_scales).
inline size_t peer_down_at(const MmqPlan& mp) { return al256(MMQ_GROUP * mp.gu_max + MMQ_TAIL); }

// Copies a blob from the peer card's memory to the primary through pinned host buffers with only asynchronous calls:
// the peer's device-to-host copies run ahead of the primary's host-to-device ones, and no host thread blocks in a
// synchronous staged peer copy.
struct PeerStage {
    // a failed call here would let a buffer be reused early and corrupt weights silently: stop instead
    static void must(hipError_t e, const char* what) {
        if (e != hipSuccess) {
            basalt::log::error("basalt", "prefill peer stage: %s: %s", what, hipGetErrorString(e));
            std::exit(1);
        }
    }
    static constexpr int kBufs = 16;
    uint8_t* buf[kBufs] = {};
    hipEvent_t d2h[kBufs] = {}, h2d[kBufs] = {};
    hipStream_t stream = nullptr;
    int dev = -1, n = 0;
    bool ok = false;
    size_t bytes = 0;
    bool setup(int peer_dev, size_t blob_bytes) {
        if (ok && dev == peer_dev && bytes >= blob_bytes) return true;
        release();
        dev = peer_dev;
        bytes = blob_bytes;
        for (int i = 0; i < kBufs; ++i)
            if (hipHostMalloc((void**) &buf[i], bytes, hipHostMallocDefault) != hipSuccess) { (void) hipGetLastError(); release(); return false; }
        // h2d is recorded on the primary's copy stream, so it belongs to the current (primary) device; the rest to the peer
        for (int i = 0; i < kBufs; ++i)
            if (hipEventCreateWithFlags(&h2d[i], hipEventDisableTiming) != hipSuccess) { release(); return false; }
        const basalt::core::OnDevice od(dev);
        if (hipStreamCreateWithFlags(&stream, hipStreamNonBlocking) != hipSuccess) { release(); return false; }
        for (int i = 0; i < kBufs; ++i)
            if (hipEventCreateWithFlags(&d2h[i], hipEventDisableTiming) != hipSuccess) { release(); return false; }
        ok = true;
        return true;
    }
    // queue `src` (on the peer) into `dst` (on the current device) behind `copy_stream`'s earlier work
    void copy(void* dst, const void* src, size_t nbytes, hipStream_t copy_stream) {
        const int b = n++ % kBufs;
        {
            const basalt::core::OnDevice od(dev);
            must(hipStreamWaitEvent(stream, h2d[b], 0), "wait for the buffer's previous host-to-device copy");
            must(hipMemcpyAsync(buf[b], src, nbytes, hipMemcpyDeviceToHost, stream), "device-to-host copy");
            must(hipEventRecord(d2h[b], stream), "record the device-to-host copy");
        }
        must(hipStreamWaitEvent(copy_stream, d2h[b], 0), "wait for the device-to-host copy");
        must(hipMemcpyAsync(dst, buf[b], nbytes, hipMemcpyHostToDevice, copy_stream), "host-to-device copy");
        must(hipEventRecord(h2d[b], copy_stream), "record the host-to-device copy");
    }
    void release() {
        ok = false;
        for (int i = 0; i < kBufs; ++i) {
            if (buf[i]) (void) hipHostFree(buf[i]);
            buf[i] = nullptr;
            if (d2h[i]) (void) hipEventDestroy(d2h[i]);
            if (h2d[i]) (void) hipEventDestroy(h2d[i]);
            d2h[i] = h2d[i] = nullptr;
        }
        if (stream) { const basalt::core::OnDevice od(dev); (void) hipStreamDestroy(stream); }
        stream = nullptr;
    }
    ~PeerStage() { release(); }
};

}  // namespace basalt::models::museglimmer::prefill
