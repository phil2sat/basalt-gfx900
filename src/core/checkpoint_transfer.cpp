// src/core/checkpoint_transfer.cpp - a conversation checkpoint's running state between the device and the host.
#include "basalt/core/checkpoint_transfer.hpp"

#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/region_copy.hpp"

#include <cstring>

namespace basalt::core {
namespace {

bool lock_block(void* p, size_t bytes) {
    uint64_t allowance = 0;
    std::string why;
    if (host_pin_budget(allowance, why) && allowance < bytes) return false;
    if (hipHostRegister(p, bytes, hipHostRegisterPortable) == hipSuccess) return true;
    (void) hipGetLastError();
    return false;
}

void unlock_block(void* p) {
    if (hipHostUnregister(p) != hipSuccess) (void) hipGetLastError();
}

bool fail(std::string& error, const char* what, hipError_t status) {
    error = std::string("checkpoint transfer ") + what + ": " + hipGetErrorString(status);
    return false;
}

}  // namespace

const HostPin kCheckpointPin = {lock_block, unlock_block};

bool host_range_pinned(const void* p) {
    hipPointerAttribute_t a{};
    if (hipPointerGetAttributes(&a, p) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return a.type == hipMemoryTypeHost;
}

bool checkpoint_copy_out(const std::vector<SaveSegment>& segments, hipStream_t stream, std::string& error) {
    for (const SaveSegment& s : segments) {
        size_t at = 0;
        for (const DeviceRegion& r : s.regions) {
            if (r.bytes == 0) continue;
            if (!r.dev || !s.host) { error = "checkpoint transfer: a running-state region has no buffer"; return false; }
            if (const hipError_t e = hipMemcpyAsync(s.host + at, r.dev, r.bytes, hipMemcpyDeviceToHost, stream); e != hipSuccess)
                return fail(error, "copy out", e);
            at += r.bytes;
        }
    }
    if (const hipError_t e = hipStreamSynchronize(stream); e != hipSuccess) return fail(error, "synchronize", e);
    return true;
}

bool checkpoint_copy_in(const std::vector<RestoreSegment>& segments, hipStream_t stream, std::string& error) {
    for (const RestoreSegment& s : segments) {
        size_t at = 0;
        for (const DeviceRegion& r : s.regions) {
            if (r.bytes == 0) continue;
            if (!r.dev || !s.host) { error = "checkpoint transfer: a running-state region has no buffer"; return false; }
            if (const hipError_t e = hipMemcpyAsync(r.dev, s.host + at, r.bytes, hipMemcpyHostToDevice, stream); e != hipSuccess)
                return fail(error, "copy in", e);
            at += r.bytes;
        }
    }
    // the host bytes are free to move once the last copy has left them
    if (const hipError_t e = hipStreamSynchronize(stream); e != hipSuccess) return fail(error, "synchronize", e);
    return true;
}

bool running_copy_out(const RunningState& rs, uint8_t* host, std::string& error) {
    uint8_t* at = host + rs.head.size();
    if (!checkpoint_copy_out({{at, rs.regions}}, (hipStream_t) rs.stream, error)) return false;
    if (rs.peer_regions.empty()) return true;
    const OnDevice on(rs.peer_device);
    return checkpoint_copy_out({{at + rs.regions_bytes(), rs.peer_regions}}, (hipStream_t) rs.peer_stream, error);
}

bool running_copy_in(const RunningState& rs, const uint8_t* host, std::string& error) {
    const uint8_t* at = host + rs.head.size();
    if (!checkpoint_copy_in({{at, rs.regions}}, (hipStream_t) rs.stream, error)) return false;
    if (rs.peer_regions.empty()) return true;
    const OnDevice on(rs.peer_device);
    return checkpoint_copy_in({{at + rs.regions_bytes(), rs.peer_regions}}, (hipStream_t) rs.peer_stream, error);
}

CheckpointDeferral::~CheckpointDeferral() { release(); }

void CheckpointDeferral::release() {
    if (landed_) (void) hipEventSynchronize(landed_);
    if (landed_) (void) hipEventDestroy(landed_);
    if (snapshot_) (void) hipEventDestroy(snapshot_);
    if (stream_) (void) hipStreamDestroy(stream_);
    if (spare_) (void) hipFree(spare_);
    if (bounce_) (void) hipHostFree(bounce_);
    spare_ = nullptr;
    bounce_ = nullptr;
    stream_ = nullptr;
    snapshot_ = landed_ = nullptr;
    cap_ = 0;
    dst_ = nullptr;
    tail_.clear();
}

bool CheckpointDeferral::reserve(size_t bytes, std::string& error) {
    if (bytes <= cap_ || !bytes) return true;
    if (dst_ && !finish(error)) return false;
    release();
    if (hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking) != hipSuccess ||
        hipEventCreateWithFlags(&snapshot_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&landed_, hipEventDisableTiming) != hipSuccess) {
        (void) hipGetLastError();
        release();
        error = "cannot create the deferred checkpoint stream";
        return false;
    }
    if (hipMalloc((void**) &spare_, bytes) != hipSuccess || hipHostMalloc((void**) &bounce_, kBounceBytes, hipHostMallocPortable) != hipSuccess) {
        (void) hipGetLastError();
        release();
        error = "cannot allocate the deferred checkpoint buffer";
        return false;
    }
    cap_ = bytes;
    return true;
}

bool CheckpointDeferral::save(const std::vector<SaveSegment>& segments, hipStream_t stream, const void* key, std::string& error) {
    if (dst_ && !finish(error)) return false;
    size_t total = 0, loose = 0;
    for (const SaveSegment& s : segments) {
        const size_t n = s.bytes();
        total += n;
        if (n && !host_range_pinned(s.host)) loose += n;
    }
    // host bytes the driver would stage itself make the copy wait for the host: more than the bounce buffer holds, and
    // the save is made at once instead
    if (!spare_ || total > cap_ || !total || loose > kBounceBytes) return checkpoint_copy_out(segments, stream, error);
    // snapshot: every region into the spare, in the stream's order, so work queued after this call cannot change it (a
    // launch per segment, not a copy per region)
    size_t at = 0;
    for (const SaveSegment& s : segments) {
        for (const DeviceRegion& r : s.regions)
            if (r.bytes && (!r.dev || !s.host)) { error = "checkpoint transfer: a running-state region has no buffer"; return false; }
        if (const hipError_t e = regions_gather(s.regions, spare_ + at, stream); e != hipSuccess) return fail(error, "snapshot", e);
        at += s.bytes();
    }
    hipError_t e = hipEventRecord(snapshot_, stream);
    if (e == hipSuccess) e = hipStreamWaitEvent(stream_, snapshot_, 0);
    if (e != hipSuccess) return fail(error, "snapshot order", e);
    // one host copy per segment; a segment on ordinary memory goes through the bounce buffer and is copied on at finish()
    size_t from = 0, bounced = 0;
    tail_.clear();
    for (const SaveSegment& s : segments) {
        const size_t n = s.bytes();
        if (n == 0) continue;
        const bool direct = host_range_pinned(s.host);
        uint8_t* to = direct ? s.host : bounce_ + bounced;
        if (!direct) {
            tail_.push_back({s.host, bounce_ + bounced, n});
            bounced += n;
        }
        if (e = hipMemcpyAsync(to, spare_ + from, n, hipMemcpyDeviceToHost, stream_); e != hipSuccess) {
            tail_.clear();
            return fail(error, "copy out", e);
        }
        from += n;
    }
    if (e = hipEventRecord(landed_, stream_); e != hipSuccess) {
        tail_.clear();
        return fail(error, "copy out", e);
    }
    dst_ = key;
    return true;
}

bool CheckpointDeferral::restore(const std::vector<RestoreSegment>& segments, hipStream_t stream, std::string& error) {
    if (!finish(error)) return false;
    size_t total = 0;
    for (const RestoreSegment& s : segments) {
        for (const DeviceRegion& r : s.regions)
            if (r.bytes && (!r.dev || !s.host)) { error = "checkpoint transfer: a running-state region has no buffer"; return false; }
        total += s.bytes();
    }
    if (!spare_ || total > cap_) return checkpoint_copy_in(segments, stream, error);
    // one host copy a segment into the spare, then one launch spreads it over the regions
    size_t at = 0;
    for (const RestoreSegment& s : segments) {
        const size_t n = s.bytes();
        if (n == 0) continue;
        if (const hipError_t e = hipMemcpyAsync(spare_ + at, s.host, n, hipMemcpyHostToDevice, stream); e != hipSuccess)
            return fail(error, "copy in", e);
        if (const hipError_t e = regions_scatter(s.regions, spare_ + at, stream); e != hipSuccess) return fail(error, "copy in", e);
        at += n;
    }
    // the host bytes are free to move once the copy has left them
    if (const hipError_t e = hipStreamSynchronize(stream); e != hipSuccess) return fail(error, "synchronize", e);
    return true;
}

bool CheckpointDeferral::finish(std::string& error) {
    if (!dst_) return true;
    const hipError_t c = hipEventSynchronize(landed_);
    if (c == hipSuccess)
        for (const Bounced& b : tail_) std::memcpy(b.host, b.bounce, b.bytes);
    tail_.clear();
    dst_ = nullptr;
    if (c == hipSuccess) return true;
    error = std::string("conversation checkpoint deferred copy: ") + hipGetErrorString(c);
    return false;
}

}  // namespace basalt::core
