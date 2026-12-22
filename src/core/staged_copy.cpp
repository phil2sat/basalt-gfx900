// src/core/staged_copy.cpp - see include/basalt/core/staged_copy.hpp.
#include "basalt/core/staged_copy.hpp"

#include "basalt/core/host_plan.hpp"
#include "basalt/core/on_device.hpp"

#include <algorithm>

namespace basalt::core {

StagedCopy::~StagedCopy() { release(); }

void StagedCopy::release() {
    for (int b = 0; b < kBufs; ++b) {
        if (buf_[b] != nullptr) (void) hipHostFree(buf_[b]);
        buf_[b] = nullptr;
        live_[b] = false;
    }
    if (src_dev_ >= 0) {
        const OnDevice on(src_dev_);
        if (src_stream_ != nullptr) { (void) hipStreamSynchronize(src_stream_); (void) hipStreamDestroy(src_stream_); }
        for (hipEvent_t& e : d2h_) { if (e != nullptr) (void) hipEventDestroy(e); e = nullptr; }
    }
    if (dst_dev_ >= 0) {
        const OnDevice on(dst_dev_);
        if (dst_stream_ != nullptr) { (void) hipStreamSynchronize(dst_stream_); (void) hipStreamDestroy(dst_stream_); }
        for (hipEvent_t& e : h2d_) { if (e != nullptr) (void) hipEventDestroy(e); e = nullptr; }
    }
    src_stream_ = dst_stream_ = nullptr;
    src_dev_ = dst_dev_ = -1;
}

bool StagedCopy::init(int src_dev, int dst_dev, size_t piece_bytes, std::string& err) {
    release();
    src_dev_ = src_dev;
    dst_dev_ = dst_dev;
    piece_ = piece_bytes;
    bool ok = piece_ > 0;
    for (int b = 0; ok && b < kBufs; ++b) ok = host_alloc((void**) &buf_[b], piece_, hipHostMallocPortable) == hipSuccess;
    {
        const OnDevice on(src_dev_);
        ok = ok && hipStreamCreateWithFlags(&src_stream_, hipStreamNonBlocking) == hipSuccess;
        for (int b = 0; ok && b < kBufs; ++b) ok = hipEventCreateWithFlags(&d2h_[b], hipEventDisableTiming) == hipSuccess;
    }
    {
        const OnDevice on(dst_dev_);
        ok = ok && hipStreamCreateWithFlags(&dst_stream_, hipStreamNonBlocking) == hipSuccess;
        for (int b = 0; ok && b < kBufs; ++b) ok = hipEventCreateWithFlags(&h2d_[b], hipEventDisableTiming) == hipSuccess;
    }
    if (!ok) {
        (void) hipGetLastError();
        release();
        err = "a staged copy between two cards: its pinned buffers or streams";
        return false;
    }
    return true;
}

namespace {
bool is_host(const void* p) {
    hipPointerAttribute_t a{};
    if (hipPointerGetAttributes(&a, p) != hipSuccess) {
        (void) hipGetLastError();
        return false;
    }
    return a.type == hipMemoryTypeHost;
}
}  // namespace

bool StagedCopy::copy(void* dst, const void* src, uint64_t bytes, std::string& err) {
    // pinned host memory on one side: one copy over that card's link, ordered on the destination stream
    if (bytes > 0 && (is_host(src) || is_host(dst))) {
        bool ok = true;
        if (is_host(src)) {
            const OnDevice on(dst_dev_);
            ok = hipMemcpyAsync(dst, src, (size_t) bytes, hipMemcpyHostToDevice, dst_stream_) == hipSuccess;
        } else {
            const int b = next_;
            next_ = (next_ + 1) % kBufs;
            {
                const OnDevice on(src_dev_);
                ok = hipMemcpyAsync(dst, src, (size_t) bytes, hipMemcpyDeviceToHost, src_stream_) == hipSuccess &&
                     hipEventRecord(d2h_[b], src_stream_) == hipSuccess;
            }
            const OnDevice on(dst_dev_);
            ok = ok && hipStreamWaitEvent(dst_stream_, d2h_[b], 0) == hipSuccess &&
                 hipEventRecord(h2d_[b], dst_stream_) == hipSuccess;
            live_[b] = ok;
        }
        if (!ok) err = std::string("a staged copy between two cards: ") + hipGetErrorString(hipGetLastError());
        return ok;
    }
    for (uint64_t at = 0; at < bytes;) {
        const size_t n = (size_t) std::min<uint64_t>(piece_, bytes - at);
        const int b = next_;
        next_ = (next_ + 1) % kBufs;
        bool ok = true;
        {
            const OnDevice on(src_dev_);
            if (live_[b]) ok = hipStreamWaitEvent(src_stream_, h2d_[b], 0) == hipSuccess;   // the buffer's last upload
            ok = ok && hipMemcpyAsync(buf_[b], (const uint8_t*) src + at, n, hipMemcpyDeviceToHost, src_stream_) == hipSuccess &&
                 hipEventRecord(d2h_[b], src_stream_) == hipSuccess;
        }
        {
            const OnDevice on(dst_dev_);
            ok = ok && hipStreamWaitEvent(dst_stream_, d2h_[b], 0) == hipSuccess &&
                 hipMemcpyAsync((uint8_t*) dst + at, buf_[b], n, hipMemcpyHostToDevice, dst_stream_) == hipSuccess &&
                 hipEventRecord(h2d_[b], dst_stream_) == hipSuccess;
        }
        if (!ok) {
            err = std::string("a staged copy between two cards: ") + hipGetErrorString(hipGetLastError());
            return false;
        }
        live_[b] = true;
        at += n;
    }
    return true;
}

bool StagedCopy::wait(std::string& err) {
    const OnDevice on(dst_dev_);
    if (hipStreamSynchronize(dst_stream_) != hipSuccess) {
        err = std::string("a staged copy between two cards: ") + hipGetErrorString(hipGetLastError());
        return false;
    }
    return true;
}

}  // namespace basalt::core
