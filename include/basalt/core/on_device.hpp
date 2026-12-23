#pragma once
// Multi-GPU: make `device` current for a scope and restore the caller's device after it.  An object that owns HIP
// streams, graphs and buffers on one device (a verify stage, the drafter) wraps its public calls in this, so the
// caller's thread may be on any device.  A negative device, or the device already current, does nothing.

#include <chrono>
#include <hip/hip_runtime_api.h>

namespace basalt::core {

struct OnDevice {
    int previous = -1;
    explicit OnDevice(int device) {
        int cur = 0;
        if (device >= 0 && hipGetDevice(&cur) == hipSuccess && cur != device && hipSetDevice(device) == hipSuccess)
            previous = cur;
    }
    ~OnDevice() { if (previous >= 0) (void) hipSetDevice(previous); }
    OnDevice(const OnDevice&) = delete;
    OnDevice& operator=(const OnDevice&) = delete;
};

}  // namespace basalt::core
