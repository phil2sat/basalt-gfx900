// include/basalt/core/gpu_mem_info.hpp - the current device's free and total memory, as a plan may spend it.
//
// Header-only, like device_copy.hpp; the host's available memory comes from `platform`.
#pragma once

#include "basalt/core/device_copy.hpp"
#include "basalt/platform/memory.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>

namespace basalt::core {

/// Whether the current device is an integrated GPU (hipDeviceAttributeIntegrated); false when the runtime cannot say.
inline bool current_device_integrated() {
    if (!any_integrated_device()) return false;
    int d = 0, integrated = 0;
    if (hipGetDevice(&d) != hipSuccess || hipDeviceGetAttribute(&integrated, hipDeviceAttributeIntegrated, d) != hipSuccess) {
        (void) (void) hipGetLastError();
        return false;
    }
    return integrated != 0;
}

/// hipMemGetInfo, with an integrated GPU's free memory as the host's MemAvailable (at most the total).
///
/// An integrated GPU's memory is the machine's. Its driver (a GB10) reports MemFree as free, so the page cache counts as
/// used: right after a large download or file read it reported 8 GiB free of 122 GiB while 120 GiB were available, and
/// every plan refused. Its allocations take page cache back on demand (40 GiB allocated and written with 8 GiB "free"
/// succeeded, the cache shrinking under it), so MemAvailable is what a plan can spend. A discrete card is reported as the
/// runtime reports it.
inline hipError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    const hipError_t e = hipMemGetInfo(free_bytes, total_bytes);
    if (e != hipSuccess || !current_device_integrated()) return e;
    *free_bytes = std::min(*total_bytes, std::max<size_t>(*free_bytes, (size_t) basalt::platform::available_memory()));
    return e;
}

}  // namespace basalt::core
