// include/basalt/kernels/hip_check.hpp - the one place a HIP runtime status is reported without branching on it.
//
// HIP's runtime entry points are `nodiscard`: a call whose failure would leave stale state must not be silently
// dropped.  Most sites DO branch on the status (`e = hipSetDevice(d)`, `if (hipGetDevice(&prev) != hipSuccess) ...`).
// The ones that deliberately do not - a device restore after the work is done, the free of a probe buffer, a sync
// before a re-upload, the wait for a peer's event - report through `hip_check_log`: a failure is logged with the
// API's name and its error string instead of vanishing into a `-Wunused-value` warning.
#pragma once

#include "basalt/log.hpp"

#include <hip/hip_runtime.h>

// Declared for both passes of a HIP translation unit: hipcc's device pass type-checks the host functions too.
inline void hip_check_log(hipError_t e, const char* what) {
#if !defined(__HIP_DEVICE_COMPILE__)
    if (e != hipSuccess) basalt::log::error("basalt", "hip: %s: %s", what, hipGetErrorString(e));
#else
    (void) e;
    (void) what;
#endif
}
