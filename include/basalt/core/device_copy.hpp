// include/basalt/core/device_copy.hpp - synchronous copies for the single supported GFX900 HIP device.
// Host-to-device copies use HIP's blocking copy API; no integrated-GPU path is required for GFX900.
#pragma once

#include <hip/hip_runtime_api.h>

// ROCm host_defines.h can define __noinline__ as an empty macro in host C++ translation units.
// Remove the macro before later standard-library headers parse GNU attribute names.
#ifdef __noinline__
#undef __noinline__
#endif

#include <cstddef>

namespace basalt::core {

/// Copy memory between host and the active GFX900 device.
inline hipError_t device_copy(void* dst, const void* src, size_t count, hipMemcpyKind kind) {
    return hipMemcpy(dst, src, count, kind);
}

}  // namespace basalt::core
