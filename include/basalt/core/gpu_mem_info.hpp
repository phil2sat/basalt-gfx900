// include/basalt/core/gpu_mem_info.hpp - free and total memory on the active GFX900 device.
#pragma once

#include <hip/hip_runtime_api.h>

// ROCm host_defines.h can define __noinline__ as an empty macro in host C++ translation units.
// That breaks GCC 16 libstdc++ attributes such as [[__gnu__::__noinline__]].
#ifdef __noinline__
#undef __noinline__
#endif

#include <cstddef>

namespace basalt::core {

/// Query the active HIP device's free and total VRAM.
inline hipError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    return hipMemGetInfo(free_bytes, total_bytes);
}

}  // namespace basalt::core
