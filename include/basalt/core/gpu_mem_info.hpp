// include/basalt/core/gpu_mem_info.hpp - free and total memory on the active GFX900 device.
#pragma once

#include <chrono>
#include <cstddef>

#include <hip/hip_runtime_api.h>

namespace basalt::core {

/// Query the active HIP device's free and total VRAM.
inline hipError_t gpu_mem_info(size_t* free_bytes, size_t* total_bytes) {
    return hipMemGetInfo(free_bytes, total_bytes);
}

}  // namespace basalt::core
