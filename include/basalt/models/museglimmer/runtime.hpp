// Shared HIP runtime status helpers for Qwen4Exp host orchestration.
#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"

#include <chrono>
#include <hip/hip_runtime_api.h>

#include <string>

namespace basalt::models::museglimmer::runtime {

inline bool check(hipError_t status, const char* operation, std::string& error) {
    if (status == hipSuccess) return true;
    error = std::string(operation) + ": " + hipGetErrorString(status);
    return false;
}

}  // namespace basalt::models::museglimmer::runtime
