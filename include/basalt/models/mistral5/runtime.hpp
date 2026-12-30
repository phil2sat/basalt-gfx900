// Shared HIP runtime status handling for the Mistral5 host path.
#pragma once

#include "basalt/kernels/hip_check.hpp"

#include <chrono>
#include <hip/hip_runtime_api.h>

#include <stdexcept>
#include <string>

namespace basalt::models::mistral5::runtime {

inline bool check(hipError_t status, const char* operation, std::string& error) {
    if (status == hipSuccess) return true;
    error = std::string(operation) + ": " + hipGetErrorString(status);
    return false;
}

inline void require(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + hipGetErrorString(status));
    }
}

// Log failures from best-effort cleanup without throwing from destructors.
inline void best_effort(hipError_t status, const char* operation) {
    hip_check_log(status, operation);
}

}  // namespace basalt::models::mistral5::runtime
