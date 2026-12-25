#include "basalt/kernels/wave32.hpp"
#include "basalt/kernels/hip_ops.hpp"
// SPDX-License-Identifier: MIT
// GFX900 selects the GCN5/Wave64 MMQ tile configuration.
#pragma once

#include "mmq_config_gcn.cuh"

static constexpr __host__ __device__ ggml_cuda_mmq_config ggml_cuda_mmq_get_config(
        ggml_type type, int J, bool fallback) {
    return ggml_cuda_mmq_get_config_gcn(type, J, fallback);
}
