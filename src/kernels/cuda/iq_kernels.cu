// src/kernels/cuda/iq_kernels.cu - see include/basalt/kernels/iq_kernels.hpp.
//
// The dot products (vec_dot_*_q8_1), the dequantizers and the q8_1 quantizer are transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu at llama.cpp commit
// 3cf03257f219afbe7334045ff7c6a06ac68c627d; MIT, Copyright (c) 2023-2026 The ggml authors, see
// THIRD_PARTY_LICENSES).  The block structs and codebook grids are basalt/ggml/ggml_common.h.
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/mxfp4_scale.hpp"
#include "basalt/kernels/packed_byte.hpp"
#include "basalt/kernels/q8_1_finite.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/diag.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_fp8.h>
#include <hip/hip_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "basalt/ggml/ggml_common.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <type_traits>
#include "basalt/log.hpp"

// The ordered modules below form one HIP translation unit. IQ_DEV_ONLY suppresses host entry points in device-only includes.
#include "iq_kernels/helpers.cuh"
#include "iq_kernels/format_dots.cuh"
#include "iq_kernels/row_ops.cuh"
#include "iq_kernels/grouped_experts.cuh"
#include "iq_kernels/quantize.cuh"
#include "iq_kernels/dequantize.cuh"
#include "iq_kernels/host_api.cuh"
