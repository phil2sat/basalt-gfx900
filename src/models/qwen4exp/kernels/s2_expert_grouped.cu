// src/models/qwen4exp/kernels/s2_expert_grouped.cu - R4's grouped GPU expert.  Read the header first.
//
// THE ARITHMETIC IS `src/kernels/cpu/expert.cpp`'s, over the same bytes, one wave64 per output row.
//
//     sum_j (c_j - 1) * d_w * xhat_j * d_x   ==   d_w * d_x * ( sum_j c_j*xhat_j  -  sum_j xhat_j )
//
// Both sums are INT8 x INT8, so both are `__dp4a` - four multiply-accumulates per instruction, exact in
// integer and with no dequantization inside the loop.  The weight scale `d_w` is fp16 (one per 64 elements)
// and the activation scale `d_x` is fp16 (one per 32 elements), so the float work is one multiply-add per
// 32-element chunk rather than one per element.
//
// **THE SUMMATION ORDER IS NOT THE CPU's AND CANNOT BE.**  Lane `L` takes chunks `L, L+32, ...` and the
// partials are reduced through shuffle; the CPU walks every chunk in order with its own accumulator shape.
// The two agree to float rounding and not to the bit, which is the same contract `s_gemv_parity` carries for
// the same reason.  `moe_hit_parity` is the check.
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/kernels/dp4a.hpp"
#include "basalt/kernels/packed_byte.hpp"

#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "basalt/log.hpp"

// The ordered modules below remain one HIP translation unit.
#include "s2_expert_grouped/per_hit_kernels.cuh"
#include "s2_expert_grouped/per_hit_api.cuh"
#include "s2_expert_grouped/grouped_kernels.cuh"
#include "s2_expert_grouped/grouped_api.cuh"
