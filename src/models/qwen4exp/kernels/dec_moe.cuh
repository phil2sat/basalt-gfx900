// src/models/qwen4exp/kernels/dec_moe.cuh - see include/basalt/models/qwen4exp/kernels/dec_moe.hpp.  The decode MoE tail's device code: types, helpers and
// kernel templates, with no kernel of its own in it, so a TU that includes it compiles only the kernels it names.  The kernels
// are in dec_moe_kernels.cuh and dec_moe_peer.cuh, the launchers in dec_moe_host.cuh.
#pragma once
#include "basalt/models/qwen4exp/kernels/dec_moe.hpp"
#include "basalt/models/qwen4exp/kernels/verify_kernels.hpp"
#include "basalt/core/diag.hpp"
#include <hip/hip_runtime.h>
#include "basalt/log.hpp"

// The ordered fragments share this translation unit's unnamed namespace.
#include "dec_moe/route_plan.cuh"
#include "dec_moe/route_ring.cuh"
#include "dec_moe/gu_glue.cuh"
#include "dec_moe/grouped_rows.cuh"
#include "dec_moe/expert_pipeline.cuh"
#include "dec_moe/mixed_rows.cuh"
#include "dec_moe/native_rows.cuh"
