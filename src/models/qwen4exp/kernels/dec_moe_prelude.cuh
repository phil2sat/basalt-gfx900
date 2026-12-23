// src/models/qwen4exp/kernels/dec_moe_prelude.cuh - what every dec_moe TU (dec_moe.cu and the dec_moe_peer_*.cu) starts from: the shared expert
// kernels' device code and the peer mixer's recurrence, then dec_moe.cuh on top of them.
#pragma once
#define IQ_DEV_ONLY
#include "../../../kernels/hip/iq_kernels.cu"
#undef IQ_DEV_ONLY

#if !defined(__HIPCC__)
#define FZ_DEV_ONLY
#include "../../../kernels/hip/gdn_window.cu"   // peer mixer recurrence; HIP peer kernels are not built
#undef FZ_DEV_ONLY
#endif
// The decode MoE works in sub-waves of 32 lanes (8 a 256-thread block): its own gate/up rows per block, not the
// wave64 family's (GU_ROWS = 256 / 64).
constexpr int DM_GU_ROWS = 8;
#include "dec_moe.cuh"   // DEC_MOE: the decode MoE tail's device code, on the shared row dots
