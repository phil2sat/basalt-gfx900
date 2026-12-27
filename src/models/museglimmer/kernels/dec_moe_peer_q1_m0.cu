// src/models/museglimmer/kernels/dec_moe_peer_q1_m0.cu - the peer window kernel, Q2 = true, MIX = false (see dec_moe_peer.hpp).
#include "basalt/models/museglimmer/shared_compat.hpp"
#include "dec_moe_prelude.cuh"
#include "dec_moe_peer.cuh"
#include "dec_moe_peer.hpp"

namespace basalt::models::museglimmer::kernels {
const void* dm_peer_fn_q1_m0() { return (const void*) dm_peer_kernel<true, false>; }
}  // namespace basalt::models::museglimmer::kernels
