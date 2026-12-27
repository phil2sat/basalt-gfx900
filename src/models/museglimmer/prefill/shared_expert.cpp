#include "basalt/models/museglimmer/shared_compat.hpp"
#include "run.hpp"
#include "basalt/models/museglimmer/prefill/prefill.hpp"
#include "basalt/models/museglimmer/decode/mtp.hpp"
#include "basalt/models/museglimmer/decode/layout.hpp"
#include "basalt/models/museglimmer/prefill/kernels.hpp"

namespace basalt::models::museglimmer::prefill {
using namespace detail;

bool Prefill::Run::Chunk::shared_expert(const core::LayerView& v, const basalt::core::WeightRef* wgi, const basalt::core::WeightRef* wsg,
                                              const basalt::core::WeightRef* wsu, const basalt::core::WeightRef* wsd) {
    // the shared expert and its scalar gate
    if (!proj(m.gemm, wsg, m.mixed_h, m.mixed_bf, m.sgate, T, v.name("ffn_gate_shexp.weight"), err)) return false;
    if (!proj(m.gemm, wsu, m.mixed_h, m.mixed_bf, m.sup, T, v.name("ffn_up_shexp.weight"), err)) return false;
    swiglu_pair(m.sgate, m.sup, m.sh_h, T, m.cs);
    if (!proj(m.gemm, wsd, m.sh_h, nullptr, m.shared, T, v.name("ffn_down_shexp.weight"), err)) return false;
    if (wgi->kind != basalt::core::WeightKind::Bf16InF32) { err = "prefill: shared gate is not BF16"; return false; }
    m.gemm.bf16(m.mixed_bf, (const uint16_t*) wgi->data, m.sg, T, 1, N);
    return true;
}

}  // namespace basalt::models::museglimmer::prefill
