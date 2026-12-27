#include "basalt/models/museglimmer/shared_compat.hpp"
#include "state.hpp"
#include "layout.hpp"
#include "basalt/models/museglimmer/decode/mtp.hpp"
#include "basalt/models/museglimmer/decode/layout.hpp"
#include "basalt/models/museglimmer/prefill/gemm.hpp"
#include "basalt/models/museglimmer/prefill/kernels.hpp"
#include "basalt/log.hpp"
#include <string>

namespace basalt::models::museglimmer::prefill {
using namespace detail;

namespace detail {
// The hc up product and the mix: one kernel from kUpMixMinT tokens up (the gate rows never reach memory), else the
// product into `gated` and gr_mix_r.  The same bits either way.
void up_mix(Gemm& gm, const uint16_t* w_up, const uint16_t* lo16, float* gated, const float* R, const float* rs,
            const float* w_norm, float* mixed, uint16_t* mixed16, uint16_t* mixed_h, int64_t T, void* stream) {
    const uint16_t* w = T >= kUpMixMinT ? gm.bf16_rows(w_up, D, LR) : nullptr;
    if (w != nullptr && gr_up_mix(lo16, w, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h)) return;
    gm.bf16_w(lo16, w_up, gated, T, D, LR);
    gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h);
}

const basalt::core::WeightRef* need(const core::LayerView& v, const char* suffix, std::string& err) {
    const basalt::core::WeightRef* r = v.get(suffix);
    if (!r) err = v.name(suffix) + " is missing";
    return r;
}
bool native_proj(Gemm& gm, const basalt::core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
                 std::string& err, int64_t ldy) {
    if (!w->native_data) { err = "prefill: " + name + " has no native GGUF blocks (the model pack must carry them)"; return false; }
    gm.native(X, w->native_type, w->native_data, Y, T, w->ne1, w->ne0, ldy);
    return true;
}
// The product of a projection the prompt path holds in one of the pack's two forms, whatever the pack chose: the
// GGUF blocks the pack keeps verbatim (NativeDense uploaded them) or a BF16 matrix resident in the arena.  `X_f16` is
// the activation as FP16 bits (what a native product multiplies), `X_bf16` the same rows as BF16 (what a BF16 matrix
// multiplies); giving only one is fine as long as the pack's form is the one it serves - the other is null and a
// weight of that form is refused by name, not silently run.
bool proj(Gemm& gm, const basalt::core::WeightRef* w, const uint16_t* x_f16, const uint16_t* x_bf16, float* Y, int64_t T,
          const std::string& name, std::string& err, int64_t ldy) {
    const int64_t n = w->ne1 > 0 ? w->ne1 : 1;
    if (w->native_data != nullptr) {
        if (x_f16 == nullptr) { err = "prefill: " + name + " is served from its GGUF blocks and needs the FP16 rows of the activation"; return false; }
        gm.native(x_f16, w->native_type, w->native_data, Y, T, n, w->ne0, ldy);
        return true;
    }
    if (w->kind == basalt::core::WeightKind::Bf16InF32 && w->data != nullptr) {
        if (x_bf16 != nullptr) gm.bf16_w(x_bf16, (const uint16_t*) w->data, Y, T, n, w->ne0, ldy);
        else if (x_f16 != nullptr) gm.bf16_w16x(x_f16, (const uint16_t*) w->data, Y, T, n, w->ne0, ldy);
        else { err = "prefill: " + name + " needs the activation rows"; return false; }
        return true;
    }
    err = "prefill: " + name + " is neither a native GGUF tensor nor a resident BF16 matrix in this pack";
    return false;
}
bool bf16_proj(Gemm& gm, const basalt::core::WeightRef* w, const uint16_t* X, float* Y, int64_t T, const std::string& name,
               std::string& err, int64_t ldy) {
    if (w->kind != basalt::core::WeightKind::Bf16InF32 || !w->data) { err = "prefill: " + name + " is not a resident BF16 tensor"; return false; }
    gm.bf16_w(X, (const uint16_t*) w->data, Y, T, w->ne1 > 0 ? w->ne1 : 1, w->ne0, ldy);
    return true;
}

}

}  // namespace basalt::models::museglimmer::prefill
