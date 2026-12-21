// basalt/models/mistral5/geometry.hpp - Mistral 5's expert blobs.
//
// Mistral 5's experts are NOT one fixed blob: every layer has its own (layer, up-type, down-type, offset, bytes) row
// in the pack's `experts.layout` section (IQ2_XXS/IQ2_XS mixes, 512 experts a layer, 28 MoE layers), and the prompt
// path reads them through `kernels::cpu::expert_layout()` - the same table the decode path and the CPU reference use.
// So this header holds only what is common to every blob: the row/scale geometry of a native expert row.
#pragma once

#include "basalt/kernels/cpu/expert.hpp"

namespace basalt::models::mistral5 {

/// The latent residual the experts read and write (ffn_latent_down / ffn_latent_up).
inline constexpr int64_t kLatent = 768;
/// The expert hidden width (ffn_up_exps / ffn_down_exps).
inline constexpr int64_t kExpertFf = 4096;
/// Routed experts per MoE layer and how many the router picks.
inline constexpr int64_t kExpertCount = 512;
inline constexpr int64_t kExpertUsed = 10;
/// The soft-clamped relu2 cap of the experts' activation: relu(16 * tanh(x / 16))^2.
inline constexpr float kReluCap = 16.f;

}  // namespace basalt::models::mistral5
