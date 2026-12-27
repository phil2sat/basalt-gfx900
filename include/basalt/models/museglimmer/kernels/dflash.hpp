#pragma once

#include <cstdint>

namespace basalt::models::museglimmer::kernels {

/// Copy one target hidden-state tap into the row-major [row][tap][hidden] feature tensor.
void dflash_capture_tap(const float* hidden_rows, float* features, int rows, int hidden,
                        int tap, int tap_count, void* stream);

/// DFlash-2's two-side, two-tap dynamic convolution.
/// Input/dynamic/output rows are contiguous; dynamic layout is [row][group][tap][side].
void dflash_conv2(const float* x, const float* dynamic, const float* base, float* out,
                  int rows, int hidden, int group_size, int kernel_size, int side, void* stream);

/// Build the DFlash-2 selector lattice for block positions [1, rows).
/// Each lattice row contains top-k token IDs (as exact float integers), followed by the
/// top-k x top-k transition scores. The stride must be at least top_k + top_k * top_k.
void dflash_selector_lattice(const float* logits, const float* selector_gate,
                             const uint16_t* predecessor, const uint16_t* successor,
                             const int32_t* anchor, float* lattice,
                             int rows, int vocab, int stride, int top_k, int rank,
                             float softcap, bool softcap_after_correction, void* stream);

/// Greedily walk the selector lattice, writing rows-1 draft token IDs.
void dflash_selector_walk(const float* lattice, int rows, int stride, int top_k,
                          int32_t* tokens, void* stream);

}  // namespace basalt::models::museglimmer::kernels
