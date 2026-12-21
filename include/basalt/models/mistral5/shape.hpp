// basalt/models/mistral5/shape.hpp - Mistral 5 (Nemochonk) widths, the shape the batched prompt path is built for.
//
// Mistral 5 has ONE shape (a pack states the same widths in its metadata and `check_all` refuses anything else), so
// there is no shape table like qwen4exp's: `kMistral5` is it, and the host code reads the pack's geometry anyway.
#pragma once

#include <cstdint>

namespace basalt::models::mistral5 {

struct Shape {
    int embd;      ///< hidden size (3072)
    int heads;     ///< attention query heads, head width 256 (16)
    int gdn_v;     ///< DeltaProduct value width / 128 (12 -> value 1536 = 24 heads * 64)
    int idx_dim;   ///< indexer head width (128; 4 query heads, one key head)
    int ff;        ///< routed expert width (4096; the latent is 768)
    int lr;        ///< hyper-connection low rank (0: the mix weights are plain per-stream scalars)
    constexpr int conv() const { return 24 * 128 + 3 * (24 * 128 + 24 * 64); }   ///< 16896: q + r*(k + v)
    constexpr int value() const { return 128 * gdn_v; }                          ///< 1536: GDP readout width
    constexpr int idx_q() const { return 4 * idx_dim; }                          ///< 512
    constexpr int hc() const { return 3; }                                       ///< residual streams
    constexpr bool operator==(const Shape&) const = default;
};

inline constexpr Shape kMistral5{3072, 16, 12, 128, 4096, 0};
static_assert(kMistral5.value() == 24 * 64, "the DeltaProduct value width is heads * v_dim");
static_assert(kMistral5.conv() == 16896, "the conv spans q + r*(k + v)");

inline constexpr Shape kShapes[] = {kMistral5};
inline constexpr int kShapeCount = 1;
inline constexpr int kMistral5Shape = 0;

inline int& active_shape_index_ref() {
    static int index = kMistral5Shape;
    return index;
}
inline int shape_index() { return active_shape_index_ref(); }
inline const Shape& active_shape() { return kShapes[shape_index()]; }
inline bool shape_is_flash() { return true; }   ///< the fused fast paths exist for this one shape

}  // namespace basalt::models::mistral5
