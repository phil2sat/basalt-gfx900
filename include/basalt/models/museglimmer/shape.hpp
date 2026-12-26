// basalt/models/museglimmer/shape.hpp - Muse Glimmer's shape, the one the kernels are compiled for.
//
// qwen4exp's shape table (kFlash, kMoe, kA3b: GDN value heads, indexer width, hyper-connection rank) reduced to the
// one shape Muse Glimmer 1.5 30B has: a dense 52-layer decoder, 6656 wide, 32 query heads over 2 key/value heads of
// 128, a 2048 sliding window, a SwiGLU FFN 19968 wide.  The dispatch machinery is qwen4exp's unchanged - a new shape
// is a row in `kShapes` and a case in every kernel file built per shape - it just has one row here.
#pragma once

#include <cstdint>

namespace basalt::models::museglimmer {

struct Shape {
    int embd;      ///< hidden size
    int heads;     ///< attention query heads (head width 128)
    int kv_heads;  ///< key/value heads
    int ff;        ///< feed-forward width (SwiGLU: gate and up are 19968, down is 19968 -> embd)
    int window;    ///< sliding window of the non-global layers (their KV ring's capacity)
    constexpr int head_dim() const { return 128; }
    constexpr int q_dim() const { return heads * head_dim(); }
    constexpr int kv_dim() const { return kv_heads * head_dim(); }
    constexpr bool operator==(const Shape&) const = default;
};
inline constexpr Shape kMuse{6656, 32, 2, 19968, 2048};

/// Every shape built in, by index.  The index is what the dispatching entry points switch on (each kernel file built per shape has
/// one case per entry here, and a `static_assert` on kShapeCount: a new shape is a row here and a case there).
inline constexpr Shape kShapes[] = {kMuse};
inline constexpr int kShapeCount = (int) (sizeof kShapes / sizeof kShapes[0]);
inline constexpr int kMuseShape = 0;

/// The shape the loaded pack runs on; one model per process.
inline int& active_shape_index_ref() {
    static int index = kMuseShape;
    return index;
}
inline int shape_index() { return active_shape_index_ref(); }
inline const Shape& active_shape() { return kShapes[shape_index()]; }
/// The fast paths built for the one shape only (qwen4exp's `shape_is_flash`).
inline bool shape_is_muse() { return shape_index() == kMuseShape; }

}  // namespace basalt::models::museglimmer
