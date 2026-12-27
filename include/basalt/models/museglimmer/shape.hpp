// basalt/models/museglimmer/shape.hpp - Muse Glimmer's shape, the one the kernels are compiled for.
//
// qwen4exp's shape table (kFlash, kMoe, kA3b: GDN value heads, indexer width, hyper-connection rank) carries over
// with the ONE shape Muse Glimmer 1.5 30B has: a dense 52-layer decoder, 6656 wide, 32 query heads over 2 key/value
// heads of 128, a 2048 sliding window, a SwiGLU FFN 19968 wide.  The fields that describe the things this model does
// not have (GDN, the indexer, the hyper-connection rank) stay in the struct - the kernels compiled against the
// qwen4exp shape read them - and are zero here.  A new shape is a row in `kShapes` and a case in every kernel file
// built per shape.
#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"

#include <cstdint>

namespace basalt::models::museglimmer {

struct Shape {
    int embd;          ///< hidden size
    int heads;         ///< attention query heads (head width 128 here; qwen4exp's are 256)
    int gdn_v;         ///< GDN value heads: 0 (Muse has no GDN layer)
    int idx_dim;       ///< indexer head width: 0 (Muse has no indexer)
    int ff;            ///< feed-forward width (SwiGLU: gate and up have it, down takes it as columns)
    int lr;            ///< hyper-connection low rank: 0 (Muse has none)
    int kv_heads;      ///< key/value heads (2)
    int window;        ///< sliding window of the non-global layers (their KV ring's capacity)
    constexpr int head_dim() const { return 128; }
    constexpr int q_dim() const { return heads * head_dim(); }
    constexpr int kv_dim() const { return kv_heads * head_dim(); }
    constexpr int conv() const { return 2 * 128 * 16 + 128 * gdn_v; }   ///< GDN conv channels (unused: gdn_v 0)
    constexpr int value() const { return 128 * gdn_v; }                 ///< GDN value width (unused)
    constexpr int idx_q() const { return 4 * idx_dim; }                 ///< indexer query width (unused)
    constexpr bool operator==(const Shape&) const = default;
};
inline constexpr Shape kMuse{6656, 32, 0, 0, 19968, 0, 2, 2048};

// ---- the model's widths as plain constants: the Muse kernels (kernels/attn.cu, kernels/glue.cu) and the host code
// read these directly; they are the values of the one shape above.
inline constexpr int kLayers = 52;
inline constexpr int kEmbd = 6656;
inline constexpr int kHeads = 32;        ///< query heads
inline constexpr int kKvHeads = 2;       ///< key/value heads
inline constexpr int kHeadDim = 128;     ///< head width
inline constexpr int kQDim = kHeads * kHeadDim;      ///< 4096: the query and gate projections' rows
inline constexpr int kKvDim = kKvHeads * kHeadDim;   ///< 256: the key and value projections' rows
inline constexpr int kFf = 19968;        ///< the SwiGLU width
inline constexpr int kVocab = 202048;
inline constexpr int kWindow = 2048;     ///< the sliding layers' window (the KV ring's capacity)
inline constexpr int kGlobalEvery = 4;   ///< layer l is global (no rotary positions) when l % 4 == 3
inline constexpr float kTheta = 500000.0f;
inline constexpr float kRmsEps = 1e-5f;
inline constexpr float kPostEps = 1e-8f;
inline constexpr float kLogitScale = 0.1961161345243454f;
inline constexpr float kSoftcap = 20.0f;
inline constexpr float kAttnScale = 0.08838834764831845f;   ///< 1 / sqrt(128)
inline constexpr bool is_global(int layer) { return layer % kGlobalEvery == kGlobalEvery - 1; }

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
/// qwen4exp's fast-path predicate (the fused hyper-connection read keyed on kFlash): Muse has the one shape.
inline bool shape_is_flash() { return true; }
inline bool shape_is_muse() { return shape_index() == kMuseShape; }

}  // namespace basalt::models::museglimmer
