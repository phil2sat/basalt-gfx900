// include/basalt/models/museglimmer/shape.hpp - Muse Glimmer 1.5 30B's single shape (the pack's meta names the same
// numbers; pack.cpp checks them against this).
//
// 52 dense layers, 6656 wide, 32 query heads and 2 key/value heads of 128, FFN 19968 (SwiGLU).  Every fourth layer
// (3, 7, ..., 51) attends every position and carries no rotary positions; the others attend a 2048-token window with
// rotary positions (theta 500000).
#pragma once

namespace basalt::models::museglimmer {

inline constexpr int kLayers = 52;
inline constexpr int kEmbd = 6656;
inline constexpr int kFf = 19968;
inline constexpr int kHeads = 32;
inline constexpr int kKvHeads = 2;
inline constexpr int kHeadDim = 128;
inline constexpr int kQDim = kHeads * kHeadDim;    ///< 4096: the query and the gate projection's rows
inline constexpr int kKvDim = kKvHeads * kHeadDim; ///< 256: the key and value projection's rows
inline constexpr int kVocab = 202048;
inline constexpr int kWindow = 2048;               ///< the sliding layers' window (also their ring's capacity)
inline constexpr int kGlobalEvery = 4;             ///< layer l is global when l % 4 == 3
inline constexpr float kTheta = 500000.0f;
inline constexpr float kRmsEps = 1e-5f;            ///< the norms of the layer inputs, the embedding, q/k, the final norm
inline constexpr float kPostEps = 1e-8f;           ///< the post-attention and post-FFN norms
inline constexpr float kLogitScale = 0.1961161345243454f;
inline constexpr float kSoftcap = 20.0f;
inline constexpr float kAttnScale = 0.08838834764831845f;   ///< 1 / sqrt(128)

/// Rows one decode window holds (the products' column count) and rows one prompt chunk holds.
inline constexpr int kWindowRows = 8;
inline constexpr int kChunk = 512;

inline constexpr bool is_global(int layer) { return layer % kGlobalEvery == kGlobalEvery - 1; }

/// The cells a layer's cache holds for a context of `context` positions: the global layers keep every position, a
/// sliding layer a ring of its window.
inline constexpr int64_t layer_cells(int layer, int64_t context) {
    return is_global(layer) ? context : (context < kWindow ? context : kWindow);
}

}  // namespace basalt::models::museglimmer
