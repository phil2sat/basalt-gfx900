// include/basalt/models/museglimmer/decode/layout.hpp - the model's tensor LAYOUT, resolved by name and checked against the kernels.
//
// `WeightTable` answers "where are the bytes".  This answers "is this the tensor I think it is", and it is
// the layer where the model file and a kernel disagree - which is the failure this project keeps paying for.  Two
// examples, both real:
//
//   * sizing the indexer key store from `indexer.head_count = 4` counts QUERY heads.  The cached key is ONE
//     shared head of 128 (`indexer.k_proj` is [2560, 128]), so that term is 4x too big, and the error is
//     easy to miss because it moves in the direction that TIGHTENS the budget.
//   * the model definition and the tensor manifest agree on every dimension here, but nothing CHECKED that a
//     named tensor had the shape the kernel reading it assumes.
//
// So this header does two things: it names the tensors per layer type, and it asserts every shape the
// kernels depend on.  A mismatch is reported with the tensor name, the shape found and the shape required,
// at LOAD time - not as a wrong number inside a GEMV at token 4000.
#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"

#include "basalt/core/weights.hpp"

#include <algorithm>
#include <cstdint>
#include <string>

namespace basalt::models::museglimmer::core {

/// The model's geometry, taken from the model definition and the artifact's own metadata.  Every field here
/// is a number a kernel depends on, so a change is a change to a kernel contract and not a tuning knob.
///
/// MUSE GLIMMER 1.5 30B: a DENSE 52-layer decoder.  Every layer is an attention layer (qwen4exp splits its layers
/// into GDN and QSA ones; Muse has no GDN, no indexer, no hyper-connections, no MoE and no per-layer embeddings, so
/// the fields that describe those stay at zero).  `is_qsa_layer` keeps qwen4exp's meaning - the layer attends every
/// position - which for Muse is the 13 `l % 4 == 3` layers, the ones with no sliding window and no rotary positions.
struct ModelGeometry {
    int64_t n_embd = 6656;
    int64_t n_layers = 52;
    int64_t qsa_interval = 4;      ///< every 4th layer is full attention: layers 3, 7, ... 51 (the other 39 slide a window)

    /// The sliding layers' window in cells: their KV ring holds this many positions.  A global layer's KV holds the
    /// session's whole context.
    int64_t window = 2048;

    // no GDN in this model
    int64_t ssm_state_size = 0;
    int64_t ssm_k_heads = 0;
    int64_t ssm_v_heads = 0;
    int64_t ssm_d_conv = 0;
    int64_t ssm_conv_channels = 0;
    int64_t ssm_value_dim = 0;

    // attention, on every layer
    int64_t n_head = 32;
    int64_t n_head_kv = 2;
    int64_t head_dim = 128;
    // no indexer
    int64_t idx_q_heads = 0;
    int64_t idx_key_dim = 0;
    int64_t idx_top_k = 0;
    int64_t idx_block = 0;
    int64_t n_rot = 128;           ///< rotated dims of an attention head (the 39 sliding layers; the 13 global ones carry none)

    // no hyper-connections
    int64_t hc = 0;
    int64_t hc_lr = 0;
    /// The forms the pack's weights are in (from its sections, not its metadata): the prompt path's readers follow them.
    bool native_dense = false;   ///< the dense projections are native GGUF blocks (no int8 copy)
    bool hc_bf16 = false;        ///< the hyper-connection matrices are BF16 (no int8 or FP8 copy)

    // dense feed-forward, on every layer
    int64_t n_expert = 0;   ///< 0: a dense model
    int64_t n_ff = 19968;   ///< the SwiGLU width (gate and up have this many rows, down takes them as columns)
    int64_t n_expert_used = 0;   ///< unused for a dense model
    /// A dense model has no routed experts (`muse-glimmer.expert_count` absent or 0): each layer's feed-forward is a gated MLP, `ffn_gate`,
    /// `ffn_up` and `ffn_down`, of width `n_ff` (`muse-glimmer.feed_forward_length`).  A MoE model's `n_ff` is its experts' (and the shared
    /// expert's) width.  Nothing of the expert machinery (tiers, cache, pool, peers, profile, the experts section) exists for a dense one.
    bool dense() const { return n_expert == 0; }
    int64_t ffn_width() const { return n_ff; }   ///< the width of the gated MLP a layer runs besides its routed experts
    bool norm_topk = false;        ///< unused for a dense model

    bool gdn_gate_silu = false;    ///< unused: no GDN layer

    // no per-layer embeddings (PLE)
    int64_t ple_layer = 0;
    int64_t ple_dim = 0;
    int64_t ple_eos = 0;

    // the norms and the head, read from the pack's metadata (see meta.hpp)
    double rms_eps = 1e-5;        ///< the pre-attention and pre-FFN norms
    double post_eps = 1e-8;       ///< the post-attention and post-FFN norms
    double rope_theta = 500000.0;
    double logit_scale = 0.1961161345243454;   ///< the head's scale before the softcap
    double softcap = 20.0;        ///< 20*tanh(scale*x/20): the head's logits
    /// The pack's RoPE pairs are llama.cpp's normal ones (2i, 2i+1, `RopeSpec::consecutive`), not NeoX halves.
    bool rope_consecutive = true;
    /// A weightless RMS norm on the embedding rows before layer 0 (Muse Glimmer), and none on qwen4exp's streams.
    bool embed_norm = true;

    int64_t hc_dim() const { return hc * n_embd; }
    /// `layer % qsa_interval == qsa_interval - 1` is full attention.  Derived, not a second list.
    int64_t n_qsa_layers() const { return n_layers / qsa_interval; }
    int64_t n_gdn_layers() const { return n_layers - n_qsa_layers(); }
};

/// True for the full-attention layers.  the model definition gives this twice over - `full_attention_interval
/// = 4` and an explicit `attention.compress_ratios` array - and this is the first of the two.
inline bool is_qsa_layer(const ModelGeometry& g, int64_t layer) {
    return layer % g.qsa_interval == g.qsa_interval - 1;
}

/// A global layer attends every position and carries no rotary positions; the others attend `window` cells of their
/// KV ring.  For Muse that is the same set as `is_qsa_layer` (the 13 full-attention layers).
inline bool is_global_layer(const ModelGeometry& g, int64_t layer) { return is_qsa_layer(g, layer); }

/// The KV cells one layer needs for a session of `max_cells` positions: the whole context on a global layer, the
/// window's ring on a sliding one.
inline int64_t layer_kv_cells(const ModelGeometry& g, int64_t layer, int64_t max_cells) {
    return is_global_layer(g, layer) ? max_cells : std::min<int64_t>(max_cells, g.window);
}

/// THE ATTENTION STATES A SESSION KEEPS.  qwen4exp keeps one per full-attention (QSA) layer and a GDN recurrence for
/// the rest; a model with attention on every layer (Muse Glimmer: no GDN) keeps one per layer, and a layer's state
/// has its ordinal in `qsa_states`.  These three are the only places that difference exists.
inline int64_t n_attn_states(const ModelGeometry& g) { return g.ssm_v_heads > 0 ? g.n_qsa_layers() : g.n_layers; }
inline int64_t attn_state_index(const ModelGeometry& g, int64_t layer) {
    return g.ssm_v_heads > 0 ? layer / std::max<int64_t>(g.qsa_interval, 1) : layer;
}
/// The number of attention states below `bound` (the ordinal of the first state of a `[bound, ...)` layer range).
inline int64_t attn_states_below(const ModelGeometry& g, int64_t bound) {
    return g.ssm_v_heads > 0 ? bound / std::max<int64_t>(g.qsa_interval, 1) : bound;
}
/// The KV cells the attention state with ordinal `ord` holds in a session of `max_cells` positions.  qwen4exp's QSA
/// states hold the whole context; Muse's sliding-layer states hold their window's ring (`layer_kv_cells`).
inline int64_t attn_state_cells_of(const ModelGeometry& g, int64_t ord, int64_t max_cells) {
    return g.ssm_v_heads > 0 ? max_cells : layer_kv_cells(g, ord, max_cells);
}

/// One layer's tensors, resolved by NAME.  `get("attn_qkv.weight")` looks up `blk.<layer>.attn_qkv.weight`
/// and returns null if the pack does not have it - a null is information, because a GDN layer has no
/// `attn_q` and a QSA layer has no `attn_qkv`.
///
/// Holds a reference to the table; the table must outlive it.
class LayerView {
public:
    LayerView(const WeightTable& table, int64_t layer) : table_(&table), layer_(layer) {}

    int64_t layer() const { return layer_; }
    std::string name(const char* suffix) const;
    const WeightRef* get(const char* suffix) const { return table_->find(name(suffix)); }

private:
    const WeightTable* table_;
    int64_t layer_;
};

/// The shape checks over every layer, plus the cross-layer properties: exactly 13 global (full-attention) layers
/// at the right indices, every layer having the Muse tensor set.  Returns the first failure.
bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err);

}  // namespace basalt::models::museglimmer::core
