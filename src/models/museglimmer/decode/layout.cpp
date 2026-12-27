// src/models/museglimmer/decode/layout.cpp - the shape checks.  See the header for why this exists.
#include "basalt/models/museglimmer/shared_compat.hpp"
#include <cstring>
#include "basalt/models/museglimmer/decode/layout.hpp"

#include <cstdio>

namespace basalt::models::museglimmer::core {
namespace {

/// A required 2-D shape.  `ne0` is the CONTIGUOUS axis, matching the manifest and `s_gemv`'s convention
/// (`y[o] = sum_i x[i]*W[i][o]`, row o contiguous of length ne0).
struct Want2 {
    const char* suffix;
    int64_t ne0;
    int64_t ne1;
    bool qsa_only;
    bool gdn_only;
};

/// A required element count and ENGINE FORM for a 1-D tensor.
///
/// `kind` is not decoration.  The engine form of a 1-D tensor is whatever `WeightKind` the loader applied -
/// `F32` copies 4 B/elem, `Bf16InF32` re-rounds to 2 - and a consumer that casts either one to `const float*`
/// reads 2x its length.  **THAT IS NOT HYPOTHETICAL: `ffn_gate_inp_shexp.weight` is BF16, so the arena holds
/// 5120 B for 2560 elements, and `shared_expert` read it as f32.  Every one of the 2560 MoE outputs came out
/// non-finite** - a wrong answer loud enough to notice, which is the lucky version.  Reading 5120 B past the
/// end of a tensor inside a 4.5 GiB arena does not fault, so the same mistake on a tensor followed by
/// plausible bytes would have produced plausible logits.
struct Want1 {
    const char* suffix;
    int64_t elements;
    WeightKind kind;
    bool qsa_only;
    bool gdn_only;
};

bool fail(std::string& err, const LayerView& v, const char* suffix, const char* what, int64_t got,
          int64_t want) {
    char buf[512];
    std::snprintf(buf, sizeof buf, "layer %lld: %s %s is %lld, the kernels require %lld",
                  (long long) v.layer(), v.name(suffix).c_str(), what, (long long) got, (long long) want);
    err = buf;
    return false;
}

bool check_one(const WeightTable& t, const ModelGeometry& g, int64_t layer, std::string& err) {
    const LayerView v(t, layer);
    // MUSE GLIMMER: every layer carries the same attention set (attn_q/k/v/gate -> the two norms -> attn_output) and
    // the dense SwiGLU feed-forward.  There is no GDN set, no indexer, no routing table and no hyper-connection to
    // check, so the per-layer-family flags of qwen4exp's table are all false here.
    const Want2 want2[] = {
        // the attention projections.  `attn_q` and `attn_gate` are 4096 rows each (32 heads of 128); qwen4exp's QSA
        // fused the gate into `attn_q` (2 * n_head * head_dim), Muse keeps it in its own `attn_gate`.
        {"attn_q.weight", g.n_embd, g.n_head * g.head_dim, false, false},
        {"attn_gate.weight", g.n_embd, g.n_head * g.head_dim, false, false},
        {"attn_k.weight", g.n_embd, g.n_head_kv * g.head_dim, false, false},
        {"attn_v.weight", g.n_embd, g.n_head_kv * g.head_dim, false, false},
        {"attn_output.weight", g.n_head * g.head_dim, g.n_embd, false, false},
        // the dense feed-forward (SwiGLU), EVERY layer of a dense model
        {"ffn_gate.weight", g.n_embd, g.n_ff, false, false},
        {"ffn_up.weight", g.n_embd, g.n_ff, false, false},
        {"ffn_down.weight", g.n_ff, g.n_embd, false, false},
    };
    for (const Want2& w : want2) {
        if (w.qsa_only && !is_global_layer(g, layer)) continue;
        if (w.gdn_only && is_global_layer(g, layer)) continue;
        const WeightRef* r = v.get(w.suffix);
        if (!r) {
            err = "layer " + std::to_string(layer) + ": missing " + v.name(w.suffix);
            return false;
        }
        if (r->ne0 != w.ne0) return fail(err, v, w.suffix, "ne0", r->ne0, w.ne0);
        if (r->ne1 != w.ne1) return fail(err, v, w.suffix, "ne1", r->ne1, w.ne1);
    }

    // ---- the 1-D set.  ALL OF THEM ARE `F32` IN THE PACK (the converter keeps the norms as F32): the four layer
    // norms are `n_embd` wide, the two per-head q/k norms `head_dim` (128) wide.  The engine form is checked by its
    // BYTE COUNT (see Want1 above): a 4 B/elem tensor holds `elements * 4`.
    const Want1 want1[] = {
        {"attn_norm.weight", g.n_embd, WeightKind::F32, false, false},
        {"ffn_norm.weight", g.n_embd, WeightKind::F32, false, false},
        {"post_attention_norm.weight", g.n_embd, WeightKind::F32, false, false},
        {"post_ffw_norm.weight", g.n_embd, WeightKind::F32, false, false},
        {"attn_q_norm.weight", g.head_dim, WeightKind::F32, false, false},
        {"attn_k_norm.weight", g.head_dim, WeightKind::F32, false, false},
    };
    for (const Want1& w : want1) {
        if (w.qsa_only && !is_global_layer(g, layer)) continue;
        if (w.gdn_only && is_global_layer(g, layer)) continue;
        const WeightRef* r = v.get(w.suffix);
        if (!r) {
            err = "layer " + std::to_string(layer) + ": missing " + v.name(w.suffix);
            return false;
        }
        if (r->elements != w.elements) return fail(err, v, w.suffix, "elements", r->elements, w.elements);
        if (r->kind != w.kind) {
            const uint64_t want_bytes = (uint64_t) w.elements *
                                        (w.kind == WeightKind::Bf16InF32 ? 2u : 4u);
            char buf[512];
            std::snprintf(buf, sizeof buf,
                          "layer %lld: %s is engine form %d (%llu B), the kernels read it as form %d (%llu B)",
                          (long long) layer, v.name(w.suffix).c_str(), (int) r->kind,
                          (unsigned long long) r->bytes, (int) w.kind, (unsigned long long) want_bytes);
            err = buf;
            return false;
        }
    }
    return true;
}

}  // namespace

std::string LayerView::name(const char* suffix) const {
    return "blk." + std::to_string(layer_) + "." + suffix;
}

bool check_all(const WeightTable& table, const ModelGeometry& g, std::string& err) {
    int64_t n_global = 0, n_window = 0;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!check_one(table, g, l, err)) return false;
        if (is_global_layer(g, l)) {
            ++n_global;
        } else {
            ++n_window;
        }
    }
    // Muse Glimmer has 13 global layers (3, 7, ... 51) and 39 sliding ones.  Counting them here is the check that the
    // LAYER TYPE PREDICATE and the geometry agree, which no per-tensor shape check can see.
    if (n_global != g.n_qsa_layers() || n_window != g.n_gdn_layers()) {
        char buf[256];
        std::snprintf(buf, sizeof buf, "layer split is %lld global / %lld sliding, the geometry says %lld / %lld",
                      (long long) n_global, (long long) n_window, (long long) g.n_qsa_layers(),
                      (long long) g.n_gdn_layers());
        err = buf;
        return false;
    }
    return true;
}

}  // namespace basalt::models::museglimmer::core
