// src/models/museglimmer/decode/verify/record_muse.cpp - Muse Glimmer's decode window: the dense layer, T rows.
//
// qwen4exp's window recorder runs hc read -> GDN/QSA -> hc write -> MoE per layer; Muse Glimmer is a dense model with
// no hyper-connections, no GDN, no MoE and no per-layer embeddings, so its whole layer is one attention sublayer
// (`muse_pre`) and one SwiGLU sublayer (`muse_post`), each with a post-norm (eps 1e-8) on its output before the
// residual add.  The residual stream is `emb_` (one row per token: `Ht(t)`), the activations go through the window's
// existing row buffers, and every projection is a native GGUF block read with `native_mmvq` over the window's T
// columns (the pack keeps the quantized tensors as their GGUF blocks).
#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "common.hpp"
#include "record.hpp"
#include "basalt/models/museglimmer/decode/verify.hpp"
#include "basalt/models/museglimmer/kernels/attn.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include <utility>
#include <set>

namespace basalt::models::museglimmer::core {
using namespace verify_detail;

bool Verifier::WindowRecorder::muse_pre(int64_t l) {
    using namespace basalt::models::museglimmer::kernels;
    using namespace basalt::models::museglimmer::kernels;
    using namespace basalt::models::museglimmer;
    const int n = T;
    if (!v_.capture_target_tap(l, T, v_.emb_, cs, err)) return false;
    stamp(l, 0);
    const LayerView v(wt, l);
    const WeightRef* wq = need(v, "attn_q.weight", err);
    const WeightRef* wg = need(v, "attn_gate.weight", err);
    const WeightRef* wk = need(v, "attn_k.weight", err);
    const WeightRef* wv = need(v, "attn_v.weight", err);
    const WeightRef* wo = need(v, "attn_output.weight", err);
    const WeightRef* w_an = need(v, "attn_norm.weight", err);
    const WeightRef* w_pan = need(v, "post_attention_norm.weight", err);
    const WeightRef* w_qn = need(v, "attn_q_norm.weight", err);
    const WeightRef* w_kn = need(v, "attn_k_norm.weight", err);
    if (!wq || !wg || !wk || !wv || !wo || !w_an || !w_pan || !w_qn || !w_kn) return false;
    for (const WeightRef* r : {w_an, w_pan, w_qn, w_kn})
        if (r->kind != WeightKind::F32 || r->data == nullptr) {
            err = v.name("a norm") + " is not F32 in the arena";
            return false;
        }
    const QsaState& st = ss.qsa_states[attn_state_index(g, l)];
    const int64_t E = N, QD = NH * HD, KD = NKV * HD;
    float* x = v_.mixed_;     // the normed activation into the projections
    float* bo = v_.bo_;       // a sublayer's output
    // ---- the attention sublayer
    rms_norm_rows(v_.emb_, (const float*) w_an->data, x, n, E, (float) g.rms_eps, cs);
    if (!muse_proj(wq, v.name("attn_q.weight"), x, v_.qcur_, E, QD) ||
        !muse_proj(wg, v.name("attn_gate.weight"), x, v_.muse_gate_, E, QD) ||
        !muse_proj(wk, v.name("attn_k.weight"), x, v_.kcur_, E, KD) ||
        !muse_proj(wv, v.name("attn_v.weight"), x, v_.vcur_, E, KD))
        return false;
    RopeSpec rope;
    rope.rot = is_global_layer(g, l) ? 0 : (int) g.n_rot;   // the 13 global layers carry no rotary positions
    rope.theta = (float) g.rope_theta;
    rope.consecutive = g.rope_consecutive;                  // llama.cpp's normal pairs (2i, 2i+1)
    // the KV write at cell pos % cap, the query normed and rotated.  The positions come from the device (`pos_`, filled
    // from the mapped staging per window), the same for the rope and the cell; the T rows of a decode window are
    // consecutive, which is what attn_qk_prepare's `cell0_dev` + t assumes (a single sequence per window: the adapter's
    // max_slots is 1)
    attn_qk_prepare(v_.qcur_, v_.kcur_, v_.vcur_, (const float*) w_qn->data, (const float*) w_kn->data,
                    (float) g.rms_eps, rope, v_.pos_, n, (int) NH, (int) NKV, v_.qcur_, st.k_pool, st.v_pool,
                    /*cell0=*/0, cs, (int) HD, /*gated=*/false, st.max_cells, /*cell0_dev=*/v_.pos_);
    // attn_decode consumes [T] positions; v_.pos_ itself is the [T][3] RoPE position table.
    attn_decode(v_.qcur_, st.k_pool, st.v_pool, v_.pos_ + (int64_t) T * 3, n, st.max_cells, st.max_cells,
                kDecodeSplits, st.page_table,
                st.page_table, (int) s.page_size, v_.muse_work_, v_.attn_, cs);
    attn_gate_mul(v_.attn_, v_.muse_gate_, (int64_t) n * QD, cs);
    if (!muse_proj(wo, v.name("attn_output.weight"), v_.attn_, bo, QD, E)) return false;
    rms_norm_rows(bo, (const float*) w_pan->data, x, n, E, (float) g.post_eps, cs);
    add_scaled(v_.emb_, x, nullptr, (int64_t) n * E, cs);
    return true;
}

bool Verifier::WindowRecorder::muse_post(int64_t l) {
    using namespace basalt::models::museglimmer::kernels;
    using namespace basalt::models::museglimmer::kernels;
    using namespace basalt::models::museglimmer;
    const int n = T;
    stamp(l, 1);
    const LayerView v(wt, l);
    const WeightRef* wfg = need(v, "ffn_gate.weight", err);
    const WeightRef* wfu = need(v, "ffn_up.weight", err);
    const WeightRef* wfd = need(v, "ffn_down.weight", err);
    const WeightRef* w_fn = need(v, "ffn_norm.weight", err);
    const WeightRef* w_pfn = need(v, "post_ffw_norm.weight", err);
    if (!wfg || !wfu || !wfd || !w_fn || !w_pfn) return false;
    for (const WeightRef* r : {w_fn, w_pfn})
        if (r->kind != WeightKind::F32 || r->data == nullptr) {
            err = v.name("a norm") + " is not F32 in the arena";
            return false;
        }
    const int64_t E = N, FF = g.n_ff;
    float* x = v_.mixed_;
    float* bo = v_.bo_;
    // ---- the SwiGLU feed-forward sublayer
    rms_norm_rows(v_.emb_, (const float*) w_fn->data, x, n, E, (float) g.rms_eps, cs);
    if (!muse_proj(wfg, v.name("ffn_gate.weight"), x, v_.sh_gate_, E, FF) ||
        !muse_proj(wfu, v.name("ffn_up.weight"), x, v_.sh_up_, E, FF))
        return false;
    swiglu_scaled(v_.sh_gate_, v_.sh_up_, nullptr, nullptr, v_.muse_hf_, n, FF, FF, cs);
    if (!muse_proj(wfd, v.name("ffn_down.weight"), v_.muse_hf_, bo, FF, E)) return false;
    rms_norm_rows(bo, (const float*) w_pfn->data, x, n, E, (float) g.post_eps, cs);
    add_scaled(v_.emb_, x, nullptr, (int64_t) n * E, cs);
    return true;
}

bool Verifier::WindowRecorder::muse_proj(const WeightRef* w, const std::string& name, const float* x, float* y,
                                        int64_t n_in, int64_t n_out) {
    using namespace basalt::models::museglimmer::kernels;
    using namespace basalt::models::museglimmer::kernels;
    if (w == nullptr || w->native_data == nullptr || w->native_type < 0) {
        err = name + " is not a native GGUF block in this pack (the window path reads the projected weights that way)";
        return false;
    }
    // T >= 2: MMQ reads each matrix once for all T rows.  Multi-column mmvq re-reads the whole matrix per column
    // (ncols 4 2.5x, ncols 8 4.1x of one column) - the reason a wider verify window cost ~35 ms per extra row.
    // Measured (WX 9100): MMQ tiles win from 6 rows on (T=6: 332 ms vs 378, T=8: 338 vs 460), while at 4 rows the
    // multi-column mmvq is still faster (277 vs 326).
    if (T >= 6 && v_.muse_mmq_ctx_ != nullptr && v_.muse_mmq_xq_ != nullptr && v_.muse_mmq_bounds_ != nullptr &&
        (n_in % 512) == 0 && basalt::prefill::mmq::fits(w->native_type, n_out)) {
        static std::set<std::pair<int, int64_t>> loaded;
        const std::pair<int, int64_t> key((int) w->native_type, n_out);
        if (loaded.find(key) == loaded.end()) {
            basalt::prefill::mmq::load(w->native_type, n_out);
            loaded.insert(key);
        }
        basalt::prefill::mmq::quantize(x, nullptr, v_.muse_mmq_xq_, w->native_type, n_in, n_in, T, (void*) cs);
        basalt::prefill::mmq::Product p;
        p.w = w->native_data;
        p.type = w->native_type;
        p.w_rows = n_out;
        p.w_cols = n_in;
        p.expert_bytes = 0;
        p.n = 1;
        p.xq = v_.muse_mmq_xq_;
        p.bounds = v_.muse_mmq_bounds_ + 2 * (int64_t) T;
        p.ids = nullptr;
        p.total_rows = T;
        p.max_rows = T;
        p.dst = y;
        p.ld_dst = n_out;
        v_.muse_mmq_ctx_->run(p, (void*) cs);
        return true;
    }
    native_quantize_q8_1(x, v_.xq_, (int) n_in, T, cs);
    native_mmvq(w->native_type, w->native_data, v_.xq_, y, (int) n_in, (int) n_out, T, cs);
    return true;
}

}  // namespace basalt::models::museglimmer::core
