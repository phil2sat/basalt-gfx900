#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/models/museglimmer/decode/dflash.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "run.hpp"
#include "basalt/models/museglimmer/prefill/prefill.hpp"
#include "basalt/models/museglimmer/decode/mtp.hpp"
#include "basalt/models/museglimmer/decode/native_dense.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/museglimmer/decode/layout.hpp"
#include "basalt/models/museglimmer/kernels/cvec.hpp"
#include "basalt/models/museglimmer/prefill/kernels.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/models/museglimmer/kernels/attn.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include <algorithm>
#include <string>
#include <map>
#include <cstdlib>
#include <vector>

namespace basalt::models::museglimmer::prefill {
using namespace detail;

// BASALT_PREFILL_PROF=1 (common.hpp): GPU events at the layer's phases, summed in Run::finish
namespace {
struct ProfEv { const char* tag; hipEvent_t e; };
std::vector<ProfEv>& prof_events() { static std::vector<ProfEv> v; return v; }
bool prof_on() { static const bool on = std::getenv("BASALT_PREFILL_PROF") != nullptr; return on; }
}  // namespace

namespace detail {
void prof_mark(const char* tag, void* stream) {
    if (!prof_on()) return;
    hipEvent_t e;
    hip_check_log(hipEventCreate(&e), "hipEventCreate");
    hip_check_log(hipEventRecord(e, static_cast<hipStream_t>(stream)), "hipEventRecord");
    prof_events().push_back({tag, e});
}

void prof_report() {
    using namespace detail;
    auto& v = prof_events();
    if (v.empty()) return;
    std::map<std::string, double> ms;
    std::map<std::string, int> cnt;
    for (size_t i = 0; i + 1 < v.size(); ++i) {
        float t = 0;
        if (hipEventElapsedTime(&t, v[i].e, v[i + 1].e) != hipSuccess) continue;
        ms[v[i].tag] += t;
        cnt[v[i].tag]++;
    }
    for (auto& [k, val] : ms)
        basalt::log::info("basalt prefill prof", "%-14s %8.1f ms  (%d x, %.2f ms avg)", k.c_str(), val, cnt[k], val / cnt[k]);
    for (auto& e : v) hip_check_log(hipEventDestroy(e.e), "hipEventDestroy");
    v.clear();
}
}  // namespace detail

bool Prefill::Run::Chunk::layer(int64_t l) {
    if (g.hc == 0) return muse_layer(l);   // Muse Glimmer: dense, one attention and one SwiGLU block a layer
    basalt::core::progress_beat();   // the serve watchdog: a prompt chunk of 8192 tokens is still moving
    if (owner.on_layer && LB == 0 && owner.next_ == nullptr) owner.on_layer(l, g.n_layers, T, p0);
    basalt::core::progress_at("reading the prompt (batched): layer", l, p0);   // a stall names layer and chunk
    const core::LayerView v(*m.wt, l);
    if (l == std::max<int64_t>(LB, 1) && !ple_land()) return false;   // the PLE rows, read from layer 1 on
    if (l == 1 && LB == 0 && ple_on) copy_ahead(1);
    // ---- the PLE block at layer 1, token by token (its conv reads the previous tokens' rows)
    if (!ple_layer(l)) return false;
    for (int half = 0; half < 2; ++half) {
        prof_mark(half == 0 ? "hc_attn_prep" : "hc_ffn_prep", m.cs);
        // ---- the hyper-connection read of this half
        const char* pre = half == 0 ? "hc_attn_" : "hc_ffn_";
        const std::string sn = std::string(pre) + "norm.weight", sd = std::string(pre) + "down.weight",
                          su = std::string(pre) + "up.weight", si = std::string(pre) + "inject.weight";
        const basalt::core::WeightRef *wn = need(v, sn.c_str(), err), *wd = need(v, sd.c_str(), err),
                              *wu = need(v, su.c_str(), err), *wi = need(v, si.c_str(), err);
        if (!wn || !wd || !wu || !wi) return false;
        if (!normed) gr_norm_rs(m.R, (const float*) wn->data, EPS, m.grs, m.xn16, T, m.cs);
        normed = false;
        if (!bf16_proj(m.gemm, wd, m.xn16, m.lo, T, sd, err)) return false;
        gr_silu(m.lo, m.lo16, T, m.cs);
        if (wu->kind != basalt::core::WeightKind::Bf16InF32 || !wu->data || wu->ne1 != D || wu->ne0 != LR) {
            err = "prefill: " + su + " is not a resident BF16 tensor of the hc shape";
            return false;
        }
        // the attention half reads only the BF16 and FP16 images of the mixed rows
        up_mix(m.gemm, (const uint16_t*) wu->data, m.lo16, m.gated, m.R, m.grs, (const float*) wn->data,
               half == 0 ? nullptr : m.mixed, m.mixed_bf, m.mixed_h, T, m.cs);
        if (!bf16_proj(m.gemm, wi, m.xn16, m.inj, T, si, err)) return false;

        prof_mark(half == 0 ? (core::is_qsa_layer(g, l) ? "qsa" : "gdn") : "moe", m.cs);
        if (half == 0 && !core::is_qsa_layer(g, l)) {
            if (!gdn(v)) return false;
        } else if (half == 0) {
            if (!qsa(v)) return false;
        } else {
            if (!moe(l, v)) return false;
        }
        prof_mark(half == 0 ? "hc_attn_write" : "hc_ffn_write", m.cs);
        // ---- the hyper-connection write of this half; fused with the next half's norm when nothing else
        // touches R in between (not the stage's last half, not before the PLE block of layer 1, not under a
        // control vector)
        const int64_t nl = half == 0 ? l : l + 1;
        const bool fuse = nl < LE && !(half == 1 && nl == 1 && ple_on) &&
                          !(half == 1 && basalt::models::museglimmer::kernels::cvec().covers(l));
        const basalt::core::WeightRef* wnn = nullptr;
        if (fuse) {
            const core::LayerView vn(*m.wt, nl);
            wnn = need(vn, half == 0 ? "hc_ffn_norm.weight" : "hc_attn_norm.weight", err);
            if (!wnn) return false;
        }
        if (wnn) {
            gr_write_norm_rs(m.R, m.bo, m.inj, HC, (const float*) wnn->data, EPS, m.grs, m.xn16, T, m.cs);
            normed = true;
        } else {
            gr_write(m.R, m.bo, m.inj, HC, T, m.cs);
        }
        if (half == 1 && basalt::models::museglimmer::kernels::cvec().covers(l))   // --control-vector-scaled
            basalt::models::museglimmer::kernels::cvec_apply(m.R, l, T, D, nullptr, 0, nullptr, 0, false, m.cs);
    }
    return true;
}

// MUSE GLIMMER (dense, `g.hc == 0`): one layer over the chunk's T rows - the input norm, the four attention
// projections, the shared q/k norm + RoPE + KV write, the attention, its gate, the output projection, the
// post-attention norm and residual add, then the same for the SwiGLU MLP.  The projections run through
// `prefill::mmq` on q8_1 activations (the weights stay in their GGUF blocks); the arithmetic is the decode layer's.
bool Prefill::Run::Chunk::muse_layer(int64_t l) {
    basalt::core::progress_beat();
    if (owner.on_layer && LB == 0 && owner.next_ == nullptr) owner.on_layer(l, g.n_layers, T, p0);
    basalt::core::progress_at("reading the prompt (batched): layer", l, p0);
    using namespace basalt::models::museglimmer::kernels;
    if (ss.dflash_session != nullptr &&
        !ss.dflash_session->capture_target_layer(l, m.mg_res, (void*) m.cs, err))
        return false;
    if (ss.dense_stream != nullptr && !ss.dense_stream->stage_layer(l, m.cs, err)) {
        err = "prefill: layer " + std::to_string(l) + ": " + err;
        return false;
    }
    const core::LayerView v(*m.wt, l);
    const int64_t E = g.n_embd, QD = (int64_t) g.n_head * g.head_dim, KD = (int64_t) g.n_head_kv * g.head_dim;
    const int64_t FFd = g.n_ff;
    const basalt::core::WeightRef* wq = need(v, "attn_q.weight", err);
    const basalt::core::WeightRef* wg = need(v, "attn_gate.weight", err);
    const basalt::core::WeightRef* wk = need(v, "attn_k.weight", err);
    const basalt::core::WeightRef* wv = need(v, "attn_v.weight", err);
    const basalt::core::WeightRef* wo = need(v, "attn_output.weight", err);
    const basalt::core::WeightRef* wfg = need(v, "ffn_gate.weight", err);
    const basalt::core::WeightRef* wfu = need(v, "ffn_up.weight", err);
    const basalt::core::WeightRef* wfd = need(v, "ffn_down.weight", err);
    const basalt::core::WeightRef* w_an = need(v, "attn_norm.weight", err);
    const basalt::core::WeightRef* w_fn = need(v, "ffn_norm.weight", err);
    const basalt::core::WeightRef* w_pan = need(v, "post_attention_norm.weight", err);
    const basalt::core::WeightRef* w_pfn = need(v, "post_ffw_norm.weight", err);
    const basalt::core::WeightRef* w_qn = need(v, "attn_q_norm.weight", err);
    const basalt::core::WeightRef* w_kn = need(v, "attn_k_norm.weight", err);
    if (!wq || !wg || !wk || !wv || !wo || !wfg || !wfu || !wfd || !w_an || !w_fn || !w_pan || !w_pfn || !w_qn ||
        !w_kn)
        return false;
    for (const basalt::core::WeightRef* r : {w_an, w_fn, w_pan, w_pfn, w_qn, w_kn})
        if (r->kind != basalt::core::WeightKind::F32 || r->data == nullptr) {
            err = "prefill: " + v.name("a norm") + " is not F32 in the arena";
            return false;
        }
    core::QsaState& st = ss.qsa_states[core::attn_state_index(g, l)];
    // a projection through MMQ on the quantized activation `x` (the type of the weight decides the block layout, so a
    // change of type re-quantizes into the same buffer)
    auto proj = [&](const basalt::core::WeightRef* w, const char* suffix, const float* x, int64_t cols,
                    void* xq, int& qtype, float* y, int64_t rows) -> bool {
        const int type = w->native_type;
        if (!w->native_data) { err = "prefill: " + v.name(suffix) + " is not in its GGUF form"; return false; }
        // a Q3_K matrix repacked into the gfx900 planes is read by the native kernel (not by llama.cpp's MMQ)
        if (type == 11 && basalt::kernels::native_q3_k_planes_query(w->native_data)) {
            // one column a call: the plane kernel's multi-column path scales with the columns (measured: ncols 1
            // 160 GB/s, 2 69, 4 45, 8 27), so the weights-once gain is at one column
            constexpr int64_t kColChunk = 1;
            for (int64_t c0 = 0; c0 < T; c0 += kColChunk) {
                const int nc = (int) std::min<int64_t>(kColChunk, T - c0);
                basalt::kernels::native_quantize_q8_1(x + c0 * cols, m.mg_qn, (int) cols, nc, m.cs);
                basalt::kernels::native_mmvq(type, w->native_data, m.mg_qn, y + c0 * rows, (int) cols, (int) rows, nc,
                                             (void*) m.cs);
            }
            return true;
        }
        const bool known = std::any_of(m.mg_loaded.begin(), m.mg_loaded.end(),
                                       [&](const auto& p) { return p.first == type && p.second == (int) rows; });
        if (!known) {
            if (!mmq::fits(type, rows)) {
                err = "prefill: no MMQ tile for " + v.name(suffix) + " (" + basalt::ggml_type_name((uint32_t) type) +
                      ", " + std::to_string(rows) + " rows) on this card";
                return false;
            }
            mmq::load(type, rows);
            m.mg_loaded.emplace_back(type, (int) rows);
        }
        if (qtype != type) {
            mmq::quantize(x, nullptr, xq, type, cols, cols, T, m.cs);
            qtype = type;
        }
        mmq::Product p;
        p.w = w->native_data;
        p.type = type;
        p.w_rows = rows;
        p.w_cols = cols;
        p.expert_bytes = 0;
        p.n = 1;
        p.xq = xq;
        p.bounds = m.mg_bounds_dev;
        p.ids = nullptr;
        p.total_rows = T;
        p.max_rows = T;
        p.dst = y;
        p.ld_dst = rows;
        m.mmq_ctx->run(p, m.cs);
        return true;
    };

    // A q8_1 buffer is only reusable for the SAME activation: every new input resets its type, so the next
    // projection quantizes it (the type alone says nothing about what the buffer holds).
    // ---- the attention sublayer
    m.mg_xq_type = -1;
    basalt::kernels::rms_norm_rows(m.mg_res, (const float*) w_an->data, m.mg_xn, T, E, (float) g.rms_eps, m.cs);
    if (!proj(wq, "attn_q.weight", m.mg_xn, E, m.mg_xq, m.mg_xq_type, m.mg_q, QD) ||
        !proj(wg, "attn_gate.weight", m.mg_xn, E, m.mg_xq, m.mg_xq_type, m.mg_gate, QD) ||
        !proj(wk, "attn_k.weight", m.mg_xn, E, m.mg_xq, m.mg_xq_type, m.mg_k, KD) ||
        !proj(wv, "attn_v.weight", m.mg_xn, E, m.mg_xq, m.mg_xq_type, m.mg_v, KD))
        return false;
    basalt::kernels::RopeSpec rope_spec;
    rope_spec.rot = core::is_global_layer(g, l) ? 0 : (int) g.n_rot;   // a global layer carries no rotary positions
    rope_spec.theta = (float) g.rope_theta;
    rope_spec.consecutive = g.rope_consecutive;
    basalt::kernels::attn_qk_prepare(m.mg_q, m.mg_k, m.mg_v, (const float*) w_qn->data, (const float*) w_kn->data,
                                     (float) g.rms_eps, rope_spec, m.mg_pos_dev, T, (int) g.n_head, (int) g.n_head_kv, m.mg_q,
                                     st.k_pool, st.v_pool, /*cell0=*/p0, m.cs, (int) g.head_dim, /*gated=*/false,
                                     st.max_cells);
    basalt::models::museglimmer::attn_prompt(m.mg_q, st.k_pool, st.v_pool, p0, (int) T, st.max_cells, st.max_cells,
                                             st.page_table, st.page_table, (int) core::qsa_shapes(g).page_size, nullptr,
                                             m.mg_attn, m.cs);
    basalt::models::museglimmer::attn_gate_mul(m.mg_attn, m.mg_gate, T * QD, m.cs);
    m.mg_xq_type = -1;   // input: the gated attention output
    if (!proj(wo, "attn_output.weight", m.mg_attn, QD, m.mg_xq, m.mg_xq_type, m.mg_bo, E)) return false;
    basalt::kernels::rms_norm_rows(m.mg_bo, (const float*) w_pan->data, m.mg_bo, T, E, (float) g.post_eps, m.cs);
    basalt::kernels::add_scaled(m.mg_res, m.mg_bo, nullptr, T * E, m.cs);

    // ---- the feed-forward sublayer (SwiGLU)
    basalt::kernels::rms_norm_rows(m.mg_res, (const float*) w_fn->data, m.mg_xn, T, E, (float) g.rms_eps, m.cs);
    m.mg_xq_type = -1;   // input: the pre-FFN norm
    if (!proj(wfg, "ffn_gate.weight", m.mg_xn, E, m.mg_xq, m.mg_xq_type, m.mg_gu, FFd) ||
        !proj(wfu, "ffn_up.weight", m.mg_xn, E, m.mg_xq, m.mg_xq_type, m.mg_up, FFd))
        return false;
    basalt::kernels::swiglu_scaled(m.mg_gu, m.mg_up, nullptr, nullptr, m.mg_hf, T, FFd, FFd, m.cs);
    m.mg_hq_type = -1;   // input: this layer's SwiGLU rows
    if (!proj(wfd, "ffn_down.weight", m.mg_hf, FFd, m.mg_hq, m.mg_hq_type, m.mg_bo, E)) return false;
    basalt::kernels::rms_norm_rows(m.mg_bo, (const float*) w_pfn->data, m.mg_bo, T, E, (float) g.post_eps, m.cs);
    basalt::kernels::add_scaled(m.mg_res, m.mg_bo, nullptr, T * E, m.cs);
    return true;
}

}  // namespace basalt::models::museglimmer::prefill
