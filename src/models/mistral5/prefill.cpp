// src/models/mistral5/prefill.cpp - the batched prompt chunk (T tokens): the projections through qwen4exp's prompt
// GEMM (mistral5_gemm), the layer math through the T-token kernels of kernels/prefill_ops.cu, the routed experts
// grouped by expert: their blobs streamed into a VRAM staging ring and multiplied by iq_mmvq with one column a
// routed row (so one blob read serves every row that routes to it).
#include "models/mistral5/engine.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "models/mistral5/kernels/ops.hpp"
#include "basalt/models/mistral5/prefill/gemm.hpp"
#include "basalt/models/qwen4exp/kernels/native_gdn_preprocess.hpp"
// the fork's gfx900 DeltaProduct helpers (see engine.cpp for the same reuse)
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/kernels/native_gdn.hpp"
#include "basalt/models/qwen4exp/kernels/native_gr_norm.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>

namespace basalt::models::mistral5 {

struct Engine::PrefillCtx {
    int64_t T_cap = 0;
    void* base = nullptr;
    size_t used = 0;
    float *streams, *sum, *cur, *shortcut, *update, *qkv, *mixed, *q, *k, *vpad, *beta, *alpha, *gate, *gdpout, *gated,
        *gdpnorm, *qv, *attn, *krow, *vrow, *kw, *ki, *qidx, *wraw, *ffn, *ffn2, *latent, *comb, *rlogit, *rw,
        *gathered, *yexp, *logits;
    int32_t* rids;
    int32_t* gids;
    float* gweights;
    uint16_t* x16;
    void* gemm_scratch = nullptr;
    void* xq = nullptr;
    void* stage = nullptr;          ///< one expert blob staged (the largest)
    static constexpr int kRing = 32;   ///< staging ring slots, H2D on a second stream overlapping the compute
    void* ring = nullptr;           ///< kRing x the largest blob
    int64_t ring_blob = 0;
    void* copy_stream = nullptr;
    void* ev_ready[kRing] = {nullptr};
    void* ev_done[kRing] = {nullptr};
    basalt::prefill::Gemm gemm;
    std::vector<uint8_t> h_act;     ///< host: quantized latents for the CPU misses
    std::vector<float> h_out;       ///< host: their outputs
    std::vector<float> h_latent;    ///< host copy of the chunk's latent
    std::vector<int32_t> h_ids;     ///< host copy of the chunk's routing
    std::vector<float> h_w;
    std::vector<int32_t> h_gids;    ///< the staged copy's host sources (must outlive the async copy)
    std::vector<float> h_gweights;
};

namespace {

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return false;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return true;
}

constexpr int kF32 = 0;
constexpr int64_t kPrefillCap = 512;
constexpr int64_t kExpChunk = 8;   ///< iq_mmvq's column tile for the grouped experts

inline float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }

}  // namespace

bool Engine::prefill_tokens(SessionState& s, const int32_t* tokens, int64_t T, int64_t pos0, std::string& err) {
    const Geometry& g = *g_;
    const int64_t E = g.n_embd, ns = g.n_stream, C = g.gdp_head * (g.gdp_d + g.gdp_r * (g.gdp_d + g.gdp_v));
    const int64_t h = g.gdp_head, d = g.gdp_d, v = g.gdp_v, r = g.gdp_r;
    const int64_t nh = g.n_head, hd = g.head_dim, L = g.latent, F = g.n_ff_exp, Fd = g.n_ff_dense;
    auto S = (cudaStream_t) stream_;
    if (T <= 0) return true;
    if (T > kPrefillCap) T = kPrefillCap;

    // ---- the workspace, once
    if (pf_ == nullptr) {
        pf_ = new PrefillCtx();
        pf_->T_cap = kPrefillCap;
        const int64_t Tcap = kPrefillCap;
        const size_t bytes = (size_t) 400 << 20;
        if (cudaMalloc(&pf_->base, bytes) != cudaSuccess) {
            err = "mistral5: prefill workspace allocation";
            return false;
        }
        char* b = (char*) pf_->base;
        size_t off = 0;
        auto take = [&](size_t n) -> float* {
            off = (off + 255) / 256 * 256;
            float* p = (float*) (b + off);
            off += n;
            return p;
        };
        auto fsz = [&](int64_t n) { return (size_t) n * 4; };
        pf_->streams = take(fsz(Tcap * ns * E));
        pf_->sum = take(fsz(Tcap * E));
        pf_->cur = take(fsz(Tcap * E));
        pf_->shortcut = take(fsz(Tcap * E));
        pf_->update = take(fsz(Tcap * E));
        pf_->qkv = take(fsz(Tcap * C));
        pf_->mixed = take(fsz(Tcap * C));
        pf_->q = take(fsz(Tcap * h * d));
        pf_->k = take(fsz(Tcap * r * h * d));
        pf_->vpad = take(fsz(Tcap * r * h * d));
        pf_->beta = take(fsz(Tcap * h * r));
        pf_->alpha = take(fsz(Tcap * h));
        pf_->gate = take(fsz(Tcap * h));
        pf_->gdpout = take(fsz(Tcap * h * d));
        pf_->gated = take(fsz(Tcap * h * v));
        pf_->gdpnorm = take(fsz(Tcap * h * v));
        pf_->qv = take(fsz(Tcap * nh * hd));
        pf_->attn = take(fsz(Tcap * nh * hd));
        pf_->krow = take(fsz(Tcap * hd));
        pf_->vrow = take(fsz(Tcap * hd));
        pf_->kw = take(fsz(Tcap * g.idx_dim));
        pf_->ki = take(fsz(Tcap * g.idx_dim));
        pf_->qidx = take(fsz(Tcap * g.idx_head * g.idx_dim));
        pf_->wraw = take(fsz(Tcap * g.idx_head));
        const int64_t widest = Fd > F ? Fd : F;
        pf_->ffn = take(fsz(Tcap * widest));
        pf_->ffn2 = take(fsz(Tcap * widest));
        pf_->latent = take(fsz(Tcap * L));
        pf_->comb = take(fsz(Tcap * L));
        pf_->rlogit = take(fsz(Tcap * g.n_expert));
        pf_->rw = take(fsz(Tcap * g.n_expert_used));
        pf_->rids = (int32_t*) take(fsz(Tcap * g.n_expert_used));
        pf_->gids = (int32_t*) take(fsz(Tcap * g.n_expert_used * 2 + 64));
        pf_->gweights = take(fsz(Tcap * g.n_expert_used * 2 + 64));
        pf_->gathered = take(fsz(Tcap * L));
        pf_->yexp = take(fsz(Tcap * L));
        pf_->logits = take(fsz(g.n_vocab));
        pf_->x16 = (uint16_t*) take((size_t) Tcap * (Fd > E ? Fd : E) * 2 + 512);
        pf_->gemm_scratch = (void*) take((size_t) 8 << 20);
        pf_->xq = (void*) take((size_t) 8 * ((F / 32) + 1) * 36 + 4096);
        pf_->stage = (void*) take((size_t) 4 << 20);
        pf_->ring_blob = (int64_t) kernels::cpu::expert_layout().max_blob;
        pf_->ring = (void*) take((size_t) PrefillCtx::kRing * (size_t) pf_->ring_blob);
        cudaStreamCreateWithFlags((cudaStream_t*) &pf_->copy_stream, cudaStreamNonBlocking);
        for (int i = 0; i < PrefillCtx::kRing; ++i) {
            cudaEventCreateWithFlags((cudaEvent_t*) &pf_->ev_ready[i], cudaEventDisableTiming);
            cudaEventCreateWithFlags((cudaEvent_t*) &pf_->ev_done[i], cudaEventDisableTiming);
            cudaEventRecord((cudaEvent_t) pf_->ev_done[i], (cudaStream_t) stream_);
        }
        if (!pf_->gemm.init((void*) stream_, (int64_t) ((size_t) 8 << 20) / 2, err)) return false;
    }
    PrefillCtx& P = *pf_;

    // ---- embeddings: streams[t][s] = emb[tok] (replicated)
    {
        std::vector<float> host((size_t) T * ns * E, 0.f);
        const TRef tr = t("token_embd.weight");
        const size_t rb = cpu::row_bytes_of(tr.type, tr.ne0);
        std::vector<uint8_t> raw(rb);
        for (int64_t tt = 0; tt < T; ++tt) {
            if (!embed_row(tokens[tt], err)) return false;
            if (ck(cudaMemcpy(raw.data(), (const char*) tr.ptr + (size_t) tokens[tt] * rb, rb, cudaMemcpyDeviceToHost),
                   "prefill emb", err))
                return false;
            if (tr.type == kF32) {
                std::memcpy(&host[(size_t) tt * ns * E], raw.data(), (size_t) E * 4);
            } else {
                const ggml_type_traits* tt2 = ggml_get_type_traits((ggml_type) tr.type);
                if (!tt2 || !tt2->to_float) {
                    err = "mistral5: no dequantizer for token_embd";
                    return false;
                }
                tt2->to_float(raw.data(), &host[(size_t) tt * ns * E], tr.ne0);
            }
            for (int64_t ss = 1; ss < ns; ++ss)
                std::memcpy(&host[(size_t) (tt * ns + ss) * E], &host[(size_t) (tt * ns) * E], (size_t) E * 4);
        }
        if (ck(cudaMemcpyAsync(P.streams, host.data(), (size_t) T * ns * E * 4, cudaMemcpyHostToDevice, S),
               "prefill streams", err))
            return false;
    }

    for (int64_t l = 0; l < g.n_block; ++l) {
        const Block& blk = pack_->blocks[(size_t) l];
        const std::string pre = "blk." + std::to_string(l) + ".";
        stream_read_rows(P.sum, P.streams, f(pre + "hc_attn_read.weight"), T, E, (int) ns, stream_);
        kernels::rms_norm_rows(P.sum, f(pre + "attn_norm.weight"), P.cur, T, E, g.rms_eps, stream_);
        if (blk.ffn == Ffn::Moe) {
            stream_read_rows(P.sum, P.streams, f(pre + "hc_moe_read.weight"), T, E, (int) ns, stream_);
            kernels::rms_norm_rows(P.sum, f(pre + "ffn_pre_exp_norm.weight"), P.shortcut, T, E, g.rms_eps, stream_);
        }
        if (blk.mixer == Mixer::Gdp) {
            // ---- projections (q, k, v in one row-major qkv layout, stride C)
            kernels::f32_to_f16_bulk(P.cur, P.x16, T * E, stream_);
            const TRef wq = t(pre + "attn_q.weight"), wk = t(pre + "attn_k.weight"), wv = t(pre + "attn_v.weight");
            P.gemm.native(P.x16, wq.type, wq.ptr, P.qkv, T, h * d, E, C);
            P.gemm.native(P.x16, wk.type, wk.ptr, P.qkv + h * d, T, h * d * r, E, C);
            P.gemm.native(P.x16, wv.type, wv.ptr, P.qkv + h * d * (1 + r), T, h * v * r, E, C);
            const TRef wb = t(pre + "ssm_beta.weight"), wa = t(pre + "ssm_alpha.weight"),
                        wg = t(pre + "attn_gate.weight");
            P.gemm.native(P.x16, wb.type, wb.ptr, P.beta, T, h * r, E);
            P.gemm.native(P.x16, wa.type, wa.ptr, P.alpha, T, h, E);
            P.gemm.native(P.x16, wg.type, wg.ptr, P.gated, T, h * v, E);
            float* history = s.conv + (size_t) gdp_slot_[(size_t) l] * (size_t) C * 3;
            gdp_conv_rows(history, P.qkv, f(pre + "ssm_conv1d.weight"), P.mixed, T, C, stream_);
            gdp_unpack_rows(P.mixed, P.q, P.k, P.vpad, T, h, d, v, r, stream_);
            kernels::native_gdn_l2_norm(P.q, T * h, d, 1e-6f, stream_);
            kernels::native_gdn_l2_norm(P.k, T * r * h, d, 1e-6f, stream_);
            kernels::native_gdn_beta_gate(P.beta, T * h * r, stream_);
            gdp_gate_rows(P.alpha, f(pre + "ssm_dt.bias"), f(pre + "ssm_a.weight"), P.gate, T, h, stream_);
            float* state = s.gdn + (size_t) gdp_slot_[(size_t) l] * (size_t) h * d * d;
            gdp_scan_rows(state, P.q, P.k, P.vpad, P.gate, P.beta, P.gdpout, T, h, d, v, r, stream_);
            gdp_out_norm_rows(P.gdpout, P.gated, f(pre + "ssm_norm.weight"), P.gdpnorm, T, h, v, g.rms_eps, stream_);
            kernels::f32_to_f16_bulk(P.gdpnorm, P.x16, T * h * v, stream_);
            const TRef wo = t(pre + "attn_output.weight");
            P.gemm.native(P.x16, wo.type, wo.ptr, P.update, T, E, h * v);
        } else {
            kernels::f32_to_f16_bulk(P.cur, P.x16, T * E, stream_);
            const TRef wq = t(pre + "attn_q.weight"), wk = t(pre + "attn_k.weight"), wv = t(pre + "attn_v.weight");
            P.gemm.native(P.x16, wq.type, wq.ptr, P.qv, T, nh * hd, E);
            P.gemm.native(P.x16, wk.type, wk.ptr, P.krow, T, hd, E);
            P.gemm.native(P.x16, wv.type, wv.ptr, P.vrow, T, hd, E);
            const TRef wik = t(pre + "indexer.attn_k.weight");
            P.gemm.native(P.x16, wik.type, wik.ptr, P.kw, T, g.idx_dim, E);
            layernorm_rows(P.kw, f(pre + "indexer.k_norm.weight"), f(pre + "indexer.k_norm.bias"), P.ki, T, g.idx_dim,
                           g.idx_eps, stream_);
            float* kc = s.kcache + ((size_t) attn_slot_[(size_t) l] * (size_t) s.max_ctx) * (size_t) hd;
            float* vc = s.vcache + ((size_t) attn_slot_[(size_t) l] * (size_t) s.max_ctx) * (size_t) hd;
            float* ik = s.idxk + ((size_t) attn_slot_[(size_t) l] * (size_t) s.max_ctx) * (size_t) g.idx_dim;
            cudaMemcpyAsync(kc + (size_t) pos0 * hd, P.krow, (size_t) T * hd * 4, cudaMemcpyDeviceToDevice, S);
            cudaMemcpyAsync(vc + (size_t) pos0 * hd, P.vrow, (size_t) T * hd * 4, cudaMemcpyDeviceToDevice, S);
            cudaMemcpyAsync(ik + (size_t) pos0 * g.idx_dim, P.ki, (size_t) T * g.idx_dim * 4, cudaMemcpyDeviceToDevice,
                            S);
            sdsa_attend_rows(P.qv, kc, vc, pos0 + T, pos0, nullptr, 0, P.attn, T, (int) nh, (int) hd,
                             1.f / std::sqrt((float) hd), stream_);
            kernels::f32_to_f16_bulk(P.attn, P.x16, T * nh * hd, stream_);
            const TRef wo = t(pre + "attn_output.weight");
            P.gemm.native(P.x16, wo.type, wo.ptr, P.update, T, E, nh * hd);
        }
        stream_write_rows(P.streams, f(pre + "hc_attn_mix.weight"), f(pre + "hc_attn_write.weight"), P.update, T, E,
                          (int) ns, stream_);

        if (blk.ffn != Ffn::None) {
            stream_read_rows(P.sum, P.streams, f(pre + "hc_ffn_read.weight"), T, E, (int) ns, stream_);
            kernels::rms_norm_rows(P.sum, f(pre + "ffn_norm.weight"), P.cur, T, E, g.rms_eps, stream_);
            if (blk.ffn == Ffn::Dense) {
                kernels::f32_to_f16_bulk(P.cur, P.x16, T * E, stream_);
                const TRef wu = t(pre + "ffn_up.weight"), wd = t(pre + "ffn_down.weight");
                P.gemm.native(P.x16, wu.type, wu.ptr, P.ffn, T, Fd, E);
                relu2(P.ffn, P.ffn2, T * Fd, g.relu_cap, stream_);
                kernels::f32_to_f16_bulk(P.ffn2, P.x16, T * Fd, stream_);
                P.gemm.native(P.x16, wd.type, wd.ptr, P.update, T, E, Fd);
            } else {
                kernels::f32_rows_dot(P.shortcut, f(pre + "ffn_gate_inp.weight"), P.rlogit, T, g.n_expert, E, stream_);
                router_sigmoid_topk_rows(P.rlogit, f(pre + "exp_probs_b.bias"), P.rids, P.rw, T, (int) g.n_expert,
                                         (int) g.n_expert_used, g.expert_scale, stream_);
                kernels::f32_to_f16_bulk(P.shortcut, P.x16, T * E, stream_);
                const TRef wld = t(pre + "ffn_latent_down.weight");
                P.gemm.native(P.x16, wld.type, wld.ptr, P.latent, T, L, E);
                cudaMemsetAsync(P.comb, 0, (size_t) T * L * 4, S);
                // ---- routed experts grouped by expert
                P.h_latent.resize((size_t) T * L);
                P.h_ids.resize((size_t) T * g.n_expert_used);
                P.h_w.resize((size_t) T * g.n_expert_used);
                cudaMemcpyAsync(P.h_latent.data(), P.latent, (size_t) T * L * 4, cudaMemcpyDeviceToHost, S);
                cudaMemcpyAsync(P.h_ids.data(), P.rids, (size_t) T * g.n_expert_used * 4, cudaMemcpyDeviceToHost, S);
                cudaMemcpyAsync(P.h_w.data(), P.rw, (size_t) T * g.n_expert_used * 4, cudaMemcpyDeviceToHost, S);
                if (ck(cudaStreamSynchronize(S), "prefill moe sync", err)) return false;
                const kernels::cpu::NativeFmt& fmt = kernels::cpu::expert_layout().fmt[(size_t) l];
                // group the (t, j) slots by expert on the host, then ONE upload of the sorted row ids and weights:
                // every expert's rows are a contiguous slice, so the per-expert loop copies nothing and never syncs
                const int64_t K = g.n_expert_used;
                std::vector<int32_t> order((size_t) (T * K));
                for (int64_t i = 0; i < T * K; ++i) order[(size_t) i] = (int32_t) i;
                std::sort(order.begin(), order.end(), [&](int32_t a, int32_t b) {
                    const int32_t ea = P.h_ids[(size_t) a], eb = P.h_ids[(size_t) b];
                    return ea != eb ? ea < eb : a < b;
                });
                P.h_gids.resize((size_t) (T * K));
                P.h_gweights.resize((size_t) (T * K));
                for (int64_t i = 0; i < T * K; ++i) {
                    P.h_gids[(size_t) i] = order[(size_t) i] / (int32_t) K;
                    P.h_gweights[(size_t) i] = P.h_w[(size_t) order[(size_t) i]];
                }
                if (ck(cudaMemcpyAsync(P.gids, P.h_gids.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, S),
                       "prefill gids", err))
                    return false;
                if (ck(cudaMemcpyAsync(P.gweights, P.h_gweights.data(), (size_t) T * K * 4, cudaMemcpyHostToDevice, S),
                       "prefill gw", err))
                    return false;
                // the distinct experts of the layer, in the order the sorted slots give
                struct Grp { int32_t e; int64_t at, to; };
                std::vector<Grp> groups;
                for (int64_t at = 0; at < T * K;) {
                    const int32_t e = P.h_ids[(size_t) order[(size_t) at]];
                    int64_t to = at;
                    while (to < T * K && P.h_ids[(size_t) order[(size_t) to]] == e) ++to;
                    groups.push_back({e, at, to});
                    at = to;
                }
                auto cstream = (cudaStream_t) P.copy_stream;
                // producer: copies the next expert's blob into its ring slot (a VRAM slot needs none)
                int64_t copied = 0;
                auto pump = [&](int64_t upto) {
                    for (; copied < upto && copied < (int64_t) groups.size(); ++copied) {
                        const Grp& gp = groups[(size_t) copied];
                        if (cache_.valid() && cache_.slot_of(l, gp.e) >= 0) continue;
                        const uint8_t* blob = blob_of(l, gp.e);
                        if (!blob) continue;
                        const int r = (int) (copied % PrefillCtx::kRing);
                        cudaStreamWaitEvent(cstream, (cudaEvent_t) P.ev_done[r], 0);
                        cudaMemcpyAsync((char*) P.ring + (size_t) r * (size_t) P.ring_blob, blob,
                                        (size_t) P.ring_blob, cudaMemcpyHostToDevice, cstream);
                        cudaEventRecord((cudaEvent_t) P.ev_ready[r], cstream);
                    }
                };
                constexpr int64_t kAhead = 8;
                pump(kAhead);
                for (int64_t gi = 0; gi < (int64_t) groups.size(); ++gi) {
                    pump(gi + 1 + kAhead);
                    const Grp& gp = groups[(size_t) gi];
                    const int32_t slot = cache_.valid() ? cache_.slot_of(l, gp.e) : -1;
                    const uint8_t* dev = nullptr;
                    int r = -1;
                    if (slot >= 0) {
                        dev = cache_.device_slot(slot);
                    } else {
                        if (!blob_of(l, gp.e)) {
                            err = "mistral5: no blob for block " + std::to_string(l) + " expert " +
                                  std::to_string(gp.e);
                            return false;
                        }
                        r = (int) (gi % PrefillCtx::kRing);
                        dev = (const uint8_t*) P.ring + (size_t) r * (size_t) P.ring_blob;
                        cudaStreamWaitEvent(S, (cudaEvent_t) P.ev_ready[r], 0);
                    }
                    for (int64_t a = gp.at; a < gp.to; a += kExpChunk) {
                        const int64_t cn = std::min<int64_t>(kExpChunk, gp.to - a);
                        const int32_t* gid = P.gids + a;
                        const float* gw = P.gweights + a;
                        gather_rows(P.gathered, P.latent, gid, cn, L, stream_);
                        kernels::quantize_q8_1_rows(P.gathered, cn, L, P.xq, stream_);
                        kernels::iq_mmvq(fmt.up_type, dev + fmt.up_off, P.xq, P.ffn, (int) L, (int) F, (int) cn,
                                         stream_);
                        relu2(P.ffn, P.ffn2, cn * F, g.relu_cap, stream_);
                        kernels::quantize_q8_1_rows(P.ffn2, cn, F, P.xq, stream_);
                        kernels::iq_mmvq(fmt.d_type, dev + fmt.down_off, P.xq, P.yexp, (int) F, (int) L, (int) cn,
                                         stream_);
                        scatter_add_rows(P.comb, P.yexp, gid, gw, cn, L, stream_);
                    }
                    if (r >= 0) cudaEventRecord((cudaEvent_t) P.ev_done[r], S);
                }
                kernels::native_gr_rms_norm_weighted(P.comb, f(pre + "ffn_routed_norm.weight"), P.latent, (int) L, (int) T,
                                                    g.rms_eps, stream_);
                kernels::f32_to_f16_bulk(P.latent, P.x16, T * L, stream_);
                const TRef wlu = t(pre + "ffn_latent_up.weight");
                P.gemm.native(P.x16, wlu.type, wlu.ptr, P.update, T, E, L);
                // shared expert on the FFN read
                kernels::f32_to_f16_bulk(P.cur, P.x16, T * E, stream_);
                const TRef wsu = t(pre + "ffn_up_shexp.weight"), wsd = t(pre + "ffn_down_shexp.weight");
                P.gemm.native(P.x16, wsu.type, wsu.ptr, P.ffn, T, F, E);
                relu2(P.ffn, P.ffn2, T * F, g.relu_cap, stream_);
                kernels::f32_to_f16_bulk(P.ffn2, P.x16, T * F, stream_);
                P.gemm.native(P.x16, wsd.type, wsd.ptr, P.ffn, T, E, F);
                kernels::add_inplace(P.update, P.ffn, T * E, stream_);
            }
            stream_write_rows(P.streams, f(pre + "hc_ffn_mix.weight"), f(pre + "hc_ffn_write.weight"), P.update, T, E,
                              (int) ns, stream_);
        }
        if (!err.empty()) return false;
    }
    return true;
}

}  // namespace basalt::models::mistral5
