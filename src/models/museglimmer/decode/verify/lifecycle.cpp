#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "basalt/core/device_copy.hpp"
#include "common.hpp"
#include "basalt/models/museglimmer/kernels/attn.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/museglimmer/decode/verify.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/museglimmer/decode/native_head.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/museglimmer/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/museglimmer/kernels/fused_gr.hpp"
#include "basalt/models/museglimmer/kernels/mid_chain.hpp"
#include "basalt/models/museglimmer/kernels/hc_fused.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/models/museglimmer/kernels/ngram.hpp"
#include "basalt/models/museglimmer/kernels/qsa.hpp"
#include "basalt/models/museglimmer/kernels/qsa_decode_attn.hpp"
#include "basalt/models/museglimmer/kernels/q6k_head.hpp"
#include "basalt/models/museglimmer/kernels/q80_vhead.hpp"
#include "basalt/models/museglimmer/kernels/s2_expert_grouped.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/museglimmer/kernels/verify_kernels.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

namespace basalt::models::museglimmer::core {
using namespace verify_detail;

Verifier::~Verifier() {
    const Verifier* self = this;
    g_diag_verifier.compare_exchange_strong(self, nullptr);
    for (auto& slot : g_live) {
        Verifier* me = this;
        slot.compare_exchange_strong(me, nullptr);
    }
    if (cs_) hip_check_log(hipStreamSynchronize(cs_), "hipStreamSynchronize");
    if (cm_) hip_check_log(hipStreamSynchronize(cm_), "hipStreamSynchronize");
    if (sh_cs_) hip_check_log(hipStreamSynchronize(sh_cs_), "hipStreamSynchronize");
    if (sh_hi_) hip_check_log(hipStreamSynchronize(sh_hi_), "hipStreamSynchronize");
    if (sh_hi2_) hip_check_log(hipStreamSynchronize(sh_hi2_), "hipStreamSynchronize");
    if (ring_hi_) hip_check_log(hipStreamSynchronize(ring_hi_), "hipStreamSynchronize");
    for (hipStream_t q : qs_)
        if (q) hip_check_log(hipStreamSynchronize(q), "hipStreamSynchronize");
    dm_free();
    for (auto& e : exec_)
        if (e) hip_check_log(hipGraphExecDestroy(e), "hipGraphExecDestroy");
    for (auto& e : exec_nr_)
        if (e) hip_check_log(hipGraphExecDestroy(e), "hipGraphExecDestroy");
    if (commit_exec_) hip_check_log(hipGraphExecDestroy(commit_exec_), "hipGraphExecDestroy");
    for (auto& kv : solo_sets_) {
        for (auto& e : kv.second.exec)
            if (e) hip_check_log(hipGraphExecDestroy(e), "hipGraphExecDestroy");
        for (auto& e : kv.second.exec_nr)
            if (e) hip_check_log(hipGraphExecDestroy(e), "hipGraphExecDestroy");
        if (kv.second.commit) hip_check_log(hipGraphExecDestroy(kv.second.commit), "hipGraphExecDestroy");
    }
    for (auto& kv : exec_bm_)
        if (kv.second) hip_check_log(hipGraphExecDestroy(kv.second), "hipGraphExecDestroy");
    for (auto& kv : commit_bm_)
        if (kv.second) hip_check_log(hipGraphExecDestroy(kv.second), "hipGraphExecDestroy");
    for (auto& kv : dense_graphs_) {
        if (kv.second.inputs) hip_check_log(hipGraphExecDestroy(kv.second.inputs), "hipGraphExecDestroy");
        for (hipGraphExec_t exec : kv.second.layers)
            if (exec) hip_check_log(hipGraphExecDestroy(exec), "hipGraphExecDestroy");
        if (kv.second.head) hip_check_log(hipGraphExecDestroy(kv.second.head), "hipGraphExecDestroy");
    }
    if (arena_b_) hip_check_log(hipFree(arena_b_), "hipFree");
    if (logit_bias_device_) hip_check_log(hipFree(logit_bias_device_), "hipFree");
    if (row_bias_device_) hip_check_log(hipFree(row_bias_device_), "hipFree");
    if (lp_buf_) hip_check_log(hipFree(lp_buf_), "hipFree");
    if (h_commitb_) hip_check_log(hipFreeHost(h_commitb_), "hipFreeHost");
    if (h_segb_) hip_check_log(hipFreeHost(h_segb_), "hipFreeHost");
    if (h_qseg_) hip_check_log(hipFreeHost(h_qseg_), "hipFreeHost");
    if (cs_) hip_check_log(hipStreamDestroy(cs_), "hipStreamDestroy");
    if (cm_) hip_check_log(hipStreamDestroy(cm_), "hipStreamDestroy");
    if (ev_commit_go_) hip_check_log(hipEventDestroy(ev_commit_go_), "hipEventDestroy");
    if (commit_ctl_) hip_check_log(hipFree(commit_ctl_), "hipFree");
    if (lz_s_) hip_check_log(hipStreamDestroy(lz_s_), "hipStreamDestroy");
    if (lz_fork_) hip_check_log(hipEventDestroy(lz_fork_), "hipEventDestroy");
    if (lz_join_) hip_check_log(hipEventDestroy(lz_join_), "hipEventDestroy");
    if (sh_cs_) hip_check_log(hipStreamDestroy(sh_cs_), "hipStreamDestroy");
    if (sh_hi_) hip_check_log(hipStreamDestroy(sh_hi_), "hipStreamDestroy");
    if (sh_hi2_) hip_check_log(hipStreamDestroy(sh_hi2_), "hipStreamDestroy");
    if (ev_sh2_) hip_check_log(hipEventDestroy(ev_sh2_), "hipEventDestroy");
    if (ring_hi_) hip_check_log(hipStreamDestroy(ring_hi_), "hipStreamDestroy");
    if (ple_s_) hip_check_log(hipStreamDestroy(ple_s_), "hipStreamDestroy");
    if (ev_ple_fork_) hip_check_log(hipEventDestroy(ev_ple_fork_), "hipEventDestroy");
    if (ev_ple_join_) hip_check_log(hipEventDestroy(ev_ple_join_), "hipEventDestroy");
    for (hipStream_t q : qs_)
        if (q) hip_check_log(hipStreamDestroy(q), "hipStreamDestroy");
    for (hipEvent_t e : qev_)
        if (e) hip_check_log(hipEventDestroy(e), "hipEventDestroy");
    if (ev_ring_) hip_check_log(hipEventDestroy(ev_ring_), "hipEventDestroy");
    if (ev_ring_join_) hip_check_log(hipEventDestroy(ev_ring_join_), "hipEventDestroy");
    if (commit_done_) hip_check_log(hipEventDestroy(commit_done_), "hipEventDestroy");
    if (ev_fork_) hip_check_log(hipEventDestroy(ev_fork_), "hipEventDestroy");
    if (ev_join_) hip_check_log(hipEventDestroy(ev_join_), "hipEventDestroy");
    if (target_taps_) hip_check_log(hipFree(target_taps_), "hipFree");
    if (arena_) hip_check_log(hipFree(arena_), "hipFree");
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_commit_, h_ple_, h_out_, h_x_, h_ids_, h_seq_, h_flag_, h_ymiss_, h_pend_,
                     h_flagA_, h_plan_, h_flagB_, h_q_, h_qp_, h_top_, h_head_from_};
    for (void* h : hosts)
        if (h) hip_check_log(hipFreeHost(h), "hipFreeHost");
}

bool Verifier::init(const WeightTable& wt, const ModelGeometry& g, SessionState& ss, const VerifyHits& hits,
                    const NativeHead* head, int max_t, std::string& err) {
    g_diag_verifier.store(this);
    diag_verify_fn().store(&diag_active_verifier);
    for (auto& slot : g_live) {
        Verifier* none = nullptr;
        if (slot.load() == this || slot.compare_exchange_strong(none, this)) break;
    }
    release_gpu_fn().store(&release_live_verifiers);
    hip_check_log(hipGetDevice(&device_), "hipGetDevice");   // a layer split's stage on another GPU: its streams, graphs and buffers live there
    // a dense model (Muse Glimmer) has no hyper-connections, GDN, QSA indexer or experts
    const bool dense = g.dense();
    if (!dense) {
        basalt::models::museglimmer::kernels::fused_gr_check();   // once per card: which bitwise-equal hyper-connection read runs there
        basalt::models::museglimmer::kernels::hc_fused_init();
        basalt::models::museglimmer::kernels::mid_chain_init();
    }
    basalt::kernels::wait_abort_init();
    wt_ = &wt;
    g_ = &g;
    ss_ = &ss;
    hits_ = hits;
    head_ = head;
    max_t_ = max_t;
    sampling_.greedy = true;      // a fresh verifier samples greedily until set_sampling says otherwise
    sampling_.temperature = 0.0f;
    if (max_t < 2 || max_t > basalt::models::museglimmer::kernels::kVerifyMaxT || max_t > basalt::kernels::cpu::MAXT) {
        err = "verify: the window must hold 2.." + std::to_string(basalt::models::museglimmer::kernels::kVerifyMaxT) + " tokens";
        return false;
    }
    if (!dense && (hits.d_res == nullptr || hits.cache_base == nullptr || hits.blob <= 0)) {
        err = "verify: needs the profile-filled VRAM expert tier (the model file's profile and --expert-cache); with "
              "--expert-cache auto, no VRAM was left for it - the 'no VRAM is left for the expert cache' line above "
              "says how much is short and what makes room (a smaller --max-context, --kv q4_0, a smaller draft vocabulary, "
              "images on the CPU)";
        return false;
    }
    std::string why;
    if (!dense && !layer_verify_compatible(why)) {
        err = "verify: " + why + " (the verify window reproduces the default native decode path)";
        return false;
    }
    if (!dense && (!basalt::models::museglimmer::kernels::fused_gr_supported(g.n_embd, g.hc, g.hc_lr) || ss.k != g.n_expert_used ||
                   g.ssm_state_size != 128 || g.ssm_d_conv != 4)) {
        err = "verify: geometry differs from the artifact's";
        return false;
    }
    if (le_ < 0) le_ = g.n_layers;
    if (lb_ < 0 || lb_ >= le_ || le_ > g.n_layers || (lb_ > 0 && hand_in_ == nullptr) ||
        (le_ < g.n_layers && hand_out_ == nullptr)) {
        err = "verify: the stage's layer range or its hand-off buffers are wrong";
        return false;
    }
    const WeightRef* wo = wt.find("output.weight");
    if (wo == nullptr) { err = "verify: output.weight is missing"; return false; }
    n_vocab_ = wo->ne1;

    const basalt::models::museglimmer::kernels::QsaShapes s = shapes_of(g);
    cap_ = basalt::models::museglimmer::kernels::qsa_selection_width(basalt::models::museglimmer::kernels::kTopkMaxCells, s);
    max_blocks_ = ss.qsa_states[ss.qsa_primary()].max_cells / s.idx_block + 2;
    attn_scratch_floats_ = dense ? 0 : (int64_t) basalt::models::museglimmer::kernels::qsa_decode_attn_scratch_floats(cap_, s);

    const uint64_t T = (uint64_t) max_t, N = (uint64_t) g.n_embd, HC = (uint64_t) g.hc, K = (uint64_t) ss.k;
    const uint64_t C = (uint64_t) g.ssm_conv_channels, ZV = (uint64_t) g.ssm_value_dim, HV = (uint64_t) g.ssm_v_heads;
    const uint64_t NH = (uint64_t) g.n_head, HD = (uint64_t) g.head_dim, NKV = (uint64_t) g.n_head_kv;
    const uint64_t IQ = (uint64_t) g.idx_q_heads, ID = (uint64_t) g.idx_key_dim;
    const uint64_t nG = (uint64_t) g.n_gdn_layers(), nQ = (uint64_t) g.n_qsa_layers();
    const uint64_t HS = (uint64_t) basalt::models::museglimmer::kernels::NG_HIST * basalt::models::museglimmer::kernels::ple_hc_dim();
    const uint64_t TS = (uint64_t) (s.idx_block - 1) * ID;
    // the widest projection INPUT the window quantizes: a dense model's down projection reads n_ff values
    const int max_in = (int) std::max<uint64_t>({std::max<uint64_t>(N, ZV), (uint64_t) (NH * HD),
                                                  g.dense() ? (uint64_t) g.n_ff : 0ull});

    // ---- mapped staging
    bool ok = mapped(T * 4, (void**) &h_tok_, (void**) &m_tok_) &&
              mapped(T * basalt::models::museglimmer::kernels::kStepCount * 4, (void**) &h_step_, (void**) &m_step_) &&
              mapped(T * (NH + NKV + IQ) * 4, (void**) &h_pos_, (void**) &m_pos_) &&
              mapped((2 + T) * 4 + 16, (void**) &h_commit_, (void**) &m_commit_) &&
              mapped(64, (void**) &h_pend_, (void**) &m_pend_) &&
              mapped(T * N * 4, (void**) &h_ple_, (void**) &m_ple_) &&
              mapped(T * 4 + 16, (void**) &h_out_, (void**) &m_out_) &&
              mapped(T * 4 + 16, (void**) &h_q_, (void**) &m_q_) &&
              mapped(T * 4 + 16, (void**) &h_qp_, (void**) &m_qp_) &&
              mapped(T * kTopIds * 4 + 16, (void**) &h_top_, (void**) &m_top_) &&
              mapped(T * N * 4, (void**) &h_x_, (void**) &m_x_) &&
              mapped(T * K * 4, (void**) &h_ids_, (void**) &m_ids_) &&
              mapped(64, (void**) &h_seq_, (void**) &m_seq_) &&
              mapped(64, (void**) &h_flag_, (void**) &m_flag_) &&
              mapped(64, (void**) &h_flagA_, (void**) &m_flagA_) &&
              mapped(64, (void**) &h_flagB_, (void**) &m_flagB_) &&
              mapped(64, (void**) &h_plan_err_, (void**) &m_plan_err_) &&
              mapped(64, (void**) &h_head_from_, (void**) &m_head_from_) &&
              mapped(T * K * N * 4, (void**) &h_ymiss_, (void**) &m_ymiss_);
    if (!ok) { err = "verify: mapped staging allocation failed"; return false; }
    // the GPU plan: counts(4) | start(cap+1) | dst(cap) | tok(cap) | pad | ptr(cap u64) | ptr2(cap u64) | start2(cap+1)
    {
        const int64_t cap = (int64_t) (T * K);
        const int64_t i32 = 4 + (cap + 1) + cap + cap;
        const int64_t ptr_off = (i32 + 1) & ~1ll;
        plan_i32_ = ptr_off + 4 * cap + (cap + 1) + 1;
        if (!mapped((size_t) plan_i32_ * 4 + 64, (void**) &h_plan_, (void**) &m_plan_)) {
            err = "verify: mapped plan allocation failed";
            return false;
        }
        sink_.counts = h_plan_;
        sink_.start = h_plan_ + 4;
        sink_.dst = sink_.start + cap + 1;
        sink_.tok = sink_.dst + cap;
        sink_.ptr = (unsigned long long*) (h_plan_ + ptr_off);
        sink_.ptr2 = sink_.ptr + cap;
        sink_.start2 = h_plan_ + ptr_off + 4 * cap;
        sink_.cap = cap;
        sink_.publish = &Verifier::publish_plan;
        sink_.staged = &Verifier::raise_flag_b;
        sink_.ctx = this;
    }

    // ---- the device arena: the same sequence counted, then carved
    auto carve = [&](Bump& b) {
        tok_ = b.take<int32_t>(T); step_ = b.take<int32_t>(T * basalt::models::museglimmer::kernels::kStepCount);
        pos_ = b.take<int32_t>(T * (NH + NKV + IQ)); commit_ = b.take<int32_t>(2 + T);
        ple_ = b.take<float>(T * N); emb_ = b.take<float>(T * N); R_ = b.take<float>(T * HC * N);
        mixed_ = b.take<float>(T * N); bo_ = b.take<float>(T * N);
        inj_ = b.take<float>(T * HC); inj2_ = b.take<float>(T * HC);
        lo_ = b.take<float>(T * (uint64_t) g.hc_lr); rs_ = b.take<float>(T * HC); xn_ = b.take<float>(T * HC * N);
        xq_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(max_in, (int) T));
        sh_xq_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes(max_in, (int) T));
        qkv_L_ = b.take<float>(nG * T * C); h_L_ = b.take<float>(nG * T * C);
        gate_L_ = b.take<float>(nG * T * HV); beta_L_ = b.take<float>(nG * T * HV);
        z_ = b.take<float>(T * ZV); y_ = b.take<float>(T * ZV);
        qfull_ = b.take<float>(T * NH * 2 * HD); qcur_ = b.take<float>(T * NH * HD);
        kcur_ = b.take<float>(T * NKV * HD); vcur_ = b.take<float>(T * NKV * HD);
        idx_raw_L_ = b.take<float>(nQ * T * ID); qidx_ = b.take<float>(T * IQ * ID);
        scores_ = b.take<float>(T * (uint64_t) max_blocks_); sel_ = b.take<int32_t>(T * (uint64_t) cap_);
        attn_ = b.take<float>(T * NH * HD); attn32_ = b.take<float>(T * NH * HD);
        attn_scratch_ = b.take<float>(T * (uint64_t) attn_scratch_floats_);
        tail_snap_ = b.take<float>(nQ * TS);
        logits_ = b.take<float>(T * (uint64_t) g.n_expert); w_ = b.take<float>(T * K); ids_ = b.take<int32_t>(T * K);
        shared_ = b.take<float>(T * N); parts_ = b.take<float>(T * K * N); hit_out_ = b.take<float>(T * K * N);
        hit_slot_ = b.take<int32_t>(T * K); hit_dst_ = b.take<int32_t>(T * K); hit_count_ = b.take<int32_t>(4);
        plan_ = b.take<int32_t>((uint64_t) plan_i32_ + 16);
        staging_ = b.take<uint8_t>((uint64_t) kStagingBlobs * basalt::kernels::cpu::expert_layout().max_blob);
        hit_xq_ = b.take<uint8_t>(T * (N / 32) * 34); hit_xs_ = b.take<float>(T * (N / 32));
        nat_xq_ = b.take<uint8_t>(T * (N / 32) * 36);
        hit_scratch_ = b.take<uint8_t>(std::max<uint64_t>(
            basalt::models::museglimmer::kernels::moe_hit_grouped_scratch_bytes((int64_t) (T * K), g.n_embd, g.n_ff),
            basalt::kernels::native_expert_scratch_bytes((int64_t) (T * K), g.n_ff)));
        head_mixed_ = b.take<float>(T * N); head_inj_ = b.take<float>(HC);
        if (g.hc == 0) {   // Muse Glimmer: gate, swiglu output and the attention's split partials
            muse_gate_ = b.take<float>(T * NH * HD);
            muse_hf_ = b.take<float>(T * (uint64_t) g.n_ff);
            muse_work_ = b.take<float>((uint64_t) basalt::models::museglimmer::decode_work_floats(T));
            muse_mmq_xq_ = b.take<uint8_t>(basalt::prefill::mmq::q8_bytes(T, (int64_t) g.n_ff));
            muse_mmq_bounds_ = b.take<int32_t>(2 * (T + 1));
        }
        sh_gate_ = b.take<float>(T * (uint64_t) g.n_ff);
        sh_up_ = b.take<float>(T * (uint64_t) g.n_ff); sh_g_ = b.take<float>(T + 4);
        head_logits_ = b.take<float>(T * (uint64_t) n_vocab_);
        if (head_ != nullptr && head_->vproxy() != nullptr) {
            vhead_scratch_ = b.take<uint8_t>(basalt::models::museglimmer::kernels::q6k_vhead_scratch_bytes());
            head_from_d_ = b.take<int32_t>(4);
        }
        if (head_ != nullptr && head_->planes()) {
            vhead_scratch_ = b.take<uint8_t>(basalt::models::museglimmer::kernels::q80p_vhead_scratch_bytes());
            head_keep_d_ = b.take<int32_t>(1);
        }
        hist_snap_ = b.take<float>(T * HS);
        ple_win_ = b.take<float>(2 * T * HC * N);
        ple_key_ = b.take<float>(T * HC * N); ple_val_ = b.take<float>(T * N);
        ple_q8_ = b.take<uint8_t>(basalt::kernels::native_q8_1_bytes((int) N, (int) T));
    };
    Bump count;
    carve(count);
    if (hipMalloc(&arena_, count.used) != hipSuccess) {
        err = "verify: the device arena (" + std::to_string(count.used >> 20) + " MiB) does not fit";
        return false;
    }
    hip_check_log(hipMemset(arena_, 0, count.used), "hipMemset");
    if (muse_mmq_bounds_ != nullptr) {   // the MMQ row bounds for a window of T rows: {0, T} at index T
        std::vector<int32_t> bounds(2 * (size_t) (max_t_ + 1), 0);
        for (int t = 1; t <= max_t_; ++t) { bounds[(size_t) (2 * t)] = 0; bounds[(size_t) (2 * t + 1)] = t; }
        hip_check_log(hipMemcpy(muse_mmq_bounds_, bounds.data(), bounds.size() * sizeof(int32_t),
                                hipMemcpyHostToDevice), "hipMemcpy bounds");
    }
    if (g.hc == 0 && max_t_ >= 2 && basalt::prefill::mmq::built() && !muse_mmq_ctx_)
        muse_mmq_ctx_ = std::make_unique<basalt::prefill::mmq::Context>();
    prof_on_ = diagnostics().profile;
    if (prof_on_) decode_gaps().host_on = true;
    if (next_ == nullptr && exp_flag("host_ev", 0) != 0) decode_events().enable(4000);
    if (prof_on_) {
        const size_t np = (size_t) g.n_layers * kProfPer + 8;
        if (hipMalloc((void**) &prof_, np * 8) != hipSuccess) { prof_on_ = false; prof_ = nullptr; (void) hipGetLastError(); }
        else { hip_check_log(hipMemset(prof_, 0, np * 8), "hipMemset"); prof_h_.assign(np, 0); }
    }
    Bump real;
    real.base = (uint8_t*) arena_;
    carve(real);
    sink_.staging_cap = kStagingBlobs;
    (void) TS;
    int cs_least = 0, cs_greatest = 0;
    hip_check_log(hipDeviceGetStreamPriorityRange(&cs_least, &cs_greatest), "hipDeviceGetStreamPriorityRange");
    const int cs_prio = main_high_ ? cs_greatest : 0;
    if (hipStreamCreateWithPriority(&cs_, hipStreamNonBlocking, cs_prio) != hipSuccess ||
        hipStreamCreateWithFlags(&sh_cs_, hipStreamNonBlocking) != hipSuccess) {
        err = "verify: stream create failed";
        return false;
    }
    {
        int least = 0, greatest = 0;
        if (hipDeviceGetStreamPriorityRange(&least, &greatest) != hipSuccess ||
            hipStreamCreateWithPriority(&sh_hi_, hipStreamNonBlocking, greatest) != hipSuccess ||
            hipStreamCreateWithPriority(&sh_hi2_, hipStreamNonBlocking, greatest) != hipSuccess ||
            hipEventCreateWithFlags(&ev_sh2_, hipEventDisableTiming) != hipSuccess ||
            hipStreamCreateWithPriority(&ring_hi_, hipStreamNonBlocking, greatest) != hipSuccess ||
            hipEventCreateWithFlags(&ev_ring_, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&ev_ring_join_, hipEventDisableTiming) != hipSuccess ||
            hipStreamCreateWithFlags(&ple_s_, hipStreamNonBlocking) != hipSuccess ||
            hipEventCreateWithFlags(&ev_ple_fork_, hipEventDisableTiming) != hipSuccess ||
            hipEventCreateWithFlags(&ev_ple_join_, hipEventDisableTiming) != hipSuccess) {
            err = "verify: side stream create failed";
            return false;
        }
        basalt::log::info("basalt verify", "side branches at stream priority %d", greatest);
    }
    if (hipStreamCreateWithPriority(&cm_, hipStreamNonBlocking, cs_prio) != hipSuccess ||
        hipEventCreateWithFlags(&ev_commit_go_, hipEventDisableTiming) != hipSuccess ||
        hipMalloc((void**) &commit_ctl_, sizeof(basalt::models::museglimmer::kernels::CommitCtl)) != hipSuccess ||
        hipMemset(commit_ctl_, 0, sizeof(basalt::models::museglimmer::kernels::CommitCtl)) != hipSuccess) {
        err = "verify: commit stream create failed";
        return false;
    }
    {
        int sms = 0;
        hip_check_log(hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, device_ >= 0 ? device_ : 0), "hipDeviceGetAttribute");
        fin_blocks_ = sms;
        mid_max_t_ = sms < 160 ? basalt::models::museglimmer::kernels::kMidChainMaxT : 4;
    }
    if (!basalt::models::museglimmer::kernels::gdn_commit_lazy_none(commit_ctl_) ||
        hipStreamCreateWithPriority(&lz_s_, hipStreamNonBlocking, cs_prio) != hipSuccess ||
        hipEventCreateWithFlags(&lz_fork_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&lz_join_, hipEventDisableTiming) != hipSuccess) {
        err = "verify: lazy commit stream create failed";
        return false;
    }
    *(volatile uint32_t*) h_pend_ = 0;
    if (hipEventCreateWithFlags(&commit_done_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ev_fork_, hipEventDisableTiming) != hipSuccess ||
        hipEventCreateWithFlags(&ev_join_, hipEventDisableTiming) != hipSuccess) {
        err = "verify: event create failed";
        return false;
    }
    {
        int least = 0, greatest = 0;
        bool qok = hipDeviceGetStreamPriorityRange(&least, &greatest) == hipSuccess;
        for (auto& q : qs_) qok = qok && hipStreamCreateWithPriority(&q, hipStreamNonBlocking, greatest) == hipSuccess;
        for (auto& e : qev_) qok = qok && hipEventCreateWithFlags(&e, hipEventDisableTiming) == hipSuccess;
        if (!qok) { err = "verify: QSA branch stream create failed"; return false; }
    }
    // Check whether 100% of experts across [lb_, le_) are resident in this stage's VRAM cache.
    // When true, every layer plans on device and writes directly into parts_ without any CPU doorbells,
    // wait_flag_ge spins, PCIe empty launches, or moe_hit_add copies.
    all_resident_ = false;
    ar_off_ = false;
    if (h_plan_err_ != nullptr) *(volatile uint32_t*) h_plan_err_ = 0;
    if (hits.h_res != nullptr && hits.d_res != nullptr && hits.cache_base != nullptr) {
        {
            bool all_ok = true;
            for (int64_t l = lb_; l < le_ && all_ok; ++l) {
                for (int64_t e = 0; e < g.n_expert; ++e) {
                    if (hits.h_res[l * g.n_expert + e] < 0) {
                        all_ok = false;
                        break;
                    }
                }
            }
            ar_forced_ = diagnostics().zero_doorbell;
            all_resident_ = all_ok || ar_forced_;
        }
    }
    if (dense) {   // no experts: no layer ever rings the host, and there is no residency table to watch
        all_resident_ = true;
        ar_forced_ = true;
    }
    device_plan_ = false;
    if (all_resident_ || device_plan_) {
        bool ok2 = true;
        if (device_plan_)
            ok2 = hipMalloc((void**) &skip_, 64) == hipSuccess && hipMemset(skip_, 0, 64) == hipSuccess;
        if (ok2 && hits.slot_off != nullptr && hits.n_slots > 0) {
            ok2 = hipMalloc((void**) &slot_off_d_, (size_t) hits.n_slots * sizeof(unsigned long long)) == hipSuccess &&
                  basalt::core::device_copy(slot_off_d_, hits.slot_off, (size_t) hits.n_slots * sizeof(unsigned long long),
                             hipMemcpyHostToDevice) == hipSuccess;
        }
        if (!ok2) { (void) hipGetLastError(); all_resident_ = false; device_plan_ = false; }
    }
    if (!dense && !dm_init(err)) return false;
    basalt::log::info("basalt verify", "window up to %d tokens, %.1f MiB of device buffers%s", max_t,
                 (double) count.used / 1048576.0,
                 dense ? " (dense: no experts)" : all_resident_ ? " (100% VRAM resident: zero-doorbell graph)" : "");
    return true;
}

bool Verifier::set_target_taps(const std::vector<int64_t>& layer_ids, std::string& err) {
    if (g_ == nullptr || wt_ == nullptr || !g_->dense()) {
        err = "DFlash taps require an initialized dense Muse Glimmer verifier";
        return false;
    }
    if (target_taps_ != nullptr || !target_tap_layers_.empty()) {
        err = "DFlash target taps are already configured";
        return false;
    }
    if (lb_ != 0 || le_ != g_->n_layers || next_ != nullptr) {
        err = "DFlash target taps require all 52 Muse Glimmer layers on one device";
        return false;
    }
    if (layer_ids.empty()) {
        err = "DFlash target tap list is empty";
        return false;
    }
    target_tap_layers_.reserve(layer_ids.size());
    int64_t previous = -1;
    for (const int64_t id : layer_ids) {
        // GGUF target_layers are direct zero-based target layer-input indices.
        // The value n_layers denotes the final residual after the last target block.
        const int64_t layer = id;
        if (id < 1 || layer > g_->n_layers || layer <= previous) {
            target_tap_layers_.clear();
            err = "DFlash target tap IDs must be strictly increasing and in [1, 52]";
            return false;
        }
        target_tap_layers_.push_back(layer);
        previous = layer;
    }
    const uint64_t rows = (uint64_t) target_tap_layers_.size() * (uint64_t) max_t_;
    const uint64_t width = (uint64_t) g_->n_embd;
    if (rows > (std::numeric_limits<uint64_t>::max)() / width / sizeof(float)) {
        target_tap_layers_.clear();
        err = "DFlash target tap buffer size overflow";
        return false;
    }
    const uint64_t bytes = rows * width * sizeof(float);
    const hipError_t status = hipMalloc((void**) &target_taps_, (size_t) bytes);
    if (status != hipSuccess) {
        target_tap_layers_.clear();
        target_taps_ = nullptr;
        err = std::string("DFlash target tap buffer allocation failed: ") + hipGetErrorString(status);
        return false;
    }
    if (hipMemset(target_taps_, 0, (size_t) bytes) != hipSuccess) {
        (void) hipFree(target_taps_);
        target_taps_ = nullptr;
        target_tap_layers_.clear();
        err = "DFlash target tap buffer initialization failed";
        return false;
    }
    basalt::log::info("basalt dflash", "%zu target hidden-state taps, %.1f MiB device buffer",
                      target_tap_layers_.size(), (double) bytes / 1048576.0);
    return true;
}

bool Verifier::capture_target_tap(int64_t layer, int T, const float* hidden, hipStream_t stream, std::string& err) {
    if (target_taps_ == nullptr) return true;
    const auto it = std::lower_bound(target_tap_layers_.begin(), target_tap_layers_.end(), layer);
    if (it == target_tap_layers_.end() || *it != layer) return true;
    const size_t tap = (size_t) (it - target_tap_layers_.begin());
    const uint64_t row_bytes = (uint64_t) g_->n_embd * sizeof(float);
    const uint64_t offset = (uint64_t) tap * (uint64_t) max_t_ * row_bytes;
    const hipError_t status = hipMemcpyAsync((uint8_t*) target_taps_ + offset, hidden,
                                             (size_t) T * (size_t) row_bytes,
                                             hipMemcpyDeviceToDevice, stream);
    if (status != hipSuccess) {
        err = std::string("DFlash target hidden-state capture failed at layer ") +
              std::to_string(layer) + ": " + hipGetErrorString(status);
        return false;
    }
    return true;
}

const float* Verifier::final_R(int t) const { return R_ + (size_t) t * (size_t) (g_->hc * g_->n_embd); }

}  // namespace basalt::models::museglimmer::core
