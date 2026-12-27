#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "basalt/core/device_copy.hpp"

#include <cstdlib>
#include "common.hpp"
#include "expert_plan.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/museglimmer/decode/verify.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/models/museglimmer/decode/native_head.hpp"
#include "basalt/models/museglimmer/decode/gdn_head_split.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/museglimmer/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/route_report.hpp"
#include "basalt/models/museglimmer/kernels/verify_kernels.hpp"
#include "basalt/models/museglimmer/kernels/dec_moe.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::museglimmer::core {
using namespace verify_detail;

bool Verifier::dm_init(std::string& err) {
    using namespace basalt::models::museglimmer::kernels;
    using namespace basalt::models::museglimmer::kernels;
    const ModelGeometry& g = *g_;
    const auto& lay = basalt::kernels::cpu::expert_layout();
    const char* why = nullptr;
    if (!lay.native) why = "the experts are not a native pack";
    else if (all_resident_) why = "every expert is resident";
    else if (hits_.h_res == nullptr) why = "no host residency table";
    else if ((int64_t) max_t_ * ss_->k > kDmCap) why = "the window is too large";
    for (int64_t l = 0; why == nullptr && l < g.n_layers; ++l) {
        const auto& f = lay.fmt[(size_t) l];
        if (!dec_moe_formats_ok(f.gu_type, f.d_type, f.n_embd, f.n_ff, f.up_type)) why = "an expert format the kernels do not cover";
    }
    if (why != nullptr) {
        basalt::log::warn("basalt verify", "the device-planned MoE tail is off: %s", why);
        if (route_tail_skip_ > 0) basalt::log::info("basalt verify", "route-tail-skip is off: it needs the device-planned MoE tail");
        if (route_prior_ > 0.0f) basalt::log::info("basalt verify", "route-prior is off: it needs the device-planned MoE tail");
        route_tail_skip_ = 0;
        route_prior_ = 0.0f;
        return true;
    }
    DecMoe* d = new DecMoe;
    dm_ = d;
    const int64_t LE = g.n_layers * g.n_expert, N = g.n_embd, T = max_t_, K = ss_->k;
    d->rings = le_ - lb_;
    d->x_stride = (size_t) (T * N);
    d->xq_stride = (size_t) (T * (N / 32) * 36);
    bool ok = hipMalloc((void**) &d->res0, (size_t) LE * 4) == hipSuccess &&
              hipMalloc((void**) &d->res1, (size_t) LE * 4) == hipSuccess &&
              hipMalloc((void**) &d->plan, sizeof(DmPlan)) == hipSuccess &&
              hipMalloc((void**) &d->ctr, 64) == hipSuccess && hipMemset(d->ctr, 0, 64) == hipSuccess &&
              hipMemset(d->res1, 0xff, (size_t) LE * 4) == hipSuccess &&
              mapped((size_t) d->rings * sizeof(DmRing), (void**) &d->h_ring, (void**) &d->m_ring) &&
              mapped((size_t) d->rings * d->x_stride * 4, (void**) &d->h_x, (void**) &d->m_x) &&
              mapped((size_t) d->rings * d->xq_stride, (void**) &d->h_xq, (void**) &d->m_xq) &&
              mapped(256, (void**) &d->h_w, (void**) &d->m_w) &&
              mapped((size_t) (T * K * N) * 4, (void**) &d->h_rows, (void**) &d->m_rows) &&
              hipMalloc(&d->vscr, dec_moe_vram_scratch_bytes((int) lay.fmt[0].n_ff)) == hipSuccess &&
              hipMalloc((void**) &d->vsync, (kDmCap + 1) * 4) == hipSuccess &&
              hipMemset(d->vsync, 0, (kDmCap + 1) * 4) == hipSuccess &&
              hipMalloc(&d->xq_pub, d->xq_stride) == hipSuccess &&
              hipMalloc((void**) &d->pub, (size_t) d->rings * 16) == hipSuccess &&
              hipMemset(d->pub, 0, (size_t) d->rings * 16) == hipSuccess &&
              hipMalloc((void**) &d->cseen, 4) == hipSuccess && hipMemset(d->cseen, 0, 4) == hipSuccess &&
              hipMalloc((void**) &d->landed, (size_t) (d->rings + 1) * 4) == hipSuccess &&
              hipMemset(d->landed, 0, (size_t) (d->rings + 1) * 4) == hipSuccess;
    if (ok && hipHostMalloc((void**) &d->landed_pin, DecMoe::kPinSlots * 4, hipHostMallocPortable) != hipSuccess) {
        (void) hipGetLastError();
        d->landed_pin = nullptr;
    }
    // The VRAM share's kernels (dec_moe_vram's kind; -1 keeps the glue path): 0 lets dec_moe_vram pick its own
    // geometry, which for Q8_0/Q8_0 at one token per entry is the llama.cpp T=1 hit pair (one output row a wave,
    // GLU in the gate/up epilogue). Off by default until it is measured in the engine; BASALT_DM_HIT=1 turns it on.
    d->vram = -1;
    if (const char* hit = std::getenv("BASALT_DM_HIT"); hit != nullptr && hit[0] == '1' && hit[1] == '\0') d->vram = 0;
    if (ok && hits_.slot_off != nullptr && hits_.n_slots > 0)
        ok = hipMalloc((void**) &d->slot_off, (size_t) hits_.n_slots * 8) == hipSuccess &&
             basalt::core::device_copy(d->slot_off, hits_.slot_off, (size_t) hits_.n_slots * 8, hipMemcpyHostToDevice) == hipSuccess;
    if (ok)
        ok = hipMalloc((void**) &d->ptab0, (size_t) LE * 8) == hipSuccess &&
             hipMemset(d->ptab0, 0, (size_t) LE * 8) == hipSuccess;
    if (ok && diagnostics().wait_stats)
        ok = hipMalloc((void**) &d->wstat, kDmStatWords * 8) == hipSuccess &&
             hipMemset(d->wstat, 0, kDmStatWords * 8) == hipSuccess;
    if (ok && (route_tail_skip_ > 0 || route_prior_ > 0.0f))
        ok = hipMalloc((void**) &d->route_counts, 8 * 8) == hipSuccess && hipMemset(d->route_counts, 0, 8 * 8) == hipSuccess;
    if (!ok) { err = "verify: device-planned MoE buffers"; return false; }
    d->rows_words = (size_t) (T * K * N);
    // The tag path (the combine waits for the CPU pool's word itself, no wait launch) is the HIP combine's
    // dm_combine4_kernel<..., WAITC>: on HIP the combine is dm_combine_kernel, and record_moe.cpp hands it no
    // peer_done/host_flag words, so tags on a HIP build means nothing waits for the CPU rows at all.  The wait
    // kernel (dec_moe_wait, its spin path without --wait-stats) runs on every build.
    d->tags = false;
    d->shadow0.assign((size_t) LE, INT32_MIN);
    d->shadow1.assign((size_t) LE, -1);
    d->pin_stride = (size_t) LE * 24;   // [res0 | ptab0 | res1 | ptab1] per slot
    if (hipHostMalloc((void**) &d->pin, d->pin_stride * DecMoe::kPinSlots, hipHostMallocPortable) != hipSuccess) {
        (void) hipGetLastError();
        d->pin = nullptr;
    }
    // the warm-ups' predictors, quantized once: every layer's router in int8 for the peer's, in 4-bit for the CPU pool's
    const bool cpu_warm = warm_pool_ != nullptr && warm_src_ != nullptr && K <= 16 &&
                          std::all_of(lay.fmt.begin(), lay.fmt.end(), [&](const basalt::kernels::cpu::NativeFmt& f) {
                              return f.bytes == lay.fmt[0].bytes && f.down_off == lay.fmt[0].down_off;
                          });
    std::vector<int8_t> rq_h;
    std::vector<float> rs_h;
    std::vector<uint8_t> rq4_h;
    std::vector<float> rs4_h;
    const bool peer_on = peer_ != nullptr && peer_->valid();
    const bool codes_ok = (cpu_warm || peer_on) &&
                          router_codes(*wt_, g, peer_on ? &rq_h : nullptr, peer_on ? &rs_h : nullptr,
                                       cpu_warm ? &rq4_h : nullptr, cpu_warm ? &rs4_h : nullptr);
    const bool router_ok = peer_on && codes_ok;
    if (peer_ != nullptr && peer_->valid()) {
        const OnDevice on(peer_->device());
        d->pdev = peer_->device();
        std::vector<NativeExpertLayout> ls((size_t) g.n_layers);
        for (int64_t l = 0; l < g.n_layers; ++l) {
            const auto& f = lay.fmt[(size_t) l];
            ls[(size_t) l] = native_expert_layout(f.gu_type, f.d_type, f.n_embd, f.n_ff, 0.0f, f.up_type);
            d->pq2 |= f.gu_type == 42;
        }
        d->pblocks = dec_moe_peer_blocks(d->pq2);
        ok = d->pblocks > 0 && hipStreamCreateWithFlags(&d->ps, hipStreamNonBlocking) == hipSuccess &&
             basalt::models::museglimmer::kernels::dec_moe_table_load(d->ps) &&
             hipMalloc((void**) &d->ptab, (size_t) LE * 8) == hipSuccess &&
             hipMemset(d->ptab, 0, (size_t) LE * 8) == hipSuccess &&
             hipMalloc((void**) &d->lay, ls.size() * sizeof(NativeExpertLayout)) == hipSuccess &&
             basalt::core::device_copy(d->lay, ls.data(), ls.size() * sizeof(NativeExpertLayout), hipMemcpyHostToDevice) == hipSuccess &&
             hipMalloc(&d->pscr, dec_moe_peer_scratch_bytes((int) N, (int) lay.fmt[0].n_ff)) == hipSuccess &&
             hipMemset(d->pscr, 0, dec_moe_peer_scratch_bytes((int) N, (int) lay.fmt[0].n_ff)) == hipSuccess &&
             hipMalloc((void**) &d->parr, 64) == hipSuccess;
        d->tag = true;
        for (size_t i = 0; i < d->rows_words; ++i) ((volatile uint32_t*) d->h_rows)[i] = basalt::models::museglimmer::kernels::dec_moe_tag_word();
        if (!ok) { err = "verify: device-planned MoE peer buffers"; return false; }
        d->shadow1.assign((size_t) LE, INT32_MIN);
        if (!router_ok || !warm_router(rq_h, rs_h, &d->rq, &d->rs))
            basalt::log::warn("basalt verify", "the peer's L2 warm-up is off (a router the predictor does not cover)");
        // further peers: a window, ring and doorbell each; cards that hold several peers split their blocks
        std::vector<int> devs = {d->pdev};
        for (PeerExperts* xpe : xpeers_)
            if (xpe != nullptr && xpe->valid()) devs.push_back(xpe->device());
        auto sharing = [&](int dev) { return (int) std::count(devs.begin(), devs.end(), dev); };
        d->pblocks = std::max(1, d->pblocks / sharing(d->pdev));
        for (PeerExperts* xpe : xpeers_) {
            if (xpe == nullptr || !xpe->valid()) continue;
            if ((int) d->xp.size() == kDmMaxX) {
                basalt::log::warn("basalt verify", "the device plan serves %d further peers; the others' experts run on the CPU",
                                  kDmMaxX);
                break;
            }
            d->xp.emplace_back();
            DecMoe::XPeer& x = d->xp.back();
            x.peer = xpe;
            x.dev = xpe->device();
            {   // GPU0 reads its residency
                const OnDevice on0(device_);
                ok = hipMalloc((void**) &x.res, (size_t) LE * 4) == hipSuccess &&
                     hipMemset(x.res, 0xff, (size_t) LE * 4) == hipSuccess &&
                     mapped((size_t) d->rings * sizeof(DmRing), (void**) &x.h_ring, (void**) &x.m_ring) &&
                     mapped(256, (void**) &x.h_w, (void**) &x.m_w);
            }
            {
                const OnDevice onx(x.dev);
                x.pblocks = std::max(1, dec_moe_peer_blocks(d->pq2) / sharing(x.dev));
                ok = ok && hipStreamCreateWithFlags(&x.ps, hipStreamNonBlocking) == hipSuccess &&
                     basalt::models::museglimmer::kernels::dec_moe_table_load(x.ps) &&
                     hipMalloc((void**) &x.ptab, (size_t) LE * 8) == hipSuccess &&
                     hipMemset(x.ptab, 0, (size_t) LE * 8) == hipSuccess &&
                     hipMalloc((void**) &x.lay, ls.size() * sizeof(NativeExpertLayout)) == hipSuccess &&
                     basalt::core::device_copy(x.lay, ls.data(), ls.size() * sizeof(NativeExpertLayout), hipMemcpyHostToDevice) == hipSuccess &&
                     hipMalloc(&x.pscr, dec_moe_peer_scratch_bytes((int) N, (int) lay.fmt[0].n_ff)) == hipSuccess &&
                     hipMemset(x.pscr, 0, dec_moe_peer_scratch_bytes((int) N, (int) lay.fmt[0].n_ff)) == hipSuccess &&
                     hipMalloc((void**) &x.parr, 64) == hipSuccess;
                if (ok && router_ok && d->rq != nullptr) (void) warm_router(rq_h, rs_h, &x.rq, &x.rs);
            }
            x.shadow.assign((size_t) LE, INT32_MIN);
            if (!ok) { err = "verify: device-planned MoE buffers of a further peer"; return false; }
        }
    }
    if (d->pdev >= 0) {
        hs_init();
        gs_init();
    }
    if (cpu_warm && codes_ok) {
        CpuWarm* w = new CpuWarm;
        w->rq = std::move(rq4_h);
        w->rs = std::move(rs4_h);
        w->n_expert = (int) g.n_expert; w->n_embd = (int) N; w->k = (int) K; w->src = warm_src_;
        w->bytes = lay.fmt[0].bytes;
        w->down_off = lay.fmt[0].down_off;
        w->logits.assign((size_t) kVerifyMaxT * g.n_expert, 0.0f);
        d->warm = w;
    }
    // The staged share: on one card, a batch window's layer with enough CPU misses sends some of them to GPU0, copied
    // over PCIe from their RAM copies into staging while the pool reads the rest.  An expert without a mapped RAM copy
    // is never staged; the addresses are read again before a batch window when the source's places moved (a swap).
    // The count staged for m misses balances the pool's time for the rest against the copy's, both reading host
    // memory at once.
    bool stage = d->pdev < 0 && d->xp.empty() && lb_ == 0 && le_ == g.n_layers && hand_in_ == nullptr &&
                 warm_src_ != nullptr && staging_ != nullptr && warm_src_->pcie_layer(0) && lay.fmt[0].bytes % 16 == 0;
    for (int64_t l = 1; stage && l < g.n_layers; ++l) stage = lay.fmt[(size_t) l].bytes == lay.fmt[0].bytes;
    const int64_t blob = (int64_t) lay.fmt[0].bytes, stride = dec_moe_stage_stride(blob);
    const int stage_slots =
        (int) std::min<int64_t>(kDmStageMax, (int64_t) (kStagingBlobs * (int64_t) lay.max_blob) / stride);
    if (stage && stage_slots >= 1) {
        // per layer: the pool's experts after its doorbell, the staged ones after the copy, their own launches and
        // the combine's wait for them
        constexpr double kPoolBytesPerUs = 45e3, kLinkBytesPerUs = 18e3, kPoolFixUs = 15.0, kStageFixUs = 35.0;
        const double cpu_us = (double) blob / kPoolBytesPerUs, link_us = (double) blob / kLinkBytesPerUs;
        std::vector<int32_t> kt((size_t) kDmCap + 1, 0);
        for (int m = 1; m <= kDmCap; ++m) {
            double best = kPoolFixUs + m * cpu_us;
            for (int k = 1; k <= std::min(m, stage_slots); ++k) {
                const double t = std::max(kPoolFixUs + (m - k) * cpu_us, kStageFixUs + k * link_us);
                if (t < best) { best = t; kt[(size_t) m] = k; }
            }
        }
        int st_least = 0, st_greatest = 0;   // the copy's blocks go first as the FFN read's leave the SMs
        bool sok = hipMalloc((void**) &d->stage_src, (size_t) LE * 8) == hipSuccess &&
                   hipMemset(d->stage_src, 0, (size_t) LE * 8) == hipSuccess &&
                   hipHostMalloc((void**) &d->stage_host, (size_t) LE * 8) == hipSuccess &&
                   hipMalloc((void**) &d->stage_k, kt.size() * 4) == hipSuccess &&
                   basalt::core::device_copy(d->stage_k, kt.data(), kt.size() * 4, hipMemcpyHostToDevice) == hipSuccess &&
                   hipDeviceGetStreamPriorityRange(&st_least, &st_greatest) == hipSuccess &&
                   hipStreamCreateWithPriority(&d->st_s, hipStreamNonBlocking, st_greatest) == hipSuccess &&
                   hipEventCreateWithFlags(&d->st_fork, hipEventDisableTiming) == hipSuccess &&
                   hipEventCreateWithFlags(&d->st_join, hipEventDisableTiming) == hipSuccess;
        if (!sok) { err = "verify: the staged share's buffers"; return false; }
        std::memset(d->stage_host, 0, (size_t) LE * 8);
        d->stage_gen = warm_src_->places_generation() + 1;   // read at the first batch window
        d->stage_stride = stride;
        d->stage_blocks = 8;
        d->stage_min = 1;
        while (d->stage_min < kDmCap && kt[(size_t) d->stage_min] == 0) ++d->stage_min;
    }
    std::string served;
    if (d->pdev >= 0) {
        served = ", the peer card served by a persistent kernel (" + std::to_string(d->pblocks) + " blocks";
        for (const DecMoe::XPeer& x : d->xp) served += ", then " + std::to_string(x.pblocks) + " on HIP" + std::to_string(x.dev);
        served += ")";
    }
    basalt::log::info("basalt verify", "the MoE tail planned on the device%s", served.c_str());
    if (d->warm != nullptr)
        basalt::log::info("basalt verify", "the CPU pool warms its likeliest next-layer expert between doorbells");
    return true;
}

void Verifier::dm_free() {
    DecMoe* d = dm_;
    if (d == nullptr) return;
    hs_free();
    gs_free();
    if (d->warm != nullptr) {
        warm_pool_->idle_stop();
        delete d->warm;
    }
    if (d->pdev >= 0) {
        const OnDevice on(d->pdev);
        if (d->ps) { hip_check_log(hipStreamSynchronize(d->ps), "hipStreamSynchronize"); hip_check_log(hipStreamDestroy(d->ps), "hipStreamDestroy"); }
        for (void* p : {(void*) d->ptab, (void*) d->lay, d->pscr, (void*) d->parr, (void*) d->rq, (void*) d->rs})
            if (p) hip_check_log(hipFree(p), "hipFree");
    }
    for (DecMoe::XPeer& x : d->xp) {
        {
            const OnDevice on(x.dev);
            if (x.ps) { hip_check_log(hipStreamSynchronize(x.ps), "hipStreamSynchronize"); hip_check_log(hipStreamDestroy(x.ps), "hipStreamDestroy"); }
            for (void* p : {(void*) x.ptab, (void*) x.lay, x.pscr, (void*) x.parr, (void*) x.rq, (void*) x.rs})
                if (p) hip_check_log(hipFree(p), "hipFree");
        }
        if (x.res) hip_check_log(hipFree(x.res), "hipFree");
        for (void* h : {(void*) x.h_ring, (void*) x.h_w})
            if (h) hip_check_log(hipFreeHost(h), "hipFreeHost");
    }
    if (d->st_s) { hip_check_log(hipStreamSynchronize(d->st_s), "hipStreamSynchronize"); hip_check_log(hipStreamDestroy(d->st_s), "hipStreamDestroy"); }
    for (hipEvent_t e : {d->st_fork, d->st_join})
        if (e) hip_check_log(hipEventDestroy(e), "hipEventDestroy");
    for (void* p : {(void*) d->res0, (void*) d->res1, (void*) d->plan, (void*) d->ctr, (void*) d->slot_off, d->vscr,
                    (void*) d->vsync, d->xq_pub, (void*) d->wstat,
                    (void*) d->ptab0, (void*) d->pub, (void*) d->cseen, (void*) d->landed,
                    (void*) d->stage_src, (void*) d->stage_k, (void*) d->route_counts})
        if (p) hip_check_log(hipFree(p), "hipFree");
    if (d->stage_host) hip_check_log(hipFreeHost(d->stage_host), "hipFreeHost");
    if (d->pin) hip_check_log(hipFreeHost(d->pin), "hipFreeHost");
    if (d->landed_pin) hip_check_log(hipFreeHost(d->landed_pin), "hipFreeHost");
    for (void* h : {(void*) d->h_ring, (void*) d->h_x, (void*) d->h_xq, (void*) d->h_w, (void*) d->h_rows})
        if (h) hip_check_log(hipFreeHost(h), "hipFreeHost");
    delete d;
    dm_ = nullptr;
}

std::vector<std::string> Verifier::route_report() const {
    if (dm_ == nullptr || dm_->route_counts == nullptr) return {};
    const OnDevice on(device_);
    unsigned long long c[8] = {};
    if (basalt::core::device_copy(c, dm_->route_counts, sizeof c, hipMemcpyDeviceToHost) != hipSuccess) {
        (void) hipGetLastError();
        return {};
    }
    return ::basalt::core::route_report(c, route_tail_skip_, route_prior_);
}

}  // namespace basalt::models::museglimmer::core
