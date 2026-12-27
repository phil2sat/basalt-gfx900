#include "basalt/models/museglimmer/shared_compat.hpp"
#include "common.hpp"
#include "expert_plan.hpp"
#include "diagnostics.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/models/museglimmer/decode/verify.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/kernels/pdl.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/museglimmer/kernels/dec_moe.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/log.hpp"
#include <atomic>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

namespace basalt::models::museglimmer::core {
using namespace verify_detail;

namespace verify_detail {
std::atomic<Verifier*> g_live[kLiveMax];
std::atomic<const Verifier*> g_diag_verifier{nullptr};
void diag_active_verifier(std::FILE* f) {
    int live = 0;
    for (auto& slot : g_live) live += slot.load() != nullptr ? 1 : 0;
    if (live > 1) {   // a layer split's stages (and a pipelined pair's chains): each one's window
        for (auto& slot : g_live)
            if (const Verifier* v = slot.load()) v->diag(f);
        return;
    }
    if (const Verifier* v = g_diag_verifier.load()) v->diag(f);
}
// every live verifier (a layer split has one per stage), for the release before the engine ends
void release_live_verifiers(std::FILE* f) {
    for (auto& slot : g_live)
        if (Verifier* v = slot.load()) {
            const Clock::time_point t0 = Clock::now();
            const bool done = v->release_gpu_waits(5000);
            if (f != nullptr)
                std::fprintf(f, "basalt: released the verify window's GPU waits: the GPU %s\n",
                             done ? ("finished in " + std::to_string((long long) ms_since(t0)) + " ms").c_str()
                                  : "did not finish within 5 s");
        }
    if (f != nullptr) std::fflush(f);
}
std::string released_note(bool drained) {
    return drained ? "; its GPU waits were released and the GPU finished"
                   : "; its GPU waits were released but the GPU did not finish within 5 s";
}
}

bool Verifier::release_gpu_waits(int timeout_ms) {
    released_.store(true);
    // the words the spin kernels read (wait_flag_ge, wait_flag_ge_or) are mapped host memory, so a store here reaches
    // them with no API call; UINT32_MAX is past every ring.  (The skip words are device memory, but wait_flag_ge_or
    // also returns on its flag.)  A host function raising flag B later only raises.
    for (uint32_t* p : {h_flag_, h_flagA_, h_flagB_})
        if (p != nullptr) *(volatile uint32_t*) p = UINT32_MAX;
    if (h_flag_ != nullptr) {
        *(volatile uint32_t*) (h_flag_ + 8) = UINT32_MAX;
        *(volatile uint32_t*) (h_flag_ + 12) = UINT32_MAX;   // the hand-off a later stage's graph waits for
    }
    basalt::kernels::wait_abort_release();   // the bounded device waits (mid chain, commit finisher) fall through
    if (dm_ != nullptr) {   // the peer window stops at its next ring; GPU0's waits on it pass
        *(volatile uint32_t*) (dm_->h_w + 0) = UINT32_MAX;
        *(volatile uint32_t*) (dm_->h_w + 16) = UINT32_MAX;
        *(volatile uint32_t*) (dm_->h_w + 48) = UINT32_MAX;   // the mixer's doorbell and done word
        *(volatile uint32_t*) (dm_->h_w + 52) = UINT32_MAX;
        *(volatile uint32_t*) (dm_->h_w + 60) = UINT32_MAX;   // the release word the combine polls with further peers
        for (DecMoe::XPeer& x : dm_->xp) {
            *(volatile uint32_t*) (x.h_w + 0) = UINT32_MAX;
            *(volatile uint32_t*) (x.h_w + 16) = UINT32_MAX;
        }
        dm_->tag_dirty = true;
    }
    std::atomic_thread_fence(std::memory_order_seq_cst);
    basalt::platform::store_fence();
    const OnDevice on_device(device_);
    const Clock::time_point t0 = Clock::now();
    for (hipStream_t s : {cs_}) {
        if (s == nullptr) continue;
        while (hipStreamQuery(s) == hipErrorNotReady) {
            if (ms_since(t0) > timeout_ms) {
                gpu_left_running().store(true);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
    return true;
}

std::string Verifier::dm_note() const {
    const DecMoe* d = dm_;
    if (d == nullptr) return "";
    auto rd = [](const uint32_t* p) { return *(const volatile uint32_t*) p; };
    const uint32_t seq = rd(h_seq_);
    std::string s = "; device plan: ring " + std::to_string(seq) + " published";
    if (seq >= 1 && (int64_t) seq <= d->rings) {
        const basalt::models::museglimmer::kernels::DmRing& r = d->h_ring[seq - 1];
        s += " (entries: VRAM " + std::to_string(r.n_vram) + ", peer " + std::to_string(r.n_peer) + ", CPU " +
             std::to_string(r.n_cpu) + ")";
        // the ring the host read last: its layer, each token's routed experts and the tier each one was given
        // (g GPU0's VRAM, c the CPU pool, p<kind> a peer)
        const int k = ss_ != nullptr ? (int) ss_->k : 0;
        const int n = std::min(r.n_tok * (k > 0 ? k : 1), basalt::models::museglimmer::kernels::kDmCap);
        s += "; ring " + std::to_string(seq - 1) + " (layer " + std::to_string(r.layer) + ", " + std::to_string(r.n_tok) +
             " tokens):";
        for (int i = 0; i < n; ++i) {
            const int32_t kd = r.kind[i];
            s += " " + std::to_string(r.ids[i]) + (kd == -1 ? "c" : kd == 0 ? "g" : "p" + std::to_string(kd));
        }
    }
    s += ", host flag " + std::to_string(rd(h_flag_));
    if (d->pdev >= 0) {
        const uint32_t w = rd(d->h_w + 0), done = rd(d->h_w + 16);
        std::string st = "not launched";
        if (d->peer_live) {
            const OnDevice on(d->pdev);
            const hipError_t q = hipStreamQuery(d->ps);
            st = q == hipErrorNotReady ? "running" : q == hipSuccess ? "finished" : hipGetErrorString(q);
        }
        s += "; peer card: rung for ring " + std::to_string(w & 0xffffu) + ((w >> 28) & 1u ? " (with entries)" : "") +
             ", finished ring " + std::to_string(done) + ", its kernel " + st;
        const std::string ab = basalt::models::museglimmer::kernels::dec_moe_peer_diag(d->h_w + 32);
        if (!ab.empty()) s += "; the peer window " + ab;
    }
    for (size_t q = 0; q < d->xp.size(); ++q) {
        const DecMoe::XPeer& x = d->xp[q];
        const uint32_t w = rd(x.h_w + 0), done = rd(x.h_w + 16);
        s += "; peer " + std::to_string(q + 2) + ": rung for ring " + std::to_string(w & 0xffffu) +
             ((w >> 28) & 1u ? " (with entries)" : "") + ", finished ring " + std::to_string(done);
        const std::string ab = basalt::models::museglimmer::kernels::dec_moe_peer_diag(x.h_w + 32);
        if (!ab.empty()) s += ", its window " + ab;
    }
    // the host's own words of the serve loop, and where the loop stands
    if (h_flag_ != nullptr) {
        char stage[16];
        std::snprintf(stage, sizeof stage, "%08x", rd(h_flag_ + 4));
        s += "; stage " + std::string(stage) + ", the words at +8 " + std::to_string(rd(h_flag_ + 8)) + " and +12 " +
             std::to_string(rd(h_flag_ + 12));
    }
    s += "; serve loop at layer " + std::to_string(lb_ + fl_.k) + " (step " + std::to_string(fl_.k) + " of " +
         std::to_string(le_ - lb_) + "), " + std::to_string(fl_.spins) + " spins" + (released_ ? ", released" : "");
    // the CPU tier's warm-up: the one host job that runs between the doorbells
    if (d->warm != nullptr) {
        const CpuWarm& w = *d->warm;
        s += "; warm-up: layer " + std::to_string(w.layer) + ", " + std::to_string(w.n_tok) + " tokens, arrive " +
             std::to_string(w.arrive.load(std::memory_order_relaxed)) + ", ready " +
             std::to_string(w.ready.load(std::memory_order_relaxed)) + (w.blob != nullptr ? ", holds a blob" : ", no blob");
    }
    // the CPU pool, whose entries the host serves out of the ring
    if (const auto fn = basalt::core::diag_pool_fn().load()) {
        if (std::FILE* tf = std::tmpfile()) {
            fn(tf);
            std::fflush(tf);
            std::rewind(tf);
            char buf[2048];
            const size_t n = std::fread(buf, 1, sizeof buf - 1, tf);
            std::fclose(tf);
            std::string t(buf, n);
            while (!t.empty() && (t.back() == '\n' || t.back() == ' ')) t.pop_back();
            for (size_t i = 0; i < t.size(); ++i) {
                if (t[i] != '\n') continue;
                size_t j = i + 1;
                while (j < t.size() && t[j] == ' ') ++j;
                t.replace(i, j - i, "; ");
            }
            while (!t.empty() && t.front() == ' ') t.erase(t.begin());
            if (!t.empty()) s += "; " + t;
        }
    }
    return s;
}

// After release_gpu_waits: whether the peer window ended once its doorbell was raised (it waited for GPU0) or
// still runs (it is stuck inside a ring).
std::string Verifier::peer_released() {
    DecMoe* d = dm_;
    if (d == nullptr || d->pdev < 0 || !d->peer_live) return "";
    const OnDevice on(d->pdev);
    const Clock::time_point t0 = Clock::now();
    hipError_t q;
    while ((q = hipStreamQuery(d->ps)) == hipErrorNotReady && ms_since(t0) < 2000)
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    if (q == hipErrorNotReady) return "; the peer kernel still runs after the release";
    d->peer_live = false;
    for (DecMoe::XPeer& x : d->xp) {
        if (!x.live) continue;
        const OnDevice onx(x.dev);
        const Clock::time_point tx = Clock::now();
        hipError_t qx;
        while ((qx = hipStreamQuery(x.ps)) == hipErrorNotReady && ms_since(tx) < 2000)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (qx == hipErrorNotReady) return "; a further peer's kernel still runs after the release";
        x.live = false;
    }
    return q == hipSuccess ? "; the peer kernel finished once released" : std::string("; the peer kernel: ") + hipGetErrorString(q);
}

void Verifier::diag(std::FILE* f) const {
    auto rd = [](const uint32_t* p) { return p ? *(const volatile uint32_t*) p : 0u; };
    // outside a verify stage these are the last window's numbers (it finished), not the stalled work's
    const char* where = progress().where.load();
    const bool current = where != nullptr && std::strncmp(where, "verify window", 13) == 0;
    std::fprintf(f, "  verify window%s (layers %lld-%lld, device %d): %d tokens at position %lld, host at layer step %u; the GPU rang %u; flags: "
                    "served %u, plan (A) %u, copies (B) %u, hand-off %u\n", current ? "" : " (last window, not the current stage)",
                 (long long) lb_, (long long) (le_ - 1), device_, last_t_, (long long) last_pos0_, cur_layer_ + 1, rd(h_seq_), rd(h_flag_),
                 rd(h_flagA_), rd(h_flagB_), rd(h_flag_ + 12));
    if (dm_ != nullptr) std::fprintf(f, "  %s\n", dm_note().c_str() + 2);
}

}  // namespace basalt::models::museglimmer::core
