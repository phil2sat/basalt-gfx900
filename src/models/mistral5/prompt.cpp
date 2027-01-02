// src/models/mistral5/prompt.cpp - the prompt path's buffers, its borrowing from the tier, its products and the staging
// of the experts off the card (prompt.hpp).
#include "models/mistral5/prompt.hpp"
#include "basalt/models/mistral5/runtime.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/kernels/expert_plan.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "models/mistral5/experts.hpp"
#include "models/mistral5/session_internal.hpp"

#include <algorithm>
#include <numeric>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr int kTypeMxfp4 = 39;
constexpr uint64_t kMiB = 1ull << 20;
constexpr uint64_t kMargin = 256 * kMiB;   // beside the path's own bytes: the products' launch scratch

// native_quantize_q8_1 writes one 36-byte Q8_1 block for every 32 activation values.
size_t native_q8_bytes(int64_t rows, int64_t cols) {
    return (size_t) rows * (size_t) (cols / 32) * 36;
}

}  // namespace

PromptPath::PromptPath(Mistral5Model& m, Session& s) : m_(m), s_(s), w_(std::make_unique<Work>()) {}

PromptPath::~PromptPath() {
    if (copy_) runtime::best_effort(hipStreamSynchronize(copy_), "synchronizing prompt copy stream before cleanup");
    free_all();
    for (hipEvent_t e : {copied_[0], copied_[1], done_[0], done_[1], staged_})
        if (e) runtime::best_effort(hipEventDestroy(e), "destroying prompt event");
    if (io_h_) runtime::best_effort(hipHostFree(io_h_), "freeing prompt pinned staging");
    if (copy_) runtime::best_effort(hipStreamDestroy(copy_), "destroying prompt copy stream");
}

bool PromptPath::init(std::string& err) {
    if (hipStreamCreateWithFlags(&copy_, hipStreamNonBlocking) != hipSuccess) {
        err = "cannot create the prompt's copy stream";
        return false;
    }
    for (hipEvent_t* e : {&copied_[0], &copied_[1], &done_[0], &done_[1], &staged_})
        if (hipEventCreateWithFlags(e, hipEventDisableTiming) != hipSuccess) {
            err = "cannot create the prompt's events";
            return false;
        }
    if (hipHostAlloc((void**) &io_h_, (size_t) 2 * kChunk * 4, hipHostMallocDefault) != hipSuccess) {
        io_h_ = nullptr;
        err = "cannot pin the prompt's staging";
        return false;
    }
    mmq_ = std::make_unique<mmq::Context>();
    return true;
}

// The bytes of the buffers alloc_all takes (the staging apart).
uint64_t PromptPath::work_bytes() const {
    const Geometry& g = m_.geo();
    const int64_t R = kChunk, P = R * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>({g.n_ff, F, (int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd});
    Work w;
    uint64_t sum = 0;
    work_layout(w, g, kChunk, m_.context(), nullptr, &sum);
    sum += native_q8_bytes(R, wide);
    sum += mmq::q8_bytes(R, wide);
    sum += (uint64_t) (P + 2) * 4 + bk::moe_sort_scratch((int) P, g.n_expert) + (uint64_t) (g.n_expert + 1) * 4 + 3 * (uint64_t) P * 4;
    sum += mmq::q8_bytes(P, LT) + mmq::q8_bytes(P, F) + (uint64_t) P * F * 4;
    sum += 2 * (uint64_t) g.n_moe * g.n_expert * sizeof(void*);
    return sum + 32 * kMiB;   // the allocations' granules
}

bool PromptPath::alloc_all(std::string& err) {
    const Geometry& g = m_.geo();
    const int64_t R = kChunk, P = R * g.n_used, F = g.n_ff_exp, LT = g.n_latent;
    const int64_t wide = std::max<int64_t>({g.n_ff, F, (int64_t) g.n_head * g.head_dim, 2 * (int64_t) g.n_embd});
    bool ok = work_layout(*w_, g, kChunk, m_.context(), &bufs_, nullptr);
    const auto a = [&](size_t b) { return device_take(bufs_, b, ok); };
    xq_ = a(native_q8_bytes(R, wide));
    xq_m_ = a(mmq::q8_bytes(R, wide));
    iota_ = (int32_t*) a((size_t) P * 4);
    bounds1_ = (int32_t*) a(8);
    sort_scr_ = a(bk::moe_sort_scratch((int) P, g.n_expert));
    bounds_ = (int32_t*) a((size_t) (g.n_expert + 1) * 4);
    tok_ = (int32_t*) a((size_t) P * 4), dst_ = (int32_t*) a((size_t) P * 4), exp_ = (int32_t*) a((size_t) P * 4);
    xq_lat_ = a(mmq::q8_bytes(P, LT)), xq_h_ = a(mmq::q8_bytes(P, F));
    h_ = (float*) a((size_t) P * F * 4);
    up_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    dn_ptrs_ = (const void**) a((size_t) g.n_moe * g.n_expert * sizeof(void*));
    if (!ok) {
        runtime::best_effort(hipGetLastError(), "reading HIP error after prompt allocation failure");
        free_all();
        err = "out of device memory for the prompt path's buffers";
        return false;
    }
    std::vector<int32_t> iota((size_t) P);
    std::iota(iota.begin(), iota.end(), 0);
    if (!runtime::check(hipMemcpy(iota_, iota.data(), iota.size() * 4, hipMemcpyHostToDevice),
                        "initializing prompt indices", err)) {
        free_all();
        return false;
    }
    return true;
}

void PromptPath::free_all() {
    for (void* p : bufs_) runtime::best_effort(hipFree(p), "freeing prompt device buffer");
    bufs_.clear();
    if (staging_) runtime::best_effort(hipFree(staging_), "freeing prompt expert staging");
    staging_ = nullptr;
    stage_n_ = 0;
    *w_ = Work{};
}

bool PromptPath::begin(hipStream_t st, std::string& err) {
    if (began_) return true;
    const Geometry& g = m_.geo();
    core::ExpertTier* tier = m_.tier();
    const int NE = g.n_expert, NL = g.n_moe;
    const uint64_t slot = m_.stage_slot();
    if (!runtime::check(hipStreamSynchronize(st), "synchronizing the session stream", err) ||
        !m_.experts()->prompt_begin(st, err) ||
        !runtime::check(hipStreamSynchronize(st), "synchronizing expert placement", err)) {
        if (err.empty()) err = "the session stream failed";
        return false;
    }
    tier->settle();
    const auto most_off = [&] {
        int most = 0;
        for (int l = 0; l < NL; ++l) {
            int n = 0;
            for (int e = 0; e < NE; ++e) n += tier->locate(l, e).dev == nullptr;
            most = std::max(most, n);
        }
        return most;
    };
    // the room: the buffers, and two layers' staging of the experts off the card, which grows as the tier lends
    const uint64_t own = work_bytes() + kMargin;
    int most = most_off();
    for (int round = 0;; ++round) {
        const uint64_t need = own + 2 * (uint64_t) most * slot;   // above the tier's floor
        size_t free_b = 0, total_b = 0;
        if (!runtime::check(hipMemGetInfo(&free_b, &total_b), "querying free device memory", err)) return false;
        const uint64_t avail = free_b > tier->free_floor() ? free_b - tier->free_floor() : 0;
        if (avail >= need) break;
        // lending takes slots from every layer, so the staging grows by about two slots for each one a layer gives up
        const uint64_t short_b = need - avail, ask = need + short_b / 4 + 2 * short_b / (uint64_t) NL;
        if (round == 8 || !tier->partial_lend() || !tier->lend(ask)) {
            basalt::log::warn("basalt mistral5", "prompt path: %llu MiB short after %d lends (%d experts a layer off the card)",
                              (unsigned long long) (short_b >> 20), round, most);
            if (!tier->reclaim(err, true)) return false;
            tier->grow();
            if (!m_.experts()->prompt_begin(st, err)) return false;
            err = "no room on the card for the prompt path (" + std::to_string(short_b >> 20) + " MiB short)";
            return false;
        }
        tier->settle();
        most = most_off();
    }
    if (!m_.experts()->prompt_begin(st, err) ||
        !runtime::check(hipStreamSynchronize(st), "synchronizing expert placement", err)) return false;
    if (!alloc_all(err)) return false;
    stage_n_ = most;
    if (most > 0) {
        const size_t bytes = 2 * (size_t) most * slot + 4096;   // zeroed past the last blob: the products read past it
        if (hipMalloc((void**) &staging_, bytes) != hipSuccess || hipMemset(staging_, 0, bytes) != hipSuccess) {
            runtime::best_effort(hipGetLastError(), "reading HIP error after prompt allocation failure");
            free_all();
            err = "no device memory for the prompt's staging of the experts off the card (" + std::to_string(bytes >> 20) + " MiB)";
            return false;
        }
    }
    bk::NativeExpertLayout L = bk::native_expert_layout(kTypeMxfp4, kTypeMxfp4, g.n_latent, g.n_ff_exp);
    bk::native_expert_gateless(L, g.clamp);
    ram_.assign((size_t) NL, {});
    std::vector<const void*> up((size_t) NL * NE), dn((size_t) NL * NE);
    for (int l = 0; l < NL; ++l) {
        int k = 0;
        for (int e = 0; e < NE; ++e) {
            const uint8_t* dev = tier->locate(l, e).dev;
            if (!dev) {
                dev = staging_ + ((size_t) (l & 1) * stage_n_ + k) * slot;
                ram_[(size_t) l].push_back({k++, tier->host_blob(l, e), m_.pack().experts[(size_t) l].blob_bytes});
            }
            up[(size_t) l * NE + e] = dev;
            dn[(size_t) l * NE + e] = dev + L.down_off;
        }
    }
    if (!runtime::check(hipMemcpyAsync((void*) up_ptrs_, up.data(), up.size() * sizeof(void*), hipMemcpyHostToDevice, st),
                        "uploading prompt expert up pointers", err) ||
        !runtime::check(hipMemcpyAsync((void*) dn_ptrs_, dn.data(), dn.size() * sizeof(void*), hipMemcpyHostToDevice, st),
                        "uploading prompt expert down pointers", err)) {
        runtime::best_effort(hipStreamSynchronize(st), "synchronizing prompt stream after upload failure");
        free_all();
        return false;
    }
    for (const auto& [type, rows] : std::initializer_list<std::pair<int, int64_t>>{{kTypeMxfp4, g.n_ff_exp}, {kTypeMxfp4, g.n_latent}})
        if (loaded_.insert({type, rows}).second) mmq::load(type, rows);
    if (!runtime::check(hipStreamSynchronize(st), "synchronizing prompt setup", err)) {
        free_all();
        if (err.empty()) err = "cannot write the prompt's expert tables";
        return false;
    }
    began_ = true;
    return true;
}

bool PromptPath::end(hipStream_t st, std::string& err) {
    if (!began_) return true;
    began_ = false;
    if (!runtime::check(hipStreamSynchronize(st), "synchronizing the prompt stream", err) ||
        !runtime::check(hipStreamSynchronize(copy_), "synchronizing the prompt copy stream", err)) return false;
    free_all();
    core::ExpertTier* tier = m_.tier();
    if (!tier->reclaim(err, true)) return false;
    tier->grow();
    return m_.experts()->prompt_begin(st, err) &&
           runtime::check(hipStreamSynchronize(st), "synchronizing expert placement", err);
}

void PromptPath::stage(const int32_t* tokens, int rows, int64_t pos0, hipStream_t st) {
    runtime::require(hipEventSynchronize(staged_), "waiting for prompt token staging");
    for (int i = 0; i < rows; ++i) {
        io_h_[i] = tokens ? tokens[i] : 0;
        io_h_[kChunk + i] = (int32_t) (pos0 + i);
    }
    Work& w = *w_;
    runtime::require(hipMemcpyAsync(w.io, io_h_, (size_t) rows * 4, hipMemcpyHostToDevice, st),
                     "copying prompt tokens");
    runtime::require(hipMemcpyAsync(w.io + w.R, io_h_ + kChunk, (size_t) rows * 4, hipMemcpyHostToDevice, st),
                     "copying prompt positions");
    runtime::require(hipEventRecord(staged_, st), "recording prompt staging");
}

void PromptPath::issue(int l) {
    const int b = l & 1;
    const uint64_t slot = m_.stage_slot();
    runtime::require(hipStreamWaitEvent(copy_, done_[b], 0), "waiting for prompt staging reuse");
    for (const Staged& x : ram_[(size_t) l])
        runtime::require(hipMemcpyAsync(staging_ + ((size_t) b * stage_n_ + x.k) * slot, x.host, x.bytes,
                                        hipMemcpyHostToDevice, copy_),
                         "copying a prompt expert");
    runtime::require(hipEventRecord(copied_[b], copy_), "recording prompt expert copies");
}

void PromptPath::start(hipStream_t st) {
    if (!staging_) return;
    runtime::require(hipEventRecord(done_[0], st), "recording prompt staging release");
    runtime::require(hipEventRecord(done_[1], st), "recording prompt staging release");
    for (int l = 0; l < std::min(2, m_.geo().n_moe); ++l) issue(l);
}

void PromptPath::mx8(const Mx8& m, const float* x, int rows, float* y, hipStream_t st) {
    if (m.type == 30) {   // BF16
        bk::bf16_gemv_fp32_mmvf_multi(x, (int) m.K, reinterpret_cast<const uint16_t*>(m.w), y, (int) m.rows, (int) m.K,
                                      (int) m.rows, rows, st);
        return;
    }
    if (mmq::supported(m.type) && mmq::fits(m.type, m.rows)) {   // a matrix-matrix product over the whole chunk
        if (loaded_.insert({m.type, m.rows}).second) mmq::load(m.type, m.rows);
        mmq::quantize(x, nullptr, xq_m_, m.type, m.K, m.K, rows, st);
        runtime::require(hipMemsetAsync(bounds1_, 0, 4, st), "clearing prompt bounds");
        runtime::require(hipMemsetD32Async((hipDeviceptr_t) (bounds1_ + 1), rows, 1, st), "writing prompt bounds");
        mmq::Product p;
        p.w = m.w;
        p.type = m.type;
        p.w_rows = m.rows;
        p.w_cols = m.K;
        p.expert_bytes = 0;
        p.n = 1;
        p.xq = xq_m_;
        p.bounds = bounds1_;
        p.ids = iota_;
        p.total_rows = rows;
        p.max_rows = rows;
        p.dst = y;
        p.ld_dst = m.rows;
        mmq_->run(p, st);
        return;
    }
    // The GFX900 activation quantizer supports at most 320 rows per call. Reuse its scratch serially on one stream.
    constexpr int kMaxQuantRows = 320;
    for (int first = 0; first < rows; first += kMaxQuantRows) {
        const int count = std::min(kMaxQuantRows, rows - first);
        bk::native_quantize_q8_1(x + (size_t) first * m.K, xq_, (int) m.K, count, st);
        quantized_mv(m, xq_, count, y + (size_t) first * m.rows, st);
    }
}

void PromptPath::experts(int l, const float* lat, const int32_t* ids, int rows, float* out, hipStream_t st) {
    const Geometry& g = m_.geo();
    const int NE = g.n_expert, k = g.n_used, LT = g.n_latent, F = g.n_ff_exp, P = rows * k;
    bk::moe_sort(ids, rows, k, NE, sort_scr_, bounds_, tok_, dst_, exp_, st);
    mmq::quantize(lat, tok_, xq_lat_, kTypeMxfp4, LT, LT, P, st);
    if (staging_) runtime::require(hipStreamWaitEvent(st, copied_[l & 1], 0), "waiting for prompt expert copies");
    mmq::Product up;
    up.type = kTypeMxfp4;
    up.w_rows = F;
    up.w_cols = LT;
    up.n = NE;
    up.w_ptrs = up_ptrs_ + (size_t) l * NE;
    up.xq = xq_lat_;
    up.bounds = bounds_;
    up.ids = iota_;
    up.total_rows = P;
    up.max_rows = rows;
    up.dst = h_;
    up.ld_dst = F;
    mmq_->run(up, st);
    bk::softcap_relu2(h_, h_, (int64_t) P * F, g.clamp, st);
    mmq::quantize(h_, nullptr, xq_h_, kTypeMxfp4, F, F, P, st);
    mmq::Product dn = up;
    dn.w_rows = LT;
    dn.w_cols = F;
    dn.w_ptrs = dn_ptrs_ + (size_t) l * NE;
    dn.xq = xq_h_;
    dn.ids = dst_;
    dn.dst = out;
    dn.ld_dst = LT;
    mmq_->run(dn, st);
    if (staging_) {   // the buffer is free for the layer after the next
        runtime::require(hipEventRecord(done_[l & 1], st), "recording prompt expert release");
        if (l + 2 < g.n_moe) issue(l + 2);
    }
}

}  // namespace basalt::models::mistral5
