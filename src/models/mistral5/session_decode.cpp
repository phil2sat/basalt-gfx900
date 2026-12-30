// src/models/mistral5/session_decode.cpp - a Mistral 5 session's decode windows, the sampling calls on a window's rows, the
// experts' reports and SLEEP.
#include "models/mistral5/session_internal.hpp"
#include "basalt/models/mistral5/runtime.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "models/mistral5/experts.hpp"

#include <algorithm>

namespace basalt::models::mistral5 {
namespace bk = basalt::kernels;

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "mistral5: an empty window"};
    if (stale_ && r.pos > 0) return stale();
    if (r.pos + r.n_tokens > m_.context()) return {model::Status::Refused, "mistral5: the window runs past the context"};
    std::string err;
    if (!prompt_end(err)) return {model::Status::Error, "mistral5: " + err};
    stale_ = true;   // until the window is in
    if (!settle(r.pos, err)) return {model::Status::Error, "mistral5: " + err};
    hist_.resize((size_t) std::min<int64_t>(r.pos, (int64_t) hist_.size()));
    for (int t0 = 0; t0 < r.n_tokens; t0 += kRows) {
        const int n = std::min(kRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        if (t0 > 0 && !settle(r.pos + t0, err)) return {model::Status::Error, "mistral5: " + err};
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head, nullptr, err)) return {model::Status::Error, "mistral5: " + err};
        hist_.insert(hist_.end(), r.tokens + t0, r.tokens + t0 + n);
        head_rows_ = head;
        if (!want) continue;
        const int32_t* p = draw(r, t0, head, err);
        if (!p) return {model::Status::Error, "mistral5: the pick failed"};
        const hipError_t pick_sync = hipStreamSynchronize(stream_);
        if (pick_sync != hipSuccess)
            return {model::Status::Error, std::string("mistral5: the pick failed: ") + hipGetErrorString(pick_sync)};
        if (r.row_tokens) std::copy(p, p + n, r.row_tokens + t0);
        if (last && r.next_token) *r.next_token = p[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * g_.n_vocab, (size_t) g_.n_vocab * 4,
                              hipMemcpyDeviceToHost) != hipSuccess)
            return {model::Status::Error, "mistral5: copying the logits failed"};
    }
    if (const hipError_t status = hipStreamSynchronize(stream_); status != hipSuccess)
        return {model::Status::Error, std::string("mistral5: the window failed: ") + hipGetErrorString(status)};
    stale_ = false;
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    if (!bias) {
        d_bias_active_ = false;
        return {};
    }
    bool ok = true;
    if (!d_bias_) d_bias_ = static_cast<float*>(alloc((size_t) g_.n_vocab * sizeof(float), ok));
    if (!ok) {
        runtime::best_effort(hipGetLastError(), "reading HIP error after logit-bias allocation failure");
        return {model::Status::Error, "mistral5: out of device memory for logit bias"};
    }
    const hipError_t status = hipMemcpy(d_bias_, bias, (size_t) g_.n_vocab * sizeof(float), hipMemcpyHostToDevice);
    if (status != hipSuccess)
        return {model::Status::Error, std::string("mistral5: copying logit bias failed: ") + hipGetErrorString(status)};
    d_bias_active_ = true;
    return {};
}

model::Result Session::resample_row(int row, const float* bias, int32_t& token) {
    if (row < 0 || row >= head_rows_)
        return {model::Status::Error, "mistral5: the row is not in the last window"};

    const float* effective_bias = d_bias_active_ ? d_bias_ : nullptr;
    if (bias) {
        bool ok = true;
        if (!d_bias_tmp_) d_bias_tmp_ = static_cast<float*>(alloc((size_t) g_.n_vocab * sizeof(float), ok));
        if (!ok) {
            runtime::best_effort(hipGetLastError(), "reading HIP error after temporary logit-bias allocation failure");
            return {model::Status::Error, "mistral5: out of device memory for temporary logit bias"};
        }
        std::string err;
        if (!runtime::check(hipMemcpyAsync(d_bias_tmp_, bias, (size_t) g_.n_vocab * sizeof(float),
                                           hipMemcpyHostToDevice, stream_),
                            "copying the grammar logit bias", err))
            return {model::Status::Error, "mistral5: " + err};
        if (d_bias_active_) {
            bk::add_values(d_bias_, d_bias_tmp_, d_bias_tmp_, g_.n_vocab, stream_);
        }
        effective_bias = d_bias_tmp_;
    }

    bk::SamplerParams params = sampling_;
    params.counter += (uint64_t) row;
    params.logit_bias = effective_bias;
    const int32_t* history = history_len_ > 0 ? d_hist_ + (size_t) row * history_len_ : nullptr;
    bk::sample_tokens(logits_ + (size_t) row * g_.n_vocab, 1, g_.n_vocab, history, history_len_, params,
                      pick_ + 24, stream_);
    if (const hipError_t status = hipMemcpyAsync(pick_h_, pick_ + 24, sizeof(int32_t), hipMemcpyDeviceToHost, stream_);
        status != hipSuccess)
        return {model::Status::Error, std::string("mistral5: copying the resampled token failed: ") + hipGetErrorString(status)};
    if (const hipError_t status = hipStreamSynchronize(stream_); status != hipSuccess)
        return {model::Status::Error, std::string("mistral5: waiting for the resampled token failed: ") + hipGetErrorString(status)};
    token = pick_h_[0];
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_ || top < 0 || top > bk::kLogprobMaxTop)
        return {model::Status::Error, "mistral5: invalid rows or top count for log probabilities"};
    std::string err;
    if (!runtime::check(hipMemcpyAsync(pick_ + 16, picks, (size_t) n * sizeof(int32_t), hipMemcpyHostToDevice, stream_),
                        "copying log-probability picks", err))
        return {model::Status::Error, "mistral5: " + err};
    float* d_out = lp_ + bk::row_logprobs_scratch_floats(n, g_.n_vocab);
    bk::row_logprobs(logits_ + (size_t) row0 * g_.n_vocab, n, g_.n_vocab, pick_ + 16, top, d_out, lp_, stream_);
    if (!runtime::check(hipMemcpyAsync(out, d_out, (size_t) n * bk::kLogprobStride * sizeof(float),
                                       hipMemcpyDeviceToHost, stream_),
                        "copying log probabilities", err) ||
        !runtime::check(hipStreamSynchronize(stream_), "waiting for log probabilities", err))
        return {model::Status::Error, "mistral5: " + err};
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "mistral5: no logits for that row"};
    if (const hipError_t status =
            core::device_copy(out, logits_ + (size_t) row * g_.n_vocab, (size_t) g_.n_vocab * 4, hipMemcpyDeviceToHost);
        status != hipSuccess)
        return {model::Status::Error, std::string("mistral5: copying the logits failed: ") + hipGetErrorString(status)};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    hist_.assign(tokens, tokens + n);
    return {};
}

std::string Session::info_words() const {
    const core::ExpertTier* tier = m_.tier();
    std::string words = m_.kv_fmt() == KvFmt::Bf16 ? "kv=bf16" :
                        (m_.kv_fmt() == KvFmt::Fp8 ? "kv=fp8" : "kv=int8");
    if (tier) {
        words += " expert_slots=" + std::to_string(tier->gpu_slots());
        words += " expert_hits=" + std::to_string(tier->hits());
        words += " expert_lookups=" + std::to_string(tier->lookups());
        words += " expert_offloaded=" + std::to_string(tier->offloaded());
        words += " expert_file_lookups=" + std::to_string(tier->file_lookups());
    }
    return words;
}

Session::ExpertCounts Session::expert_counts() const {
    const core::ExpertTier* t = m_.tier();
    if (t && m_.experts()->off_card()) return {t->hits(), t->lookups(), t->offloaded(), t->file_lookups()};
    return {lookups_, lookups_, 0, 0};
}

std::vector<Session::CardExperts> Session::experts_by_card() const {
    std::vector<CardExperts> result;
    const core::ExpertTier* const tier = m_.tier();
    if (!tier) return result;
    for (const core::ExpertTier::CardSlots& card : tier->slots_by_card())
        result.push_back({card.device, card.slots, card.bytes});
    return result;
}

// SLEEP: the card's expert copies go back to the driver (every expert is in RAM); WAKE takes them again, refilled with the
// ones it held.
model::Result Session::set_low_memory(bool low, int64_t& expert_slots) {
    std::string e;
    core::ExpertTier* t = m_.tier();
    if (const hipError_t status = hipStreamSynchronize(stream_); status != hipSuccess)
        return {model::Status::Error, std::string("mistral5: the session stream failed: ") + hipGetErrorString(status)};
    if (!prompt_end(e)) return {model::Status::Error, "mistral5: " + e};
    if (!m_.experts()->prompt_begin(stream_, e))
        return {model::Status::Error, "mistral5: " + e};
    if (const hipError_t status = hipStreamSynchronize(stream_); status != hipSuccess)
        return {model::Status::Error, std::string("mistral5: ") + hipGetErrorString(status)};
    if (low) {
        t->lend_all();
    } else {
        if (!t->reclaim(e, true)) return {model::Status::Error, "mistral5: " + e};
        t->grow();
    }
    if (!m_.experts()->prompt_begin(stream_, e) || hipStreamSynchronize(stream_) != hipSuccess)
        return {model::Status::Error, "mistral5: " + e};
    expert_slots = t->gpu_slots();
    return {};
}

}  // namespace basalt::models::mistral5
