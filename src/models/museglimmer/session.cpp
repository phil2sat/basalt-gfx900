// src/models/museglimmer/session.cpp - a Muse Glimmer session: caches, scratch, and the layer stack over the shared
// gfx900 products (native_mmvq for a decode window, prefill::mmq for a prompt chunk).
#include "models/museglimmer/session.hpp"

#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/models/museglimmer/kernels.hpp"
#include "basalt/prefill/moe_mmq.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/log.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace basalt::models::museglimmer {
namespace bk = basalt::kernels;
namespace mmq = basalt::prefill::mmq;

namespace {

constexpr int64_t kSlack = 128;   // rows past the last a product's row map may name

// BASALT_MG_TIMING=1: the GPU milliseconds of each forward phase (hipEvents on the session stream: attention
// projections, attention + qk prepare, o projection + post norm, FFN, head), summed over the layers and printed to
// stderr after every decode window.  A diagnostic: nothing is recorded or printed without the variable.
struct Timing {
    bool on = false;
    std::vector<hipEvent_t> ev;   // kPhases events a layer, kPhases - 1 intervals
    static constexpr int kPhases = 9;
    double attn_proj = 0, attn = 0, attn_out = 0, ffn = 0, up = 0, glu = 0, down = 0, post = 0;
    Timing() {
        const char* v = std::getenv("BASALT_MG_TIMING");
        on = v != nullptr && v[0] == '1';
        if (!on) return;
        ev.resize((size_t) kLayers * kPhases);
        for (hipEvent_t& e : ev) (void) hipEventCreate(&e);
    }
    ~Timing() {
        for (hipEvent_t& e : ev) (void) hipEventDestroy(e);
    }
    void mark(int layer, int phase, hipStream_t st) {
        if (on) (void) hipEventRecord(ev[(size_t) layer * kPhases + phase], st);
    }
    void collect() {
        if (!on) return;
        attn_proj = attn = attn_out = ffn = up = glu = down = post = 0;
        for (int l = 0; l < kLayers; ++l) {
            double ms[8] = {};
            for (int i = 0; i < 8; ++i) {
                float t = 0.0f;
                (void) hipEventElapsedTime(&t, ev[(size_t) l * kPhases + i], ev[(size_t) l * kPhases + i + 1]);
                ms[i] = (double) t;
            }
            attn_proj += ms[0];
            attn += ms[1];
            attn_out += ms[2];
            ffn += ms[3];
            up += ms[4];
            glu += ms[5];
            down += ms[6];
            post += ms[7];
        }
    }
};

bool check_hip(hipError_t e, const char* what, std::string& err) {
    if (e == hipSuccess) return true;
    err = std::string(what) + ": " + hipGetErrorString(e);
    return false;
}

int64_t pairs_key(const Mat& m) { return ((int64_t) m.type << 32) ^ m.rows; }

}  // namespace

void* Session::alloc_dev(uint64_t bytes) {
    void* p = nullptr;
    if (hipMalloc(&p, bytes) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

Session::Session(Model& model, std::string& err) : m_(model) {
    if (!check_hip(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking), "creating the session stream", err)) return;
    const int64_t ctx = m_.context();
    // the caches
    caps_.resize((size_t) kLayers);
    k_layers_.resize((size_t) kLayers, nullptr);
    v_layers_.resize((size_t) kLayers, nullptr);
    kv_bytes_ = 0;
    for (int l = 0; l < kLayers; ++l) kv_bytes_ += (uint64_t) layer_cells(l, ctx) * kKvHeads * kHeadDim * 2 * 2;
    void* kv = nullptr;
    if (!check_hip(hipMalloc(&kv, (size_t) kv_bytes_), "allocating the KV caches", err)) return;
    dev_.push_back(kv);
    kv_ = kv;
    uint64_t at = 0;
    for (int l = 0; l < kLayers; ++l) {
        caps_[(size_t) l] = layer_cells(l, ctx);
        const uint64_t one = (uint64_t) caps_[(size_t) l] * kKvHeads * kHeadDim * 2;   // bytes of K (or V)
        k_layers_[(size_t) l] = (uint16_t*) ((uint8_t*) kv + at);
        v_layers_[(size_t) l] = (uint16_t*) ((uint8_t*) kv + at + one);
        at += 2 * one;
    }
    // the scratch
    const int64_t rows = kChunk + kSlack;
    auto take = [&](uint64_t bytes) -> void* {
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) {
            (void) hipGetLastError();
            err = "out of device memory for the session scratch";
            return nullptr;
        }
        dev_.push_back(p);
        return p;
    };
    const uint64_t wide = (uint64_t) std::max<int64_t>({kEmbd, kFf, kQDim});
    h_ = (float*) take((uint64_t) rows * kEmbd * 4);
    xn_ = h_ ? (float*) take((uint64_t) rows * kEmbd * 4) : nullptr;
    tmp_ = h_ ? (float*) take((uint64_t) rows * kEmbd * 4) : nullptr;
    q_ = h_ ? (float*) take((uint64_t) rows * kQDim * 4) : nullptr;
    qo_ = h_ ? (float*) take((uint64_t) rows * kQDim * 4) : nullptr;
    attn_ = h_ ? (float*) take((uint64_t) rows * kQDim * 4) : nullptr;
    gate_ = h_ ? (float*) take((uint64_t) rows * kQDim * 4) : nullptr;
    k_ = h_ ? (float*) take((uint64_t) rows * kKvDim * 4) : nullptr;
    v_ = h_ ? (float*) take((uint64_t) rows * kKvDim * 4) : nullptr;
    gu_ = h_ ? (float*) take((uint64_t) rows * kFf * 4) : nullptr;
    up_ = h_ ? (float*) take((uint64_t) rows * kFf * 4) : nullptr;
    hf_ = h_ ? (float*) take((uint64_t) rows * kFf * 4) : nullptr;
    logits_ = h_ ? (float*) take((uint64_t) kWindowRows * kVocab * 4) : nullptr;
    work_ = h_ ? (float*) take((uint64_t) decode_work_floats(kWindowRows) * 4) : nullptr;
    q8_1_ = h_ ? take((uint64_t) bk::native_q8_1_bytes((int) wide, kWindowRows)) : nullptr;
    xq_ = h_ ? take((uint64_t) std::max(mmq::q8_bytes(kChunk, kFf), mmq::q8_bytes(kChunk, kEmbd))) : nullptr;
    ids_ = h_ ? (int32_t*) take((uint64_t) (rows + kSlack) * 4) : nullptr;
    bounds_ = h_ ? (int32_t*) take((uint64_t) 2 * (kChunk + 1) * 4) : nullptr;
    pos_d_ = h_ ? (int32_t*) take((uint64_t) kChunk * 3 * 4) : nullptr;
    pick_ = h_ ? (int32_t*) take((uint64_t) kWindowRows * 4) : nullptr;
    if (h_ && hipHostMalloc((void**) &pick_h_, (size_t) kWindowRows * 4, hipHostMallocDefault) != hipSuccess) {
        (void) hipGetLastError();
        pick_h_ = nullptr;
    }
    if (!h_ || !xn_ || !tmp_ || !q_ || !qo_ || !attn_ || !gate_ || !k_ || !v_ || !gu_ || !up_ || !hf_ || !logits_ ||
        !work_ || !q8_1_ || !xq_ || !ids_ || !bounds_ || !pos_d_ || !pick_ || !pick_h_) {
        if (err.empty()) err = "out of device memory for the session scratch";
        return;
    }
    mmq_ctx_ = new mmq::Context();
    std::vector<int32_t> tab((size_t) 2 * (kChunk + 1), 0);
    for (int n = 0; n <= kChunk; ++n) tab[(size_t) 2 * n + 1] = n;
    std::vector<int32_t> ids((size_t) (rows + kSlack));
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = (int32_t) i;
    if (!check_hip(core::device_copy(bounds_, tab.data(), tab.size() * 4, hipMemcpyHostToDevice), "initializing MMQ bounds", err) ||
        !check_hip(core::device_copy(ids_, ids.data(), ids.size() * 4, hipMemcpyHostToDevice), "initializing MMQ rows", err))
        return;
}

Session::~Session() {
    if (stream_) (void) hipStreamSynchronize(stream_);
    delete static_cast<mmq::Context*>(mmq_ctx_);
    for (void* p : dev_) (void) hipFree(p);
    if (hist_d_) (void) hipFree(hist_d_);
    if (pick_h_) (void) hipHostFree(pick_h_);
    if (stream_) (void) hipStreamDestroy(stream_);
}

bool Session::mmq_ok(const Mat& m) {
    // BASALT_MG_NOMMQ=1: the prompt chunk runs the single-window kernel 8 rows at a time instead (diagnostic A/B)
    static const bool no_mmq = std::getenv("BASALT_MG_NOMMQ") != nullptr && std::getenv("BASALT_MG_NOMMQ")[0] == '1';
    if (no_mmq || !mmq::built() || !mmq::fits(m.type, m.rows)) return false;
    const int64_t key = pairs_key(m);
    if (std::find(mmq_loaded_.begin(), mmq_loaded_.end(), key) == mmq_loaded_.end()) {
        mmq::load(m.type, m.rows);
        mmq_loaded_.push_back(key);
    }
    return true;
}

void Session::project(const Mat& m, const float* x, float* y, int64_t n) {
    if (n <= 0 || m.rows <= 0) return;
    if (n <= kWindowRows) {
        bk::native_quantize_q8_1(x, q8_1_, (int) m.cols, (int) n, stream_);
        bk::native_mmvq(m.type, m.w, q8_1_, y, (int) m.cols, (int) m.rows, (int) n, stream_);
        return;
    }
    if (mmq_ok(m)) {
        mmq::quantize(x, nullptr, xq_, m.type, m.cols, m.cols, n, stream_);
        mmq::Product p;
        p.w = m.w;
        p.type = m.type;
        p.w_rows = m.rows;
        p.w_cols = m.cols;
        p.expert_bytes = mmq::matrix_bytes(m.type, m.rows, m.cols);
        p.n = 1;
        p.xq = xq_;
        p.bounds = bounds_ + 2 * n;
        p.ids = ids_;
        p.total_rows = n;
        p.max_rows = n;
        p.dst = y;
        p.ld_dst = m.rows;
        static_cast<mmq::Context*>(mmq_ctx_)->run(p, stream_);
        return;
    }
    for (int64_t c0 = 0; c0 < n; c0 += kWindowRows) {
        const int nc = (int) std::min<int64_t>(kWindowRows, n - c0);
        bk::native_quantize_q8_1(x + c0 * m.cols, q8_1_, (int) m.cols, nc, stream_);
        bk::native_mmvq(m.type, m.w, q8_1_, y + c0 * m.rows, (int) m.cols, (int) m.rows, nc, stream_);
    }
}

bool Session::forward(const int32_t* tokens, int n, int64_t pos0, int head_rows) {
    const float eps = m_.rms_eps();
    static Timing tm;
    // the embedding rows: dequantized one row each, then the weightless norm
    for (int t = 0; t < n; ++t) {
        const int32_t id = tokens[t];
        if (id < 0 || id >= kVocab) return false;
        bk::dequant_f32(m_.embedding().type, m_.embedding().w, id, 1, kEmbd, h_ + (int64_t) t * kEmbd, stream_);
    }
    rms_norm_rows_noweight(h_, h_, n, kEmbd, eps, stream_);
    // the rows' positions (all three rope axes carry the position)
    std::vector<int32_t> pos((size_t) 3 * n);
    for (int t = 0; t < n; ++t) pos[(size_t) 3 * t] = pos[(size_t) 3 * t + 1] = pos[(size_t) 3 * t + 2] = (int32_t) (pos0 + t);
    if (hipMemcpyAsync(pos_d_, pos.data(), pos.size() * 4, hipMemcpyHostToDevice, stream_) != hipSuccess) return false;

    const std::vector<LayerWeights>& layers = m_.layers();
    for (int l = 0; l < kLayers; ++l) {
        const LayerWeights& w = layers[(size_t) l];
        const bool global = is_global(l);
        const int64_t cap = caps_[(size_t) l];
        const int64_t window = global ? cap : kWindow;
        tm.mark(l, 0, stream_);
        bk::rms_norm_rows(h_, w.attn_norm, xn_, n, kEmbd, eps, stream_);
        project(w.q, xn_, q_, n);
        project(w.k, xn_, k_, n);
        project(w.v, xn_, v_, n);
        project(w.gate, xn_, gate_, n);
        tm.mark(l, 1, stream_);
        bk::RopeSpec rope;
        rope.rot = global ? 0 : kHeadDim;   // a global layer carries no rotary positions
        rope.consecutive = true;            // llama.cpp's normal RoPE: the GGUF's q/k rows are stored that way
        rope.theta = kTheta;
        bk::attn_qk_prepare(q_, k_, v_, w.q_norm, w.k_norm, eps, rope, pos_d_, n, kHeads, kKvHeads, qo_,
                            k_layers_[(size_t) l], v_layers_[(size_t) l], pos0, stream_, kHeadDim, false, cap);
        if (n <= kWindowRows)
            attn_decode(qo_, k_layers_[(size_t) l], v_layers_[(size_t) l], pos0, n, window, cap, work_, attn_, stream_);
        else
            attn_prompt(qo_, k_layers_[(size_t) l], v_layers_[(size_t) l], pos0, n, window, cap, work_, attn_, stream_);
        attn_gate_mul(attn_, gate_, (int64_t) n * kQDim, stream_);
        tm.mark(l, 2, stream_);
        project(w.o, attn_, tmp_, n);
        bk::rms_norm_rows(tmp_, w.post_attn_norm, tmp_, n, kEmbd, kPostEps, stream_);
        bk::add_scaled(h_, tmp_, nullptr, (int64_t) n * kEmbd, stream_);
        tm.mark(l, 3, stream_);
        bk::rms_norm_rows(h_, w.ffn_norm, xn_, n, kEmbd, eps, stream_);
        project(w.ffn_gate, xn_, gu_, n);
        tm.mark(l, 4, stream_);
        project(w.ffn_up, xn_, up_, n);
        tm.mark(l, 5, stream_);
        bk::swiglu_scaled(gu_, up_, nullptr, nullptr, hf_, n, kFf, kFf, stream_);
        tm.mark(l, 6, stream_);
        project(w.ffn_down, hf_, tmp_, n);
        tm.mark(l, 7, stream_);
        bk::rms_norm_rows(tmp_, w.post_ffn_norm, tmp_, n, kEmbd, kPostEps, stream_);
        bk::add_scaled(h_, tmp_, nullptr, (int64_t) n * kEmbd, stream_);
        tm.mark(l, 8, stream_);
    }
    if (head_rows > 0) {
        const int64_t first = (int64_t) n - head_rows;
        bk::rms_norm_rows(h_ + first * kEmbd, m_.output_norm(), xn_, head_rows, kEmbd, eps, stream_);
        project(m_.head(), xn_, logits_, head_rows);
        logit_softcap(logits_, (int64_t) head_rows * kVocab, m_.logit_scale(), m_.softcap(), stream_);
    }
    if (tm.on) {
        (void) hipStreamSynchronize(stream_);
        tm.collect();
        std::fprintf(stderr,
                     "mg timing (n=%d): attn_proj %.2f attn %.2f attn_out %.2f | ffn %.2f (norm+gate %.2f up %.2f "
                     "glu %.2f down %.2f post %.2f) ms\n", n, tm.attn_proj, tm.attn, tm.attn_out,
                     tm.ffn + tm.up + tm.glu + tm.down + tm.post, tm.ffn, tm.up, tm.glu, tm.down, tm.post);
    }
    return true;
}

model::Result Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens < 1) return {model::Status::Error, "museglimmer: an empty window"};
    if (r.pos < 0 || r.pos + r.n_tokens > m_.context())
        return {model::Status::Refused, "museglimmer: the window runs past the context"};
    for (int t0 = 0; t0 < r.n_tokens; t0 += kWindowRows) {
        const int n = std::min(kWindowRows, r.n_tokens - t0);
        const bool last = t0 + n == r.n_tokens;
        const bool want = r.row_tokens || (last && (r.next_token || r.logits));
        const int head = !want ? 0 : r.row_tokens ? n : 1;
        if (!forward(r.tokens + t0, n, r.pos + t0, head))
            return {model::Status::Error, "museglimmer: the forward window failed"};
        head_rows_ = head;
        if (!want) continue;
        bk::SamplerParams sp;
        if (r.sampling) sp = *r.sampling;
        else {
            sp.greedy = true;
            sp.temperature = 0.0f;
        }
        sp.counter += (uint64_t) t0;
        sp.logit_bias = logit_bias_;
        sampling_ = sp;
        logit_bias_ = nullptr;
        history_len_ = r.history != nullptr ? r.history_len : 0;
        if (history_len_ > 0) {
            const size_t need = (size_t) n * (size_t) history_len_;
            if (need > hist_cap_) {
                if (hist_d_) (void) hipFree(hist_d_);
    if (pick_h_) (void) hipHostFree(pick_h_);
                hist_d_ = nullptr;
                hist_cap_ = 0;
                if (hipMalloc(&hist_d_, need * 4) != hipSuccess) {
                    (void) hipGetLastError();
                    return {model::Status::Error, "museglimmer: out of device memory for the sampling history"};
                }
                hist_cap_ = need;
            }
            if (hipMemcpyAsync(hist_d_, r.history + (size_t) t0 * history_len_, (size_t) n * history_len_ * 4,
                               hipMemcpyHostToDevice, stream_) != hipSuccess)
                return {model::Status::Error, "museglimmer: copying the sampling history failed"};
        }
        bk::sample_tokens(logits_, head, kVocab, history_len_ > 0 ? hist_d_ : nullptr, history_len_, sp, pick_, stream_);
        if (hipMemcpyAsync(pick_h_, pick_, (size_t) n * 4, hipMemcpyDeviceToHost, stream_) != hipSuccess ||
            hipStreamSynchronize(stream_) != hipSuccess)
            return {model::Status::Error, "museglimmer: the pick failed"};
        if (r.row_tokens) std::memcpy(r.row_tokens + t0, pick_h_, (size_t) n * 4);
        if (last && r.next_token) *r.next_token = pick_h_[head - 1];
        if (last && r.logits &&
            core::device_copy(r.logits, logits_ + (size_t) (head - 1) * kVocab, (size_t) kVocab * 4, hipMemcpyDeviceToHost) !=
                hipSuccess)
            return {model::Status::Error, "museglimmer: copying the logits failed"};
    }
    if (hipStreamSynchronize(stream_) != hipSuccess)
        return {model::Status::Error, "museglimmer: the window failed"};
    return {};
}

model::Result Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens < 1) return {};
    if (r.pos < 0 || r.pos + r.n_tokens > m_.context())
        return {model::Status::Refused, "museglimmer: the prompt runs past the context"};
    for (int t0 = 0; t0 < r.n_tokens; t0 += kChunk) {
        const int n = std::min(kChunk, r.n_tokens - t0);
        if (!forward(r.tokens + t0, n, r.pos + t0, 0))
            return {model::Status::Error, "museglimmer: the forward chunk failed"};
        if (r.progress) r.progress(t0 + n);
        if (r.stop && r.stop()) break;
    }
    if (hipStreamSynchronize(stream_) != hipSuccess)
        return {model::Status::Error, "museglimmer: the prompt chunk failed"};
    return {};
}

model::Result Session::set_history(const int32_t* tokens, int64_t n) {
    (void) tokens;
    (void) n;
    return {};
}

model::Result Session::copy_logits(int row, float* out) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: no logits for that row"};
    if (core::device_copy(out, logits_ + (size_t) row * kVocab, (size_t) kVocab * 4, hipMemcpyDeviceToHost) != hipSuccess)
        return {model::Status::Error, "museglimmer: copying the logits failed"};
    return {};
}

// the running state: the caches as they lie (a ring holds cell c at c % capacity, so a restore at the same position
// finds every cell where it was) and the position they are valid to, on the host
model::Result Session::running_state(int64_t pos, bool save, core::RunningState& s) {
    if (save) {
        if (hipStreamSynchronize(stream_) != hipSuccess)
            return {model::Status::Error, "museglimmer: the session stream failed"};
        s.head.assign((const uint8_t*) &pos, (const uint8_t*) &pos + sizeof pos);
    } else {
        s.head.assign(sizeof(int64_t), 0);
    }
    s.regions.clear();
    s.regions.push_back({kv_, (size_t) kv_bytes_});
    s.stream = stream_;
    s.peer_regions.clear();
    return {};
}

model::Result Session::running_restored(int64_t pos, const uint8_t* head) {
    int64_t saved = 0;
    std::memcpy(&saved, head, sizeof saved);
    if (saved != pos) return {model::Status::Error, "museglimmer: the checkpoint's position differs from the restore's"};
    return {};
}

model::Result Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 < 0 || n < 1 || row0 + n > head_rows_)
        return {model::Status::Error, "museglimmer: the session keeps the last window's logits only"};
    if (top < 0 || top > bk::kLogprobMaxTop) return {model::Status::Error, "museglimmer: top is outside 0..20"};
    if (!lp_out_) {
        lp_picks_ = (int32_t*) alloc_dev((uint64_t) kWindowRows * 4);
        lp_out_ = (float*) alloc_dev((uint64_t) kWindowRows * bk::kLogprobStride * 4);
        lp_scr_ = (float*) alloc_dev((uint64_t) bk::row_logprobs_scratch_floats(kWindowRows, kVocab) * 4);
        if (!lp_picks_ || !lp_out_ || !lp_scr_)
            return {model::Status::Error, "museglimmer: out of device memory for the log probabilities"};
    }
    if (hipMemcpyAsync(lp_picks_, picks, (size_t) n * 4, hipMemcpyHostToDevice, stream_) != hipSuccess)
        return {model::Status::Error, "museglimmer: copying the picks failed"};
    bk::row_logprobs(logits_ + (size_t) row0 * kVocab, n, kVocab, lp_picks_, top, lp_out_, lp_scr_, stream_);
    if (hipMemcpyAsync(out, lp_out_, (size_t) n * bk::kLogprobStride * 4, hipMemcpyDeviceToHost, stream_) != hipSuccess ||
        hipStreamSynchronize(stream_) != hipSuccess)
        return {model::Status::Error, "museglimmer: the log probabilities failed"};
    return {};
}

model::Result Session::set_logit_bias(const float* bias) {
    logit_bias_ = bias;
    return {};
}

model::Result Session::resample_row(int row, const float* bias, int32_t& token) {
    if (row < 0 || row >= head_rows_) return {model::Status::Error, "museglimmer: the row is not in the last window"};
    kernels::SamplerParams sp = sampling_;
    sp.logit_bias = bias;
    kernels::sample_tokens(logits_ + (size_t) row * kVocab, 1, kVocab, nullptr, 0, sp, pick_, stream_);
    if (hipMemcpyAsync(pick_h_, pick_, 4, hipMemcpyDeviceToHost, stream_) != hipSuccess ||
        hipStreamSynchronize(stream_) != hipSuccess)
        return {model::Status::Error, "museglimmer: the draw failed"};
    token = pick_h_[0];
    return {};
}

std::string Session::info_words() const {
    char buf[160];
    std::snprintf(buf, sizeof buf, "kv=fp16 kv_bytes=%lld weights=%lld dense=1", (long long) kv_bytes_,
                  (long long) m_.weight_bytes());
    return buf;
}

std::unique_ptr<model::ModelSession> make_session(Model& model, std::string& err) {
    auto s = std::make_unique<Session>(model, err);
    if (!err.empty()) return nullptr;
    return s;
}

}  // namespace basalt::models::museglimmer
