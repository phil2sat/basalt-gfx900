// src/models/mistral5/prefill.cpp - the batched prompt chunk (T tokens): the projections through qwen4exp's prompt
// GEMM (mistral5_gemm), the layer math through the T-token kernels of kernels/prefill_ops.cu, the routed experts
// grouped by expert: their blobs streamed into a VRAM staging ring and multiplied by iq_mmvq with one column a
// routed row (so one blob read serves every row that routes to it).
#include "models/mistral5/engine.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/mistral5/runtime.hpp"

#include "basalt/log.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/row_norm.hpp"
#include "models/mistral5/kernels/ops.hpp"
#include "basalt/prefill/moe_mmq.hpp"
#include "basalt/models/qwen4exp/prefill/gemm.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/models/qwen4exp/kernels/native_gdn_preprocess.hpp"
// the fork's gfx900 DeltaProduct helpers (see engine.cpp for the same reuse)
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/models/qwen4exp/kernels/native_gdn.hpp"
#include "basalt/models/qwen4exp/kernels/native_gr_norm.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <map>
#include <future>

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
    void* xq = nullptr;            ///< q8_1 rows for MMQ (one expert group)
    void* xq_dense = nullptr;      ///< q8_1 rows for MMQ (a chunk's activation)
    void* mmq_ctx = nullptr;       ///< basalt::prefill::mmq::Context
    int32_t* iota = nullptr;       ///< 0..T_cap-1 (MMQ's row map: dst row = its own)
    int32_t* bounds_dev = nullptr; ///< {0, rows} for the current product
    uint16_t* x16 = nullptr;       ///< BF16 activations of a dense product
    basalt::prefill::Gemm gemm;    ///< the dense product (GGUF blocks -> BF16 scratch, bf16 GEMM)
    void* stage = nullptr;          ///< one expert blob staged (the largest)
    static constexpr int kRing = 32;   ///< staging ring slots, H2D on a second stream overlapping the compute
    void* ring = nullptr;           ///< kRing x the largest blob
    int64_t ring_blob = 0;
    static constexpr int kHostRing = 8;   ///< pinned host slots, matching the producer's eight-expert lookahead
    uint8_t* host_ring = nullptr;
    bool host_busy[kHostRing] = {};
    void* ev_host_done[kHostRing] = {nullptr};
    void* copy_stream = nullptr;
    void* ev_ready[kRing] = {nullptr};
    void* ev_done[kRing] = {nullptr};
    void *ev_c0 = nullptr, *ev_c1 = nullptr;   // timing: copy stream's span of one layer
    // the prompt chunk's CPU share (qwen4exp's prefill cpu_experts.cpp): the pool's pinned rows, its quantized
    // activations, the jobs, and a device staging buffer the rows are uploaded into for the weighted scatter
    std::vector<uint8_t> cpu_nact;
    std::vector<char> cpu_need;
    std::vector<kernels::cpu::ExpertJobMulti> cpu_jobs;
    float* cpu_rows = nullptr;      ///< the pool's output rows (page-locked, so the scatter upload is a real async copy)
    bool cpu_rows_pinned = false;
    size_t cpu_rows_cap = 0;
    float* cpu_dev = nullptr;
    int32_t* cpu_ids_dev = nullptr;
    float* cpu_w_dev = nullptr;
    static constexpr int64_t kCpuStage = 1024;   ///< rows one upload of the CPU's rows takes
    std::vector<uint8_t> h_act;     ///< host: quantized latents for the CPU misses
    std::vector<float> h_out;       ///< host: their outputs
    std::vector<float> h_latent;    ///< host copy of the chunk's latent
    std::vector<int32_t> h_ids;     ///< host copy of the chunk's routing
    std::vector<float> h_w;
    std::vector<int32_t> h_gids;    ///< the staged copy's host sources (must outlive the async copy)
    std::vector<float> h_gweights;
    float* idx_scores = nullptr;    ///< device: the indexer's scores of up to kIdxBatch query rows ([idx_scores_cap])
    size_t idx_scores_cap = 0;
    int32_t* idx_ids = nullptr;     ///< device: their top-k selections (kIdxBatch x idx_topk)
    static constexpr int64_t kIdxBatch = 64;
    float* idx_part = nullptr;      ///< device: the selected attention's per-chunk sums (kIdxBatch rows)

    /// Y[T][N] = X[T][K] . W[N][K]^T: W dequantized to BF16 in the GEMM scratch, X rounded to BF16, BF16 GEMM.
    void dense_gemm(const float* X, const void* W, int type, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                    hipStream_t S);
    /// Y[T][N] = X[T][K] . W[N][K]^T through MMQ (W the pack's GGUF blocks, X quantized to q8_1): one weight pass over
    /// all T rows, no BF16/FP16 conversion.
    void dense(const float* X, const void* W, int type, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               hipStream_t S);
    /// One MMQ product: `n` matrices `expert_bytes` apart, rows [bounds[e], bounds[e+1]) of `xq`.
    void product(const void* W, int type, int64_t w_rows, int64_t w_cols, const void* xq, int32_t n,
                 const int32_t* bounds, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst,
                 hipStream_t S);
};

namespace {

bool ck(hipError_t e, const char* what, std::string& err) {
    if (e == hipSuccess) return false;
    err = std::string(what) + ": " + hipGetErrorString(e);
    return true;
}

constexpr int kF32 = 0;
constexpr int64_t kExpChunk = 256;  ///< rows one MMQ call of an expert group takes

inline float sigmoidf(float x) { return 1.f / (1.f + std::exp(-x)); }

// MISTRAL5_PREFILL_TIME=1: wall-clock split of the chunk (with a sync at each boundary).
bool pf_time_on() {
    static const bool on = std::getenv("MISTRAL5_PREFILL_TIME") != nullptr;
    return on;
}
// diagnostics (wrong numbers, timing only): MISTRAL5_PREFILL_NOCOPY skips the expert H2D copies,
// MISTRAL5_PREFILL_NOCOMPUTE skips the expert math (keeps the copies).
bool pf_nocopy() {
    static const bool on = std::getenv("MISTRAL5_PREFILL_NOCOPY") != nullptr;
    return on;
}
bool pf_nocompute() {
    static const bool on = std::getenv("MISTRAL5_PREFILL_NOCOMPUTE") != nullptr;
    return on;
}
double pf_now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct PfAcc { double gemm = 0, gdp = 0, sdsa = 0, moe_host = 0, moe_dev = 0, moe_copy = 0, rest = 0; };
PfAcc g_pf_acc;

// The qwen4exp preprocessing kernels take at most 65535 rows/elements per call: slice the chunk's rows.
void l2_norm_rows(float* x, int64_t rows, int64_t cols, float eps, void* stream) {
    for (int64_t r0 = 0; r0 < rows; r0 += 65535) {
        const int64_t n = std::min<int64_t>(65535, rows - r0);
        kernels::native_gdn_l2_norm(x + r0 * cols, n, cols, eps, stream);
    }
}
void beta_sigmoid(float* x, int64_t n, void* stream) {
    for (int64_t r0 = 0; r0 < n; r0 += 65535) {
        const int64_t m = std::min<int64_t>(65535, n - r0);
        kernels::native_gdn_beta_gate(x + r0, m, stream);
    }
}


}  // namespace

// Lays the chunk's workspace out for Tcap rows.  `P` null: only counts the bytes (the VRAM the expert cache must leave
// free).  Every buffer is 256-byte aligned.
size_t Engine::prefill_layout(const Geometry& g, int64_t Tcap, PrefillCtx* P) {
    const int64_t E = g.n_embd, ns = g.n_stream, C = g.gdp_head * (g.gdp_d + g.gdp_r * (g.gdp_d + g.gdp_v));
    const int64_t h = g.gdp_head, d = g.gdp_d, v = g.gdp_v, r = g.gdp_r;
    const int64_t nh = g.n_head, hd = g.head_dim, L = g.latent, F = g.n_ff_exp, Fd = g.n_ff_dense;
    PrefillCtx scratch_ctx;                         // the counted pass fills this and throws it away
    PrefillCtx& Q = P ? *P : scratch_ctx;
    char* b = P ? (char*) P->base : nullptr;
    size_t off = 0;
    auto take = [&](size_t n) -> float* {
        off = (off + 255) / 256 * 256;
        float* ptr = P ? (float*) (b + off) : nullptr;
        off += n;
        return ptr;
    };
    auto fsz = [&](int64_t n) { return (size_t) n * 4; };
    Q.streams = take(fsz(Tcap * ns * E));
    Q.sum = take(fsz(Tcap * E));
    Q.cur = take(fsz(Tcap * E));
    Q.shortcut = take(fsz(Tcap * E));
    Q.update = take(fsz(Tcap * E));
    Q.qkv = take(fsz(Tcap * C));
    Q.mixed = take(fsz(Tcap * C));
    Q.q = take(fsz(Tcap * h * d));
    Q.k = take(fsz(Tcap * r * h * d));
    Q.vpad = take(fsz(Tcap * r * h * d));
    Q.beta = take(fsz(Tcap * h * r));
    Q.alpha = take(fsz(Tcap * h));
    Q.gate = take(fsz(Tcap * h));
    Q.gdpout = take(fsz(Tcap * h * d));
    Q.gated = take(fsz(Tcap * h * v));
    Q.gdpnorm = take(fsz(Tcap * h * v));
    Q.qv = take(fsz(Tcap * nh * hd));
    Q.attn = take(fsz(Tcap * nh * hd));
    Q.krow = take(fsz(Tcap * hd));
    Q.vrow = take(fsz(Tcap * hd));
    Q.kw = take(fsz(Tcap * g.idx_dim));
    Q.ki = take(fsz(Tcap * g.idx_dim));
    Q.qidx = take(fsz(Tcap * g.idx_head * g.idx_dim));
    Q.wraw = take(fsz(Tcap * g.idx_head));
    const int64_t widest = Fd > F ? Fd : F;
    Q.ffn = take(fsz(Tcap * widest));
    Q.ffn2 = take(fsz(Tcap * widest));
    Q.latent = take(fsz(Tcap * L));
    Q.comb = take(fsz(Tcap * L));
    Q.rlogit = take(fsz(Tcap * g.n_expert));
    Q.rw = take(fsz(Tcap * g.n_expert_used));
    Q.rids = (int32_t*) take(fsz(Tcap * g.n_expert_used));
    Q.gids = (int32_t*) take(fsz(Tcap * g.n_expert_used * 2 + 64));
    Q.gweights = take(fsz(Tcap * g.n_expert_used * 2 + 64));
    Q.gathered = take(fsz(Tcap * L));
    Q.yexp = take(fsz(Tcap * L));
    Q.logits = take(fsz(g.n_vocab));
    const int64_t widest_q = widest;
    Q.xq = (void*) take(basalt::prefill::mmq::q8_bytes(kExpChunk, widest_q));
    Q.xq_dense = (void*) take(basalt::prefill::mmq::q8_bytes(Tcap, widest_q));
    Q.cpu_dev = take(fsz(PrefillCtx::kCpuStage * L));
    Q.cpu_ids_dev = (int32_t*) take(fsz(Tcap * g.n_expert_used));
    Q.cpu_w_dev = take(fsz(Tcap * g.n_expert_used));
    Q.iota = (int32_t*) take((size_t) Tcap * 4);
    Q.bounds_dev = (int32_t*) take(64);
    Q.x16 = (uint16_t*) take((size_t) Tcap * (Fd > E ? Fd : E) * 2 + 512);
    Q.stage = (void*) take((size_t) 4 << 20);
    Q.ring_blob = (int64_t) kernels::cpu::expert_layout().max_blob;
    Q.ring = (void*) take((size_t) PrefillCtx::kRing * (size_t) Q.ring_blob);
    return off;
}

size_t Engine::prefill_bytes() const { return prefill_layout(*g_, std::max<int64_t>(1, g_prefill_chunk), nullptr); }

size_t Engine::prefill_host_bytes() const {
    if (pf_ == nullptr || pf_->host_ring == nullptr) return 0;
    return (size_t) PrefillCtx::kHostRing * (size_t) pf_->ring_blob;
}

bool Engine::prefill_prepare(std::string& err) {
    if (pf_ != nullptr) return true;
    pf_ = new PrefillCtx();
    pf_->T_cap = std::max<int64_t>(1, g_prefill_chunk);
    const size_t bytes = prefill_layout(*g_, pf_->T_cap, nullptr);
    if (ck(hipMalloc(&pf_->base, bytes), "prefill workspace allocation", err)) {
        prefill_destroy();
        return false;
    }
    prefill_layout(*g_, pf_->T_cap, pf_);
    if (ck(hipStreamCreateWithFlags((hipStream_t*) &pf_->copy_stream, hipStreamNonBlocking),
           "creating prefill copy stream", err)) {
        prefill_destroy();
        return false;
    }
    const size_t host_ring_bytes = (size_t) PrefillCtx::kHostRing * (size_t) pf_->ring_blob;
    if (pf_->ring_blob <= 0) {
        err = "invalid prefill expert blob size";
        prefill_destroy();
        return false;
    }
    if (hipHostMalloc((void**) &pf_->host_ring, host_ring_bytes, hipHostMallocDefault) != hipSuccess) {
        pf_->host_ring = nullptr;
        basalt::log::warn("basalt mistral5", "prefill: pinned expert staging unavailable; using direct host uploads");
    } else {
        for (int i = 0; i < PrefillCtx::kHostRing; ++i) {
            if (ck(hipEventCreateWithFlags((hipEvent_t*) &pf_->ev_host_done[i], hipEventDisableTiming),
                   "creating pinned staging event", err)) {
                prefill_destroy();
                return false;
            }
        }
    }
    for (int i = 0; i < PrefillCtx::kRing; ++i) {
        if (ck(hipEventCreateWithFlags((hipEvent_t*) &pf_->ev_ready[i], hipEventDisableTiming),
               "creating prefill ready event", err) ||
            ck(hipEventCreateWithFlags((hipEvent_t*) &pf_->ev_done[i], hipEventDisableTiming),
               "creating prefill done event", err) ||
            ck(hipEventRecord((hipEvent_t) pf_->ev_done[i], (hipStream_t) stream_),
               "recording prefill done event", err)) {
            prefill_destroy();
            return false;
        }
    }
    if (ck(hipEventCreateWithFlags((hipEvent_t*) &pf_->ev_c0, 0), "creating prefill timing event", err) ||
        ck(hipEventCreateWithFlags((hipEvent_t*) &pf_->ev_c1, 0), "creating prefill timing event", err)) {
        prefill_destroy();
        return false;
    }
    if (!pf_->gemm.init((void*) stream_, (int64_t) ((size_t) 8 << 20) / 2, err)) {
        prefill_destroy();
        return false;
    }
    pf_->mmq_ctx = new basalt::prefill::mmq::Context();
    {
        std::vector<int32_t> h((size_t) pf_->T_cap);
        for (int64_t i = 0; i < pf_->T_cap; ++i) h[(size_t) i] = (int32_t) i;
        if (ck(hipMemcpy(pf_->iota, h.data(), h.size() * 4, hipMemcpyHostToDevice),
               "uploading prefill row indices", err)) {
            prefill_destroy();
            return false;
        }
    }
    return true;
}

void Engine::PrefillCtx::product(const void* W, int type, int64_t w_rows, int64_t w_cols, const void* xq, int32_t n,
                                 const int32_t* bounds, int64_t total_rows, int64_t max_rows, float* dst,
                                 int64_t ld_dst, hipStream_t S) {
    static std::map<std::pair<int, int64_t>, bool> loaded;   // MMQ's tiles made resident once per (type, rows)
    if (loaded.emplace(std::make_pair(type, w_rows), true).second) basalt::prefill::mmq::load(type, w_rows);
    basalt::prefill::mmq::Product p;
    p.w = W;
    p.type = type;
    p.w_rows = w_rows;
    p.w_cols = w_cols;
    p.expert_bytes = 0;
    p.n = n;
    p.xq = xq;
    p.bounds = bounds;
    p.ids = iota;
    p.total_rows = total_rows;
    p.max_rows = max_rows;
    p.dst = dst;
    p.ld_dst = ld_dst;
    static_cast<basalt::prefill::mmq::Context*>(mmq_ctx)->run(p, S);
}

void Engine::PrefillCtx::dense_gemm(const float* X, const void* W, int type, float* Y, int64_t T, int64_t N,
                                    int64_t K, int64_t ldy, hipStream_t S) {
    if (ldy <= 0) ldy = N;
    if (type == kF32) {
        const auto* w = (const float*) W;
        if (ldy == N) {
            basalt::kernels::f32_rows_dot(X, w, Y, T, N, K, S);
        } else {
            for (int64_t t = 0; t < T; ++t) basalt::kernels::f32_rows_dot(X + t * K, w, Y + t * ldy, 1, N, K, S);
        }
        return;
    }
    if (!basalt::kernels::dequant_bf16_supported(type)) {
        // no BF16 decoder for this type (the i-quants, Q2_K, MXFP4, MXFP8): its own matrix-vector kernel, the rows
        // quantized to Q8_1, up to eight at a time
        const int64_t batch = ldy == N ? 8 : 1;
        for (int64_t t = 0; t < T; t += batch) {
            const int64_t c = std::min<int64_t>(batch, T - t);
            basalt::kernels::quantize_q8_1_rows(X + t * K, c, K, xq, S);
            basalt::kernels::iq_mmvq(type, W, xq, Y + t * ldy, (int) K, (int) N, (int) c, S);
        }
        return;
    }
    basalt::kernels::f32_to_bf16_bulk(X, x16, T * K, S);
    const int64_t cap = gemm.scratch_elems();
    if (N * K > cap) {
        const int64_t rows = cap / K;
        for (int64_t r0 = 0; r0 < N && rows > 0; r0 += rows) {
            const int64_t n = std::min<int64_t>(rows, N - r0);
            basalt::kernels::dequant_bf16(type, W, r0, n, K, gemm.scratch(), S);
            gemm.bf16(x16, gemm.scratch(), Y + r0, T, n, K, ldy, 0.0f);
        }
        return;
    }
    basalt::kernels::dequant_bf16(type, W, 0, N, K, gemm.scratch(), S);
    gemm.bf16(x16, gemm.scratch(), Y, T, N, K, ldy, 0.0f);
}

void Engine::PrefillCtx::dense(const float* X, const void* W, int type, float* Y, int64_t T, int64_t N,
                               int64_t K, int64_t ldy, hipStream_t S) {
    dense_gemm(X, W, type, Y, T, N, K, ldy, S);
}

bool Engine::prefill_tokens(SessionState& s, const int32_t* tokens, int64_t T, int64_t pos0, std::string& err,
                            const std::function<bool()>& stop, const std::function<void(int)>& live) {
    return prefill_input(s, tokens, nullptr, T, pos0, err, stop, live);
}

bool Engine::prefill_embeddings(SessionState& s, const float* embeddings, int64_t T, int64_t pos0,
                                std::string& err, const std::function<bool()>& stop,
                                const std::function<void(int)>& live) {
    return prefill_input(s, nullptr, embeddings, T, pos0, err, stop, live);
}

bool Engine::prefill_input(SessionState& s, const int32_t* tokens, const float* embeddings, int64_t T, int64_t pos0,
                           std::string& err, const std::function<bool()>& stop,
                           const std::function<void(int)>& live) {
    if (T <= 0) return true;
    if ((tokens == nullptr) == (embeddings == nullptr)) {
        err = "mistral5: prefill requires exactly one input source";
        return false;
    }
    const Geometry& g = *g_;
    const int64_t E = g.n_embd, ns = g.n_stream, C = g.gdp_head * (g.gdp_d + g.gdp_r * (g.gdp_d + g.gdp_v));
    const int64_t h = g.gdp_head, d = g.gdp_d, v = g.gdp_v, r = g.gdp_r;
    const int64_t nh = g.n_head, hd = g.head_dim, L = g.latent, F = g.n_ff_exp, Fd = g.n_ff_dense;
    auto S = (hipStream_t) stream_;
    if (T > g_prefill_chunk) T = g_prefill_chunk;
    if (pos0 < 0 || pos0 > s.max_ctx || T > s.max_ctx - pos0) {
        err = "mistral5: prefill positions exceed the allocated KV context";
        return false;
    }
    if (!tier_) {
        err = "mistral5: the Basalt expert tier is not attached for prefill";
        return false;
    }
    // Complete prior-window placements before taking read-only source pointers for this chunk.
    tier_->settle();
    tier_->begin_token((int) T);

    const auto w_start = std::chrono::steady_clock::now();
    const auto w_ms = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    // ---- the workspace, once (laid out at attach for g_prefill_chunk rows)
    if (pf_ == nullptr && !prefill_prepare(err)) return false;
    PrefillCtx& P = *pf_;

    // ---- embeddings: streams[t][s] = emb[tok] (replicated)
    {
        std::vector<float> host((size_t) T * ns * E, 0.f);
        for (int64_t tt = 0; tt < T; ++tt) {
            const float* row = embeddings != nullptr ? embeddings + (size_t) tt * (size_t) E : nullptr;
            if (row == nullptr) {
                if (!embed_row(tokens[tt], err)) return false;
                row = h_emb_.data();
            }
            std::memcpy(&host[(size_t) tt * ns * E], row, (size_t) E * 4);
            for (int64_t ss = 1; ss < ns; ++ss)
                std::memcpy(&host[(size_t) (tt * ns + ss) * E], &host[(size_t) (tt * ns) * E], (size_t) E * 4);
        }
        if (ck(hipMemcpyAsync(P.streams, host.data(), (size_t) T * ns * E * 4, hipMemcpyHostToDevice, S),
               "prefill streams", err))
            return false;
    }

    const auto w_embedded = std::chrono::steady_clock::now();

    for (int64_t l = 0; l < g.n_block; ++l) {
        if (stop && stop()) return true;
        const Block& blk = pack_->blocks[(size_t) l];
        const std::string pre = "blk." + std::to_string(l) + ".";
        stream_read_rows(P.sum, P.streams, f(pre + "hc_attn_read.weight"), T, E, (int) ns, stream_);
        kernels::rms_norm_rows(P.sum, f(pre + "attn_norm.weight"), P.cur, T, E, g.rms_eps, stream_);
        if (blk.ffn == Ffn::Moe) {
            stream_read_rows(P.sum, P.streams, f(pre + "hc_moe_read.weight"), T, E, (int) ns, stream_);
            kernels::rms_norm_rows(P.sum, f(pre + "ffn_pre_exp_norm.weight"), P.shortcut, T, E, g.rms_eps, stream_);
        }
        double t1 = 0;
        const auto mark = [&](double& dst, double& t) {
            if (!pf_time_on()) return true;
            if (ck(hipStreamSynchronize(S), "prefill timing sync", err)) return false;
            const double n = pf_now();
            dst += n - t;
            t = n;
            return true;
        };
        if (pf_time_on()) t1 = pf_now();
        if (blk.mixer == Mixer::Gdp) {
            // ---- projections (q, k, v in one row-major qkv layout, stride C)
            const TRef wq = t(pre + "attn_q.weight"), wk = t(pre + "attn_k.weight"), wv = t(pre + "attn_v.weight");
            P.dense(P.cur, wq.ptr, wq.type, P.qkv, T, h * d, E, C, S);
            P.dense(P.cur, wk.ptr, wk.type, P.qkv + h * d, T, h * d * r, E, C, S);
            P.dense(P.cur, wv.ptr, wv.type, P.qkv + h * d * (1 + r), T, h * v * r, E, C, S);
            const TRef wb = t(pre + "ssm_beta.weight"), wa = t(pre + "ssm_alpha.weight"),
                        wg = t(pre + "attn_gate.weight");
            P.dense(P.cur, wb.ptr, wb.type, P.beta, T, h * r, E, 0, S);
            P.dense(P.cur, wa.ptr, wa.type, P.alpha, T, h, E, 0, S);
            P.dense(P.cur, wg.ptr, wg.type, P.gated, T, h * v, E, 0, S);
            if (!mark(g_pf_acc.gemm, t1)) return false;
            float* history = s.conv + (size_t) gdp_slot_[(size_t) l] * (size_t) C * 3;
            gdp_conv_rows(history, P.qkv, f(pre + "ssm_conv1d.weight"), P.mixed, T, C, stream_);
            gdp_unpack_rows(P.mixed, P.q, P.k, P.vpad, T, h, d, v, r, stream_);
            l2_norm_rows(P.q, T * h, d, 1e-6f, stream_);
            l2_norm_rows(P.k, T * r * h, d, 1e-6f, stream_);
            beta_sigmoid(P.beta, T * h * r, stream_);
            gdp_gate_rows(P.alpha, f(pre + "ssm_dt.bias"), f(pre + "ssm_a.weight"), P.gate, T, h, stream_);
            float* state = s.gdn + (size_t) gdp_slot_[(size_t) l] * (size_t) h * d * d;
            gdp_scan_rows(state, P.q, P.k, P.vpad, P.gate, P.beta, P.gdpout, T, h, d, v, r, stream_);
            gdp_out_norm_rows(P.gdpout, P.gated, f(pre + "ssm_norm.weight"), P.gdpnorm, T, h, v, g.rms_eps, stream_);
            const TRef wo = t(pre + "attn_output.weight");
            if (!mark(g_pf_acc.gdp, t1)) return false;
            P.dense(P.gdpnorm, wo.ptr, wo.type, P.update, T, E, h * v, 0, S);
            if (!mark(g_pf_acc.gemm, t1)) return false;
        } else {
            const TRef wq = t(pre + "attn_q.weight"), wk = t(pre + "attn_k.weight"), wv = t(pre + "attn_v.weight");
            P.dense(P.cur, wq.ptr, wq.type, P.qv, T, nh * hd, E, 0, S);
            P.dense(P.cur, wk.ptr, wk.type, P.krow, T, hd, E, 0, S);
            P.dense(P.cur, wv.ptr, wv.type, P.vrow, T, hd, E, 0, S);
            if (!mark(g_pf_acc.gemm, t1)) return false;
            const TRef wik = t(pre + "indexer.attn_k.weight");
            P.dense(P.cur, wik.ptr, wik.type, P.kw, T, g.idx_dim, E, 0, S);
            layernorm_rows(P.kw, f(pre + "indexer.k_norm.weight"), f(pre + "indexer.k_norm.bias"), P.ki, T, g.idx_dim,
                           g.idx_eps, stream_);
            float* kc = s.kcache + ((size_t) attn_slot_[(size_t) l] * (size_t) s.max_ctx) * (size_t) hd;
            float* vc = s.vcache + ((size_t) attn_slot_[(size_t) l] * (size_t) s.max_ctx) * (size_t) hd;
            float* ik = s.idxk + ((size_t) attn_slot_[(size_t) l] * (size_t) s.max_ctx) * (size_t) g.idx_dim;
            if (ck(hipMemcpyAsync(kc + (size_t) pos0 * hd, P.krow, (size_t) T * hd * 4, hipMemcpyDeviceToDevice, S),
                   "prefill key cache copy", err) ||
                ck(hipMemcpyAsync(vc + (size_t) pos0 * hd, P.vrow, (size_t) T * hd * 4, hipMemcpyDeviceToDevice, S),
                   "prefill value cache copy", err) ||
                ck(hipMemcpyAsync(ik + (size_t) pos0 * g.idx_dim, P.ki, (size_t) T * g.idx_dim * 4,
                                  hipMemcpyDeviceToDevice, S), "prefill index cache copy", err))
                return false;
            if (pos0 + T <= g.idx_topk) {
                sdsa_attend_rows(P.qv, kc, vc, pos0 + T, pos0, nullptr, 0, P.attn, T, (int) nh, (int) hd,
                                 1.f / std::sqrt((float) hd), stream_);
            } else {
                // the indexer: the query norm, attn_q_b and the per-head weights of the chunk, then each row's own
                // top-k over its visible keys (the decode path's selection, row by row)
                layernorm_rows(P.cur, f(pre + "indexer.q_norm.weight"), f(pre + "indexer.q_norm.bias"), P.sum, T, E,
                               g.idx_eps, stream_);
                const TRef wiq = t(pre + "indexer.attn_q_b.weight");
                P.dense(P.sum, wiq.ptr, wiq.type, P.qidx, T, g.idx_head * g.idx_dim, E, 0, S);
                kernels::f32_rows_dot(P.cur, f(pre + "indexer.proj.weight"), P.wraw, T, g.idx_head, E, stream_);
                const int64_t max_kv = pos0 + T;
                const int64_t topk = g.idx_topk;
                const int64_t per_row = g.idx_head * g.idx_dim;
                if (P.idx_scores_cap < (size_t) PrefillCtx::kIdxBatch * (size_t) max_kv || P.idx_ids == nullptr) {
                    if (P.idx_scores) {
                        if (ck(hipFree(P.idx_scores), "freeing prefill index scores", err)) return false;
                        P.idx_scores = nullptr;
                    }
                    if (P.idx_ids) {
                        if (ck(hipFree(P.idx_ids), "freeing prefill index ids", err)) return false;
                        P.idx_ids = nullptr;
                    }
                    P.idx_scores_cap = 0;
                    if (ck(hipMalloc((void**) &P.idx_scores,
                                     (size_t) PrefillCtx::kIdxBatch * (size_t) max_kv * 4),
                           "allocating prefill index scores", err))
                        return false;
                    if (ck(hipMalloc((void**) &P.idx_ids, (size_t) PrefillCtx::kIdxBatch * (size_t) topk * 4),
                           "allocating prefill index ids", err)) {
                        runtime::best_effort(hipFree(P.idx_scores), "cleaning up prefill index scores");
                        P.idx_scores = nullptr;
                        return false;
                    }
                    P.idx_scores_cap = (size_t) PrefillCtx::kIdxBatch * (size_t) max_kv;
                }
                if (P.idx_part == nullptr &&
                    ck(hipMalloc((void**) &P.idx_part,
                                 sdsa_selected_scratch_floats(PrefillCtx::kIdxBatch, (int) nh, (int) topk) * 4),
                       "allocating prefill attention sums", err))
                    return false;
                const float wscale = 1.f / std::sqrt((float) (g.idx_head * g.idx_dim));
                for (int64_t t0 = 0; t0 < T; t0 += PrefillCtx::kIdxBatch) {
                    const int64_t nb = std::min<int64_t>(PrefillCtx::kIdxBatch, T - t0);
                    // scores of the sub-batch's rows against every cached key row (a row's own visible count is
                    // applied by the selection: n_kv = pos0 + t0 + r + 1), then its top-k on the device
                    indexer_scores_rows(P.qidx + t0 * per_row, P.wraw + t0 * g.idx_head, ik, nb, max_kv,
                                        (int) g.idx_head, (int) g.idx_dim, wscale, P.idx_scores, stream_);
                    sdsa_topk_rows(P.idx_scores, max_kv, pos0 + t0, (int) nb, (int) topk, P.idx_ids, stream_);
                    sdsa_attend_selected(P.qv + t0 * nh * hd, kc, vc, P.idx_ids, (int) topk, pos0 + t0, P.idx_part,
                                         P.attn + t0 * nh * hd, nb, (int) nh, (int) hd, 1.f / std::sqrt((float) hd),
                                         stream_);
                }
            }
            if (!mark(g_pf_acc.sdsa, t1)) return false;
            const TRef wo = t(pre + "attn_output.weight");
            P.dense(P.attn, wo.ptr, wo.type, P.update, T, E, nh * hd, 0, S);
            if (!mark(g_pf_acc.gemm, t1)) return false;
        }
        stream_write_rows(P.streams, f(pre + "hc_attn_mix.weight"), f(pre + "hc_attn_write.weight"), P.update, T, E,
                          (int) ns, stream_);

        if (blk.ffn != Ffn::None) {
            stream_read_rows(P.sum, P.streams, f(pre + "hc_ffn_read.weight"), T, E, (int) ns, stream_);
            kernels::rms_norm_rows(P.sum, f(pre + "ffn_norm.weight"), P.cur, T, E, g.rms_eps, stream_);
            if (blk.ffn == Ffn::Dense) {
                const TRef wu = t(pre + "ffn_up.weight"), wd = t(pre + "ffn_down.weight");
                P.dense(P.cur, wu.ptr, wu.type, P.ffn, T, Fd, E, 0, S);
                relu2(P.ffn, P.ffn2, T * Fd, g.relu_cap, stream_);
                P.dense(P.ffn2, wd.ptr, wd.type, P.update, T, E, Fd, 0, S);
                if (!mark(g_pf_acc.gemm, t1)) return false;
            } else {
                kernels::f32_rows_dot(P.shortcut, f(pre + "ffn_gate_inp.weight"), P.rlogit, T, g.n_expert, E, stream_);
                router_sigmoid_topk_rows(P.rlogit, f(pre + "exp_probs_b.bias"), P.rids, P.rw, T, (int) g.n_expert,
                                         (int) g.n_expert_used, g.expert_scale, stream_);
                const TRef wld = t(pre + "ffn_latent_down.weight");
                P.dense(P.shortcut, wld.ptr, wld.type, P.latent, T, L, E, 0, S);
                if (ck(hipMemsetAsync(P.comb, 0, (size_t) T * L * 4, S), "clearing prefill MoE output", err))
                    return false;
                // ---- routed experts grouped by expert
                P.h_latent.resize((size_t) T * L);
                P.h_ids.resize((size_t) T * g.n_expert_used);
                P.h_w.resize((size_t) T * g.n_expert_used);
                if (ck(hipMemcpyAsync(P.h_latent.data(), P.latent, (size_t) T * L * 4,
                                      hipMemcpyDeviceToHost, S), "reading prefill latent rows", err) ||
                    ck(hipMemcpyAsync(P.h_ids.data(), P.rids, (size_t) T * g.n_expert_used * 4,
                                      hipMemcpyDeviceToHost, S), "reading prefill expert ids", err) ||
                    ck(hipMemcpyAsync(P.h_w.data(), P.rw, (size_t) T * g.n_expert_used * 4,
                                      hipMemcpyDeviceToHost, S), "reading prefill expert weights", err))
                    return false;
                if (ck(hipStreamSynchronize(S), "prefill moe sync", err)) return false;
                if (!heat_.empty()) {
                    for (int64_t hi = 0; hi < T * g.n_expert_used; ++hi) {
                        const int32_t expert = P.h_ids[(size_t) hi];
                        if (expert >= 0 && expert < g.n_expert)
                            heat_[(size_t) (l * g.n_expert + expert)] += 1.f;
                    }
                }
                if (!mark(g_pf_acc.moe_host, t1)) return false;
                const int ml = moe_layer_[(size_t) l];
                if (ml < 0) {
                    err = "mistral5: prefill MoE block has no compact expert layer";
                    return false;
                }
                const kernels::cpu::NativeFmt& fmt = tier_->fmt(ml);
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
                if (ck(hipMemcpyAsync(P.gids, P.h_gids.data(), (size_t) T * K * 4, hipMemcpyHostToDevice, S),
                       "prefill gids", err))
                    return false;
                if (ck(hipMemcpyAsync(P.gweights, P.h_gweights.data(), (size_t) T * K * 4, hipMemcpyHostToDevice, S),
                       "prefill gw", err))
                    return false;
                if (!mark(g_pf_acc.moe_host, t1)) return false;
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
                // Queue SSD-backed expert pages before the CPU pool or GPU copy ring first touches the layer.
                std::vector<int32_t> read_ahead_ids;
                read_ahead_ids.reserve(groups.size());
                for (const Grp& gp : groups) read_ahead_ids.push_back(gp.e);
                tier_->advise_cpu(ml, read_ahead_ids.data(), (int64_t) read_ahead_ids.size());

                // Keep source pointers stable for the whole layer. The read-ahead worker only advises file pages;
                // source pointers and tier placements remain unchanged during this layer.
                std::vector<const uint8_t*> host_source(groups.size(), nullptr);
                std::vector<const uint8_t*> device_source(groups.size(), nullptr);
                for (size_t gi = 0; gi < groups.size(); ++gi) {
                    const core::ExpertTier::Source source = tier_->locate(ml, groups[gi].e);
                    if (source.peer != nullptr) {
                        err = "mistral5: peer expert placement is not supported by this single-card adapter";
                        return false;
                    }
                    device_source[gi] = source.dev;
                    host_source[gi] = source.pinned ? source.pinned : tier_->host_blob(ml, groups[gi].e);
                    if (device_source[gi] == nullptr && host_source[gi] == nullptr) {
                        err = "mistral5: no Basalt expert source for block " + std::to_string((long long) l) +
                              " expert " + std::to_string(groups[gi].e);
                        return false;
                    }
                }
                // ---- the CPU's share of the streamed experts (qwen4exp's prefill cpu_select/cpu_start): the
                // non-resident experts with the fewest rows, up to g_prefill_cpu_share of them, computed by the pool on
                // all cores while this thread runs the GPU's groups; their rows are weighted into the output at the end
                std::vector<char> on_cpu(groups.size(), 0);
                if (tier_->pool() != nullptr && g_prefill_cpu_share > 0.0) {
                    std::vector<std::pair<int64_t, int64_t>> cand;   // (rows, group index)
                    int64_t n_stream = 0;
                    for (size_t gi = 0; gi < groups.size(); ++gi) {
                        const Grp& gp = groups[gi];
                        if (device_source[gi] != nullptr) continue;
                        if (host_source[gi] == nullptr) continue;
                        ++n_stream;
                        const int64_t rows = gp.to - gp.at;
                        if (rows <= kernels::cpu::MAXT) cand.emplace_back(rows, (int64_t) gi);
                    }
                    std::sort(cand.begin(), cand.end());
                    const size_t take = std::min(cand.size(),
                                                 (size_t) std::llround(g_prefill_cpu_share * (double) n_stream));
                    for (size_t i = 0; i < take; ++i) on_cpu[(size_t) cand[i].second] = 1;
                }
                std::vector<int32_t> cpu_ids;
                std::vector<float> cpu_w;
                for (size_t gi = 0; gi < groups.size(); ++gi) {
                    if (!on_cpu[gi]) continue;
                    for (int64_t a = groups[gi].at; a < groups[gi].to; ++a) {
                        cpu_ids.push_back(P.h_gids[(size_t) a]);
                        cpu_w.push_back(P.h_gweights[(size_t) a]);
                    }
                }
                const int64_t n_cpu_slots = (int64_t) cpu_ids.size();
                std::future<void> cpu_fut;
                if (n_cpu_slots > 0) {
                    const kernels::cpu::NativeFmt nf = fmt;
                    const size_t actb = nf.act_bytes;
                    P.cpu_nact.assign((size_t) T * actb, 0);
                    P.cpu_need.assign((size_t) T, 0);
                    if (P.cpu_rows_cap < (size_t) n_cpu_slots * (size_t) L) {
                        // a raw host buffer (hipHostMalloc): a std::vector would copy out of the pinned allocation
                        // and hipHostFree on its own pointer is an invalid argument (and loses the pinned copy)
                        if (P.cpu_rows != nullptr) {
                            if (P.cpu_rows_pinned) {
                                if (ck(hipHostFree(P.cpu_rows), "freeing prefill pinned rows", err)) return false;
                            }
                            else delete[] P.cpu_rows;
                            P.cpu_rows = nullptr;
                            P.cpu_rows_pinned = false;
                            P.cpu_rows_cap = 0;
                        }
                        const size_t want = (size_t) n_cpu_slots * (size_t) L;
                        float* hp = nullptr;
                        if (hipHostMalloc((void**) &hp, want * 4, hipHostMallocDefault) == hipSuccess) {
                            P.cpu_rows = hp;
                            P.cpu_rows_pinned = true;
                        } else {
                            P.cpu_rows = new float[want]();   // pageable fallback: slower copies, same values
                            P.cpu_rows_pinned = false;
                        }
                        P.cpu_rows_cap = want;
                    }
                    P.cpu_jobs.clear();
                    int64_t ci = 0;
                    for (size_t gi = 0; gi < groups.size(); ++gi) {
                        if (!on_cpu[gi]) continue;
                        const Grp& gp = groups[gi];
                        kernels::cpu::ExpertJobMulti jb;
                        jb.blob = host_source[gi];
                        jb.nt = 0;
                        for (int64_t a = gp.at; a < gp.to; ++a) {
                            const int64_t tk = P.h_gids[(size_t) a];
                            P.cpu_need[(size_t) tk] = 1;
                            jb.nact[jb.nt] = P.cpu_nact.data() + (size_t) tk * actb;
                            jb.out[jb.nt] = P.cpu_rows + (size_t) ci * (size_t) L;
                            ++jb.nt;
                            ++ci;
                        }
                        P.cpu_jobs.push_back(jb);
                    }
                    // the pool runs the CPU's experts on a thread while this one stages and runs the GPU's
                    kernels::cpu::ExpertPool* cpu_pool = tier_->pool();
                    cpu_fut = std::async(std::launch::async, [&P, cpu_pool, nf, actb, L, T]() {
                        for (int64_t tt = 0; tt < T; ++tt)
                            if (P.cpu_need[(size_t) tt])
                                kernels::cpu::native_quant_act(nf, P.h_latent.data() + (size_t) tt * L,
                                                               P.cpu_nact.data() + (size_t) tt * actb);
                        // a few experts at a time: a whole layer from a mapped section can outlast WATCHDOG_S
                        constexpr int kBeatJobs = 8;
                        const int nj = (int) P.cpu_jobs.size();
                        for (int j = 0; j < nj; j += kBeatJobs) {
                            cpu_pool->run_split_multi_native(nf, P.cpu_jobs.data() + j, std::min(kBeatJobs, nj - j));
                            basalt::core::progress_beat();
                        }
                    });
                }
                auto cstream = (hipStream_t) P.copy_stream;
                // producer: copies the next expert's blob into its ring slot (a VRAM slot needs none)
                int64_t copied = 0;
                auto pump = [&](int64_t upto) {
                    for (; copied < upto && copied < (int64_t) groups.size(); ++copied) {
                        if (on_cpu[(size_t) copied] || device_source[(size_t) copied] != nullptr) continue;
                        const uint8_t* blob = host_source[(size_t) copied];
                        if (!blob) continue;
                        const int r = (int) (copied % PrefillCtx::kRing);
                        const size_t blob_bytes = (size_t) fmt.bytes;
                        if (pf_nocopy()) continue;
                        if (ck(hipStreamWaitEvent(cstream, (hipEvent_t) P.ev_done[r], 0),
                               "waiting for prefill ring slot", err))
                            return false;
                        if (P.host_ring) {
                            const int hs = (int) (copied % PrefillCtx::kHostRing);
                            if (P.host_busy[hs] &&
                                ck(hipEventSynchronize((hipEvent_t) P.ev_host_done[hs]),
                                   "waiting for pinned prefill staging slot", err))
                                return false;
                            uint8_t* host = P.host_ring + (size_t) hs * (size_t) P.ring_blob;
                            std::memcpy(host, blob, blob_bytes);
                            if (ck(hipMemcpyAsync((char*) P.ring + (size_t) r * (size_t) P.ring_blob, host,
                                                  blob_bytes, hipMemcpyHostToDevice, cstream),
                                   "uploading pinned prefill expert", err) ||
                                ck(hipEventRecord((hipEvent_t) P.ev_host_done[hs], cstream),
                                   "recording pinned staging completion", err))
                                return false;
                            P.host_busy[hs] = true;
                        } else if (ck(hipMemcpyAsync((char*) P.ring + (size_t) r * (size_t) P.ring_blob, blob,
                                                     blob_bytes, hipMemcpyHostToDevice, cstream),
                                      "uploading prefill expert", err)) {
                            return false;
                        }
                        if (ck(hipEventRecord((hipEvent_t) P.ev_ready[r], cstream),
                               "recording prefill expert upload", err))
                            return false;
                        basalt::core::progress_beat();   // a mapped expert is read from the disk here
                    }
                    return true;
                };
                constexpr int64_t kAhead = 8;
                if (pf_time_on() && ck(hipEventRecord((hipEvent_t) P.ev_c0, cstream),
                                       "recording prefill copy start", err))
                    return false;
                if (!pump(kAhead)) return false;
                for (int64_t gi = 0; gi < (int64_t) groups.size(); ++gi) {
                    if (!pump(gi + 1 + kAhead)) return false;
                    if (on_cpu[(size_t) gi]) continue;   // the pool computes it
                    const Grp& gp = groups[(size_t) gi];
                    // the cache is read only here (its LRU admits during decode): a resident expert is read in place,
                    // the others come into the ring
                    const uint8_t* dev = device_source[(size_t) gi];
                    int r = -1;
                    if (dev == nullptr) {
                        if (host_source[(size_t) gi] == nullptr) {
                            err = "mistral5: no host source for block " + std::to_string((long long) l) + " expert " +
                                  std::to_string(gp.e);
                            return false;
                        }
                        r = (int) (gi % PrefillCtx::kRing);
                        dev = (const uint8_t*) P.ring + (size_t) r * (size_t) P.ring_blob;
                        if (!pf_nocopy() && ck(hipStreamWaitEvent(S, (hipEvent_t) P.ev_ready[r], 0),
                                               "waiting for prefill expert upload", err))
                            return false;
                    }
                    if (pf_nocompute()) {
                        if (r >= 0 && ck(hipEventRecord((hipEvent_t) P.ev_done[r], S),
                                          "recording prefill ring release", err))
                            return false;
                        continue;
                    }
                    const bool mmq_reads = basalt::prefill::mmq::supported(fmt.up_type) &&
                                           basalt::prefill::mmq::supported(fmt.d_type);
                    if (!mmq_reads) {
                        // an expert type MMQ has no tile for (MXFP8, Q4_0): the decode path's kernels, a few rows a call
                        const bool wide = kernels::iq_supported(fmt.up_type) && kernels::iq_supported(fmt.d_type);
                        const int64_t batch = wide ? 8 : 1;
                        const size_t row_q = ggml_row_size(GGML_TYPE_Q8_1, L);
                        for (int64_t a = gp.at; a < gp.to; a += batch) {
                            const int64_t cn = std::min<int64_t>(batch, gp.to - a);
                            for (int64_t k = 0; k < cn; ++k)
                                kernels::quantize_q8_1_rows(P.latent + (size_t) P.h_gids[(size_t) (a + k)] * L, 1, L,
                                                            (char*) P.xq + (size_t) k * row_q, stream_);
                            expert_mv(fmt.up_type, dev + fmt.up_off, P.xq, P.ffn, L, F, (int) cn);
                            relu2(P.ffn, P.ffn2, cn * F, g.relu_cap, stream_);
                            kernels::quantize_q8_1_rows(P.ffn2, cn, F, P.xq, stream_);
                            expert_mv(fmt.d_type, dev + fmt.down_off, P.xq, P.yexp, F, L, (int) cn);
                            scatter_add_rows(P.comb, P.yexp, P.gids + a, P.gweights + a, cn, L, stream_);
                        }
                    }
                    for (int64_t a = gp.at; mmq_reads && a < gp.to; a += kExpChunk) {
                        const int64_t cn = std::min<int64_t>(kExpChunk, gp.to - a);
                        const int32_t* gid = P.gids + a;
                        const float* gw = P.gweights + a;
                        // the group's rows quantized straight from the latent (ids = their row of the chunk), then the
                        // up product, relu2 and the down product: one MMQ pass over all `cn` rows each
                        basalt::prefill::mmq::quantize(P.latent, gid, P.xq, fmt.up_type, (int) L, (int) L, cn, S);
                        const int32_t cb[2] = {0, (int32_t) cn};
                        if (ck(hipMemcpyAsync(P.bounds_dev, cb, sizeof cb, hipMemcpyHostToDevice, S),
                               "uploading prefill expert bounds", err))
                            return false;
                        P.product(dev + fmt.up_off, fmt.up_type, F, L, P.xq, 1, P.bounds_dev, cn, cn, P.ffn, F, S);
                        relu2(P.ffn, P.ffn2, cn * F, g.relu_cap, stream_);
                        basalt::prefill::mmq::quantize(P.ffn2, nullptr, P.xq, fmt.d_type, (int) F, (int) F, cn, S);
                        P.product(dev + fmt.down_off, fmt.d_type, L, F, P.xq, 1, P.bounds_dev, cn, cn, P.yexp, L, S);
                        scatter_add_rows(P.comb, P.yexp, gid, gw, cn, L, stream_);
                    }
                    if (r >= 0 && ck(hipEventRecord((hipEvent_t) P.ev_done[r], S),
                                      "recording prefill ring release", err))
                        return false;
                }
                if (pf_time_on()) {
                    if (ck(hipEventRecord((hipEvent_t) P.ev_c1, cstream), "recording prefill copy end", err) ||
                        ck(hipEventSynchronize((hipEvent_t) P.ev_c1), "waiting for prefill copy timing", err))
                        return false;
                    float ms = 0.f;
                    if (ck(hipEventElapsedTime(&ms, (hipEvent_t) P.ev_c0, (hipEvent_t) P.ev_c1),
                           "reading prefill copy timing", err))
                        return false;
                    g_pf_acc.moe_copy += ms / 1000.0;
                }
                if (n_cpu_slots > 0) {
                    if (cpu_fut.valid()) cpu_fut.get();
                    // the CPU's rows weighted into the layer's combined output, the GPU's scatter's own kernel
                    for (int64_t r0 = 0; r0 < n_cpu_slots; r0 += PrefillCtx::kCpuStage) {
                        const int64_t cn = std::min<int64_t>(PrefillCtx::kCpuStage, n_cpu_slots - r0);
                        if (ck(hipMemcpyAsync(P.cpu_dev, P.cpu_rows + (size_t) r0 * (size_t) L,
                                              (size_t) cn * (size_t) L * 4, hipMemcpyHostToDevice, S),
                               "uploading prefill CPU expert rows", err) ||
                            ck(hipMemcpyAsync(P.cpu_ids_dev, cpu_ids.data() + r0, (size_t) cn * 4,
                                              hipMemcpyHostToDevice, S), "uploading prefill CPU expert ids", err) ||
                            ck(hipMemcpyAsync(P.cpu_w_dev, cpu_w.data() + r0, (size_t) cn * 4,
                                              hipMemcpyHostToDevice, S), "uploading prefill CPU expert weights", err))
                            return false;
                        scatter_add_rows(P.comb, P.cpu_dev, P.cpu_ids_dev, P.cpu_w_dev, cn, L, S);
                    }
                }
                // Prefill already streamed and computed these expert blobs above. Do not run the decode tier's
                // lookup/await_reads/promote cycle here: it rereads file-backed experts into pinned RAM and then
                // queues another copy to VRAM after the same experts have just been consumed. Prompt routing heat
                // is collected above for the learned profile; adaptive slot promotion remains on the decode path.
                if (!mark(g_pf_acc.moe_dev, t1)) return false;
                // one gamma row for all T rows: rms_norm_rows (a single weight row), not native_gr_rms_norm_weighted
                // (whose gamma is [n_rows][n_cols]: a T-row call with one gamma row read past it into garbage)
                kernels::rms_norm_rows(P.comb, f(pre + "ffn_routed_norm.weight"), (int) T, (int) L, g.rms_eps,
                                       P.latent, stream_);
                const TRef wlu = t(pre + "ffn_latent_up.weight");
                P.dense(P.latent, wlu.ptr, wlu.type, P.update, T, E, L, 0, S);
                if (!mark(g_pf_acc.gemm, t1)) return false;
                // shared expert on the FFN read
                const TRef wsu = t(pre + "ffn_up_shexp.weight"), wsd = t(pre + "ffn_down_shexp.weight");
                P.dense(P.cur, wsu.ptr, wsu.type, P.ffn, T, F, E, 0, S);
                relu2(P.ffn, P.ffn2, T * F, g.relu_cap, stream_);
                P.dense(P.ffn2, wsd.ptr, wsd.type, P.ffn, T, E, F, 0, S);
                kernels::add_inplace(P.update, P.ffn, T * E, stream_);
                if (!mark(g_pf_acc.gemm, t1)) return false;
            }
            stream_write_rows(P.streams, f(pre + "hc_ffn_mix.weight"), f(pre + "hc_ffn_write.weight"), P.update, T, E,
                              (int) ns, stream_);
        }
        if (!err.empty()) return false;
        // the serve watchdog: a chunk reports only when every block has run
        if (ck(hipStreamSynchronize(S), "prefill block sync", err)) return false;
        if (live && g.n_block > 0) {
            const int completed = static_cast<int>((static_cast<int64_t>(l + 1) * T) / g.n_block);
            live(completed);
        }
        basalt::core::progress_beat();
        if (stop && stop()) return true;
        basalt::core::progress_tick();
    }
    basalt::log::info("basalt mistral5", "prefill: %lld rows at %lld in %.1f s", (long long) T, (long long) pos0,
                      w_ms(w_start, std::chrono::steady_clock::now()) / 1000.0);
    if (pf_time_on()) {
        if (ck(hipStreamSynchronize(S), "prefill timing end sync", err)) return false;
        basalt::log::info("mistral5 prefill time",
                          "T=%lld: gemm %.2f gdp %.2f sdsa %.2f moe_host %.2f moe_dev %.2f (copy stream %.2f)",
                          (long long) T, g_pf_acc.gemm, g_pf_acc.gdp, g_pf_acc.sdsa, g_pf_acc.moe_host,
                          g_pf_acc.moe_dev, g_pf_acc.moe_copy);
        g_pf_acc = PfAcc{};
    }
    if (ck(hipStreamSynchronize(S), "prefill end sync", err)) return false;
    const auto w_blocks = std::chrono::steady_clock::now();
    basalt::log::info("basalt mistral5", "prefill %lld tokens at %lld: embed %.0f ms, blocks %.0f ms, expert swaps %.0f ms",
                      (long long) T, (long long) pos0, w_ms(w_start, w_embedded), w_ms(w_embedded, w_blocks),
                      w_ms(w_blocks, std::chrono::steady_clock::now()));
    return true;
}

void Engine::prefill_destroy() {
    if (pf_ == nullptr) return;
    if (pf_->copy_stream)
        runtime::best_effort(hipStreamSynchronize((hipStream_t) pf_->copy_stream), "synchronizing prefill copy stream");
    if (pf_->copy_stream)
        runtime::best_effort(hipStreamDestroy((hipStream_t) pf_->copy_stream), "destroying prefill copy stream");
    for (int i = 0; i < PrefillCtx::kHostRing; ++i) {
        if (pf_->ev_host_done[i])
            runtime::best_effort(hipEventDestroy((hipEvent_t) pf_->ev_host_done[i]), "destroying pinned staging event");
    }
    if (pf_->host_ring)
        runtime::best_effort(hipHostFree(pf_->host_ring), "freeing pinned prefill staging");
    for (int i = 0; i < PrefillCtx::kRing; ++i) {
        if (pf_->ev_ready[i])
            runtime::best_effort(hipEventDestroy((hipEvent_t) pf_->ev_ready[i]), "destroying prefill ready event");
        if (pf_->ev_done[i])
            runtime::best_effort(hipEventDestroy((hipEvent_t) pf_->ev_done[i]), "destroying prefill done event");
    }
    if (pf_->ev_c0)
        runtime::best_effort(hipEventDestroy((hipEvent_t) pf_->ev_c0), "destroying prefill timing event");
    if (pf_->ev_c1)
        runtime::best_effort(hipEventDestroy((hipEvent_t) pf_->ev_c1), "destroying prefill timing event");
    if (pf_->idx_scores) runtime::best_effort(hipFree(pf_->idx_scores), "freeing prefill index scores");
    if (pf_->idx_ids) runtime::best_effort(hipFree(pf_->idx_ids), "freeing prefill index ids");
    if (pf_->idx_part) runtime::best_effort(hipFree(pf_->idx_part), "freeing prefill attention sums");
    if (pf_->cpu_rows != nullptr) {
        if (pf_->cpu_rows_pinned)
            runtime::best_effort(hipHostFree(pf_->cpu_rows), "freeing prefill pinned rows");
        else
            delete[] pf_->cpu_rows;
    }
    delete static_cast<basalt::prefill::mmq::Context*>(pf_->mmq_ctx);
    if (pf_->base) runtime::best_effort(hipFree(pf_->base), "freeing prefill workspace");
    delete pf_;
    pf_ = nullptr;
}

}  // namespace basalt::models::mistral5
