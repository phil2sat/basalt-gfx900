// src/models/mistral5/engine.hpp - the Mistral 5 Nano forward on the GPU: the pack's non-expert tensors uploaded into
// one VRAM buffer (they all live in the pack's `gguf` section), the per-conversation state, and one token's pass.
//
// The math is the CPU reference's (cpu/reference.cpp, ARCHITECTURE.md); the heavy kernels are the fork's gfx900 ones
// (native_mmvq for the quantized projections, native_gdn_* for the DeltaProduct, native_gr_rms_norm_weighted for the
// norms) plus kernels/ops.cu for the glue the fork does not carry.  The experts are NOT here: their blobs are
// IQ2_XXS/IQ2_XS, which the fork's GPU kernels do not read, so the ten a token routes to are computed on the CPU
// (cpu::gemm) - the same split llama.cpp runs on this card.
#pragma once

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "models/mistral5/cpu/mat.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/tensor.hpp"

#include <array>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

/// One conversation's device state.
struct SessionState {
    float* streams = nullptr;   ///< [n_stream][n_embd]
    float* conv = nullptr;      ///< per GDP slot: [conv_channels][conv - 1], oldest first
    float* gdn = nullptr;       ///< per GDP slot: [gdp_head][128][128]
    float* kcache = nullptr;    ///< per attention slot: [max_ctx][head_dim] f32
    float* vcache = nullptr;    ///< per attention slot: [max_ctx][head_dim] f32
    float* idxk = nullptr;      ///< per attention slot: [max_ctx][idx_dim] f32
    int64_t max_ctx = 0;
};

class Engine {
public:
    ~Engine();
    /// plan: allocates the VRAM slabs and queues the pack's gguf section as LoadPlan items (the loader reads it).
    bool open(Pack& pack, TensorReader& reader, core::LoadPlan& reads, std::string& err);
    /// attach (the reads have landed): the f16/bf16/2-bit parameters into f32, then the experts the qwen4exp way:
    /// the process-wide layout (expert_layout_load_text), the RAM arena source (core::ArenaExpertSource; the mapped
    /// source when the machine cannot hold the section), the VRAM slot cache (core::ExpertCache), the CPU worker
    /// pool (kernels::cpu::ExpertPool), and the profile's placement.
    bool attach(int pool_workers, bool affinity_given, kernels::cpu::PoolAffinity affinity, const std::string& profile,
                std::string& err);
    /// The bytes one conversation's state needs for `max_ctx`.
    size_t session_bytes(int64_t max_ctx) const;
    bool session_new(SessionState& s, int64_t max_ctx, std::string& err) const;
    void session_free(SessionState& s) const;
    bool session_zero(SessionState& s, std::string& err) const;
    /// One token at `pos` (the state is at `pos`); `want_logits` leaves the vocabulary logits for copy_logits.
    bool token(SessionState& s, int32_t tok, int64_t pos, bool want_logits, std::string& err);
    /// A prompt chunk of T tokens (T <= 512) at positions pos0..pos0+T-1, batched: the projections through the
    /// prompt GEMM, the rest through the T-token kernels, the routed experts grouped by expert (iq_mmvq with ncols).
    bool prefill_tokens(SessionState& s, const int32_t* tokens, int64_t T, int64_t pos0, std::string& err);
    bool copy_logits(float* out, int64_t n, std::string& err) const;
    /// The profiled placement of the hottest experts into the VRAM slots at start (`--expert-profile`).
    bool load_profile(const std::string& path, std::string& err);
    /// The expert tier's counters and sizes (the server's stats and dashboard).
    int64_t expert_hits() const { return hits_; }
    int64_t expert_lookups() const { return lookups_; }
    int64_t expert_offloaded() const { return misses_; }
    int64_t cache_slots() const { return cache_.slots(); }
    uint64_t cache_bytes() const { return (uint64_t) cache_.bytes(); }
    int64_t kv_cache_bytes() const;
    std::string info_words() const { return info_; }
    int64_t n_vocab() const { return g_->n_vocab; }
    const Geometry& geometry() const { return *g_; }
    /// The state's fixed part (streams, conv histories, DeltaProduct states) and the position-indexed caches.
    size_t fixed_bytes() const;
    size_t kv_row_bytes() const;      ///< one position's caches (k, v, indexer key) over all attention blocks
    int64_t n_attn() const { return n_attn_; }
    int64_t n_gdp() const { return n_gdp_; }
    int n_moe_blocks() const { return n_moe_; }
    /// The last scored row's logits on the device, and the engine's stream (the sampler reads them there).
    float* logits_dev() const { return d_logits_; }
    void* stream() const { return stream_; }

private:
    struct TRef {
        const void* ptr = nullptr;
        int type = -1;
        int64_t ne0 = 0, ne1 = 0;
    };

    const uint8_t* blob_of(int64_t l, int64_t e) const;
    bool upload(core::LoadPlan& reads, std::string& err);
    bool convert_params(std::string& err);
    bool experts_open(int pool_workers, bool affinity_given, kernels::cpu::PoolAffinity affinity, std::string& err);
    TRef t(const std::string& name) const;
    const float* f(const std::string& name) const;   ///< an f32 device pointer (f16/bf16/2-bit converted at open)
    bool embed_row(int32_t tok, std::string& err);
    /// y = W x for one token, through native_mmvq (x's Q8_1 scratch already holds x).
    void proj(const std::string& name, const float* xq, float* y, int64_t n_out, std::string& err) const;
    void proj_from(const std::string& name, const float* x, float* y, int64_t n_in, int64_t n_out, std::string& err);
    bool gdp_(SessionState& s, int64_t l, int64_t slot, const float* x, float* update, std::string& err);
    bool sdsa_(SessionState& s, int64_t l, int64_t slot, int64_t pos, const float* x, float* update,
               std::string& err);
    bool moe_(int64_t l, const float* x, const float* shortcut, float* update, std::string& err);
    bool dense_mlp_(int64_t l, const float* x, float* update, std::string& err);

    const Pack* pack_ = nullptr;
    const Geometry* g_ = nullptr;
    TensorReader* reader_ = nullptr;
    void* stream_ = nullptr;
    void* gguf_dev_ = nullptr;         ///< the pack's gguf section
    size_t gguf_bytes_ = 0;
    std::map<std::string, TRef> refs_;
    std::map<std::string, size_t> f32_off_;   ///< name -> byte offset in aux_
    void* aux_ = nullptr;
    size_t aux_bytes_ = 0;
    void* scratch_ = nullptr;
    std::vector<int64_t> gdp_slot_, attn_slot_;   ///< block -> compact state slot (-1: none)
    int64_t n_gdp_ = 0, n_attn_ = 0;
    int n_moe_ = 0;
    // scratch (f32 unless noted)
    float* d_emb_ = nullptr;
    float* d_cur_ = nullptr;
    float* d_sum_ = nullptr;
    float* d_shortcut_ = nullptr;
    float* d_update_ = nullptr;
    float* d_qkv_ = nullptr;
    float* d_mixed_ = nullptr;
    float* d_vpad_ = nullptr;
    float* d_beta_ = nullptr;
    float* d_alpha_ = nullptr;
    float* d_gate_ = nullptr;
    float* d_zeros_ = nullptr;
    float* d_gdpout_ = nullptr;
    float* d_gated_ = nullptr;
    float* d_qv_ = nullptr;
    float* d_attn_ = nullptr;
    float* d_krow_ = nullptr;
    float* d_vrow_ = nullptr;
    float* d_kw_ = nullptr;
    float* d_ki_ = nullptr;
    float* d_qidx_ = nullptr;
    float* d_wraw_ = nullptr;
    float* d_scores_ = nullptr;
    int32_t* d_ids_ = nullptr;
    float* d_ffn_ = nullptr;
    float* d_ffn2_ = nullptr;
    float* d_latent_ = nullptr;
    float* d_comb_ = nullptr;
    float* d_yexp_ = nullptr;
    float* d_rlogit_ = nullptr;
    int32_t* d_rids_ = nullptr;
    float* d_rw_ = nullptr;
    float* d_hidden_ = nullptr;
    float* d_logits_ = nullptr;
    float* d_xq_ = nullptr;            ///< native_mmvq's Q8_1 activation scratch (room for n_ff_dense)
    float* d_xq2_ = nullptr;           ///< a second Q8_1 scratch (the experts' hidden row, beside the latent's)
    int64_t hits_ = 0, misses_ = 0, lookups_ = 0;
    std::string info_;
    struct PrefillCtx;

    PrefillCtx* pf_ = nullptr;
    // host staging
    std::vector<float> h_latent_, h_comb_, h_w_, h_scores_, h_emb_, h_buf_;
    std::vector<int32_t> h_ids_, h_sel_;
    std::vector<uint8_t> h_raw_;
    core::ArenaExpertSource arena_src_;   ///< the experts section in system RAM (qwen4exp's default)
    core::FileExpertSource file_src_;     ///< the mapped fallback
    core::ExpertSource* esrc_ = nullptr;
    core::ExpertCache cache_;             ///< the VRAM expert slots (the hits run on the GPU)
    std::unique_ptr<kernels::cpu::ExpertPool> pool_;   ///< the CPU workers for the misses
    std::vector<uint8_t> act_q_;          ///< host: the quantized latent (fmt.act_bytes)
    std::vector<std::vector<float>> job_out_;
    std::vector<kernels::cpu::ExpertJobMulti> jobs_;
};

}  // namespace basalt::models::mistral5
