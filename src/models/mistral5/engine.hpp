// src/models/mistral5/engine.hpp - the Mistral 5 Nano forward on the GPU: the pack's non-expert tensors uploaded into
// one VRAM buffer (they all live in the pack's `gguf` section), the per-conversation state, and one token's pass.
//
// The math is the CPU reference's (cpu/reference.cpp, ARCHITECTURE.md); the heavy kernels are the fork's gfx900 ones
// (native_mmvq for quantized projections, native_gdn_* for the DeltaProduct, native_gr_rms_norm_weighted for norms)
// plus kernels/ops.cu for Mistral5's routed-expert and sequence glue. Expert placement is owned by Basalt's
// ExpertTier: VRAM-resident blobs use the GFX900 expert kernels, while pinned-RAM and file-backed misses use the
// tier's CPU pool and read pipeline. This keeps placement/admission policy shared without replacing Mistral5 math.
#pragma once

#include "basalt/core/expert_cache.hpp"
#include "basalt/core/expert_tier.hpp"
#include "basalt/program/expert_spill.hpp"
#include "basalt/core/expert_map.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "models/mistral5/cpu/mat.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/tensor.hpp"

#include <array>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

class ImageEncoder;

/// The prompt chunk size: one prefill call's tokens (2048 by default, --prefill overrides it, capped at 4096).  The
/// workspace is laid out for this many rows and the VRAM expert cache is sized beside it.
inline int64_t g_prefill_chunk = 2048;
/// --pcie-frac: the share of a layer's distinct missed experts the GPU reads over PCIe (qwen4exp's pcie_frac)
inline double g_pcie_frac = -1.0;
/// --prefill-cpu-share: the share of a prompt chunk's streamed (non-resident) experts the CPU pool computes while
/// the GPU runs the rest (qwen4exp's prefill_cpu_share, default 0.6)
inline double g_prefill_cpu_share = 0.6;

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
    /// Plans the Basalt expert tier into the same load plan as the model weights.
    bool prepare_experts(const model::LoadRequest& req, core::LoadPlan& reads, uint64_t vision_host_bytes,
                         uint64_t vision_reserve_bytes, std::string& err);
    /// Attaches the tier after the shared loader has landed its VRAM and pinned-RAM homes.
    bool attach(std::string& err);
    /// The bytes one conversation's state needs for `max_ctx`.
    size_t session_bytes(int64_t max_ctx) const;
    bool session_new(SessionState& s, int64_t max_ctx, std::string& err) const;
    void session_free(SessionState& s) const;
    bool session_zero(SessionState& s, std::string& err) const;
    /// One token at `pos` (the state is at `pos`); `want_logits` leaves the vocabulary logits for copy_logits.
    bool token(SessionState& s, int32_t tok, int64_t pos, bool want_logits, std::string& err);
    bool token_embedding(int32_t tok, std::vector<float>& embedding, std::string& err);
    /// Encodes one image in the ExpertTier-reserved Pixtral workspace; expandable copies (and, if needed, the base
    /// copy tier) are lent for the exclusive image operation and restored afterwards.
    bool encode_image(ImageEncoder& encoder, const uint8_t* data, size_t bytes, int32_t img_break, int32_t img_end,
                      std::vector<float>& rows, int& n_rows, model::ImageGrid& grid, std::string& err);
    bool prefill_embeddings(SessionState& s, const float* embeddings, int64_t T, int64_t pos0, std::string& err,
                            const std::function<bool()>& stop = {});
    /// A prompt chunk of T tokens (T <= 512) at positions pos0..pos0+T-1, batched: the projections through the
    /// prompt GEMM, the rest through the T-token kernels, the routed experts grouped by expert (iq_mmvq with ncols).
    bool prefill_tokens(SessionState& s, const int32_t* tokens, int64_t T, int64_t pos0, std::string& err,
                        const std::function<bool()>& stop = {});
    /// The device bytes one prompt chunk's workspace takes (g_prefill_chunk rows); this allocation is included before
    /// ExpertTier sizes its VRAM homes and copies.
    size_t prefill_bytes() const;
    bool prefill_prepare(std::string& err);
    bool copy_logits(float* out, int64_t n, std::string& err) const;
    /// The profiled placement of the hottest experts into the VRAM slots at start (`--expert-profile`).
    bool load_profile(const std::string& path, std::string& err);
    /// Writes the routing the run counted as a profile (`--expert-profile-save`): the hottest experts per layer.
    bool save_profile(const std::string& path, std::string& err);
    int64_t expert_swaps() const { return swaps_; }
    void set_pcie_frac(double f) { pcie_num_ = f < 0 ? 0 : f > 1 ? 256 : (int) (f * 256.0 + 0.5); }
    /// The expert tier's counters and sizes (the server's stats and dashboard).
    /// qwen4exp's counters (ExpertDispatch: cache_hits / cache_hits+cache_admitted+cache_refused / offload_entries):
    /// hits = lookups already resident in the VRAM cache, lookups = every routed entry, offloaded = entries the GPU
    /// computed from outside its cache, read over PCIe through the pinned arena's device alias
    int64_t expert_hits() const { return tier_ ? tier_->hits() : hits_; }
    int64_t expert_lookups() const { return tier_ ? tier_->lookups() + tier_->offloaded() : hits_ + admitted_ + refused_; }
    int64_t expert_offloaded() const { return tier_ ? tier_->offloaded() : offloaded_; }
    int64_t expert_file_reads() const { return tier_ ? tier_->file_lookups() : files_; }
    program::ExpertSpill expert_spill() const { return tier_ ? tier_->spill() : spill_; }
    int64_t cache_slots() const { return tier_ ? tier_->gpu_slots() : cache_.slots(); }
    int64_t expert_ram_bytes() const { return tier_ ? (int64_t) tier_->ram_bytes() : ram_bytes_; }
    uint64_t cache_bytes() const {
        uint64_t n = 0;
        for (const auto& c : expert_cards()) n += c.bytes;
        return n;
    }
    std::vector<core::ExpertTier::CardSlots> expert_cards() const {
        return tier_ ? tier_->slots_by_card() : std::vector<core::ExpertTier::CardSlots>{};
    }
    int64_t kv_cache_bytes() const;
    std::string info_words() const { return info_; }
    /// The server's expert map: each sampled expert's home (the VRAM cache, the RAM arena or the mapped file) and
    /// the lookups counted since the last call.
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed);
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
    struct GemvStat { double ms = 0; int64_t calls = 0; int64_t bytes = 0; };
    /// MISTRAL5_SEC_TIME: stream-ordered events, 5 per MoE block (look, hits, promote, cpu, tail), read back
    /// once per token - the sections' real GPU times, without a sync inside the layer.
    mutable std::vector<void*> sec_ev_;
    mutable std::vector<void*> tok_ev_;   ///< per-token marks: 0 start, 3 per block, token end
    mutable std::vector<double> tok_ms_;   ///< 4 section sums: embed, mixer, ffn, head
    mutable int64_t tok_n_ = 0;
    mutable double sdsa_ms_[4] = {0, 0, 0, 0};   ///< MISTRAL5_SDSA_TIME: proj, indexer, attend, out
    mutable int64_t sdsa_calls_ = 0;
    mutable std::vector<double> sec_ms_;
    mutable int64_t sec_tokens_ = 0;
    mutable std::map<std::string, GemvStat> gemv_stats_;
    struct TRef {
        const void* ptr = nullptr;
        int type = -1;
        int64_t ne0 = 0, ne1 = 0;
    };

    const uint8_t* blob_of(int64_t l, int64_t e) const;
    bool doorbell_prepare(std::string& err);
    uint64_t conversion_reserve_bytes() const;
    size_t prefill_host_bytes() const;
    /// The RAM tier (ram_tier.cpp): the expert's copy in RAM, or nullptr; and its start, after the VRAM slots are filled.
    const uint8_t* ram_held(int64_t l, int64_t e) const;
    bool open_ram_tier(std::string& err);
    /// The MoE routers' F32 weights as BF16 in VRAM, for qwen4exp's router GEMV (bf16_gemv_fp32_mmvf): the F32
    /// dot read 6.3 MiB per block at 14 GB/s, the BF16 GEMV reads half of that at full rate.
    bool convert_routers(std::string& err);
    bool convert_routers_bf16_unused(std::string& err);
    uint16_t* router_bf16_ = nullptr;        ///< all MoE blocks' routers, one buffer
    std::vector<int64_t> router_off_;        ///< [block] the block's router's element offset, -1: none
    /// The adaptive tier: the layer's hottest non-resident experts take the slots of its coldest residents (up to
    /// `max_swaps` copies; `async` on the copy stream, waited for before the next token's kernels).
    void adapt_layer(int64_t l, int max_swaps, bool async, std::string& err);
    bool upload(core::LoadPlan& reads, std::string& err);
    bool convert_params(std::string& err);
    bool experts_open(int pool_workers, bool affinity_given, kernels::cpu::PoolAffinity affinity, int expert_cache,
                      size_t vision_reserve_bytes, std::string& err);
    double pool_ms_ = 0;      ///< MISTRAL5_POOL_TIME: the CPU pool's time in the token's moe_ calls
    TRef t(const std::string& name) const;
    bool convert_matrices(std::string& err);
    /// y = W x for `ncols` Q8_1 columns of one expert matrix, by whichever kernel reads `type`.
    void expert_mv(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out, int ncols) const;
    std::vector<void*> bf16_mats_;   ///< matrices re-held as BF16 (convert_matrices)
    const float* f(const std::string& name) const;   ///< an F32 device pointer; only helper parameters are widened
    bool embed_row(int32_t tok, std::string& err);
    /// y = W x for one token, through native_mmvq (x's Q8_1 scratch already holds x).
    void proj(const std::string& name, const float* x, const float* xq, float* y, int64_t n_out, std::string& err) const;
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
    std::vector<int> moe_layer_, moe_block_;      ///< block -> its MoE index (-1: none), and the reverse
    core::ExpertMapTally map_;                    ///< the server's expert map tally (opened on its first ask)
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
    float* d_attn_scratch_ = nullptr;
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
    int64_t hits_ = 0, admitted_ = 0, refused_ = 0, offloaded_ = 0, misses_ = 0, lookups_ = 0;
    int pcie_num_ = -1;  ///< pcie_frac * 256: share of a layer's distinct misses the GPU reads over PCIe (-1: default)
    int64_t ram_bytes_ = 0;
    int64_t files_ = 0;
    uint8_t* ram_arena_ = nullptr;
    std::vector<const uint8_t*> ram_blob_;                 ///< [block * n_expert + e]
    std::vector<std::pair<int32_t, int32_t>> ranked_;      ///< the profile's (block, expert), hottest first
    program::ExpertSpill spill_;
    std::vector<float> heat_;         ///< [block][expert] decayed routing count (the adaptive tier's heat)
    void* copy_stream_ = nullptr;     ///< the expert cache's fills run here (never in the token's way)
    void* ev_main_ = nullptr;         ///< the token stream, once, for the copies to wait on
    void* ev_copy_ = nullptr;         ///< the copies, for the next token to wait on
    bool copy_inflight_ = false;
    int64_t token_tick_ = 0;
    int64_t moe_seen_ = 0;
    int64_t swaps_ = 0;
    std::string profile_save_;
    std::string info_;
    struct PrefillCtx;
    static size_t prefill_layout(const Geometry& g, int64_t Tcap, PrefillCtx* P);
    void prefill_destroy();

    bool prefill_input(SessionState& s, const int32_t* tokens, const float* embeddings, int64_t T,
                       int64_t pos0, std::string& err, const std::function<bool()>& stop);
    PrefillCtx* pf_ = nullptr;
    // host staging
    std::vector<float> h_latent_, h_comb_, h_w_, h_scores_, h_emb_, h_buf_;
    /// the grouped VRAM-hit experts (kernels::native_expert_grouped): the layer's hit blobs, their entries and
    /// weights, and one output row per hit
    uint64_t* d_grp_ptr_ = nullptr;
    int32_t* d_grp_start_ = nullptr;
    int32_t* d_n_groups_ = nullptr;
    int32_t* d_ent_dst_ = nullptr;
    int32_t* d_ent_tok_ = nullptr;
    float* d_hit_w_ = nullptr;
    float* d_exp_out_ = nullptr;
    void* d_hit_scratch_ = nullptr;
    int64_t hit_cap_ = 0;
    std::vector<uint64_t> h_grp_ptr_;
    std::vector<int32_t> h_grp_start_, h_ent_dst_, h_ent_tok_;
    std::vector<float> h_hit_w_;
    bool hit_grouped_ = false;
    /// The routing doorbell (qwen4exp's handoff): latent, ids and weights in mapped pinned host memory, a ring
    /// word the host polls - no stream sync in the layer
    float* db_hx_ = nullptr;        ///< host view, n_embd
    int32_t* db_hids_ = nullptr;
    float* db_hw_ = nullptr;
    uint32_t* db_hseq_ = nullptr;
    float* db_dx_ = nullptr;        ///< device view of the same bytes
    int32_t* db_dids_ = nullptr;
    float* db_dw_ = nullptr;
    uint32_t* db_dseq_ = nullptr;
    void* db_ev_ = nullptr;
    uint32_t db_seq_ = 0;
    size_t doorbell_bytes_ = 0;
    std::vector<int32_t> h_ids_, h_sel_;
    std::vector<uint8_t> h_raw_;
    core::ArenaExpertSource arena_src_;   ///< the experts section in system RAM (qwen4exp's default)
    core::FileExpertSource file_src_;     ///< the mapped fallback
    core::ExpertSource* esrc_ = nullptr;
    std::unique_ptr<core::ExpertTier> tier_;   ///< Basalt's adaptive VRAM / pinned-RAM / file placement
    int experts_fd_ = -1;                     ///< kept open while ExpertTier owns its file mapping and read ring
    std::vector<float> tier_cpu_rows_;        ///< [top-k][latent], the per-expert CPU outputs for one decode token
    core::ExpertCache cache_;                 ///< legacy fallback; the active Mistral5 path uses tier_
    std::mutex vision_mutex_;             ///< serializes temporary expert-cache loans across sessions
    std::unique_ptr<kernels::cpu::ExpertPool> pool_;   ///< the CPU workers for the misses
    std::vector<uint8_t> act_q_;          ///< host: the quantized latent (fmt.act_bytes)
    std::vector<std::vector<float>> job_out_;
    std::vector<kernels::cpu::ExpertJobMulti> jobs_;
};

}  // namespace basalt::models::mistral5
