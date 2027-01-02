// src/models/mistral5/engine.cpp
#include "models/mistral5/engine.hpp"
#include "models/mistral5/vision.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/mistral5/runtime.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/compiler.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/log.hpp"
// The fork's gfx900 kernels (built into libmodel_qwen4exp_kernels): the DeltaProduct's recurrence and its
// preprocessing, and the weighted RMS norm.  Their arithmetic is llama.cpp's pinned one.
#include "basalt/models/qwen4exp/kernels/native_gdn.hpp"
#include "basalt/models/qwen4exp/kernels/native_gdn_preprocess.hpp"
#include "basalt/models/qwen4exp/kernels/native_gr_norm.hpp"
#include "models/mistral5/kernels/ops.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>

#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>

namespace basalt::models::mistral5 {
namespace {

constexpr int kF32 = 0, kBF16 = 30;

bool ck(hipError_t e, const char* what, std::string& err) {
    if (e == hipSuccess) return false;
    err = std::string(what) + ": " + hipGetErrorString(e);
    return true;
}

// Only parameters consumed by the F32-only helper kernels need an F32 device copy.
// Projection matrices and embeddings stay in their original GGUF format.
bool needs_f32_parameter(const std::string& name) {
    static constexpr const char* suffixes[] = {
        "ssm_conv1d.weight",
        "ssm_dt.bias",
        "ssm_a.weight",
        "ssm_norm.weight",
        "indexer.k_norm.weight",
        "indexer.k_norm.bias",
        "indexer.q_norm.weight",
        "indexer.q_norm.bias",
        "indexer.proj.weight",
        "ffn_gate_inp.weight",
        "exp_probs_b.bias",
        "ffn_routed_norm.weight",
        "hc_attn_read.weight",
        "attn_norm.weight",
        "hc_moe_read.weight",
        "ffn_pre_exp_norm.weight",
        "hc_attn_mix.weight",
        "hc_attn_write.weight",
        "hc_ffn_read.weight",
        "ffn_norm.weight",
        "hc_ffn_mix.weight",
        "hc_ffn_write.weight",
        "hc_head_read.weight",
        "output_norm.weight",
    };
    for (const char* suffix : suffixes) {
        const size_t n = std::strlen(suffix);
        if (name.size() >= n && name.compare(name.size() - n, n, suffix) == 0 &&
            (name.size() == n || name[name.size() - n - 1] == '.'))
            return true;
    }
    return false;
}

}  // namespace


namespace {
bool sec_time_on() {
    static const bool on = std::getenv("MISTRAL5_SEC_TIME") != nullptr;
    return on;
}
}  // namespace

Engine::~Engine() {
    prefill_destroy();
    if (db_ev_) runtime::best_effort(hipEventDestroy((hipEvent_t) db_ev_), "destroying Mistral5 doorbell event");
    if (db_hx_) runtime::best_effort(hipHostFree(db_hx_), "freeing Mistral5 doorbell latent");
    if (db_hids_) runtime::best_effort(hipHostFree(db_hids_), "freeing Mistral5 doorbell ids");
    if (db_hw_) runtime::best_effort(hipHostFree(db_hw_), "freeing Mistral5 doorbell weights");
    if (db_hseq_) runtime::best_effort(hipHostFree(db_hseq_), "freeing Mistral5 doorbell sequence");
    tier_.reset();
    if (experts_fd_ >= 0) {
        basalt::platform::close_fd(experts_fd_);
        experts_fd_ = -1;
    }
    platform::free_aligned(ram_arena_);
    if (scratch_) runtime::best_effort(hipFree(scratch_), "freeing Mistral5 scratch");
    if (aux_) runtime::best_effort(hipFree(aux_), "freeing Mistral5 auxiliary weights");
    for (void* m : bf16_mats_) runtime::best_effort(hipFree(m), "freeing Mistral5 BF16 matrix");
    if (gguf_dev_) runtime::best_effort(hipFree(gguf_dev_), "freeing Mistral5 weights");
    if (stream_) runtime::best_effort(hipStreamDestroy((hipStream_t) stream_), "destroying Mistral5 stream");
    if (pool_ms_ > 0)
        basalt::log::info("basalt mistral5", "pool: %.1f ms per token over the run", pool_ms_ / (double) (token_tick_ > 0 ? token_tick_ : 1));
    if (sdsa_calls_ > 0)
        basalt::log::info("basalt mistral5", "sdsa (%lld calls): proj %.2f indexer %.2f attend %.2f out %.2f ms",
                          (long long) sdsa_calls_, sdsa_ms_[0] / sdsa_calls_, sdsa_ms_[1] / sdsa_calls_,
                          sdsa_ms_[2] / sdsa_calls_, sdsa_ms_[3] / sdsa_calls_);
    if (tok_n_ > 0)
        basalt::log::info("basalt mistral5", "token sections (%lld tokens): gdp %.1f sdsa %.1f ffn %.1f embed+head %.1f ms",
                          (long long) tok_n_, tok_ms_[0] / tok_n_, tok_ms_[1] / tok_n_, tok_ms_[2] / tok_n_,
                          tok_ms_[3] / tok_n_);
    if (sec_tokens_ > 0) {
        basalt::log::info("basalt mistral5",
                          "sections per token (%lld tokens): router %.1f topk %.1f latent_down %.1f route_copy %.1f "
                          "hits %.1f promo+cpu %.1f tail %.1f ms",
                          (long long) sec_tokens_, sec_ms_[0] / sec_tokens_, sec_ms_[1] / sec_tokens_,
                          sec_ms_[2] / sec_tokens_, sec_ms_[3] / sec_tokens_, sec_ms_[4] / sec_tokens_,
                          sec_ms_[5] / sec_tokens_, sec_ms_[6] / sec_tokens_);
    }
    if (!gemv_stats_.empty()) {
        double tot = 0;
        int64_t totb = 0;
        for (const auto& [n, st] : gemv_stats_) { tot += st.ms; totb += st.bytes; }
        std::vector<std::pair<double, std::string>> rows;
        for (const auto& [n, st] : gemv_stats_)
            rows.push_back({st.ms, n});
        std::sort(rows.begin(), rows.end(), [](auto& a, auto& b) { return a.first > b.first; });
        basalt::log::info("basalt mistral5", "gemv time: %.1f ms total, %.1f GB read (%.0f GB/s) over %zu tensors",
                          tot, (double) totb / 1e9, tot > 0 ? (double) totb / 1e6 / tot : 0.0, gemv_stats_.size());
        for (size_t i = 0; i < rows.size() && i < 400; ++i) {
            const GemvStat& st = gemv_stats_[rows[i].second];
            basalt::log::info("basalt mistral5", "  %-34s %8.2f ms %6lld calls %8.1f MB %6.0f GB/s",
                              rows[i].second.c_str(), st.ms, (long long) st.calls, (double) st.bytes / 1e6,
                              st.ms > 0 ? (double) st.bytes / 1e6 / st.ms : 0.0);
        }
    }
    if (expert_lookups() > 0)
        basalt::log::info("basalt mistral5", "experts: %lld of %lld lookups in VRAM (%.1f%%), %lld offloaded, %lld from file",
                          (long long) expert_hits(), (long long) expert_lookups(),
                          100.0 * (double) expert_hits() / (double) expert_lookups(),
                          (long long) expert_offloaded(), (long long) expert_file_reads());
    if (tier_) tier_->report("final");
    if (!profile_save_.empty()) {
        std::string e;
        if (!save_profile(profile_save_, e))
            basalt::log::warn("basalt mistral5", "the expert profile was not saved: %s", e.c_str());
    }
}

Engine::TRef Engine::t(const std::string& name) const {
    const auto it = refs_.find(name);
    return it == refs_.end() ? TRef{} : it->second;
}

const float* Engine::f(const std::string& name) const {
    const auto it = f32_off_.find(name);
    if (it != f32_off_.end()) return (const float*) ((const char*) aux_ + it->second);
    const auto r = refs_.find(name);
    return r == refs_.end() ? nullptr : (const float*) r->second.ptr;
}

const uint8_t* Engine::blob_of(int64_t l, int64_t e) const {
    if (tier_ && l >= 0 && l < (int64_t) moe_layer_.size()) {
        const int ml = moe_layer_[(size_t) l];
        if (ml >= 0) return tier_->host_blob(ml, (int) e);
    }
    if (const uint8_t* held = ram_held(l, e)) return held;
    return esrc_ ? esrc_->blob(l, e) : nullptr;
}

bool Engine::doorbell_prepare(std::string& err) {
    if (db_hx_ != nullptr) return true;
    const int64_t L = g_->latent, K = g_->n_expert_used;
    auto alloc = [&](size_t n, void** h, void** d) {
        if (hipHostMalloc(h, n, hipHostMallocMapped) != hipSuccess) return false;
        if (hipHostGetDevicePointer(d, *h, 0) != hipSuccess) return false;
        std::memset(*h, 0, n);
        doorbell_bytes_ += n;
        return true;
    };
    if (!alloc((size_t) L * 4, (void**) &db_hx_, (void**) &db_dx_) ||
        !alloc((size_t) K * 4, (void**) &db_hids_, (void**) &db_dids_) ||
        !alloc((size_t) K * 4, (void**) &db_hw_, (void**) &db_dw_) ||
        !alloc(4, (void**) &db_hseq_, (void**) &db_dseq_) ||
        hipEventCreateWithFlags((hipEvent_t*) &db_ev_, hipEventDisableTiming) != hipSuccess) {
        err = "mistral5: cannot allocate the routing doorbell";
        return false;
    }
    return true;
}

uint64_t Engine::conversion_reserve_bytes() const {
    uint64_t total = 0;
    for (const auto& [name, r] : refs_) {
        if (needs_f32_parameter(name) && r.type != kF32) {
            total += (size_t) r.ne0 * (size_t) r.ne1 * 4;
            total = (total + 255) / 256 * 256;
            continue;
        }
        if (r.ne1 <= 1 || name == "token_embd.weight" || needs_f32_parameter(name)) continue;
        if (r.type == kF32 || r.type == kBF16 || kernels::native_mmvq_supported(r.type) || kernels::iq_supported(r.type))
            continue;
        total += (uint64_t) r.ne0 * (uint64_t) r.ne1 * 2;
    }
    return total;
}

bool Engine::prepare_experts(const model::LoadRequest& req, core::LoadPlan& reads, uint64_t vision_host_bytes,
                            uint64_t vision_reserve_bytes, std::string& err) {
    core::ModelSources srcs;
    core::model_sources(pack_->file, srcs);
    if (srcs.experts.empty() || srcs.experts_layout.empty()) {
        err = "the pack has no experts section or expert layout";
        return false;
    }
    std::vector<uint8_t> layout;
    if (!core::read_range(srcs.experts_layout, layout, err)) return false;
    const std::string layout_text(layout.begin(), layout.end());
    if (!kernels::cpu::expert_layout_load_text(layout_text, g_->n_block, g_->n_expert, err,
                                                g_->latent, g_->n_ff_exp, 0.f))
        return false;
    const kernels::cpu::ExpertLayout& lay = kernels::cpu::expert_layout();

    if (d_grp_ptr_ != nullptr) {
        hit_grouped_ = true;
        for (int64_t l = 0; l < g_->n_block && hit_grouped_; ++l) {
            if (lay.bytes[(size_t) l] == 0) continue;
            const kernels::cpu::NativeFmt& f = lay.fmt[(size_t) l];
            if (f.n_ff % 64 != 0 || f.up_type != f.gu_type || !(g_->relu_cap > 0.f) ||
                !kernels::native_expert_supported(f.up_type, f.d_type, 8192, 8192, f.up_type))
                hit_grouped_ = false;
        }
        if (std::getenv("MISTRAL5_NO_HIT_GROUPED")) hit_grouped_ = false;
        if (!hit_grouped_) basalt::log::warn("basalt mistral5", "experts: grouped hit kernel off");
    }

    experts_fd_ = basalt::platform::open_fd_utf8(srcs.experts.path);
    if (experts_fd_ < 0) {
        err = "cannot open the experts section file: " + srcs.experts.path;
        return false;
    }

    hit_cap_ = std::max<int64_t>(g_->n_expert_used, 16);
    const int64_t L = g_->latent, F = g_->n_ff_exp;
    auto dm = [&](size_t bytes, void** p) { return hipMalloc(p, bytes) == hipSuccess; };
    const size_t scr = kernels::native_expert_scratch_bytes(hit_cap_, F);
    if (!dm((size_t) hit_cap_ * 8, (void**) &d_grp_ptr_) ||
        !dm((size_t) (hit_cap_ + 1) * 4, (void**) &d_grp_start_) ||
        !dm(4, (void**) &d_n_groups_) || !dm((size_t) hit_cap_ * 4, (void**) &d_ent_dst_) ||
        !dm((size_t) hit_cap_ * 4, (void**) &d_ent_tok_) || !dm((size_t) hit_cap_ * 4, (void**) &d_hit_w_) ||
        !dm((size_t) hit_cap_ * (size_t) L * 4, (void**) &d_exp_out_) || !dm(scr, &d_hit_scratch_)) {
        basalt::log::warn("basalt mistral5", "experts: no grouped hit buffers, per-expert launches");
        hit_grouped_ = false;
    }
    tier_cpu_rows_.assign((size_t) g_->n_expert_used * (size_t) L, 0.f);

    core::ExpertTierSpec spec;
    spec.area = "basalt mistral5";
    spec.name = "mistral5";
    spec.n_layers = n_moe_;
    spec.n_expert = (int) g_->n_expert;
    spec.top_k = (int) g_->n_expert_used;
    spec.n_embd = (int) g_->latent;
    spec.n_ff = (int) g_->n_ff_exp;
    spec.path = srcs.experts.path;
    spec.fd = experts_fd_;
    spec.range = srcs.experts;
    spec.gpus = req.gpus;
    spec.diag_tier_ram = req.diag_tier_ram;
    spec.diag_tier_vram = req.diag_tier_vram;
    spec.diag_tier_frozen = req.diag_tier_frozen;
    spec.vram_reserve_mib = req.vram_reserve_mib;
    spec.peer_reserve_mib = req.peer_reserve_mib;
    spec.expert_cache = req.expert_cache;
    spec.resident_budget = req.resident_budget;
    spec.pool_workers = req.pool_workers;
    spec.pool_affinity = req.pool_affinity;
    spec.pool_affinity_given = req.pool_affinity_given;
    spec.expert_profile = req.expert_profile;
    spec.host_cache_keep = vision_host_bytes +
        (uint64_t) std::max<int64_t>(1, g_prefill_chunk) * (uint64_t) g_->n_expert_used *
        (uint64_t) g_->latent * sizeof(float);
    for (int ml = 0; ml < n_moe_; ++ml) {
        const int block = moe_block_[(size_t) ml];
        const kernels::cpu::NativeFmt& f = lay.fmt[(size_t) block];
        core::ExpertTierSpec::Layer layer;
        layer.gu_type = f.gu_type;
        layer.d_type = f.d_type;
        layer.offset = lay.offset[(size_t) block];
        layer.blob_bytes = lay.bytes[(size_t) block];
        layer.relu2 = g_->relu_cap;
        spec.layers.push_back(layer);
    }
    spec.host.open = [this](std::string& host_err) {
        if (!prefill_prepare(host_err)) return false;
        return doorbell_prepare(host_err);
    };
    spec.host.bytes = [this]() { return (uint64_t) prefill_host_bytes() + (uint64_t) doorbell_bytes_; };

    uint64_t reserve_bytes = conversion_reserve_bytes() + vision_reserve_bytes;
    if (reserve_bytes < conversion_reserve_bytes()) {
        err = "mistral5: expert-tier reserve size overflow";
        return false;
    }
    core::ExpertTier::Reserve reserve;
    reserve.copies = reserve_bytes;
    reserve.homes = reserve_bytes;
    reserve.beside_homes = reserve_bytes;
    tier_ = std::make_unique<core::ExpertTier>(std::move(spec));
    if (!tier_->open(reserve, nullptr, reads, err)) return false;
    basalt::log::info("basalt mistral5",
                      "expert tier planned: %d layers, %d experts, top-%d, %.1f MiB reserved for post-load conversions and vision",
                      n_moe_, g_->n_expert, g_->n_expert_used, (double) reserve_bytes / 1048576.0);
    return true;
}

bool Engine::attach(std::string& err) {
    if (!tier_) {
        err = "mistral5: the Basalt expert tier was not planned";
        return false;
    }
    if (!tier_->attach(err)) return false;
    if (!convert_params(err) || !convert_routers(err)) return false;
    program::warn_spill(tier_->spill(), "");
    return true;
}

bool Engine::attach(int pool_workers, bool affinity_given, kernels::cpu::PoolAffinity affinity,
                    const std::string& profile, std::string& err, int expert_cache, size_t vision_reserve_bytes) {
    // pool_workers <= 0: the engine's own plan (auto_pool_workers: one worker per physical core but the host
    // thread's - qwen4exp's count, 3 + the host thread on a 4-core CPU)
    // like qwen4's serve on one card: no PCIe share by default, the misses run in the CPU pool while the GPU runs the
    // hits (--pcie-frac turns the GPU's PCIe read of misses on for an experiment)
    if (g_pcie_frac >= 0) set_pcie_frac(g_pcie_frac);
    if (pcie_num_ < 0) pcie_num_ = 0;
    if (!convert_params(err)) return false;
    if (!convert_routers(err)) return false;
    {
        // the grouped VRAM-hit experts' staging (kernels::native_expert_grouped)
        hit_cap_ = std::max<int64_t>(g_->n_expert_used, 16);
        const int64_t L = g_->latent, F = g_->n_ff_exp;
        auto dm = [&](size_t bytes, void** p) { return hipMalloc(p, bytes) == hipSuccess; };
        const size_t scr = kernels::native_expert_scratch_bytes(hit_cap_, F);
        if (!dm((size_t) hit_cap_ * 8, (void**) &d_grp_ptr_) || !dm((size_t) (hit_cap_ + 1) * 4, (void**) &d_grp_start_) ||
            !dm(4, (void**) &d_n_groups_) || !dm((size_t) hit_cap_ * 4, (void**) &d_ent_dst_) ||
            !dm((size_t) hit_cap_ * 4, (void**) &d_ent_tok_) || !dm((size_t) hit_cap_ * 4, (void**) &d_hit_w_) ||
            !dm((size_t) hit_cap_ * (size_t) L * 4, (void**) &d_exp_out_) || !dm(scr, &d_hit_scratch_)) {
            basalt::log::warn("basalt mistral5", "experts: no grouped hit buffers, per-expert launches");
        }
    }
    if (!experts_open(pool_workers, affinity_given, affinity, expert_cache, vision_reserve_bytes, err)) return false;
    if (!prefill_prepare(err)) return false;
    {   // the routing doorbell's mapped buffers
        const int64_t L = g_->latent, K = g_->n_expert_used;
        auto alloc = [&](size_t n, void** h, void** d) {
            if (hipHostMalloc(h, n, hipHostMallocMapped) != hipSuccess) return false;
            if (hipHostGetDevicePointer(d, *h, 0) != hipSuccess) return false;
            std::memset(*h, 0, n);
            return true;
        };
        if (!alloc((size_t) L * 4, (void**) &db_hx_, (void**) &db_dx_) ||
            !alloc((size_t) K * 4, (void**) &db_hids_, (void**) &db_dids_) ||
            !alloc((size_t) K * 4, (void**) &db_hw_, (void**) &db_dw_) ||
            !alloc(4, (void**) &db_hseq_, (void**) &db_dseq_) ||
            hipEventCreateWithFlags((hipEvent_t*) &db_ev_, hipEventDisableTiming) != hipSuccess) {
            err = "doorbell buffers";
            return false;
        }
    }
    if (sec_time_on()) {
        tok_ev_.assign((size_t) g_->n_block * 3 + 2, nullptr);   // token start, 3 per block, token end
        for (void*& e : tok_ev_)
            if (hipEventCreate((hipEvent_t*) &e) != hipSuccess) {
                err = "tok events";
                return false;
            }
        tok_ms_.assign(4, 0.0);
        sec_ev_.assign((size_t) n_moe_ * 8, nullptr);
        for (void*& e : sec_ev_)
            if (hipEventCreate((hipEvent_t*) &e) != hipSuccess) {   // timing needed: ElapsedTime
                err = "sec events";
                return false;
            }
        sec_ms_.assign(8, 0.0);
    }
    if (!profile.empty() && !load_profile(profile, err)) return false;
    if (!open_ram_tier(err)) return false;   // after the VRAM slots: it holds what they do not
    program::warn_spill(spill_, "");
    const char* save = std::getenv("MISTRAL5_PROFILE_SAVE");   // temporary: write the learned routing at exit
    if (save && *save) profile_save_ = save;
    basalt::log::info("basalt mistral5", "prefill chunk %lld tokens (%.2f GiB workspace)",
                      (long long) g_prefill_chunk, (double) prefill_bytes() / 1073741824.0);
    return true;
}

bool Engine::experts_open(int pool_workers, bool affinity_given, kernels::cpu::PoolAffinity affinity,
                          int expert_cache, size_t vision_reserve_bytes, std::string& err) {
    const Geometry& g = *g_;
    core::ModelSources srcs;
    core::model_sources(pack_->file, srcs);
    if (srcs.experts.empty()) {
        err = "the pack has no experts section";
        return false;
    }
    // the layout text is the engine's own reader (the gateless [up|down] form and the sparse block table are in it)
    std::vector<uint8_t> text;
    if (!core::read_range(srcs.experts_layout, text, err)) return false;
    const std::string layout_text(text.begin(), text.end());
    if (!kernels::cpu::expert_layout_load_text(layout_text, g.n_block, g.n_expert, err, g.latent, g.n_ff_exp, 0.f))
        return false;
    const kernels::cpu::ExpertLayout& lay = kernels::cpu::expert_layout();
    // the grouped hit kernel covers the gateless layers' formats and geometry
    if (d_grp_ptr_ != nullptr) {
        hit_grouped_ = true;
        for (int64_t l = 0; l < g.n_block && hit_grouped_; ++l) {
            if (lay.bytes[(size_t) l] == 0) continue;
            const kernels::cpu::NativeFmt& f = lay.fmt[(size_t) l];
            kernels::NativeExpertLayout Ln = kernels::native_expert_layout(f.up_type, f.d_type, f.n_embd, f.n_ff, 0.f,
                                                                          f.up_type);
            kernels::native_expert_gateless(Ln, g.relu_cap);
            // (the shapes passed here divide by every block size: only the types are asked about)
            if (f.n_ff % 64 != 0 || f.up_type != f.gu_type || !(g.relu_cap > 0.f) ||
                !kernels::native_expert_supported(f.up_type, f.d_type, 8192, 8192, f.up_type))
                hit_grouped_ = false;
        }
        if (std::getenv("MISTRAL5_NO_HIT_GROUPED")) hit_grouped_ = false;
        if (!hit_grouped_) basalt::log::warn("basalt mistral5", "experts: grouped hit kernel off");
    }

    // the RAM arena (qwen4exp's default); the mapped section when the machine cannot hold it
    core::ExpertFiles ef = core::ExpertFiles::from(srcs);
    std::string aerr;
    // Expert data is demand-paged from the mapped file by default. A full anonymous RAM copy can
    // take minutes to populate and compete with the serving process for memory. Enable it explicitly.
    if (std::getenv("MISTRAL5_RESIDENT_EXPERTS") && !std::getenv("MISTRAL5_MAP_EXPERTS") &&
        arena_src_.open(ef, g.n_block, g.n_expert, 6, aerr)) {
        esrc_ = &arena_src_;
        ram_bytes_ = (int64_t) lay.total;
        basalt::log::info("basalt mistral5", "experts: %.1f GiB in RAM (%s)",
                          (double) srcs.experts.bytes / 1073741824.0, arena_src_.note().c_str());
    } else {
        if (!aerr.empty())
            basalt::log::warn("basalt mistral5", "experts: resident RAM arena unavailable (%s); using mapped file",
                              aerr.c_str());
        else
            basalt::log::info("basalt mistral5", "experts: demand-paged from mapped file (RAM preload disabled)");
        if (!file_src_.open(srcs.experts, g.n_block, g.n_expert, err)) return false;
        esrc_ = &file_src_;
        ram_bytes_ = 0;
    }

    // the VRAM slot cache from what the card has left after the weights
    size_t free_b = 0, total_b = 0;
    if (ck(hipGetLastError(), "previous HIP operation", err)) return false;
    {
        const hipError_t me = hipMemGetInfo(&free_b, &total_b);
        if (me != hipSuccess) {
            err = std::string("hipMemGetInfo: ") + hipGetErrorString(me);
            return false;
        }
    }
    const size_t reserve = (size_t) 1024 << 20;   // the session's buffers and the serve's checkpoints
    const int64_t max_blob = (int64_t) lay.max_blob;
    const size_t pf_bytes = prefill_bytes();
    size_t avail = free_b;
    avail = avail > reserve ? avail - reserve : 0;
    avail = avail > pf_bytes ? avail - pf_bytes : 0;
    const int64_t vision_slots = vision_reserve_bytes > 0
        ? (int64_t) ((vision_reserve_bytes + (size_t) max_blob - 1) / (size_t) max_blob) : 0;
    int64_t slots = (int64_t) (avail / (size_t) max_blob);
    // The vision workspace is not a second allocation: its slots are borrowed from the tail of this arena.
    // An explicit expert-cache limit counts usable expert slots, so add the loan slots on top of that limit.
    if (expert_cache > 0) slots = std::min<int64_t>(slots, (int64_t) expert_cache + vision_slots);
    if (vision_slots > 0 && slots < vision_slots) {
        err = "mistral5: the VRAM budget cannot fit the Pixtral workspace inside the expert-cache arena";
        return false;
    }
    if (std::getenv("MISTRAL5_NO_CACHE")) slots = 0;
    if (slots > 0) {
        std::string xerr;
        if (!cache_.open(slots, n_moe_, g.n_expert, max_blob, xerr)) {
            basalt::log::warn("basalt mistral5", "experts: no VRAM cache (%s)", xerr.c_str());
            slots = 0;
        } else {
            // every layer its own share of the slots (arrival order would fill them inside the first layers); the
            // adaptive tier (adapt_layer) keeps the hottest experts of each layer in them
            cache_.set_per_layer_admission(true);
            if (ck(hipStreamCreate((hipStream_t*) &copy_stream_), "expert copy stream", err)) return false;
            if (ck(hipEventCreateWithFlags((hipEvent_t*) &ev_main_, hipEventDisableTiming), "expert copy event", err))
                return false;
            if (ck(hipEventCreateWithFlags((hipEvent_t*) &ev_copy_, hipEventDisableTiming), "expert copy event", err))
                return false;
        }
    }
    if (vision_slots > 0 && !cache_.valid()) {
        err = "mistral5: Pixtral dynamic vision requires the expert cache, but its VRAM allocation failed or was disabled";
        return false;
    }
    spill_ = {};
    if (esrc_ == &file_src_) {   // no RAM arena: what the card's slots do not hold, only the file holds
        spill_.total = (int64_t) n_moe_ * g.n_expert;
        spill_.experts = std::max<int64_t>(0, spill_.total - (int64_t) cache_.slots());
        spill_.bytes = (uint64_t) lay.total > (uint64_t) cache_.bytes() ? (uint64_t) lay.total - (uint64_t) cache_.bytes() : 0;
    }
    heat_.assign((size_t) g.n_block * (size_t) g.n_expert, 0.f);
    // the CPU worker pool for the misses
    pool_ = std::make_unique<kernels::cpu::ExpertPool>(
        kernels::cpu::start_pool_workers(pool_workers, affinity_given, affinity));
    basalt::log::info("basalt mistral5", "experts: %lld VRAM slots of %.2f MiB (%.1f GiB), %d CPU pool workers",
                      (long long) cache_.slots(), (double) max_blob / 1048576.0,
                      (double) cache_.bytes() / 1073741824.0, pool_->workers());
    if (vision_slots > 0)
        basalt::log::info("basalt mistral5", "vision: dynamic Pixtral lending enabled; %lld expert-cache slots "
                          "(%.1f MiB) reserved for each image loan", (long long) vision_slots,
                          (double) vision_reserve_bytes / 1048576.0);
    return true;
}

bool Engine::upload(core::LoadPlan& reads, std::string& err) {
    const core::Json* tensors = pack_->file.meta().get("tensors");
    if (!tensors) {
        err = "no tensor table";
        return false;
    }
    const core::FileRange gguf = pack_->file.range("gguf");
    gguf_bytes_ = (size_t) gguf.bytes;
    if (ck(hipMalloc(&gguf_dev_, gguf_bytes_), "hipMalloc gguf", err)) return false;
    {
        const int file = reads.file(gguf.path);
        const uint64_t chunk = 64ull << 20;
        for (uint64_t off = 0; off < gguf.bytes; off += chunk) {
            const uint64_t n = std::min<uint64_t>(chunk, gguf.bytes - off);
            core::LoadItem it;
            it.file = file;
            it.off = gguf.offset + off;
            it.bytes = n;
            it.dev = (uint8_t*) gguf_dev_ + off;
            it.device = 0;
            reads.add(it);
        }
    }
    // the gguf section lives in VRAM now: its file pages must not hold RAM (MemFree is what the serve's
    // start guard reads, and the experts' mapping needs the page cache)
    {
        const int fd = basalt::platform::open_fd_utf8(gguf.path);
        if (fd >= 0) {
            basalt::platform::advise_dontneed(fd, gguf.offset, gguf.bytes);
            basalt::platform::close_fd(fd);
        }
    }
    for (const auto& [name, e] : tensors->members) {
        const core::Json* ty = e.get("type_id");
        const core::Json* off = e.get("offset");
        const core::Json* shape = e.get("shape");
        if (!ty || !off || !shape) continue;
        TRef r;
        r.type = (int) ty->i64();
        r.ptr = (const char*) gguf_dev_ + (uint64_t) off->i64();
        r.ne0 = shape->items.size() > 0 ? shape->items[0].i64() : 1;
        r.ne1 = shape->items.size() > 1 ? shape->items[1].i64() : 1;
        refs_[name] = r;
    }
    return true;
}

bool Engine::convert_routers(std::string& err) {
    // the router's dot runs in F32 on its pack weights: a BF16 copy (84 MiB, 1.7 ms vs 3 ms a token) rounds every
    // router logit where llama.cpp multiplies the F32 rows, and a flipped expert is a wrong token
    (void) err;
    router_off_.assign((size_t) g_->n_block, -1);
    return true;
}

bool Engine::convert_routers_bf16_unused(std::string& err) {
    const Geometry& g = *g_;
    router_off_.assign((size_t) g.n_block, -1);
    int64_t total = 0;
    for (int64_t l = 0; l < g.n_block; ++l) {
        if (pack_->blocks[(size_t) l].ffn != Ffn::Moe) continue;
        const TRef r = t("blk." + std::to_string(l) + ".ffn_gate_inp.weight");
        if (!r.ptr || r.type != kF32 || r.ne0 != g.n_embd || r.ne1 != g.n_expert) continue;
        router_off_[(size_t) l] = total;
        total += r.ne0 * r.ne1;
    }
    if (total == 0) return true;
    if (ck(hipMalloc(&router_bf16_, (size_t) total * 2), "router bf16", err)) return false;
    for (int64_t l = 0; l < g.n_block; ++l) {
        if (router_off_[(size_t) l] < 0) continue;
        const TRef r = t("blk." + std::to_string(l) + ".ffn_gate_inp.weight");
        kernels::f32_to_bf16_bulk((const float*) r.ptr, router_bf16_ + router_off_[(size_t) l], r.ne0 * r.ne1,
                                  stream_);
    }
    if (ck(hipStreamSynchronize((hipStream_t) stream_), "router bf16 sync", err)) return false;
    basalt::log::info("basalt mistral5", "routers: %lld MoE blocks as BF16 (%.1f MiB) for bf16_gemv_fp32_mmvf",
                      (long long) n_moe_, (double) total * 2.0 / 1048576.0);
    return true;
}

bool Engine::convert_params(std::string& err) {
    // Only the small parameter tensors passed to F32-only helper kernels are widened.
    // Quantized projection matrices and embeddings remain in their native device format.
    std::vector<std::string> convert;
    size_t aux_bytes = 0;
    for (const auto& [name, r] : refs_) {
        if (!needs_f32_parameter(name) || r.type == kF32) continue;
        const size_t rb = cpu::row_bytes_of(r.type, r.ne0);
        if (rb == 0) {
            err = "tensor " + name + ": no row size for type " + std::to_string(r.type);
            return false;
        }
        f32_off_[name] = aux_bytes;
        aux_bytes += (size_t) r.ne0 * (size_t) r.ne1 * 4;
        aux_bytes = (aux_bytes + 255) / 256 * 256;
        convert.push_back(name);
    }
    aux_bytes_ = aux_bytes;
    if (aux_bytes_ > 0) {
        size_t free_bytes = 0, total_bytes = 0;
        if (ck(hipMemGetInfo(&free_bytes, &total_bytes), "hipMemGetInfo before aux", err)) return false;
        if (aux_bytes_ > free_bytes) {
            err = "Mistral5 F32 operator parameters need " +
                  std::to_string(aux_bytes_ / (1024 * 1024)) + " MiB, but only " +
                  std::to_string(free_bytes / (1024 * 1024)) + " MiB of VRAM is free";
            return false;
        }
        if (ck(hipMalloc(&aux_, aux_bytes_), "hipMalloc aux", err)) return false;
        basalt::log::info("basalt mistral5", "parameters: %.1f MiB widened to F32 (%zu tensors)",
                          (double) aux_bytes_ / 1048576.0, convert.size());
    }
    for (const std::string& name : convert) {
        const TRef r = refs_[name];
        const size_t rb = cpu::row_bytes_of(r.type, r.ne0);
        std::vector<uint8_t> raw(rb * (size_t) r.ne1);
        if (ck(hipMemcpy(raw.data(), r.ptr, raw.size(), hipMemcpyDeviceToHost), "aux read", err)) return false;
        Tensor tmp;
        tmp.type = r.type;
        tmp.ne[0] = r.ne0;
        tmp.ne[1] = r.ne1;
        tmp.ne[2] = tmp.ne[3] = 1;
        tmp.bytes = std::move(raw);
        cpu::Mat m;
        if (!cpu::as_mat(tmp, m, err)) return false;
        std::vector<float> out;
        if (!cpu::to_f32(m, out, err)) return false;
        float* dst = (float*) ((char*) aux_ + f32_off_[name]);
        if (ck(hipMemcpy(dst, out.data(), (size_t) r.ne0 * (size_t) r.ne1 * 4, hipMemcpyHostToDevice), "aux up",
               err))
            return false;
    }
    return convert_matrices(err);
}

// A weight matrix of a type with no GPU matrix-vector kernel (F16, Q4_1, ...) is decoded once on the host and kept as
// BF16, which the decode and the prompt path both read.  Every type ggml can decode therefore works in every layer.
bool Engine::convert_matrices(std::string& err) {
    size_t total = 0;
    int n = 0;
    for (auto& [name, r] : refs_) {
        if (r.ne1 <= 1 || name == "token_embd.weight" || needs_f32_parameter(name)) continue;
        if (r.type == kF32 || r.type == kBF16 || kernels::native_mmvq_supported(r.type) ||
            kernels::iq_supported(r.type))
            continue;
        const size_t rb = cpu::row_bytes_of(r.type, r.ne0);
        if (rb == 0) {
            err = "tensor " + name + ": no row size for type " + std::to_string(r.type);
            return false;
        }
        Tensor tmp;
        tmp.type = r.type;
        tmp.ne[0] = r.ne0;
        tmp.ne[1] = r.ne1;
        tmp.ne[2] = tmp.ne[3] = 1;
        tmp.bytes.resize(rb * (size_t) r.ne1);
        if (ck(hipMemcpy(tmp.bytes.data(), r.ptr, tmp.bytes.size(), hipMemcpyDeviceToHost), "matrix read", err))
            return false;
        cpu::Mat m;
        std::vector<float> values;
        if (!cpu::as_mat(tmp, m, err) || !cpu::to_f32(m, values, err)) {
            err = "tensor " + name + ": " + err;
            return false;
        }
        std::vector<uint16_t> half(values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &values[i], sizeof bits);
            half[i] = (uint16_t) ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        }
        void* dev = nullptr;
        if (ck(hipMalloc(&dev, half.size() * 2), "hipMalloc BF16 matrix", err)) return false;
        bf16_mats_.push_back(dev);
        if (ck(hipMemcpy(dev, half.data(), half.size() * 2, hipMemcpyHostToDevice), "matrix up", err)) return false;
        r.ptr = dev;
        r.type = kBF16;
        total += half.size() * 2;
        ++n;
    }
    if (n > 0)
        basalt::log::info("basalt mistral5", "matrices: %d without a GPU kernel for their type, held as BF16 (%.1f MiB)",
                          n, (double) total / 1048576.0);
    return true;
}

void Engine::expert_mv(int type, const void* w, const void* xq, float* y, int64_t n_in, int64_t n_out,
                       int ncols) const {
    if (kernels::iq_supported(type))
        kernels::iq_mmvq(type, w, xq, y, (int) n_in, (int) n_out, ncols, stream_);
    else
        kernels::native_mmvq(type, w, xq, y, (int) n_in, (int) n_out, ncols, stream_);
}

bool Engine::open(Pack& pack, TensorReader& reader, core::LoadPlan& reads, std::string& err) {
    pack_ = &pack;
    g_ = &pack.g;
    reader_ = &reader;
    if (ck(hipStreamCreateWithFlags((hipStream_t*) &stream_, hipStreamNonBlocking), "stream", err)) return false;
    if (!upload(reads, err)) return false;

    const Geometry& g = *g_;
    const int64_t E = g.n_embd;
    gdp_slot_.assign((size_t) g.n_block, -1);
    attn_slot_.assign((size_t) g.n_block, -1);
    moe_layer_.assign((size_t) g.n_block, -1);
    moe_block_.clear();
    for (int64_t l = 0; l < g.n_block; ++l) {
        if (pack.blocks[(size_t) l].mixer == Mixer::Gdp) gdp_slot_[(size_t) l] = n_gdp_++;
        else attn_slot_[(size_t) l] = n_attn_++;
        if (pack.blocks[(size_t) l].ffn == Ffn::Moe) {
            moe_layer_[(size_t) l] = n_moe_++;
            moe_block_.push_back((int) l);
        }
    }

    const size_t scratch_bytes = (size_t) 48 << 20;
    if (ck(hipMalloc(&scratch_, scratch_bytes), "hipMalloc scratch", err)) return false;
    char* b = (char*) scratch_;
    size_t off = 0;
    auto take = [&](size_t n) -> float* {
        off = (off + 255) / 256 * 256;
        float* p = (float*) (b + off);
        off += n;
        return p;
    };
    const int64_t C = g.gdp_head * (g.gdp_d + g.gdp_r * (g.gdp_d + g.gdp_v));
    d_emb_ = (float*) take((size_t) E * 4);
    d_cur_ = (float*) take((size_t) E * 4);
    d_sum_ = (float*) take((size_t) E * 4);
    d_shortcut_ = (float*) take((size_t) E * 4);
    d_update_ = (float*) take((size_t) E * 4);
    d_qkv_ = (float*) take((size_t) C * 4);
    d_mixed_ = (float*) take((size_t) C * 4);
    d_vpad_ = (float*) take((size_t) g.gdp_r * g.gdp_head * g.gdp_d * 4);
    d_beta_ = (float*) take((size_t) g.gdp_head * g.gdp_r * 4);
    d_alpha_ = (float*) take((size_t) g.gdp_head * 4);
    d_gate_ = (float*) take((size_t) g.gdp_head * 4);
    const size_t zero_floats = std::max<size_t>((size_t) g.gdp_head * g.gdp_d, (size_t) g.gdp_head);
    d_zeros_ = (float*) take(zero_floats * 4);
    if (ck(hipMemset(d_zeros_, 0, zero_floats * 4), "initializing DeltaProduct zero buffer", err))
        return false;
    d_gdpout_ = (float*) take((size_t) g.gdp_head * g.gdp_d * 4);
    d_gated_ = (float*) take((size_t) g.gdp_head * g.gdp_v * 4);
    d_qv_ = (float*) take((size_t) g.n_head * g.head_dim * 4);
    d_attn_ = (float*) take((size_t) g.n_head * g.head_dim * 4);
    d_krow_ = (float*) take((size_t) g.head_dim * 4);
    d_vrow_ = (float*) take((size_t) g.head_dim * 4);
    d_kw_ = (float*) take((size_t) g.idx_dim * 4);
    d_ki_ = (float*) take((size_t) g.idx_dim * 4);
    d_qidx_ = (float*) take((size_t) g.idx_head * g.idx_dim * 4);
    d_wraw_ = (float*) take((size_t) g.idx_head * 4);
    d_scores_ = (float*) take((size_t) 1048576 * 4);
    d_attn_scratch_ = (float*) take((size_t) sdsa_scratch_floats((int) g.n_head, (int) g.head_dim, g.idx_topk) * 4);
    d_ids_ = (int32_t*) take((size_t) 1048576 * 4);
    d_ffn_ = (float*) take((size_t) std::max<int64_t>(g.n_ff_dense, g.n_ff_exp) * 4);
    d_ffn2_ = (float*) take((size_t) std::max<int64_t>(g.n_ff_dense, g.n_ff_exp) * 4);
    d_latent_ = (float*) take((size_t) g.latent * 4);
    d_comb_ = (float*) take((size_t) g.latent * 4);
    d_rlogit_ = (float*) take((size_t) g.n_expert * 4);
    d_rids_ = (int32_t*) take((size_t) g.n_expert_used * 4);
    d_rw_ = (float*) take((size_t) g.n_expert_used * 4);
    d_hidden_ = (float*) take((size_t) E * 4);
    d_logits_ = (float*) take((size_t) g.n_vocab * 4);
    d_xq_ = take((size_t) ((g.n_ff_dense / 32 + 1) * 36));
    d_xq2_ = take((size_t) ((std::max<int64_t>(g.n_ff_exp, g.n_ff_dense) / 32 + 1) * 36));

    h_latent_.assign((size_t) g.latent, 0.f);
    h_comb_.assign((size_t) g.latent, 0.f);
    h_w_.assign((size_t) g.n_expert_used, 0.f);
    h_ids_.assign((size_t) g.n_expert_used, 0);
    h_emb_.assign((size_t) E, 0.f);
    h_buf_.assign((size_t) std::max<int64_t>(g.n_ff_exp, E), 0.f);
    h_scores_.assign(1 << 20, 0.f);
    h_sel_.assign((size_t) g.idx_topk, 0);
    d_yexp_ = (float*) take((size_t) g.latent * 4);
    return true;
}

int64_t Engine::kv_cache_bytes() const {
    const Geometry& g = *g_;
    return (int64_t) n_attn_ * (int64_t) 32768 * (int64_t) (2 * g.head_dim + g.idx_dim) * 4;   // per 32k cells
}

void Engine::adapt_layer(int64_t l, int max_swaps, bool async, std::string& err) {
    if (!cache_.valid() || err.size()) return;
    const int64_t n = g_->n_expert;
    const size_t base = (size_t) l * (size_t) n;
    if (kernels::cpu::expert_layout().bytes[(size_t) l] == 0) return;
    auto& h = heat_;
    std::vector<int32_t> cand;
    for (int32_t e = 0; e < (int32_t) n; ++e)
        if (cache_.slot_of(moe_layer_[(size_t) l], e) < 0 && h[base + (size_t) e] > 0.f) cand.push_back(e);
    if (cand.empty()) return;
    std::sort(cand.begin(), cand.end(), [&](int32_t a, int32_t b) {
        const float ha = h[base + (size_t) a], hb = h[base + (size_t) b];
        return ha != hb ? ha > hb : a < b;
    });
    int done = 0;
    for (const int32_t e : cand) {
        if (done >= max_swaps) break;
        int32_t slot = cache_.admit(moe_layer_[(size_t) l], e);
        if (slot < 0) {   // the layer's slots are full: its coldest resident gives way, if the candidate is hotter
            int32_t victim = -1;
            float coldest = 0.f;
            for (int32_t x = 0; x < (int32_t) n; ++x) {
                if (cache_.slot_of(moe_layer_[(size_t) l], x) < 0) continue;
                const float hx = h[base + (size_t) x];
                if (victim < 0 || hx < coldest) { victim = x; coldest = hx; }
            }
            if (victim < 0) break;
            if (!(h[base + (size_t) e] > coldest * 1.1f + 1.f)) break;
            slot = cache_.slot_of(moe_layer_[(size_t) l], victim);
            cache_.replace(moe_layer_[(size_t) l], victim, e);
        }
        if (slot < 0) break;
        const uint8_t* blob = blob_of(l, e);
        if (!blob) continue;
        std::string ferr;
        const bool ok = async ? cache_.fill_slot(slot, blob, copy_stream_, ferr)
                              : cache_.fill_slot_blocking(slot, blob, ferr);
        if (!ok) {
            err = "mistral5: " + ferr;
            return;
        }
        ++swaps_;
        ++done;
    }
}

bool Engine::save_profile(const std::string& path, std::string& err) {
    if (path.empty() || !cache_.valid() || heat_.empty()) return true;
    std::vector<uint8_t> resident(heat_.size(), 0);
    for (int64_t l = 0; l < g_->n_block; ++l)
        for (int64_t e = 0; e < g_->n_expert; ++e)
            if (cache_.slot_of(moe_layer_[(size_t) l], e) >= 0) resident[(size_t) (l * g_->n_expert + e)] = 1;
    std::vector<double> heat(heat_.begin(), heat_.end());
    std::vector<std::pair<int32_t, int32_t>> prior;
    const auto ranked = core::rank_learned_profile(g_->n_block, g_->n_expert, resident, heat, prior);
    if (!core::write_expert_profile(path, g_->n_block, g_->n_expert, ranked, err)) return false;
    basalt::log::info("basalt mistral5", "experts: profile saved to %s (%zu pairs, %lld swaps)",
                      path.c_str(), ranked.size(), (long long) swaps_);
    return true;
}

bool Engine::load_profile(const std::string& path, std::string& err) {
    if (path.empty() || !cache_.valid()) return true;
    std::vector<std::pair<int32_t, int32_t>> ranked;
    int64_t slots = 0;
    core::FileRange r(path, 0, 0);
    if (!core::read_expert_profile(r, g_->n_block, g_->n_expert, ranked, slots, err)) return false;
    ranked_ = ranked;
    int64_t filled = 0;
    for (const auto& [l, e] : ranked) {
        if (filled >= cache_.slots()) break;
        if (kernels::cpu::expert_layout().bytes[(size_t) l] == 0) continue;
        if (cache_.slot_of(moe_layer_[(size_t) l], e) >= 0) continue;
        const int32_t slot = cache_.admit(moe_layer_[(size_t) l], e);
        if (slot < 0) continue;   // this layer's quota is full: the other layers still fill
        const uint8_t* blob = blob_of(l, e);
        if (!blob) continue;
        std::string ferr;
        if (!cache_.fill_slot_blocking(slot, blob, ferr)) {
            err = ferr;
            return false;
        }
        ++filled;
    }
    basalt::log::info("basalt mistral5", "experts: %lld of %lld VRAM slots placed from %s (%zu pairs ranked)",
                      (long long) filled, (long long) cache_.slots(), path.c_str(), ranked.size());
    return true;
}

bool Engine::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    if (tier_) {
        tier_->expert_map(total, homes, routed);
        return true;
    }
    const Geometry& g = *g_;
    if (!map_.is_open()) map_.open(n_moe_, (int) g.n_expert);
    total = map_.total();
    homes.clear();
    homes.reserve((size_t) total);
    for (const int32_t p : map_.pairs()) {
        const int64_t ml = p / g.n_expert, e = p % g.n_expert;
        const int64_t b = ml < (int64_t) moe_block_.size() ? moe_block_[(size_t) ml] : -1;
        const bool on_gpu = b >= 0 && cache_.valid() && cache_.slot_of(moe_layer_[(size_t) b], e) >= 0;
        homes.push_back((uint8_t) (on_gpu ? core::ExpertHome::Vram
                                          : (b >= 0 && ram_held(b, e)) || (ram_blob_.empty() && ram_bytes_ > 0)
                                              ? core::ExpertHome::Ram : core::ExpertHome::File));
    }
    map_.take(routed);
    return true;
}

size_t Engine::fixed_bytes() const {
    const Geometry& g = *g_;
    const int64_t C = g.gdp_head * (g.gdp_d + g.gdp_r * (g.gdp_d + g.gdp_v));
    size_t n = (size_t) g.n_stream * g.n_embd;
    n += (size_t) n_gdp_ * ((size_t) C * (g.gdp_conv - 1) + (size_t) g.gdp_head * g.gdp_d * g.gdp_d);
    return n * 4 + 4096;   // the block's alignment padding is inside the prefix
}

size_t Engine::kv_row_bytes() const {
    const Geometry& g = *g_;
    return (size_t) n_attn_ * (size_t) (2 * g.head_dim + g.idx_dim) * 4;
}

size_t Engine::session_bytes(int64_t max_ctx) const {
    const Geometry& g = *g_;
    const int64_t C = g.gdp_head * (g.gdp_d + g.gdp_r * (g.gdp_d + g.gdp_v));
    size_t n = (size_t) g.n_stream * g.n_embd;
    n += (size_t) n_gdp_ * ((size_t) C * (g.gdp_conv - 1) + (size_t) g.gdp_head * g.gdp_d * g.gdp_d);
    n += (size_t) n_attn_ * (size_t) max_ctx * (size_t) (2 * g.head_dim + g.idx_dim);
    return n * 4 + 4096;
}

bool Engine::session_new(SessionState& s, int64_t max_ctx, std::string& err) const {
    const Geometry& g = *g_;
    const size_t bytes = session_bytes(max_ctx);
    if (ck(hipMalloc(&s.streams, bytes), "hipMalloc session", err)) return false;
    char* b = (char*) s.streams;
    size_t off = 0;
    auto take = [&](size_t n) -> float* {
        off = (off + 255) / 256 * 256;
        float* p = (float*) (b + off);
        off += n;
        return p;
    };
    const int64_t C = g.gdp_head * (g.gdp_d + g.gdp_r * (g.gdp_d + g.gdp_v));
    s.max_ctx = max_ctx;
    (void) take((size_t) g.n_stream * g.n_embd * 4);
    s.conv = take((size_t) n_gdp_ * (size_t) C * (g.gdp_conv - 1) * 4);
    s.gdn = take((size_t) n_gdp_ * (size_t) g.gdp_head * g.gdp_d * g.gdp_d * 4);
    s.kcache = take((size_t) n_attn_ * (size_t) max_ctx * (size_t) g.head_dim * 4);
    s.vcache = take((size_t) n_attn_ * (size_t) max_ctx * (size_t) g.head_dim * 4);
    s.idxk = take((size_t) n_attn_ * (size_t) max_ctx * (size_t) g.idx_dim * 4);
    return session_zero(s, err);
}

void Engine::session_free(SessionState& s) const {
    if (s.streams) runtime::best_effort(hipFree(s.streams), "freeing Mistral5 session state");
    s = SessionState{};
}

bool Engine::session_zero(SessionState& s, std::string& err) const {
    return !ck(hipMemsetAsync(s.streams, 0, session_bytes(s.max_ctx), (hipStream_t) stream_), "session zero", err);
}

bool Engine::embed_row(int32_t tok, std::string& err) {
    const TRef r = t("token_embd.weight");
    if (!r.ptr) {
        err = "no token_embd.weight";
        return false;
    }
    const size_t rb = cpu::row_bytes_of(r.type, r.ne0);
    if (rb == 0 || rb > (1u << 20)) {
        err = "token_embd row size " + std::to_string(rb);
        return false;
    }
    h_raw_.resize(rb);
    if (ck(hipMemcpy(h_raw_.data(), (const char*) r.ptr + (size_t) tok * rb, rb, hipMemcpyDeviceToHost), "emb",
           err))
        return false;
    if (r.type == kF32) {
        std::memcpy(h_emb_.data(), h_raw_.data(), (size_t) r.ne0 * 4);
    } else {
        const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) r.type);
        if (!tr || !tr->to_float) {
            err = "no dequantizer for token_embd";
            return false;
        }
        tr->to_float(h_raw_.data(), h_emb_.data(), r.ne0);
    }
    return !ck(hipMemcpyAsync(d_emb_, h_emb_.data(), (size_t) r.ne0 * 4, hipMemcpyHostToDevice,
                               (hipStream_t) stream_), "emb h2d", err);
}

bool Engine::encode_image(ImageEncoder& encoder, const uint8_t* data, size_t bytes, int32_t img_break,
                          int32_t img_end, std::vector<float>& rows, int& n_rows, model::ImageGrid& grid,
                          std::string& err) {
    std::lock_guard<std::mutex> guard(vision_mutex_);
    std::vector<float> brk, end;
    if (!token_embedding(img_break, brk, err) || !token_embedding(img_end, end, err)) return false;
    if (!encoder.staged()) {
        err = "the Pixtral image encoder is not staged";
        return false;
    }
    if (!tier_) {
        err = "dynamic Pixtral vision requires the Basalt expert tier";
        return false;
    }
    const uint64_t region_bytes = encoder.region_bytes();
    if (region_bytes == 0) {
        err = "the Pixtral workspace size is zero";
        return false;
    }
    tier_->settle();
    void* workspace = nullptr;
    if (ck(hipMalloc(&workspace, (size_t) region_bytes), "allocating the reserved Pixtral workspace", err))
        return false;
    const auto encode_start = std::chrono::steady_clock::now();
    bool ok = encoder.encode(data, bytes, brk.data(), end.data(), workspace, rows, n_rows, grid, err);
    if (hipDeviceSynchronize() != hipSuccess && ok) {
        err = std::string("synchronizing Pixtral before releasing its workspace: ") + hipGetErrorString(hipGetLastError());
        ok = false;
    }
    const double encode_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - encode_start).count();
    const hipError_t freed = hipFree(workspace);
    if (freed != hipSuccess && ok) {
        err = std::string("freeing the reserved Pixtral workspace: ") + hipGetErrorString(freed);
        ok = false;
    }
    basalt::log::info("basalt mistral5", "vision: Pixtral encoding %s in %.0f ms (%.1f MiB reserved outside expert homes)",
                      ok ? "complete" : "failed", encode_ms, (double) region_bytes / 1048576.0);
    return ok;
}

bool Engine::token_embedding(int32_t tok, std::vector<float>& embedding, std::string& err) {
    if (!embed_row(tok, err)) return false;
    if (ck(hipStreamSynchronize((hipStream_t) stream_), "image token embedding sync", err)) return false;
    embedding.assign(h_emb_.begin(), h_emb_.begin() + g_->n_embd);
    return true;
}

// `x` is the F32 input and `xq` its Q8_1 form: the quantized weights read xq, BF16 and F32 weights read x.
void Engine::proj(const std::string& name, const float* x, const float* xq, float* y, int64_t n_out,
                  std::string& err) const {
    if (!err.empty()) return;
    const TRef r = t(name);
    if (!r.ptr) {
        err = "no tensor " + name;
        return;
    }
    static const bool gt = std::getenv("MISTRAL5_GEMV_TIME") != nullptr;
    if (gt && ck(hipStreamSynchronize((hipStream_t) stream_), "GEMV timing pre-sync", err)) return;
    const auto t0 = gt ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (r.type == kBF16) {
        kernels::bf16_gemv_fp32_mmvf(x, (const uint16_t*) r.ptr, y, r.ne0, n_out, stream_);
    } else if (r.type == kF32) {
        kernels::f32_rows_dot(x, (const float*) r.ptr, y, 1, n_out, r.ne0, stream_);
    } else if (kernels::native_mmvq_supported(r.type)) {
        kernels::native_mmvq(r.type, r.ptr, xq, y, (int) r.ne0, (int) n_out, 1, stream_);
    } else if (kernels::iq_supported(r.type)) {
        // MXFP4 and the other formats implemented by iq_mmvq use the same Q8_1 activation contract.
        kernels::iq_mmvq(r.type, r.ptr, xq, y, (int) r.ne0, (int) n_out, 1, stream_);
    } else {
        err = "tensor " + name + " has no GFX900 MMVQ kernel for type " + std::to_string(r.type);
        return;
    }
    if (gt) {
        if (ck(hipStreamSynchronize((hipStream_t) stream_), "GEMV timing post-sync", err)) return;
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        GemvStat& st = gemv_stats_[name];
        st.ms += ms;
        ++st.calls;
        const size_t row_bytes = r.type == kBF16 ? (size_t) r.ne0 * 2
                                 : r.type == kF32 ? (size_t) r.ne0 * 4
                                 : kernels::native_mmvq_supported(r.type)
                                     ? kernels::native_mmvq_weight_bytes(r.type, (int) r.ne0, 1)
                                     : kernels::iq_row_bytes(r.type, r.ne0);
        st.bytes += (int64_t) row_bytes * n_out;
    }
}

void Engine::proj_from(const std::string& name, const float* x, float* y, int64_t n_in, int64_t n_out,
                       std::string& err) {
    kernels::native_quantize_q8_1(x, d_xq_, (int) n_in, 1, stream_);
    proj(name, x, d_xq_, y, n_out, err);
}

bool Engine::gdp_(SessionState& s, int64_t l, int64_t slot, const float* x, float* update, std::string& err) {
    const Geometry& g = *g_;
    const std::string pre = "blk." + std::to_string(l) + ".";
    const int64_t h = g.gdp_head, d = g.gdp_d, v = g.gdp_v, r = g.gdp_r, E = g.n_embd;
    const int64_t C = h * (d + r * (d + v));
    auto S = (hipStream_t) stream_;

    kernels::native_quantize_q8_1(x, d_xq_, (int) E, 1, stream_);
    proj(pre + "attn_q.weight", x, d_xq_, d_qkv_, h * d, err);
    proj(pre + "attn_k.weight", x, d_xq_, d_qkv_ + h * d, h * d * r, err);
    proj(pre + "attn_v.weight", x, d_xq_, d_qkv_ + h * d * (1 + r), h * v * r, err);
    proj(pre + "ssm_beta.weight", x, d_xq_, d_beta_, h * r, err);
    proj(pre + "ssm_alpha.weight", x, d_xq_, d_alpha_, h, err);
    proj(pre + "attn_gate.weight", x, d_xq_, d_gated_, h * v, err);
    if (!err.empty()) return false;

    // 4-tap conv with the carried history, then SiLU
    const float* cw = f(pre + "ssm_conv1d.weight");
    if (!cw) {
        err = "no " + pre + "ssm_conv1d.weight";
        return false;
    }
    float* history = s.conv + (size_t) slot * (size_t) C * 3;
    kernels::native_gdn_conv_silu(history, d_qkv_, cw, d_ffn_, d_mixed_, C, 4, stream_);

    // q (one step), k (r steps): L2-normalised per head; v: padded to d
    kernels::native_gdn_l2_norm(d_mixed_, h, d, 1e-6f, stream_);
    kernels::native_gdn_l2_norm(d_mixed_ + h * d, h * r, d, 1e-6f, stream_);
    gdp_pad_v(d_vpad_, d_mixed_ + h * d * (1 + r), r, h, v, d, stream_);
    kernels::native_gdn_beta_gate(d_beta_, h * r, stream_);
    kernels::native_gdn_gate(d_alpha_, f(pre + "ssm_dt.bias"), f(pre + "ssm_a.weight"), d_gate_, h, stream_);

    // r recurrence steps over the layer's state; decay at step 0, the read at step r-1 (q is zero before)
    float* state = s.gdn + (size_t) slot * (size_t) h * d * d;
    const kernels::GdnShapes shapes{d, h, h};
    for (int64_t step = 0; step < r; ++step) {
        const float* q_step = step == r - 1 ? d_mixed_ : d_zeros_;
        const float* gate_step = step == 0 ? d_gate_ : d_zeros_;
        kernels::native_gdn_step(state, q_step, d_mixed_ + h * d + step * h * d, d_vpad_ + step * h * d,
                                 gate_step, d_beta_ + step * h, d_gdpout_, shapes, stream_);
    }
    gdp_take_v(d_ffn_, d_gdpout_, h, v, d, stream_);
    gdp_out_norm(d_ffn_, d_gated_, f(pre + "ssm_norm.weight"), d_ffn2_, h, v, g.rms_eps, stream_);
    proj_from(pre + "attn_output.weight", d_ffn2_, update, h * v, E, err);
    (void) S;
    return err.empty();
}

bool Engine::sdsa_(SessionState& s, int64_t l, int64_t slot, int64_t pos, const float* x, float* update,
                   std::string& err) {
    const Geometry& g = *g_;
    const std::string pre = "blk." + std::to_string(l) + ".";
    const int64_t E = g.n_embd, hd = g.head_dim, nh = g.n_head;
    auto S = (hipStream_t) stream_;

    static const bool sdsa_t = std::getenv("MISTRAL5_SDSA_TIME") != nullptr;
    auto stamp = [&]() { return std::chrono::steady_clock::now(); };
    auto lap4 = [&](int i, std::chrono::steady_clock::time_point& t0) {
        if (!sdsa_t) return true;
        if (ck(hipStreamSynchronize(S), "SDSA timing sync", err)) return false;
        const auto t1 = stamp();
        sdsa_ms_[i] += std::chrono::duration<double, std::milli>(t1 - t0).count();
        t0 = t1;
        return true;
    };
    auto t_sd0 = sdsa_t ? stamp() : std::chrono::steady_clock::time_point{};
    kernels::native_quantize_q8_1(x, d_xq_, (int) E, 1, stream_);
    proj(pre + "attn_q.weight", x, d_xq_, d_qv_, nh * hd, err);
    proj(pre + "attn_k.weight", x, d_xq_, d_krow_, hd, err);
    proj(pre + "attn_v.weight", x, d_xq_, d_vrow_, hd, err);
    proj(pre + "indexer.attn_k.weight", x, d_xq_, d_kw_, g.idx_dim, err);
    if (!err.empty()) return false;

    float* kc = s.kcache + ((size_t) slot * (size_t) s.max_ctx) * (size_t) hd;
    float* vc = s.vcache + ((size_t) slot * (size_t) s.max_ctx) * (size_t) hd;
    float* ik = s.idxk + ((size_t) slot * (size_t) s.max_ctx) * (size_t) g.idx_dim;
    if (ck(hipMemcpyAsync(kc + (size_t) pos * hd, d_krow_, (size_t) hd * 4, hipMemcpyDeviceToDevice, S),
           "SDSA key cache copy", err) ||
        ck(hipMemcpyAsync(vc + (size_t) pos * hd, d_vrow_, (size_t) hd * 4, hipMemcpyDeviceToDevice, S),
           "SDSA value cache copy", err))
        return false;
    layernorm(d_kw_, f(pre + "indexer.k_norm.weight"), f(pre + "indexer.k_norm.bias"), d_ki_, 1, g.idx_dim,
              g.idx_eps, stream_);
    if (ck(hipMemcpyAsync(ik + (size_t) pos * g.idx_dim, d_ki_, (size_t) g.idx_dim * 4,
                          hipMemcpyDeviceToDevice, S), "SDSA index cache copy", err))
        return false;

    const int64_t n_kv = pos + 1;
    const int32_t* ids = nullptr;
    int64_t n_ids = 0;
    if (n_kv > g.idx_topk) {
        // the indexer's query: LayerNorm(x) then attn_q_b; the 4 head weights; the scores; the top-2048
        layernorm(x, f(pre + "indexer.q_norm.weight"), f(pre + "indexer.q_norm.bias"), d_sum_, 1, E, g.idx_eps,
                  stream_);
        proj_from(pre + "indexer.attn_q_b.weight", d_sum_, d_qidx_, E, g.idx_head * g.idx_dim, err);
        kernels::f32_rows_dot(d_sum_, f(pre + "indexer.proj.weight"), d_wraw_, 1, g.idx_head, E, stream_);
        if (!err.empty()) return false;
        indexer_scores(d_qidx_, d_wraw_, ik, n_kv, (int) g.idx_head, (int) g.idx_dim,
                       1.f / std::sqrt((float) (g.idx_head * g.idx_dim)), d_scores_, stream_);
        sdsa_topk(d_scores_, n_kv, (int) g.idx_topk, d_ids_, stream_);
        ids = d_ids_;
        n_ids = g.idx_topk;
    }
    if (!lap4(1, t_sd0)) return false;
    sdsa_attend(d_qv_, kc, vc, n_kv, ids, n_ids, d_attn_, d_attn_scratch_, (int) nh, (int) hd,
                1.f / std::sqrt((float) hd), stream_);
    if (!lap4(2, t_sd0)) return false;
    proj_from(pre + "attn_output.weight", d_attn_, update, nh * hd, E, err);
    if (!lap4(3, t_sd0)) return false;
    if (sdsa_t) ++sdsa_calls_;
    return err.empty();
}

bool Engine::moe_(int64_t l, const float* x, const float* shortcut, float* update, std::string& err) {
    const Geometry& g = *g_;
    const std::string pre = "blk." + std::to_string(l) + ".";
    const int64_t E = g.n_embd, L = g.latent, F = g.n_ff_exp;
    auto S = (hipStream_t) stream_;

    static const bool mtt = std::getenv("MISTRAL5_TOKEN_TIME") != nullptr;
    double t_look = 0, t_gpu = 0, t_cpu = 0;
    auto mtick = [&]() {
        if (mtt && ck(hipStreamSynchronize(S), "MoE timing sync", err))
            return std::chrono::steady_clock::time_point{};
        return std::chrono::steady_clock::now();
    };
    auto mlap = [&](double& acc, std::chrono::steady_clock::time_point& t0) {
        if (!mtt) return;
        const auto t1 = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
        t0 = t1;
    };
    const int64_t sec_l = moe_seen_++;
    auto mark = [&](int i) {
        if (sec_ev_.empty()) return true;
        const int64_t ml = (sec_l < n_moe_ ? sec_l : sec_l % n_moe_);
        return !ck(hipEventRecord((hipEvent_t) sec_ev_[(size_t) (ml * 8 + i)], S),
                   "MoE timing event", err);
    };
    if (!mark(0)) return false;
    auto m0 = mtt ? mtick() : std::chrono::steady_clock::time_point{};
    if (!err.empty()) return false;
    if (router_bf16_ && router_off_[(size_t) l] >= 0) {
        if (mtt && ck(hipStreamSynchronize(S), "router timing pre-sync", err)) return false;
        const auto rt0 = mtt ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        kernels::bf16_gemv_fp32_mmvf(shortcut, router_bf16_ + router_off_[(size_t) l], d_rlogit_, E, (int) g.n_expert,
                                     stream_);
        if (mtt) {
            if (ck(hipStreamSynchronize(S), "router timing post-sync", err)) return false;
            GemvStat& st = gemv_stats_["Xgate_inp.bf16_gemv"];
            st.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rt0).count();
            ++st.calls;
            st.bytes += (int64_t) g.n_expert * E * 2;
        }
    } else if (std::getenv("MISTRAL5_GEMV_TIME")) {   // the router's dot in the same ledger as the mmvq tensors
        static const bool gtt = true;
        (void) gtt;
        if (ck(hipStreamSynchronize(S), "router GEMV timing pre-sync", err)) return false;
        const auto tt0 = std::chrono::steady_clock::now();
        kernels::f32_rows_dot(shortcut, f(pre + "ffn_gate_inp.weight"), d_rlogit_, 1, g.n_expert, E, stream_);
        if (ck(hipStreamSynchronize(S), "router GEMV timing post-sync", err)) return false;
        GemvStat& st = gemv_stats_["Xgate_inp.f32_rows_dot"];
        st.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tt0).count();
        ++st.calls;
        st.bytes += (int64_t) g.n_expert * E * 4;
    } else
    kernels::f32_rows_dot(shortcut, f(pre + "ffn_gate_inp.weight"), d_rlogit_, 1, g.n_expert, E, stream_);
    if (!mark(1)) return false;   // the router's GEMV
    router_sigmoid_topk(d_rlogit_, f(pre + "exp_probs_b.bias"), d_rids_, d_rw_, (int) g.n_expert,
                        (int) g.n_expert_used, g.expert_scale, stream_);
    if (!mark(2)) return false;   // the top-k
    proj_from(pre + "ffn_latent_down.weight", shortcut, d_latent_, E, L, err);
    if (!err.empty()) return false;
    if (!mark(3)) return false;   // the latent down projection

    // the routing to the host through the DOORBELL (qwen4exp's handoff): one kernel writes the latent, the ids and
    // the weights into mapped pinned memory and rings a word the host polls - no stream sync in the layer.  The
    // driver call per poll is required for the device's write to become host-visible.
    {
        const uint32_t want = ++db_seq_;
        kernels::doorbell_publish(d_latent_, d_rids_, d_rw_, L, g.n_expert_used, db_dx_, db_dids_, db_dw_, db_dseq_,
                                  S);
        if (ck(hipEventRecord((hipEvent_t) db_ev_, S), "doorbell event", err)) return false;
        volatile uint32_t* const seq = db_hseq_;
        for (;;) {
            const hipError_t q = hipEventQuery((hipEvent_t) db_ev_);
            if (*seq >= want) break;
            if (q == hipSuccess) {
                if (*seq < want) {
                    err = "mistral5: the doorbell did not ring";
                    return false;
                }
                break;
            }
            if (q != hipErrorNotReady) {
                err = std::string("mistral5: doorbell query: ") + hipGetErrorString(q);
                return false;
            }
            basalt::platform::cpu_relax();
        }
    }
    if (!mark(4)) return false;   // the routing to the host (doorbell)
    basalt::core::progress_beat();   // the GPU reached this layer: a token over a mapped section can outlast WATCHDOG_S
    basalt::core::progress_tick();

    if (ck(hipMemsetAsync(d_comb_, 0, (size_t) L * 4, S), "clearing MoE combination buffer", err))
        return false;
    // ---- the layer's plan (qwen4exp's ExpertDispatch kinds, T = 1): 0 = VRAM (resident, or a free slot filled from
    //      the arena on this stream), 1 = PCIe (the pinned arena's device alias, read by the GPU), -1 = the CPU pool.
    const int64_t K = g.n_expert_used;
    struct Miss { const uint8_t* blob; float w; };
    int32_t kind[64];
    int32_t miss_j[64];
    int nmiss = 0, ncpu = 0;
    std::vector<Miss> misses;
    // a mapped section: this layer's experts off the card are read from the disk together, not one page fault at a time
    if (esrc_ != nullptr) {
        int32_t want[64];
        int m = 0;
        for (int64_t j = 0; j < K && m < 64; ++j) {
            const int32_t e = (int32_t) db_hids_[(size_t) j];
            if ((!cache_.valid() || cache_.slot_of(moe_layer_[(size_t) l], e) < 0) && !ram_held(l, e)) want[m++] = e;
        }
        if (m > 0) esrc_->advise_cpu(l, want, m);
    }
    for (int64_t j = 0; j < K; ++j) {
        const int64_t e = db_hids_[(size_t) j];
        const float wj = db_hw_[(size_t) j];
        if (map_.is_open() && moe_layer_[(size_t) l] >= 0) map_.note(moe_layer_[(size_t) l], (int) e);
        heat_[(size_t) (l * g.n_expert + e)] += 1.f;
        const int32_t slot = cache_.valid() ? cache_.slot_of(moe_layer_[(size_t) l], e) : core::kNotResident;
        if (slot >= 0) {
            ++hits_;
            kind[j] = 0;
            continue;
        }
        const uint8_t* blob = blob_of(l, e);
        if (!blob) {
            err = "mistral5: no blob for block " + std::to_string(l) + " expert " + std::to_string(e);
            return false;
        }
        if (esrc_ == &file_src_ && !ram_held(l, e)) ++files_;
        // compulsory miss: a free slot is taken and filled on the compute stream; the fill and the kernel are on one
        // stream in that order, so it is a GPU hit in this call (qwen4exp's expert_hit_run)
        const int32_t cand = cache_.valid() ? cache_.admit(moe_layer_[(size_t) l], e) : core::kNotResident;
        if (cand >= 0) {
            std::string ferr;
            if (!cache_.fill_slot(cand, blob, S, ferr)) {
                err = "mistral5: " + ferr;
                return false;
            }
            ++admitted_;
            kind[j] = 0;
            continue;
        }
        kind[j] = -1;   // CPU for now; the PCIe share is taken below
        misses.push_back({blob, wj});
        miss_j[nmiss++] = (int32_t) j;
    }
    // the PCIe share of the distinct misses: the last pcie_num/256 in routing order, when the arena is device-aliased
    if (pcie_num_ > 0 && nmiss > 0 && esrc_ != nullptr) {
        const int m = (nmiss * pcie_num_) >> 8;
        for (int i = nmiss - m; i < nmiss; ++i) {
            const int32_t j = miss_j[i];
            const int64_t e = db_hids_[(size_t) j];
            if (esrc_->device_alias(l, e) == nullptr) continue;
            kind[j] = 1;
            ++offloaded_;
        }
    }
    // the CPU's jobs: the distinct entries left on -1 (T = 1: one per expert)
    std::vector<Miss> cpu_misses;
    cpu_misses.reserve(misses.size());
    for (size_t mi = 0; mi < misses.size(); ++mi) {
        if (kind[miss_j[mi]] < 0) {
            cpu_misses.push_back(misses[mi]);
            ++refused_;
        }
    }
    ncpu = (int) cpu_misses.size();
    const kernels::cpu::NativeFmt& fmt = kernels::cpu::expert_layout().fmt[(size_t) l];
    // ---- the CPU's share goes FIRST so the workers wake while the host launches the GPU's share (qwen4exp:
    //      start_split_multi_native before the hit launch, finish after)
    if (ncpu > 0) {
        if (act_q_.size() < fmt.act_bytes) act_q_.assign(fmt.act_bytes, 0);
        kernels::cpu::native_quant_act(fmt, db_hx_, act_q_.data());
        job_out_.assign((size_t) ncpu, std::vector<float>((size_t) L, 0.f));
        jobs_.assign((size_t) ncpu, kernels::cpu::ExpertJobMulti{});
        for (int mi = 0; mi < ncpu; ++mi) {
            jobs_[(size_t) mi].blob = cpu_misses[(size_t) mi].blob;
            jobs_[(size_t) mi].nt = 1;
            jobs_[(size_t) mi].nact[0] = act_q_.data();
            jobs_[(size_t) mi].out[0] = job_out_[(size_t) mi].data();
        }
        pool_->start_split_multi_native(fmt, jobs_.data(), ncpu);
    }
    // ---- the GPU's share: the VRAM groups and the PCIe groups in one grouped kernel
    int ngpu = 0;
    h_grp_ptr_.assign((size_t) K, 0);
    h_grp_start_.assign((size_t) K + 1, 0);
    h_ent_dst_.assign((size_t) K, 0);
    h_ent_tok_.assign((size_t) K, 0);
    h_hit_w_.assign((size_t) K, 0.f);
    for (int64_t j = 0; j < K; ++j) {
        if (kind[j] < 0) continue;
        const int64_t e = db_hids_[(size_t) j];
        const uint8_t* p = kind[j] == 0 ? cache_.device_slot(cache_.slot_of(moe_layer_[(size_t) l], e)) : esrc_->device_alias(l, e);
        if (p == nullptr) continue;
        h_grp_ptr_[(size_t) ngpu] = (uint64_t) (uintptr_t) p;
        h_grp_start_[(size_t) ngpu] = ngpu;
        h_ent_dst_[(size_t) ngpu] = (int32_t) j;   // the routed index: the combine weights are in routing order
        h_hit_w_[(size_t) j] = db_hw_[(size_t) j];
        ++ngpu;
    }
    h_grp_start_[(size_t) ngpu] = ngpu;
    if (ngpu > 0) {
        kernels::quantize_q8_1_rows(d_latent_, 1, L, d_xq_, stream_);
        if (hit_grouped_ && (int64_t) K <= hit_cap_) {
            if (ck(hipMemcpyAsync(d_grp_ptr_, h_grp_ptr_.data(), (size_t) ngpu * 8, hipMemcpyHostToDevice, S), "plan ptrs", err) ||
                ck(hipMemcpyAsync(d_grp_start_, h_grp_start_.data(), (size_t) (ngpu + 1) * 4, hipMemcpyHostToDevice, S), "plan start", err) ||
                ck(hipMemcpyAsync(d_n_groups_, &ngpu, 4, hipMemcpyHostToDevice, S), "plan groups", err) ||
                ck(hipMemcpyAsync(d_ent_dst_, h_ent_dst_.data(), (size_t) ngpu * 4, hipMemcpyHostToDevice, S), "plan dst", err) ||
                ck(hipMemcpyAsync(d_ent_tok_, h_ent_tok_.data(), (size_t) ngpu * 4, hipMemcpyHostToDevice, S), "plan tok", err) ||
                ck(hipMemcpyAsync(d_hit_w_, h_hit_w_.data(), (size_t) K * 4, hipMemcpyHostToDevice, S), "plan w", err) ||
                ck(hipMemsetAsync(d_exp_out_, 0, (size_t) K * (size_t) L * 4, S), "plan zero", err))
                return false;
            kernels::NativeExpertLayout Ln = kernels::native_expert_layout(fmt.up_type, fmt.d_type, fmt.n_embd,
                                                                          fmt.n_ff, 0.f, fmt.up_type);
            kernels::native_expert_gateless(Ln, g.relu_cap);
            kernels::native_expert_grouped(Ln, (const unsigned long long*) d_grp_ptr_, d_grp_start_, d_n_groups_,
                                           d_ent_dst_, d_ent_tok_, ngpu, ngpu, d_xq_, d_hit_scratch_, d_exp_out_, S, 0);
            combine_weighted_rows(d_comb_, d_exp_out_, d_hit_w_, (int) K, (int) L, S);
        } else {
            for (int64_t j = 0; j < K; ++j) {
                if (kind[j] < 0) continue;
                const int64_t e = db_hids_[(size_t) j];
                const uint8_t* dev = kind[j] == 0 ? cache_.device_slot(cache_.slot_of(moe_layer_[(size_t) l], e))
                                                  : esrc_->device_alias(l, e);
                expert_mv(fmt.up_type, dev + fmt.up_off, d_xq_, d_ffn_, L, F, 1);
                relu2(d_ffn_, d_ffn2_, F, g.relu_cap, S);
                kernels::quantize_q8_1_rows(d_ffn2_, 1, F, d_xq2_, stream_);
                expert_mv(fmt.d_type, dev + fmt.down_off, d_xq2_, d_yexp_, F, L, 1);
                add_scaled(d_comb_, d_yexp_, db_hw_[(size_t) j], L, S);
            }
        }
    }
    if (!mark(5)) return false;
    if (mtt && ck(hipStreamSynchronize(S), "MoE timing sync", err)) return false;
    mlap(t_gpu, m0);
    if (!mark(6)) return false;
    if (ncpu > 0) {
        pool_->finish_split_multi_native();
        std::fill(h_comb_.begin(), h_comb_.end(), 0.f);
        for (int mi = 0; mi < ncpu; ++mi)
            for (int64_t i = 0; i < L; ++i) h_comb_[(size_t) i] += cpu_misses[(size_t) mi].w * job_out_[(size_t) mi][(size_t) i];
        if (ck(hipMemcpyAsync(d_yexp_, h_comb_.data(), (size_t) L * 4, hipMemcpyHostToDevice, S), "moe h2d", err))
            return false;
        kernels::add_inplace(d_comb_, d_yexp_, L, S);
    }
    mlap(t_cpu, m0);
    if (mtt)
        basalt::log::info("basalt mistral5", "moe block %lld: look %.2f gpu %.2f (%d gpu) cpu %.2f (%d cpu)",
                          (long long) l, t_look, t_gpu, ngpu, t_cpu, ncpu);

    kernels::native_gr_rms_norm_weighted(d_comb_, f(pre + "ffn_routed_norm.weight"), d_latent_, (int) L, 1,
                                         g.rms_eps, stream_);
    proj_from(pre + "ffn_latent_up.weight", d_latent_, update, L, E, err);
    if (!err.empty()) return false;
    // the shared expert runs on the FFN read (not the shortcut)
    proj_from(pre + "ffn_up_shexp.weight", x, d_ffn_, E, F, err);
    if (!err.empty()) return false;
    relu2(d_ffn_, d_ffn2_, F, g.relu_cap, stream_);
    proj_from(pre + "ffn_down_shexp.weight", d_ffn2_, d_ffn_, F, E, err);
    if (!err.empty()) return false;
    kernels::add_inplace(update, d_ffn_, E, stream_);
    if (!mark(7)) return false;
    if (moe_seen_ == n_moe_) moe_seen_ = 0;
    return true;
}

bool Engine::dense_mlp_(int64_t l, const float* x, float* update, std::string& err) {
    const Geometry& g = *g_;
    const std::string pre = "blk." + std::to_string(l) + ".";
    proj_from(pre + "ffn_up.weight", x, d_ffn_, g.n_embd, g.n_ff_dense, err);
    if (!err.empty()) return false;
    relu2(d_ffn_, d_ffn2_, g.n_ff_dense, g.relu_cap, stream_);
    proj_from(pre + "ffn_down.weight", d_ffn2_, update, g.n_ff_dense, g.n_embd, err);
    return err.empty();
}

bool Engine::token(SessionState& s, int32_t tok, int64_t pos, bool want_logits, std::string& err) {
    const Geometry& g = *g_;
    const int64_t E = g.n_embd, ns = g.n_stream;
    auto S = (hipStream_t) stream_;
#if defined(BASALT_MISTRAL5_TOKEN_TIME)
    static const bool tt = true;   // built with -DMISTRAL5_TOKEN_TIME=ON
#else
    static const bool tt = std::getenv("MISTRAL5_TOKEN_TIME") != nullptr;
#endif
    double t_mix = 0, t_moe = 0, t_dense = 0, t_head = 0;
    auto now = [&]() {
        if (tt && ck(hipStreamSynchronize(S), "token timing sync", err))
            return std::chrono::steady_clock::time_point{};
        return std::chrono::steady_clock::now();
    };
    auto t0 = tt ? now() : std::chrono::steady_clock::time_point{};
    if (!err.empty()) return false;
    auto tmark = [&](size_t i) {
        if (tok_ev_.empty()) return true;
        return !ck(hipEventRecord((hipEvent_t) tok_ev_[i], S), "token timing event", err);
    };
    if (!tmark(0)) return false;
    ++token_tick_;
    if (tier_) tier_->begin_token();
    if (copy_inflight_) {
        if (ck(hipStreamWaitEvent(S, (hipEvent_t) ev_copy_, 0), "expert copy wait", err)) return false;
        copy_inflight_ = false;
    }
    for (float& hv : heat_) hv *= 0.95f;
    auto lap = [&](double& acc) {
        if (!tt) return;
        const auto t1 = std::chrono::steady_clock::now();
        acc += std::chrono::duration<double, std::milli>(t1 - t0).count();
        t0 = t1;
    };
    if (!embed_row(tok, err)) return false;
    for (int64_t i = 0; i < ns; ++i) {
        if (ck(hipMemcpyAsync(s.streams + i * E, d_emb_, (size_t) E * 4, hipMemcpyDeviceToDevice, S),
               "copying token embedding to residual streams", err))
            return false;
    }

    for (int64_t l = 0; l < g.n_block; ++l) {
        const Block& b = pack_->blocks[(size_t) l];
        const std::string pre = "blk." + std::to_string(l) + ".";
        stream_read(d_sum_, s.streams, f(pre + "hc_attn_read.weight"), E, (int) ns, stream_);
        kernels::native_gr_rms_norm_weighted(d_sum_, f(pre + "attn_norm.weight"), d_cur_, (int) E, 1, g.rms_eps,
                                            stream_);
        if (b.ffn == Ffn::Moe) {
            stream_read(d_sum_, s.streams, f(pre + "hc_moe_read.weight"), E, (int) ns, stream_);
            kernels::native_gr_rms_norm_weighted(d_sum_, f(pre + "ffn_pre_exp_norm.weight"), d_shortcut_, (int) E, 1,
                                                g.rms_eps, stream_);
        }
        if (!tmark((size_t) (1 + l * 3))) return false;
        if (b.mixer == Mixer::Gdp) {
            if (!gdp_(s, l, gdp_slot_[(size_t) l], d_cur_, d_update_, err)) return false;
        } else {
            if (!sdsa_(s, l, attn_slot_[(size_t) l], pos, d_cur_, d_update_, err)) return false;
        }
        if (!tmark((size_t) (1 + l * 3 + 1))) return false;
        stream_write(s.streams, f(pre + "hc_attn_mix.weight"), f(pre + "hc_attn_write.weight"), d_update_, E,
                     (int) ns, stream_);
        lap(t_mix);
        if (b.ffn != Ffn::None) {
            stream_read(d_sum_, s.streams, f(pre + "hc_ffn_read.weight"), E, (int) ns, stream_);
            kernels::native_gr_rms_norm_weighted(d_sum_, f(pre + "ffn_norm.weight"), d_cur_, (int) E, 1, g.rms_eps,
                                                stream_);
            if (b.ffn == Ffn::Moe) {
                if (!moe_(l, d_cur_, d_shortcut_, d_update_, err)) return false;
                lap(t_moe);
            } else {
                if (!dense_mlp_(l, d_cur_, d_update_, err)) return false;
                lap(t_dense);
            }
            stream_write(s.streams, f(pre + "hc_ffn_mix.weight"), f(pre + "hc_ffn_write.weight"), d_update_, E,
                         (int) ns, stream_);
        }
        if (!tmark((size_t) (1 + l * 3 + 2))) return false;
    }
    if (tt)
        basalt::log::info("basalt mistral5", "token time: mixer %.1f ms, moe %.1f ms, dense %.1f ms, total %.1f ms",
                          t_mix, t_moe, t_dense, t_mix + t_moe + t_dense + t_head);
    if (!want_logits) return true;
    stream_read(d_sum_, s.streams, f("hc_head_read.weight"), E, (int) ns, stream_);
    kernels::native_gr_rms_norm_weighted(d_sum_, f("output_norm.weight"), d_hidden_, (int) E, 1, g.rms_eps, stream_);
    proj_from("output.weight", d_hidden_, d_logits_, E, g.n_vocab, err);
    lap(t_head);
    if (!tmark((size_t) tok_ev_.size() - 1)) return false;
    if (tt)
        basalt::log::info("basalt mistral5", "token time: mixer %.1f ms, moe %.1f ms, dense %.1f ms, head %.1f ms, total %.1f ms",
                          t_mix, t_moe, t_dense, t_head, t_mix + t_moe + t_dense + t_head);
    if (!tok_ev_.empty() && want_logits) {
        if (ck(hipStreamSynchronize(S), "token timing sync", err)) return false;
        auto el = [&](size_t a, size_t b) {
            float v = 0;
            if (ck(hipEventElapsedTime(&v, (hipEvent_t) tok_ev_[a], (hipEvent_t) tok_ev_[b]),
                   "token timing elapsed time", err))
                return 0.0;
            return (double) v;
        };
        for (int64_t l = 0; l < g.n_block; ++l) {
            const double mx = el((size_t) (1 + l * 3), (size_t) (1 + l * 3 + 1));
            if (!err.empty()) return false;
            if (pack_->blocks[(size_t) l].mixer == Mixer::Gdp) tok_ms_[0] += mx;    // DeltaProduct mixer
            else tok_ms_[1] += mx;                                                  // sparse attention (SDSA)
            tok_ms_[2] += el((size_t) (1 + l * 3 + 1), (size_t) (1 + l * 3 + 2));   // ffn (moe / dense)
            if (!err.empty()) return false;
        }
        tok_ms_[3] += el(0, 1);                                                 // prologue (embed)
        tok_ms_[3] += el(tok_ev_.size() - 2, tok_ev_.size() - 1);               // head
        if (!err.empty()) return false;
        ++tok_n_;
    }
    if (!sec_ev_.empty() && want_logits) {
        if (ck(hipStreamSynchronize(S), "section timing sync", err)) return false;
        for (int64_t ml = 0; ml < n_moe_; ++ml)
            for (int i = 0; i < 7; ++i) {
                float ms = 0;
                if (ck(hipEventElapsedTime(&ms, (hipEvent_t) sec_ev_[(size_t) (ml * 8 + i)],
                                           (hipEvent_t) sec_ev_[(size_t) (ml * 8 + i + 1)]),
                       "section timing elapsed time", err))
                    return false;
                sec_ms_[(size_t) i] += ms;
            }
        ++sec_tokens_;
    }
    return err.empty();
}

bool Engine::copy_logits(float* out, int64_t n, std::string& err) const {
    const int64_t m = std::min(n, g_->n_vocab);
    return !ck(hipMemcpyAsync(out, d_logits_, (size_t) m * 4, hipMemcpyDeviceToHost, (hipStream_t) stream_), "logits",
               err) &&
           !ck(hipStreamSynchronize((hipStream_t) stream_), "logits sync", err);
}

}  // namespace basalt::models::mistral5
