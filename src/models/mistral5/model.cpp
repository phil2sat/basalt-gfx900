// src/models/mistral5/model.cpp - the Mistral 5 load plan and sessions.
#include "models/mistral5/model.hpp"
#include "basalt/models/mistral5/runtime.hpp"

#include "basalt/core/conversation_cache.hpp"
#include "basalt/kernels/logprobs.hpp"
#include "basalt/log.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/vision.hpp"
#include "basalt/vision/mmproj.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdlib>
#include <cmath>
#include <cstring>

namespace basalt::models::mistral5 {
namespace {

model::Result fail(const std::string& msg) { return {model::Status::Error, msg}; }

}  // namespace

Mistral5Session::Mistral5Session(Engine* engine, SessionState state, ImageEncoder* image_encoder,
                                 int32_t img_token, int32_t img_break, int32_t img_end)
    : engine_(engine), state_(state), image_encoder_(image_encoder), img_token_(img_token),
      img_break_(img_break), img_end_(img_end) {
    const int64_t nv = engine_->n_vocab();
    hipStream_t st = (hipStream_t) engine_->stream();
    if (hipMalloc(&d_bias_, (size_t) nv * 4) != hipSuccess) d_bias_ = nullptr;
    if (hipMalloc(&d_mask_, (size_t) nv * 4) != hipSuccess) d_mask_ = nullptr;
    if (hipMalloc(&d_picks_, 4) != hipSuccess) d_picks_ = nullptr;
    if (hipMalloc(&d_hist_, (size_t) 4096 * 4) != hipSuccess) d_hist_ = nullptr;
    if (hipMalloc(&d_lp_out_, (size_t) kernels::kLogprobStride * 4) != hipSuccess) d_lp_out_ = nullptr;
    const size_t scratch = kernels::row_logprobs_scratch_floats(1, (int) nv);
    if (hipMalloc(&d_lp_scratch_, scratch * 4) != hipSuccess) d_lp_scratch_ = nullptr;
    (void) st;
}

Mistral5Session::~Mistral5Session() {
    if (d_bias_) runtime::best_effort(hipFree(d_bias_), "freeing session bias buffer");
    if (d_mask_) runtime::best_effort(hipFree(d_mask_), "freeing session mask buffer");
    if (d_picks_) runtime::best_effort(hipFree(d_picks_), "freeing session sampler buffer");
    if (d_hist_) runtime::best_effort(hipFree(d_hist_), "freeing session history buffer");
    if (d_lp_out_) runtime::best_effort(hipFree(d_lp_out_), "freeing session logprob buffer");
    if (d_lp_scratch_) runtime::best_effort(hipFree(d_lp_scratch_), "freeing session logprob scratch");
    if (engine_ && state_.streams) engine_->session_free(state_);
}

bool Mistral5Session::sample_(int32_t& pick, const kernels::SamplerParams& sp_in, std::string& err) {
    if (!d_picks_) {
        err = "mistral5: no sampler buffers";
        return false;
    }
    kernels::SamplerParams sp = sp_in;
    const int64_t nv = engine_->n_vocab();
    sp.logit_bias = bias_on_ && d_bias_ ? d_bias_ : nullptr;
    const int* history = nullptr;
    int history_len = 0;
    if (!sp.greedy && sp.penalty_last_n > 0 && d_hist_) {
        const int64_t want = std::min<int64_t>(sp.penalty_last_n, 4096);
        const int64_t have = (int64_t) seen_.size();
        const int64_t take = std::min<int64_t>(want, have);
        std::vector<int32_t> row((size_t) want, -1);
        for (int64_t j = 0; j < take; ++j) row[(size_t) (want - take + j)] = seen_[(size_t) (have - take + j)];
        if (hipMemcpyAsync(d_hist_, row.data(), (size_t) want * 4, hipMemcpyHostToDevice,
                            (hipStream_t) engine_->stream()) != hipSuccess) {
            err = "mistral5: history upload";
            return false;
        }
        history = d_hist_;
        history_len = (int) want;
    }
    kernels::sample_tokens(engine_->logits_dev(), 1, (int) nv, history, history_len, sp, d_picks_, engine_->stream());
    if (hipMemcpyAsync(&pick, d_picks_, 4, hipMemcpyDeviceToHost, (hipStream_t) engine_->stream()) != hipSuccess) {
        err = "mistral5: pick readback";
        return false;
    }
    if (hipStreamSynchronize((hipStream_t) engine_->stream()) != hipSuccess) {
        err = "mistral5: sampler sync";
        return false;
    }
    if (pick < 0 || pick >= nv) {
        char msg[200];
        std::snprintf(msg, sizeof msg, "mistral5: sampler returned id %d (bits 0x%08x) at position %lld, temp %g top_k %d",
                      (int) pick, (unsigned) pick, (long long) pos_, (double) sp.temperature, sp.top_k);
        err = msg;
        return false;
    }
    return true;
}

model::Result Mistral5Session::rewind_for(int64_t pos) {
    if (pos == pos_) return {model::Status::Ok, {}};
    if (pos > pos_)
        return fail("mistral5: a chunk at position " + std::to_string(pos) + " (the state is at " +
                    std::to_string(pos_) + ")");
    if (pos != 0)
        return fail("mistral5: a rewind to position " + std::to_string(pos) + " (the state is at " +
                    std::to_string(pos_) + "): only a new conversation (0) or a checkpoint is restored");
    // a new conversation: the state at 0 is the zeroed state (the serve restores an earlier point through
    // running_restored with a checkpoint's bytes)
    std::string err;
    if (!engine_->session_zero(state_, err)) return fail("mistral5: " + err);
    pos_ = 0;
    seen_.clear();
    return {model::Status::Ok, {}};
}

model::Result Mistral5Session::encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows,
                                                                int& n_rows, model::ImageGrid& grid) {
    if (image_encoder_ == nullptr || !image_encoder_->staged())
        return fail("mistral5: the Pixtral image encoder is not loaded");
    if (img_break_ < 0 || img_end_ < 0 || img_token_ < 0)
        return fail("mistral5: the pack tokenizer has no [IMG], [IMG_BREAK] or [IMG_END] token");
    std::string err;
    if (!engine_->encode_image(*image_encoder_, data, bytes, img_break_, img_end_, rows, n_rows, grid, err))
        return fail("mistral5: " + err);
    return {model::Status::Ok, {}};
}

model::Result Mistral5Session::prefill_embeddings(const float* rows, int n_rows, int64_t pos,
                                                    model::ImageGrid grid) {
    return prefill_embeddings_progress(rows, n_rows, pos, grid, {});
}

model::Result Mistral5Session::prefill_embeddings_progress(const float* rows, int n_rows, int64_t pos,
                                                             model::ImageGrid grid,
                                                             const std::function<void(int)>& live) {
    if (rows == nullptr || n_rows <= 0 || grid.nx <= 0 || grid.ny <= 0 ||
        n_rows != grid.ny * (grid.nx + 1))
        return fail("mistral5: invalid Pixtral image embedding grid");
    if (img_token_ < 0 || img_break_ < 0 || img_end_ < 0)
        return fail("mistral5: the image token ids are unavailable");
    if (model::Result rw = rewind_for(pos); !rw.ok()) return rw;
    std::string err;
    int done = 0;
    while (done < n_rows) {
        const int64_t take = std::min<int64_t>(g_prefill_chunk, n_rows - done);
        const int base = done;
        const auto report = [&live, base](int k) {
            if (live) live(base + k);
        };
        if (!engine_->prefill_embeddings(state_, rows + (size_t) done * (size_t) engine_->geometry().n_embd,
                                         take, pos_ + done, err, {}, report))
            return fail("mistral5: " + err);
        done += (int) take;
    }
    for (int y = 0; y < grid.ny; ++y) {
        for (int x = 0; x < grid.nx; ++x) seen_.push_back(img_token_);
        seen_.push_back(y + 1 == grid.ny ? img_end_ : img_break_);
    }
    pos_ += n_rows;
    return {model::Status::Ok, {}};
}

model::Result Mistral5Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Ok, {}};
    if (model::Result rw = rewind_for(r.pos); !rw.ok()) return rw;
    std::string err;
    for (int i = 0; i < r.n_tokens; ++i) {
        const bool last = i + 1 == r.n_tokens;
        if (!engine_->token(state_, r.tokens[i], pos_ + i, last, err)) return fail("mistral5: " + err);
    }
    pos_ += r.n_tokens;
    seen_.insert(seen_.end(), r.tokens, r.tokens + r.n_tokens);
    const int64_t nv = engine_->n_vocab();
    if (r.logits) {
        if (!engine_->copy_logits(r.logits, nv, err)) return fail("mistral5: " + err);
    }
    if (r.next_token || r.row_tokens) {
        kernels::SamplerParams sp{};
        if (r.sampling) sp = *r.sampling;
        sp.greedy = sp.greedy || !r.sampling || sp.temperature <= 0.f;
        last_sampling_ = sp;
        int32_t pick = 0;
        if (!sample_(pick, sp, err)) return fail(err);
        if (r.next_token) *r.next_token = pick;
        if (r.row_tokens) r.row_tokens[r.n_tokens - 1] = pick;
    }
    return {model::Status::Ok, {}};
}

model::Result Mistral5Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Ok, {}};
    if (model::Result rw = rewind_for(r.pos); !rw.ok()) return rw;
    std::string err;
    int done = 0;
    while (done < r.n_tokens) {
        const int64_t take = std::min<int64_t>(g_prefill_chunk, r.n_tokens - done);
        if (r.stop && r.stop()) return {model::Status::Ok, {}};
        const int base = done;
        const auto report = [&r, base](int k) {
            if (r.live) r.live(base + k);
        };
        if (!engine_->prefill_tokens(state_, r.tokens + done, take, pos_ + done, err, r.stop, report))
            return fail("mistral5: " + err);
        if (r.stop && r.stop()) return {model::Status::Ok, {}};
        done += (int) take;
        if (r.progress) r.progress(done);
    }
    pos_ += r.n_tokens;
    seen_.insert(seen_.end(), r.tokens, r.tokens + r.n_tokens);
    return {model::Status::Ok, {}};
}

model::Result Mistral5Session::set_logit_bias(const float* bias) {
    bias_on_ = bias != nullptr;
    if (!bias_on_) return {model::Status::Ok, {}};
    if (!d_bias_) return fail("mistral5: no bias buffer");
    const int64_t nv = engine_->n_vocab();
    if (hipMemcpyAsync(d_bias_, bias, (size_t) nv * 4, hipMemcpyHostToDevice, (hipStream_t) engine_->stream()) !=
        hipSuccess)
        return fail("mistral5: bias upload");
    if (hipStreamSynchronize((hipStream_t) engine_->stream()) != hipSuccess)
        return fail("mistral5: bias sync");
    return {model::Status::Ok, {}};
}

model::Result Mistral5Session::resample_row(int row, const float* bias, int32_t& token) {
    if (row != 0) return fail("mistral5: resample_row out of range");
    const int64_t nv = engine_->n_vocab();
    kernels::SamplerParams sp = last_sampling_;
    sp.greedy = sp.greedy || sp.temperature <= 0.f;
    if (bias) {
        if (!d_mask_) return fail("mistral5: no mask buffer");
        if (hipMemcpyAsync(d_mask_, bias, (size_t) nv * 4, hipMemcpyHostToDevice, (hipStream_t) engine_->stream()) !=
            hipSuccess)
            return fail("mistral5: mask upload");
        if (hipStreamSynchronize((hipStream_t) engine_->stream()) != hipSuccess)
            return fail("mistral5: mask sync");
    }
    // with a mask the sampler must use it; without, the session's own bias
    const bool keep_bias = bias_on_;
    float* const save_bias = d_bias_;
    if (bias) {
        d_bias_ = d_mask_;
        bias_on_ = true;
    }
    std::string err;
    const bool ok = sample_(token, sp, err);
    if (bias) {
        d_bias_ = save_bias;
        bias_on_ = keep_bias;
    }
    return ok ? model::Result{model::Status::Ok, {}} : fail(err);
}

model::Result Mistral5Session::copy_logits(int row, float* out) {
    if (row != 0) return fail("mistral5: copy_logits out of range (only the window's last row is scored)");
    std::string err;
    if (!engine_->copy_logits(out, engine_->n_vocab(), err)) return fail("mistral5: " + err);
    return {model::Status::Ok, {}};
}

model::Result Mistral5Session::row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) {
    if (row0 != 0 || n != 1 || !d_lp_out_ || !d_lp_scratch_) return fail("mistral5: row_logprobs out of range");
    const int64_t nv = engine_->n_vocab();
    hipStream_t st = (hipStream_t) engine_->stream();
    // the host picks go through the history buffer (4 KB is enough for any top list)
    if (hipMemcpyAsync(d_hist_, picks, (size_t) n * 4, hipMemcpyHostToDevice, st) != hipSuccess)
        return fail("mistral5: logprobs picks");
    kernels::row_logprobs(engine_->logits_dev(), n, (int) nv, d_hist_, top, d_lp_out_, d_lp_scratch_, st);
    if (hipMemcpyAsync(out, d_lp_out_, (size_t) n * kernels::kLogprobStride * 4, hipMemcpyDeviceToHost, st) !=
        hipSuccess)
        return fail("mistral5: logprobs readback");
    if (hipStreamSynchronize(st) != hipSuccess) return fail("mistral5: logprobs sync");
    return {model::Status::Ok, {}};
}

model::Result Mistral5Session::set_history(const int32_t* tokens, int64_t n) {
    if (tokens && n > 0) seen_.assign(tokens, tokens + n);
    else seen_.clear();
    return {model::Status::Ok, {}};
}

Mistral5Session::ExpertCounts Mistral5Session::expert_counts() const {
    ExpertCounts c;
    c.hits = engine_->expert_hits();
    c.lookups = engine_->expert_lookups();
    c.offloaded = engine_->expert_offloaded();
    c.files = engine_->expert_file_reads();
    return c;
}

bool Mistral5Session::expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) {
    return engine_->expert_map(total, homes, routed);
}

std::vector<Mistral5Session::CardExperts> Mistral5Session::experts_by_card() const {
    std::vector<CardExperts> out;
    for (const auto& source : engine_->expert_cards())
        out.push_back({source.device, source.slots, source.bytes});
    return out;
}

std::string Mistral5Session::info_words() const {
    // the engine's INFO facts: the VRAM slots of the expert cache, the experts held in RAM, the KV form
    char buf[200];
    const long long slots = (long long) engine_->cache_slots();
    std::snprintf(buf, sizeof buf, "expert_slots=%lld expert_slots_primary=%lld ram_experts_mib=%lld kv=f32",
                  slots, slots, (long long) (engine_->expert_ram_bytes() >> 20));
    return std::string(buf) + " " + program::spill_words(engine_->expert_spill());   // the UI's SSD tier
}

size_t Mistral5Session::running_bytes() const { return engine_->fixed_bytes(); }

model::Result Mistral5Session::running_state(int64_t /*pos*/, bool /*save*/, core::RunningState& rs) {
    rs.stream = engine_->stream();
    rs.head.clear();
    rs.regions.clear();
    rs.regions.push_back({(void*) state_.streams, engine_->fixed_bytes()});
    return {model::Status::Ok, {}};
}

model::Result Mistral5Session::running_restored(int64_t pos, const uint8_t* /*head*/) {
    // the checkpoint's bytes are back in the regions (the streams, the convolution histories, the DeltaProduct states),
    // its attention cells came from restore_cells: the conversation stands at `pos`
    pos_ = pos;
    return {model::Status::Ok, {}};
}

size_t Mistral5Session::cells_bytes(int64_t positions) const {
    return (size_t) std::max<int64_t>(positions, 0) * engine_->kv_row_bytes();
}

model::Result Mistral5Session::save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > state_.max_ctx) return fail("mistral5: positions past context");
    hipStream_t st = (hipStream_t) engine_->stream();
    if (hipStreamSynchronize(st) != hipSuccess) return fail("mistral5: save_cells sync");
    kv.clear();
    if (positions == 0) return {model::Status::Ok, {}};
    const Geometry& g = engine_->geometry();
    const int64_t hd = g.head_dim, id = g.idx_dim, mc = state_.max_ctx;
    const size_t k_bytes = (size_t) positions * (size_t) hd * sizeof(float);
    const size_t idx_bytes = (size_t) positions * (size_t) id * sizeof(float);
    kv.reserve((size_t) engine_->n_attn());
    const auto down = [](const uint8_t* dev, core::ConversationBuffer& to, size_t bytes) {
        return to.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
            return hipMemcpy(p, dev + at, n, hipMemcpyDeviceToHost) == hipSuccess;
        });
    };
    for (int64_t i = 0; i < engine_->n_attn(); ++i) {
        core::ConversationKv e;
        e.format = 0;   // f32 rows
        e.cells = positions;
        e.heads = 1;
        e.head_dim = hd;
        e.idx_dim = id;
        e.page_size = 1;
        e.k.resize_for_overwrite(k_bytes);
        e.v.resize_for_overwrite(k_bytes);
        // F32 attention has no quantization scales. Keep its third per-position plane here so the
        // generic conversation store treats the indexer rows as cell data, not pooled rows.
        e.k_scale.resize_for_overwrite(idx_bytes);
        const uint8_t* kc = (const uint8_t*) (state_.kcache + (size_t) i * (size_t) mc * (size_t) hd);
        const uint8_t* vc = (const uint8_t*) (state_.vcache + (size_t) i * (size_t) mc * (size_t) hd);
        const uint8_t* ik = (const uint8_t*) (state_.idxk + (size_t) i * (size_t) mc * (size_t) id);
        if (!down(kc, e.k, k_bytes) || !down(vc, e.v, k_bytes) || !down(ik, e.k_scale, idx_bytes))
            return fail("mistral5: save_cells copy");
        kv.push_back(std::move(e));
    }
    return {model::Status::Ok, {}};
}

model::Result Mistral5Session::restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) {
    if (positions < 0 || positions > state_.max_ctx) return fail("mistral5: positions past context");
    if (positions == 0) return {model::Status::Ok, {}};
    if ((int64_t) kv.size() != engine_->n_attn()) return fail("mistral5: restore_cells: the cell count differs");
    const Geometry& g = engine_->geometry();
    const int64_t hd = g.head_dim, id = g.idx_dim, mc = state_.max_ctx;
    const auto up = [](const core::ConversationBuffer& from, uint8_t* dev, size_t bytes) {
        core::ConversationBuffer& f = const_cast<core::ConversationBuffer&>(from);
        return f.visit(0, bytes, [&](uint8_t* p, size_t n, size_t at) {
            return hipMemcpy(dev + at, p, n, hipMemcpyHostToDevice) == hipSuccess;
        });
    };
    const size_t k_bytes = (size_t) positions * (size_t) hd * sizeof(float);
    const size_t idx_bytes = (size_t) positions * (size_t) id * sizeof(float);
    // Validate every layer before issuing any copy: a malformed V or indexer section must never overwrite
    // the next region of the session allocation.
    for (int64_t i = 0; i < engine_->n_attn(); ++i) {
        const core::ConversationKv& e = kv[(size_t) i];
        if (e.format != 0 || e.cells != positions || e.heads != 1 || e.head_dim != hd || e.idx_dim != id ||
            e.page_size != 1 || e.ring || e.k.size() != k_bytes || e.v.size() != k_bytes ||
            e.k_scale.size() != idx_bytes || e.v_scale.size() != 0 || e.pooled_rows != 0 || e.pooled.size() != 0)
            return fail("mistral5: restore_cells: a K/V/indexer section has an incompatible shape");
    }
    for (int64_t i = 0; i < engine_->n_attn(); ++i) {
        const core::ConversationKv& e = kv[(size_t) i];
        uint8_t* kc = (uint8_t*) (state_.kcache + (size_t) i * (size_t) mc * (size_t) hd);
        uint8_t* vc = (uint8_t*) (state_.vcache + (size_t) i * (size_t) mc * (size_t) hd);
        uint8_t* ik = (uint8_t*) (state_.idxk + (size_t) i * (size_t) mc * (size_t) id);
        if (!up(e.k, kc, k_bytes) || !up(e.v, vc, k_bytes) || !up(e.k_scale, ik, idx_bytes))
            return fail("mistral5: restore_cells copy");
    }
    hipStream_t st = (hipStream_t) engine_->stream();
    if (hipStreamSynchronize(st) != hipSuccess) return fail("mistral5: restore_cells sync");
    return {model::Status::Ok, {}};
}

Mistral5Model::~Mistral5Model() = default;

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (req.draft || req.spec >= 2)
        return fail("mistral5: speculative decoding is unavailable; the separate MTP GGUF drafter is not loaded");
    std::string err;
    if (req.paths.empty()) return fail("mistral5: no model path");
    pack_ = std::make_unique<Pack>();
    if (!pack_->open(req.paths[0], err)) return fail(err);
    const Geometry& g = pack_->g;
    image_encoder_.reset();
    if (req.vision) {
        basalt::log::info("basalt mistral5", "vision: loading Pixtral vision tower from vision/mmproj");
        core::ModelSources sources;
        core::model_sources(pack_->file, sources);
        if (sources.vision.empty())
            return fail("mistral5: --vision requires a Pixtral projector in vision/mmproj; convert the pack with --mmproj");
        if (g.img_token < 0 || g.img_break < 0 || g.img_end < 0)
            return fail("mistral5: the GGUF tokenizer is missing [IMG], [IMG_BREAK] or [IMG_END]");
        vision::Mmproj mmproj;
        if (!mmproj.open(sources.vision, err, "pixtral")) return fail("mistral5: " + err);
        image_encoder_ = std::make_unique<ImageEncoder>();
        if (!image_encoder_->stage(mmproj, g, err)) {
            image_encoder_.reset();
            return fail("mistral5: " + err);
        }
        basalt::log::info("basalt mistral5",
                          "vision: Pixtral tower ready; %.1f MiB pinned host weights, %.1f MiB maximum GPU workspace",
                          (double) image_encoder_->weights_bytes() / 1048576.0,
                          (double) image_encoder_->region_bytes() / 1048576.0);
    }
    reader_ = std::make_unique<TensorReader>();
    if (!reader_->open(*pack_, err)) return fail("mistral5: " + err);
    engine_ = std::make_unique<Engine>();
    if (!engine_->open(*pack_, *reader_, reads, err)) return fail("mistral5: " + err);
    basalt::log::info("basalt mistral5", "plan: %zu items, %llu bytes counted", reads.items().size(),
                      (unsigned long long) reads.counted());

    int n_gdp = 0, n_attn = 0, n_moe = 0, n_dense = 0, n_none = 0;
    for (const Block& b : pack_->blocks) {
        (b.mixer == Mixer::Gdp ? n_gdp : n_attn)++;
        if (b.ffn == Ffn::Moe) ++n_moe;
        else if (b.ffn == Ffn::Dense) ++n_dense;
        else ++n_none;
    }
    int64_t max_ctx = req.max_context > 0 ? req.max_context : 32768;
    if (g.context_length > 0 && max_ctx > g.context_length) max_ctx = g.context_length;
    if (max_ctx > (1 << 20)) max_ctx = 1 << 20;
    basalt::log::info("basalt mistral5",
                      "%lld blocks: %d DeltaProduct, %d sparse attention (indexer %lldx%lld top %lld); "
                      "%d MoE (%lld experts, top %lld, latent %lld, ff %lld, shared %lld), %d dense MLP, %d without; "
                      "%lld wide, %lld streams, vocabulary %lld, context %lld; session state %.0f MiB at %lld",
                      (long long) g.n_block, n_gdp, n_attn, (long long) g.idx_head, (long long) g.idx_dim,
                      (long long) g.idx_topk, n_moe, (long long) g.n_expert, (long long) g.n_expert_used,
                      (long long) g.latent, (long long) g.n_ff_exp, (long long) g.n_expert_shared, n_dense, n_none,
                      (long long) g.n_embd, (long long) g.n_stream, (long long) g.n_vocab, (long long) g.context_length,
                      (double) engine_->session_bytes(max_ctx) / 1048576.0, (long long) max_ctx);

    desc_.arch = "mistral5";
    desc_.n_layers = g.n_block;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_expert_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_expert_shared;
    desc_.context_length = g.context_length;

    const int want = std::max(req.sessions, 1);
    for (int i = 0; i < want; ++i) {
        SessionState s;
        if (!engine_->session_new(s, max_ctx, err)) return fail("mistral5: " + err);
        sessions.push_back(std::make_unique<Mistral5Session>(engine_.get(), s, image_encoder_.get(),
                                                               (int32_t) g.img_token, (int32_t) g.img_break,
                                                               (int32_t) g.img_end));
    }
    const uint64_t vision_host = image_encoder_ ? image_encoder_->weights_bytes() : 0;
    if (!engine_->prepare_experts(req, reads, vision_host, err))
        return fail("mistral5: " + err);
    basalt::log::info("basalt mistral5", "plan: %zu items, %llu bytes counted",
                      reads.items().size(), (unsigned long long) reads.counted());
    return {model::Status::Ok, {}};
}

model::Result Mistral5Model::attach(const model::LoadRequest& /*req*/,
                                    std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    if (sessions.empty()) return fail("mistral5: no session was planned");
    std::string err;
    if (!engine_->attach(err))
        return fail("mistral5: " + err);
    return {model::Status::Ok, {}};
}

}  // namespace basalt::models::mistral5
