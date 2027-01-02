// src/models/mistral5/model.hpp - the Mistral 5 model: its load plan and its sessions.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/model/adapter.hpp"
#include "models/mistral5/engine.hpp"
#include "models/mistral5/vision.hpp"

#include <memory>
#include <vector>

namespace basalt::models::mistral5 {

/// One conversation's state: the DeltaProduct mixers' recurrent state, the sparse attention's caches and its indexer.
class Mistral5Session final : public model::ModelSession {
public:
    Mistral5Session(Engine* engine, SessionState state, ImageEncoder* image_encoder = nullptr,
                    int32_t img_token = -1, int32_t img_break = -1, int32_t img_end = -1);
    ~Mistral5Session() override;
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                               model::ImageGrid& grid) override;
    model::Result prefill_embeddings(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid) override;
    model::Result prefill_embeddings_progress(const float* rows, int n_rows, int64_t pos, model::ImageGrid grid,
                                              const std::function<void(int)>& live) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result set_logit_bias(const float* bias) override;
    model::Result resample_row(int row, const float* bias, int32_t& token) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    size_t running_bytes() const override;
    model::Result running_state(int64_t pos, bool save, core::RunningState& rs) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    size_t cells_bytes(int64_t positions) const override;
    model::Result save_cells(std::vector<core::ConversationKv>& kv, int64_t positions) override;
    model::Result restore_cells(const std::vector<core::ConversationKv>& kv, int64_t positions) override;
    ExpertCounts expert_counts() const override;
    bool expert_map(int64_t& total, std::vector<uint8_t>& homes, std::vector<uint32_t>& routed) override;
    std::vector<CardExperts> experts_by_card() const override;
    int64_t kv_bytes() const override { return engine_->kv_cache_bytes(); }
    std::string info_words() const override;
    int64_t position() const { return pos_; }

private:
    bool sample_(int32_t& pick, const kernels::SamplerParams& sp, std::string& err);
    /// Before a chunk at `pos`: the state must stand there (a new conversation's 0 is the zeroed state).
    model::Result rewind_for(int64_t pos);

    Engine* engine_ = nullptr;
    SessionState state_;
    ImageEncoder* image_encoder_ = nullptr;
    int32_t img_token_ = -1, img_break_ = -1, img_end_ = -1;
    int64_t pos_ = 0;
    std::vector<float> logits_;   ///< host copy of the last row's logits
    std::vector<int32_t> seen_;   ///< the tokens consumed so far (the penalty history)
    kernels::SamplerParams last_sampling_;
    float* d_bias_ = nullptr;     ///< the request's logit bias (device, n_vocab)
    float* d_mask_ = nullptr;     ///< resample_row's mask (device, n_vocab)
    int32_t* d_picks_ = nullptr;
    int32_t* d_hist_ = nullptr;   ///< the penalty history row
    float* d_lp_out_ = nullptr;
    float* d_lp_scratch_ = nullptr;
    bool bias_on_ = false;
};

/// The weights and the sessions the pack's metadata describes.
class Mistral5Model final : public model::LoadedModel {
public:
    ~Mistral5Model() override;
    const model::ModelDesc& desc() const override { return desc_; }
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;

private:
    model::ModelDesc desc_;
    std::unique_ptr<Pack> pack_;
    std::unique_ptr<TensorReader> reader_;
    std::unique_ptr<Engine> engine_;
    std::unique_ptr<ImageEncoder> image_encoder_;
};

}  // namespace basalt::models::mistral5
