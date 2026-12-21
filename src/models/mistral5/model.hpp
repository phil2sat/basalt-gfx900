// src/models/mistral5/model.hpp - the Mistral 5 model: its load plan and its sessions.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/model/adapter.hpp"
#include "models/mistral5/engine.hpp"

#include <memory>
#include <vector>

namespace basalt::models::mistral5 {

/// One conversation's state: the DeltaProduct mixers' recurrent state, the sparse attention's caches and its indexer.
class Mistral5Session final : public model::ModelSession {
public:
    Mistral5Session(Engine* engine, SessionState state);
    ~Mistral5Session() override;
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    int64_t position() const { return pos_; }

private:
    Engine* engine_ = nullptr;
    SessionState state_;
    int64_t pos_ = 0;
    std::vector<float> logits_;   ///< host copy of the last row's logits
};

/// The weights and the sessions the pack's metadata describes.
class Mistral5Model final : public model::LoadedModel {
public:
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
};

}  // namespace basalt::models::mistral5
