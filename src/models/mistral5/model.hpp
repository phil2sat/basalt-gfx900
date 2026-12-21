// src/models/mistral5/model.hpp - the Mistral 5 model: its load plan and its sessions.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/model/adapter.hpp"

#include <memory>

namespace basalt::models::mistral5 {

/// One conversation's state: the DeltaProduct mixers' recurrent state, the sparse attention's caches and its indexer.
class Mistral5Session final : public model::ModelSession {
public:
    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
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
};

}  // namespace basalt::models::mistral5
