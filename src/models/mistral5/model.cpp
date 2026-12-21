// src/models/mistral5/model.cpp - the Mistral 5 load plan and sessions.
//
// Skeleton: the pack's routing of tensors (dense pool, gguf-served quantized projections, routed experts in the
// tier's blobs, the pixtral vision tower) is read and held here; the layer math and the expert compute follow in
// this directory's kernels (wide residual, DeltaProduct mixer, sparse attention with its indexer, latent MoE).
#include "models/mistral5/model.hpp"

#include "basalt/log.hpp"

namespace basalt::models::mistral5 {

model::Result Mistral5Session::decode_window(const model::DecodeRequest& r) {
    (void) r;
    return {model::Status::NotImplemented, "mistral5: decode is not implemented yet"};
}

model::Result Mistral5Session::prefill_chunk(const model::PrefillRequest& r) {
    (void) r;
    return {model::Status::NotImplemented, "mistral5: prefill is not implemented yet"};
}

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) req;
    (void) reads;
    (void) sessions;
    return {model::Status::NotImplemented, "mistral5: the load plan is not implemented yet"};
}

model::Result Mistral5Model::attach(const model::LoadRequest& req,
                                    std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) req;
    (void) sessions;
    return {model::Status::NotImplemented, "mistral5: attach is not implemented yet"};
}

}  // namespace basalt::models::mistral5
