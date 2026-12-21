// src/models/mistral5/model.cpp - the Mistral 5 load plan and sessions.
//
// Skeleton: the pack's routing of tensors (dense pool, gguf-served quantized projections, routed experts in the
// tier's blobs, the pixtral vision tower) is read and held here; the layer math and the expert compute follow in
// this directory's kernels (wide residual, DeltaProduct mixer, sparse attention with its indexer, latent MoE).
#include "models/mistral5/model.hpp"

#include "basalt/log.hpp"
#include "models/mistral5/pack.hpp"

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
    (void) reads;
    (void) sessions;
    Pack pack;
    std::string err;
    if (req.paths.empty() || !pack.open(req.paths[0], err))
        return {model::Status::Error, err.empty() ? std::string("no model path") : err};
    const Geometry& g = pack.g;
    int n_gdp = 0, n_attn = 0, n_moe = 0, n_dense = 0, n_none = 0;
    for (const Block& b : pack.blocks) {
        (b.mixer == Mixer::Gdp ? n_gdp : n_attn)++;
        if (b.ffn == Ffn::Moe) ++n_moe;
        else if (b.ffn == Ffn::Dense) ++n_dense;
        else ++n_none;
    }
    basalt::log::info("basalt mistral5",
                      "%lld blocks: %d DeltaProduct, %d sparse attention (indexer %lldx%lld top %lld); "
                      "%d MoE (%lld experts, top %lld, latent %lld, ff %lld, shared %lld), %d dense MLP, %d without; "
                      "%lld wide, %lld streams, vocabulary %lld, context %lld",
                      (long long) g.n_block, n_gdp, n_attn, (long long) g.idx_head, (long long) g.idx_dim,
                      (long long) g.idx_topk, n_moe, (long long) g.n_expert, (long long) g.n_expert_used,
                      (long long) g.latent, (long long) g.n_ff_exp, (long long) g.n_expert_shared, n_dense, n_none,
                      (long long) g.n_embd, (long long) g.n_stream, (long long) g.n_vocab, (long long) g.context_length);
    desc_.arch = "mistral5";
    desc_.n_layers = g.n_block;
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_expert_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = g.n_expert_shared;
    desc_.context_length = g.context_length;
    return {model::Status::NotImplemented, "mistral5: the weights and the layer math are not implemented yet"};
}

model::Result Mistral5Model::attach(const model::LoadRequest& req,
                                    std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) req;
    (void) sessions;
    return {model::Status::NotImplemented, "mistral5: attach is not implemented yet"};
}

}  // namespace basalt::models::mistral5
