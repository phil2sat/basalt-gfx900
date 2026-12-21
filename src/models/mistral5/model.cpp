// src/models/mistral5/model.cpp - the Mistral 5 load plan and sessions.
#include "models/mistral5/model.hpp"

#include "basalt/log.hpp"
#include "models/mistral5/pack.hpp"

#include <algorithm>
#include <cmath>

namespace basalt::models::mistral5 {
namespace {

int32_t argmax(const float* v, int64_t n) {
    int32_t best = 0;
    float bv = -INFINITY;
    for (int64_t i = 0; i < n; ++i)
        if (v[i] > bv) {
            bv = v[i];
            best = (int32_t) i;
        }
    return best;
}

model::Result fail(const std::string& msg) { return {model::Status::Error, msg}; }

}  // namespace

Mistral5Session::Mistral5Session(Engine* engine, SessionState state) : engine_(engine), state_(state) {}

Mistral5Session::~Mistral5Session() {
    if (engine_ && state_.streams) engine_->session_free(state_);
}

model::Result Mistral5Session::decode_window(const model::DecodeRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Ok, {}};
    if (r.pos != pos_)
        return fail("mistral5: a decode window at position " + std::to_string(r.pos) + " (the state is at " +
                    std::to_string(pos_) + "); rewinds are not implemented yet");
    std::string err;
    for (int i = 0; i < r.n_tokens; ++i) {
        const bool last = i + 1 == r.n_tokens;
        if (!engine_->token(state_, r.tokens[i], pos_ + i, last, err)) return fail("mistral5: " + err);
    }
    pos_ += r.n_tokens;
    const int64_t nv = engine_->n_vocab();
    if (r.logits) {
        if (!engine_->copy_logits(r.logits, nv, err)) return fail("mistral5: " + err);
    }
    if (r.next_token || r.row_tokens) {
        const float* lg = r.logits;
        if (!lg) {
            logits_.resize((size_t) nv);
            if (!engine_->copy_logits(logits_.data(), nv, err)) return fail("mistral5: " + err);
            lg = logits_.data();
        }
        const int32_t pick = argmax(lg, nv);
        if (r.next_token) *r.next_token = pick;
        if (r.row_tokens) r.row_tokens[r.n_tokens - 1] = pick;
    }
    return {model::Status::Ok, {}};
}

model::Result Mistral5Session::prefill_chunk(const model::PrefillRequest& r) {
    if (r.n_tokens <= 0) return {model::Status::Ok, {}};
    if (r.pos != pos_)
        return fail("mistral5: a prompt chunk at position " + std::to_string(r.pos) + " (the state is at " +
                    std::to_string(pos_) + ")");
    std::string err;
    for (int i = 0; i < r.n_tokens; ++i) {
        if (!engine_->token(state_, r.tokens[i], pos_ + i, false, err)) return fail("mistral5: " + err);
        if (r.progress) r.progress(i + 1);
    }
    pos_ += r.n_tokens;
    return {model::Status::Ok, {}};
}

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) reads;
    std::string err;
    if (req.paths.empty()) return fail("mistral5: no model path");
    pack_ = std::make_unique<Pack>();
    if (!pack_->open(req.paths[0], err)) return fail(err);
    const Geometry& g = pack_->g;
    reader_ = std::make_unique<TensorReader>();
    if (!reader_->open(*pack_, err)) return fail("mistral5: " + err);
    engine_ = std::make_unique<Engine>();
    if (!engine_->open(*pack_, *reader_, err)) return fail("mistral5: " + err);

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
        sessions.push_back(std::make_unique<Mistral5Session>(engine_.get(), s));
    }
    return {model::Status::Ok, {}};
}

model::Result Mistral5Model::attach(const model::LoadRequest& req,
                                    std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    (void) req;
    if (sessions.empty()) return fail("mistral5: no session was planned");
    return {model::Status::Ok, {}};
}

}  // namespace basalt::models::mistral5
