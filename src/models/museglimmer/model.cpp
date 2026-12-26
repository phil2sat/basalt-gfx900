// src/models/museglimmer/model.cpp - loads a Muse Glimmer pack: every tensor to the main card, the context from the
// request (capped by what the metadata allows), then the sessions' caches and scratch from the memory that is left.
#include "models/museglimmer/model.hpp"
#include "models/museglimmer/meta.hpp"
#include "models/museglimmer/session.hpp"

#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>

namespace basalt::models::museglimmer {
namespace {

constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;

}  // namespace

Model::~Model() {
    for (void* p : dev_) (void) hipFree(p);
}

void* Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    if (hipMalloc(&p, bytes) != hipSuccess) {
        (void) hipGetLastError();
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

bool Model::place_quant(const TensorRef* t, int64_t rows, int64_t cols, core::LoadPlan& reads, int file, Mat& m,
                        std::string& err) {
    if (!t) {
        err = "a weight tensor is missing";
        return false;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + t->name;
        return false;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    m = {p, t->type, rows, cols};
    weight_bytes_ += t->bytes;
    return true;
}

const float* Model::place_f32(const TensorRef* t, uint64_t values, core::LoadPlan& reads, int file, std::string& err) {
    if (!t) {
        err = "a norm tensor is missing";
        return nullptr;
    }
    void* p = device_buf(t->bytes);
    if (!p) {
        err = "out of device memory loading " + t->name;
        return nullptr;
    }
    core::LoadItem it;
    it.file = file;
    it.off = t->offset;
    it.bytes = t->bytes;
    it.dev = p;
    it.device = device_;
    reads.add(it);
    weight_bytes_ += t->bytes;
    (void) values;
    return static_cast<const float*>(p);
}

uint64_t Model::session_bytes(int64_t context) {
    // the caches: a ring of the window on a sliding layer, the whole context on a global one (K and V, fp16)
    uint64_t kv = 0;
    for (int l = 0; l < kLayers; ++l)
        kv += (uint64_t) layer_cells(l, context) * kKvHeads * kHeadDim * 2 * 2;
    // scratch: the activations of one chunk (row-padded), the logits of one window, the product scratches
    const int64_t rows = kChunk + 128;
    const int64_t wide = std::max<int64_t>({kFf, kEmbd, kQDim});
    uint64_t act = (uint64_t) rows * (3 * kEmbd + 4 * kQDim + 3 * kFf + 2 * kKvDim) * 4;
    act += (uint64_t) kWindowRows * kVocab * 4;                                    // logits
    act += (uint64_t) 2 * rows * wide;                                             // q8_1 (8 rows) and the mmq rows
    act += (uint64_t) rows * wide;                                                 // mmq activation blocks
    act += 64ull * kMiB;                                                           // the small tables and alignment
    return kv + act;
}

model::Result Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                          std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "museglimmer: no model path"};
    std::string err;
    if (!open_pack(req.paths.front(), pack_, err)) return {model::Status::Error, "museglimmer: " + err};
    flags_ = req;
    if (const hipError_t status = hipGetDevice(&device_); status != hipSuccess)
        return {model::Status::Error, std::string("museglimmer: hipGetDevice: ") + hipGetErrorString(status)};
    desc_.arch = kArch;
    desc_.n_layers = kLayers;
    desc_.n_embd = kEmbd;
    desc_.n_vocab = kVocab;
    desc_.context_length = pack_.context_length;
    rms_eps_ = pack_.rms_eps;
    logit_scale_ = pack_.logit_scale;
    softcap_ = pack_.softcap;
    const int64_t longest = pack_.context_length > 0 ? pack_.context_length : kDefaultContext;
    ctx_ = req.max_context > 0 ? std::min(req.max_context, longest) : std::min(kDefaultContext, longest);
    if (ctx_ <= 0) return {model::Status::Error, "museglimmer: the context is zero"};
    const int fd = platform::open_fd_utf8(req.paths.front());
    if (fd < 0) return {model::Status::Error, "museglimmer: cannot open " + req.paths.front()};
    const int file = reads.file_fd(fd);

    layers_.assign((size_t) kLayers, LayerWeights{});
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "museglimmer: " + e}; };
    // the room the weights and the sessions need, against what the card has free before anything is placed
    uint64_t pack_bytes = 0;
    for (const auto& [name, t] : pack_.tensors) pack_bytes += t.bytes;
    const uint64_t per_session = session_bytes(ctx_);
    const int n_sessions = std::max(1, req.sessions);
    size_t free_b = 0, total_b = 0;
    if (core::gpu_mem_info(&free_b, &total_b) != hipSuccess) {
        (void) (void) hipGetLastError();
        return fail("hipMemGetInfo failed");
    }
    const uint64_t reserve = (uint64_t) std::max(0, req.vram_reserve_mib) * kMiB + 64 * kMiB;
    {
        const uint64_t need = pack_bytes + per_session * (uint64_t) n_sessions;
        if ((uint64_t) free_b < need + reserve) {
            char buf[360];
            std::snprintf(buf, sizeof buf,
                          "the pack's %.2f GiB of weights and %.2f GiB for %d session(s) at %lld positions need %.2f GiB, "
                          "the card has %.2f GiB free: use a smaller quant (Q3_K_M fits this card), a shorter context or "
                          "fewer sessions",
                          (double) pack_bytes / (1 << 30), (double) (per_session * (uint64_t) n_sessions) / (1 << 30),
                          n_sessions, (long long) ctx_, (double) need / (1 << 30), (double) free_b / (1 << 30));
            return fail(buf);
        }
    }
    if (!place_quant(pack_.find("token_embd.weight"), kVocab, kEmbd, reads, file, emb_, err)) return fail(err);
    if (!place_quant(pack_.find("output.weight"), kVocab, kEmbd, reads, file, head_, err)) return fail(err);
    if (!(output_norm_ = place_f32(pack_.find("output_norm.weight"), kEmbd, reads, file, err))) return fail(err);
    for (int l = 0; l < kLayers; ++l) {
        const std::string b = "blk." + std::to_string(l) + ".";
        LayerWeights& w = layers_[(size_t) l];
        if (!(w.attn_norm = place_f32(pack_.find(b + "attn_norm.weight"), kEmbd, reads, file, err)) ||
            !(w.post_attn_norm = place_f32(pack_.find(b + "post_attention_norm.weight"), kEmbd, reads, file, err)) ||
            !(w.ffn_norm = place_f32(pack_.find(b + "ffn_norm.weight"), kEmbd, reads, file, err)) ||
            !(w.post_ffn_norm = place_f32(pack_.find(b + "post_ffw_norm.weight"), kEmbd, reads, file, err)) ||
            !(w.q_norm = place_f32(pack_.find(b + "attn_q_norm.weight"), kHeadDim, reads, file, err)) ||
            !(w.k_norm = place_f32(pack_.find(b + "attn_k_norm.weight"), kHeadDim, reads, file, err)))
            return fail(err);
        if (!place_quant(pack_.find(b + "attn_q.weight"), kQDim, kEmbd, reads, file, w.q, err) ||
            !place_quant(pack_.find(b + "attn_k.weight"), kKvDim, kEmbd, reads, file, w.k, err) ||
            !place_quant(pack_.find(b + "attn_v.weight"), kKvDim, kEmbd, reads, file, w.v, err) ||
            !place_quant(pack_.find(b + "attn_output.weight"), kEmbd, kQDim, reads, file, w.o, err) ||
            !place_quant(pack_.find(b + "attn_gate.weight"), kQDim, kEmbd, reads, file, w.gate, err) ||
            !place_quant(pack_.find(b + "ffn_gate.weight"), kFf, kEmbd, reads, file, w.ffn_gate, err) ||
            !place_quant(pack_.find(b + "ffn_up.weight"), kFf, kEmbd, reads, file, w.ffn_up, err) ||
            !place_quant(pack_.find(b + "ffn_down.weight"), kEmbd, kFf, reads, file, w.ffn_down, err))
            return fail(err);
    }

    return {};
}

model::Result Model::attach(const model::LoadRequest& req,
                            std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    const int n = std::max(1, req.sessions);
    sessions.reserve((size_t) n);
    for (int i = 0; i < n; ++i) {
        std::string err;
        auto s = make_session(*this, err);
        if (!s) return {model::Status::Error, "museglimmer: " + err};
        sessions.push_back(std::move(s));
    }
    basalt::log::info("basalt museglimmer", "loaded %.2f GiB of weights, context %lld",
                      (double) weight_bytes_ / (1 << 30), (long long) ctx_);
    return {};
}

}  // namespace basalt::models::museglimmer
