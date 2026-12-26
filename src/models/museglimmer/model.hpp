// src/models/museglimmer/model.hpp - a loaded Muse Glimmer pack: every tensor of the pack on the main card (the GGUF
// quantized blocks as they are, the F32 norms), its geometry, and the context the sessions size their caches for.
//
// Dense: there is no expert tier.  A pack whose tensors do not fit the card beside the sessions' caches is refused at
// the start with the figure that is short.
#pragma once

#include "basalt/core/loader.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/models/museglimmer/shape.hpp"
#include "models/museglimmer/pack.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

constexpr int64_t kDefaultContext = 32768;

/// One quantized matrix as the products read it: `rows` outputs of `cols` inputs in `type`'s GGUF blocks on the card.
struct Mat {
    const void* w = nullptr;
    int type = 0;
    int64_t rows = 0, cols = 0;
};

struct LayerWeights {
    const float *attn_norm = nullptr, *post_attn_norm = nullptr, *ffn_norm = nullptr, *post_ffn_norm = nullptr;
    const float *q_norm = nullptr, *k_norm = nullptr;
    Mat q, k, v, o, gate, ffn_gate, ffn_up, ffn_down;
};

class Model final : public model::LoadedModel {
public:
    Model() = default;
    ~Model() override;
    model::Result plan(const model::LoadRequest& req, core::LoadPlan& reads,
                       std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    model::Result attach(const model::LoadRequest& req,
                         std::vector<std::unique_ptr<model::ModelSession>>& sessions) override;
    const model::ModelDesc& desc() const override { return desc_; }
    int64_t context() const override { return ctx_; }

    const Pack& pack() const { return pack_; }
    const std::vector<LayerWeights>& layers() const { return layers_; }
    const Mat& embedding() const { return emb_; }
    const Mat& head() const { return head_; }
    const float* output_norm() const { return output_norm_; }
    float rms_eps() const { return rms_eps_; }
    float logit_scale() const { return logit_scale_; }
    float softcap() const { return softcap_; }
    int device() const { return device_; }
    uint64_t weight_bytes() const { return weight_bytes_; }
    const model::LoadRequest& flags() const { return flags_; }

    /// Device bytes one session takes at `context`: its caches and its scratch.
    static uint64_t session_bytes(int64_t context);

private:
    void* device_buf(uint64_t bytes);
    bool place_quant(const TensorRef* t, int64_t rows, int64_t cols, core::LoadPlan& reads, int file, Mat& m,
                     std::string& err);
    const float* place_f32(const TensorRef* t, uint64_t values, core::LoadPlan& reads, int file, std::string& err);

    Pack pack_;
    model::ModelDesc desc_;
    model::LoadRequest flags_;
    std::vector<LayerWeights> layers_;
    Mat emb_, head_;
    const float* output_norm_ = nullptr;
    float rms_eps_ = kRmsEps, logit_scale_ = kLogitScale, softcap_ = kSoftcap;
    std::vector<void*> dev_;
    uint64_t weight_bytes_ = 0;
    int device_ = 0;
    int64_t ctx_ = kDefaultContext;
};

/// A session over `model`; null with `err` set.
std::unique_ptr<model::ModelSession> make_session(Model& model, std::string& err);

}  // namespace basalt::models::museglimmer
