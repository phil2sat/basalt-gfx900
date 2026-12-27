#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt { class GgufFile; }

namespace basalt::models::museglimmer::core {
struct ModelGeometry;   // the Muse geometry (decode/layout.hpp), not the shared basalt::core one
}

namespace basalt::models::museglimmer::core {

struct DFlashTensor {
    const void* data = nullptr;       ///< Device pointer in the loaded assistant slab.
    uint64_t bytes = 0;
    uint32_t type = 0;                ///< Original GGML tensor type from the assistant GGUF.
    std::vector<uint64_t> shape;      ///< GGUF dimensions, dim 0 varies fastest.
};

struct DFlashGeometry {
    int64_t layers = 0;
    int64_t hidden = 0;
    int64_t feed_forward = 0;
    int64_t query_heads = 0;
    int64_t kv_heads = 0;
    int64_t head_dim = 0;
    int64_t block_size = 0;
    int64_t conv_kernel = 0;
    int64_t conv_group = 0;
    int64_t selector_rank = 0;
    int64_t selector_top_k = 0;
    int64_t mask_token_id = -1;
    int64_t sliding_window = 2048;
    int64_t rope_dimension_count = 128;
    float embedding_scale = 1.0f;
    float attention_scale = 0.0f;       ///< 0: use 1/sqrt(head_dim).
    float attention_value_scale = 0.0f;
    float rms_epsilon = 1.0e-5f;
    float logit_scale = 0.0f;
    float final_logit_softcapping = 0.0f;
    float rope_theta = 10000.0f;
    float rope_scale = 1.0f;
    bool attention_causal = false;  ///< DFlash2 applies non-causal attention across each diffusion block.
    bool selector_softcap_after_correction = false;
    std::vector<int64_t> target_layers;
};

/// Inspects and loads the DFlash GGUF embedded in a Muse Glimmer pack.
///
/// Inspection is metadata-only. Loading is a separate step that queues the original tensor payloads into a
/// contiguous device slab through the engine's startup LoadPlan. The GGUF remains mapped for the lifetime of this
/// object, while execution consumes the device tensor views returned by find().
class DFlashModel {
public:
    DFlashModel() = default;
    ~DFlashModel();
    DFlashModel(const DFlashModel&) = delete;
    DFlashModel& operator=(const DFlashModel&) = delete;

    bool inspect(const basalt::core::FileRange& section, const std::string& target_gguf_path,
                 const ModelGeometry& target, std::string& err);
    /// Allocate the assistant slab and append all tensor reads to the startup plan. The caller runs the plan once
    /// after every model arena has been prepared; the slab stays owned until this object is destroyed.
    bool load(basalt::core::LoadPlan& plan, std::string& err);
    bool loaded() const { return device_weights_ != nullptr; }
    const DFlashTensor* find(const std::string& name) const;

    bool present() const { return (bool) gguf_; }
    const DFlashGeometry& geometry() const { return geometry_; }
    uint64_t weight_bytes() const { return weight_bytes_; }
    uint64_t device_bytes() const { return device_bytes_; }
    size_t tensor_count() const { return tensor_count_; }
    const GgufFile* gguf() const { return gguf_.get(); }
    int device() const { return device_; }
    const basalt::core::FileRange& section() const { return section_; }

private:
    basalt::core::FileRange section_;
    std::unique_ptr<GgufFile> gguf_;
    DFlashGeometry geometry_;
    uint64_t weight_bytes_ = 0;
    uint64_t device_bytes_ = 0;
    size_t tensor_count_ = 0;
    void* device_weights_ = nullptr;
    int device_ = -1;
    std::map<std::string, DFlashTensor> tensors_;
};

}  // namespace basalt::models::museglimmer::core
