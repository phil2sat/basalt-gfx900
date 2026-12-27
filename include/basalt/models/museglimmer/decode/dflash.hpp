#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt { class GgufFile; }

namespace basalt::models::museglimmer::core {
struct ModelGeometry;   // the Muse geometry (decode/layout.hpp), not the shared basalt::core one
}

namespace basalt::models::museglimmer::core {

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
    std::vector<int64_t> target_layers;
};

/// Inspects the DFlash GGUF embedded in a Muse Glimmer pack.
///
/// This class deliberately does not allocate GPU weights. It owns the mapped GGUF range and validates the exact
/// assistant/target contract before the startup memory planner commits any VRAM. GPU placement and execution are
/// handled by the DFlash runtime, not by the legacy MTP loader.
class DFlashModel {
public:
    DFlashModel() = default;
    ~DFlashModel() = default;
    DFlashModel(const DFlashModel&) = delete;
    DFlashModel& operator=(const DFlashModel&) = delete;

    bool inspect(const basalt::core::FileRange& section, const std::string& target_gguf_path,
                 const ModelGeometry& target, std::string& err);

    bool present() const { return (bool) gguf_; }
    const DFlashGeometry& geometry() const { return geometry_; }
    uint64_t weight_bytes() const { return weight_bytes_; }
    uint64_t device_bytes() const { return device_bytes_; }
    size_t tensor_count() const { return tensor_count_; }
    const GgufFile* gguf() const { return gguf_.get(); }
    const basalt::core::FileRange& section() const { return section_; }

private:
    basalt::core::FileRange section_;
    std::unique_ptr<GgufFile> gguf_;
    DFlashGeometry geometry_;
    uint64_t weight_bytes_ = 0;
    uint64_t device_bytes_ = 0;
    size_t tensor_count_ = 0;
};

}  // namespace basalt::models::museglimmer::core
