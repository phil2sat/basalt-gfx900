#pragma once

#include "basalt/core/model_file.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace basalt { class GgufFile; }
namespace basalt::core { class LoadPlan; }

namespace basalt::models::museglimmer::core {
struct ModelGeometry;   // the Muse geometry (decode/layout.hpp), not the shared basalt::core one
}

namespace basalt::models::museglimmer::core {

class NativeHead;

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
    float logit_scale = 0.0f;             ///< Shared target LM-head output scale.
    float final_logit_softcapping = 0.0f;  ///< Shared target LM-head final softcap.
    float rope_theta = 10000.0f;
    float rope_scale = 1.0f;
    bool attention_causal = false;  ///< DFlash2 applies non-causal attention across each diffusion block.
    bool selector_softcap_after_correction = false;
    std::vector<int64_t> target_layers;
};

// Proposal and head diagnostics for one DFlash selector row.
struct DFlashDraftRow {
    int32_t candidate = -1;
    int32_t drafted = -1;
    int32_t head_top_token = -1;
    float head_probability = 0.0f;
    float head_top_probability = 0.0f;
    float selector_probability = -1.0f;
    float selector_max_probability = 0.0f;
};

/// Per-sequence DFlash state. The target feature buffer is row-major [prompt row][tap][hidden], and each
/// assistant layer owns an independent fp16 sliding K/V ring [cell][kv head][head dim]. The model owns this
/// session for the current single-sequence DFlash mode; SessionState only borrows its pointer.
class DFlashSession {
public:
    DFlashSession() = default;
    ~DFlashSession();
    DFlashSession(const DFlashSession&) = delete;
    DFlashSession& operator=(const DFlashSession&) = delete;

    static bool plan_bytes(const DFlashGeometry& geometry, int64_t max_prompt_rows,
                           uint64_t& bytes, std::string& err);
    bool init(const DFlashGeometry& geometry, int64_t max_prompt_rows, int device, std::string& err);
    bool reset(void* stream, std::string& err);

    bool begin_prefill_chunk(int64_t rows, int64_t pos0, std::string& err);
    bool capture_target_layer(int64_t layer, const float* hidden_rows, void* stream, std::string& err);
    bool finish_prefill_chunk(std::string& err);
    /// Retain the accepted draft-token target taps from a verifier window. Source layout is [tap][verify row][hidden].
    bool ingest_verify_taps(const float* verify_taps, int verify_stride, int source_row, int rows,
                            int64_t pos0, void* stream, std::string& err);
    void mark_prefill_consumed() { features_ready_ = false; }
    float* encoder_hidden() { return encoder_hidden_; }
    void* quant_scratch() { return quant_scratch_; }
    float* key_scratch() { return key_scratch_; }
    float* value_scratch() { return value_scratch_; }
    int64_t cache_cells() const { return cache_cells_; }
    float* hidden() { return hidden_; }
    float* norm() { return norm_; }
    float* conv() { return conv_; }
    float* dynamic() { return dynamic_; }
    float* query() { return query_; }
    float* query_rotated() { return query_rotated_; }
    float* attention_output() { return attention_output_; }
    float* projection() { return projection_; }
    float* gate() { return gate_; }
    float* up() { return up_; }
    float* logits() { return logits_; }
    float* selector_gate() { return selector_gate_; }
    float* lattice() { return lattice_; }
    int32_t* positions() { return positions_; }
    int32_t* block_tokens() { return block_tokens_; }
    int32_t* draft_tokens() { return draft_tokens_; }
    int32_t* selector_q_ids() { return selector_q_ids_; }
    float* selector_q_p() { return selector_q_p_; }

    bool initialized() const { return arena_ != nullptr; }
    bool features_ready() const { return features_ready_; }
    int64_t feature_rows() const { return feature_rows_; }
    int64_t feature_pos() const { return feature_pos_; }
    int64_t max_prompt_rows() const { return max_prompt_rows_; }
    uint64_t bytes() const { return bytes_; }
    int device() const { return device_; }
    const float* target_features() const { return target_features_; }
    float* target_features() { return target_features_; }
    const uint16_t* key_cache(int layer) const { return layer >= 0 && layer < 5 ? key_cache_[layer] : nullptr; }
    const uint16_t* value_cache(int layer) const { return layer >= 0 && layer < 5 ? value_cache_[layer] : nullptr; }
    uint16_t* key_cache(int layer) { return layer >= 0 && layer < 5 ? key_cache_[layer] : nullptr; }
    uint16_t* value_cache(int layer) { return layer >= 0 && layer < 5 ? value_cache_[layer] : nullptr; }

private:
    DFlashGeometry geometry_;
    void* arena_ = nullptr;
    float* target_features_ = nullptr;
    float* encoder_hidden_ = nullptr;
    void* quant_scratch_ = nullptr;
    float* key_scratch_ = nullptr;
    float* value_scratch_ = nullptr;
    float* hidden_ = nullptr;
    float* norm_ = nullptr;
    float* conv_ = nullptr;
    float* dynamic_ = nullptr;
    float* query_ = nullptr;
    float* query_rotated_ = nullptr;
    float* attention_output_ = nullptr;
    float* projection_ = nullptr;
    float* gate_ = nullptr;
    float* up_ = nullptr;
    float* logits_ = nullptr;
    float* selector_gate_ = nullptr;
    float* lattice_ = nullptr;
    int32_t* positions_ = nullptr;
    int32_t* block_tokens_ = nullptr;
    int32_t* draft_tokens_ = nullptr;
    int32_t* selector_q_ids_ = nullptr;
    float* selector_q_p_ = nullptr;
    uint16_t* key_cache_[5] = {};
    uint16_t* value_cache_[5] = {};
    uint64_t bytes_ = 0;
    int64_t cache_cells_ = 0;
    int64_t max_prompt_rows_ = 0;
    int64_t feature_rows_ = 0;
    int64_t feature_pos_ = 0;
    uint32_t tap_mask_ = 0;
    int device_ = -1;
    bool chunk_active_ = false;
    bool features_ready_ = false;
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
    bool create_session(int64_t max_prompt_rows, std::string& err);
    bool encode_prefill_chunk(DFlashSession& session, void* stream, std::string& err);
    bool draft_block(DFlashSession& session, const NativeHead& head, int32_t anchor, int64_t pos0,
                     int max_draft_tokens, bool probabilistic, float temperature, float p_min, uint64_t seed,
                     std::vector<int32_t>& tokens, std::vector<DFlashDraftRow>* diagnostics,
                     double* block_ms, void* stream, std::string& err);
    DFlashSession* session() const { return session_.get(); }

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
    std::unique_ptr<DFlashSession> session_;
};

}  // namespace basalt::models::museglimmer::core
