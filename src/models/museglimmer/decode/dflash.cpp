#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/models/museglimmer/decode/dflash.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "../meta.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace basalt::models::museglimmer::core {
namespace {

bool integer_type(MetaType type) {
    switch (type) {
        case MetaType::U8:
        case MetaType::I8:
        case MetaType::U16:
        case MetaType::I16:
        case MetaType::U32:
        case MetaType::I32:
        case MetaType::U64:
        case MetaType::I64:
            return true;
        default:
            return false;
    }
}

bool integer(const GgufFile& file, const std::string& key, int64_t& out, std::string& err) {
    const MetaValue* value = file.get(key);
    if (value == nullptr || !integer_type(value->type)) {
        err = "DFlash GGUF: missing or non-integer metadata " + key;
        return false;
    }
    const bool is_signed = value->type == MetaType::I8 || value->type == MetaType::I16 ||
                           value->type == MetaType::I32 || value->type == MetaType::I64;
    if (is_signed) {
        out = (int64_t) value->u;
    } else {
        if (value->u > (uint64_t) (std::numeric_limits<int64_t>::max)()) {
            err = "DFlash GGUF: metadata value is out of range: " + key;
            return false;
        }
        out = (int64_t) value->u;
    }
    return true;
}

bool array_integer(const MetaValue& value) {
    return value.type == MetaType::ARRAY && integer_type(value.elem);
}
bool real_type(MetaType type) {
    return type == MetaType::F32 || type == MetaType::F64;
}

bool optional_real(const GgufFile& file, const std::string& key, float fallback, float& out,
                   std::string& err, bool positive = false) {
    const MetaValue* value = file.get(key);
    if (value == nullptr) {
        out = fallback;
        return true;
    }
    if (!real_type(value->type)) {
        err = "DFlash GGUF: metadata " + key + " must be a floating-point value";
        return false;
    }
    const double number = value->f;
    if (!std::isfinite(number) || std::abs(number) > (double) std::numeric_limits<float>::max() ||
        (positive && number <= 0.0)) {
        err = "DFlash GGUF: metadata " + key + " is outside its valid range";
        return false;
    }
    out = (float) number;
    return true;
}

bool optional_integer(const GgufFile& file, const std::string& key, int64_t fallback,
                      int64_t& out, std::string& err) {
    const MetaValue* value = file.get(key);
    if (value == nullptr) {
        out = fallback;
        return true;
    }
    if (!integer_type(value->type)) {
        err = "DFlash GGUF: metadata " + key + " must be an integer";
        return false;
    }
    const bool is_signed = value->type == MetaType::I8 || value->type == MetaType::I16 ||
                           value->type == MetaType::I32 || value->type == MetaType::I64;
    if (is_signed) {
        out = (int64_t) value->u;
    } else {
        if (value->u > (uint64_t) (std::numeric_limits<int64_t>::max)()) {
            err = "DFlash GGUF: metadata " + key + " is out of range";
            return false;
        }
        out = (int64_t) value->u;
    }
    return true;
}

bool optional_bool(const GgufFile& file, const std::string& key, bool fallback,
                   bool& out, std::string& err) {
    const MetaValue* value = file.get(key);
    if (value == nullptr) {
        out = fallback;
        return true;
    }
    if (value->type != MetaType::BOOL) {
        err = "DFlash GGUF: metadata " + key + " must be a boolean";
        return false;
    }
    out = value->u != 0;
    return true;
}



bool same_vocab(const GgufFile& target, const GgufFile& draft, uint64_t& vocab, std::string& err) {
    const MetaValue* a = target.get("tokenizer.ggml.tokens");
    const MetaValue* b = draft.get("tokenizer.ggml.tokens");
    if (a == nullptr || b == nullptr || a->type != MetaType::ARRAY || b->type != MetaType::ARRAY ||
        a->count == 0 || a->count != b->count) {
        err = "DFlash GGUF: target and assistant tokenizer vocabularies have different or missing sizes";
        return false;
    }
    if (a->elem != MetaType::STRING || b->elem != MetaType::STRING ||
        a->items.size() != a->count || b->items.size() != b->count) {
        err = "DFlash GGUF: full target and assistant tokenizer vocabularies are not available for comparison";
        return false;
    }
    for (uint64_t i = 0; i < a->count; ++i) {
        const MetaValue& target_token = a->items[(size_t) i];
        const MetaValue& draft_token = b->items[(size_t) i];
        if (target_token.type != MetaType::STRING || draft_token.type != MetaType::STRING ||
            target_token.s != draft_token.s) {
            err = "DFlash GGUF: assistant tokenizer differs from the target at token " + std::to_string(i);
            return false;
        }
    }
    vocab = a->count;
    return true;
}

bool tensor_shape(const GgufFile& file, const std::string& name,
                  std::initializer_list<uint64_t> shape, bool bf16, std::string& err) {
    const TensorInfo* tensor = file.find(name);
    if (tensor == nullptr) {
        err = "DFlash GGUF: missing tensor " + name;
        return false;
    }
    if (tensor->shape.size() != shape.size() || !std::equal(tensor->shape.begin(), tensor->shape.end(), shape.begin())) {
        err = "DFlash GGUF: tensor shape mismatch for " + name;
        return false;
    }
    if (bf16 && tensor->type != 30) {
        err = "DFlash GGUF: tensor " + name + " must be BF16 (GGML type 30)";
        return false;
    }
    return true;
}

}  // namespace


DFlashModel::~DFlashModel() {
    if (device_weights_ == nullptr) return;
    int previous = -1;
    const bool have_previous = hipGetDevice(&previous) == hipSuccess;
    if (device_ >= 0 && (!have_previous || previous != device_)) (void) hipSetDevice(device_);
    hip_check_log(hipFree(device_weights_), "hipFree");
    if (have_previous && previous >= 0 && previous != device_) (void) hipSetDevice(previous);
}

const DFlashTensor* DFlashModel::find(const std::string& name) const {
    const auto it = tensors_.find(name);
    return it == tensors_.end() ? nullptr : &it->second;
}

bool DFlashModel::load(basalt::core::LoadPlan& plan, std::string& err) {
    if (!present()) {
        err = "DFlash: inspect() must succeed before loading assistant weights";
        return false;
    }
    if (device_weights_ != nullptr) {
        err = "DFlash: assistant weights are already loaded";
        return false;
    }
    if (device_bytes_ == 0 || device_bytes_ > (uint64_t) (std::numeric_limits<size_t>::max)()) {
        err = "DFlash: invalid device slab size";
        return false;
    }

    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) {
        err = "DFlash: cannot query the active HIP device";
        return false;
    }
    void* allocation = nullptr;
    const hipError_t allocated = hipMalloc(&allocation, (size_t) device_bytes_);
    if (allocated != hipSuccess) {
        err = "DFlash: cannot allocate " + std::to_string(device_bytes_ >> 20) +
              " MiB for assistant tensors on HIP" + std::to_string(device) + ": " + hipGetErrorString(allocated);
        (void) hipGetLastError();
        return false;
    }

    std::map<std::string, DFlashTensor> pending;
    const int file = plan.file(section_.path);
    uint64_t cursor = 0;
    for (const TensorInfo& tensor : gguf_->tensors()) {
        const uint64_t bytes = tensor_payload_bytes(tensor);
        if (bytes == 0 || cursor > device_bytes_ || bytes > device_bytes_ - cursor) {
            (void) hipFree(allocation);
            err = "DFlash: invalid tensor byte count while loading " + tensor.name;
            return false;
        }
        const uint64_t aligned = (bytes + 255ull) & ~255ull;
        if (aligned > device_bytes_ - cursor) {
            (void) hipFree(allocation);
            err = "DFlash: assistant tensor slab overflow at " + tensor.name;
            return false;
        }
        if (section_.offset > (std::numeric_limits<uint64_t>::max)() - gguf_->data_start() ||
            section_.offset + gguf_->data_start() > (std::numeric_limits<uint64_t>::max)() - tensor.offset) {
            (void) hipFree(allocation);
            err = "DFlash: file offset overflow at " + tensor.name;
            return false;
        }

        basalt::core::LoadItem item;
        item.file = file;
        item.off = section_.offset + gguf_->data_start() + tensor.offset;
        item.bytes = bytes;
        item.dev = (uint8_t*) allocation + cursor;
        item.device = device;
        plan.add(item);

        DFlashTensor view;
        view.data = (uint8_t*) allocation + cursor;
        view.bytes = bytes;
        view.type = tensor.type;
        view.shape = tensor.shape;
        if (!pending.emplace(tensor.name, std::move(view)).second) {
            (void) hipFree(allocation);
            err = "DFlash: duplicate assistant tensor while loading " + tensor.name;
            return false;
        }
        cursor += aligned;
    }
    if (cursor != device_bytes_ || pending.size() != tensor_count_) {
        (void) hipFree(allocation);
        err = "DFlash: assistant tensor slab accounting changed between inspect and load";
        return false;
    }

    device_ = device;
    device_weights_ = allocation;
    tensors_.swap(pending);
    basalt::log::info("basalt dflash", "queued %zu assistant tensors (%llu MiB) on HIP%d",
                      tensors_.size(), (unsigned long long) (device_bytes_ >> 20), device_);
    return true;
}

bool DFlashModel::inspect(const FileRange& section, const std::string& target_gguf_path,
                          const ModelGeometry& target, std::string& err) {
    gguf_.reset();
    geometry_ = {};
    section_ = {};
    weight_bytes_ = 0;
    device_bytes_ = 0;
    tensor_count_ = 0;

    if (section.empty() || !section.exists()) {
        err = "DFlash: the dflash/gguf section is missing or unreadable";
        return false;
    }
    if (target_gguf_path.empty()) {
        err = "DFlash: the target Muse Glimmer GGUF metadata path is empty";
        return false;
    }

    try {
        const uint64_t bytes = section.size();
        if (bytes < 32) {
            err = "DFlash: the embedded assistant section is too small to hold a GGUF header";
            return false;
        }
        auto draft = std::make_unique<GgufFile>(section.path, section.offset, bytes);
        GgufFile target_file(target_gguf_path);

        const MetaValue* draft_arch = draft->get("general.architecture");
        const MetaValue* target_arch = target_file.get("general.architecture");
        if (draft_arch == nullptr || draft_arch->s != "dflash") {
            err = "DFlash: the embedded assistant must declare general.architecture = dflash";
            return false;
        }
        if (target_arch == nullptr || target_arch->s != "museglimmer") {
            err = "DFlash: the target GGUF must declare general.architecture = museglimmer";
            return false;
        }

        const std::string prefix = "dflash.";
        int64_t hidden = 0, layers = 0, block = 0, ff = 0;
        int64_t q_heads = 0, kv_heads = 0, head_dim = 0;
        int64_t conv_kernel = 0, conv_group = 0, rank = 0, top_k = 0;
        if (!integer(*draft, prefix + "embedding_length", hidden, err) ||
            !integer(*draft, prefix + "block_count", layers, err) ||
            !integer(*draft, prefix + "block_size", block, err) ||
            !integer(*draft, prefix + "feed_forward_length", ff, err) ||
            !integer(*draft, prefix + "attention.head_count", q_heads, err) ||
            !integer(*draft, prefix + "attention.head_count_kv", kv_heads, err) ||
            !integer(*draft, prefix + "attention.key_length", head_dim, err) ||
            !integer(*draft, prefix + "conv_kernel_size", conv_kernel, err) ||
            !integer(*draft, prefix + "conv_group_size", conv_group, err) ||
            !integer(*draft, prefix + "selector_rank", rank, err) ||
            !integer(*draft, prefix + "selector_top_k", top_k, err))
            return false;

        if (hidden != target.n_embd || hidden != 6656 || layers != 5 || block != 16 || ff != target.n_ff ||
            q_heads != 32 || kv_heads != 8 || head_dim != 128 || conv_kernel != 2 || conv_group != 16 ||
            rank != 256 || top_k != 16) {
            err = "DFlash: assistant geometry does not match the Muse Glimmer 1.5 DFlash-2 contract";
            return false;
        }
        if (layers <= 0 || target.n_layers != 52 || hidden % conv_group != 0 ||
            q_heads <= 0 || kv_heads <= 0 || q_heads % kv_heads != 0) {
            err = "DFlash: invalid target or assistant geometry";
            return false;
        }


        // Preserve the assistant's own runtime parameters. These are not inferred from the target:
        // in particular the DFlash attention/selector output transforms differ from Muse target attention.
        geometry_.rope_theta = (float) target.rope_theta;
        geometry_.rms_epsilon = (float) target.rms_eps;
        if (!optional_real(*draft, prefix + "embedding_scale", 1.0f, geometry_.embedding_scale, err, true) ||
            !optional_real(*draft, prefix + "attention.scale", 0.0f, geometry_.attention_scale, err) ||
            !optional_real(*draft, prefix + "attention.value_scale", 0.0f, geometry_.attention_value_scale, err) ||
            !optional_real(*draft, prefix + "attention.layer_norm_rms_epsilon", geometry_.rms_epsilon,
                           geometry_.rms_epsilon, err, true) ||
            !optional_real(*draft, prefix + "logit_scale", 0.0f, geometry_.logit_scale, err) ||
            !optional_real(*draft, prefix + "final_logit_softcapping", 0.0f,
                           geometry_.final_logit_softcapping, err) ||
            !optional_real(*draft, prefix + "rope.freq_base", geometry_.rope_theta, geometry_.rope_theta, err, true) ||
            !optional_real(*draft, prefix + "rope.scale_linear", 1.0f, geometry_.rope_scale, err, true) ||
            !optional_integer(*draft, prefix + "attention.sliding_window", 2048,
                              geometry_.sliding_window, err) ||
            !optional_integer(*draft, prefix + "rope.dimension_count", head_dim,
                              geometry_.rope_dimension_count, err) ||
            !optional_bool(*draft, prefix + "attention.causal", false, geometry_.attention_causal, err) ||
            !optional_bool(*draft, prefix + "selector_softcap_after_correction", false,
                           geometry_.selector_softcap_after_correction, err))
            return false;

        if (geometry_.sliding_window <= 0 || geometry_.rope_dimension_count <= 0 ||
            geometry_.rope_dimension_count > head_dim || geometry_.rope_dimension_count % 2 != 0 ||
            geometry_.rope_scale <= 0.0f || geometry_.attention_causal) {
            err = geometry_.attention_causal
                ? "DFlash2 requires non-causal attention within each block"
                : "DFlash: invalid sliding-window or RoPE metadata";
            return false;
        }
        const MetaValue* hidden_act = draft->get("dflash.hidden_activation");
        if (hidden_act != nullptr &&
            (hidden_act->type != MetaType::STRING || hidden_act->s != "silu")) {
            err = "DFlash: Muse Glimmer DFlash-2 requires the SiLU hidden activation";
            return false;
        }

        const MetaValue* targets = draft->get(prefix + "target_layers");
        if (targets == nullptr || !array_integer(*targets) || targets->count != (uint64_t) layers ||
            targets->items.size() != (size_t) layers) {
            err = "DFlash: target_layers must contain five integer Muse Glimmer input-layer IDs";
            return false;
        }
        geometry_.target_layers.reserve((size_t) layers);
        int64_t previous = 0;
        for (const MetaValue& item : targets->items) {
            if (!integer_type(item.type)) {
                err = "DFlash: target_layers contains a non-integer entry";
                return false;
            }
            const int64_t layer = (int64_t) item.u;
            if (layer < 1 || layer > target.n_layers || layer <= previous) {
                err = "DFlash: target_layers must be strictly increasing and in [1, 52]";
                return false;
            }
            geometry_.target_layers.push_back(layer);
            previous = layer;
        }

        uint64_t vocab = 0;
        if (!same_vocab(target_file, *draft, vocab, err)) return false;
        int64_t mask_id = -1;
        if (!integer(*draft, "tokenizer.ggml.mask_token_id", mask_id, err)) return false;
        if (vocab != 202048 || mask_id < 0 || (uint64_t) mask_id >= vocab) {
            err = "DFlash: assistant vocabulary or mask token ID does not match Muse Glimmer 1.5";
            return false;
        }

        const uint64_t q_width = (uint64_t) q_heads * (uint64_t) head_dim;
        const uint64_t kv_width = (uint64_t) kv_heads * (uint64_t) head_dim;
        const uint64_t projected = 2ull * (uint64_t) conv_kernel * ((uint64_t) hidden / (uint64_t) conv_group);
        if (!tensor_shape(*draft, "fc.weight", {(uint64_t) hidden * (uint64_t) layers, (uint64_t) hidden}, false, err) ||
            !tensor_shape(*draft, "enc.output_norm.weight", {(uint64_t) hidden}, false, err) ||
            !tensor_shape(*draft, "output_norm.weight", {(uint64_t) hidden}, false, err) ||
            !tensor_shape(*draft, "selector_predecessor.weight", {(uint64_t) rank, vocab}, true, err) ||
            !tensor_shape(*draft, "selector_successor.weight", {(uint64_t) rank, vocab}, true, err) ||
            !tensor_shape(*draft, "selector_hidden.weight", {(uint64_t) hidden, (uint64_t) rank}, true, err))
            return false;

        for (int64_t l = 0; l < layers; ++l) {
            const std::string base = "blk." + std::to_string(l) + ".";
            if (!tensor_shape(*draft, base + "attn_norm.weight", {(uint64_t) hidden}, false, err) ||
                !tensor_shape(*draft, base + "attn_q.weight", {(uint64_t) hidden, q_width}, false, err) ||
                !tensor_shape(*draft, base + "attn_k.weight", {(uint64_t) hidden, kv_width}, false, err) ||
                !tensor_shape(*draft, base + "attn_v.weight", {(uint64_t) hidden, kv_width}, false, err) ||
                !tensor_shape(*draft, base + "attn_output.weight", {q_width, (uint64_t) hidden}, false, err) ||
                !tensor_shape(*draft, base + "attn_q_norm.weight", {(uint64_t) head_dim}, false, err) ||
                !tensor_shape(*draft, base + "attn_k_norm.weight", {(uint64_t) head_dim}, false, err) ||
                !tensor_shape(*draft, base + "ffn_norm.weight", {(uint64_t) hidden}, false, err) ||
                !tensor_shape(*draft, base + "ffn_gate.weight", {(uint64_t) hidden, (uint64_t) ff}, false, err) ||
                !tensor_shape(*draft, base + "ffn_up.weight", {(uint64_t) hidden, (uint64_t) ff}, false, err) ||
                !tensor_shape(*draft, base + "ffn_down.weight", {(uint64_t) ff, (uint64_t) hidden}, false, err) ||
                !tensor_shape(*draft, base + "attn_conv_base", {(uint64_t) hidden, (uint64_t) conv_kernel, 2}, false, err) ||
                !tensor_shape(*draft, base + "ffn_conv_base", {(uint64_t) hidden, (uint64_t) conv_kernel, 2}, false, err) ||
                !tensor_shape(*draft, base + "attn_conv_proj.weight", {(uint64_t) hidden, projected}, true, err) ||
                !tensor_shape(*draft, base + "ffn_conv_proj.weight", {(uint64_t) hidden, projected}, true, err))
                return false;
        }

        // Every tensor must have a supported GGUF block geometry and stay inside the embedded byte range.
        // This is a metadata-only pass; it does not fault the tensor payload pages into RAM or VRAM.
        const uint64_t payload = draft->file_size() - draft->data_start();
        uint64_t raw_bytes = 0, aligned_bytes = 0;
        for (const TensorInfo& tensor : draft->tensors()) {
            const uint64_t bytes_for_tensor = tensor_payload_bytes(tensor);
            if (bytes_for_tensor == 0 || tensor.offset > payload || bytes_for_tensor > payload - tensor.offset) {
                err = "DFlash: unsupported or truncated tensor payload: " + tensor.name;
                return false;
            }
            if (raw_bytes > (std::numeric_limits<uint64_t>::max)() - bytes_for_tensor) {
                err = "DFlash: tensor payload byte count overflow";
                return false;
            }
            raw_bytes += bytes_for_tensor;
            const uint64_t aligned = (bytes_for_tensor + 255ull) & ~255ull;
            if (aligned_bytes > (std::numeric_limits<uint64_t>::max)() - aligned) {
                err = "DFlash: aligned device byte count overflow";
                return false;
            }
            aligned_bytes += aligned;
        }

        geometry_.layers = layers;
        geometry_.hidden = hidden;
        geometry_.feed_forward = ff;
        geometry_.query_heads = q_heads;
        geometry_.kv_heads = kv_heads;
        geometry_.head_dim = head_dim;
        geometry_.block_size = block;
        geometry_.conv_kernel = conv_kernel;
        geometry_.conv_group = conv_group;
        geometry_.selector_rank = rank;
        geometry_.selector_top_k = top_k;
        geometry_.mask_token_id = mask_id;
        if (draft->tensors().size() != 81) {
            err = "DFlash: Muse Glimmer 1.5 assistant must contain exactly 81 tensors (6 shared + 5 x 15 layer tensors)";
            return false;
        }
        section_ = section;
        weight_bytes_ = raw_bytes;
        device_bytes_ = aligned_bytes;
        tensor_count_ = draft->tensors().size();
        gguf_ = std::move(draft);
        return true;
    } catch (const std::exception& e) {
        err = std::string("DFlash: ") + e.what();
        return false;
    }
}

}  // namespace basalt::models::museglimmer::core
