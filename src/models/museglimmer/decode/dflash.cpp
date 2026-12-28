#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/models/museglimmer/decode/dflash.hpp"
#include "basalt/models/museglimmer/decode/native_head.hpp"
#include "basalt/models/museglimmer/kernels/dflash.hpp"
#include "basalt/models/museglimmer/kernels/attn.hpp"
#include "basalt/models/museglimmer/geometry.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/log.hpp"
#include "../meta.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <climits>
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
        b->items.size() != b->count || a->items.empty() || a->items.size() > a->count) {
        err = "DFlash GGUF: the assistant tokenizer vocabulary is not fully available for comparison";
        return false;
    }
    // The target's metadata is the pack's `meta.gguf_kv`, whose arrays keep only a leading sample
    // (`Json::kJsonArrayKeep`) with the real length in `count`; the converter already compared the full
    // vocabularies (tools/convert/muse_dflash.py), so the runtime compares the sample it has.  A target read
    // from a GGUF file carries every entry and is compared in full.
    for (size_t i = 0; i < a->items.size(); ++i) {
        const MetaValue& target_token = a->items[i];
        const MetaValue& draft_token = b->items[i];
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
    // The GGUF writer pads every shape to four dims (ne0..ne3) with trailing 1s: drop them the way the model
    // file's GGUF view does (src/core/model_file.cpp, register_gguf_view)
    std::vector<uint64_t> actual = tensor->shape;
    while (actual.size() > 1 && actual.back() == 1) actual.pop_back();
    if (actual.size() != shape.size() || !std::equal(actual.begin(), actual.end(), shape.begin())) {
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



namespace {

bool dflash_add_region(uint64_t& total, uint64_t bytes, uint64_t& offset) {
    if (total > (std::numeric_limits<uint64_t>::max)() - 255ull) return false;
    total = (total + 255ull) & ~255ull;
    offset = total;
    if (bytes > (std::numeric_limits<uint64_t>::max)() - total) return false;
    total += bytes;
    return true;
}

bool dflash_session_layout(const DFlashGeometry& g, int64_t prompt_rows, uint64_t& bytes,
                           uint64_t offsets[], int64_t& cache_cells, std::string& err) {
    bytes = 0;
    if (prompt_rows < 1 || g.layers != 5 || g.hidden != 6656 || g.feed_forward != 19968 ||
        g.query_heads != 32 || g.kv_heads != 8 || g.head_dim != 128 ||
        g.rope_dimension_count != 128 || g.sliding_window < 1 || g.block_size != 16 ||
        g.conv_kernel != 2 || g.conv_group < 1 || g.hidden % g.conv_group != 0 ||
        g.selector_top_k != 16 || g.target_layers.size() != 5) {
        err = "DFlash session: unsupported Muse Glimmer DFlash2 geometry";
        return false;
    }
    const uint64_t hidden = (uint64_t) g.hidden;
    const uint64_t taps = (uint64_t) g.target_layers.size();
    const uint64_t rows = (uint64_t) prompt_rows;
    const uint64_t kv_width = (uint64_t) g.kv_heads * (uint64_t) g.head_dim;
    const uint64_t block = (uint64_t) g.block_size;
    const uint64_t query_width = (uint64_t) g.query_heads * (uint64_t) g.head_dim;
    const uint64_t dynamic_width = 2ull * (uint64_t) g.conv_kernel * (hidden / (uint64_t) g.conv_group);
    const uint64_t ff = (uint64_t) g.feed_forward;
    const uint64_t vocab = 202048;
    if ((uint64_t) g.sliding_window > (uint64_t) (std::numeric_limits<int64_t>::max)() - block) {
        err = "DFlash session: KV cache capacity overflow";
        return false;
    }
    cache_cells = g.sliding_window + g.block_size;
    const uint64_t cap = (uint64_t) cache_cells;
    if (hidden > (std::numeric_limits<uint64_t>::max)() / taps ||
        rows > (std::numeric_limits<uint64_t>::max)() / (hidden * taps) ||
        cap > (std::numeric_limits<uint64_t>::max)() / kv_width / sizeof(uint16_t) ||
        rows > (std::numeric_limits<uint64_t>::max)() / hidden / sizeof(float)) {
        err = "DFlash session: buffer size overflow";
        return false;
    }
    // Typed workspace slots in this exact order. All are 256-byte aligned and included in the startup VRAM plan.
    enum Slot : size_t {
        TargetFeatures, Encoder, Quant, KeyScratch, ValueScratch, Hidden, Norm, Conv, Dynamic,
        Query, QueryRotated, AttentionOutput, Projection, Gate, Up, Logits, SelectorGate, Lattice,
        Positions, BlockTokens, DraftTokens, SelectorQIds, SelectorQP, Key0, Value0, Key1, Value1,
        Key2, Value2, Key3, Value3, Key4, Value4, Count
    };
    (void) sizeof(Slot);
    auto add = [&](size_t slot, uint64_t bytes_for_slot) {
        uint64_t offset = 0;
        if (!dflash_add_region(bytes, bytes_for_slot, offset)) return false;
        offsets[slot] = offset;
        return true;
    };
    if (!add(TargetFeatures, rows * taps * hidden * sizeof(float)) ||
        !add(Encoder, rows * hidden * sizeof(float))) {
        err = "DFlash session: target feature buffer size overflow";
        return false;
    }
    if (hidden * taps > (uint64_t) INT_MAX || ff > (uint64_t) INT_MAX) {
        err = "DFlash session: projection width exceeds native kernel limits";
        return false;
    }
    const uint64_t quant_bytes = (uint64_t) basalt::kernels::native_q8_1_bytes((int) (hidden * taps), 8);
    if (!add(Quant, quant_bytes) ||
        !add(KeyScratch, block * kv_width * sizeof(float)) ||
        !add(ValueScratch, block * kv_width * sizeof(float)) ||
        !add(Hidden, block * hidden * sizeof(float)) ||
        !add(Norm, block * hidden * sizeof(float)) ||
        !add(Conv, block * hidden * sizeof(float)) ||
        !add(Dynamic, block * dynamic_width * sizeof(float)) ||
        !add(Query, block * query_width * sizeof(float)) ||
        !add(QueryRotated, block * query_width * sizeof(float)) ||
        !add(AttentionOutput, block * query_width * sizeof(float)) ||
        !add(Projection, block * hidden * sizeof(float)) ||
        !add(Gate, block * ff * sizeof(float)) ||
        !add(Up, block * ff * sizeof(float)) ||
        !add(Logits, block * vocab * sizeof(float)) ||
        !add(SelectorGate, block * (uint64_t) g.selector_rank * sizeof(float)) ||
        !add(Lattice, block * hidden * sizeof(float)) ||
        !add(Positions, block * 3ull * sizeof(int32_t)) ||
        !add(BlockTokens, block * sizeof(int32_t)) ||
        !add(DraftTokens, (block - 1ull) * sizeof(int32_t)) ||
        !add(SelectorQIds, (block - 1ull) * (uint64_t) g.selector_top_k * sizeof(int32_t)) ||
        !add(SelectorQP, (block - 1ull) * (uint64_t) g.selector_top_k * sizeof(float))) {
        err = "DFlash session: draft workspace allocation size overflow";
        return false;
    }
    for (size_t layer = 0; layer < 5; ++layer) {
        if (!add(Key0 + layer * 2, cap * kv_width * sizeof(uint16_t)) ||
            !add(Value0 + layer * 2, cap * kv_width * sizeof(uint16_t))) {
            err = "DFlash session: K/V cache size overflow";
            return false;
        }
    }
    if (bytes > (std::numeric_limits<uint64_t>::max)() - 255ull) {
        err = "DFlash session: aligned allocation size overflow";
        return false;
    }
    bytes = (bytes + 255ull) & ~255ull;
    return true;
}

}  // namespace

DFlashSession::~DFlashSession() {
    if (arena_ == nullptr) return;
    int previous = -1;
    const bool have_previous = hipGetDevice(&previous) == hipSuccess;
    if (device_ >= 0 && (!have_previous || previous != device_)) (void) hipSetDevice(device_);
    hip_check_log(hipFree(arena_), "hipFree");
    if (have_previous && previous >= 0 && previous != device_) (void) hipSetDevice(previous);
}

bool DFlashSession::plan_bytes(const DFlashGeometry& geometry, int64_t max_prompt_rows,
                               uint64_t& bytes, std::string& err) {
    uint64_t offsets[36] = {};
    int64_t cache_cells = 0;
    return dflash_session_layout(geometry, max_prompt_rows, bytes, offsets, cache_cells, err);
}

bool DFlashSession::init(const DFlashGeometry& geometry, int64_t max_prompt_rows, int device, std::string& err) {
    if (arena_ != nullptr) {
        err = "DFlash session: already initialized";
        return false;
    }
    uint64_t offsets[36] = {};
    int64_t cache_cells = 0;
    uint64_t bytes = 0;
    if (!dflash_session_layout(geometry, max_prompt_rows, bytes, offsets, cache_cells, err))
        return false;
    if (bytes == 0 || bytes > (uint64_t) (std::numeric_limits<size_t>::max)()) {
        err = "DFlash session: invalid device allocation size";
        return false;
    }

    int previous = -1;
    const bool have_previous = hipGetDevice(&previous) == hipSuccess;
    if (device < 0 || hipSetDevice(device) != hipSuccess) {
        err = "DFlash session: cannot select the assistant's HIP device";
        if (have_previous && previous >= 0) (void) hipSetDevice(previous);
        return false;
    }
    void* arena = nullptr;
    const hipError_t allocated = hipMalloc(&arena, (size_t) bytes);
    if (allocated != hipSuccess) {
        err = "DFlash session: cannot allocate " + std::to_string(bytes >> 20) +
              " MiB for feature and K/V state: " + hipGetErrorString(allocated);
        (void) hipGetLastError();
        if (have_previous && previous >= 0) (void) hipSetDevice(previous);
        return false;
    }

    geometry_ = geometry;
    arena_ = arena;
    bytes_ = bytes;
    max_prompt_rows_ = max_prompt_rows;
    device_ = device;
    auto* const base = (uint8_t*) arena_;
    auto at = [&](size_t slot) { return base + offsets[slot]; };
    target_features_ = (float*) at(0);
    encoder_hidden_ = (float*) at(1);
    quant_scratch_ = (void*) at(2);
    key_scratch_ = (float*) at(3);
    value_scratch_ = (float*) at(4);
    hidden_ = (float*) at(5);
    norm_ = (float*) at(6);
    conv_ = (float*) at(7);
    dynamic_ = (float*) at(8);
    query_ = (float*) at(9);
    query_rotated_ = (float*) at(10);
    attention_output_ = (float*) at(11);
    projection_ = (float*) at(12);
    gate_ = (float*) at(13);
    up_ = (float*) at(14);
    logits_ = (float*) at(15);
    selector_gate_ = (float*) at(16);
    lattice_ = (float*) at(17);
    positions_ = (int32_t*) at(18);
    block_tokens_ = (int32_t*) at(19);
    draft_tokens_ = (int32_t*) at(20);
    selector_q_ids_ = (int32_t*) at(21);
    selector_q_p_ = (float*) at(22);
    cache_cells_ = cache_cells;
    for (int layer = 0; layer < 5; ++layer) {
        key_cache_[layer] = (uint16_t*) at(23 + layer * 2);
        value_cache_[layer] = (uint16_t*) at(24 + layer * 2);
    }
    const hipError_t zeroed = hipMemset(arena_, 0, (size_t) bytes_);
    if (zeroed != hipSuccess) {
        err = "DFlash session: failed to initialize device state: " + std::string(hipGetErrorString(zeroed));
        (void) hipFree(arena_);
        arena_ = nullptr;
        target_features_ = nullptr;
        encoder_hidden_ = nullptr;
        quant_scratch_ = nullptr;
        key_scratch_ = nullptr;
        value_scratch_ = nullptr;
        hidden_ = norm_ = conv_ = dynamic_ = query_ = query_rotated_ = attention_output_ = projection_ = nullptr;
        gate_ = up_ = logits_ = selector_gate_ = lattice_ = nullptr;
        positions_ = block_tokens_ = draft_tokens_ = nullptr;
        selector_q_ids_ = nullptr;
        selector_q_p_ = nullptr;
        cache_cells_ = 0;
        for (int layer = 0; layer < 5; ++layer) key_cache_[layer] = value_cache_[layer] = nullptr;
        bytes_ = 0;
        device_ = -1;
        if (have_previous && previous >= 0) (void) hipSetDevice(previous);
        return false;
    }
    if (have_previous && previous >= 0 && previous != device) (void) hipSetDevice(previous);
    basalt::log::info("basalt dflash", "sequence state: %.2f MiB (five %lld-cell fp16 K/V rings, %lld prompt rows and a 16-token draft workspace)",
                      (double) bytes_ / 1048576.0, (long long) cache_cells_,
                      (long long) max_prompt_rows_);
    return true;
}

bool DFlashSession::reset(void* stream, std::string& err) {
    if (arena_ == nullptr || stream == nullptr) {
        err = "DFlash session: reset requires initialized state and an explicit HIP stream";
        return false;
    }
    int current = -1;
    if (hipGetDevice(&current) != hipSuccess || current != device_) {
        err = "DFlash session: reset called on the wrong HIP device";
        return false;
    }
    const hipError_t status = hipMemsetAsync(arena_, 0, (size_t) bytes_, (hipStream_t) stream);
    if (status != hipSuccess) {
        err = std::string("DFlash session reset: ") + hipGetErrorString(status);
        return false;
    }
    feature_rows_ = 0;
    feature_pos_ = 0;
    tap_mask_ = 0;
    chunk_active_ = false;
    features_ready_ = false;
    return true;
}

bool DFlashSession::begin_prefill_chunk(int64_t rows, int64_t pos0, std::string& err) {
    if (arena_ == nullptr || rows < 1 || rows > max_prompt_rows_ || pos0 < 0) {
        err = "DFlash session: prompt chunk exceeds its planned feature capacity";
        return false;
    }
    feature_rows_ = rows;
    feature_pos_ = pos0;
    tap_mask_ = 0;
    chunk_active_ = true;
    features_ready_ = false;
    return true;
}

bool DFlashSession::capture_target_layer(int64_t layer, const float* hidden_rows, void* stream, std::string& err) {
    if (!chunk_active_) {
        err = "DFlash session: target tap arrived without an active prompt chunk";
        return false;
    }
    if (hidden_rows == nullptr || stream == nullptr) {
        err = "DFlash session: target tap has a null activation or stream";
        return false;
    }
    for (size_t tap = 0; tap < geometry_.target_layers.size(); ++tap) {
        if (geometry_.target_layers[tap] != layer) continue;
        const uint32_t bit = 1u << (unsigned) tap;
        if ((tap_mask_ & bit) != 0) {
            err = "DFlash session: target tap for layer " + std::to_string(layer) + " was captured twice";
            return false;
        }
        basalt::models::museglimmer::kernels::dflash_capture_tap(
            hidden_rows, target_features_, (int) feature_rows_, (int) geometry_.hidden,
            (int) tap, (int) geometry_.target_layers.size(), stream);
        tap_mask_ |= bit;
    }
    return true;
}

bool DFlashSession::ingest_verify_taps(const float* verify_taps, int verify_stride, int source_row,
                                       int rows, int64_t pos0, void* stream, std::string& err) {
    if (arena_ == nullptr || verify_taps == nullptr || stream == nullptr ||
        verify_stride <= 0 || source_row < 0 || rows < 1 ||
        source_row > verify_stride || rows > verify_stride - source_row ||
        rows > max_prompt_rows_ || pos0 < 0) {
        err = "DFlash session: accepted verifier tap range is invalid";
        return false;
    }
    int current = -1;
    if (hipGetDevice(&current) != hipSuccess || current != device_) {
        err = "DFlash session: accepted verifier taps were supplied on the wrong HIP device";
        return false;
    }
    basalt::models::museglimmer::kernels::dflash_ingest_verify_taps(
        verify_taps, target_features_, verify_stride, source_row, rows,
        (int) geometry_.hidden, (int) geometry_.target_layers.size(), stream);
    feature_rows_ = rows;
    feature_pos_ = pos0;
    tap_mask_ = (1u << (unsigned) geometry_.target_layers.size()) - 1u;
    chunk_active_ = false;
    features_ready_ = true;
    return true;
}

bool DFlashSession::finish_prefill_chunk(std::string& err) {
    if (!chunk_active_) {
        err = "DFlash session: no active prompt chunk to finish";
        return false;
    }
    const uint32_t expected = (1u << (unsigned) geometry_.target_layers.size()) - 1u;
    if (tap_mask_ != expected) {
        err = "DFlash session: prompt chunk missed one or more target hidden-state taps (mask " +
              std::to_string(tap_mask_) + ", expected " + std::to_string(expected) + ")";
        chunk_active_ = false;
        return false;
    }
    chunk_active_ = false;
    features_ready_ = true;
    return true;
}

bool DFlashModel::create_session(int64_t max_prompt_rows, std::string& err) {
    if (!loaded()) {
        err = "DFlash: load the embedded assistant weights before allocating sequence state";
        return false;
    }
    if (session_) {
        err = "DFlash: sequence state is already allocated";
        return false;
    }
    auto session = std::make_unique<DFlashSession>();
    if (!session->init(geometry_, max_prompt_rows, device_, err)) return false;
    session_ = std::move(session);
    return true;
}


bool DFlashModel::encode_prefill_chunk(DFlashSession& session, void* stream, std::string& err) {
    if (!loaded() || !session.initialized() || !session.features_ready() || stream == nullptr) {
        err = "DFlash prefill encoder requires loaded weights, a completed five-tap chunk and an explicit stream";
        return false;
    }
    if (session.device() != device_) {
        err = "DFlash prefill encoder and sequence state belong to different HIP devices";
        return false;
    }

    const int rows = (int) session.feature_rows();
    const int hidden = (int) geometry_.hidden;
    const int input_width = hidden * (int) geometry_.target_layers.size();
    const int kv_width = (int) geometry_.kv_heads * (int) geometry_.head_dim;
    if (rows < 1 || session.feature_rows() > session.max_prompt_rows() ||
        session.encoder_hidden() == nullptr || session.quant_scratch() == nullptr ||
        session.key_scratch() == nullptr || session.value_scratch() == nullptr) {
        err = "DFlash prefill encoder: invalid session workspace or row count";
        return false;
    }

    const DFlashTensor* fc = find("fc.weight");
    const DFlashTensor* enc_norm = find("enc.output_norm.weight");
    if (fc == nullptr || enc_norm == nullptr || fc->data == nullptr || enc_norm->data == nullptr ||
        fc->shape.size() < 2 || fc->shape[0] != (uint64_t) input_width ||
        fc->shape[1] != (uint64_t) hidden || enc_norm->shape.empty() ||
        enc_norm->shape[0] != (uint64_t) hidden || enc_norm->type != 0 ||
        !basalt::kernels::native_mmvq_supported((int) fc->type)) {
        err = "DFlash prefill encoder: fc.weight or enc.output_norm.weight has an unsupported type or shape";
        return false;
    }

    const hipStream_t cs = (hipStream_t) stream;
    float* const encoder = session.encoder_hidden();
    try {
        for (int row = 0; row < rows; row += 8) {
            const int ncols = std::min(8, rows - row);
            const float* input = session.target_features() + (int64_t) row * input_width;
            float* output = encoder + (int64_t) row * hidden;
            basalt::kernels::native_quantize_q8_1(input, session.quant_scratch(), input_width, ncols, cs);
            basalt::kernels::native_mmvq((int) fc->type, fc->data, session.quant_scratch(),
                                         output, input_width, hidden, ncols, cs);
        }
        basalt::kernels::rms_norm_rows(encoder, (const float*) enc_norm->data, encoder,
                                       rows, hidden, geometry_.rms_epsilon, cs);

        for (int layer = 0; layer < 5; ++layer) {
            const std::string base = "blk." + std::to_string(layer) + ".";
            const DFlashTensor* wk = find(base + "attn_k.weight");
            const DFlashTensor* wv = find(base + "attn_v.weight");
            const DFlashTensor* kn = find(base + "attn_k_norm.weight");
            if (wk == nullptr || wv == nullptr || kn == nullptr ||
                wk->data == nullptr || wv->data == nullptr || kn->data == nullptr ||
                wk->shape.size() < 2 || wv->shape.size() < 2 ||
                wk->shape[0] != (uint64_t) hidden || wk->shape[1] != (uint64_t) kv_width ||
                wv->shape[0] != (uint64_t) hidden || wv->shape[1] != (uint64_t) kv_width ||
                kn->shape.empty() || kn->shape[0] != (uint64_t) geometry_.head_dim || kn->type != 0 ||
                !basalt::kernels::native_mmvq_supported((int) wk->type) ||
                !basalt::kernels::native_mmvq_supported((int) wv->type)) {
                err = "DFlash prefill encoder: invalid K/V projection or K-norm tensor in " + base;
                return false;
            }

            for (int row = 0; row < rows; row += 8) {
                const int ncols = std::min(8, rows - row);
                const float* input = encoder + (int64_t) row * hidden;
                float* key = session.key_scratch();
                float* value = session.value_scratch();
                basalt::kernels::native_quantize_q8_1(input, session.quant_scratch(), hidden, ncols, cs);
                basalt::kernels::native_mmvq((int) wk->type, wk->data, session.quant_scratch(),
                                             key, hidden, kv_width, ncols, cs);
                basalt::kernels::native_mmvq((int) wv->type, wv->data, session.quant_scratch(),
                                             value, hidden, kv_width, ncols, cs);
                basalt::models::museglimmer::kernels::dflash_store_kv(
                    key, value, (const float*) kn->data,
                    session.key_cache(layer), session.value_cache(layer),
                    ncols, (int) geometry_.kv_heads, (int) geometry_.head_dim,
                    session.feature_pos() + row, session.cache_cells(),
                    (int) geometry_.rope_dimension_count, geometry_.rope_theta, geometry_.rope_scale,
                    geometry_.rms_epsilon, cs);
            }
        }
    } catch (const std::exception& error) {
        err = std::string("DFlash prefill encoder: ") + error.what();
        return false;
    }

    const hipError_t status = hipPeekAtLastError();
    if (status != hipSuccess) {
        err = std::string("DFlash prefill encoder: ") + hipGetErrorString(status);
        return false;
    }
    session.mark_prefill_consumed();
    return true;
}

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
    basalt::log::info("basalt dflash",
                      "selector head transform (draft metadata, 0 = none): logit scale %.9g, final softcap %.6g",
                      geometry_.logit_scale, geometry_.final_logit_softcapping);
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


        // The selector's logits take the output scale and softcap of the DRAFT's metadata, as llama.cpp does
        // (build_logits); a key the draft does not have means no transform, whatever the target's is.
        geometry_.rope_theta = (float) target.rope_theta;
        geometry_.rms_epsilon = (float) target.rms_eps;
        if (!optional_real(*draft, prefix + "logit_scale", 0.0f, geometry_.logit_scale, err) ||
            !optional_real(*draft, prefix + "final_logit_softcapping", 0.0f, geometry_.final_logit_softcapping, err) ||
            !optional_real(*draft, prefix + "embedding_scale", 1.0f, geometry_.embedding_scale, err, true) ||
            !optional_real(*draft, prefix + "attention.scale", 0.0f, geometry_.attention_scale, err) ||
            !optional_real(*draft, prefix + "attention.value_scale", 0.0f, geometry_.attention_value_scale, err) ||
            !optional_real(*draft, prefix + "attention.layer_norm_rms_epsilon", geometry_.rms_epsilon,
                           geometry_.rms_epsilon, err, true) ||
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
