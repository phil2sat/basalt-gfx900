#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/models/museglimmer/decode/dflash.hpp"
#include "basalt/models/museglimmer/decode/native_head.hpp"
#include "basalt/models/museglimmer/kernels/dflash.hpp"

#include "basalt/kernels/bf16_gemv.hpp"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/native_mmvq.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <exception>
#include <string>
#include <vector>

namespace basalt::models::museglimmer::core {
namespace {

constexpr int kDraftRows = 16;
constexpr int kProjectionRows = 8;
constexpr uint32_t kGgmlF32 = 0;
constexpr uint32_t kGgmlBf16 = 30;

bool f32_vector(const DFlashModel& model, const std::string& name, int64_t width,
                const DFlashTensor*& out, std::string& err) {
    out = model.find(name);
    if (out == nullptr || out->data == nullptr || out->type != kGgmlF32 ||
        out->shape.empty() || out->shape[0] != (uint64_t) width) {
        err = "DFlash forward: " + name + " must be an F32 vector of width " + std::to_string(width);
        return false;
    }
    return true;
}

bool f32_conv_base(const DFlashModel& model, const std::string& name, int64_t hidden,
                   const DFlashTensor*& out, std::string& err) {
    out = model.find(name);
    if (out == nullptr || out->data == nullptr || out->type != kGgmlF32 ||
        out->shape.size() < 3 || out->shape[0] != (uint64_t) hidden ||
        out->shape[1] != 2 || out->shape[2] != 2) {
        err = "DFlash forward: " + name + " must be F32 [hidden, 2, 2]";
        return false;
    }
    return true;
}

bool native_matrix(const DFlashModel& model, const std::string& name,
                   int64_t n_in, int64_t n_out, const DFlashTensor*& out, std::string& err) {
    out = model.find(name);
    if (out == nullptr || out->data == nullptr || out->shape.size() < 2 ||
        out->shape[0] != (uint64_t) n_in || out->shape[1] != (uint64_t) n_out ||
        !basalt::kernels::native_mmvq_supported((int) out->type)) {
        err = "DFlash forward: " + name + " has an unsupported native matrix shape or type";
        return false;
    }
    return true;
}

bool bf16_matrix(const DFlashModel& model, const std::string& name,
                 int64_t n_in, int64_t n_out, const DFlashTensor*& out, std::string& err) {
    out = model.find(name);
    if (out == nullptr || out->data == nullptr || out->type != kGgmlBf16 ||
        out->shape.size() < 2 || out->shape[0] != (uint64_t) n_in ||
        out->shape[1] != (uint64_t) n_out) {
        err = "DFlash forward: " + name + " must be BF16 [" +
              std::to_string(n_in) + ", " + std::to_string(n_out) + "]";
        return false;
    }
    return true;
}

bool project_native(const DFlashTensor& weights, const float* input, float* output,
                    int rows, int n_in, int n_out, void* quant, hipStream_t stream,
                    std::string& err) {
    try {
        for (int row = 0; row < rows; row += kProjectionRows) {
            const int count = std::min(kProjectionRows, rows - row);
            basalt::kernels::native_quantize_q8_1(
                input + (int64_t) row * n_in, quant, n_in, count, stream);
            basalt::kernels::native_mmvq(
                (int) weights.type, weights.data, quant, output + (int64_t) row * n_out,
                n_in, n_out, count, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("DFlash native projection: ") + error.what();
        return false;
    }
    const hipError_t status = hipPeekAtLastError();
    if (status != hipSuccess) {
        err = std::string("DFlash native projection: ") + hipGetErrorString(status);
        return false;
    }
    return true;
}

bool project_bf16(const DFlashTensor& weights, const float* input, float* output,
                  int rows, int n_in, int n_out, hipStream_t stream, std::string& err) {
    try {
        for (int row = 0; row < rows; row += kProjectionRows) {
            const int count = std::min(kProjectionRows, rows - row);
            basalt::kernels::bf16_gemv_fp32_mmvf_multi(
                input + (int64_t) row * n_in, n_in, (const uint16_t*) weights.data,
                output + (int64_t) row * n_out, n_out, n_in, n_out, count, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("DFlash BF16 projection: ") + error.what();
        return false;
    }
    const hipError_t status = hipPeekAtLastError();
    if (status != hipSuccess) {
        err = std::string("DFlash BF16 projection: ") + hipGetErrorString(status);
        return false;
    }
    return true;
}

}  // namespace

bool DFlashModel::draft_block(DFlashSession& session, const NativeHead& head, int32_t anchor,
                              int64_t pos0, int max_draft_tokens, bool probabilistic, float temperature,
                              float p_min, uint64_t seed, std::vector<int32_t>& tokens,
                              std::vector<DFlashDraftRow>* diagnostics, double* block_ms,
                              void* stream, std::string& err) {
    const auto block_begin = std::chrono::steady_clock::now();
    if (block_ms != nullptr) *block_ms = 0.0;
    err.clear();
    if (!loaded() || !session.initialized() || !head.loaded() || anchor < 0 ||
        anchor >= 202048 || pos0 < 0 || stream == nullptr || !std::isfinite(temperature) ||
        temperature <= 0.0f || !std::isfinite(p_min) || p_min < 0.0f || p_min > 1.0f) {
        err = "DFlash draft: model, session, target head, anchor and stream must be valid";
        return false;
    }
    if (session.device() != device_) {
        err = "DFlash draft: assistant and sequence state belong to different HIP devices";
        return false;
    }
    int active_device = -1;
    if (hipGetDevice(&active_device) != hipSuccess || active_device != device_) {
        err = "DFlash draft: called on the wrong HIP device";
        return false;
    }
    const NativeEmbed* embedding = native_embed();
    if (embedding == nullptr) {
        err = "DFlash draft: the shared Muse Glimmer token embedding is not loaded";
        return false;
    }

    const int hidden = (int) geometry_.hidden;
    const int ff = (int) geometry_.feed_forward;
    const int q_width = (int) (geometry_.query_heads * geometry_.head_dim);
    const int kv_width = (int) (geometry_.kv_heads * geometry_.head_dim);
    const int dynamic_width = 2 * (int) geometry_.conv_kernel * (hidden / (int) geometry_.conv_group);
    const int block_rows = (int) geometry_.block_size;
    const int vocab = 202048;
    if (block_rows != kDraftRows || max_draft_tokens < 1 || max_draft_tokens >= kDraftRows ||
        session.cache_cells() <= geometry_.sliding_window) {
        err = "DFlash draft: unsupported block length or KV ring geometry";
        return false;
    }
    // DFlash2 supports shorter prefixes of its trained block. Keep the 16-row workspace,
    // but execute only the anchor plus the number of proposals the target can verify.
    const int rows = std::min(block_rows, max_draft_tokens + 1);
    if (geometry_.attention_scale < 0.0f || geometry_.attention_value_scale < 0.0f ||
        geometry_.logit_scale < 0.0f || geometry_.final_logit_softcapping < 0.0f) {
        err = "DFlash draft: negative attention or selector scaling metadata is invalid";
        return false;
    }

    const hipStream_t cs = (hipStream_t) stream;
    std::array<int32_t, kDraftRows> block_tokens{};
    block_tokens.fill((int32_t) geometry_.mask_token_id);
    block_tokens[0] = anchor;
    if (hipMemcpyAsync(session.block_tokens(), block_tokens.data(), sizeof(block_tokens),
                       hipMemcpyHostToDevice, cs) != hipSuccess) {
        err = std::string("DFlash draft: uploading block tokens: ") + hipGetErrorString(hipGetLastError());
        return false;
    }

    try {
        embedding->gather_dev(session.block_tokens(), rows, session.hidden(), cs);
    } catch (const std::exception& error) {
        err = std::string("DFlash draft: target embedding lookup: ") + error.what();
        return false;
    }
    if (geometry_.embedding_scale != 1.0f) {
        basalt::models::museglimmer::kernels::dflash_scale(
            session.hidden(), (int64_t) rows * hidden, geometry_.embedding_scale, cs);
    }

    std::array<int32_t, kDraftRows * 3> host_positions{};
    for (int row = 0; row < rows; ++row) {
        host_positions[(size_t) row * 3] = (int32_t) (pos0 + row);
        host_positions[(size_t) row * 3 + 1] = 0;
        host_positions[(size_t) row * 3 + 2] = 0;
    }
    if (hipMemcpyAsync(session.positions(), host_positions.data(), sizeof(host_positions),
                       hipMemcpyHostToDevice, cs) != hipSuccess) {
        err = std::string("DFlash draft: uploading positions: ") + hipGetErrorString(hipGetLastError());
        return false;
    }

    const float default_attention_scale = 1.0f / std::sqrt((float) geometry_.head_dim);
    const float query_scale = geometry_.attention_scale > 0.0f
        ? geometry_.attention_scale / default_attention_scale : 1.0f;
    const float value_scale = geometry_.attention_value_scale > 0.0f
        ? geometry_.attention_value_scale : 1.0f;

    basalt::kernels::RopeSpec rope{};
    rope.rot = (int) geometry_.rope_dimension_count;
    rope.theta = geometry_.rope_theta;
    rope.consecutive = false;
    rope.scaling.freq_base = geometry_.rope_theta;
    if (geometry_.rope_scale > 1.0f) {
        rope.scaling.type = basalt::kernels::RopeScalingType::Linear;
        rope.scaling.factor = geometry_.rope_scale;
    }

    const int64_t cache_cap = session.cache_cells();
    const int64_t attention_hi = pos0 + rows;

    for (int layer = 0; layer < (int) geometry_.layers; ++layer) {
        const std::string base = "blk." + std::to_string(layer) + ".";
        const DFlashTensor *attn_norm = nullptr, *attn_q_norm = nullptr, *attn_k_norm = nullptr;
        const DFlashTensor *attn_conv_proj = nullptr, *attn_conv_base = nullptr;
        const DFlashTensor *attn_q = nullptr, *attn_k = nullptr, *attn_v = nullptr, *attn_output = nullptr;
        const DFlashTensor *ffn_norm = nullptr, *ffn_conv_proj = nullptr, *ffn_conv_base = nullptr;
        const DFlashTensor *ffn_gate = nullptr, *ffn_up = nullptr, *ffn_down = nullptr;
        if (!f32_vector(*this, base + "attn_norm.weight", hidden, attn_norm, err) ||
            !f32_vector(*this, base + "attn_q_norm.weight", geometry_.head_dim, attn_q_norm, err) ||
            !f32_vector(*this, base + "attn_k_norm.weight", geometry_.head_dim, attn_k_norm, err) ||
            !bf16_matrix(*this, base + "attn_conv_proj.weight", hidden, dynamic_width, attn_conv_proj, err) ||
            !f32_conv_base(*this, base + "attn_conv_base", hidden, attn_conv_base, err) ||
            !native_matrix(*this, base + "attn_q.weight", hidden, q_width, attn_q, err) ||
            !native_matrix(*this, base + "attn_k.weight", hidden, kv_width, attn_k, err) ||
            !native_matrix(*this, base + "attn_v.weight", hidden, kv_width, attn_v, err) ||
            !native_matrix(*this, base + "attn_output.weight", q_width, hidden, attn_output, err) ||
            !f32_vector(*this, base + "ffn_norm.weight", hidden, ffn_norm, err) ||
            !bf16_matrix(*this, base + "ffn_conv_proj.weight", hidden, dynamic_width, ffn_conv_proj, err) ||
            !f32_conv_base(*this, base + "ffn_conv_base", hidden, ffn_conv_base, err) ||
            !native_matrix(*this, base + "ffn_gate.weight", hidden, ff, ffn_gate, err) ||
            !native_matrix(*this, base + "ffn_up.weight", hidden, ff, ffn_up, err) ||
            !native_matrix(*this, base + "ffn_down.weight", ff, hidden, ffn_down, err))
            return false;

        float* hidden_rows = session.hidden();
        float* norm = session.norm();
        float* dynamic = session.dynamic();
        float* conv = session.conv();
        float* query = session.query();
        float* query_rotated = session.query_rotated();
        float* attention_output = session.attention_output();
        float* projection = session.projection();

        basalt::kernels::rms_norm_rows(hidden_rows, (const float*) attn_norm->data, norm,
                                       rows, hidden, geometry_.rms_epsilon, cs);
        if (!project_bf16(*attn_conv_proj, norm, dynamic, rows, hidden, dynamic_width, cs, err))
            return false;
        basalt::models::museglimmer::kernels::dflash_conv2(
            norm, dynamic, (const float*) attn_conv_base->data, conv,
            rows, hidden, (int) geometry_.conv_group, (int) geometry_.conv_kernel, 0, cs);
        if (!project_native(*attn_q, conv, query, rows, hidden, q_width, session.quant_scratch(), cs, err) ||
            !project_native(*attn_k, conv, session.key_scratch(), rows, hidden, kv_width, session.quant_scratch(), cs, err) ||
            !project_native(*attn_v, conv, session.value_scratch(), rows, hidden, kv_width, session.quant_scratch(), cs, err))
            return false;

        basalt::kernels::attn_qk_prepare(
            query, session.key_scratch(), session.value_scratch(),
            (const float*) attn_q_norm->data, (const float*) attn_k_norm->data,
            geometry_.rms_epsilon, rope, session.positions(), rows,
            (int) geometry_.query_heads, (int) geometry_.kv_heads,
            query_rotated, session.key_cache(layer), session.value_cache(layer),
            pos0, cs, (int) geometry_.head_dim, false, cache_cap);
        if (query_scale != 1.0f)
            basalt::models::museglimmer::kernels::dflash_scale(
                query_rotated, (int64_t) rows * q_width, query_scale, cs);
        basalt::models::museglimmer::kernels::dflash_block_attn(
            query_rotated, session.key_cache(layer), session.value_cache(layer),
            rows, (int) geometry_.query_heads, (int) geometry_.kv_heads, (int) geometry_.head_dim,
            pos0, attention_hi, geometry_.sliding_window, cache_cap, attention_output, cs);
        if (value_scale != 1.0f)
            basalt::models::museglimmer::kernels::dflash_scale(
                attention_output, (int64_t) rows * q_width, value_scale, cs);
        if (!project_native(*attn_output, attention_output, projection, rows, q_width, hidden,
                            session.quant_scratch(), cs, err))
            return false;
        basalt::models::museglimmer::kernels::dflash_conv2(
            projection, dynamic, (const float*) attn_conv_base->data, conv,
            rows, hidden, (int) geometry_.conv_group, (int) geometry_.conv_kernel, 1, cs);
        basalt::kernels::add_scaled(hidden_rows, conv, nullptr, (int64_t) rows * hidden, cs);

        basalt::kernels::rms_norm_rows(hidden_rows, (const float*) ffn_norm->data, norm,
                                       rows, hidden, geometry_.rms_epsilon, cs);
        if (!project_bf16(*ffn_conv_proj, norm, dynamic, rows, hidden, dynamic_width, cs, err))
            return false;
        basalt::models::museglimmer::kernels::dflash_conv2(
            norm, dynamic, (const float*) ffn_conv_base->data, conv,
            rows, hidden, (int) geometry_.conv_group, (int) geometry_.conv_kernel, 0, cs);
        if (!project_native(*ffn_gate, conv, session.gate(), rows, hidden, ff,
                            session.quant_scratch(), cs, err) ||
            !project_native(*ffn_up, conv, session.up(), rows, hidden, ff,
                            session.quant_scratch(), cs, err))
            return false;
        basalt::kernels::swiglu_scaled(session.gate(), session.up(), nullptr, nullptr,
                                       session.gate(), rows, ff, ff, cs);
        if (!project_native(*ffn_down, session.gate(), projection, rows, ff, hidden,
                            session.quant_scratch(), cs, err))
            return false;
        basalt::models::museglimmer::kernels::dflash_conv2(
            projection, dynamic, (const float*) ffn_conv_base->data, conv,
            rows, hidden, (int) geometry_.conv_group, (int) geometry_.conv_kernel, 1, cs);
        basalt::kernels::add_scaled(hidden_rows, conv, nullptr, (int64_t) rows * hidden, cs);
    }

    const DFlashTensor *output_norm = nullptr, *selector_hidden = nullptr;
    const DFlashTensor *selector_predecessor = nullptr, *selector_successor = nullptr;
    if (!f32_vector(*this, "output_norm.weight", hidden, output_norm, err) ||
        !bf16_matrix(*this, "selector_hidden.weight", hidden, geometry_.selector_rank, selector_hidden, err) ||
        !bf16_matrix(*this, "selector_predecessor.weight", geometry_.selector_rank, vocab, selector_predecessor, err) ||
        !bf16_matrix(*this, "selector_successor.weight", geometry_.selector_rank, vocab, selector_successor, err))
        return false;

    basalt::kernels::rms_norm_rows(session.hidden(), (const float*) output_norm->data,
                                   session.norm(), rows, hidden, geometry_.rms_epsilon, cs);
    for (int row = 0; row < rows; row += kProjectionRows) {
        const int count = std::min(kProjectionRows, rows - row);
        if (!head.run_rows(session.norm() + (int64_t) row * hidden,
                           session.logits() + (int64_t) row * vocab, count, cs, err))
            return false;
    }
    if (!project_bf16(*selector_hidden, session.norm(), session.selector_gate(),
                      rows, hidden, (int) geometry_.selector_rank, cs, err))
        return false;

    const float logit_scale = geometry_.logit_scale > 0.0f ? geometry_.logit_scale : 1.0f;
    const float softcap = geometry_.final_logit_softcapping > 0.0f
        ? geometry_.final_logit_softcapping : 0.0f;
    basalt::models::museglimmer::kernels::dflash_selector_lattice(
        session.logits(), session.selector_gate(),
        (const uint16_t*) selector_predecessor->data, (const uint16_t*) selector_successor->data,
        session.block_tokens(), session.lattice(), rows, vocab, hidden,
        (int) geometry_.selector_top_k, (int) geometry_.selector_rank,
        logit_scale, softcap, geometry_.selector_softcap_after_correction, cs);
    const bool collect_q = diagnostics != nullptr;
    basalt::models::museglimmer::kernels::dflash_selector_walk(
        session.lattice(), rows, hidden, (int) geometry_.selector_top_k, probabilistic, collect_q,
        temperature, p_min, seed, pos0, session.draft_tokens(),
        session.selector_q_ids(), session.selector_q_p(), cs);

    std::vector<int32_t> raw_tokens((size_t) rows - 1);
    if (hipStreamSynchronize(cs) != hipSuccess) {
        err = std::string("DFlash draft stream synchronization: ") + hipGetErrorString(hipGetLastError());
        return false;
    }
    if (block_ms != nullptr)
        *block_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - block_begin).count();
    const hipError_t copied = hipMemcpy(raw_tokens.data(), session.draft_tokens(),
                                        raw_tokens.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
    if (copied != hipSuccess) {
        err = std::string("DFlash draft token download: ") + hipGetErrorString(copied);
        return false;
    }
    tokens = raw_tokens;
    const auto first_missing = std::find(tokens.begin(), tokens.end(), -1);
    tokens.erase(first_missing, tokens.end());

    if (diagnostics != nullptr) {
        const int top_k = (int) geometry_.selector_top_k;
        std::vector<int32_t> q_ids((size_t) (rows - 1) * (size_t) top_k);
        std::vector<float> q_p((size_t) (rows - 1) * (size_t) top_k);
        std::vector<float> head_logits((size_t) (rows - 1) * (size_t) vocab);
        hipError_t status = hipMemcpy(q_ids.data(), session.selector_q_ids(),
                                      q_ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
        if (status == hipSuccess)
            status = hipMemcpy(q_p.data(), session.selector_q_p(),
                               q_p.size() * sizeof(float), hipMemcpyDeviceToHost);
        if (status == hipSuccess)
            status = hipMemcpy(head_logits.data(), session.logits() + vocab,
                               head_logits.size() * sizeof(float), hipMemcpyDeviceToHost);
        if (status != hipSuccess) {
            err = std::string("DFlash diagnostics download: ") + hipGetErrorString(status);
            return false;
        }

        diagnostics->assign((size_t) rows - 1, DFlashDraftRow{});
        for (int i = 0; i < rows - 1; ++i) {
            DFlashDraftRow& diag = (*diagnostics)[(size_t) i];
            const size_t q_base = (size_t) i * (size_t) top_k;
            int max_index = -1;
            for (int k = 0; k < top_k; ++k) {
                const float probability = q_p[q_base + (size_t) k];
                if (probability > diag.selector_max_probability) {
                    diag.selector_max_probability = probability;
                    max_index = k;
                }
            }
            if (max_index >= 0)
                diag.candidate = q_ids[q_base + (size_t) max_index];
            diag.drafted = raw_tokens[(size_t) i];
            if (diag.drafted >= 0) {
                for (int k = 0; k < top_k; ++k) {
                    if (q_ids[q_base + (size_t) k] == diag.drafted) {
                        diag.selector_probability = q_p[q_base + (size_t) k];
                        break;
                    }
                }
            }

            const int probe_token = diag.drafted >= 0 ? diag.drafted : diag.candidate;
            if (probe_token < 0 || probe_token >= vocab) continue;
            const float* row_logits = head_logits.data() + (size_t) i * (size_t) vocab;
            float maximum = -INFINITY;
            int maximum_token = -1;
            for (int token = 0; token < vocab; ++token) {
                float value = row_logits[token] * logit_scale;
                if (!geometry_.selector_softcap_after_correction && softcap > 0.0f)
                    value = softcap * std::tanh(value / softcap);
                if (std::isfinite(value) && value > maximum) {
                    maximum = value;
                    maximum_token = token;
                }
            }
            if (!std::isfinite(maximum)) continue;

            double total = 0.0;
            float selected_logit = 0.0f;
            bool selected_finite = false;
            for (int token = 0; token < vocab; ++token) {
                float value = row_logits[token] * logit_scale;
                if (!geometry_.selector_softcap_after_correction && softcap > 0.0f)
                    value = softcap * std::tanh(value / softcap);
                if (!std::isfinite(value)) continue;
                total += std::exp((double) value - (double) maximum);
                if (token == probe_token) {
                    selected_logit = value;
                    selected_finite = true;
                }
            }
            if (total > 0.0) {
                diag.head_top_token = maximum_token;
                diag.head_top_probability = (float) (1.0 / total);
                if (selected_finite)
                    diag.head_probability = (float) (std::exp((double) selected_logit - (double) maximum) / total);
            }
        }
    }
    return true;
}

}  // namespace basalt::models::museglimmer::core
