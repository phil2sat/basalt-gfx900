// src/models/museglimmer/session.hpp - a Muse Glimmer session: its KV caches (a 2048 ring per sliding layer, the whole
// context per global layer), its scratch, and the two forward paths (a decode window of up to 8 rows and a prompt
// chunk of up to kChunk rows).
//
// The products are the shared gfx900 paths: `native_mmvq` on q8_1 activations for a window the size of a decode window
// (what Qwen4Exp's dense projections run) and `prefill::mmq` for a prompt chunk (what its prompt experts run), with the
// single-row kernel loop as the fallback where MMQ has no tile.  Norms, rotary positions, the KV write and SwiGLU are
// the shared kernels (`rms_norm_rows`, `attn_qk_prepare`, `swiglu_scaled`, `dequant_f32`); the attention and three glue
// steps are this model's (`kernels.hpp`).
#pragma once

#include "basalt/model/adapter.hpp"
#include "models/museglimmer/model.hpp"

#include <hip/hip_runtime.h>

#include <string>
#include <vector>

namespace basalt::models::museglimmer {

class Session final : public model::ModelSession {
public:
    Session(Model& model, std::string& err);
    ~Session() override;

    model::Result decode_window(const model::DecodeRequest& r) override;
    model::Result prefill_chunk(const model::PrefillRequest& r) override;
    model::Result prepare() override { return {}; }
    model::Result set_history(const int32_t* tokens, int64_t n) override;
    model::Result copy_logits(int row, float* out) override;
    model::Result row_logprobs(int row0, int n, const int32_t* picks, int top, float* out) override;
    model::Result set_logit_bias(const float* bias) override;
    size_t running_bytes() const override { return sizeof(int64_t) + kv_bytes_; }
    model::Result running_state(int64_t pos, bool save, core::RunningState& s) override;
    model::Result running_restored(int64_t pos, const uint8_t* head) override;
    model::Result resample_row(int row, const float* bias, int32_t& token) override;
    int max_window() const override { return kWindowRows; }
    int64_t kv_bytes() const override { return (int64_t) kv_bytes_; }
    std::string info_words() const override;

private:
    /// Rows `tokens[0..n)` at positions `pos0..`, the products read once; `head_rows` of the last rows' logits (0: none).
    void* alloc_dev(uint64_t bytes);
    bool forward(const int32_t* tokens, int n, int64_t pos0, int head_rows);
    /// y[n_rows][m.rows] = x[n_rows][m.cols] . m^T
    void project(const Mat& m, const float* x, float* y, int64_t n_rows);
    /// Whether an MMQ product of this matrix is available on this card.
    bool mmq_ok(const Mat& m);

    Model& m_;
    hipStream_t stream_ = nullptr;
    std::vector<uint16_t*> k_layers_, v_layers_;
    std::vector<int64_t> caps_;
    std::vector<void*> dev_;
    void* kv_ = nullptr;   ///< the caches: layer l's K then V, [cap][kKvHeads][kHeadDim] fp16
    uint64_t kv_bytes_ = 0;
    // activations (kChunk rows, with slack for MMQ's row map)
    float *h_ = nullptr, *xn_ = nullptr, *tmp_ = nullptr, *q_ = nullptr, *k_ = nullptr, *v_ = nullptr, *qo_ = nullptr,
          *attn_ = nullptr, *gate_ = nullptr, *gu_ = nullptr, *up_ = nullptr, *hf_ = nullptr, *logits_ = nullptr,
          *work_ = nullptr;
    void* q8_1_ = nullptr;
    void* xq_ = nullptr;
    void* mmq_ctx_ = nullptr;                       ///< prefill::mmq::Context
    std::vector<int64_t> mmq_loaded_;               ///< (type, rows) pairs whose MMQ tiles are loaded
    int32_t *ids_ = nullptr, *bounds_ = nullptr, *pos_d_ = nullptr, *pick_ = nullptr, *pick_h_ = nullptr, *hist_d_ = nullptr;
    int32_t* lp_picks_ = nullptr;     ///< logprobs: the picks (device)
    float *lp_scr_ = nullptr, *lp_out_ = nullptr;
    size_t hist_cap_ = 0;
    int history_len_ = 0;
    int head_rows_ = 0;
    kernels::SamplerParams sampling_;
    const float* logit_bias_ = nullptr;   ///< the request's bias (device, n_vocab floats), until the next window
};

}  // namespace basalt::models::museglimmer
