// src/models/mistral5/cpu/reference.hpp - the CPU reference of the Mistral 5 Nano forward pass, arithmetic in fp32
// only (f16 is never computed with: the engine's rule, and the file's f16 matrices are widened on load).
//
// Not a fast path: it exists to be obviously right, to check the GPU path against, and to carry the layer math in one
// place (ARCHITECTURE.md is its specification).
#pragma once

#include "models/mistral5/cpu/mat.hpp"
#include "models/mistral5/pack.hpp"
#include "models/mistral5/tensor.hpp"

#include <array>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::mistral5::cpu {

class Reference {
public:
    bool open(const std::string& path, std::string& err);
    /// Forgets the recurrent state and the caches: a new conversation.
    void reset();
    /// Runs the tokens in order (the state advances); with `logits`, the last token's vocabulary logits.
    bool forward(const std::vector<int32_t>& tokens, std::vector<float>* logits, std::string& err);
    /// Every position's logits (a prompt's check against llama.cpp's logits-all).
    bool forward_all(const std::vector<int32_t>& tokens, std::vector<std::vector<float>>& logits, std::string& err);
    const Geometry& geometry() const { return pack_.g; }
    int64_t n_past() const { return n_past_; }

private:
    // weights
    const Tensor* tensor(const std::string& name, std::string& err);
    const Mat* mat(const std::string& name, std::string& err);
    const float* f32(const std::string& name, std::string& err);
    bool row_f32(const std::string& name, int64_t row, std::vector<float>& out, std::string& err);
    bool expert(int64_t layer, int64_t which, std::string& err);
    // pieces
    bool block(int64_t l, int64_t pos, std::string& err);
    bool run(const std::vector<int32_t>& tokens, bool all_positions, std::vector<std::vector<float>>& logits,
             std::string& err);
    bool row_logits(const std::vector<float>& h, std::vector<float>& logits, std::string& err);
    std::vector<float> hc_read(const std::string& prefix, const std::string& weights, const std::string& norm,
                               std::string& err);
    void hc_write(const std::string& prefix, const std::string& mix, const std::string& weights,
                  const std::vector<float>& u, std::string& err);
    std::vector<float> gdp(int64_t l, const std::vector<float>& x, std::string& err);
    std::vector<float> attention(int64_t l, int64_t pos, const std::vector<float>& x, std::string& err);
    std::vector<float> moe(int64_t l, const std::vector<float>& x, const std::vector<float>& routed,
                           std::string& err);
    std::vector<float> dense_mlp(int64_t l, const std::vector<float>& x, std::string& err);
    std::vector<float> linear(const std::string& name, const std::vector<float>& x, int64_t n_out, std::string& err);

    Pack pack_;
    TensorReader reader_;
    std::map<std::string, Tensor> tensors_;
    std::map<std::string, Mat> mats_;
    std::map<std::string, std::vector<float>> decoded_;   ///< float views of the file's f16/f32/bf16 tensors
    std::map<int64_t, std::vector<std::array<Tensor, 2>>> expert_blobs_;  ///< per block: n_expert x {up, down}
    std::map<int64_t, std::vector<char>> expert_have_;
    // state
    std::vector<float> streams_;                       ///< n_stream x n_embd
    std::vector<std::vector<float>> conv_state_;       ///< per block: (conv-1) x channels
    std::vector<std::vector<float>> ssm_state_;        ///< per block: gdp_head x d x d
    std::vector<std::vector<float>> k_cache_, v_cache_;///< per attention block: pos x 256
    std::vector<std::vector<float>> idx_k_;            ///< per attention block: pos x idx_dim
    int64_t n_past_ = 0;
};

}  // namespace basalt::models::mistral5::cpu
