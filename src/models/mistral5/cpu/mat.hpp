// src/models/mistral5/cpu/mat.hpp - a matrix multiply on the CPU over the pack's own bytes: the reference path's
// arithmetic.  Quantized weights through the extracted ggml dot products (so an IQ2 expert computes what llama.cpp's
// CPU backend computes for it); the float types directly.
#pragma once

#include "models/mistral5/tensor.hpp"

#include <string>

namespace basalt::models::mistral5::cpu {

constexpr int kTypeF32 = 0, kTypeF16 = 1, kTypeBF16 = 30;

/// `ne1` rows of `ne0` values: `y[t][o] = sum_i W[o][i] * x[t][i]`.
struct Mat {
    const uint8_t* data = nullptr;
    int type = kTypeF32;
    int64_t ne0 = 0, ne1 = 0;
    size_t row_bytes = 0;
    const uint8_t* row(int64_t r) const { return data + (size_t) r * row_bytes; }
};

/// The bytes of one row of `ne0` values of `type` (0 for a type the engine does not carry).
size_t row_bytes_of(int type, int64_t ne0);

/// The whole tensor as a matrix (`ne[0]` columns, `ne[1]` rows; a 3-D tensor is a stack, read as one tall matrix).
bool as_mat(const Tensor& t, Mat& m, std::string& err);

/// `y` is `nt x ne1` (token-major).  `err` is set when a type has no dot product or a width is not whole blocks.
bool gemm(const Mat& W, const float* x, int64_t nt, float* y, std::string& err);

/// A float (row-major [ne1][ne0]) matrix: `y[t][o] = sum_i w[o*ne0 + i] * x[t*ne0 + i]`.
void gemm_f32(const float* w, int64_t ne0, int64_t ne1, const float* x, int64_t nt, float* y);

/// Decodes `type`'s rows of `ne0` values into floats (F32/F16/BF16 or any quantized type).
bool to_f32(const Mat& W, std::vector<float>& out, std::string& err);

}  // namespace basalt::models::mistral5::cpu
