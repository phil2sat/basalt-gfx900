// include/basalt/kernels/wide_mmvq.hpp - K-quant matvec for 2-4 columns that unpacks every weight once.
#pragma once

namespace basalt::kernels {

/// y[ncols][n_out] = W[n_out][n_in] . x[ncols][n_in], W in Q3_K (11), Q4_K (12) or Q6_K (14) GGUF blocks, x in
/// native_mmvq's Q8_1 blocks, fp32 arithmetic.  false (nothing launched): type, shape or ncols not served.
bool wide_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
               void* stream);

}  // namespace basalt::kernels
