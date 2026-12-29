// src/models/museglimmer/prefill/gemm_hip.cu - HIP/rocBLAS prompt GEMM fallback.
#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/models/museglimmer/prefill/gemm.hpp"
#include "basalt/kernels/dequant_bf16.hpp"
#include "basalt/models/museglimmer/kernels/hc_fused.hpp"

#include <hipblas/hipblas.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "basalt/kernels/wave32.hpp"
#include "basalt/kernels/hip_ops.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"

namespace basalt::models::museglimmer::prefill {
namespace {

hipblasHandle_t g_prepared[16] = {};

void ck(hipblasStatus_t status, const char* what) {
    if (status != HIPBLAS_STATUS_SUCCESS) {
        basalt::log::error("basalt", "prefill gemm: %s: hipBLAS status %d", what, (int) status);
        std::exit(1);
    }
}

__global__ void bf16_to_f32_kernel(const uint16_t* src, float* dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __uint_as_float((uint32_t) src[i] << 16);
}

__global__ void f16_to_f32_kernel(const uint16_t* src, float* dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(reinterpret_cast<const __half*>(src)[i]);
}

__global__ void f32_to_f16_kernel(const float* src, uint16_t* dst, int64_t n) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) reinterpret_cast<__half*>(dst)[i] = __float2half(src[i]);
}

// src: [T, rows] FP16 (one row slice of N); dst: [T, N] FP32, written from column n0 on
__global__ void f16_slice_to_f32_kernel(const uint16_t* src, float* dst, int64_t T, int64_t rows, int64_t N,
                                        int64_t n0) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < T * rows) dst[(i / rows) * N + n0 + i % rows] = __half2float(reinterpret_cast<const __half*>(src)[i]);
}

void convert_to_f32(const uint16_t* src, float* dst, int64_t n, bool bf16, hipStream_t stream) {
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    if (bf16) bf16_to_f32_kernel<<<blocks, 256, 0, stream>>>(src, dst, n);
    else f16_to_f32_kernel<<<blocks, 256, 0, stream>>>(src, dst, n);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) {
        basalt::log::error("basalt", "prefill gemm: input conversion: %s", hipGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace

bool Gemm::prepare_handle(std::string& err) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) {
        err = "prefill gemm: could not query the HIP device";
        return false;
    }
    if (g_prepared[dev] != nullptr) return true;
    if (hipblasCreate(&g_prepared[dev]) != HIPBLAS_STATUS_SUCCESS) {
        g_prepared[dev] = nullptr;
        err = "prefill gemm: hipblasCreate failed";
        return false;
    }
    return true;
}

Gemm::~Gemm() {
    if (handle_) hipblasDestroy((hipblasHandle_t) handle_);
    if (convert_) hip_check_log(hipFree(convert_), "hipFree");
    if (!external_) {
        if (scratch_) hip_check_log(hipFree(scratch_), "hipFree");
        if (workspace_) hip_check_log(hipFree(workspace_), "hipFree");
    }
}

bool Gemm::init_external(void* stream, uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes,
                         std::string& err) {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess || dev < 0 || dev >= 16) {
        err = "prefill gemm: could not query the HIP device";
        return false;
    }
    hipblasHandle_t h = nullptr;
    if (g_prepared[dev] != nullptr) {
        h = g_prepared[dev];
        g_prepared[dev] = nullptr;
    } else if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: hipblasCreate failed";
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = true;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    if (scratch_elems_ > 0) {
        const size_t bytes = (size_t) scratch_elems_ * 2 * sizeof(float);
        const hipError_t e = hipMalloc(&convert_, bytes);
        if (e != hipSuccess) {
            err = std::string("prefill gemm: FP32 conversion buffers: ") + hipGetErrorString(e);
            return false;
        }
        convert_elems_ = scratch_elems_;
    }
    ck(hipblasSetStream(h, (hipStream_t) stream), "hipblasSetStream");
    return true;
}

bool Gemm::init(void* stream, int64_t scratch_elems, std::string& err) {
    hipblasHandle_t h = nullptr;
    if (hipblasCreate(&h) != HIPBLAS_STATUS_SUCCESS) {
        err = "prefill gemm: hipblasCreate failed";
        return false;
    }
    handle_ = h;
    stream_ = stream;
    external_ = false;
    ck(hipblasSetStream(h, (hipStream_t) stream), "hipblasSetStream");
    if (scratch_elems > 0) {
        if (const hipError_t e = hipMalloc((void**) &scratch_, (size_t) scratch_elems * sizeof(uint16_t)); e != hipSuccess) {
            err = std::string("prefill gemm: dequant scratch: ") + hipGetErrorString(e);
            return false;
        }
        const size_t bytes = (size_t) scratch_elems * 2 * sizeof(float);
        if (const hipError_t e = hipMalloc(&convert_, bytes); e != hipSuccess) {
            err = std::string("prefill gemm: FP32 conversion buffers: ") + hipGetErrorString(e);
            return false;
        }
        convert_elems_ = scratch_elems;
    }
    scratch_elems_ = scratch_elems;
    return true;
}

void Gemm::rebind(uint16_t* scratch, int64_t scratch_elems, void* workspace, size_t ws_bytes) {
    if (scratch_elems < 0) {
        basalt::log::error("basalt", "prefill gemm: negative scratch size in rebind");
        std::exit(1);
    }
    if (scratch_elems > convert_elems_) {
        if (convert_ != nullptr) {
            (void) hipFree(convert_);
            convert_ = nullptr;
        }
        const size_t bytes = (size_t) scratch_elems * 2 * sizeof(float);
        const hipError_t e = bytes == 0 ? hipSuccess : hipMalloc(&convert_, bytes);
        if (e != hipSuccess) {
            basalt::log::error("basalt", "prefill gemm: could not grow FP32 conversion buffers in rebind: %s",
                               hipGetErrorString(e));
            std::exit(1);
        }
        convert_elems_ = scratch_elems;
    }
    scratch_ = scratch;
    scratch_elems_ = scratch_elems;
    workspace_ = workspace;
    ws_bytes_ = ws_bytes;
}

void Gemm::bf16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                float beta) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    if (ldy <= 0) ldy = N;
    product(0, X, W, Y, T, N, K, ldy, beta, "hipblasSgemm bf16");
}

void Gemm::f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
               float beta) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    if (ldy <= 0) ldy = N;
    product(1, X, W, Y, T, N, K, ldy, beta, "hipblasSgemm f16");
}

void Gemm::product(int type, const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K,
                   int64_t ldy, float beta, const char* what, int w_type) {
    if (handle_ == nullptr || convert_ == nullptr || scratch_elems_ <= 0) {
        basalt::log::error("basalt", "prefill gemm: HIP GEMM is not initialized");
        std::exit(1);
    }
    if (T > INT_MAX || N > INT_MAX || K > INT_MAX || ldy > INT_MAX) {
        basalt::log::error("basalt", "prefill gemm: shape exceeds hipBLAS integer limits");
        std::exit(1);
    }
    const int64_t capacity = scratch_elems_;
    const int64_t x_rows = std::min<int64_t>(T, capacity / K);
    if (x_rows <= 0) {
        basalt::log::error("basalt", "prefill gemm: FP32 conversion capacity is smaller than one K row");
        std::exit(1);
    }
    float* Xf = static_cast<float*>(convert_);
    float* Wf = Xf + capacity;
    const bool input_bf16 = type == 0;
    const bool weight_bf16 = (w_type < 0 ? type : w_type) == 0;   // a mixed product names its weight's form
    const float alpha = 1.0f;

    for (int64_t t0 = 0; t0 < T; t0 += x_rows) {
        const int64_t rows_x = std::min<int64_t>(x_rows, T - t0);
        const uint16_t* Xt = X + t0 * K;
        convert_to_f32(Xt, Xf, rows_x * K, input_bf16, static_cast<hipStream_t>(stream_));

        const int64_t rows_w_max = capacity / K;
        if (rows_w_max <= 0) {
            basalt::log::error("basalt", "prefill gemm: no room for one converted weight row");
            std::exit(1);
        }
        for (int64_t n0 = 0; n0 < N; n0 += rows_w_max) {
            const int64_t rows_w = std::min<int64_t>(rows_w_max, N - n0);
            const uint16_t* Wt = W + n0 * K;
            convert_to_f32(Wt, Wf, rows_w * K, weight_bf16, static_cast<hipStream_t>(stream_));
            const hipblasStatus_t status = hipblasSgemm((hipblasHandle_t) handle_, HIPBLAS_OP_T, HIPBLAS_OP_N,
                                                         (int) rows_w, (int) rows_x, (int) K, &alpha, Wf, (int) K,
                                                         Xf, (int) K, &beta, Y + t0 * ldy + n0, (int) ldy);
            if (status != HIPBLAS_STATUS_SUCCESS) {
                basalt::log::error("basalt", "prefill gemm: %s: hipBLAS status %d", what, (int) status);
                std::exit(1);
            }
        }
    }
}

void Gemm::bf16_w16x(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    if (ldy <= 0) ldy = N;
    product(1, X, W, Y, T, N, K, ldy, 0.0f, "hipblasSgemm f16 x bf16", 0);
}

void Gemm::bf16_w(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy) {
    basalt::models::museglimmer::kernels::Hc8View v;
    if (basalt::models::museglimmer::kernels::hc8_view(W, v) && v.owned) {
        if (v.rows != N || v.cols != K) {
            basalt::log::error("basalt", "prefill gemm: an 8-bit copy is %d x %d, the product wants %lld x %lld",
                               v.rows, v.cols, (long long) N, (long long) K);
            std::exit(1);
        }
        if (ldy <= 0) ldy = N;
        const int64_t rows = std::min<int64_t>(N, scratch_elems_ / K);
        if (rows <= 0 || scratch_ == nullptr) {
            basalt::log::error("basalt", "prefill gemm: no scratch for an 8-bit matrix (K=%lld)", (long long) K);
            std::exit(1);
        }
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min<int64_t>(rows, N - r0);
            basalt::models::museglimmer::kernels::hc8_dequant_bf16(v, r0, n, scratch_, stream_);
            bf16(X, scratch_, Y + r0, T, n, K, ldy);
        }
        return;
    }
    bf16(X, W, Y, T, N, K, ldy);
}

const uint16_t* Gemm::bf16_rows(const uint16_t* W, int64_t N, int64_t K) {
    basalt::models::museglimmer::kernels::Hc8View v;
    if (!basalt::models::museglimmer::kernels::hc8_view(W, v) || !v.owned) return W;
    if (v.rows != N || v.cols != K || scratch_ == nullptr || N * K > scratch_elems_) return nullptr;
    basalt::models::museglimmer::kernels::hc8_dequant_bf16(v, 0, N, scratch_, stream_);
    return scratch_;
}

void Gemm::native(const uint16_t* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K,
                  int64_t ldy, float beta) {
    if (N * K > scratch_elems_) {
        const int64_t rows = scratch_elems_ / K;
        if (rows <= 0) {
            basalt::log::error("basalt", "prefill gemm: scratch too small for K=%lld", (long long) K);
            std::exit(1);
        }
        if (ldy <= 0) ldy = N;
        for (int64_t r0 = 0; r0 < N; r0 += rows) {
            const int64_t n = std::min<int64_t>(rows, N - r0);
            basalt::kernels::dequant_f16(ggml_type, W_blocks, r0, n, K, scratch_, stream_);
            f16(X, scratch_, Y + r0, T, n, K, ldy, beta);
        }
        return;
    }
    basalt::kernels::dequant_f16(ggml_type, W_blocks, 0, N, K, scratch_, stream_);
    f16(X, scratch_, Y, T, N, K, ldy, beta);
}

void Gemm::native_h(const float* X, int ggml_type, const void* W_blocks, float* Y, int64_t T, int64_t N, int64_t K) {
    if (T <= 0 || N <= 0 || K <= 0) return;
    const int64_t rows_max = std::min<int64_t>(N, scratch_elems_ / K);
    // convert_ holds 2 x convert_elems_ FP32 = 4 x convert_elems_ FP16
    if (handle_ == nullptr || convert_ == nullptr || rows_max <= 0 || T * K + T * rows_max > 4 * convert_elems_) {
        basalt::log::error("basalt", "prefill gemm: native_h: no buffers for T=%lld N=%lld K=%lld", (long long) T,
                           (long long) N, (long long) K);
        std::exit(1);
    }
    const hipStream_t st = static_cast<hipStream_t>(stream_);
    uint16_t* x16 = static_cast<uint16_t*>(convert_);
    uint16_t* y16 = x16 + T * K;
    f32_to_f16_kernel<<<(unsigned) ((T * K + 255) / 256), 256, 0, st>>>(X, x16, T * K);
    const uint16_t one = 0x3C00, zero = 0;
    // equal slices in multiples of 64 rows: a ragged slice (5041 rows) lands in the GEMM library's leftover paths
    const int64_t slices = (N + rows_max - 1) / rows_max;
    const int64_t step = std::min<int64_t>(rows_max, ((N + slices - 1) / slices + 63) / 64 * 64);
    for (int64_t n0 = 0; n0 < N; n0 += step) {
        const int64_t rows = std::min<int64_t>(step, N - n0);
        basalt::kernels::dequant_f16(ggml_type, W_blocks, n0, rows, K, scratch_, stream_);
        ck(hipblasHgemm((hipblasHandle_t) handle_, HIPBLAS_OP_T, HIPBLAS_OP_N, (int) rows, (int) T, (int) K, &one,
                        scratch_, (int) K, x16, (int) K, &zero, y16, (int) rows),
           "hipblasHgemm");
        f16_slice_to_f32_kernel<<<(unsigned) ((T * rows + 255) / 256), 256, 0, st>>>(y16, Y, T, rows, N, n0);
    }
    if (const hipError_t e = hipGetLastError(); e != hipSuccess) {
        basalt::log::error("basalt", "prefill gemm: native_h: %s", hipGetErrorString(e));
        std::exit(1);
    }
}

}  // namespace basalt::models::museglimmer::prefill
