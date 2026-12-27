// src/models/museglimmer/prefill/kernels.cu - see include/basalt/models/museglimmer/prefill/kernels.hpp.
//
// Every kernel is instantiated once per built shape and the entry points below dispatch on the active one.  A shape's
// copy differs only in the widths it is compiled for (embd, hc_lr, the expert width, the head count), which is why
// the bodies live in kernels_body.inc and not here.
#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/models/museglimmer/prefill/kernels.hpp"
#include "basalt/models/museglimmer/kernels/mrope.hpp"
#include "basalt/models/museglimmer/kernels/native_router.hpp"
#include "basalt/models/museglimmer/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/museglimmer/kernels/router_top10.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "basalt/kernels/wave32.hpp"
#include "basalt/kernels/hip_ops.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "basalt/log.hpp"
#include "basalt/kernels/gdn_prompt.hpp"

#include "basalt/models/museglimmer/shape.hpp"

namespace basalt::models::museglimmer::prefill {

// ONE SHAPE: Muse Glimmer's, once (qwen4exp instantiates this body three times and dispatches; this model has one
// shape, so the entry points below are direct calls to its copy).
#define Q4_NS prefill_muse
#define Q4_N 6656
#define Q4_LR 0
#define Q4_SFF 19968
#define Q4_NH 32
#include "kernels_body.inc"
#undef Q4_NS
#undef Q4_N
#undef Q4_LR
#undef Q4_SFF
#undef Q4_NH

// ---------------------------------------------------------------- the entry points, to the active shape's copy
void gr_norm(const float* R, const float* w_norm, float eps, float* xn, uint16_t* xn16, int64_t T, void* stream,
             uint16_t* xn16_lo) {
    {
        prefill_muse::gr_norm(R, w_norm, eps, xn, xn16, T, stream, xn16_lo);
    }
}
void gr_norm_rs(const float* R, const float* w_norm, float eps, float* rs, uint16_t* xn16, int64_t T, void* stream,
                uint16_t* xn16_lo) {
    {
        prefill_muse::gr_norm_rs(R, w_norm, eps, rs, xn16, T, stream, xn16_lo);
    }
}
void gr_mix_r(const float* R, const float* rs, const float* w_norm, const float* gated, float* mixed, uint16_t* mixed16,
              int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    {
        prefill_muse::gr_mix_r(R, rs, w_norm, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
bool gr_up_mix(const uint16_t* lo16, const uint16_t* w_up, const float* R, const float* rs, const float* w_norm,
               float* mixed, uint16_t* mixed16, int64_t T, void* stream, uint16_t* mixed_h, uint16_t* mixed16_lo) {
    {
        return prefill_muse::gr_up_mix(lo16, w_up, R, rs, w_norm, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
void gr_write_norm_rs(float* R, const float* bo, const float* inj, int64_t inj_ld, const float* w_norm_next, float eps,
                      float* rs, uint16_t* xn16, int64_t T, void* stream, uint16_t* xn16_lo) {
    {
        prefill_muse::gr_write_norm_rs(R, bo, inj, inj_ld, w_norm_next, eps, rs, xn16, T, stream, xn16_lo);
    }
}
void gr_silu(const float* lo, uint16_t* lo16, int64_t T, void* stream, uint16_t* lo16_lo) {
    {
        prefill_muse::gr_silu(lo, lo16, T, stream, lo16_lo);
    }
}
void gr_mix(const float* xn, const float* gated, float* mixed, uint16_t* mixed16, int64_t T, void* stream,
            uint16_t* mixed_h, uint16_t* mixed16_lo) {
    {
        prefill_muse::gr_mix(xn, gated, mixed, mixed16, T, stream, mixed_h, mixed16_lo);
    }
}
void gr_write(float* R, const float* bo, const float* inj, int64_t inj_ld, int64_t T, void* stream) {
    {
        prefill_muse::gr_write(R, bo, inj, inj_ld, T, stream);
    }
}
void gr_broadcast(const float* e, float* R, int64_t T, void* stream) {
    {
        prefill_muse::gr_broadcast(e, R, T, stream);
    }
}
void r_widen(uint16_t* R, int64_t n, void* stream) {
    {
        prefill_muse::r_widen(R, n, stream);
    }
}
void r_narrow(uint16_t* R, int64_t n, void* stream) {
    {
        prefill_muse::r_narrow(R, n, stream);
    }
}
void route(const float* logits, int32_t* ids, float* weights, int64_t T, int64_t n_expert, int64_t k, void* stream,
           bool norm) {
    // the same in every shape: the router's arithmetic has no compile-time width
    prefill_muse::route(logits, ids, weights, T, n_expert, k, stream, norm);
}
void route_count(const int32_t* ids, int64_t n, uint32_t* hist, int n_expert, void* stream) {
    prefill_muse::route_count(ids, n, hist, n_expert, stream);
}
void blob_dequant(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    {
        prefill_muse::blob_dequant(blob, gu16, down16, stream);
    }
}
void blob_dequant_f16(const uint8_t* blob, uint16_t* gu16, uint16_t* down16, void* stream) {
    {
        prefill_muse::blob_dequant_f16(blob, gu16, down16, stream);
    }
}
void swiglu_interleaved(const float* gu, uint16_t* h16, int64_t n, void* stream) {
    {
        prefill_muse::swiglu_interleaved(gu, h16, n, stream);
    }
}
void swiglu_pair(const float* g, const float* u, uint16_t* out, int64_t n, void* stream, int64_t width) {
    {
        prefill_muse::swiglu_pair(g, u, out, n, stream, width);
    }
}
void swiglu_pair_f16(const uint16_t* g, const uint16_t* u, uint16_t* out, int64_t n, int64_t width, void* stream) {
    {
        prefill_muse::swiglu_pair_f16(g, u, out, n, width, stream);
    }
}
void copy_i32(int32_t* dst, const int32_t* src, int64_t n, void* stream) {
    prefill_muse::copy_i32(dst, src, n, stream);
}
void copy_f32_wide(float* dst, const float* src, int64_t n, void* stream) {
    prefill_muse::copy_f32_wide(dst, src, n, stream);
}
void gather_rows16(const uint16_t* x16, const int32_t* src, uint16_t* dst16, int64_t n, int64_t width, void* stream) {
    prefill_muse::gather_rows16(x16, src, dst16, n, width, stream);
}
void moe_combine(const float* D, const int32_t* slot, const float* w, const float* shared, const float* sg, float* bo,
                 int64_t T, int64_t k, void* stream) {
    {
        prefill_muse::moe_combine(D, slot, w, shared, sg, bo, T, k, stream);
    }
}
void rms_rows(float* x, const float* w, int64_t rows, int64_t cols, int64_t ld, float eps, void* stream) {
    prefill_muse::rms_rows(x, w, rows, cols, ld, eps, stream);
}
void rope(float* x, int64_t T, int64_t heads, int64_t dim, int64_t ld, int64_t pos0,
          const basalt::kernels::RopeScaling& scaling, void* stream) {
    prefill_muse::rope(x, T, heads, dim, ld, pos0, scaling, stream);
}
void split_q(const float* q_full, float* q, int64_t T, void* stream) {
    {
        prefill_muse::split_q(q_full, q, T, stream);
    }
}
void gate_attn(const float* attn, const float* q_full, uint16_t* out16, int64_t T, void* stream) {
    {
        prefill_muse::gate_attn(attn, q_full, out16, T, stream);
    }
}
void kv_append(const float* K, const float* V, int64_t T, int64_t pos0, const int32_t* page_table, int64_t page_size,
               uint16_t* k_pool, uint16_t* v_pool, int8_t* k_q, int8_t* v_q, uint16_t* k_scale, uint16_t* v_scale,
               void* stream, const basalt::models::museglimmer::kernels::KvHostPools* host, const basalt::models::museglimmer::kernels::KvHostPools* stage) {
    {
        prefill_muse::kv_append(K, V, T, pos0, page_table, page_size, k_pool, v_pool, k_q, v_q, k_scale, v_scale, stream, host, stage);
    }
}

namespace {
__global__ void h_to_f_kernel(const uint16_t* __restrict__ x, float* __restrict__ y, int64_t n) {
    const int64_t i = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i + 8 <= n) {
        const uint4 u = *reinterpret_cast<const uint4*>(x + i);
        const uint32_t w[4] = {u.x, u.y, u.z, u.w};
        float f[8];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 v = __half22float2(*reinterpret_cast<const __half2*>(&w[q]));
            f[2 * q] = v.x; f[2 * q + 1] = v.y;
        }
        *reinterpret_cast<float4*>(y + i) = make_float4(f[0], f[1], f[2], f[3]);
        *reinterpret_cast<float4*>(y + i + 4) = make_float4(f[4], f[5], f[6], f[7]);
    } else {
        for (int64_t j = i; j < n; ++j) y[j] = __half2float(__ushort_as_half(x[j]));
    }
}
}  // namespace
void h_to_f(const uint16_t* x, float* y, int64_t n, void* stream) {
    if (n <= 0) return;
    h_to_f_kernel<<<(unsigned) ((n + 8 * 256 - 1) / (8 * 256)), 256, 0, (hipStream_t) stream>>>(x, y, n);
}
void to_f16(const float* x, uint16_t* y, int64_t n, void* stream) {
    {
        prefill_muse::to_f16(x, y, n, stream);
    }
}
void to_bf16(const float* x, uint16_t* y, int64_t n, void* stream, uint16_t* ylo) {
    prefill_muse::to_bf16(x, y, n, stream, ylo);
}
void warm_prompt_kernels() {
    hipFuncAttributes a;
    (void) hipFuncGetAttributes(&a, (const void*) prefill_muse::gr_broadcast_kernel);   // this file's kernels, every shape's copy
    (void) (void) hipGetLastError();
    // the GDN prompt kernels and the indexer's are shared with the decode path and load with their first launch
    (void) hipFuncGetAttributes(&a, (const void*) prefill_muse::gr_norm_kernel);
    (void) (void) hipGetLastError();
}

}  // namespace basalt::models::museglimmer::prefill
