// include/basalt/kernels/cpu/native_expert.hpp - one routed expert in its GGUF form on the CPU.
//
// The IQ2_XS / IQ3_XXS model files keep their experts in i-quant formats (IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS,
// IQ3_S gate/up; Q2_0 or IQ4_NL down) whose values cannot be re-expressed in the Q2_0 pack form.  A native expert
// blob is the three GGUF slices back to back, [gate rows | up rows | down rows], and the arithmetic is ggml's
// own (`ggml_get_type_traits_cpu`, extracted in src/kernels/cpu/ggml): the activation is quantized with the weight type's `vec_dot_type` and each row
// is one `vec_dot`, exactly what llama.cpp's CPU backend computes for the same tensor.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace basalt::kernels::cpu {

/// Bytes of the largest activation any native layer uses: 5120 values as Q8_K (20 x 292 = 5840), or the F32
/// activation the F8_E4M3 gate needs (2560 x 4 = 10240).  Every pool is sized with this constant.
inline constexpr size_t kNativeActBytes = 10240;
/// The widest expert intermediate, including Mistral 5 Nano's 4096-value latent expert output.
inline constexpr int kNativeMaxFF = 4096;
/// Bytes of the largest quantized down activation (4096 values as Q8_K: 16 x 292).
inline constexpr size_t kNativeHBytes = 4672;

/// One layer's native expert geometry.  Gate and up usually share a type; a layer whose up rows have their own type
/// (Unsloth's UD-IQ1_S mixes IQ2_S gate with IQ2_XXS up on one layer) keeps it in `up_type` / `up_row`.
struct NativeFmt {
    int gu_type = -1, d_type = -1;      ///< ggml types of gate (and of up unless up_type says otherwise) and of down
    int up_type = -1;                   ///< the up rows' type (gu_type when they agree)
    int gu_act = -1, d_act = -1;        ///< their vec_dot_type (the activation formats; gate and up share one)
    int64_t n_embd = 0, n_ff = 0;
    size_t gu_row = 0, d_row = 0;       ///< bytes per gate row and per down row
    size_t up_row = 0;                  ///< bytes per up row (gu_row when the types agree)
    size_t up_off = 0, down_off = 0;    ///< inside the blob
    size_t bytes = 0;                   ///< the whole blob
    size_t act_bytes = 0, h_bytes = 0;  ///< quantized activation sizes (n_embd of gu_act, n_ff of d_act)
    float swiglu_limit = 0.f;           ///< > 0: gate capped at it and up clamped to +-it before the product
    float gate_softcap = 0.f, up_softcap = 0.f;   ///< > 0: the softcapped SwiGLU (swiglu.hpp); the caller sets them
    bool gateless = false;              ///< [up | down] expert with a capped ReLU-squared intermediate
    float relu_cap = 16.f;
};

/// Fills `f` for a layer (`swiglu_limit`: the model's SwiGLU limit, 0 for none; `up_type`: the up rows' type, -1 for
/// gu_type's); false (with a reason) when there is no dot product for a type or gate and up need different activations.
bool native_fmt(int gu_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err,
                float swiglu_limit = 0.f, int up_type = -1);

/// Fills a gateless [up | down] expert format with a capped ReLU-squared intermediate.
bool native_fmt_gateless(int up_type, int d_type, int64_t n_embd, int64_t n_ff, NativeFmt& f, std::string& err,
                         float relu_cap = 16.f);

/// x (n_embd floats) -> the gate/up activation (act_bytes).
void native_quant_act(const NativeFmt& f, const float* x, void* dst);
/// h (n_ff floats) -> the down activation (h_bytes).
void native_quant_h(const NativeFmt& f, const float* h, void* dst);

void native_gu_rows(const NativeFmt& f, const uint8_t* blob, const void* const* act, int nt, float* const* ff,
                    int r0, int r1);
void native_down_rows(const NativeFmt& f, const uint8_t* blob, const void* const* hq, int nt, float* const* out,
                      int r0, int r1);

}  // namespace basalt::kernels::cpu
