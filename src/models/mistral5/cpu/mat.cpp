// src/models/mistral5/cpu/mat.cpp
#include "models/mistral5/cpu/mat.hpp"

#include "basalt/ggml/ggml.h"

#include <cmath>
#include <cstring>

namespace basalt::models::mistral5::cpu {
namespace {

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

/// Reads one row of a float-type matrix into `out` (ne0 floats).
void row_to_f32(const Mat& W, const uint8_t* row, float* out) {
    if (W.type == kTypeF32) {
        std::memcpy(out, row, (size_t) W.ne0 * 4);
    } else if (W.type == kTypeF16) {
        const uint16_t* h = (const uint16_t*) row;
        for (int64_t i = 0; i < W.ne0; ++i) out[i] = ggml_fp16_to_fp32(h[i]);
    } else {
        const uint16_t* h = (const uint16_t*) row;
        for (int64_t i = 0; i < W.ne0; ++i) out[i] = bf16_to_f32(h[i]);
    }
}

inline bool is_float_type(int t) { return t == kTypeF32 || t == kTypeF16 || t == kTypeBF16; }

}  // namespace

size_t row_bytes_of(int type, int64_t ne0) {
    if (type == kTypeF32) return (size_t) ne0 * 4;
    if (type == kTypeF16 || type == kTypeBF16) return (size_t) ne0 * 2;
    const int64_t bs = ggml_blck_size((ggml_type) type);
    const size_t ts = ggml_type_size((ggml_type) type);
    if (bs <= 0 || ts == 0 || ne0 % bs) return 0;
    return (size_t) (ne0 / bs) * ts;
}

bool as_mat(const Tensor& t, Mat& m, std::string& err) {
    int64_t ne0 = t.ne[0], ne1 = t.ne[1], ne2 = t.ne[2] > 0 ? t.ne[2] : 1;
    if (ne2 > 1) ne1 *= ne2;   // a stack of taps (ssm_conv1d) read as one tall matrix
    const size_t rb = row_bytes_of(t.type, ne0);
    if (rb == 0 || (uint64_t) rb * (uint64_t) ne1 != t.bytes.size()) {
        err = "tensor shape " + std::to_string(ne0) + "x" + std::to_string(ne1) + " of type " +
              std::to_string(t.type) + " does not match its " + std::to_string(t.bytes.size()) + " bytes";
        return false;
    }
    m.data = t.bytes.data();
    m.type = t.type;
    m.ne0 = ne0;
    m.ne1 = ne1;
    m.row_bytes = rb;
    return true;
}

bool gemm(const Mat& W, const float* x, int64_t nt, float* y, std::string& err) {
    if (is_float_type(W.type)) {
        std::vector<float> row((size_t) W.ne0);
        for (int64_t o = 0; o < W.ne1; ++o) {
            row_to_f32(W, W.row(o), row.data());
            for (int64_t t = 0; t < nt; ++t) {
                const float* xt = x + t * W.ne0;
                float acc = 0.f;
                for (int64_t i = 0; i < W.ne0; ++i) acc += row[(size_t) i] * xt[i];
                y[t * W.ne1 + o] = acc;
            }
        }
        return true;
    }
    const ggml_type_traits_cpu* tw = ggml_get_type_traits_cpu((ggml_type) W.type);
    if (tw == nullptr || tw->vec_dot == nullptr) {
        err = "no CPU dot product for weight type " + std::to_string(W.type);
        return false;
    }
    const ggml_type at = tw->vec_dot_type;
    const ggml_type_traits_cpu* ta = ggml_get_type_traits_cpu(at);
    if (ta == nullptr || ta->from_float == nullptr) {
        err = "no CPU activation quantizer for type " + std::to_string(W.type);
        return false;
    }
    if (W.ne0 % ggml_blck_size((ggml_type) W.type) || W.ne0 % ggml_blck_size(at)) {
        err = "width " + std::to_string(W.ne0) + " is not whole blocks of type " + std::to_string(W.type);
        return false;
    }
    const size_t act_row = ggml_row_size(at, W.ne0);
    std::vector<uint8_t> act((size_t) nt * act_row);
    for (int64_t t = 0; t < nt; ++t)
        ta->from_float(x + t * W.ne0, act.data() + (size_t) t * act_row, W.ne0);
    for (int64_t o = 0; o < W.ne1; ++o) {
        const uint8_t* wr = W.row(o);
        for (int64_t t = 0; t < nt; ++t) {
            float acc = 0.f;
            tw->vec_dot((int) W.ne0, &acc, 0, wr, 0, act.data() + (size_t) t * act_row, 0, 1);
            y[t * W.ne1 + o] = acc;
        }
    }
    return true;
}

void gemm_f32(const float* w, int64_t ne0, int64_t ne1, const float* x, int64_t nt, float* y) {
    for (int64_t o = 0; o < ne1; ++o) {
        const float* wr = w + o * ne0;
        for (int64_t t = 0; t < nt; ++t) {
            const float* xt = x + t * ne0;
            float acc = 0.f;
            for (int64_t i = 0; i < ne0; ++i) acc += wr[i] * xt[i];
            y[t * ne1 + o] = acc;
        }
    }
}

bool to_f32(const Mat& W, std::vector<float>& out, std::string& err) {
    out.assign((size_t) (W.ne1 * W.ne0), 0.f);
    if (is_float_type(W.type)) {
        for (int64_t o = 0; o < W.ne1; ++o) row_to_f32(W, W.row(o), out.data() + o * W.ne0);
        return true;
    }
    const ggml_type_traits* t = ggml_get_type_traits((ggml_type) W.type);
    if (t == nullptr || t->to_float == nullptr) {
        err = "no dequantizer for type " + std::to_string(W.type);
        return false;
    }
    for (int64_t o = 0; o < W.ne1; ++o) t->to_float(W.row(o), out.data() + o * W.ne0, W.ne0);
    return true;
}

}  // namespace basalt::models::mistral5::cpu
