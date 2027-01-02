// src/models/mistral5/vision.cpp - Mistral 5 image input: release-compatible preprocessing and Pixtral execution.
// FP16 encoder weights are streamed from page-locked RAM into a workspace dynamically lent by ExpertTier.
#include "models/mistral5/vision.hpp"

#include "basalt/kernels/dense_ops.hpp"
#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/vision/mmproj.hpp"
#include "models/mistral5/pack.hpp"
#include "basalt/models/mistral5/runtime.hpp"

#include <hipblas/hipblas.h>
#include <chrono>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace basalt::models::mistral5 {

namespace {

constexpr int kCell = 28;                 // pixels a merged cell spans (14-pixel patches, 2x2)
constexpr int kQueryBlock = 256;          // the attention's query rows a pass
constexpr uint64_t kHipblasWorkspace = 32ull << 20;
// mistral_common's DATASET_MEAN and DATASET_STD
constexpr float kMean[3] = {0.48145466f, 0.4578275f, 0.40821073f};
constexpr float kStd[3] = {0.26862954f, 0.26130258f, 0.27577711f};

uint64_t align(uint64_t v) { return (v + 255) & ~255ull; }

uint16_t fp32_to_fp16_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const uint32_t exponent = (bits >> 23) & 0xffu;
    const uint32_t mantissa = bits & 0x7fffffu;

    if (exponent == 0xffu) {
        if (mantissa == 0) return static_cast<uint16_t>(sign | 0x7c00u);
        const uint16_t payload = static_cast<uint16_t>(mantissa >> 13);
        return static_cast<uint16_t>(sign | 0x7c00u | (payload ? payload : 1u));
    }
    if (exponent == 0) return sign;

    const int32_t unbiased = static_cast<int32_t>(exponent) - 127;
    if (unbiased > 15) return static_cast<uint16_t>(sign | 0x7c00u);

    if (unbiased >= -14) {
        uint32_t half_exponent = static_cast<uint32_t>(unbiased + 15) << 10;
        uint32_t half_mantissa = mantissa >> 13;
        const uint32_t remainder = mantissa & 0x1fffu;
        if (remainder > 0x1000u || (remainder == 0x1000u && (half_mantissa & 1u))) {
            ++half_mantissa;
            if (half_mantissa == 0x400u) {
                half_mantissa = 0;
                half_exponent += 0x400u;
                if (half_exponent >= 0x7c00u) return static_cast<uint16_t>(sign | 0x7c00u);
            }
        }
        return static_cast<uint16_t>(sign | half_exponent | half_mantissa);
    }

    if (unbiased < -25) return sign;
    const uint32_t significand = 0x800000u | mantissa;
    const uint32_t shift = static_cast<uint32_t>(-unbiased - 1);
    uint32_t half_mantissa = significand >> shift;
    const uint32_t mask = (1u << shift) - 1u;
    const uint32_t remainder = significand & mask;
    const uint32_t halfway = 1u << (shift - 1u);
    if (remainder > halfway || (remainder == halfway && (half_mantissa & 1u))) ++half_mantissa;
    return static_cast<uint16_t>(sign | half_mantissa);
}

// cv2's cubic weights (a = -0.75), in float as cv2 computes them for float pictures
void cubic_weights(float x, float w[4]) {
    const float A = -0.75f;
    w[0] = ((A * (x + 1) - 5 * A) * (x + 1) + 8 * A) * (x + 1) - 4 * A;
    w[1] = ((A + 2) * x - (A + 3)) * x * x + 1;
    w[2] = ((A + 2) * (1 - x) - (A + 3)) * (1 - x) * (1 - x) + 1;
    w[3] = 1.f - w[0] - w[1] - w[2];
}

struct Taps {
    std::vector<int> at;      // 4 source indices an output index, clamped (cv2's replicated border)
    std::vector<float> w;     // their weights
};

Taps taps(int src, int dst) {
    Taps t;
    t.at.resize((size_t) dst * 4);
    t.w.resize((size_t) dst * 4);
    const double scale = (double) src / (double) dst;
    for (int d = 0; d < dst; ++d) {
        float f = (float) ((d + 0.5) * scale - 0.5);
        const int s = (int) std::floor(f);
        f -= (float) s;
        cubic_weights(f, &t.w[(size_t) d * 4]);
        for (int k = 0; k < 4; ++k) t.at[(size_t) d * 4 + k] = std::clamp(s - 1 + k, 0, src - 1);
    }
    return t;
}

template <class Status>
bool hip_ok(Status e, const char* what, std::string& err) {
    if (e == hipSuccess) return true;
    err = std::string(what) + ": " + hipGetErrorString(e);
    return false;
}

bool hipblas_ok(hipblasStatus_t s, const char* what, std::string& err) {
    if (s == HIPBLAS_STATUS_SUCCESS) return true;
    err = std::string(what) + ": hipBLAS status " + std::to_string((int) s);
    return false;
}

}  // namespace

ImagePlan plan_image(int w, int h, int image_size) {
    double fw = w, fh = h;
    const double ratio = std::max(fh / image_size, fw / image_size);
    if (ratio > 1) {   // Python's round: half to even
        fw = std::max(std::nearbyint(fw / ratio), 1.0);
        fh = std::max(std::nearbyint(fh / ratio), 1.0);
    }
    ImagePlan p;
    p.cols = ((int) fw - 1) / kCell + 1;
    p.rows = ((int) fh - 1) / kCell + 1;
    return p;
}

namespace {
void preprocess_stats(const vision::Image& src, const ImagePlan& p, const float mean[3], const float stddev[3],
                      std::vector<float>& planar) {
    const int W = p.w(), H = p.h(), sw = src.w, sh = src.h;
    planar.assign((size_t) 3 * W * H, 0.f);
    std::vector<float> rows((size_t) sh * W * 3);   // the picture resized across, every source row
    if (W == sw && H == sh) {   // cv2 copies a picture already at its size
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = (float) src.rgb[i];
    } else {
        const Taps tx = taps(sw, W);
        for (int y = 0; y < sh; ++y)
            for (int x = 0; x < W; ++x)
                for (int c = 0; c < 3; ++c) {
                    const size_t b = (size_t) x * 4;
                    float v = 0.f;
                    for (int k = 0; k < 4; ++k) v += (float) src.rgb[((size_t) y * sw + tx.at[b + k]) * 3 + c] * tx.w[b + k];
                    rows[((size_t) y * W + x) * 3 + c] = v;
                }
    }
    const Taps ty = taps(sh, H);
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x)
            for (int c = 0; c < 3; ++c) {
                float v = 0.f;
                if (H == sh && W == sw) {
                    v = rows[((size_t) y * W + x) * 3 + c];
                } else {   // cv2 resizes both ways once either side changes
                    const size_t b = (size_t) y * 4;
                    for (int k = 0; k < 4; ++k) v += rows[((size_t) ty.at[b + k] * W + x) * 3 + c] * ty.w[b + k];
                }
                float n = v / 255.f;
                n -= mean[c];
                n /= stddev[c];
                planar[((size_t) c * H + y) * W + x] = n;
            }
}

}  // namespace

void preprocess(const vision::Image& src, const ImagePlan& p, std::vector<float>& planar) {
    preprocess_stats(src, p, kMean, kStd, planar);
}

// ---- the encoder

struct LayerSlices {
    uint64_t qkv = 0, out = 0, gate_up = 0, down = 0, attn_norm = 0, ffn_norm = 0, bytes = 0;
};

struct ImageEncoder::Impl {
    int W = 0, F = 0, heads = 0, hd = 0, patch = 0, image = 0, layers = 0, E = 0;
    float theta = 1e4f, eps = 1e-5f, text_eps = 1e-5f;
    float mean[3] = {kMean[0], kMean[1], kMean[2]};
    float stddev[3] = {kStd[0], kStd[1], kStd[2]};
    LayerSlices ls;
    // the global tensors' offsets in `globals`
    uint64_t g_patch = 0, g_ln_pre = 0, g_pre_proj = 0, g_merger = 0, g_ad_in = 0, g_ad_out = 0, g_bytes = 0;
    uint8_t* host = nullptr;   // page-locked: globals then every layer's slices
    uint64_t host_bytes = 0;

    ~Impl() {
        if (host) runtime::best_effort(hipFreeHost(host), "freeing vision encoder host weights");
    }
    int max_patches() const {
        const int side = (image - 1) / kCell + 1;
        return side * side * 4;
    }
    // the work buffers of n patches, carved in order
    struct Region {
        float* x;
        uint16_t *h, *q, *k, *v;
        uint8_t* big;
        uint64_t big_bytes;
        uint8_t* globals;
        uint8_t* layer[2];
        void* ws;
        uint64_t bytes;
    };
    Region carve(uint8_t* base, int n) const {
        Region r{};
        uint64_t o = 0;
        auto take = [&](uint64_t b) {
            uint8_t* p = base ? base + o : nullptr;
            o += align(b);
            return p;
        };
        r.x = (float*) take((uint64_t) n * W * 4);
        r.h = (uint16_t*) take((uint64_t) n * W * 2);
        r.q = (uint16_t*) take((uint64_t) n * W * 2);
        r.k = (uint16_t*) take((uint64_t) n * W * 2);
        r.v = (uint16_t*) take((uint64_t) n * W * 2);
        r.big_bytes = std::max<uint64_t>((uint64_t) n * 3 * W * 4, (uint64_t) heads * std::min(n, kQueryBlock) * n * 6);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * 3 * patch * patch * 4 * 2);
        r.big_bytes = std::max<uint64_t>(r.big_bytes, (uint64_t) n * (E + 1024) * 4);
        r.big = take(r.big_bytes);
        r.globals = take(g_bytes);
        r.layer[0] = take(ls.bytes);
        r.layer[1] = take(ls.bytes);
        r.ws = take(kHipblasWorkspace);
        r.bytes = o;
        return r;
    }
};

ImageEncoder::ImageEncoder() = default;
ImageEncoder::~ImageEncoder() = default;

uint64_t ImageEncoder::weights_bytes() const { return impl_ ? impl_->host_bytes : 0; }

uint64_t ImageEncoder::region_bytes() const { return impl_ ? impl_->carve(nullptr, impl_->max_patches()).bytes : 0; }

bool ImageEncoder::stage(const vision::Mmproj& mmproj, const Geometry& g, std::string& err) {
    const vision::Hparams& hp = mmproj.hp();
    auto m = std::make_unique<Impl>();
    m->W = hp.embd;
    m->F = hp.ffn;
    m->heads = hp.heads;
    m->hd = hp.heads > 0 ? hp.embd / hp.heads : 0;
    m->patch = hp.patch;
    m->image = hp.image_size;
    m->layers = hp.layers;
    m->E = (int) g.n_embd;
    m->theta = hp.rope_theta;
    m->eps = hp.eps > 0.f ? hp.eps : 1e-6f;
    m->text_eps = g.rms_eps;
    std::copy(hp.mean, hp.mean + 3, m->mean);
    std::copy(hp.std, hp.std + 3, m->stddev);
    if (m->W <= 0 || m->F <= 0 || m->heads <= 0 || m->patch <= 0 || m->image <= 0 || m->layers <= 0 ||
        m->E <= 0 || m->W % m->heads != 0 || m->patch * hp.merge != kCell || m->hd % 4 ||
        (hp.proj > 0 && hp.proj != m->E)) {
        err = "the Pixtral projector geometry is incompatible with Mistral 5 Nano";
        return false;
    }
    for (int c = 0; c < 3; ++c) {
        if (!(m->stddev[c] > 0.f) || !std::isfinite(m->mean[c]) || !std::isfinite(m->stddev[c])) {
            err = "the Pixtral projector has invalid image normalization metadata";
            return false;
        }
    }
    const int W = m->W, F = m->F, E = m->E, pp = 3 * m->patch * m->patch;
    struct Want {
        std::string name;
        uint64_t elements;
        bool f32;
        uint64_t* at;
    };
    std::vector<Want> globals = {
        {"v.patch_embd", (uint64_t) W * pp, true, &m->g_patch},
        {"v.ln_pre", (uint64_t) W, true, &m->g_ln_pre},
        {"v.pre_proj_norm", (uint64_t) W, true, &m->g_pre_proj},
        {"v.merger", (uint64_t) 4 * W * W, false, &m->g_merger},
        {"v.adapter_in", (uint64_t) E * W, false, &m->g_ad_in},
        {"v.adapter_out", (uint64_t) E * E, false, &m->g_ad_out},
    };
    uint64_t o = 0;
    for (Want& w : globals) {
        *w.at = o;
        o += align(w.elements * (w.f32 ? sizeof(float) : sizeof(uint16_t)));
    }
    m->g_bytes = o;
    LayerSlices& ls = m->ls;
    o = 0;
    auto slice = [&](uint64_t bytes) {
        const uint64_t at = o;
        o += align(bytes);
        return at;
    };
    ls.qkv = slice((uint64_t) 3 * W * W * sizeof(uint16_t));
    ls.out = slice((uint64_t) W * W * sizeof(uint16_t));
    ls.gate_up = slice((uint64_t) 2 * F * W * sizeof(uint16_t));
    ls.down = slice((uint64_t) W * F * sizeof(uint16_t));
    ls.attn_norm = slice((uint64_t) W * sizeof(float));
    ls.ffn_norm = slice((uint64_t) W * sizeof(float));
    ls.bytes = o;
    m->host_bytes = m->g_bytes + (uint64_t) m->layers * ls.bytes;
    if (!hip_ok(hipHostAlloc((void**) &m->host, m->host_bytes, hipHostMallocPortable),
                "pinning the encoder's weights", err))
        return false;

    auto weight_names = [](const std::vector<std::string>& bases) {
        std::vector<std::string> names;
        names.reserve(bases.size() * 2);
        for (const std::string& base : bases) {
            names.push_back(base + ".weight");
            names.push_back(base);
        }
        return names;
    };

    auto locate_tensor = [&](const std::vector<std::string>& names, std::string& selected) -> const vision::TensorRef* {
        for (const std::string& name : names) {
            if (const vision::TensorRef* tensor = mmproj.find(name)) {
                selected = name;
                return tensor;
            }
        }
        return nullptr;
    };

    auto convert_tensor = [&](const std::string& logical_name, const std::vector<std::string>& candidates,
                              uint64_t elements, std::vector<float>& values) {
        std::string selected;
        const vision::TensorRef* tensor = locate_tensor(candidates, selected);
        if (tensor == nullptr) {
            err = logical_name + ": missing Pixtral tensor (tried";
            for (const std::string& name : candidates) err += " " + name;
            err += ")";
            return false;
        }
        if (tensor->elems() != (int64_t) elements) {
            err = logical_name + ": tensor " + selected + " has " + std::to_string(tensor->elems()) +
                  " elements; expected " + std::to_string(elements) + " for the loaded Pixtral geometry";
            return false;
        }
        if (!vision::tensor_to_f32(*tensor, values, err)) {
            err = logical_name + ": " + err;
            return false;
        }
        if (values.size() != (size_t) elements) {
            err = logical_name + ": converted tensor element count differs";
            return false;
        }
        return true;
    };

    auto store_values = [&](const std::vector<float>& values, bool f32, uint8_t* dst) {
        if (f32) {
            std::memcpy(dst, values.data(), values.size() * sizeof(float));
            return;
        }
        auto* output = reinterpret_cast<uint16_t*>(dst);
        for (size_t i = 0; i < values.size(); ++i)
            output[i] = fp32_to_fp16_bits(values[i]);
    };

    auto copy_tensor = [&](const std::string& name, const std::vector<std::string>& candidates,
                           uint64_t elements, bool f32, uint8_t* dst) {
        std::vector<float> values;
        if (!convert_tensor(name, candidates, elements, values)) return false;
        store_values(values, f32, dst);
        return true;
    };

    auto copy_fused_or_concat = [&](const std::string& logical_name,
                                    const std::vector<std::string>& fused_candidates,
                                    const std::vector<std::vector<std::string>>& component_candidates,
                                    uint64_t component_elements, uint64_t total_elements, uint8_t* dst) {
        std::string fused_name;
        if (const vision::TensorRef* fused = locate_tensor(fused_candidates, fused_name)) {
            if (fused->elems() != (int64_t) total_elements) {
                err = logical_name + ": tensor " + fused_name + " has " + std::to_string(fused->elems()) +
                      " elements; expected " + std::to_string(total_elements);
                return false;
            }
            std::vector<float> values;
            if (!vision::tensor_to_f32(*fused, values, err)) {
                err = logical_name + ": " + err;
                return false;
            }
            if (values.size() != (size_t) total_elements) {
                err = logical_name + ": converted fused tensor element count differs";
                return false;
            }
            store_values(values, false, dst);
            return true;
        }

        std::vector<float> values;
        values.reserve((size_t) total_elements);
        for (size_t i = 0; i < component_candidates.size(); ++i) {
            std::vector<float> part;
            if (!convert_tensor(logical_name + " component " + std::to_string(i),
                                component_candidates[i], component_elements, part))
                return false;
            values.insert(values.end(), part.begin(), part.end());
        }
        if (values.size() != (size_t) total_elements) {
            err = logical_name + ": concatenated tensor element count differs";
            return false;
        }
        store_values(values, false, dst);
        return true;
    };

    const std::vector<std::vector<std::string>> global_candidates = {
        weight_names({"v.patch_embd"}),
        weight_names({"v.ln_pre", "v.pre_ln"}),
        weight_names({"v.pre_proj_norm", "mm.input_norm", "mm.norm"}),
        weight_names({"v.merger", "mm.patch_merger", "patch_merger.merging_layer"}),
        weight_names({"v.adapter_in", "mm.1"}),
        weight_names({"v.adapter_out", "mm.2"}),
    };
    for (size_t i = 0; i < globals.size(); ++i) {
        const Want& w = globals[i];
        if (!copy_tensor(w.name, global_candidates[i], w.elements, w.f32, m->host + *w.at)) return false;
    }

    for (int l = 0; l < m->layers; ++l) {
        uint8_t* base = m->host + m->g_bytes + (uint64_t) l * ls.bytes;
        const std::string b = "v.blk." + std::to_string(l) + ".";
        const auto qkv_parts = std::vector<std::vector<std::string>>{
            weight_names({b + "attn_q"}), weight_names({b + "attn_k"}), weight_names({b + "attn_v"})
        };
        const auto gate_up_parts = std::vector<std::vector<std::string>>{
            weight_names({b + "ffn_gate"}), weight_names({b + "ffn_up"})
        };
        if (!copy_fused_or_concat(b + "attn_qkv", weight_names({b + "attn_qkv"}), qkv_parts,
                                  (uint64_t) W * W, (uint64_t) 3 * W * W, base + ls.qkv) ||
            !copy_tensor(b + "attn_out", weight_names({b + "attn_out"}), (uint64_t) W * W, false,
                         base + ls.out) ||
            !copy_fused_or_concat(b + "ffn_gate_up", weight_names({b + "ffn_gate_up"}), gate_up_parts,
                                  (uint64_t) F * W, (uint64_t) 2 * F * W, base + ls.gate_up) ||
            !copy_tensor(b + "ffn_down", weight_names({b + "ffn_down"}), (uint64_t) W * F, false,
                         base + ls.down) ||
            !copy_tensor(b + "attn_norm", weight_names({b + "attn_norm", b + "ln1"}), (uint64_t) W, true,
                         base + ls.attn_norm) ||
            !copy_tensor(b + "ffn_norm", weight_names({b + "ffn_norm", b + "ln2"}), (uint64_t) W, true,
                         base + ls.ffn_norm))
            return false;
    }
    impl_ = std::move(m);
    return true;
}

bool ImageEncoder::encode(const uint8_t* data, size_t bytes, const float* brk, const float* end, void* workspace,
                          std::vector<float>& rows, int& n_rows, model::ImageGrid& grid, std::string& err) {
    if (!impl_) {
        err = "no image encoder";
        return false;
    }
    vision::Image img;
    std::vector<uint8_t> alpha;
    if (!vision::decode_image(data, bytes, img, err, vision::kMaxImagePixels, &alpha)) return false;
    if (!alpha.empty()) {   // a transparent picture over white, as PIL's paste with its alpha as the mask
        for (size_t i = 0; i < alpha.size(); ++i)
            for (int c = 0; c < 3; ++c) {
                const int a = alpha[i], s = img.rgb[i * 3 + c];
                const int t = 255 * (255 - a) + s * a + 128;
                img.rgb[i * 3 + c] = (uint8_t) (((t >> 8) + t) >> 8);
            }
    }
    const ImagePlan p = plan_image(img.w, img.h, impl_->image);
    std::vector<float> planar;
    preprocess_stats(img, p, impl_->mean, impl_->stddev, planar);
    std::vector<float> cells;
    if (!run(planar, p, workspace, cells, err)) return false;
    const int E = impl_->E;
    n_rows = p.block_rows();
    grid.nx = p.cols;
    grid.ny = p.rows;
    rows.resize((size_t) n_rows * E);
    float* o = rows.data();
    for (int y = 0; y < p.rows; ++y) {
        std::memcpy(o, cells.data() + (size_t) y * p.cols * E, (size_t) p.cols * E * 4);
        o += (size_t) p.cols * E;
        std::memcpy(o, y + 1 == p.rows ? end : brk, (size_t) E * 4);
        o += E;
    }
    return true;
}

bool ImageEncoder::run(const std::vector<float>& planar, const ImagePlan& p, void* workspace, std::vector<float>& out,
                       std::string& err) {
    const Impl& m = *impl_;
    const int gx = p.cols * 2, gy = p.rows * 2, n = gx * gy, W = m.W, F = m.F, E = m.E, H = m.heads, hd = m.hd;
    const int pp = 3 * m.patch * m.patch, nm = n / 4;
    if (p.cols < 1 || p.rows < 1 || n > m.max_patches() || planar.size() != (size_t) 3 * p.w() * p.h() ||
        workspace == nullptr) {
        err = "a picture outside the encoder's plan or no borrowed GPU workspace";
        return false;
    }
    Impl::Region r = m.carve((uint8_t*) workspace, n);
    hipStream_t s = nullptr, cs = nullptr;
    hipEvent_t ready[2] = {}, freed[2] = {};
    hipblasHandle_t blas = nullptr;
    bool ok = hip_ok(hipStreamCreateWithFlags(&s, hipStreamNonBlocking), "stream", err) &&
              hip_ok(hipStreamCreateWithFlags(&cs, hipStreamNonBlocking), "stream", err);
    for (int i = 0; ok && i < 2; ++i)
        ok = hip_ok(hipEventCreateWithFlags(&ready[i], hipEventDisableTiming), "event", err) &&
             hip_ok(hipEventCreateWithFlags(&freed[i], hipEventDisableTiming), "event", err);
    ok = ok && hipblas_ok(hipblasCreate(&blas), "hipblasCreate", err);
    if (ok) {
        r = m.carve((uint8_t*) workspace, n);
        ok = hipblas_ok(hipblasSetStream(blas, s), "hipblasSetStream", err) &&
             hipblas_ok(hipblasSetWorkspace(blas, r.ws, kHipblasWorkspace), "hipblasSetWorkspace", err);
    }
    const float one = 1.f, zero = 0.f;
    // Y[rows][out] (+)= X[rows][in] . Wt[out][in]^T; X, Wt of type `in_t`, Y of type `out_t`
    auto linear = [&](const void* X, const void* Wt, void* Y, int rows_, int in, int outn, hipDataType in_t,
                      hipDataType out_t, bool accumulate) {
        return ok && hipblas_ok(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, outn, rows_, in, &one, Wt, in_t, in, X, in_t, in,
                                          accumulate ? &one : &zero, Y, out_t, outn, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
                             "an encoder product", err);
    };
    const uint8_t* host_layers = m.host + m.g_bytes;
    auto fetch = [&](int l) {   // layer l into buffer l % 2 on the copy stream, once the layer before it there is done
        const int b = l & 1;
        if (l >= 2) ok = ok && hip_ok(hipStreamWaitEvent(cs, freed[b], 0), "waiting for a layer buffer", err);
        ok = ok && hip_ok(hipMemcpyAsync(r.layer[b], host_layers + (uint64_t) l * m.ls.bytes, m.ls.bytes,
                                         hipMemcpyHostToDevice, cs), "streaming a layer", err);
        if (ok) ok = hip_ok(hipEventRecord(ready[b], cs), "recording a layer upload", err);
    };
    try {
        if (ok) {
            ok = hip_ok(hipMemcpyAsync(r.globals, m.host, m.g_bytes, hipMemcpyHostToDevice, s), "the encoder's weights", err);
            if (m.layers > 0) fetch(0);
            if (m.layers > 1) fetch(1);
            // the patches: planar in the big buffer's second half, its rows in the first
            float* rowsf = (float*) r.big;
            float* pl = rowsf + (size_t) n * pp;
            ok = ok && hip_ok(hipMemcpyAsync(pl, planar.data(), planar.size() * 4, hipMemcpyHostToDevice, s), "the picture", err);
            if (ok) v_patches(pl, gx, gy, m.patch, rowsf, s);
            ok = ok && hipblas_ok(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, W, n, pp, &one, r.globals + m.g_patch, HIP_R_32F, pp,
                                            rowsf, HIP_R_32F, pp, &zero, pl, HIP_R_32F, W, HIPBLAS_COMPUTE_32F,
                                            HIPBLAS_GEMM_DEFAULT),
                               "the patch embedding", err);
            if (ok) kernels::rms_norm_rows(pl, (const float*) (r.globals + m.g_ln_pre), r.x, n, W, m.eps, s);
        }
        for (int l = 0; ok && l < m.layers; ++l) {
            const int b = l & 1;
            ok = hip_ok(hipStreamWaitEvent(s, ready[b], 0), "waiting for a layer upload", err);
            if (!ok) break;
            const uint8_t* L = r.layer[b];
            const uint16_t* qkv_w = (const uint16_t*) (L + m.ls.qkv);
            float* qkv = (float*) r.big;
            v_rms_fp16(r.x, (const float*) (L + m.ls.attn_norm), n, W, m.eps, r.h, s);
            if (!linear(r.h, qkv_w, qkv, n, W, 3 * W, HIP_R_16F, HIP_R_32F, false)) break;
            v_qkv_rope(qkv, n, gx, H, hd, m.theta, r.q, r.k, r.v, s);
            // attention a block of queries at a time: scores [H][qb][n] fp32, then probabilities FP16 after them
            for (int q0 = 0; ok && q0 < n; q0 += kQueryBlock) {
                const int qb = std::min(kQueryBlock, n - q0);
                float* sc = (float*) r.big;
                uint16_t* pr = (uint16_t*) (r.big + (uint64_t) H * qb * n * 4);
                const float scale = 1.f / std::sqrt((float) hd);
                ok = hipblas_ok(hipblasGemmStridedBatchedEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, n, qb, hd, &scale, r.k, HIP_R_16F, W,
                                                        hd, r.q + (size_t) q0 * W, HIP_R_16F, W, hd, &zero, sc, HIP_R_32F, n,
                                                        (long long) qb * n, H, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
                             "the encoder's scores", err);
                if (!ok) break;
                v_softmax_fp16(sc, (int64_t) H * qb, n, pr, s);
                ok = hipblas_ok(hipblasGemmStridedBatchedEx(blas, HIPBLAS_OP_N, HIPBLAS_OP_N, hd, qb, n, &one, r.v, HIP_R_16F, W, hd,
                                                        pr, HIP_R_16F, n, (long long) qb * n, &zero, r.h + (size_t) q0 * W,
                                                        HIP_R_16F, W, hd, H, HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT),
                             "the encoder's attention", err);
            }
            if (!linear(r.h, L + m.ls.out, r.x, n, W, W, HIP_R_16F, HIP_R_32F, true)) break;
            v_rms_fp16(r.x, (const float*) (L + m.ls.ffn_norm), n, W, m.eps, r.h, s);
            // the MLP a chunk of rows at a time: gate|up fp32, then the gated product FP16 after it
            const int chunk = (int) std::max<uint64_t>(1, std::min<uint64_t>(n, r.big_bytes / ((uint64_t) F * 10)));
            for (int r0 = 0; ok && r0 < n; r0 += chunk) {
                const int rc = std::min(chunk, n - r0);
                float* gu = (float*) r.big;
                uint16_t* act = (uint16_t*) (r.big + (uint64_t) rc * 2 * F * 4);
                if (!linear(r.h + (size_t) r0 * W, L + m.ls.gate_up, gu, rc, W, 2 * F, HIP_R_16F, HIP_R_32F, false)) break;
                v_swiglu(gu, rc, F, act, s);
                if (!linear(act, L + m.ls.down, r.x + (size_t) r0 * W, rc, F, W, HIP_R_16F, HIP_R_32F, true)) break;
            }
            ok = hip_ok(hipEventRecord(freed[b], s), "recording a layer release", err);
            if (ok && l + 2 < m.layers) fetch(l + 2);
        }
        if (ok) {
            // the 2x2 merge, then the adapter: gelu(x . in^T) . out^T
            v_rms_fp16(r.x, (const float*) (r.globals + m.g_pre_proj), n, W, m.text_eps, r.h, s);
            v_unfold2(r.h, gx, gy, W, r.q, s);
            ok = linear(r.q, r.globals + m.g_merger, r.k, nm, 4 * W, W, HIP_R_16F, HIP_R_16F, false);
            float* a = (float*) r.big;
            if (ok) ok = linear(r.k, r.globals + m.g_ad_in, a, nm, W, E, HIP_R_16F, HIP_R_32F, false);
            if (ok) v_gelu_fp16(a, (int64_t) nm * E, r.v, s);
            float* y = a + (size_t) nm * E;
            if (ok) ok = linear(r.v, r.globals + m.g_ad_out, y, nm, E, E, HIP_R_16F, HIP_R_32F, false);
            if (ok) {
                out.resize((size_t) nm * E);
                ok = hip_ok(hipMemcpyAsync(out.data(), y, out.size() * 4, hipMemcpyDeviceToHost, s), "the rows", err) &&
                     hip_ok(hipStreamSynchronize(s), "the encoder", err);
            }
        }
    } catch (const std::exception& e) {
        err = e.what();
        ok = false;
    }
    if (s && !hip_ok(hipStreamSynchronize(s), "synchronizing the encoder stream", err)) ok = false;
    if (cs && !hip_ok(hipStreamSynchronize(cs), "synchronizing the copy stream", err)) ok = false;
    if (blas && !hipblas_ok(hipblasDestroy(blas), "hipblasDestroy", err)) ok = false;
    for (int i = 0; i < 2; ++i) {
        if (ready[i] && !hip_ok(hipEventDestroy(ready[i]), "destroying a ready event", err)) ok = false;
        if (freed[i] && !hip_ok(hipEventDestroy(freed[i]), "destroying a release event", err)) ok = false;
    }
    if (s && !hip_ok(hipStreamDestroy(s), "destroying the encoder stream", err)) ok = false;
    if (cs && !hip_ok(hipStreamDestroy(cs), "destroying the copy stream", err)) ok = false;
    return ok;
}

}  // namespace basalt::models::mistral5
