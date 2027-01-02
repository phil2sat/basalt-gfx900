// src/models/mistral5/model.cpp - loads a Mistral 5 pack: the dense weights to the main card, the embedding to mapped host
// memory, the context sized from what they leave, then the routed experts to core::ExpertTier, which keeps on the card as
// many as the rest of it holds and the others in RAM.
#include "models/mistral5/model.hpp"

#include "models/mistral5/experts.hpp"
#include "basalt/models/mistral5/runtime.hpp"

#include "basalt/core/expert_tier.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/file.hpp"

#include <chrono>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <utility>

namespace basalt::models::mistral5 {
namespace {
namespace bk = basalt::kernels;

constexpr uint64_t kGiB = 1ull << 30;
constexpr uint64_t kMiB = 1ull << 20;
constexpr int kTypeF32 = 0;
constexpr int kTypeBF16 = 30;
constexpr int kTypeF16 = 1;
constexpr int kTypeMxfp8 = 46;
constexpr uint64_t kReadPast = 4096;   // the prompt's MMQ reads a little past a matrix's last row

// The bytes of one row of `K` values of `type` (0: not a type ggml knows, or not whole blocks).
uint64_t row_bytes(int type, int64_t K) {
    if (type == kTypeF32) return (uint64_t) K * 4;
    if (type == kTypeF16 || type == kTypeBF16) return (uint64_t) K * 2;
    if (type < 0 || type >= (int) GGML_TYPE_COUNT) return 0;
    const ggml_type_traits* t = ggml_get_type_traits((ggml_type) type);
    if (!t || t->type_size == 0 || t->blck_size <= 0 || K % t->blck_size) return 0;
    return (uint64_t) (K / t->blck_size) * t->type_size;
}

// A dense matrix of this type is read by the card as it is; every other one is held as BF16.
bool card_reads(int type) {
    return type == kTypeMxfp8 || type == kTypeBF16 || bk::native_mmvq_supported(type) || bk::iq_supported(type);
}

uint16_t to_bf16(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof u);
    return (uint16_t) ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

}  // namespace

Mistral5Model::Mistral5Model() = default;

Mistral5Model::~Mistral5Model() {
    experts_.reset();   // its thread first, then the tier it reads
    tier_.reset();
    if (tier_rows_) runtime::best_effort(hipHostFree(tier_rows_), "freeing expert host rows");
    for (void* p : dev_) runtime::best_effort(hipFree(p), "freeing model device buffer");
    if (embd_host_) runtime::best_effort(hipHostFree(embd_host_), "freeing mapped embedding memory");
    if (fd_ >= 0) platform::close_fd(fd_);
}

model::PeerHooks* Mistral5Model::peer() const { return tier_.get(); }

bool Mistral5Model::experts_off() const { return experts_ && experts_->off_card(); }

void* Mistral5Model::device_buf(uint64_t bytes) {
    void* p = nullptr;
    const hipError_t status = hipMalloc(&p, bytes);
    if (status != hipSuccess) {
        basalt::log::error("basalt mistral5", "hipMalloc of %llu bytes failed: %s",
                           (unsigned long long) bytes, hipGetErrorString(status));
        return nullptr;
    }
    dev_.push_back(p);
    return p;
}

bool Mistral5Model::host_f32(const std::string& name, std::vector<float>& out, std::string& err) {
    const TensorRef* t = pack_.find(name);
    if (!t || t->shape.empty()) {
        err = name + " is missing";
        return false;
    }
    const int64_t K = (int64_t) t->shape[0];
    int64_t rows = 1;
    for (size_t i = 1; i < t->shape.size(); ++i) rows *= (int64_t) t->shape[i];
    const uint64_t rb = row_bytes(t->type, K);
    if (rb == 0 || rb * (uint64_t) rows != t->bytes) {
        err = name + ": type " + std::to_string(t->type) + " and shape do not match its bytes";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!core::read_range(core::FileRange(path_, t->offset, t->bytes), raw, err)) return false;
    out.resize((size_t) (rows * K));
    if (t->type == kTypeF32) {
        std::memcpy(out.data(), raw.data(), raw.size());
    } else if (t->type == kTypeF16 || t->type == kTypeBF16) {
        for (size_t i = 0; i < out.size(); ++i) {
            uint16_t h = 0;
            std::memcpy(&h, raw.data() + 2 * i, 2);
            if (t->type == kTypeBF16) {
                const uint32_t u = (uint32_t) h << 16;
                std::memcpy(&out[i], &u, 4);
            } else {
                _Float16 v;
                std::memcpy(&v, &h, 2);
                out[i] = (float) v;
            }
        }
    } else {
        const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) t->type);
        if (!tr || !tr->to_float) {
            err = name + ": no decoder for type " + std::to_string(t->type);
            return false;
        }
        for (int64_t r = 0; r < rows; ++r) tr->to_float(raw.data() + (uint64_t) r * rb, out.data() + r * K, K);
    }
    return true;
}

const float* Mistral5Model::upload(const void* data, uint64_t bytes, std::string& err) {
    void* p = device_buf(bytes);
    if (!p) {
        err = "out of device memory for the weights";
        return nullptr;
    }
    if (const hipError_t status = hipMemcpy(p, data, bytes, hipMemcpyHostToDevice); status != hipSuccess) {
        err = std::string("uploading weights: ") + hipGetErrorString(status);
        return nullptr;
    }
    return static_cast<const float*>(p);
}

const float* Mistral5Model::small(const std::string& name, uint64_t floats, std::string& err) {
    std::vector<float> v;
    if (!host_f32(name, v, err)) return nullptr;
    if (v.size() != floats) {
        err = name + " does not hold " + std::to_string(floats) + " values";
        return nullptr;
    }
    return upload(v.data(), floats * 4, err);
}

bool Mistral5Model::dense(const std::vector<Slice>& parts, int64_t K, core::LoadPlan& reads, int file, Mx8& m,
                          std::string& err) {
    int64_t rows = 0;
    int type = -1;
    bool as_is = true;
    for (const Slice& s : parts) {
        const TensorRef* t = pack_.find(s.name);
        if (!t || t->shape.size() != 2 || (int64_t) t->shape[0] != K || s.row0 < 0 ||
            s.row0 + s.rows > (int64_t) t->shape[1] || row_bytes(t->type, K) * t->shape[1] != t->bytes) {
            err = s.name + (t ? " does not have the expected shape (width " + std::to_string(K) + ")" : " is missing");
            return false;
        }
        as_is = as_is && card_reads(t->type) && (type < 0 || type == t->type);
        type = t->type;
        rows += s.rows;
    }
    if (!as_is) type = kTypeBF16;
    const uint64_t rb = row_bytes(type, K), bytes = rb * (uint64_t) rows;
    uint8_t* p = static_cast<uint8_t*>(device_buf(bytes + kReadPast));
    if (!p) {
        err = "out of device memory loading " + parts.front().name;
        return false;
    }
    if (const hipError_t status = hipMemset(p + bytes, 0, kReadPast); status != hipSuccess) {
        err = std::string("clearing a weight's padding: ") + hipGetErrorString(status);
        return false;
    }
    uint64_t at = 0;
    std::string held;   // the tensor decoded for the BF16 fallback
    std::vector<float> values;
    for (const Slice& s : parts) {
        const TensorRef* t = pack_.find(s.name);
        const uint64_t n = rb * (uint64_t) s.rows;
        if (as_is) {
            core::LoadItem it;
            it.file = file;
            it.off = t->offset + rb * (uint64_t) s.row0;
            it.bytes = n;
            it.dev = p + at;
            it.device = device_;
            reads.add(it);
        } else {
            if (held != s.name) {
                if (!host_f32(s.name, values, err)) return false;
                held = s.name;
            }
            std::vector<uint16_t> half((size_t) (s.rows * K));
            for (size_t i = 0; i < half.size(); ++i) half[i] = to_bf16(values[(size_t) (s.row0 * K) + i]);
            if (const hipError_t status = hipMemcpy(p + at, half.data(), n, hipMemcpyHostToDevice); status != hipSuccess) {
                err = std::string("uploading ") + s.name + ": " + hipGetErrorString(status);
                return false;
            }
        }
        at += n;
    }
    m = {p, rows, K, type};
    weight_bytes_ += bytes;
    return true;
}

bool Mistral5Model::bf16(const std::vector<Slice>& parts, int64_t K, int64_t zero_rows, Bf16& m, std::string& err) {
    std::vector<uint16_t> half;
    std::string held;
    std::vector<float> values;
    int64_t rows = 0;
    for (const Slice& s : parts) {
        if (held != s.name) {
            if (!host_f32(s.name, values, err)) return false;
            held = s.name;
        }
        if ((size_t) ((s.row0 + s.rows) * K) > values.size()) {
            err = s.name + " does not have the expected shape";
            return false;
        }
        for (int64_t i = s.row0 * K; i < (s.row0 + s.rows) * K; ++i) half.push_back(to_bf16(values[(size_t) i]));
        rows += s.rows;
    }
    rows += zero_rows;
    half.resize((size_t) (rows * K), 0);
    const float* p = upload(half.data(), half.size() * 2, err);
    if (!p) return false;
    m = {reinterpret_cast<const uint16_t*>(p), rows, K};
    weight_bytes_ += half.size() * 2;
    return true;
}

bool Mistral5Model::ports(const std::string& b, const char* port, Ports& p, std::string& err) {
    const std::string n = b + "hc_" + port;
    return (p.read = small(n + "_read.weight", kStreams, err)) && (p.write = small(n + "_write.weight", kStreams, err)) &&
           (p.mix = small(n + "_mix.weight", kStreams * kStreams, err));
}

bool Mistral5Model::sdsa(const std::string& b, core::LoadPlan& reads, int file, SdsaWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, qd = (int64_t) g.n_head * g.head_dim, hd = g.head_dim;
    const int64_t kw_rows = ((int64_t) g.idx_dim + g.idx_heads + 15) / 16 * 16;
    const int64_t head_rows = (g.idx_heads + 15) / 16 * 16;
    return dense({Slice{b + "attn_q.weight", 0, qd}, Slice{b + "attn_k.weight", 0, hd}, Slice{b + "attn_v.weight", 0, hd}}, E,
                 reads, file, w.qkv, err) &&
           dense(b + "attn_output.weight", E, qd, reads, file, w.out, err) &&
           dense(b + "indexer.attn_q_b.weight", (int64_t) g.idx_heads * g.idx_dim, E, reads, file, w.idx_q, err) &&
           bf16({Slice{b + "indexer.attn_k.weight", 0, g.idx_dim}}, E, kw_rows - g.idx_dim, w.idx_kw, err) &&
           bf16({Slice{b + "indexer.proj.weight", 0, g.idx_heads}}, E, head_rows - g.idx_heads, w.idx_head, err) &&
           (w.q_norm = small(b + "indexer.q_norm.weight", (uint64_t) E, err)) &&
           (w.q_norm_b = small(b + "indexer.q_norm.bias", (uint64_t) E, err)) &&
           (w.k_norm = small(b + "indexer.k_norm.weight", (uint64_t) g.idx_dim, err)) &&
           (w.k_norm_b = small(b + "indexer.k_norm.bias", (uint64_t) g.idx_dim, err));
}

// The GGUF stacks the DeltaProduct's keys, values and step weights by step, then head; the kernels read them by head,
// then step.  The rows are only reordered: every row is a whole quantized row of its own.
bool Mistral5Model::gdp(const std::string& b, core::LoadPlan& reads, int file, GdpWeights& d, std::string& err) {
    const Geometry& g = pack_.geo;
    const GdpShape& s = g.gdp;
    const int64_t E = g.n_embd, H = s.heads, n = s.n;
    std::vector<Slice> in{Slice{b + "attn_q.weight", 0, s.q_cols()}};
    for (int64_t h = 0; h < H; ++h)
        for (int64_t j = 0; j < n; ++j) in.push_back({b + "attn_k.weight", (j * H + h) * kGdpK, kGdpK});
    for (int64_t h = 0; h < H; ++h)
        for (int64_t j = 0; j < n; ++j) in.push_back({b + "attn_v.weight", (j * H + h) * kGdpV, kGdpV});
    in.push_back({b + "attn_gate.weight", 0, s.out_cols()});
    std::vector<Slice> ab{Slice{b + "ssm_alpha.weight", 0, H}};
    for (int64_t h = 0; h < H; ++h)
        for (int64_t j = 0; j < n; ++j) ab.push_back({b + "ssm_beta.weight", j * H + h, 1});
    if (!dense(in, E, reads, file, d.in, err) ||
        !dense(b + "attn_output.weight", E, s.out_cols(), reads, file, d.out, err) || !bf16(ab, E, 0, d.ab, err))
        return false;

    // the convolution's taps, a row per channel, in the same channel order
    const int64_t cc = s.conv_cols(), taps = s.conv;
    std::vector<float> conv, ordered;
    if (!host_f32(b + "ssm_conv1d.weight", conv, err)) return false;
    if ((int64_t) conv.size() != cc * taps) {
        err = b + "ssm_conv1d.weight does not hold " + std::to_string(cc * taps) + " values";
        return false;
    }
    ordered.reserve(conv.size());
    for (size_t i = 0; i + 1 < in.size(); ++i)   // every slice but the gate
        ordered.insert(ordered.end(), conv.begin() + (size_t) (ordered.size()),
                       conv.begin() + (size_t) (ordered.size()));
    ordered.clear();
    auto take = [&](int64_t row0, int64_t rows) {
        ordered.insert(ordered.end(), conv.begin() + row0 * taps, conv.begin() + (row0 + rows) * taps);
    };
    take(0, s.q_cols());
    for (int64_t h = 0; h < H; ++h)
        for (int64_t j = 0; j < n; ++j) take(s.q_cols() + (j * H + h) * kGdpK, kGdpK);
    for (int64_t h = 0; h < H; ++h)
        for (int64_t j = 0; j < n; ++j) take(s.q_cols() + s.k_cols() + (j * H + h) * kGdpV, kGdpV);

    // the decay: the GGUF's ssm_a is -exp(a_log)
    std::vector<float> a;
    if (!host_f32(b + "ssm_a.weight", a, err)) return false;
    if ((int64_t) a.size() != H) {
        err = b + "ssm_a.weight does not hold one value a head";
        return false;
    }
    for (float& v : a) {
        if (!(v < 0.f)) {
            err = b + "ssm_a.weight holds a value that is not negative";
            return false;
        }
        v = std::log(-v);
    }
    return (d.conv = upload(ordered.data(), ordered.size() * 4, err)) && (d.a_log = upload(a.data(), a.size() * 4, err)) &&
           (d.dt_bias = small(b + "ssm_dt.bias", (uint64_t) H, err)) &&
           (d.norm = small(b + "ssm_norm.weight", (uint64_t) s.out_cols(), err));
}

bool Mistral5Model::moe(const std::string& b, int layer, core::LoadPlan& reads, int file, MoeWeights& w, std::string& err) {
    const Geometry& g = pack_.geo;
    const int64_t E = g.n_embd, LT = g.n_latent;
    w.layer = layer;
    const TensorRef* up = pack_.find(b + "ffn_up_shexp.weight");
    const int64_t sf = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
    return (w.norm = small(b + "ffn_pre_exp_norm.weight", (uint64_t) E, err)) &&
           (w.bias = small(b + "exp_probs_b.bias", (uint64_t) g.n_expert, err)) &&
           (w.lat_norm = small(b + "ffn_routed_norm.weight", (uint64_t) LT, err)) &&
           bf16({Slice{b + "ffn_gate_inp.weight", 0, g.n_expert}}, E, 0, w.router, err) &&
           bf16({Slice{b + "ffn_latent_down.weight", 0, LT}}, E, 0, w.lat_down, err) &&
           bf16({Slice{b + "ffn_latent_up.weight", 0, E}}, LT, 0, w.lat_up, err) &&
           dense(b + "ffn_up_shexp.weight", sf, E, reads, file, w.sh_up, err) &&
           dense(b + "ffn_down_shexp.weight", E, sf, reads, file, w.sh_down, err);
}

// The token embedding: BF16 rows in mapped host memory, gathered by the card (in VRAM when host pinning fails).
bool Mistral5Model::embedding_table(std::string& err) {
    const Geometry& g = pack_.geo;
    std::vector<float> values;
    if (!host_f32("token_embd.weight", values, err)) return false;
    if (values.size() != (size_t) g.n_vocab * (size_t) g.n_embd) {
        err = "token_embd.weight is not [n_vocab][n_embd]";
        return false;
    }
    const size_t bytes = values.size() * 2;
    void* host = nullptr;
    hipError_t status = hipHostAlloc(&host, bytes, hipHostMallocMapped | hipHostMallocPortable);
    if (status == hipSuccess) {
        void* device = nullptr;
        status = hipHostGetDevicePointer(&device, host, 0);
        if (status == hipSuccess) {
            embd_host_ = static_cast<uint16_t*>(host);
            embd_dev_ = static_cast<uint16_t*>(device);
            for (size_t i = 0; i < values.size(); ++i) embd_host_[i] = to_bf16(values[i]);
            return true;
        }
        runtime::best_effort(hipHostFree(host), "freeing an unmappable embedding buffer");
        runtime::best_effort(status, "mapping the host embedding buffer");
    } else {
        runtime::best_effort(status, "allocating mapped embedding memory");
    }
    std::vector<uint16_t> half(values.size());
    for (size_t i = 0; i < values.size(); ++i) half[i] = to_bf16(values[i]);
    const float* p = upload(half.data(), bytes, err);
    embd_dev_ = reinterpret_cast<uint16_t*>(const_cast<float*>(p));
    return p != nullptr;
}

model::Result Mistral5Model::plan(const model::LoadRequest& req, core::LoadPlan& reads,
                                  std::vector<std::unique_ptr<model::ModelSession>>&) {
    if (req.paths.empty()) return {model::Status::Error, "mistral5: no model path"};
    std::string err;
    const std::string& path = req.paths.front();
    if (!open_pack(path, pack_, err)) return {model::Status::Error, "mistral5: " + err};
    path_ = path;
    flags_ = req;
    if (const hipError_t status = hipGetDevice(&device_); status != hipSuccess) {
        return {model::Status::Error, std::string("mistral5: hipGetDevice: ") + hipGetErrorString(status)};
    }
    kv_ = KvFmt::Bf16;
    const Geometry& g = pack_.geo;
    auto fail = [&](const std::string& e) { return model::Result{model::Status::Error, "mistral5: " + e}; };
    if (req.gpus.cards.size() > 1 && req.gpus.mode != program::GpuMode::Peer)
        return fail("a second card runs in --gpu-mode peer only");
    desc_.arch = "mistral5";
    desc_.n_layers = (int64_t) g.blocks.size();
    desc_.n_embd = g.n_embd;
    desc_.n_vocab = g.n_vocab;
    desc_.n_expert = g.n_expert;
    desc_.n_expert_used = g.n_used;
    desc_.n_ff_exp = g.n_ff_exp;
    desc_.n_expert_shared = 1;
    desc_.context_length = g.context_length;
    for (const ExpertLayer& e : pack_.experts) {
        desc_.expert_gate_up_type.push_back(e.gu_type);
        desc_.expert_down_type.push_back(e.d_type);
    }
    fd_ = platform::open_fd_utf8(path);
    if (fd_ < 0) return fail("cannot open " + path);
    const int file = reads.file_fd(fd_);
    const int64_t E = g.n_embd, V = g.n_vocab;

    if (!embedding_table(err) || !dense("output.weight", V, E, reads, file, head_, err) ||
        !(output_norm_ = small("output_norm.weight", (uint64_t) E, err)) ||
        !(readout_ = small("hc_head_read.weight", kStreams, err)))
        return fail(err);

    int n_gdp = 0, n_sdsa = 0;
    blocks_.assign(g.blocks.size(), BlockWeights{});
    for (size_t i = 0; i < g.blocks.size(); ++i) {
        BlockWeights& w = blocks_[i];
        w.b = g.blocks[i];
        const std::string b = "blk." + std::to_string(w.b.layer) + ".";
        auto S = [&](const std::string& n, uint64_t f) { return small(b + n, f, err); };
        if (w.b.kind == Kind::Mlp) {
            const TensorRef* up = pack_.find(b + "ffn_up.weight");
            const int64_t width = up && up->shape.size() == 2 ? (int64_t) up->shape[1] : 0;
            if (!(w.ffn_norm = S("ffn_norm.weight", (uint64_t) E)) || !ports(b, "ffn", w.ffn, err) ||
                !dense(b + "ffn_up.weight", width, E, reads, file, w.up, err) ||
                !dense(b + "ffn_down.weight", E, width, reads, file, w.down, err))
                return fail(err);
            continue;
        }
        if (!(w.attn_norm = S("attn_norm.weight", (uint64_t) E)) || !ports(b, "attn", w.attn, err)) return fail(err);
        if (w.b.kind == Kind::Gdp) {
            w.state = n_gdp++;
            if (!gdp(b, reads, file, w.gdp, err)) return fail(err);
        } else {
            w.state = n_sdsa++;
            if (!sdsa(b, reads, file, w.sdsa, err)) return fail(err);
        }
        if (w.b.moe >= 0) {
            if (!(w.ffn_norm = S("ffn_norm.weight", (uint64_t) E)) || !ports(b, "ffn", w.ffn, err) ||
                !(w.moe.read = S("hc_moe_read.weight", kStreams)) || !moe(b, w.b.moe, reads, file, w.moe, err))
                return fail(err);
        }
    }
    for (const ExpertLayer& el : pack_.experts)
        if (el.blob_bytes != (uint64_t) g.n_ff_exp * (g.n_latent / 32) * 17 + (uint64_t) g.n_latent * (g.n_ff_exp / 32) * 17)
            return fail("experts.layout: a blob is not an MXFP4 [up | down] expert of the geometry");

    // [vision] the encoder's weights in page-locked RAM; an encode borrows its buffers from the card's spare
    uint64_t vision_room = 0;
    if (req.vision) {
        if (!g.vision) {
            // text runs; a picture request is answered with "started without --vision"
            basalt::log::warn("basalt mistral5", "--vision: this engine has no encoder for the pack's projector yet; "
                              "images are off");
        } else {
            if (!vis_.stage(pack_, fd_, err)) return fail("vision: " + err);
            vision_room = vis_.region_bytes();
            basalt::log::info("basalt mistral5", "image encoder: %.2f GiB staged in page-locked RAM, a picture takes %.2f GiB of the card "
                              "while it is read", (double) vis_.weights_bytes() / (double) kGiB, (double) vision_room / (double) kGiB);
        }
    }

    // the context: what the weights leave, less the card's spare
    const int64_t want = req.max_context > 0 ? req.max_context : kDefaultContext;
    if (want < 1024 || (g.context_length > 0 && want > g.context_length))
        return fail("--max-context " + std::to_string(want) + " is outside 1,024 .. " + std::to_string(g.context_length));
    size_t free_b = 0, total_b = 0;
    if (const hipError_t status = basalt::core::gpu_mem_info(&free_b, &total_b); status != hipSuccess) {
        return fail(std::string("hipMemGetInfo: ") + hipGetErrorString(status));
    }
    // LoadRequest already contains the resolved reserve; this branch has no model-specific reserve policy helper.
    reserve_mib_ = std::max(req.vram_reserve_mib, 0);
    basalt::log::info("basalt mistral5", "VRAM reserve: %d MiB", reserve_mib_);
    // The reserve is the tier's floor: free beside the tier and the session's bytes for good.
    const uint64_t need = session_bytes(g, want, kv_, mtp_) + vision_room;
    const uint64_t reserve_bytes = (uint64_t) reserve_mib_ * kMiB;
    if (need > free_b || reserve_bytes > free_b - need)
        return fail("--max-context " + std::to_string(want) + " needs " + std::to_string(need >> 20) +
                    " MiB plus a " + std::to_string(reserve_mib_) + " MiB VRAM reserve, but only " +
                    std::to_string(free_b >> 20) + " MiB are available; lower --max-context or --vram-reserve-mib");
    ctx_ = want;
    if (!open_tier(req, need, free_b, reads, err)) return fail(err);
    uint64_t on_card = 0;
    for (const core::ExpertTier::CardSlots& c : tier_->slots_by_card()) on_card += c.bytes;
    const int layers = (int) pack_.experts.size();
    basalt::log::info("basalt mistral5", "weights: %.2f GiB on the card, experts (MXFP4) %.2f GiB on the cards (%lld of %d a layer), "
                      "%.2f GiB in RAM, embedding %.2f GiB in %s; context %lld, %s KV%s",
                      (double) weight_bytes_ / (double) kGiB, (double) on_card / (double) kGiB,
                      (long long) (tier_->gpu_slots() / layers), g.n_expert, (double) tier_->ram_bytes() / (double) kGiB,
                      (double) V * E * 2 / (double) kGiB, embd_host_ ? "RAM" : "VRAM", (long long) ctx_,
                      kv_ == KvFmt::Bf16 ? "bf16" : (kv_ == KvFmt::Fp8 ? "fp8" : "int8"), mtp_ ? (", MTP drafts " + std::to_string(drafts_)).c_str() : "");
    return {};
}

// The tier: copies of the experts on the card beside what the context needs (every expert in RAM where it holds them),
// which a long prompt and SLEEP give back.
bool Mistral5Model::open_tier(const model::LoadRequest& req, uint64_t need, uint64_t free_b, core::LoadPlan& reads,
                              std::string& err) {
    (void) free_b;
    const Geometry& g = pack_.geo;
    uint64_t slot = 0;
    for (const ExpertLayer& el : pack_.experts) slot = std::max(slot, (el.blob_bytes + 255) / 256 * 256);
    const int layers = (int) pack_.experts.size();
    stage_slot_ = slot;
    core::ExpertTierSpec s;
    s.area = "basalt mistral5";
    s.name = "mistral5";
    s.n_layers = layers;
    s.n_expert = g.n_expert;
    s.top_k = g.n_used;
    s.n_embd = g.n_latent;
    s.n_ff = g.n_ff_exp;
    for (const ExpertLayer& el : pack_.experts) {
        core::ExpertTierSpec::Layer lay;
        lay.gu_type = el.gu_type;
        lay.d_type = el.d_type;
        lay.offset = el.offset;
        lay.blob_bytes = el.blob_bytes;
        lay.relu2 = g.clamp;
        s.layers.push_back(lay);
    }
    s.path = req.paths.front();
    s.fd = fd_;
    s.range = pack_.experts_range;
    s.gpus = req.gpus;
    s.diag_tier_ram = req.diag_tier_ram;
    s.diag_tier_vram = req.diag_tier_vram;
    s.diag_tier_frozen = req.diag_tier_frozen;
    s.vram_reserve_mib = reserve_mib_;   // the floor the tier's copies never grow into
    s.peer_reserve_mib = req.peer_reserve_mib;
    s.expert_cache = req.expert_cache;
    s.resident_budget = req.resident_budget;
    s.pool_workers = req.pool_workers;
    s.pool_affinity = req.pool_affinity;
    s.pool_affinity_given = req.pool_affinity_given;
    s.expert_profile = req.expert_profile;
    s.lend_segment = 128ull << 20;   // a long prompt borrows part of the copies (PromptPath::begin)
    const hipError_t pin_status =
        hipHostAlloc((void**) &tier_rows_, (size_t) kMoePairs * g.n_latent * sizeof(float),
                     hipHostMallocMapped | hipHostMallocPortable);
    if (pin_status != hipSuccess) {
        tier_rows_ = nullptr;
        err = std::string("cannot pin the experts' host rows: ") + hipGetErrorString(pin_status);
        return false;
    }
    tier_ = std::make_unique<core::ExpertTier>(std::move(s));
    core::ExpertTier::Reserve res;
    res.copies = res.homes = res.beside_homes = need;
    if (!tier_->open(res, tier_rows_, reads, err)) return false;
    stage_experts_ = g.n_expert;
    return true;
}

model::Result Mistral5Model::attach(const model::LoadRequest& req, std::vector<std::unique_ptr<model::ModelSession>>& sessions) {
    std::string err;
    if (!tier_->attach(err) || !(experts_ = TierExperts::make(*this, *tier_, tier_rows_, err)))
        return {model::Status::Error, "mistral5: " + err};
    (void) req;
    auto s = make_session(*this, err);
    if (!s) return {model::Status::Error, "mistral5: " + err};
    sessions.push_back(std::move(s));
    for (auto& x : sessions)
        if (model::Result r = x->prepare(); !r.ok()) return r;
    return {};
}

}  // namespace basalt::models::mistral5
