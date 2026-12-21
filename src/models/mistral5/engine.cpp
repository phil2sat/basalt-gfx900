// src/models/mistral5/engine.cpp
#include "models/mistral5/engine.hpp"

#include "basalt/ggml/ggml.h"
#include "basalt/kernels/dense_ops.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/log.hpp"
// The fork's gfx900 kernels (built into libmodel_qwen4exp_kernels): the DeltaProduct's recurrence and its
// preprocessing, and the weighted RMS norm.  Their arithmetic is llama.cpp's pinned one.
#include "basalt/models/qwen4exp/kernels/native_gdn.hpp"
#include "basalt/models/qwen4exp/kernels/native_gdn_preprocess.hpp"
#include "basalt/models/qwen4exp/kernels/native_gr_norm.hpp"
#include "models/mistral5/kernels/ops.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <mutex>
#include <thread>

namespace basalt::models::mistral5 {
namespace {

constexpr int kF32 = 0, kF16 = 1, kBF16 = 30, kIQ2XXS = 16, kIQ2XS = 17;

bool ck(cudaError_t e, const char* what, std::string& err) {
    if (e == cudaSuccess) return false;
    err = std::string(what) + ": " + cudaGetErrorString(e);
    return true;
}

}  // namespace

Engine::~Engine() {
    if (scratch_) cudaFree(scratch_);
    if (aux_) cudaFree(aux_);
    if (gguf_dev_) cudaFree(gguf_dev_);
    if (stream_) cudaStreamDestroy((cudaStream_t) stream_);
}

Engine::TRef Engine::t(const std::string& name) const {
    const auto it = refs_.find(name);
    return it == refs_.end() ? TRef{} : it->second;
}

const float* Engine::f(const std::string& name) const {
    const auto it = f32_off_.find(name);
    if (it != f32_off_.end()) return (const float*) ((const char*) aux_ + it->second);
    const auto r = refs_.find(name);
    return r == refs_.end() ? nullptr : (const float*) r->second.ptr;
}

const uint8_t* Engine::blob_of(int64_t l, int64_t e) const {
    const ExpLayout& x = expl_[(size_t) l];
    if (x.bytes == 0) return nullptr;
    const uint64_t at = x.off + (uint64_t) e * x.bytes;
    if (!ram_experts_.empty()) {
        if (at + x.bytes > ram_experts_.size()) return nullptr;
        return ram_experts_.data() + at;
    }
    if (!map_) return nullptr;
    if (at + x.bytes > map_.size()) return nullptr;
    return map_.data() + at;
}

bool Engine::experts_open(std::string& err) {
    const Geometry& g = *g_;
    core::ModelSources srcs;
    core::model_sources(pack_->file, srcs);
    if (srcs.experts.empty()) {
        err = "the pack has no experts section";
        return false;
    }
    // the blob is [up rows | down rows] (no gate): the offsets come from the two row sizes
    expl_.assign((size_t) g.n_block, ExpLayout{});
    size_t max_blob = 0;
    for (int64_t l = 0; l < g.n_block; ++l) {
        if (pack_->blocks[(size_t) l].ffn != Ffn::Moe) continue;
        const ExpertLayer* e = reader_->expert_layer(l);
        if (!e) {
            err = "no experts.layout row for block " + std::to_string(l);
            return false;
        }
        ExpLayout x;
        x.up_type = e->gu_type;
        x.d_type = e->d_type;
        x.up_row = cpu::row_bytes_of(x.up_type, g.latent);
        x.d_row = cpu::row_bytes_of(x.d_type, g.n_ff_exp);
        x.up_off = 0;
        x.down_off = x.up_row * (size_t) g.n_ff_exp;
        x.bytes = x.down_off + x.d_row * (size_t) g.latent;
        x.off = e->offset;
        if (x.up_row == 0 || x.d_row == 0 || x.bytes != e->blob_bytes || x.off + x.bytes * (uint64_t) g.n_expert > srcs.experts.bytes) {
            err = "block " + std::to_string(l) + ": blob size " + std::to_string(x.bytes) + " != layout's " +
                  std::to_string(e->blob_bytes);
            return false;
        }
        expl_[(size_t) l] = x;
        max_blob = std::max(max_blob, x.bytes);
    }
    // the experts in system RAM (qwen4exp's default): the arena holds the whole section; the mmap is the
    // fallback when the machine cannot hold it
    const uint64_t need = srcs.experts.bytes + (4ull << 30);
    const uint64_t avail = basalt::platform::available_memory();
    if (avail == 0 || avail >= need) {
        const auto t0 = std::chrono::steady_clock::now();
        ram_experts_.resize((size_t) srcs.experts.bytes);
        const uint64_t chunk = 256ull << 20;
        std::vector<std::thread> th;
        const int nth = 4;
        std::atomic<uint64_t> next{0};
        std::string rerr;
        std::mutex rmu;
        for (int i = 0; i < nth; ++i) {
            th.emplace_back([&] {
                std::string e2;
                for (;;) {
                    const uint64_t off = next.fetch_add(chunk);
                    if (off >= srcs.experts.bytes) break;
                    const uint64_t n = std::min<uint64_t>(chunk, srcs.experts.bytes - off);
                    core::FileRange r(srcs.experts.path, srcs.experts.offset + off, n);
                    if (!core::read_range_at(r, 0, ram_experts_.data() + off, n, e2)) {
                        std::lock_guard<std::mutex> lk(rmu);
                        if (rerr.empty()) rerr = e2;
                        break;
                    }
                }
            });
        }
        for (auto& t : th) t.join();
        if (!rerr.empty()) {
            ram_experts_.clear();
            err = "the experts section cannot be read into RAM: " + rerr;
            return false;
        }
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        basalt::log::info("basalt mistral5", "experts: %.1f GiB in RAM (%.1f s, %.2f GiB/s)",
                          (double) srcs.experts.bytes / 1073741824.0, secs,
                          (double) srcs.experts.bytes / 1073741824.0 / (secs > 0 ? secs : 1.0));
    } else {
        basalt::log::info("basalt mistral5",
                          "experts: %.1f GiB, only %.1f GiB RAM available: the section is mapped (page cache)",
                          (double) srcs.experts.bytes / 1073741824.0, (double) avail / 1073741824.0);
        std::string merr;
        platform::MapOptions mo;
        mo.offset = srcs.experts.offset;
        mo.bytes = srcs.experts.bytes;
        auto mapped = platform::MappedFile::open_ro(srcs.experts.path, &merr, mo);
        if (!mapped) {
            err = "the experts section cannot be mapped: " + merr;
            return false;
        }
        map_ = std::move(*mapped);
    }

    // the VRAM slot cache from what the card has left after the weights
    size_t free_b = 0, total_b = 0;
    (void) cudaGetLastError();
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) return false;
    const size_t reserve = (size_t) 2048 << 20;
    int64_t slots = free_b > reserve ? (int64_t) ((free_b - reserve) / max_blob) : 0;
    if (slots > 0) {
        std::string xerr;
        if (!cache_.open(slots, g.n_block, g.n_expert, (int64_t) max_blob, xerr)) {
            basalt::log::warn("basalt mistral5", "experts: no VRAM cache (%s)", xerr.c_str());
            slots = 0;
        }
    }
    basalt::log::info("basalt mistral5", "experts: %lld VRAM slots of %.2f MiB (%.1f GiB), %lld experts over %d MoE blocks",
                      (long long) cache_.slots(), (double) max_blob / 1048576.0,
                      (double) cache_.bytes() / 1073741824.0, (long long) (g.n_block * g.n_expert), n_moe_blocks());
    return true;
}

bool Engine::upload(std::string& err) {
    const core::Json* tensors = pack_->file.meta().get("tensors");
    if (!tensors) {
        err = "no tensor table";
        return false;
    }
    const core::FileRange gguf = pack_->file.range("gguf");
    gguf_bytes_ = (size_t) gguf.bytes;
    if (ck(cudaMalloc(&gguf_dev_, gguf_bytes_), "cudaMalloc gguf", err)) return false;
    std::vector<uint8_t> buf;
    const uint64_t chunk = 64ull << 20;
    for (uint64_t off = 0; off < gguf.bytes; off += chunk) {
        const uint64_t n = std::min<uint64_t>(chunk, gguf.bytes - off);
        core::FileRange r(gguf.path, gguf.offset + off, n);
        if (!core::read_range(r, buf, err)) return false;
        if (ck(cudaMemcpy((char*) gguf_dev_ + off, buf.data(), (size_t) n, cudaMemcpyHostToDevice), "upload", err))
            return false;
    }
    // the gguf section lives in VRAM now: its file pages must not hold RAM (MemFree is what the serve's
    // start guard reads, and the experts' mapping needs the page cache)
    {
        const int fd = ::open(gguf.path.c_str(), O_RDONLY);
        if (fd >= 0) {
            basalt::platform::advise_dontneed(fd, gguf.offset, gguf.bytes);
            ::close(fd);
        }
    }
    for (const auto& [name, e] : tensors->members) {
        const core::Json* ty = e.get("type_id");
        const core::Json* off = e.get("offset");
        const core::Json* shape = e.get("shape");
        if (!ty || !off || !shape) continue;
        TRef r;
        r.type = (int) ty->i64();
        r.ptr = (const char*) gguf_dev_ + (uint64_t) off->i64();
        r.ne0 = shape->items.size() > 0 ? shape->items[0].i64() : 1;
        r.ne1 = shape->items.size() > 1 ? shape->items[1].i64() : 1;
        refs_[name] = r;
    }

    // f32 copies of the file's 16-bit and 2-bit parameter tensors: compute is f32 only, and the fork's GPU dots
    // have no 2-bit kernel (the indexer's 4-row projection).
    std::vector<std::string> convert;
    size_t aux_bytes = 0;
    for (const auto& [name, r] : refs_) {
        if (!(r.type == kF16 || r.type == kBF16 || r.type == kIQ2XXS || r.type == kIQ2XS)) continue;
        const size_t rb = cpu::row_bytes_of(r.type, r.ne0);
        if (rb == 0) {
            err = "tensor " + name + ": no row size for type " + std::to_string(r.type);
            return false;
        }
        f32_off_[name] = aux_bytes;
        aux_bytes += (size_t) r.ne0 * (size_t) r.ne1 * 4;
        aux_bytes = (aux_bytes + 255) / 256 * 256;
        convert.push_back(name);
    }
    if (aux_bytes > 0 && ck(cudaMalloc(&aux_, aux_bytes), "cudaMalloc aux", err)) return false;
    for (const std::string& name : convert) {
        const TRef r = refs_[name];
        const size_t rb = cpu::row_bytes_of(r.type, r.ne0);
        std::vector<uint8_t> raw(rb * (size_t) r.ne1);
        if (ck(cudaMemcpy(raw.data(), r.ptr, raw.size(), cudaMemcpyDeviceToHost), "aux read", err)) return false;
        Tensor tmp;
        tmp.type = r.type;
        tmp.ne[0] = r.ne0;
        tmp.ne[1] = r.ne1;
        tmp.ne[2] = tmp.ne[3] = 1;
        tmp.bytes = std::move(raw);
        cpu::Mat m;
        if (!cpu::as_mat(tmp, m, err)) return false;
        std::vector<float> out;
        if (!cpu::to_f32(m, out, err)) return false;
        float* dst = (float*) ((char*) aux_ + f32_off_[name]);
        if (ck(cudaMemcpy(dst, out.data(), (size_t) r.ne0 * (size_t) r.ne1 * 4, cudaMemcpyHostToDevice), "aux up",
               err))
            return false;
    }
    return true;
}

bool Engine::open(Pack& pack, TensorReader& reader, std::string& err) {
    pack_ = &pack;
    g_ = &pack.g;
    reader_ = &reader;
    if (ck(cudaStreamCreateWithFlags((cudaStream_t*) &stream_, cudaStreamNonBlocking), "stream", err)) return false;
    if (!upload(err)) return false;

    const Geometry& g = *g_;
    const int64_t E = g.n_embd;
    gdp_slot_.assign((size_t) g.n_block, -1);
    attn_slot_.assign((size_t) g.n_block, -1);
    for (int64_t l = 0; l < g.n_block; ++l) {
        if (pack.blocks[(size_t) l].mixer == Mixer::Gdp) gdp_slot_[(size_t) l] = n_gdp_++;
        else attn_slot_[(size_t) l] = n_attn_++;
        if (pack.blocks[(size_t) l].ffn == Ffn::Moe) ++n_moe_;
    }

    const size_t scratch_bytes = (size_t) 48 << 20;
    if (ck(cudaMalloc(&scratch_, scratch_bytes), "cudaMalloc scratch", err)) return false;
    char* b = (char*) scratch_;
    size_t off = 0;
    auto take = [&](size_t n) -> float* {
        off = (off + 255) / 256 * 256;
        float* p = (float*) (b + off);
        off += n;
        return p;
    };
    const int64_t C = g.gdp_head * (g.gdp_d + g.gdp_r * (g.gdp_d + g.gdp_v));
    d_emb_ = (float*) take((size_t) E * 4);
    d_cur_ = (float*) take((size_t) E * 4);
    d_sum_ = (float*) take((size_t) E * 4);
    d_shortcut_ = (float*) take((size_t) E * 4);
    d_update_ = (float*) take((size_t) E * 4);
    d_qkv_ = (float*) take((size_t) C * 4);
    d_mixed_ = (float*) take((size_t) C * 4);
    d_vpad_ = (float*) take((size_t) g.gdp_r * g.gdp_head * g.gdp_d * 4);
    d_beta_ = (float*) take((size_t) g.gdp_head * g.gdp_r * 4);
    d_alpha_ = (float*) take((size_t) g.gdp_head * 4);
    d_gate_ = (float*) take((size_t) g.gdp_head * 4);
    const size_t zero_floats = std::max<size_t>((size_t) g.gdp_head * g.gdp_d, (size_t) g.gdp_head);
    d_zeros_ = (float*) take(zero_floats * 4);
    cudaMemset(d_zeros_, 0, zero_floats * 4);
    d_gdpout_ = (float*) take((size_t) g.gdp_head * g.gdp_d * 4);
    d_gated_ = (float*) take((size_t) g.gdp_head * g.gdp_v * 4);
    d_qv_ = (float*) take((size_t) g.n_head * g.head_dim * 4);
    d_attn_ = (float*) take((size_t) g.n_head * g.head_dim * 4);
    d_krow_ = (float*) take((size_t) g.head_dim * 4);
    d_vrow_ = (float*) take((size_t) g.head_dim * 4);
    d_kw_ = (float*) take((size_t) g.idx_dim * 4);
    d_ki_ = (float*) take((size_t) g.idx_dim * 4);
    d_qidx_ = (float*) take((size_t) g.idx_head * g.idx_dim * 4);
    d_wraw_ = (float*) take((size_t) g.idx_head * 4);
    d_scores_ = (float*) take((size_t) 1048576 * 4);
    d_ids_ = (int32_t*) take((size_t) 1048576 * 4);
    d_ffn_ = (float*) take((size_t) std::max<int64_t>(g.n_ff_dense, g.n_ff_exp) * 4);
    d_ffn2_ = (float*) take((size_t) std::max<int64_t>(g.n_ff_dense, g.n_ff_exp) * 4);
    d_latent_ = (float*) take((size_t) g.latent * 4);
    d_comb_ = (float*) take((size_t) g.latent * 4);
    d_rlogit_ = (float*) take((size_t) g.n_expert * 4);
    d_rids_ = (int32_t*) take((size_t) g.n_expert_used * 4);
    d_rw_ = (float*) take((size_t) g.n_expert_used * 4);
    d_hidden_ = (float*) take((size_t) E * 4);
    d_logits_ = (float*) take((size_t) g.n_vocab * 4);
    d_xq_ = take((size_t) ((g.n_ff_dense / 32 + 1) * 36));
    d_xq2_ = take((size_t) ((std::max<int64_t>(g.n_ff_exp, g.n_ff_dense) / 32 + 1) * 36));

    h_latent_.assign((size_t) g.latent, 0.f);
    h_comb_.assign((size_t) g.latent, 0.f);
    h_w_.assign((size_t) g.n_expert_used, 0.f);
    h_ids_.assign((size_t) g.n_expert_used, 0);
    h_emb_.assign((size_t) E, 0.f);
    h_buf_.assign((size_t) std::max<int64_t>(g.n_ff_exp, E), 0.f);
    h_scores_.assign(1 << 20, 0.f);
    h_sel_.assign((size_t) g.idx_topk, 0);
    d_yexp_ = (float*) take((size_t) g.latent * 4);
    return experts_open(err);
}

int64_t Engine::kv_cache_bytes() const {
    const Geometry& g = *g_;
    return (int64_t) n_attn_ * (int64_t) 32768 * (int64_t) (2 * g.head_dim + g.idx_dim) * 4;   // per 32k cells
}

bool Engine::load_profile(const std::string& path, std::string& err) {
    if (path.empty() || !cache_.valid()) return true;
    std::vector<std::pair<int32_t, int32_t>> ranked;
    int64_t slots = 0;
    core::FileRange r(path, 0, 0);
    if (!core::read_expert_profile(r, g_->n_block, g_->n_expert, ranked, slots, err)) return false;
    int64_t filled = 0;
    for (const auto& [l, e] : ranked) {
        if (filled >= cache_.slots()) break;
        if (expl_[(size_t) l].bytes == 0) continue;
        if (cache_.slot_of(l, e) >= 0) continue;
        const int32_t slot = cache_.admit(l, e);
        if (slot < 0) break;
        const uint8_t* blob = blob_of(l, e);
        if (!blob) continue;
        std::string ferr;
        if (!cache_.fill_slot_blocking(slot, blob, ferr)) {
            err = ferr;
            return false;
        }
        ++filled;
    }
    basalt::log::info("basalt mistral5", "experts: %lld of %lld VRAM slots placed from %s (%zu pairs ranked)",
                      (long long) filled, (long long) cache_.slots(), path.c_str(), ranked.size());
    return true;
}

size_t Engine::fixed_bytes() const {
    const Geometry& g = *g_;
    const int64_t C = g.gdp_head * (g.gdp_d + g.gdp_r * (g.gdp_d + g.gdp_v));
    size_t n = (size_t) g.n_stream * g.n_embd;
    n += (size_t) n_gdp_ * ((size_t) C * (g.gdp_conv - 1) + (size_t) g.gdp_head * g.gdp_d * g.gdp_d);
    return n * 4 + 4096;   // the block's alignment padding is inside the prefix
}

size_t Engine::kv_row_bytes() const {
    const Geometry& g = *g_;
    return (size_t) n_attn_ * (size_t) (2 * g.head_dim + g.idx_dim) * 4;
}

size_t Engine::session_bytes(int64_t max_ctx) const {
    const Geometry& g = *g_;
    const int64_t C = g.gdp_head * (g.gdp_d + g.gdp_r * (g.gdp_d + g.gdp_v));
    size_t n = (size_t) g.n_stream * g.n_embd;
    n += (size_t) n_gdp_ * ((size_t) C * (g.gdp_conv - 1) + (size_t) g.gdp_head * g.gdp_d * g.gdp_d);
    n += (size_t) n_attn_ * (size_t) max_ctx * (size_t) (2 * g.head_dim + g.idx_dim);
    return n * 4 + 4096;
}

bool Engine::session_new(SessionState& s, int64_t max_ctx, std::string& err) const {
    const Geometry& g = *g_;
    const size_t bytes = session_bytes(max_ctx);
    if (ck(cudaMalloc(&s.streams, bytes), "cudaMalloc session", err)) return false;
    char* b = (char*) s.streams;
    size_t off = 0;
    auto take = [&](size_t n) -> float* {
        off = (off + 255) / 256 * 256;
        float* p = (float*) (b + off);
        off += n;
        return p;
    };
    const int64_t C = g.gdp_head * (g.gdp_d + g.gdp_r * (g.gdp_d + g.gdp_v));
    s.max_ctx = max_ctx;
    (void) take((size_t) g.n_stream * g.n_embd * 4);
    s.conv = take((size_t) n_gdp_ * (size_t) C * (g.gdp_conv - 1) * 4);
    s.gdn = take((size_t) n_gdp_ * (size_t) g.gdp_head * g.gdp_d * g.gdp_d * 4);
    s.kcache = take((size_t) n_attn_ * (size_t) max_ctx * (size_t) g.head_dim * 4);
    s.vcache = take((size_t) n_attn_ * (size_t) max_ctx * (size_t) g.head_dim * 4);
    s.idxk = take((size_t) n_attn_ * (size_t) max_ctx * (size_t) g.idx_dim * 4);
    return session_zero(s, err);
}

void Engine::session_free(SessionState& s) const {
    if (s.streams) cudaFree(s.streams);
    s = SessionState{};
}

bool Engine::session_zero(SessionState& s, std::string& err) const {
    return !ck(cudaMemsetAsync(s.streams, 0, session_bytes(s.max_ctx), (cudaStream_t) stream_), "session zero", err);
}

bool Engine::embed_row(int32_t tok, std::string& err) {
    const TRef r = t("token_embd.weight");
    if (!r.ptr) {
        err = "no token_embd.weight";
        return false;
    }
    const size_t rb = cpu::row_bytes_of(r.type, r.ne0);
    if (rb == 0 || rb > (1u << 20)) {
        err = "token_embd row size " + std::to_string(rb);
        return false;
    }
    h_raw_.resize(rb);
    if (ck(cudaMemcpy(h_raw_.data(), (const char*) r.ptr + (size_t) tok * rb, rb, cudaMemcpyDeviceToHost), "emb",
           err))
        return false;
    if (r.type == kF32) {
        std::memcpy(h_emb_.data(), h_raw_.data(), (size_t) r.ne0 * 4);
    } else {
        const ggml_type_traits* tr = ggml_get_type_traits((ggml_type) r.type);
        if (!tr || !tr->to_float) {
            err = "no dequantizer for token_embd";
            return false;
        }
        tr->to_float(h_raw_.data(), h_emb_.data(), r.ne0);
    }
    return !ck(cudaMemcpyAsync(d_emb_, h_emb_.data(), (size_t) r.ne0 * 4, cudaMemcpyHostToDevice,
                               (cudaStream_t) stream_), "emb h2d", err);
}

void Engine::proj(const std::string& name, const float* xq, float* y, int64_t n_out, std::string& err) const {
    const TRef r = t(name);
    if (!r.ptr) {
        err = "no tensor " + name;
        return;
    }
    kernels::native_mmvq(r.type, r.ptr, xq, y, (int) r.ne0, (int) n_out, 1, stream_);
}

void Engine::proj_from(const std::string& name, const float* x, float* y, int64_t n_in, int64_t n_out,
                       std::string& err) {
    kernels::native_quantize_q8_1(x, d_xq_, (int) n_in, 1, stream_);
    proj(name, d_xq_, y, n_out, err);
}

bool Engine::gdp_(SessionState& s, int64_t l, int64_t slot, const float* x, float* update, std::string& err) {
    const Geometry& g = *g_;
    const std::string pre = "blk." + std::to_string(l) + ".";
    const int64_t h = g.gdp_head, d = g.gdp_d, v = g.gdp_v, r = g.gdp_r, E = g.n_embd;
    const int64_t C = h * (d + r * (d + v));
    auto S = (cudaStream_t) stream_;

    kernels::native_quantize_q8_1(x, d_xq_, (int) E, 1, stream_);
    proj(pre + "attn_q.weight", d_xq_, d_qkv_, h * d, err);
    proj(pre + "attn_k.weight", d_xq_, d_qkv_ + h * d, h * d * r, err);
    proj(pre + "attn_v.weight", d_xq_, d_qkv_ + h * d * (1 + r), h * v * r, err);
    proj(pre + "ssm_beta.weight", d_xq_, d_beta_, h * r, err);
    proj(pre + "ssm_alpha.weight", d_xq_, d_alpha_, h, err);
    proj(pre + "attn_gate.weight", d_xq_, d_gated_, h * v, err);
    if (!err.empty()) return false;

    // 4-tap conv with the carried history, then SiLU
    const float* cw = f(pre + "ssm_conv1d.weight");
    if (!cw) {
        err = "no " + pre + "ssm_conv1d.weight";
        return false;
    }
    float* history = s.conv + (size_t) slot * (size_t) C * 3;
    kernels::native_gdn_conv_silu(history, d_qkv_, cw, d_ffn_, d_mixed_, C, 4, stream_);

    // q (one step), k (r steps): L2-normalised per head; v: padded to d
    kernels::native_gdn_l2_norm(d_mixed_, h, d, 1e-6f, stream_);
    kernels::native_gdn_l2_norm(d_mixed_ + h * d, h * r, d, 1e-6f, stream_);
    gdp_pad_v(d_vpad_, d_mixed_ + h * d * (1 + r), r, h, v, d, stream_);
    kernels::native_gdn_beta_gate(d_beta_, h * r, stream_);
    kernels::native_gdn_gate(d_alpha_, f(pre + "ssm_dt.bias"), f(pre + "ssm_a.weight"), d_gate_, h, stream_);

    // r recurrence steps over the layer's state; decay at step 0, the read at step r-1 (q is zero before)
    float* state = s.gdn + (size_t) slot * (size_t) h * d * d;
    const kernels::GdnShapes shapes{d, h, h};
    for (int64_t step = 0; step < r; ++step) {
        const float* q_step = step == r - 1 ? d_mixed_ : d_zeros_;
        const float* gate_step = step == 0 ? d_gate_ : d_zeros_;
        kernels::native_gdn_step(state, q_step, d_mixed_ + h * d + step * h * d, d_vpad_ + step * h * d,
                                 gate_step, d_beta_ + step * h, d_gdpout_, shapes, stream_);
    }
    gdp_take_v(d_ffn_, d_gdpout_, h, v, d, stream_);
    gdp_out_norm(d_ffn_, d_gated_, f(pre + "ssm_norm.weight"), d_ffn2_, h, v, g.rms_eps, stream_);
    proj_from(pre + "attn_output.weight", d_ffn2_, update, h * v, E, err);
    (void) S;
    return err.empty();
}

bool Engine::sdsa_(SessionState& s, int64_t l, int64_t slot, int64_t pos, const float* x, float* update,
                   std::string& err) {
    const Geometry& g = *g_;
    const std::string pre = "blk." + std::to_string(l) + ".";
    const int64_t E = g.n_embd, hd = g.head_dim, nh = g.n_head;
    auto S = (cudaStream_t) stream_;

    kernels::native_quantize_q8_1(x, d_xq_, (int) E, 1, stream_);
    proj(pre + "attn_q.weight", d_xq_, d_qv_, nh * hd, err);
    proj(pre + "attn_k.weight", d_xq_, d_krow_, hd, err);
    proj(pre + "attn_v.weight", d_xq_, d_vrow_, hd, err);
    proj(pre + "indexer.attn_k.weight", d_xq_, d_kw_, g.idx_dim, err);
    if (!err.empty()) return false;

    float* kc = s.kcache + ((size_t) slot * (size_t) s.max_ctx) * (size_t) hd;
    float* vc = s.vcache + ((size_t) slot * (size_t) s.max_ctx) * (size_t) hd;
    float* ik = s.idxk + ((size_t) slot * (size_t) s.max_ctx) * (size_t) g.idx_dim;
    cudaMemcpyAsync(kc + (size_t) pos * hd, d_krow_, (size_t) hd * 4, cudaMemcpyDeviceToDevice, S);
    cudaMemcpyAsync(vc + (size_t) pos * hd, d_vrow_, (size_t) hd * 4, cudaMemcpyDeviceToDevice, S);
    layernorm(d_kw_, f(pre + "indexer.k_norm.weight"), f(pre + "indexer.k_norm.bias"), d_ki_, 1, g.idx_dim,
              g.idx_eps, stream_);
    cudaMemcpyAsync(ik + (size_t) pos * g.idx_dim, d_ki_, (size_t) g.idx_dim * 4, cudaMemcpyDeviceToDevice, S);

    const int64_t n_kv = pos + 1;
    const int32_t* ids = nullptr;
    int64_t n_ids = 0;
    if (n_kv > g.idx_topk) {
        // the indexer's query: LayerNorm(x) then attn_q_b; the 4 head weights; the scores; the top-2048
        layernorm(x, f(pre + "indexer.q_norm.weight"), f(pre + "indexer.q_norm.bias"), d_sum_, 1, E, g.idx_eps,
                  stream_);
        proj_from(pre + "indexer.attn_q_b.weight", d_sum_, d_qidx_, E, g.idx_head * g.idx_dim, err);
        kernels::f32_rows_dot(d_sum_, f(pre + "indexer.proj.weight"), d_wraw_, 1, g.idx_head, E, stream_);
        if (!err.empty()) return false;
        cudaMemsetAsync(d_scores_, 0, (size_t) n_kv * 4, S);
        indexer_scores(d_qidx_, d_wraw_, ik, n_kv, (int) g.idx_head, (int) g.idx_dim,
                       1.f / std::sqrt((float) (g.idx_head * g.idx_dim)), d_scores_, stream_);
        cudaMemcpyAsync(h_scores_.data(), d_scores_, (size_t) n_kv * 4, cudaMemcpyDeviceToHost, S);
        if (ck(cudaStreamSynchronize(S), "indexer sync", err)) return false;
        std::vector<int32_t> order((size_t) n_kv);
        for (int64_t j = 0; j < n_kv; ++j) order[(size_t) j] = (int32_t) j;
        std::partial_sort(order.begin(), order.begin() + g.idx_topk, order.end(),
                          [&](int32_t a, int32_t b) {
                              const float sa = h_scores_[(size_t) a], sb = h_scores_[(size_t) b];
                              return sa != sb ? sa > sb : a < b;
                          });
        h_sel_.assign(order.begin(), order.begin() + g.idx_topk);
        std::sort(h_sel_.begin(), h_sel_.end());
        cudaMemcpyAsync(d_ids_, h_sel_.data(), h_sel_.size() * 4, cudaMemcpyHostToDevice, S);
        ids = d_ids_;
        n_ids = g.idx_topk;
    }
    sdsa_attend(d_qv_, kc, vc, n_kv, ids, n_ids, d_attn_, (int) nh, (int) hd, 1.f / std::sqrt((float) hd), stream_);
    proj_from(pre + "attn_output.weight", d_attn_, update, nh * hd, E, err);
    return err.empty();
}

bool Engine::moe_(int64_t l, const float* x, const float* shortcut, float* update, std::string& err) {
    const Geometry& g = *g_;
    const std::string pre = "blk." + std::to_string(l) + ".";
    const int64_t E = g.n_embd, L = g.latent, F = g.n_ff_exp;
    auto S = (cudaStream_t) stream_;

    kernels::f32_rows_dot(shortcut, f(pre + "ffn_gate_inp.weight"), d_rlogit_, 1, g.n_expert, E, stream_);
    router_sigmoid_topk(d_rlogit_, f(pre + "exp_probs_b.bias"), d_rids_, d_rw_, (int) g.n_expert,
                        (int) g.n_expert_used, g.expert_scale, stream_);
    proj_from(pre + "ffn_latent_down.weight", shortcut, d_latent_, E, L, err);
    if (!err.empty()) return false;

    // the routed experts run on the CPU (their blobs are IQ2_XXS/IQ2_XS)
    cudaMemcpyAsync(h_latent_.data(), d_latent_, (size_t) L * 4, cudaMemcpyDeviceToHost, S);
    cudaMemcpyAsync(h_ids_.data(), d_rids_, (size_t) g.n_expert_used * 4, cudaMemcpyDeviceToHost, S);
    cudaMemcpyAsync(h_w_.data(), d_rw_, (size_t) g.n_expert_used * 4, cudaMemcpyDeviceToHost, S);
    if (ck(cudaStreamSynchronize(S), "moe sync", err)) return false;

    cudaMemsetAsync(d_comb_, 0, (size_t) L * 4, S);
    struct Hit { int32_t slot; float w; };
    struct Miss { const uint8_t* blob; float w; };
    std::vector<Hit> hits;
    std::vector<Miss> misses;
    for (int64_t j = 0; j < g.n_expert_used; ++j) {
        const int64_t e = h_ids_[(size_t) j];
        const float wj = h_w_[(size_t) j];
        ++lookups_;
        int32_t slot = cache_.valid() ? cache_.slot_of(l, e) : -1;
        if (slot < 0) {
            const uint8_t* blob = blob_of(l, e);
            if (!blob) {
                err = "mistral5: no blob for block " + std::to_string(l) + " expert " + std::to_string(e);
                return false;
            }
            if (cache_.valid()) {
                const int32_t ns = cache_.admit(l, e);
                std::string ferr;
                if (ns >= 0 && cache_.fill_slot_blocking(ns, blob, ferr)) slot = ns;
            }
            if (slot < 0) {
                ++misses_;
                misses.push_back({blob, wj});
                continue;
            }
        }
        ++hits_;
        hits.push_back({slot, wj});
    }
    const ExpLayout& xl = expl_[(size_t) l];
    if (!hits.empty()) {
        kernels::quantize_q8_1_rows(d_latent_, 1, L, d_xq_, stream_);
        for (const Hit& hh : hits) {
            const uint8_t* dev = cache_.device_slot(hh.slot);
            kernels::iq_mmvq(xl.up_type, dev + xl.up_off, d_xq_, d_ffn_, (int) L, (int) F, 1, S);
            relu2(d_ffn_, d_ffn2_, F, g.relu_cap, S);
            kernels::quantize_q8_1_rows(d_ffn2_, 1, F, d_xq2_, stream_);
            kernels::iq_mmvq(xl.d_type, dev + xl.down_off, d_xq2_, d_yexp_, (int) F, (int) L, 1, S);
            add_scaled(d_comb_, d_yexp_, hh.w, L, S);
        }
    }
    if (!misses.empty()) {
        std::vector<std::vector<float>> outs(misses.size(), std::vector<float>((size_t) L, 0.f));
        std::vector<std::thread> th;
        th.reserve(misses.size());
        for (size_t m = 0; m < misses.size(); ++m) {
            th.emplace_back([&, m] {
                const Miss& ms = misses[m];
                cpu::Mat up, down;
                up.data = ms.blob + xl.up_off;
                up.type = xl.up_type;
                up.ne0 = L;
                up.ne1 = F;
                up.row_bytes = xl.up_row;
                down.data = ms.blob + xl.down_off;
                down.type = xl.d_type;
                down.ne0 = F;
                down.ne1 = L;
                down.row_bytes = xl.d_row;
                std::vector<float> hb((size_t) F, 0.f);
                std::string e2;
                if (!cpu::gemm(up, h_latent_.data(), 1, hb.data(), e2)) return;
                for (int64_t i = 0; i < F; ++i) {
                    const float y = 16.f * std::tanh(hb[(size_t) i] / 16.f);
                    const float z = y > 0.f ? y : 0.f;
                    hb[(size_t) i] = z * z;
                }
                cpu::gemm(down, hb.data(), 1, outs[m].data(), e2);
            });
        }
        for (auto& t : th) t.join();
        std::fill(h_comb_.begin(), h_comb_.end(), 0.f);
        for (size_t m = 0; m < misses.size(); ++m)
            for (int64_t i = 0; i < L; ++i) h_comb_[(size_t) i] += misses[m].w * outs[m][(size_t) i];
        if (ck(cudaMemcpyAsync(d_yexp_, h_comb_.data(), (size_t) L * 4, cudaMemcpyHostToDevice, S), "moe h2d", err))
            return false;
        kernels::add_inplace(d_comb_, d_yexp_, L, S);
    }
    kernels::native_gr_rms_norm_weighted(d_comb_, f(pre + "ffn_routed_norm.weight"), d_latent_, (int) L, 1,
                                         g.rms_eps, stream_);
    proj_from(pre + "ffn_latent_up.weight", d_latent_, update, L, E, err);
    if (!err.empty()) return false;
    // the shared expert runs on the FFN read (not the shortcut)
    proj_from(pre + "ffn_up_shexp.weight", x, d_ffn_, E, F, err);
    if (!err.empty()) return false;
    relu2(d_ffn_, d_ffn2_, F, g.relu_cap, stream_);
    proj_from(pre + "ffn_down_shexp.weight", d_ffn2_, d_ffn_, F, E, err);
    if (!err.empty()) return false;
    kernels::add_inplace(update, d_ffn_, E, stream_);
    return true;
}

bool Engine::dense_mlp_(int64_t l, const float* x, float* update, std::string& err) {
    const Geometry& g = *g_;
    const std::string pre = "blk." + std::to_string(l) + ".";
    proj_from(pre + "ffn_up.weight", x, d_ffn_, g.n_embd, g.n_ff_dense, err);
    if (!err.empty()) return false;
    relu2(d_ffn_, d_ffn2_, g.n_ff_dense, g.relu_cap, stream_);
    proj_from(pre + "ffn_down.weight", d_ffn2_, update, g.n_ff_dense, g.n_embd, err);
    return err.empty();
}

bool Engine::token(SessionState& s, int32_t tok, int64_t pos, bool want_logits, std::string& err) {
    const Geometry& g = *g_;
    const int64_t E = g.n_embd, ns = g.n_stream;
    auto S = (cudaStream_t) stream_;
    if (!embed_row(tok, err)) return false;
    for (int64_t i = 0; i < ns; ++i)
        cudaMemcpyAsync(s.streams + i * E, d_emb_, (size_t) E * 4, cudaMemcpyDeviceToDevice, S);

    for (int64_t l = 0; l < g.n_block; ++l) {
        const Block& b = pack_->blocks[(size_t) l];
        const std::string pre = "blk." + std::to_string(l) + ".";
        stream_read(d_sum_, s.streams, f(pre + "hc_attn_read.weight"), E, (int) ns, stream_);
        kernels::native_gr_rms_norm_weighted(d_sum_, f(pre + "attn_norm.weight"), d_cur_, (int) E, 1, g.rms_eps,
                                            stream_);
        if (b.ffn == Ffn::Moe) {
            stream_read(d_sum_, s.streams, f(pre + "hc_moe_read.weight"), E, (int) ns, stream_);
            kernels::native_gr_rms_norm_weighted(d_sum_, f(pre + "ffn_pre_exp_norm.weight"), d_shortcut_, (int) E, 1,
                                                g.rms_eps, stream_);
        }
        if (b.mixer == Mixer::Gdp) {
            if (!gdp_(s, l, gdp_slot_[(size_t) l], d_cur_, d_update_, err)) return false;
        } else {
            if (!sdsa_(s, l, attn_slot_[(size_t) l], pos, d_cur_, d_update_, err)) return false;
        }
        stream_write(s.streams, f(pre + "hc_attn_mix.weight"), f(pre + "hc_attn_write.weight"), d_update_, E,
                     (int) ns, stream_);
        if (b.ffn != Ffn::None) {
            stream_read(d_sum_, s.streams, f(pre + "hc_ffn_read.weight"), E, (int) ns, stream_);
            kernels::native_gr_rms_norm_weighted(d_sum_, f(pre + "ffn_norm.weight"), d_cur_, (int) E, 1, g.rms_eps,
                                                stream_);
            if (b.ffn == Ffn::Moe) {
                if (!moe_(l, d_cur_, d_shortcut_, d_update_, err)) return false;
            } else {
                if (!dense_mlp_(l, d_cur_, d_update_, err)) return false;
            }
            stream_write(s.streams, f(pre + "hc_ffn_mix.weight"), f(pre + "hc_ffn_write.weight"), d_update_, E,
                         (int) ns, stream_);
        }
    }
    if (!want_logits) return true;
    stream_read(d_sum_, s.streams, f("hc_head_read.weight"), E, (int) ns, stream_);
    kernels::native_gr_rms_norm_weighted(d_sum_, f("output_norm.weight"), d_hidden_, (int) E, 1, g.rms_eps, stream_);
    proj_from("output.weight", d_hidden_, d_logits_, E, g.n_vocab, err);
    return err.empty();
}

bool Engine::copy_logits(float* out, int64_t n, std::string& err) const {
    const int64_t m = std::min(n, g_->n_vocab);
    return !ck(cudaMemcpyAsync(out, d_logits_, (size_t) m * 4, cudaMemcpyDeviceToHost, (cudaStream_t) stream_), "logits",
               err) &&
           !ck(cudaStreamSynchronize((cudaStream_t) stream_), "logits sync", err);
}

}  // namespace basalt::models::mistral5
