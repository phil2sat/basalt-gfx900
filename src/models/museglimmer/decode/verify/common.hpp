#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/bf16_gemv.hpp"

#include "basalt/models/museglimmer/decode/verify.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/models/museglimmer/kernels/qsa.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>

namespace basalt::models::museglimmer::core::verify_detail {

constexpr float EPS = 1e-6f;
using Clock = std::chrono::steady_clock;
inline double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

struct Bump {
    uint8_t* base = nullptr;
    uint64_t used = 0;
    template <typename T> T* take(uint64_t n) {
        T* p = base ? (T*) (base + used) : nullptr;
        used += (n * sizeof(T) + 255) & ~255ull;
        return p;
    }
};

inline bool mapped(size_t bytes, void** h, void** d) {
    if (bytes == 0) bytes = 4;   // a dense model's per-expert rows: a null mapping has no device pointer
    if (hipHostMalloc(h, bytes, hipHostMallocMapped | (peer_portable() ? hipHostMallocPortable : 0)) != hipSuccess) return false;   // multi-GPU: portable only with a peer - the peer card writes its rows into them
    std::memset(*h, 0, bytes);
    return hipHostGetDevicePointer(d, *h, 0) == hipSuccess;
}

inline basalt::models::museglimmer::kernels::QsaShapes shapes_of(const ModelGeometry& g) {
    basalt::models::museglimmer::kernels::QsaShapes s = basalt::models::museglimmer::kernels::qsa_real_shapes();
    s.n_head = g.n_head;
    s.n_head_kv = g.n_head_kv;
    s.head_dim = g.head_dim;
    s.idx_n_head = g.idx_q_heads;
    s.idx_dim = g.idx_key_dim;
    if (g.dense()) {   // no indexer, one cell a page: the flat [cell][kv_head][head_dim] attn_qk_prepare writes (see qsa_shapes)
        s.n_rot = g.n_rot;
        s.page_size = 1;
        s.idx_block = 1;
        s.idx_top_k = 0;
    }
    return s;
}

inline const WeightRef* need(const LayerView& v, const char* suffix, std::string& err) {
    const WeightRef* r = v.get(suffix);
    if (r == nullptr && err.empty()) err = v.name(suffix) + " is missing";
    return r;
}

inline bool native_of(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data == nullptr) {
        err = "verify: " + name + " is not served natively";
        return false;
    }
    return true;
}

/// Whether the window can multiply this projection: the GGUF blocks the pack keeps verbatim (NativeDense uploaded
/// them) or a BF16 matrix resident in the arena.  A pack quantizes some of these and leaves others BF16 (a Q8_0 /
/// I-quant of Qwen4-35B-A3B keeps attn_k and attn_v in BF16), so both forms are the window's business.
void dense_proj(int bit, int type, const void* w, const void* xq, float* y, int n_in, int n_out, int n, void* s);

inline bool proj_ok(const WeightRef* w, const std::string& name, std::string& err) {
    if (w == nullptr) return false;
    if (w->native_data != nullptr) return true;
    if (w->kind == WeightKind::Bf16InF32 && w->data != nullptr) return true;
    err = "verify: " + name + " is neither a native GGUF tensor nor a resident BF16 matrix in this pack";
    return false;
}

/// One projection of a window row set: the native MMVQ product, or the BF16 GEMV when the pack holds the matrix as
/// BF16 in the arena.  `x_f32` is the FP32 activation the BF16 GEMV reads (the q8_1 plane `xq` serves the native
/// one); `n` rows, bitwise equal per row.
inline void proj_w(int bit, const WeightRef* w, const void* xq, const float* x_f32, float* y, int n_in, int n_out,
                   int n, void* cs) {
    if (w->native_data != nullptr) dense_proj(bit, w->native_type, w->native_data, xq, y, n_in, n_out, n, cs);
    else basalt::kernels::bf16_gemv_fp32_mmvf_multi(x_f32, n_in, (const uint16_t*) w->data, y, n_out, n_in, n_out, n,
                                                     cs);
}

// The commit graph is two launches, its GDN part from 32 persistent blocks so it trickles beside the draft instead of
// filling the card
constexpr int kCommitBlocks = 32;
extern bool g_commit_async;
void note_fallback(const char* what, int a, int b);
double card_bandwidth(int dev);

}  // namespace basalt::models::museglimmer::core::verify_detail
