// src/models/museglimmer/decode/session.cpp - one token through all 48 layers.  See the header for why the graphs are per-layer.
#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "basalt/models/museglimmer/decode/session.hpp"
#include "basalt/models/museglimmer/decode/dflash.hpp"
#include "basalt/models/museglimmer/decode/native_dense.hpp"
#include "basalt/models/museglimmer/decode/conversation_snapshot.hpp"
#include "basalt/models/museglimmer/kernels/mrope.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/models/museglimmer/decode/kv_arena.hpp"

#include "basalt/models/museglimmer/kernels/qsa.hpp"
#include "basalt/kernels/elementwise.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/museglimmer/kernels/s2_expert_grouped.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/museglimmer/geometry.hpp"
#include "basalt/models/museglimmer/kernels/ngram.hpp"
#include "basalt/platform/compiler.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace basalt::models::museglimmer::core {
namespace {

constexpr uint64_t SESSION_STATE_ALIGN = 256;

uint64_t align_up(uint64_t n, uint64_t a) { return (n + a - 1) / a * a; }

/// The floats one GDN layer's recurrent + conv state needs.  `gdn_buffers_bytes` carves them for ONE layer and
/// `GdnBuffers::state`/`conv_state` point INTO that carve, so a session with 36 GDN layers has to give each one
/// its own - they cannot share, because the recurrence is the whole point.
uint64_t gdn_state_floats(const ModelGeometry& g) {
    return (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size +
           (uint64_t) g.ssm_conv_channels * (g.ssm_d_conv - 1);
}

}  // namespace

/// `NG_HIST` rows of `hc_dim` floats: the PLE conv's history, which is the ONLY PLE state that lives in the
/// session arena.  The table and the weights are model-level and the caller owns them.
static uint64_t ple_hist_bytes() {
    return (uint64_t) basalt::models::museglimmer::kernels::NG_HIST * basalt::models::museglimmer::kernels::ple_hc_dim() * sizeof(float);
}

uint64_t session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t k, int64_t layer_lo, int64_t layer_hi) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    // QSA layers are `l % interval == interval-1`, so exactly `bound / interval` of them live below `bound`
    // (a model with attention on every layer has one state per layer: see `attn_states_below`)
    const int64_t q_lo = attn_states_below(g, layer_lo), q_hi = attn_states_below(g, layer_hi);
    const int64_t q_n = std::max<int64_t>(q_hi - q_lo, n_attn_states(g) > 0 ? 1 : 0);
    const int64_t gdn_n = std::max<int64_t>((layer_hi - layer_lo) - std::max<int64_t>(q_hi - q_lo, 0), 0);
    uint64_t n = 0;
    n += gdn_buffers_bytes(g);
    n += (uint64_t) gdn_n * gdn_state_floats(g) * 4;
    // One QSA state carries the RoPE table; the others borrow it.  Each holds its own cell count (a sliding layer's
    // state holds its window's ring, a global layer's the context: `attn_state_cells_of`).
    if (n_attn_states(g) > 0)
        for (int64_t j = 0; j < q_n; ++j)
            n += qsa_state_bytes(g, attn_state_cells_of(g, q_lo + j, max_cells), j == 0);
    n += qsa_buffers_bytes(g, max_cells);
    n += moe_buffers_bytes(g, k);
    n += block_buffers_bytes(g);
    n += ple_hist_bytes();                       // the PLE's NG_HIST normalized history rows
    return align_up(n, SESSION_STATE_ALIGN) + 4096;
}

uint64_t session_init(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                      int64_t layer_lo, int64_t layer_hi) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    uint8_t* p = (uint8_t*) base;
    uint64_t used = 0;
    auto take = [&](uint64_t bytes) {
        uint8_t* r = p + used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return r;
    };

    s.max_cells = max_cells;
    s.k = k;
    s.layer_lo = layer_lo;
    s.layer_hi = layer_hi;
    const int64_t q_n_range = attn_states_below(g, layer_hi) - attn_states_below(g, layer_lo);
    s.qsa_ord0 = attn_states_below(g, layer_lo);
    s.qsa_alloc = std::max<int64_t>(q_n_range, n_attn_states(g) > 0 ? 1 : 0);
    s.gdn_ord0 = layer_lo - attn_states_below(g, layer_lo);
    s.gdn_alloc = std::max<int64_t>((layer_hi - layer_lo) - q_n_range, 0);

    gdn_buffers_init(g, take(gdn_buffers_bytes(g)), s.gdn);
    s.gdn_state = (float*) take((uint64_t) s.gdn_alloc * gdn_state_floats(g) * 4);

    // the QSA states are separate allocations carved from one arena, because `QsaState` is a struct of
    // pointers and `qsa_state_init` writes them - a contiguous array would need the arena to be laid out the
    // same way, which is a coupling with nothing to gain.  Only the range's ordinals are initialized; the
    // rest stay value-initialized nulls.  The FIRST ALLOCATED one (the session's primary, ordinal qsa_ord0)
    // owns the RoPE table that the others - and the prefill staging identity, and the MTP drafter - borrow.
    // the state's byte offsets in the arena: state j holds `attn_state_cells_of(g, qsa_ord0 + j)` cells, the first
    // allocated one carrying the RoPE table the rest borrow (Muse's sliding states are smaller than its global ones,
    // so the offsets are a running sum and not `j * rest`)
    const uint64_t arena = [&] {
        uint64_t b = 0;
        for (int64_t j = 0; j < s.qsa_alloc; ++j)
            b += align_up(qsa_state_bytes(g, attn_state_cells_of(g, s.qsa_ord0 + j, max_cells), j == 0), SESSION_STATE_ALIGN);
        return b;
    }();
    s.qsa_state_arena = take(n_attn_states(g) > 0 ? arena : 0);
    s.qsa_states = new QsaState[(size_t) n_attn_states(g)]();
    s.qsa_buf_arena = take(qsa_buffers_bytes(g, max_cells));

    uint8_t* qp = (uint8_t*) s.qsa_state_arena;
    // a layer whose pinned RAM could not be had (KV streaming's host copy) is half-built: going on would have the
    // attention read null host pointers at the first request ("illegal memory access"), so the session fails here
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        const int64_t cells = attn_state_cells_of(g, s.qsa_ord0 + j, max_cells);
        if (qsa_state_init(g, cells, qp, s.qsa_states[s.qsa_ord0 + j], j == 0 ? nullptr : &s.qsa_states[s.qsa_ord0]) == 0)
            return 0;
        qp += align_up(qsa_state_bytes(g, cells, j == 0), SESSION_STATE_ALIGN);
    }
    qsa_buffers_init(g, max_cells, s.qsa_buf_arena, s.qsa_bufs);

    s.moe_arena = take(moe_buffers_bytes(g, k));
    moe_buffers_init(g, k, s.moe_arena, s.moe);
    s.block_arena = take(block_buffers_bytes(g));
    block_buffers_init(g, s.block_arena, s.block);
    // THE PLE HISTORY: NG_HIST rows of hc_dim floats, row-fastest.  Sequence state, carved here and zeroed by
    // `session_zero`; it survives every token, which is the whole point of a conv history.
    s.ple_hist = (float*) take(ple_hist_bytes());
    s.R = s.block.R;
    return used;
}

void session_release(SessionState& s) {
    s.kv_versions.reset();
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) qsa_state_release(s.qsa_states[s.qsa_ord0 + j]);
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (s.qsa_states[j].owns_rope) {
            basalt::models::museglimmer::kernels::rope_table_release(s.qsa_states[j].cos_tab);
            s.qsa_states[j].owns_rope = false;
        }
}

// THE SEQUENCE CAPACITY THE SESSION'S KV HOLDS.  qwen4exp's states all hold the same cell count, so min and max agree
// there; a model with a sliding window (Muse Glimmer) holds only the window's ring on its sliding layers and the whole
// context on its global ones, and the capacity a caller may use is the larger - the global layers' - not the ring's
// 2048.  A growing or mapping request is clamped to each arena's own capacity below.
int64_t session_kv_cells(const SessionState& s) {
    int64_t c = -1;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j) {
        const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena;
        if (a == nullptr) return -1;
        c = c < 0 ? a->cells() : std::max(c, a->cells());
    }
    for (const KvArena* a : s.kv_extra) c = c < 0 ? a->cells() : std::max(c, a->cells());
    return c;
}

/// The cells `a` can be asked for: never more than its own capacity (a sliding layer's ring is only `window` cells).
static int64_t kv_clamp(const KvArena* a, int64_t cells) { return std::min(cells, a->max_cells()); }

uint64_t session_kv_grow_bytes(const SessionState& s, int64_t cells) {
    uint64_t b = 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena) b += a->grow_bytes(kv_clamp(a, cells));
    for (const KvArena* a : s.kv_extra) b += a->grow_bytes(kv_clamp(a, cells));
    return b;
}

uint64_t session_kv_bytes_for(const SessionState& s, int64_t cells) {
    uint64_t b = 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena) b += a->bytes_for(kv_clamp(a, cells));
    for (const KvArena* a : s.kv_extra) b += a->bytes_for(kv_clamp(a, cells));
    return b;
}

uint64_t session_kv_mapped_bytes(const SessionState& s) {
    uint64_t b = 0;
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (const KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena) b += a->mapped_bytes();
    for (const KvArena* a : s.kv_extra) b += a->mapped_bytes();
    return b;
}

bool session_kv_map(SessionState& s, int64_t cells, std::string& err) {
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena)
            if (!a->map(kv_clamp(a, cells), err)) return false;
    for (KvArena* a : s.kv_extra)
        if (!a->map(kv_clamp(a, cells), err)) return false;
    return true;
}

bool session_kv_unmap(SessionState& s, int64_t cells, std::string& err) {
    for (int64_t j = 0; s.qsa_states != nullptr && j < s.qsa_alloc; ++j)
        if (KvArena* a = s.qsa_states[s.qsa_ord0 + j].kv_arena)
            if (!a->unmap(kv_clamp(a, cells), err)) return false;
    for (KvArena* a : s.kv_extra)
        if (!a->unmap(kv_clamp(a, cells), err)) return false;
    return true;
}

bool session_zero(SessionState& s, const ModelGeometry& g, const float* R_init, void* stream, std::string& error) {
    hipStream_t cs = (hipStream_t) stream;
    if (!conversation_ring_prepare_write(s, g, 0, s.max_cells, stream, error)) {
        if (error.empty()) error = "session_zero: failed to preserve the sliding K/V ring";
        return false;
    }
    // the residual: `hc` copies of the one vector a caller hands in.  A real sequence's first token is the
    // embedding broadcast to every stream, which is the reference's own initial condition.
    if (R_init != nullptr) {
        for (int64_t c = 0; c < g.hc; ++c)
            hip_check_log(hipMemcpyAsync(s.block.R + (size_t) c * g.n_embd, R_init, (size_t) g.n_embd * 4,
                            hipMemcpyDeviceToDevice, cs), "hipMemcpyAsync");
        // Muse Glimmer has ONE residual stream (no hyper-connection copies): it lives in `block.res`
        if (g.hc == 0)
            hip_check_log(hipMemcpyAsync(s.block.res, R_init, (size_t) g.n_embd * 4, hipMemcpyDeviceToDevice, cs), "hipMemcpyAsync");
    } else {
        hip_check_log(hipMemsetAsync(s.block.R, 0, (size_t) g.hc * g.n_embd * 4, cs), "hipMemsetAsync");
        if (g.hc == 0) hip_check_log(hipMemsetAsync(s.block.res, 0, (size_t) g.n_embd * 4, cs), "hipMemsetAsync");
    }
    // every owned GDN layer's recurrence and conv history
    hip_check_log(hipMemsetAsync(s.gdn_state, 0, (size_t) s.gdn_alloc * gdn_state_floats(g) * 4, cs), "hipMemsetAsync");
    // and every owned QSA layer's cache and indexer
    for (int64_t j = 0; j < s.qsa_alloc; ++j) qsa_state_zero(s.qsa_states[s.qsa_ord0 + j], g, stream);
    // **AND THE PLE'S CONV HISTORY AND TOKEN WINDOW.**  A sequence that started with a warm history would
    // convolve over rows belonging to a different sequence - the conv reads NG_HIST previous NORMALIZED rows,
    // so a stale one is a real contribution and not a zero.  The token window resets to `NG_HIST`-many nulls
    // for the same reason: `ngram_rows` treats a missing predecessor as the EOS cut, which is what a sequence
    // boundary IS.
    hip_check_log(hipMemsetAsync(s.ple_hist, 0, (size_t) ple_hist_bytes(), cs), "hipMemsetAsync");
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
    if (s.dflash_session != nullptr && !s.dflash_session->reset(stream, error)) {
        if (error.empty()) error = "session_zero: failed to reset the DFlash sequence state";
        return false;
    }
    return true;
}

namespace {
// the prompt session's layout over `base`; `s` gets the pointers
uint64_t prompt_session_layout(const ModelGeometry& g, int64_t max_cells, int64_t k, uint8_t* base, SessionState& s,
                               int64_t layer_lo, int64_t layer_hi) {
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    uint64_t used = 0;
    auto take = [&](uint64_t bytes) {
        uint8_t* r = base + used;
        used = align_up(used + bytes, SESSION_STATE_ALIGN);
        return r;
    };
    const int64_t q_n_range = attn_states_below(g, layer_hi) - attn_states_below(g, layer_lo);
    s.max_cells = max_cells;
    s.k = k;
    s.layer_lo = layer_lo;
    s.layer_hi = layer_hi;
    s.qsa_ord0 = attn_states_below(g, layer_lo);
    s.qsa_alloc = std::max<int64_t>(q_n_range, n_attn_states(g) > 0 ? 1 : 0);   // the primary state, as session_init
    s.gdn_ord0 = layer_lo - attn_states_below(g, layer_lo);
    s.gdn_alloc = std::max<int64_t>((layer_hi - layer_lo) - q_n_range, 0);
    s.gdn_state = (float*) take((uint64_t) s.gdn_alloc * gdn_state_floats(g) * 4);
    if (s.qsa_states == nullptr && n_attn_states(g) > 0) s.qsa_states = new QsaState[(size_t) n_attn_states(g)]();
    // each state holds its own cell count (a sliding layer's window, a global layer's context) - as in session_init
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        const int64_t cells = attn_state_cells_of(g, s.qsa_ord0 + j, max_cells);
        qsa_prompt_state_carve(g, cells, take(qsa_prompt_state_bytes(g, cells)), s.qsa_states[s.qsa_ord0 + j]);
    }
    s.ple_hist = (float*) take(ple_hist_bytes());
    s.ple.hist = s.ple_hist;
    s.ple.emb_dev = (float*) take((uint64_t) basalt::models::museglimmer::kernels::ple_n_embd() * 4);
    s.ple.scratch = (float*) take(ple_run_scratch_bytes());
    s.ple.token = &s.ple_token;
    s.ple.prev = s.ple_prev;
    s.R = nullptr;
    return used;
}
}  // namespace

uint64_t prompt_session_bytes(const ModelGeometry& g, int64_t max_cells, int64_t layer_lo, int64_t layer_hi) {
    SessionState s;
    const uint64_t n = prompt_session_layout(g, max_cells, 10, reinterpret_cast<uint8_t*>(uint64_t{1} << 20), s,
                                             layer_lo, layer_hi);
    delete[] s.qsa_states;
    return align_up(n, SESSION_STATE_ALIGN) + 4096;
}

void prompt_session_carve(const ModelGeometry& g, int64_t max_cells, int64_t k, void* base, SessionState& s,
                          int64_t layer_lo, int64_t layer_hi) {
    prompt_session_layout(g, max_cells, k, (uint8_t*) base, s, layer_lo, layer_hi);
}

void prompt_session_clear(SessionState& s, const ModelGeometry& g, void* stream) {
    hipStream_t cs = (hipStream_t) stream;
    hip_check_log(hipMemsetAsync(s.gdn_state, 0, (size_t) s.gdn_alloc * gdn_state_floats(g) * 4, cs), "hipMemsetAsync");
    for (int64_t j = 0; j < s.qsa_alloc; ++j) qsa_prompt_state_clear(s.qsa_states[s.qsa_ord0 + j], g, stream);
    hip_check_log(hipMemsetAsync(s.ple_hist, 0, (size_t) ple_hist_bytes(), cs), "hipMemsetAsync");
    s.ple_prev[0] = -1;
    s.ple_prev[1] = -1;
    s.ple_token = -1;
}

bool session_copy_state(SessionState& dst, const SessionState& src, const ModelGeometry& g, int64_t layer_lo,
                        int64_t layer_hi, int64_t cell0, int64_t cell1, const DeviceCopy& copy, std::string& err) {
    const int64_t g0 = layer_lo - attn_states_below(g, layer_lo), g1 = layer_hi - attn_states_below(g, layer_hi);   // the GDN ordinals of the range
    const int64_t q0 = attn_states_below(g, layer_lo), q1 = attn_states_below(g, layer_hi);                         // and the attention ones
    if (g0 < dst.gdn_ord0 || g1 > dst.gdn_ord0 + dst.gdn_alloc || g0 < src.gdn_ord0 || g1 > src.gdn_ord0 + src.gdn_alloc ||
        q0 < dst.qsa_ord0 || q1 > dst.qsa_ord0 + dst.qsa_alloc || q0 < src.qsa_ord0 || q1 > src.qsa_ord0 + src.qsa_alloc) {
        err = "a session state copy of layers one of the sessions does not hold";
        return false;
    }
    const uint64_t row = gdn_state_floats(g);
    if (g1 > g0 && !copy(dst.gdn_state + (size_t) (g0 - dst.gdn_ord0) * row, src.gdn_state + (size_t) (g0 - src.gdn_ord0) * row,
                         (uint64_t) (g1 - g0) * row * 4)) {
        err = "a session state copy could not be queued";
        return false;
    }
    for (int64_t q = q0; q < q1; ++q)
        if (!qsa_state_copy_cells(dst.qsa_states[q], src.qsa_states[q], g, cell0, cell1, copy, err)) return false;
    if (layer_lo <= 1 && 1 < layer_hi && !copy(dst.ple_hist, src.ple_hist, ple_hist_bytes())) {
        err = "a session state copy could not be queued";
        return false;
    }
    return true;
}

/// Sets `s.gdn.state`/`conv_state` for `layer`, which is what makes one layer's GDN state its own.  Shared by
/// the direct and captured paths so the two cannot disagree about which slice a layer owns.
void gdn_point_at(const ModelGeometry& g, int64_t layer, SessionState& s) {
    if (is_qsa_layer(g, layer)) return;
    int64_t gdn_index = 0;
    for (int64_t l = 0; l < layer; ++l) if (!is_qsa_layer(g, l)) ++gdn_index;
    s.gdn.state = s.gdn_state + (size_t) (gdn_index - s.gdn_ord0) * gdn_state_floats(g);
    s.gdn.conv_state = s.gdn.state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
}

/// The per-token staging every QSA layer's captured H2D reads FROM.  Must run before each replay: the graphs
/// captured the SOURCE POINTER, not the value, and that is exactly why the buffers are pinned and fixed.
bool stage_dense_layer(SessionState& s, int64_t layer, hipStream_t stream, std::string& err) {
    return s.dense_stream == nullptr || s.dense_stream->stage_layer(layer, (void*) stream, err);
}

void stage_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s) {
    basalt::models::museglimmer::kernels::QsaShapes sh = basalt::models::museglimmer::kernels::qsa_real_shapes();
    sh.n_head = g.n_head;
    sh.n_head_kv = g.n_head_kv;
    sh.head_dim = g.head_dim;
    sh.idx_n_head = g.idx_q_heads;
    sh.idx_dim = g.idx_key_dim;
    for (int64_t j = 0; j < s.qsa_alloc; ++j) {
        QsaState& q = s.qsa_states[s.qsa_ord0 + j];
        qsa_step_fill(q.host_step, pos, sh);
        for (int64_t h = 0; h < g.n_head; ++h) q.host_pos[h] = (int32_t) (pos_base + pos);
    }
}

bool session_capture(const WeightTable& tables, const ModelGeometry& g, SessionState& s, const float* parts,
                     SessionGraphs& gr, std::string& err, bool split, int64_t layer_lo, int64_t layer_hi) {
    if (gr.captured) return true;
    if (layer_hi < 0 || layer_hi > g.n_layers) layer_hi = g.n_layers;
    if (layer_lo < 0) layer_lo = 0;
    gr.execs = new hipGraphExec_t[(size_t) g.n_layers]();
    gr.posts = new hipGraphExec_t[(size_t) g.n_layers]();
    for (int64_t i = 0; i < g.n_layers; ++i) gr.posts[i] = nullptr;
    if (split) {
        gr.preA = new hipGraphExec_t[(size_t) g.n_layers]();
        gr.preB = new hipGraphExec_t[(size_t) g.n_layers]();
        for (int64_t i = 0; i < g.n_layers; ++i) { gr.preA[i] = nullptr; gr.preB[i] = nullptr; }
        for (int k = 0; k < 5; ++k) {
            gr.preP[k] = new hipGraphExec_t[(size_t) g.n_layers]();
            for (int64_t i = 0; i < g.n_layers; ++i) gr.preP[k][i] = nullptr;
        }
    }
    gr.split_captured = split;
    gr.n = 0;

    for (int64_t l = layer_lo; l < layer_hi; ++l) {
        gdn_point_at(g, l, s);
        QsaState& qst = s.qsa_states[attn_state_index(g, l)];

        // **TWO GRAPHS PER LAYER, SPLIT AT THE ROUTER.**  `pre` ends with the doorbell rung; the host then runs
        // the CPU pool on what it published; `post` combines those experts with THIS layer's weights.  Capturing
        // them together is what the old single graph could not do, and the reason it could not is that
        // `moe_combine` needs the pool's answer and the pool needs the router's.
        auto capture = [&](bool post, hipGraphExec_t* out, const char* what, int half = 0,
                           int stage_prefix = 0) -> bool {
            hipStream_t cs = nullptr;
            if (hipStreamCreate(&cs) != hipSuccess) {
                err = std::string("session_capture: stream create failed");
                return false;
            }
            if (hipStreamBeginCapture(cs, hipStreamCaptureModeThreadLocal) != hipSuccess) {
                err = "session_capture: begin failed at layer " + std::to_string(l);
                return false;
            }
            err.clear();
            // `half` is 0 for every mode except the split capture, where it selects a prefix of the
            // stages so the mixer and the FFN-front-plus-router can be timed separately.
            const bool ok = post
                                ? block_layer_post(tables, g, l, s.k, s.moe, s.block, parts, (void*) cs, err)
                                : block_layer_pre(tables, g, l, 0, 0, s.gdn, qst, s.qsa_bufs, s.moe, s.k,
                                                  s.block, (void*) cs, err, s.db, s.ple.ready() ? &s.ple : nullptr,
                                                  half, stage_prefix);
            if (!ok) {
                err = "session_capture: " + std::string(what) + " layer " + std::to_string(l) + ": " + err;
                return false;
            }
            hipGraph_t graph = nullptr;
            const hipError_t ce = hipStreamEndCapture(cs, &graph);
            hip_check_log(hipStreamDestroy(cs), "hipStreamDestroy");
            if (ce != hipSuccess) {
                err = "session_capture: " + std::string(what) + " layer " + std::to_string(l) + ": " +
                      hipGetErrorString(ce) + " (a synchronous call in the layer?)";
                return false;
            }
            if (hipGraphInstantiateWithFlags(out, graph, 0) != hipSuccess) {
                err = "session_capture: instantiate failed at layer " + std::to_string(l);
                return false;
            }
            hip_check_log(hipGraphDestroy(graph), "hipGraphDestroy");
            return true;
        };
        if (!capture(/*post=*/false, &gr.execs[l], "pre")) return false;
        if (!capture(/*post=*/true, &gr.posts[l], "post")) return false;
        if (split) {
            if (!capture(/*post=*/false, &gr.preA[l], "preA", /*half=*/1)) return false;
            if (!capture(/*post=*/false, &gr.preB[l], "preB", /*half=*/2)) return false;
            // Prefixes 1..5, ALL through the new parameter - including the fifth, so that it and the fourth
            // differ only in the one stage between them and not in how many nodes their graphs carry.
            for (int k = 1; k <= 5; ++k)
                if (!capture(/*post=*/false, &gr.preP[k - 1][l], "preP", /*half=*/0, /*stage_prefix=*/k))
                    return false;
        }
        ++gr.n;
    }
    gr.captured = true;
    gr.parts_dev = const_cast<float*>(parts);   // the address the graphs baked in; the loop copies here
    return true;
}

bool session_replay(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                    void* stream, std::string& err) {
    if (!gr.captured || gr.n != g.n_layers) { err = "session_replay: not captured"; return false; }
    hipStream_t cs = (hipStream_t) stream;
    if (!conversation_ring_prepare_write(s, g, pos + (int64_t) pos_base, 1, stream, err)) return false;
    stage_token(g, pos, pos_base, s);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!stage_dense_layer(s, l, cs, err)) {
            err = "session_replay: layer " + std::to_string(l) + ": " + err;
            return false;
        }
        const hipError_t e = hipGraphLaunch(gr.execs[l], cs);
        if (e != hipSuccess) {
            err = "session_replay: layer " + std::to_string(l) + ": " + hipGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool session_replay_full(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                         SessionGraphs& gr, void* stream, std::string& err) {
    if (!gr.captured || gr.n != g.n_layers || gr.posts == nullptr) {
        err = "session_replay_full: not captured with post graphs";
        return false;
    }
    hipStream_t cs = (hipStream_t) stream;
    if (!conversation_ring_prepare_write(s, g, pos + (int64_t) pos_base, 1, stream, err)) return false;
    stage_token(g, pos, pos_base, s);
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!stage_dense_layer(s, l, cs, err)) {
            err = "session_replay_full: layer " + std::to_string(l) + ": " + err;
            return false;
        }
        // `pre[l]` then `post[l]`, in the order `session_loop` uses.  The two are ordered on one stream, and
        // `post[l]` reads what `pre[l]` wrote, so they cannot be reordered or run concurrently.
        hipError_t e = hipGraphLaunch(gr.execs[l], cs);
        if (e != hipSuccess) {
            err = "session_replay_full: pre[" + std::to_string(l) + "]: " + hipGetErrorString(e);
            return false;
        }
        e = hipGraphLaunch(gr.posts[l], cs);
        if (e != hipSuccess) {
            err = "session_replay_full: post[" + std::to_string(l) + "]: " + hipGetErrorString(e);
            return false;
        }
    }
    return true;
}

bool session_replay_stages_per_layer(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                     SessionGraphs& gr, void* stream, std::vector<double>& mixer_per_layer,
                                     double& ms_ffn, double& ms_post, std::string& err) {
    if (!gr.split_captured || gr.preA == nullptr || gr.preB == nullptr) {
        err = "session_replay_stages: not captured with the split";
        return false;
    }
    hipStream_t cs = (hipStream_t) stream;
    if (!conversation_ring_prepare_write(s, g, pos + (int64_t) pos_base, 1, stream, err)) return false;
    stage_token(g, pos, pos_base, s);

    // Four events PER LAYER rather than four reused ones: reusing them would need a synchronisation after
    // every layer to read them before the next launch overwrote them, and a per-layer sync would report the
    // serialised time rather than the graph's.
    const int64_t n = g.n_layers;
    std::vector<hipEvent_t> ev((size_t) (n * 4));
    for (auto& e : ev) {
        if (hipEventCreate(&e) != hipSuccess) { err = "session_replay_stages: event create"; return false; }
    }
    struct Free {
        std::vector<hipEvent_t>* v;
        ~Free() { for (auto& e : *v) hip_check_log(hipEventDestroy(e), "hipEventDestroy"); }
    } frees{&ev};

    for (int64_t l = 0; l < n; ++l) {
        if (!stage_dense_layer(s, l, cs, err)) {
            err = "session_replay_stages: layer " + std::to_string(l) + ": " + err;
            return false;
        }
        hip_check_log(hipEventRecord(ev[(size_t) (l * 4 + 0)], cs), "hipEventRecord");
        if (hipGraphLaunch(gr.preA[l], cs) != hipSuccess) { err = "stages: preA"; return false; }
        hip_check_log(hipEventRecord(ev[(size_t) (l * 4 + 1)], cs), "hipEventRecord");
        if (hipGraphLaunch(gr.preB[l], cs) != hipSuccess) { err = "stages: preB"; return false; }
        hip_check_log(hipEventRecord(ev[(size_t) (l * 4 + 2)], cs), "hipEventRecord");
        if (hipGraphLaunch(gr.posts[l], cs) != hipSuccess) { err = "stages: post"; return false; }
        hip_check_log(hipEventRecord(ev[(size_t) (l * 4 + 3)], cs), "hipEventRecord");
    }
    if (hipStreamSynchronize(cs) != hipSuccess) { err = "stages: final sync"; return false; }

    mixer_per_layer.assign((size_t) n, 0.0);
    ms_ffn = 0; ms_post = 0;
    for (int64_t l = 0; l < n; ++l) {
        float a = 0, b = 0, c = 0;
        hip_check_log(hipEventElapsedTime(&a, ev[(size_t) (l * 4 + 0)], ev[(size_t) (l * 4 + 1)]), "hipEventElapsedTime");
        hip_check_log(hipEventElapsedTime(&b, ev[(size_t) (l * 4 + 1)], ev[(size_t) (l * 4 + 2)]), "hipEventElapsedTime");
        hip_check_log(hipEventElapsedTime(&c, ev[(size_t) (l * 4 + 2)], ev[(size_t) (l * 4 + 3)]), "hipEventElapsedTime");
        mixer_per_layer[(size_t) l] = (double) a;
        ms_ffn += b; ms_post += c;
    }
    return true;
}

bool session_replay_stages(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                           SessionGraphs& gr, void* stream, double& ms_mixer, double& ms_ffn, double& ms_post,
                           std::string& err) {
    std::vector<double> per;
    if (!session_replay_stages_per_layer(g, pos, pos_base, s, gr, stream, per, ms_ffn, ms_post, err)) return false;
    ms_mixer = 0;
    for (double v : per) ms_mixer += v;
    return true;
}

bool session_replay_stage_sweep(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                SessionGraphs& gr, void* stream, int k, double& ms, std::string& err) {
    if (!gr.split_captured || gr.preP[0] == nullptr) {
        err = "session_replay_stage_sweep: not captured with the split";
        return false;
    }
    if (k < 1 || k > 5) { err = "session_replay_stage_sweep: k must be 1..5"; return false; }
    hipStream_t cs = (hipStream_t) stream;
    if (!conversation_ring_prepare_write(s, g, pos + (int64_t) pos_base, 1, stream, err)) return false;
    stage_token(g, pos, pos_base, s);

    hipEvent_t a, b;
    if (hipEventCreate(&a) != hipSuccess || hipEventCreate(&b) != hipSuccess) {
        err = "session_replay_stage_sweep: event create";
        return false;
    }
    hip_check_log(hipEventRecord(a, cs), "hipEventRecord");
    for (int64_t l = 0; l < g.n_layers; ++l) {
        if (!stage_dense_layer(s, l, cs, err)) {
            hip_check_log(hipEventDestroy(a), "hipEventDestroy");
            hip_check_log(hipEventDestroy(b), "hipEventDestroy");
            err = "session_replay_stage_sweep: layer " + std::to_string(l) + ": " + err;
            return false;
        }
        const hipError_t e = hipGraphLaunch(gr.preP[k - 1][l], cs);
        if (e != hipSuccess) {
            hip_check_log(hipEventDestroy(a), "hipEventDestroy");
            hip_check_log(hipEventDestroy(b), "hipEventDestroy");
            err = std::string("session_replay_stage_sweep: launch: ") + hipGetErrorString(e);
            return false;
        }
    }
    hip_check_log(hipEventRecord(b, cs), "hipEventRecord");
    if (hipStreamSynchronize(cs) != hipSuccess) {
        hip_check_log(hipEventDestroy(a), "hipEventDestroy");
        hip_check_log(hipEventDestroy(b), "hipEventDestroy");
        err = "session_replay_stage_sweep: sync";
        return false;
    }
    float v = 0;
    hip_check_log(hipEventElapsedTime(&v, a, b), "hipEventElapsedTime");
    hip_check_log(hipEventDestroy(a), "hipEventDestroy");
    hip_check_log(hipEventDestroy(b), "hipEventDestroy");
    ms = (double) v;
    return true;
}

bool session_replay_stage_prefixes(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s,
                                   SessionGraphs& gr, void* stream, std::vector<double>& stage_ms,
                                   std::vector<double>& mixer_per_layer, std::string& err) {
    if (!gr.split_captured || gr.preP[0] == nullptr) {
        err = "session_replay_stage_prefixes: not captured with the split";
        return false;
    }
    hipStream_t cs = (hipStream_t) stream;
    if (!conversation_ring_prepare_write(s, g, pos + (int64_t) pos_base, 1, stream, err)) return false;
    stage_token(g, pos, pos_base, s);
    const int64_t n = g.n_layers;
    const size_t r_floats = (size_t) g.hc * (size_t) g.n_embd;

    float* saved = nullptr;
    if (hipMalloc((void**) &saved, r_floats * sizeof(float)) != hipSuccess) {
        err = "session_replay_stage_prefixes: could not save the residual";
        return false;
    }
    std::vector<hipEvent_t> ev((size_t) (n * 6));
    bool ev_ok = true;
    for (auto& e : ev) if (hipEventCreate(&e) != hipSuccess) { ev_ok = false; break; }
    if (!ev_ok) {
        for (auto& e : ev) hip_check_log(hipEventDestroy(e), "hipEventDestroy");
        hip_check_log(hipFree(saved), "hipFree");
        err = "session_replay_stage_prefixes: event create";
        return false;
    }
    struct Cleanup {
        std::vector<hipEvent_t>* v;
        float* p;
        ~Cleanup() { for (auto& e : *v) hip_check_log(hipEventDestroy(e), "hipEventDestroy"); hip_check_log(hipFree(p), "hipFree"); }
    } cleanup{&ev, saved};

    double t[5] = {0, 0, 0, 0, 0};
    mixer_per_layer.assign((size_t) n, 0.0);
    for (int64_t l = 0; l < n; ++l) {
        if (!stage_dense_layer(s, l, cs, err)) {
            err = "session_replay_stage_prefixes: layer " + std::to_string(l) + ": " + err;
            return false;
        }
        // The residual as this layer receives it, before any prefix has advanced it.
        hip_check_log(hipMemcpyAsync(saved, s.block.R, r_floats * sizeof(float), hipMemcpyDeviceToDevice, cs), "hipMemcpyAsync");
        for (int k = 1; k <= 5; ++k) {
            if (k > 1) hip_check_log(hipMemcpyAsync(s.block.R, saved, r_floats * sizeof(float), hipMemcpyDeviceToDevice, cs), "hipMemcpyAsync");
            hip_check_log(hipEventRecord(ev[(size_t) (l * 6 + k - 1)], cs), "hipEventRecord");
            const hipGraphExec_t ge = (k == 5) ? gr.execs[l] : gr.preP[k - 1][l];
            const hipError_t e = hipGraphLaunch(ge, cs);
            if (e != hipSuccess) {
                err = std::string("session_replay_stage_prefixes: launch prefix ") + std::to_string(k) + ": " +
                      hipGetErrorString(e);
                return false;
            }
        }
        hip_check_log(hipEventRecord(ev[(size_t) (l * 6 + 5)], cs), "hipEventRecord");
    }
    if (hipStreamSynchronize(cs) != hipSuccess) { err = "prefixes: final sync"; return false; }

    float t1 = 0, t2 = 0, t3 = 0, t4 = 0, t5 = 0;
    for (int64_t l = 0; l < n; ++l) {
        float a = 0, b = 0, c = 0, d = 0, e = 0;
        hip_check_log(hipEventElapsedTime(&a, ev[(size_t) (l * 6 + 0)], ev[(size_t) (l * 6 + 1)]), "hipEventElapsedTime");
        hip_check_log(hipEventElapsedTime(&b, ev[(size_t) (l * 6 + 1)], ev[(size_t) (l * 6 + 2)]), "hipEventElapsedTime");
        hip_check_log(hipEventElapsedTime(&c, ev[(size_t) (l * 6 + 2)], ev[(size_t) (l * 6 + 3)]), "hipEventElapsedTime");
        hip_check_log(hipEventElapsedTime(&d, ev[(size_t) (l * 6 + 3)], ev[(size_t) (l * 6 + 4)]), "hipEventElapsedTime");
        hip_check_log(hipEventElapsedTime(&e, ev[(size_t) (l * 6 + 4)], ev[(size_t) (l * 6 + 5)]), "hipEventElapsedTime");
        t1 += a; t2 += b; t3 += c; t4 += d; t5 += e;
        mixer_per_layer[(size_t) l] = (double) c;   // prefix 3 IS the mixer: stages 0..2
    }
    t[0] = t1;
    t[1] = t2 - t1;
    t[2] = t3 - t2;
    t[3] = t4 - t3;
    t[4] = t5 - t4;
    stage_ms.assign(t, t + 5);
    return true;
}

void session_graphs_free(SessionGraphs& gr) {
    if (gr.execs) {
        for (int64_t i = 0; i < gr.n; ++i) hip_check_log(hipGraphExecDestroy(gr.execs[i]), "hipGraphExecDestroy");
        delete[] gr.execs;
    }
    if (gr.posts) {
        for (int64_t i = 0; i < gr.n; ++i)
            if (gr.posts[i] != nullptr) hip_check_log(hipGraphExecDestroy(gr.posts[i]), "hipGraphExecDestroy");
        delete[] gr.posts;
    }
    if (gr.preA) {
        for (int64_t i = 0; i < gr.n; ++i)
            if (gr.preA[i] != nullptr) hip_check_log(hipGraphExecDestroy(gr.preA[i]), "hipGraphExecDestroy");
        delete[] gr.preA;
    }
    if (gr.preB) {
        for (int64_t i = 0; i < gr.n; ++i)
            if (gr.preB[i] != nullptr) hip_check_log(hipGraphExecDestroy(gr.preB[i]), "hipGraphExecDestroy");
        delete[] gr.preB;
    }
    for (int k = 0; k < 5; ++k) {
        if (gr.preP[k] == nullptr) continue;
        for (int64_t i = 0; i < gr.n; ++i)
            if (gr.preP[k][i] != nullptr) hip_check_log(hipGraphExecDestroy(gr.preP[k][i]), "hipGraphExecDestroy");
        delete[] gr.preP[k];
        gr.preP[k] = nullptr;
    }
    gr.preA = nullptr;
    gr.preB = nullptr;
    gr.split_captured = false;
    gr.posts = nullptr;
    gr.execs = nullptr;
    gr.parts_dev = nullptr;
    gr.n = 0;
    gr.captured = false;
}

bool SessionLoopScratch::init(size_t parts_bytes_in, std::string& err) {
    if (y_miss != nullptr || probe != nullptr) {
        err = "SessionLoopScratch::init: already initialised";
        return false;
    }
    parts_bytes = parts_bytes_in;
    // MAPPED as well as pinned: the token graph's handoff kernel reads it through its device pointer.
    if (hipHostMalloc((void**) &y_miss, parts_bytes, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
        err = "SessionLoopScratch: hipHostMalloc for the pool's staging failed";
        return false;
    }
    std::memset(y_miss, 0, parts_bytes);
    if (hipEventCreate(&probe) != hipSuccess) {
        err = "SessionLoopScratch: hipEventCreate failed";
        free();
        return false;
    }
    return true;
}

void SessionLoopScratch::free() {
    if (probe != nullptr) { hip_check_log(hipEventDestroy(probe), "hipEventDestroy"); probe = nullptr; }
    if (y_miss != nullptr) { hip_check_log(hipFreeHost(y_miss), "hipFreeHost"); y_miss = nullptr; }
    parts_bytes = 0;
}

bool session_loop(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, SessionGraphs& gr,
                  PoolFn pool, HitFn hits, void* user, bool overlap, void* stream, std::string& err,
                  float* dump_layers, SessionLoopScratch* scratch) {
    if (!gr.captured || gr.n != g.n_layers) { err = "session_loop: not captured"; return false; }
    if (gr.parts_dev == nullptr) { err = "session_loop: the graphs were captured without a parts buffer"; return false; }
    if (s.db == nullptr) { err = "session_loop: no doorbell; the loop has nothing to poll"; return false; }

    hipStream_t cs = (hipStream_t) stream;
    if (!conversation_ring_prepare_write(s, g, pos + (int64_t) pos_base, 1, stream, err)) return false;
    const int64_t k = s.k;
    const size_t parts_bytes = (size_t) k * g.n_embd * 4;
    ++gr.calls_total;

    // ================================ THE POSITION, WHICH THIS LOOP NEVER STAGED ================================
    //
    // **THE POSITION MUST BE STAGED BEFORE EVERY REPLAY.**  The QSA layers read their per-token counts from
    // `st.step` and `st.pos_dev`, which are DEVICE buffers filled by an H2D copy captured INTO each graph.  A
    // graph bakes the SOURCE POINTER, not the value - so the copy re-reads the pinned host buffers on every
    // replay, and those hold whatever was last written there.  `layer.hpp` documents the requirement: the
    // per-token staging must run before each replay.  **A single-token test cannot see a position that never
    // advances**, so a multi-token run is the check.
    stage_token(g, pos, pos_base, s);

    // ---- **THE TOKEN PATH ALLOCATES NOTHING.**
    //
    // Everything this loop needs on the host - the pinned staging for the pool's answer, the doorbell probe event, and
    // the host pin - lives in a `SessionLoopScratch` owned by the SESSION and passed in: created per token it would
    // pay a `hipFreeHost` at the end of every call, which IMPLICITLY SYNCHRONISES THE DEVICE.
    //
    // Passing `nullptr` makes the loop build a local scratch and free it on every exit path below, including the
    // error returns.
    SessionLoopScratch local;
    if (scratch == nullptr) {
        if (!local.init(parts_bytes, err)) return false;
        scratch = &local;
    }
    struct LocalFree {
        SessionLoopScratch* p;
        ~LocalFree() { if (p != nullptr) p->free(); }
    } local_free{scratch == &local ? &local : nullptr};
    if (scratch->parts_bytes != parts_bytes) {
        err = "session_loop: the scratch was sized for a different k or n_embd";
        return false;
    }

    // HOST-side staging for the pool's answer.  It is copied to `gr.parts_dev` before the next launch, on the
    // same stream, so the ordering is the stream's and no captured node is needed for it.
    //
    // ---- **PINNED, BECAUSE A COPY FROM PAGEABLE MEMORY IS NOT ASYNCHRONOUS AT ALL.**
    //
    // `hipMemcpyAsync` with a pageable source cannot DMA: the driver first memcpys the bytes into an internal
    // pinned bounce buffer, SYNCHRONOUSLY, on this thread, and only then enqueues the transfer.  So the "async"
    // copy would be a blocking memcpy plus a driver round trip, on the critical path of all 48 layers.  The
    // doorbell's `h_x_f` is `hipHostMalloc(Mapped)` for exactly this reason and this buffer is the same kind of
    // object.
    float* y_miss = scratch->y_miss;
    hipEvent_t probe = scratch->probe;

    // the first layer has no previous layer's experts: `y_miss` starts at zero, which is what "hits are empty in this
    // phase" means once every miss has been computed
    hip_check_log(hipMemcpyAsync(gr.parts_dev, y_miss, parts_bytes, hipMemcpyHostToDevice, cs), "hipMemcpyAsync");
    doorbell_reset(*s.db);
    uint32_t expected = 0;

    // **`pre[0]` IS LAUNCHED BEFORE THE LOOP SO EVERY ITERATION HAS THE SAME SHAPE**: poll the ring that
    // `pre[l]` published, run the pool on it, combine, then start layer `l+1`'s `pre`.
    //
    // SLOT 0 OF THE DUMP IS THE INPUT, not a layer output.  `s.R` holds the embedding broadcast to every stream
    // when this function is entered, which is the reference's `hc_init` node - so dumping it here is what splits
    // "the input to layer 0 is already wrong" from "layer 0 is wrong".
    if (dump_layers != nullptr) {
        const size_t n = (size_t) g.hc * (size_t) g.n_embd;
        const hipError_t de = hipMemcpyAsync(dump_layers, s.R, n * sizeof(float), hipMemcpyDeviceToHost, cs);
        if (de != hipSuccess) {
            err = "session_loop: dump the input residual: " + std::string(hipGetErrorString(de));
            return false;
        }
    }
    if (!stage_dense_layer(s, 0, cs, err)) return false;
    {
        const auto t0 = std::chrono::steady_clock::now();
        const hipError_t le = hipGraphLaunch(gr.execs[0], cs);
        if (le != hipSuccess) {
            err = "session_loop: launch pre[0]: " + std::string(hipGetErrorString(le));
            return false;
        }
        hip_check_log(hipEventRecord(probe, cs), "hipEventRecord");
        (void) t0;
    }

    for (int64_t l = 0; l < g.n_layers; ++l) {
        const auto t_launch = std::chrono::steady_clock::now();

        // ---- poll for the ring.  **THE DRIVER CALL IS NOW A FALLBACK, NOT THE MECHANISM.**
        const uint32_t want = ++expected;
        bool rang = false;
        bool mid_graph = false;
        // VOLATILE, because the device writes this through mapped pinned memory and a cached host line would
        // never see it.  Read through a volatile pointer so the compiler re-issues the load every iteration -
        // otherwise this whole spin collapses into `while (true) { }`.
        volatile uint32_t* const seq = s.db->h_seq;
        for (;;) {
            // **THE PER-ITERATION DRIVER CALL IS REQUIRED.**  Throttling it, with or without
            // `__threadfence_system()` in the ring kernel and a volatile read here, breaks the protocol.
            // The call is not merely flushing submission and it is not a missing fence either: the device's
            // write to mapped pinned memory becomes host-visible only when the driver is entered.  The fence and the volatile read are kept because they are correct and cost nothing -
            // without them the ring's ordering against `x_f`/`ids`/`weights` is unstated - but they do not
            // remove the need for the call, and nothing here should be read as claiming they do.
            const hipError_t q = hipEventQuery(probe);
            if (!rang && *seq >= want) {
                rang = true;
                mid_graph = (q != hipSuccess);
            }
            if (q == hipSuccess) break;                 // the graph has ended
            if (q != hipErrorNotReady) {
                err = "session_loop: query at layer " + std::to_string(l) + ": " + hipGetErrorString(q);
                return false;
            }
            if (rang) break;                             // rung, and the graph is still running: the overlap
            basalt::platform::cpu_relax();
        }
        if (mid_graph) ++gr.rings_mid_graph;
        // the window, from just before the launch to the instant the ring was seen
        const auto t_ring = std::chrono::steady_clock::now();
        gr.ms_to_ring += std::chrono::duration<double, std::milli>(t_ring - t_launch).count();
        if (!rang) {
            // The graph finished without the ring being observed.  `h_seq` is monotonic, so this is not a race
            // - it means the ring never happened; a captured event record is silently dropped, which looks the same.
            err = "session_loop: layer " + std::to_string(l) + " ended without ringing";
            return false;
        }

        // ---- **THE GPU'S HALF GOES FIRST, SO IT RUNS WHILE THE CPU DOES ITS HALF.**  `Launch` only enqueues:
        // the quantize and the grouped expert kernel land on `main_cs` and the GPU starts on them immediately,
        // while the host is still inside `pool` below.  Nothing here waits.
        if (hits != nullptr) hits(user, cs, HitPhase::Launch, s.db->h_ids, k);

        // ---- the pool, on the bytes the doorbell published.  **THESE ARE LAYER `l`'s EXPERTS.**
        if (pool != nullptr) pool(user, s.db->h_x_f, s.db->h_ids, s.db->h_weights, g.n_embd, k, y_miss);

        // ---- **AND THEY ARE COMBINED BY LAYER `l`, NOT BY LAYER `l+1`.**
        //
        // `moe_combine` multiplies `parts` by
        // THIS layer's `b.weights`, so `parts` must be THIS layer's expert outputs; copying the pool's answer
        // into `parts_dev` for the NEXT layer would compute
        // `sum_j w_{l+1}[j] * expert_{ids_l,j}(x_l)` - both the selection and the input one layer stale while
        // the weights were current.  That produces finite, fluent, deterministic tokens that are not the
        // model's, and no timing test can see it.
        hip_check_log(hipMemcpyAsync(gr.parts_dev, y_miss, parts_bytes, hipMemcpyHostToDevice, cs), "hipMemcpyAsync");
        // ---- **AND THEN THE COMBINE.**  Stream-ordered after the copy above, so `hit_out` is added to misses
        // that are already in `parts`, and before `post[l]`, whose `moe_combine` reads the sum.  A no-op when
        // there is no VRAM tier or nothing is resident, which is every layer until the cache warms.
        if (hits != nullptr) hits(user, cs, HitPhase::Combine, nullptr, 0);
        {
            const hipError_t pe = hipGraphLaunch(gr.posts[l], cs);
            if (pe != hipSuccess) {
                err = "session_loop: launch post[" + std::to_string(l) + "]: " + hipGetErrorString(pe);
                return false;
            }
        }
        // ---- the layer oracle.  `s.R` now holds layer `l`'s residual and keeps it until `post[l+1]` writes it, so
        // a copy enqueued HERE - after `post[l]`, before `pre[l+1]` - is ordered correctly by the stream alone.
        // Nothing is synchronised: the loop's existing final sync is what completes these.  See the note on
        // `dump_layers` in session.hpp for why this is an enqueue and not a read.
        if (dump_layers != nullptr) {
            const size_t n = (size_t) g.hc * (size_t) g.n_embd;
            const hipError_t de = hipMemcpyAsync(dump_layers + (size_t) (l + 1) * n, s.R, n * sizeof(float),
                                                   hipMemcpyDeviceToHost, cs);
            if (de != hipSuccess) {
                err = "session_loop: dump layer " + std::to_string(l) + ": " + hipGetErrorString(de);
                return false;
            }
        }
        if (!overlap) {
            // THE COMPARISON ARM.  The same sequence with the pipeline removed: the CPU does not start until the
            // layer is over, so nothing overlaps and the difference is attributable to the doorbell alone.
            if (hipStreamSynchronize(cs) != hipSuccess) {
                err = "session_loop: sync at layer " + std::to_string(l);
                return false;
            }
        }
        // ---- and layer l+1's routing starts.  `pre[l+1]` touches none of the buffers `post[l]` reads, because
        // the two are ordered on one stream and `pre[l+1]`'s first use of `bb.mixed`/`bb.inject` is its own
        // `gr_read`, which comes after `post[l]` has consumed them.
        if (l + 1 < g.n_layers) {
            if (!stage_dense_layer(s, l + 1, cs, err)) return false;
            const hipError_t ne = hipGraphLaunch(gr.execs[l + 1], cs);
            if (ne != hipSuccess) {
                err = "session_loop: launch pre[" + std::to_string(l + 1) + "]: " + hipGetErrorString(ne);
                return false;
            }
            hip_check_log(hipEventRecord(probe, cs), "hipEventRecord");
        }
        // ---- **THE SECOND HALF OF THE ROUND TRIP.**
        //
        // From seeing the ring to having queued the next `pre`.  Everything in here is a driver call, and on
        // the token path the GPU has nothing left to run for most of it - `pre[l]` has already rung, and
        // `post[l]` cannot start until this code launches it.  So this interval is GPU-idle time, and it is
        // the number that decides between fewer launches per layer and a faster kernel.
        //
        // It INCLUDES the `!overlap` synchronisation when that arm is selected, which is deliberate: that arm
        // exists to show what the pipeline is worth, and hiding its cost here would defeat the comparison.
        gr.ms_host += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_ring).count();
    }
    if (hipStreamSynchronize(cs) != hipSuccess) { err = "session_loop: final sync"; return false; }
    return true;
}

bool session_token(const WeightTable& tables, const ModelGeometry& g, int64_t pos, int32_t pos_base,
                   SessionState& s, const float* parts, void* stream, bool sync_every_layer,
                   std::string& err) {
    hipStream_t cs = (hipStream_t) stream;
    if (!conversation_ring_prepare_write(s, g, pos + (int64_t) pos_base, 1, stream, err)) return false;
    int64_t gdn_index = 0;

    for (int64_t l = 0; l < g.n_layers; ++l) {
        // THE GDN LAYERS EACH GET THEIR OWN STATE, and `GdnBuffers` carries it - so the session points the
        // shared scratch at the right slice before each call.  Sharing one state across 36 layers would make
        // every layer start from the previous layer's recurrence, which produces a perfectly finite answer.
        if (!is_qsa_layer(g, l)) {
            s.gdn.state = s.gdn_state + (size_t) gdn_index * gdn_state_floats(g);
            s.gdn.conv_state = s.gdn.state + (uint64_t) g.ssm_state_size * g.ssm_v_heads * g.ssm_state_size;
            ++gdn_index;
        }

        err.clear();
        // the layer's attention state: its own ordinal (`attn_state_index`: qwen4exp's QSA layers, Muse's every layer)
        QsaState& qst = s.qsa_states[attn_state_index(g, l)];
        if (!stage_dense_layer(s, l, cs, err)) {
            err = "layer " + std::to_string(l) + ": " + err;
            return false;
        }
        const bool ok = block_layer(tables, g, l, pos, pos_base, s.gdn, qst, s.qsa_bufs, s.moe, s.k,
                                    s.block, parts, stream, err, nullptr, s.ple.ready() ? &s.ple : nullptr);
        if (!ok) {
            err = "layer " + std::to_string(l) + ": " + err;
            return false;
        }

        if (sync_every_layer) {
            // THE DEBUG MODE, and its cost is the point: it is a real synchronisation after every layer.  It turns an
            // ASYNCHRONOUS error - a kernel reading a buffer a later layer wrote, or an out-of-range launch - into a
            // failure AT THE LAYER THAT CAUSED IT, instead of a wrong number 40 layers later or at the end of the token.
            const hipError_t e = hipStreamSynchronize(cs);
            if (e != hipSuccess) {
                err = "layer " + std::to_string(l) + ": " + hipGetErrorString(e);
                return false;
            }
        }
    }
    return true;
}

}  // namespace basalt::models::museglimmer::core

namespace basalt::models::museglimmer::core {

bool session_capture_token(const WeightTable& tables, const ModelGeometry& g, SessionState& s, float* parts_dev,
                           const float* y_miss_host, size_t parts_bytes, TokenGraph& tg, std::string& err,
                           const TokenHits* hits) {
    if (hits != nullptr && !hits->on()) { err = "session_capture_token: incomplete hit configuration"; return false; }
    if (tg.captured) return true;
    if (s.db == nullptr || s.db->d_flag == nullptr || s.db->d_seq == nullptr) {
        err = "session_capture_token: the doorbell has no flag";
        return false;
    }
    if (parts_dev == nullptr || y_miss_host == nullptr || parts_bytes == 0) {
        err = "session_capture_token: parts buffers are required";
        return false;
    }
    float* y_dev = nullptr;
    if (hipHostGetDevicePointer((void**) &y_dev, const_cast<float*>(y_miss_host), 0) != hipSuccess || !y_dev) {
        err = "session_capture_token: the parts staging is not mapped pinned memory";
        return false;
    }
    hipStream_t cs = nullptr;
    if (hipStreamCreate(&cs) != hipSuccess) { err = "session_capture_token: stream create failed"; return false; }
    if (hipStreamBeginCapture(cs, hipStreamCaptureModeThreadLocal) != hipSuccess) {
        hip_check_log(hipStreamDestroy(cs), "hipStreamDestroy");
        err = "session_capture_token: begin capture failed";
        return false;
    }
    bool ok = true;
    for (int64_t l = 0; l < g.n_layers && ok; ++l) {
        gdn_point_at(g, l, s);
        QsaState& qst = s.qsa_states[attn_state_index(g, l)];
        err.clear();
        ok = block_layer_pre(tables, g, l, 0, 0, s.gdn, qst, s.qsa_bufs, s.moe, s.k, s.block, (void*) cs, err, s.db,
                             s.ple.ready() ? &s.ple : nullptr);
        if (!ok) { err = "session_capture_token: pre layer " + std::to_string(l) + ": " + err; break; }
        if (hits != nullptr) {
            // After the ring (and the shared expert): the GPU's experts run while the CPU computes the misses.
            basalt::models::museglimmer::kernels::moe_hit_select(s.moe.ids, hits->d_res + l * hits->n_expert, (int) s.k,
                                            (int) hits->n_expert, hits->d_slot, hits->d_dst, hits->d_count, (void*) cs);
            basalt::kernels::quantize_q8_0_scaled(s.block.mixed, hits->x_q8, hits->x_scale, g.n_embd, (void*) cs);
            basalt::models::museglimmer::kernels::moe_hit_grouped_s2_dev(hits->cache_base, hits->d_slot, hits->d_dst, hits->d_count, s.k,
                                                    hits->blob, hits->x_q8, hits->scratch, hits->hit_out, (void*) cs,
                                                    hits->x_scale);
        }
        basalt::kernels::doorbell_wait(s.db->d_flag, s.db->d_seq, (void*) cs);
        // A kernel, not a memcpy node: a copy-engine node splits the driver's submission into extra flushes.
        basalt::kernels::copy_from_mapped(parts_dev, y_dev, (int64_t) (parts_bytes / sizeof(float)), (void*) cs);
        if (hits != nullptr)
            basalt::models::museglimmer::kernels::moe_hit_add(parts_dev, hits->hit_out, hits->d_dst, hits->d_count, s.k, g.n_embd, (void*) cs);
        ok = block_layer_post(tables, g, l, s.k, s.moe, s.block, parts_dev, (void*) cs, err);
        if (!ok) { err = "session_capture_token: post layer " + std::to_string(l) + ": " + err; break; }
    }
    hipGraph_t graph = nullptr;
    const hipError_t ce = hipStreamEndCapture(cs, &graph);
    hip_check_log(hipStreamDestroy(cs), "hipStreamDestroy");
    if (!ok) { if (graph) hip_check_log(hipGraphDestroy(graph), "hipGraphDestroy"); return false; }
    if (ce != hipSuccess) {
        err = std::string("session_capture_token: end capture: ") + hipGetErrorString(ce);
        return false;
    }
    const hipError_t ie = hipGraphInstantiateWithFlags(&tg.exec, graph, 0);
    hip_check_log(hipGraphDestroy(graph), "hipGraphDestroy");
    if (ie != hipSuccess) {
        err = std::string("session_capture_token: instantiate: ") + hipGetErrorString(ie);
        return false;
    }
    tg.captured = true;
    tg.n_layers = g.n_layers;
    tg.y_src = y_miss_host;
    tg.parts_bytes = parts_bytes;
    return true;
}

bool session_run_token(const ModelGeometry& g, int64_t pos, int32_t pos_base, SessionState& s, TokenGraph& tg,
                       PoolFn pool, void* user, float* y_miss_host, void* stream, std::string& err) {
    if (!tg.captured) { err = "session_run_token: not captured"; return false; }
    if (y_miss_host != tg.y_src) { err = "session_run_token: the staging buffer is not the captured one"; return false; }
    hipStream_t cs = (hipStream_t) stream;
    if (!conversation_ring_prepare_write(s, g, pos + (int64_t) pos_base, 1, stream, err)) return false;
    ++tg.calls;
    stage_token(g, pos, pos_base, s);
    if (s.dense_stream != nullptr && s.dense_stream->loaded()) {
        err = "session_capture_token: a whole-token graph cannot replay with a streamed dense layer slot";
        return false;
    }
    doorbell_reset(*s.db);
    const hipError_t le = hipGraphLaunch(tg.exec, cs);
    if (le != hipSuccess) { err = std::string("session_run_token: launch: ") + hipGetErrorString(le); return false; }
    (void) hipStreamQuery(cs);   // one flush, so the driver submits the graph now
    constexpr int flush_us = 2000;   // only notices faults
    volatile uint32_t* const seq = s.db->h_seq;
    volatile uint32_t* const flag = s.db->h_flag;
    using Clock = std::chrono::steady_clock;
    for (int64_t l = 0; l < g.n_layers; ++l) {
        const uint32_t want = (uint32_t) (l + 1);
        const auto t0 = Clock::now();
        auto last_flush = t0;
        uint32_t spins = 0;
        progress_at("token: waiting for the GPU to reach layer", l);
        while (*seq < want) {
            basalt::platform::cpu_relax();
            if ((++spins & 1023u) != 0) continue;
            const auto now = Clock::now();
            if (now - last_flush > std::chrono::microseconds(flush_us)) {
                // A slow ring: flush the submission queue once more, and notice a fault or a finished graph.
                last_flush = now;
                ++tg.flushes;
                const hipError_t q = hipStreamQuery(cs);
                if (q != hipErrorNotReady && *seq < want) {
                    err = "session_run_token: layer " + std::to_string(l) + " never rang (" +
                          (q == hipSuccess ? std::string("graph finished") : std::string(hipGetErrorString(q))) + ")";
                    return false;
                }
            }
            if (now - t0 > std::chrono::seconds(20)) {
                err = "session_run_token: timed out waiting for layer " + std::to_string(l);
                return false;
            }
        }
        basalt::platform::load_fence();   // the ring was seen: what it covers is read after it
        const auto t1 = Clock::now();
        progress_at("token: the CPU experts of layer", l);
        if (pool != nullptr) pool(user, s.db->h_x_f, s.db->h_ids, s.db->h_weights, g.n_embd, s.k, y_miss_host);
        std::atomic_thread_fence(std::memory_order_seq_cst);
        basalt::platform::store_fence();
        *flag = want;
        const auto t2 = Clock::now();
        tg.ms_wait += std::chrono::duration<double, std::milli>(t1 - t0).count();
        tg.ms_pool += std::chrono::duration<double, std::milli>(t2 - t1).count();
    }
    progress_at("token: waiting for the GPU to finish the token");
    const hipError_t se = hipStreamSynchronize(cs);
    if (se != hipSuccess) { err = std::string("session_run_token: ") + hipGetErrorString(se); return false; }
    progress_at("decode");
    progress_beat();
    return true;
}

void token_graph_free(TokenGraph& tg) {
    if (tg.exec) hip_check_log(hipGraphExecDestroy(tg.exec), "hipGraphExecDestroy");
    tg = TokenGraph{};
}

}  // namespace basalt::models::museglimmer::core
