// src/models/qwen4exp/kernels/qsa_select.cu - see include/basalt/models/qwen4exp/kernels/qsa_select.hpp.
#include <cstdlib>
#include <cstring>
#include "basalt/models/qwen4exp/kernels/qsa_select.hpp"
#include "basalt/models/qwen4exp/kernels/qsa_seg.hpp"
#include "basalt/kernels/pdl.hpp"

#include <hip/hip_runtime.h>

#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

void check_hip_status(hipError_t status, const char* operation) {
    if (status != hipSuccess) {
        basalt::log::error("basalt", "%s: %s", operation, hipGetErrorString(status));
        (void) hipGetLastError();
        std::exit(1);
    }
}

constexpr int IDX_DIM = 128, IDX_HEADS = 4, R = 4;
constexpr int kQsaWave = 64;
constexpr unsigned long long kQsaMask = 0xffffffffffffffffull;
constexpr int SCORE_WAVES = 4;
constexpr int TOPK_T = 256;

__device__ __forceinline__ uint32_t order_key(float s) {
    const float v = s + 0.0f;
    if (!(v == v)) return 0u;
    const uint32_t b = __float_as_uint(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

__global__ void __launch_bounds__(SCORE_WAVES * kQsaWave)
block_scores_kernel(const float* __restrict__ pooled, const float* __restrict__ dead, const float* __restrict__ q_idx,
                    const int32_t* __restrict__ steps, int64_t max_blocks, float* __restrict__ out) {
    const int64_t qi = blockIdx.y;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int wave = threadIdx.x / kQsaWave, lane = threadIdx.x % kQsaWave;
    const int64_t b = (int64_t) blockIdx.x * SCORE_WAVES + wave;
    if (b > n_bid || b >= max_blocks) return;
    const float* key = b == n_bid ? dead : pooled + b * IDX_DIM;
    const float2 k2 = *reinterpret_cast<const float2*>(key + lane * 2);
    const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 2;
    float score = 0.0f;
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) {
        const float2 q2 = *reinterpret_cast<const float2*>(q + h * IDX_DIM);
        float dot = k2.x * q2.x + k2.y * q2.y;
#pragma unroll
        for (int offset = kQsaWave / 2; offset > 0; offset >>= 1)
            dot += __shfl_xor_sync(kQsaMask, dot, offset, kQsaWave);
        score += dot > 0.0f ? dot : 0.0f;
    }
    if (lane == 0) {
        if (b == n_bid && n_kv % R != 0) score += 1e9f;
        out[qi * max_blocks + b] = score;
    }
}

__global__ void __launch_bounds__(TOPK_T) block_topk_kernel(const float* __restrict__ scores,
                                                            const int32_t* __restrict__ steps, int64_t max_blocks,
                                                            int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[256];
    __shared__ int s_a[TOPK_T], s_b[TOPK_T];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x;
    if (n_kv <= width) {                               // everything is selected: the identity, ascending
        for (int64_t j = t; j < n_kv; j += TOPK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;                      // blocks 0..n_bid, the last possibly empty
    const int64_t per = (nb + TOPK_T - 1) / TOPK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    // ---- radix select: the largest key thr with (cells with key >= thr) >= width, 8 bits at a time
    uint32_t prefix = 0;
    int above = 0;                                     // cells strictly above the digits fixed so far
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = t; i < 256; i += TOPK_T) hist[i] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = b0; b < b1; ++b) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t k = order_key(sc[b]);
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[(k >> shift) & 255], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + hist[d] >= width) break;
                cum += hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int64_t eq_budget = width - above;          // cells equal to thr that fit, lowest index first
    // ---- per-thread counts of cells above and at the threshold, then their exclusive prefixes
    int gt = 0, eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    s_a[t] = gt;
    s_b[t] = eq;
    __syncthreads();
    if (t == 0) {
        int ag = 0, ae = 0;
        for (int i = 0; i < TOPK_T; ++i) {
            const int g = s_a[i], e = s_b[i];
            s_a[i] = ag; s_b[i] = ae;
            ag += g; ae += e;
        }
    }
    __syncthreads();
    const int64_t eq_before = s_b[t];
    int64_t my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int sel = gt + (int) my_eq;
    __syncthreads();
    s_a[t] = sel;
    __syncthreads();
    if (t == 0) {
        int a = 0;
        for (int i = 0; i < TOPK_T; ++i) { const int c = s_a[i]; s_a[i] = a; a += c; }
    }
    __syncthreads();
    int64_t wpos = s_a[t];
    int64_t eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t k = order_key(sc[b]);
        if (k > thr) {
            for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
        } else if (k == thr) {
            for (int c = 0; c < w && eq_left > 0; ++c, --eq_left) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}




// ---- the same top-k with each query's keys read once: 1,024 threads hold up to TK_PER consecutive blocks' keys in
// registers (contexts up to 4 * 1024 * TK_PER cells), per-warp histograms, block-wide scans. The selection rule is
// block_topk_kernel's (radix threshold, ties to the lowest index, cells ascending): identical ids.
constexpr int TK_T = 1024;
constexpr int TK_WAVES = TK_T / kQsaWave;
constexpr int TK_PER = 33;
constexpr int TK_PER_MAX = TK_PER;

__device__ __forceinline__ int block_excl_scan(int value, int* wave_prefix, int& total) {
    const int lane = threadIdx.x % kQsaWave;
    const int wave = threadIdx.x / kQsaWave;
    int inclusive = value;
#pragma unroll
    for (int offset = 1; offset < kQsaWave; offset <<= 1) {
        const int other = __shfl_up_sync(kQsaMask, inclusive, offset, kQsaWave);
        if (lane >= offset) inclusive += other;
    }
    if (lane == kQsaWave - 1) wave_prefix[wave] = inclusive;
    __syncthreads();
    if (wave == 0) {
        const int wave_value = lane < TK_WAVES ? wave_prefix[lane] : 0;
        int prefix = wave_value;
#pragma unroll
        for (int offset = 1; offset < kQsaWave; offset <<= 1) {
            const int other = __shfl_up_sync(kQsaMask, prefix, offset, kQsaWave);
            if (lane >= offset) prefix += other;
        }
        if (lane < TK_WAVES) wave_prefix[lane] = prefix - wave_value;
        if (lane == TK_WAVES - 1) wave_prefix[TK_WAVES] = prefix;
    }
    __syncthreads();
    const int exclusive = wave_prefix[wave] + inclusive - value;
    total = wave_prefix[TK_WAVES];
    __syncthreads();
    return exclusive;
}

// Called by warp zero after the per-warp histograms have been folded into one.
__device__ __forceinline__ void choose_topk_digit(const int* bins, int64_t width, int above,
                                                  int& digit, int& above_digit) {
    const int lane = threadIdx.x % kQsaWave;
    int local_bins[4], local_count = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        local_bins[i] = bins[lane * 4 + i];
        local_count += local_bins[i];
    }
    int suffix = local_count;
#pragma unroll
    for (int offset = 1; offset < kQsaWave; offset <<= 1) {
        const int other = __shfl_down_sync(kQsaMask, suffix, offset, kQsaWave);
        if (lane + offset < kQsaWave) suffix += other;
    }
    int cumulative = above + suffix - local_count;
    int selected_digit = -1;
    int selected_above = 0;
#pragma unroll
    for (int i = 3; i >= 0; --i) {
        if (selected_digit < 0 && cumulative + local_bins[i] >= width) {
            selected_digit = lane * 4 + i;
            selected_above = cumulative;
        }
        cumulative += local_bins[i];
    }
    const unsigned long long hit = __ballot_sync(kQsaMask, selected_digit >= 0);
    if (hit != 0ull) {
        const int source = 63 - __clzll(hit);
        selected_digit = __shfl_sync(kQsaMask, selected_digit, source, kQsaWave);
        selected_above = __shfl_sync(kQsaMask, selected_above, source, kQsaWave);
    } else {
        selected_digit = 0;
        selected_above = above + suffix - local_bins[0];
    }
    if (lane == 0) {
        digit = selected_digit;
        above_digit = selected_above;
    }
}

template <int PER>
__global__ void __launch_bounds__(TK_T) block_topk_reg_kernel(const float* __restrict__ scores,
                                                              const int32_t* __restrict__ steps, int64_t max_blocks,
                                                              int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[TK_WAVES][256];
    __shared__ int s_wave[TK_WAVES + 1];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t % kQsaWave, wave = t / kQsaWave;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;
    const int64_t b0 = (int64_t) t * per, b1 = (b0 + per < nb) ? b0 + per : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) key[j] = (b0 + j < b1) ? order_key(sc[b0 + j]) : 0u;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += kQsaWave) hist[wave][i] = 0;
        __syncwarp();
        const uint32_t high_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            const int64_t b = b0 + j;
            if (b >= b1) break;
            const int w = weight(b);
            if (w == 0) continue;
            if ((key[j] & high_mask) == (prefix & high_mask))
                atomicAdd(&hist[wave][(key[j] >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {
            int sum = 0;
#pragma unroll
            for (int other_wave = 0; other_wave < TK_WAVES; ++other_wave)
                sum += hist[other_wave][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (wave == 0) choose_topk_digit(hist[0], width, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t threshold = prefix;
    const int64_t equal_budget = width - above;
    int greater = 0, equal = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > threshold) greater += w;
        else if (key[j] == threshold) equal += w;
    }
    int total;
    const int equal_before = block_excl_scan(equal, s_wave, total);
    int64_t take_equal = equal_budget - equal_before;
    if (take_equal < 0) take_equal = 0;
    if (take_equal > equal) take_equal = equal;
    const int selected = greater + (int) take_equal;
    int64_t output_pos = block_excl_scan(selected, s_wave, total);
    int64_t equal_left = take_equal;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int64_t b = b0 + j;
        if (b >= b1) break;
        const int w = weight(b);
        if (w == 0) continue;
        if (key[j] > threshold) {
            for (int cell = 0; cell < w; ++cell) out[output_pos++] = (int32_t) (b * R + cell);
        } else if (key[j] == threshold) {
            for (int cell = 0; cell < w && equal_left > 0; ++cell, --equal_left)
                out[output_pos++] = (int32_t) (b * R + cell);
        }
    }
}

// ---- a query with more blocks than the register kernel holds (contexts past 4 * 1024 * TK_PER cells): the register
// kernel's threads, per-warp histograms and warp scans, with each key read from memory again on every pass.  A
// histogram has no order, so on the four radix passes thread t reads blocks t, t + 1024, ...: a warp reads 32
// neighbours at a time.  The cells are emitted ascending in the order (warp, row, lane): warp w holds the `per` rows
// of 32 consecutive blocks from block w * 32 * per.  block_topk_kernel's selection rule (radix threshold, ties to the
// lowest index): identical ids.
__global__ void __launch_bounds__(TK_T) block_topk_wide_kernel(const float* __restrict__ scores,
                                                               const int32_t* __restrict__ steps, int64_t max_blocks,
                                                               int64_t cap, int32_t* __restrict__ ids) {
    __shared__ int hist[TK_WAVES][256];
    __shared__ int s_gt[TK_WAVES], s_eq[TK_WAVES];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t % kQsaWave, wave = t / kQsaWave;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += TK_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int64_t nb = n_bid + 1;
    const int64_t per = (nb + TK_T - 1) / TK_T;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = lane; i < 256; i += kQsaWave) hist[wave][i] = 0;
        __syncwarp();
        const uint32_t high_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = t; b < nb; b += TK_T) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t key = order_key(sc[b]);
            if ((key & high_mask) == (prefix & high_mask))
                atomicAdd(&hist[wave][(key >> shift) & 255], w);
        }
        __syncthreads();
        if (t < 256) {
            int sum = 0;
            for (int other_wave = 0; other_wave < TK_WAVES; ++other_wave) sum += hist[other_wave][t];
            hist[0][t] = sum;
        }
        __syncthreads();
        if (wave == 0) choose_topk_digit(hist[0], width, above, s_digit, s_above);
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t threshold = prefix;
    const int equal_budget = (int) (width - above);
    const int64_t wave_base = (int64_t) wave * kQsaWave * per;
    int greater = 0, equal = 0;
    for (int64_t b = wave_base + lane; b < nb && b < wave_base + kQsaWave * per; b += kQsaWave) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t key = order_key(sc[b]);
        if (key > threshold) greater += w;
        else if (key == threshold) equal += w;
    }
#pragma unroll
    for (int offset = kQsaWave / 2; offset > 0; offset >>= 1) {
        greater += __shfl_xor_sync(kQsaMask, greater, offset, kQsaWave);
        equal += __shfl_xor_sync(kQsaMask, equal, offset, kQsaWave);
    }
    if (lane == 0) {
        s_gt[wave] = greater;
        s_eq[wave] = equal;
    }
    __syncthreads();
    if (t == 0) {
        int equal_before = 0, selected_before = 0;
        for (int other_wave = 0; other_wave < TK_WAVES; ++other_wave) {
            const int wave_greater = s_gt[other_wave], wave_equal = s_eq[other_wave];
            const int take = equal_budget - equal_before < 0 ? 0 :
                             (equal_budget - equal_before > wave_equal ? wave_equal : equal_budget - equal_before);
            s_gt[other_wave] = selected_before;
            s_eq[other_wave] = equal_before;
            selected_before += wave_greater + take;
            equal_before += wave_equal;
        }
    }
    __syncthreads();
    int run_selected = s_gt[wave], run_equal = s_eq[wave];
    for (int64_t row = wave_base; row < nb && row < wave_base + kQsaWave * per; row += kQsaWave) {
        const int64_t b = row + lane;
        const int w = b < nb ? weight(b) : 0;
        const uint32_t key = w ? order_key(sc[b]) : 0u;
        const int my_greater = (w && key > threshold) ? w : 0;
        const int my_equal = (w && key == threshold) ? w : 0;
        if (__ballot_sync(kQsaMask, (my_greater | my_equal) != 0) == 0ull) continue;
        int equal_prefix = my_equal;
#pragma unroll
        for (int offset = 1; offset < kQsaWave; offset <<= 1) {
            const int other = __shfl_up_sync(kQsaMask, equal_prefix, offset, kQsaWave);
            if (lane >= offset) equal_prefix += other;
        }
        const int left = equal_budget - (run_equal + equal_prefix - my_equal);
        const int take = left < 0 ? 0 : (left > my_equal ? my_equal : left);
        const int my_selected = my_greater + take;
        int selected_prefix = my_selected;
#pragma unroll
        for (int offset = 1; offset < kQsaWave; offset <<= 1) {
            const int other = __shfl_up_sync(kQsaMask, selected_prefix, offset, kQsaWave);
            if (lane >= offset) selected_prefix += other;
        }
        int32_t* dst = out + run_selected + selected_prefix - my_selected;
        for (int cell = 0; cell < my_selected; ++cell)
            dst[cell] = (int32_t) (b * R + cell);
        run_equal += __shfl_sync(kQsaMask, equal_prefix, kQsaWave - 1, kQsaWave);
        run_selected += __shfl_sync(kQsaMask, selected_prefix, kQsaWave - 1, kQsaWave);
    }
}


}  // namespace

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks,
                      bool skip_identity) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        basalt::log::error("basalt", "qsa_block_scores: unsupported indexer geometry");
        std::exit(1);
    }
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid (C-1)
    if (nq <= MQ && active_blocks <= 0) {   // no active count: decode (captured or not) and prefill's pooled16
        static int grid_of[64] = {};   // two CTAs per multiprocessor
        int dev = 0;
        check_hip_status(hipGetDevice(&dev), "qsa_block_scores device query");
        if (dev < 0 || dev >= 64) {
            basalt::log::error("basalt", "qsa_block_scores: invalid HIP device ordinal %d", dev);
            std::exit(1);
        }
        if (grid_of[dev] == 0) {
            int sms = 0;
            check_hip_status(hipDeviceGetAttribute(&sms, hipDeviceAttributeMultiprocessorCount, dev),
                             "qsa_block_scores multiprocessor query");
            grid_of[dev] = 2 * (sms > 0 ? sms : 64);
        }
        const dim3 g((unsigned) grid_of[dev]);
        if (nq <= 2)
            launch_pdl(block_scores_rg_kernel<2>, g, dim3(SCORE_WAVES * kQsaWave), 0, reinterpret_cast<hipStream_t>(stream), pooled, dead, q_idx,
                       steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        else if (nq <= 4)
            launch_pdl(block_scores_rg_kernel<4>, g, dim3(SCORE_WAVES * kQsaWave), 0, reinterpret_cast<hipStream_t>(stream), pooled, dead, q_idx,
                       steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        else {   // rows of four queries side by side, the grid's CTAs split between them; a later row's key reads
                 // mostly hit L2
            const unsigned rows = (unsigned) ((nq + 3) / 4);
            launch_pdl(block_scores_rg_kernel<4>, dim3(g.x / rows > 0 ? g.x / rows : 1u, rows), dim3(SCORE_WAVES * kQsaWave), 0,
                       reinterpret_cast<hipStream_t>(stream), pooled, dead, q_idx, steps, (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
        }
        const hipError_t e = hipGetLastError();
        if (e != hipSuccess) { basalt::log::error("basalt", "qsa_block_scores rg: %s", hipGetErrorString(e)); std::exit(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const dim3 grid((unsigned) ((reach + SCORE_WAVES - 1) / SCORE_WAVES), (unsigned) nq);
    block_scores_kernel<<<grid, SCORE_WAVES * kQsaWave, 0, reinterpret_cast<hipStream_t>(stream)>>>(pooled, dead, q_idx, steps, max_blocks,
                                                                              scores);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { basalt::log::error("basalt", "qsa_block_scores: %s", hipGetErrorString(e)); std::exit(1); }
}

void qsa_block_scores_seg(const QsaSegTable& t, const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                          const QsaShapes& s, float* scores, void* stream, bool skip_identity) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQS || t.n_rows < nq) {
        basalt::log::error("basalt", "qsa_block_scores_seg: unsupported indexer geometry or row count");
        std::exit(1);
    }
    launch_pdl(block_scores_seg_kernel, dim3(256), dim3(SCORE_WAVES * kQsaWave), 0, reinterpret_cast<hipStream_t>(stream), t, q_idx, steps,
               (int) nq, max_blocks, scores, skip_identity ? 1 : 0);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { basalt::log::error("basalt", "qsa_block_scores_seg: %s", hipGetErrorString(e)); std::exit(1); }
}



void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        basalt::log::error("basalt", "qsa_block_topk: unsupported geometry or cap");
        std::exit(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, reinterpret_cast<hipStream_t>(stream)>>>(scores, steps, max_blocks, cap, ids);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { basalt::log::error("basalt", "qsa_block_topk: %s", hipGetErrorString(e)); std::exit(1); }
}

bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream) {
    (void) scores;
    (void) steps;
    (void) nq;
    (void) max_blocks;
    (void) cap;
    (void) s;
    (void) ids;
    (void) stream;
    return false;
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells), else the same threads reading
    // them from memory; the same ids
    if (nq <= 0) return;
    const int64_t reach = max_blocks;
    const int64_t fit = (int64_t) TK_T * TK_PER;
    constexpr int64_t kWideMinBlocks = 4608;   // a prompt batch below ~18K cells is faster on the reference kernel
    if (reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        basalt::log::error("basalt", "qsa_block_topk: unsupported geometry or cap");
        std::exit(1);
    }
    if (reach > fit)   // past the register kernel's reach
        block_topk_wide_kernel<<<(unsigned) nq, TK_T, 0, reinterpret_cast<hipStream_t>(stream)>>>(scores, steps, max_blocks, cap, ids);
    else
    if (reach <= (int64_t) TK_T * TK_PER)
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, reinterpret_cast<hipStream_t>(stream)>>>(scores, steps, max_blocks, cap, ids);
    else
        block_topk_reg_kernel<TK_PER_MAX><<<(unsigned) nq, TK_T, 0, reinterpret_cast<hipStream_t>(stream)>>>(scores, steps, max_blocks, cap, ids);
    const hipError_t e = hipGetLastError();
    if (e != hipSuccess) { basalt::log::error("basalt", "qsa_block_topk: %s", hipGetErrorString(e)); std::exit(1); }
}



}  // namespace basalt::kernels
