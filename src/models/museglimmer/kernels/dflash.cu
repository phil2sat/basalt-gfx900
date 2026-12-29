#include "basalt/models/museglimmer/kernels/dflash.hpp"

#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>

namespace basalt::models::museglimmer::kernels {
namespace {

constexpr int kThreads = 256;
constexpr int kWave = 64;
constexpr unsigned long long kFullMask = 0xffffffffffffffffull;

void check_launch(const char* name) {
    const hipError_t error = hipPeekAtLastError();
    if (error != hipSuccess) {
        std::fprintf(stderr, "DFlash kernel %s: %s\n", name, hipGetErrorString(error));
        std::abort();
    }
}



__global__ void dflash_store_kv_kernel(const float* __restrict__ key_rows,
                                       const float* __restrict__ value_rows,
                                       const float* __restrict__ key_norm,
                                       uint16_t* __restrict__ key_cache,
                                       uint16_t* __restrict__ value_cache,
                                       int kv_heads, int head_dim, int64_t pos0, int64_t cache_capacity,
                                       int rope_dims, float theta, float rope_scale, float rms_epsilon) {
    const int row = (int) blockIdx.x;
    const int head = (int) blockIdx.y;
    const int lane = (int) threadIdx.x;
    if (head_dim != 128 || rope_dims != 128) return;

    const float* k = key_rows + ((int64_t) row * kv_heads + head) * head_dim;
    const float* v = value_rows + ((int64_t) row * kv_heads + head) * head_dim;
    const float k0 = k[lane];
    const float k1 = k[lane + 64];
    float sum = fmaf(k0, k0, k1 * k1);
#pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1)
        sum += __shfl_xor_sync(kFullMask, sum, offset, kWave);
    const float inv = rsqrtf(sum * (1.0f / (float) head_dim) + rms_epsilon);
    const float n0 = k0 * inv * key_norm[lane];
    const float n1 = k1 * inv * key_norm[lane + 64];

    const int64_t pos = pos0 + row;
    const float angle = ((float) pos / rope_scale) *
                        powf(theta, -2.0f * (float) lane / (float) rope_dims);
    float sn = 0.0f, cs = 1.0f;
    __sincosf(angle, &sn, &cs);
    const float rk0 = fmaf(-n1, sn, n0 * cs);
    const float rk1 = fmaf(n0, sn, n1 * cs);

    const uint64_t cell = (uint64_t) (pos % cache_capacity);
    const uint64_t base = (cell * (uint64_t) kv_heads + (uint64_t) head) * (uint64_t) head_dim;
    key_cache[base + (uint64_t) lane] = __half_as_ushort(__float2half_rn(rk0));
    key_cache[base + (uint64_t) lane + 64] = __half_as_ushort(__float2half_rn(rk1));
    value_cache[base + (uint64_t) lane] = __half_as_ushort(__float2half_rn(v[lane]));
    value_cache[base + (uint64_t) lane + 64] = __half_as_ushort(__float2half_rn(v[lane + 64]));
}

__device__ __forceinline__ float2 dflash_load_half2(const uint16_t* values) {
    return __half22float2(*reinterpret_cast<const __half2*>(values));
}

// One wave handles one (KV head, query row). Four query heads sharing the KV head are
// processed serially so the 128-dimensional online-softmax state stays in registers.
__global__ void __launch_bounds__(64) dflash_block_attn_kernel(
    const float* __restrict__ q, const uint16_t* __restrict__ key_cache,
    const uint16_t* __restrict__ value_cache, int query_heads, int kv_heads,
    int64_t pos0, int64_t hi, int64_t window, int64_t cache_capacity, float* __restrict__ out) {
    const int lane = (int) threadIdx.x;
    const int query_head = (int) blockIdx.x;
    const int row = (int) blockIdx.y;
    const int queries_per_kv = query_heads / kv_heads;
    const int kv_head = query_head / queries_per_kv;
    // the sliding window is per query row: row r sits at pos0 + r and sees [pos0 + r - window + 1, hi).
    // (llama.cpp only shares one window across a whole block for DSpark's block_uniform, not for DFlash)
    const int64_t first = max((int64_t) 0, pos0 + (int64_t) row - window + 1);
    const float scale = rsqrtf(128.0f);

    // One wave handles one query head and one query row. Mapping each query head
    // to its own wave exposes four times as much parallelism as serializing the
    // four query heads that share a KV head.
    const float* query = q + ((int64_t) row * query_heads + query_head) * 128 + 2 * lane;
    const float q0 = query[0];
    const float q1 = query[1];

    float maximum = -INFINITY;
    float denominator = 0.0f;
    float accumulator0 = 0.0f;
    float accumulator1 = 0.0f;

    for (int64_t position = first; position < hi; ++position) {
        const int64_t cell = position % cache_capacity;
        const int64_t kv_base = (cell * kv_heads + kv_head) * 128 + 2 * lane;
        const float2 key = dflash_load_half2(key_cache + kv_base);
        float dot = q0 * key.x + q1 * key.y;
#pragma unroll
        for (int offset = 32; offset > 0; offset >>= 1)
            dot += __shfl_xor_sync(kFullMask, dot, offset, kWave);

        const float score = dot * scale;
        const float next_maximum = fmaxf(maximum, score);
        const float old_factor = expf(maximum - next_maximum);
        const float new_factor = expf(score - next_maximum);
        const float2 value = dflash_load_half2(value_cache + kv_base);
        denominator = denominator * old_factor + new_factor;
        accumulator0 = accumulator0 * old_factor + new_factor * value.x;
        accumulator1 = accumulator1 * old_factor + new_factor * value.y;
        maximum = next_maximum;
    }

    float* destination = out + ((int64_t) row * query_heads + query_head) * 128 + 2 * lane;
    const float inverse = denominator > 0.0f ? 1.0f / denominator : 0.0f;
    destination[0] = accumulator0 * inverse;
    destination[1] = accumulator1 * inverse;
}

__global__ void dflash_scale_kernel(float* __restrict__ values, int64_t count, float scale) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) values[i] *= scale;
}


__global__ void dflash_ingest_verify_taps_kernel(const float* __restrict__ verify_taps,
                                                  float* __restrict__ features,
                                                  int verify_stride, int source_row,
                                                  int rows, int hidden, int tap_count) {
    const int64_t index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) rows * tap_count * hidden;
    if (index >= total) return;
    const int col = (int) (index % hidden);
    const int tap_row = (int) (index / hidden);
    const int tap = tap_row % tap_count;
    const int row = tap_row / tap_count;
    const int64_t source = ((int64_t) tap * verify_stride + source_row + row) * hidden + col;
    features[index] = verify_taps[source];
}

__global__ void dflash_capture_tap_kernel(const float* __restrict__ hidden,
                                          float* __restrict__ features,
                                          int rows, int hidden_width, int tap, int tap_count) {
    const int64_t index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) rows * hidden_width;
    if (index >= total) return;
    const int row = (int) (index / hidden_width);
    const int col = (int) (index - (int64_t) row * hidden_width);
    features[((int64_t) row * tap_count + tap) * hidden_width + col] =
        hidden[(int64_t) row * hidden_width + col];
}

__global__ void dflash_conv2_kernel(const float* __restrict__ x,
                                    const float* __restrict__ dynamic,
                                    const float* __restrict__ base,
                                    float* __restrict__ out,
                                    int rows, int hidden, int group_size,
                                    int kernel_size, int side) {
    const int64_t index = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) rows * hidden;
    if (index >= total) return;

    const int row = (int) (index / hidden);
    const int channel = (int) (index - (int64_t) row * hidden);
    const int group = channel / group_size;
    const int groups = hidden / group_size;
    const int dynamic_stride = groups * kernel_size * 2;

    float value = 0.0f;
    for (int tap = 0; tap < kernel_size; ++tap) {
        const int source_row = row - tap;
        if (source_row < 0) continue;
        const int base_index = channel + hidden * (tap + kernel_size * side);
        // conv_proj rows are [side][tap][group], the group running fastest (llama.cpp build_dflash2_conv)
        const int dynamic_index = row * dynamic_stride + (side * kernel_size + tap) * groups + group;
        const float coefficient = base[base_index] + dynamic[dynamic_index];
        value = fmaf(coefficient, x[(int64_t) source_row * hidden + channel], value);
    }
    out[index] = value;
}

// Phase 1: each block's top-k candidates (they depend on the logits only).
__global__ void dflash_lattice_topk_kernel(const float* __restrict__ logits,
                                           float* __restrict__ lattice,
                                           int rows, int vocab, int stride, int top_k,
                                           float logit_scale, float softcap, bool softcap_after_correction) {
    const int row = (int) blockIdx.x + 1;
    if (row >= rows) return;

    __shared__ float local_values[kThreads * 16];
    __shared__ int32_t local_ids[kThreads * 16];
    __shared__ float best_values[16];
    __shared__ int32_t best_ids[16];

    const int tid = (int) threadIdx.x;
    float values[16];
    int32_t ids[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        values[k] = -INFINITY;
        ids[k] = 0x7fffffff;
    }

    const float* row_logits = logits + (int64_t) row * vocab;
    for (int token = tid; token < vocab; token += kThreads) {
        const float scaled = row_logits[token] * logit_scale;
        const float score = !softcap_after_correction && softcap > 0.0f
            ? softcap * tanhf(scaled / softcap) : scaled;
        int insert = -1;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (score > values[k] || (score == values[k] && token < ids[k])) {
                insert = k;
                break;
            }
        }
        if (insert >= 0) {
#pragma unroll
            for (int k = 15; k > 0; --k) {
                if (k > insert) {
                    values[k] = values[k - 1];
                    ids[k] = ids[k - 1];
                }
            }
            values[insert] = score;
            ids[insert] = token;
        }
    }

#pragma unroll
    for (int k = 0; k < 16; ++k) {
        local_values[tid * 16 + k] = values[k];
        local_ids[tid * 16 + k] = ids[k];
    }
    __syncthreads();

    if (tid == 0) {
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            best_values[k] = -INFINITY;
            best_ids[k] = 0x7fffffff;
        }
        for (int i = 0; i < kThreads * 16; ++i) {
            const float score = local_values[i];
            const int32_t token = local_ids[i];
            int insert = -1;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (score > best_values[k] || (score == best_values[k] && token < best_ids[k])) {
                    insert = k;
                    break;
                }
            }
            if (insert >= 0) {
                for (int k = 15; k > insert; --k) {
                    best_values[k] = best_values[k - 1];
                    best_ids[k] = best_ids[k - 1];
                }
                best_values[insert] = score;
                best_ids[insert] = token;
            }
        }
    }
    __syncthreads();

    float* lattice_row = lattice + (int64_t) row * stride;
    if (tid < top_k) lattice_row[tid] = (float) best_ids[tid];
}

// Phase 1, parallel over the vocabulary: kTopkChunks blocks per row keep their slice's 16 best, one more block per row
// merges them.  Same order as dflash_lattice_topk_kernel (higher score, then lower id), so the same ids.
constexpr int kTopkChunks = 64;

struct TopkPair { float score; int32_t id; };

__device__ __forceinline__ bool topk_before(float s, int32_t i, float bs, int32_t bi) {
    return s > bs || (s == bs && i < bi);
}

__device__ __forceinline__ void topk_insert(TopkPair (&best)[16], float score, int32_t id) {
    if (!topk_before(score, id, best[15].score, best[15].id)) return;
    int k = 15;
    while (k > 0 && topk_before(score, id, best[k - 1].score, best[k - 1].id)) {
        best[k] = best[k - 1];
        --k;
    }
    best[k].score = score;
    best[k].id = id;
}

// The block's `count` best of its threads' sorted lists: one reduction over the list heads per place.
__device__ __forceinline__ void topk_reduce(const TopkPair (&best)[16], TopkPair* __restrict__ out, int count) {
    __shared__ TopkPair head[kThreads];
    const int tid = (int) threadIdx.x;
    int next = 0;
    for (int k = 0; k < count; ++k) {
        head[tid] = next < 16 ? best[next] : TopkPair{-INFINITY, 0x7fffffff};
        for (int off = kThreads / 2; off > 0; off >>= 1) {
            __syncthreads();
            if (tid < off && topk_before(head[tid + off].score, head[tid + off].id, head[tid].score, head[tid].id))
                head[tid] = head[tid + off];
        }
        __syncthreads();
        const TopkPair win = head[0];
        if (tid == 0) out[k] = win;
        if (next < 16 && best[next].id == win.id) ++next;
        __syncthreads();
    }
}

__global__ void dflash_topk_slice_kernel(const float* __restrict__ logits, TopkPair* __restrict__ slices, int vocab,
                                         float logit_scale, float softcap, bool softcap_after_correction) {
    const int chunk = (int) blockIdx.x, row = (int) blockIdx.y + 1;
    const float* row_logits = logits + (int64_t) row * vocab;
    TopkPair best[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) best[k] = TopkPair{-INFINITY, 0x7fffffff};
    for (int token = chunk * kThreads + (int) threadIdx.x; token < vocab; token += kTopkChunks * kThreads) {
        const float scaled = row_logits[token] * logit_scale;
        const float score = !softcap_after_correction && softcap > 0.0f ? softcap * tanhf(scaled / softcap) : scaled;
        topk_insert(best, score, token);
    }
    topk_reduce(best, slices + (int64_t) ((row - 1) * kTopkChunks + chunk) * 16, 16);
}

__global__ void dflash_topk_merge_kernel(const TopkPair* __restrict__ slices, float* __restrict__ lattice, int stride,
                                         int top_k) {
    const int row = (int) blockIdx.x + 1, tid = (int) threadIdx.x;
    const TopkPair* in = slices + (int64_t) (row - 1) * kTopkChunks * 16;
    TopkPair best[16];
#pragma unroll
    for (int k = 0; k < 16; ++k) best[k] = TopkPair{-INFINITY, 0x7fffffff};
    for (int i = tid; i < kTopkChunks * 16; i += kThreads) topk_insert(best, in[i].score, in[i].id);
    __shared__ TopkPair merged[16];
    topk_reduce(best, merged, top_k);
    __syncthreads();
    if (tid < top_k) lattice[(int64_t) row * stride + tid] = (float) merged[tid].id;
}

// The slices' buffer of a stream (kept for the process): rows - 1 <= 15.
TopkPair* topk_slices(void* stream) {
    static std::mutex mu;
    static std::map<void*, TopkPair*> buffers;
    const std::lock_guard<std::mutex> lock(mu);
    TopkPair*& p = buffers[stream];
    if (p == nullptr && hipMalloc(&p, sizeof(TopkPair) * 15 * kTopkChunks * 16) != hipSuccess) {
        std::fprintf(stderr, "DFlash selector: no memory for the top-k slices\n");
        std::abort();
    }
    return p;
}

// Phase 2: one thread per (previous candidate, current candidate) edge.  It reads the candidate ids of rows
// row and row-1 from the lattice, which phase 1 of the launch has already written (the same kernel could not
// do that: rows run in different blocks, so a block read row-1 before its block had written it).
__global__ void dflash_lattice_scores_kernel(const float* __restrict__ logits,
                                             const float* __restrict__ gate,
                                             const uint16_t* __restrict__ predecessor,
                                             const uint16_t* __restrict__ successor,
                                             const int32_t* __restrict__ anchor,
                                             float* __restrict__ lattice,
                                             int rows, int vocab, int stride, int top_k,
                                             int rank, float logit_scale, float softcap, bool softcap_after_correction) {
    const int row = (int) blockIdx.x + 1;
    if (row >= rows) return;
    const int tid = (int) threadIdx.x;
    const int edge = tid;
    const int previous = edge / top_k;
    const int current = edge - previous * top_k;
    if (previous >= top_k) return;
    const float* row_logits = logits + (int64_t) row * vocab;
    float* lattice_row = lattice + (int64_t) row * stride;
    const int32_t previous_token = row == 1
        ? *anchor
        : (int32_t) lattice[(int64_t) (row - 1) * stride + previous];
    const int32_t current_token = (int32_t) lattice_row[current];
    const uint16_t* pred = predecessor + (int64_t) previous_token * rank;
    const uint16_t* succ = successor + (int64_t) current_token * rank;
    const float* g = gate + (int64_t) row * rank;
    float transition = 0.0f;
    for (int r = 0; r < rank; ++r) {
        const float pv = __bfloat162float(reinterpret_cast<const __hip_bfloat16*>(pred)[r]);
        const float sv = __bfloat162float(reinterpret_cast<const __hip_bfloat16*>(succ)[r]);
        transition = fmaf(pv * g[r], sv, transition);
    }
    float candidate_logit = row_logits[current_token] * logit_scale;
    if (!softcap_after_correction && softcap > 0.0f)
        candidate_logit = softcap * tanhf(candidate_logit / softcap);
    float score = transition + candidate_logit;
    if (softcap_after_correction && softcap > 0.0f)
        score = softcap * tanhf(score / softcap);
    lattice_row[top_k + previous * top_k + current] = score;
}

__device__ __forceinline__ uint64_t dflash_mix64(uint64_t value) {
    value += 0x9e3779b97f4a7c15ull;
    value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ull;
    value = (value ^ (value >> 27)) * 0x94d049bb133111ebull;
    return value ^ (value >> 31);
}

__global__ void dflash_selector_walk_kernel(const float* __restrict__ lattice, int rows,
                                             int stride, int top_k, bool sample, bool collect_q,
                                             float temperature, float p_min, uint64_t seed, int64_t pos0,
                                             int32_t* __restrict__ tokens, int32_t* __restrict__ q_ids,
                                             float* __restrict__ q_p) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    for (int i = 0; i < rows - 1; ++i) {
        tokens[i] = -1;
        if (q_ids != nullptr && q_p != nullptr) {
            for (int k = 0; k < top_k; ++k) {
                const size_t index = (size_t) i * (size_t) top_k + (size_t) k;
                q_ids[index] = -1;
                q_p[index] = 0.0f;
            }
        }
    }

    int previous = 0;
    for (int row = 1; row < rows; ++row) {
        const float* current = lattice + (int64_t) row * stride;
        const float* scores = current + top_k + previous * top_k;
        int best = 0;
        float best_score = scores[0];
        for (int k = 1; k < top_k; ++k) {
            if (scores[k] > best_score) {
                best_score = scores[k];
                best = k;
            }
        }
        if (!isfinite(best_score)) break;

        int chosen = best;
        if (sample || p_min > 0.0f || collect_q) {
            float weights[16];
            const float inv_temperature = 1.0f / temperature;
            float total = 0.0f;
            for (int k = 0; k < top_k; ++k) {
                const float weight = expf((scores[k] - best_score) * inv_temperature);
                weights[k] = weight;
                total += weight;
            }
            if (!(total > 0.0f) || !isfinite(total)) break;

            // Store every candidate before sampling; rejection sampling consumes the complete q distribution.
            if (sample || collect_q) {
                for (int k = 0; k < top_k; ++k) {
                    const size_t index = (size_t) (row - 1) * (size_t) top_k + (size_t) k;
                    q_ids[index] = (int32_t) current[k];
                    q_p[index] = weights[k] / total;
                }
            }

            if (p_min > 0.0f && weights[best] / total < p_min) break;

            if (sample) {
                const uint64_t counter = (uint64_t) (pos0 + row - 1);
                const uint64_t bits = dflash_mix64(seed ^ (counter * 0xd6e8feb86659fd93ull) ^
                                                   ((uint64_t) row * 0xa0761d6478bd642full));
                const double uniform = ((double) (bits >> 11) + 0.5) * (1.0 / 9007199254740992.0);
                const double threshold = uniform * (double) total;
                double cumulative = 0.0;
                for (int k = 0; k < top_k; ++k) {
                    cumulative += (double) weights[k];
                    if (threshold < cumulative) {
                        chosen = k;
                        break;
                    }
                }
            }
        }

        tokens[row - 1] = (int32_t) current[chosen];
        previous = chosen;
    }
}

}  // namespace




void dflash_ingest_verify_taps(const float* verify_taps, float* features, int verify_stride,
                               int source_row, int rows, int hidden, int tap_count, void* stream) {
    if (verify_taps == nullptr || features == nullptr || verify_stride <= 0 ||
        source_row < 0 || rows <= 0 || source_row + rows > verify_stride ||
        hidden <= 0 || tap_count != 5 || stream == nullptr) {
        std::fprintf(stderr, "DFlash verify taps: invalid arguments\\n");
        std::abort();
    }
    const int64_t total = (int64_t) rows * tap_count * hidden;
    hipLaunchKernelGGL(dflash_ingest_verify_taps_kernel,
                       dim3((unsigned) ((total + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                       (hipStream_t) stream, verify_taps, features, verify_stride, source_row,
                       rows, hidden, tap_count);
    check_launch("ingest_verify_taps");
}

void dflash_scale(float* values, int64_t count, float scale, void* stream) {
    if (values == nullptr || count <= 0 || stream == nullptr || !std::isfinite(scale)) {
        std::fprintf(stderr, "DFlash scale: invalid arguments\\n");
        std::abort();
    }
    hipLaunchKernelGGL(dflash_scale_kernel,
                       dim3((unsigned) ((count + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                       (hipStream_t) stream, values, count, scale);
    check_launch("scale");
}

void dflash_capture_tap(const float* hidden_rows, float* features, int rows, int hidden,
                        int tap, int tap_count, void* stream) {
    if (rows <= 0 || hidden <= 0 || tap < 0 || tap >= tap_count ||
        tap_count != 5 || !hidden_rows || !features || !stream) {
        std::fprintf(stderr, "DFlash target tap: invalid arguments\\n");
        std::abort();
    }
    const int64_t total = (int64_t) rows * hidden;
    hipLaunchKernelGGL(dflash_capture_tap_kernel,
                       dim3((unsigned) ((total + kThreads - 1) / kThreads)), dim3(kThreads), 0,
                       (hipStream_t) stream, hidden_rows, features, rows, hidden, tap, tap_count);
    check_launch("capture_target_tap");
}


void dflash_store_kv(const float* key_rows, const float* value_rows, const float* key_norm,
                     uint16_t* key_cache, uint16_t* value_cache, int rows, int kv_heads, int head_dim,
                     int64_t pos0, int64_t cache_capacity, int rope_dims, float theta, float rope_scale,
                     float rms_epsilon, void* stream) {
    if (rows <= 0 || kv_heads <= 0 || head_dim != 128 || rope_dims != 128 || pos0 < 0 ||
        cache_capacity <= 0 || theta <= 1.0f || rope_scale <= 0.0f ||
        !key_rows || !value_rows || !key_norm || !key_cache || !value_cache || !stream) {
        std::fprintf(stderr, "DFlash K/V store: invalid arguments\\n");
        std::abort();
    }
    hipLaunchKernelGGL(dflash_store_kv_kernel, dim3((unsigned) rows, (unsigned) kv_heads), dim3(kWave),
                       0, (hipStream_t) stream, key_rows, value_rows, key_norm, key_cache, value_cache,
                       kv_heads, head_dim, pos0, cache_capacity, rope_dims, theta, rope_scale, rms_epsilon);
    check_launch("store_kv");
}

void dflash_block_attn(const float* q, const uint16_t* key_cache, const uint16_t* value_cache,
                       int rows, int query_heads, int kv_heads, int head_dim,
                       int64_t pos0, int64_t hi, int64_t window, int64_t cache_capacity,
                       float* out, void* stream) {
    if (!q || !key_cache || !value_cache || !out || !stream ||
        rows < 2 || rows > 16 || query_heads != 32 || kv_heads != 8 || head_dim != 128 ||
        pos0 < 0 || hi <= pos0 || hi - pos0 != rows || window <= 0 ||
        cache_capacity <= 0 || window > cache_capacity || cache_capacity - window < rows - 1) {
        std::fprintf(stderr, "DFlash block attention: invalid Muse Glimmer geometry or buffer\n");
        std::abort();
    }
    hipLaunchKernelGGL(dflash_block_attn_kernel, dim3((unsigned) query_heads, (unsigned) rows),
                       dim3(kWave), 0, (hipStream_t) stream, q, key_cache, value_cache,
                       query_heads, kv_heads, pos0, hi, window, cache_capacity, out);
    check_launch("block_attention");
}

void dflash_conv2(const float* x, const float* dynamic, const float* base, float* out,
                  int rows, int hidden, int group_size, int kernel_size, int side, void* stream) {
    if (rows <= 0 || hidden <= 0 || group_size <= 0 || hidden % group_size != 0 ||
        kernel_size <= 0 || kernel_size > 2 || side < 0 || side > 1 || !x || !dynamic || !base || !out || !stream) {
        std::fprintf(stderr, "DFlash conv: invalid arguments\n");
        std::abort();
    }
    const int64_t total = (int64_t) rows * hidden;
    hipLaunchKernelGGL(dflash_conv2_kernel, dim3((unsigned) ((total + kThreads - 1) / kThreads)),
                       dim3(kThreads), 0, (hipStream_t) stream, x, dynamic, base, out,
                       rows, hidden, group_size, kernel_size, side);
    check_launch("conv2");
}

void dflash_selector_topk(const float* logits, float* lattice, int rows, int vocab, int stride, int top_k,
                          float logit_scale, float softcap, bool softcap_after_correction, bool reference,
                          void* stream) {
    if (rows < 2 || rows > 16 || vocab <= 0 || top_k <= 0 || top_k > 16 || stride < top_k || !logits || !lattice ||
        !stream) {
        std::fprintf(stderr, "DFlash selector top-k: invalid arguments\n");
        std::abort();
    }
    if (reference) {
        hipLaunchKernelGGL(dflash_lattice_topk_kernel, dim3((unsigned) (rows - 1)), dim3(kThreads), 0,
                           (hipStream_t) stream, logits, lattice, rows, vocab, stride, top_k, logit_scale, softcap,
                           softcap_after_correction);
    } else {
        TopkPair* slices = topk_slices(stream);
        hipLaunchKernelGGL(dflash_topk_slice_kernel, dim3(kTopkChunks, (unsigned) (rows - 1)), dim3(kThreads), 0,
                           (hipStream_t) stream, logits, slices, vocab, logit_scale, softcap, softcap_after_correction);
        hipLaunchKernelGGL(dflash_topk_merge_kernel, dim3((unsigned) (rows - 1)), dim3(kThreads), 0,
                           (hipStream_t) stream, slices, lattice, stride, top_k);
    }
    check_launch("lattice_topk");
}

void dflash_selector_lattice(const float* logits, const float* selector_gate,
                             const uint16_t* predecessor, const uint16_t* successor,
                             const int32_t* anchor, float* lattice,
                             int rows, int vocab, int stride, int top_k, int rank,
                             float logit_scale, float softcap, bool softcap_after_correction, void* stream) {
    if (rows < 2 || vocab <= 0 || stride < top_k + top_k * top_k ||
        top_k != 16 || rank <= 0 || !logits || !selector_gate || !predecessor ||
        !successor || !anchor || !lattice || !stream) {
        std::fprintf(stderr, "DFlash selector: invalid arguments\n");
        std::abort();
    }
    dflash_selector_topk(logits, lattice, rows, vocab, stride, top_k, logit_scale, softcap, softcap_after_correction,
                         false, stream);
    hipLaunchKernelGGL(dflash_lattice_scores_kernel, dim3((unsigned) (rows - 1)),
                       dim3(kThreads), 0, (hipStream_t) stream,
                       logits, selector_gate, predecessor, successor, anchor, lattice,
                       rows, vocab, stride, top_k, rank, logit_scale, softcap, softcap_after_correction);
    check_launch("lattice_scores");
}

void dflash_selector_walk(const float* lattice, int rows, int stride, int top_k,
                          bool sample, bool collect_q, float temperature, float p_min, uint64_t seed, int64_t pos0,
                          int32_t* tokens, int32_t* q_ids, float* q_p, void* stream) {
    if (rows < 2 || stride < top_k + top_k * top_k || top_k != 16 || !lattice || !tokens || !stream ||
        !std::isfinite(temperature) || temperature <= 0.0f || !std::isfinite(p_min) || p_min < 0.0f || p_min > 1.0f ||
        ((sample || collect_q) && (!q_ids || !q_p))) {
        std::fprintf(stderr, "DFlash selector walk: invalid arguments\n");
        std::abort();
    }
    hipLaunchKernelGGL(dflash_selector_walk_kernel, dim3(1), dim3(1), 0, (hipStream_t) stream,
                       lattice, rows, stride, top_k, sample, collect_q, temperature, p_min, seed, pos0, tokens, q_ids, q_p);
    check_launch("selector_walk");
}

}  // namespace basalt::models::museglimmer::kernels
