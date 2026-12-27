// include/basalt/models/museglimmer/kernels/kv_k8v5.hpp - the K8V5 KV format: rotated Q8_0 keys and rotated Q5_1 values.
//
// `--kv k8v5` stores a cell's key as ggml Q8_0 blocks (one fp16 scale per 32 values, `block_q8_0` = 34 bytes) and its
// value as Q5_1 blocks (`block_q5_1` = 24 bytes), both after a Walsh-Hadamard rotation of the head's 256 values (so
// the quantizer sees a near-Gaussian row and the outlier energy spreads), the queries and the attention output rotated
// with the same transform.  The byte arithmetic of the format is here (it is what the KV planner sizes a pool with);
// the kernels that rotate and quantize are the HIP/HIP attention files' business.
//
// THE FORMAT IS NOT WIRED TO A KERNEL IN THIS BUILD: `qsa_set_kv_k8v5(true)` refuses (the kernels/an `--kv k8v5`
// request would otherwise size a pool for a layout nothing writes).  The arithmetic below stays because the state
// sizing and the block movers name the format.
#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"

#include <cstdint>

namespace basalt::models::museglimmer::kernels {

/// Values per block of the two ggml types: Q8_0 and Q5_1 both use 32.
constexpr int kKvK8V5Block = 32;
/// Bytes of one Q8_0 block: an fp16 scale and 32 int8 codes.
constexpr uint64_t kKvK8V5Q80BlockBytes = 2 + 32;
/// Bytes of one Q5_1 block: fp16 scale, fp16 min, 4 bytes of high bits, 16 bytes of low nibbles.
constexpr uint64_t kKvK8V5Q51BlockBytes = 2 + 2 + 4 + 16;

/// Bytes of one head's key (Q8_0) and value (Q5_1) row; `head_dim` must be a multiple of 32.
inline uint64_t kv_k8v5_key_bytes_per_head(int head_dim) {
    return (uint64_t) (head_dim / kKvK8V5Block) * kKvK8V5Q80BlockBytes;
}
inline uint64_t kv_k8v5_value_bytes_per_head(int head_dim) {
    return (uint64_t) (head_dim / kKvK8V5Block) * kKvK8V5Q51BlockBytes;
}
/// Both rows of one cell.
inline uint64_t kv_k8v5_bytes_per_head(int head_dim) {
    return kv_k8v5_key_bytes_per_head(head_dim) + kv_k8v5_value_bytes_per_head(head_dim);
}

}  // namespace basalt::models::museglimmer::kernels
