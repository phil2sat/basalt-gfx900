// src/models/mistral5/tensor.hpp - reading a mistral5 pack's tensors without the engine's arenas: the reference path's
// source (and the check that the pack holds the bytes it claims).
#pragma once

#include "models/mistral5/pack.hpp"

#include <map>
#include <vector>

namespace basalt::models::mistral5 {

/// One tensor exactly as the pack holds its bytes: a GGUF-quantized matrix (the `gguf` section) or a float tensor.
struct Tensor {
    int type = -1;                 ///< ggml type id (0 F32, 1 F16, 13 Q5_K, ...)
    int64_t ne[4] = {1, 1, 1, 1};  ///< GGUF order: ne0 is the contiguous (input) axis
    std::vector<uint8_t> bytes;
    bool empty() const { return bytes.empty(); }
};

/// One expert layer's blob layout, from `experts.layout` (`layer gu_type d_type offset blob_bytes`).
struct ExpertLayer {
    int gu_type = -1;
    int d_type = -1;
    uint64_t offset = 0;
    uint64_t blob_bytes = 0;
};

class TensorReader {
public:
    bool open(const Pack& pack, std::string& err);
    const Pack& pack() const { return *pack_; }
    /// Whether the pack lists a tensor at all.
    bool has(const std::string& name) const;
    /// A non-expert tensor's bytes: the `gguf` section at the offset `meta.tensors` records (a float tensor's bytes
    /// are there too, beside the pool's 16-bit copy of it - the reference reads the source).
    bool read(const std::string& name, Tensor& out, std::string& err);
    /// One expert's two matrices: `up` (n_ff rows of the latent) and `down` (the latent's rows of n_ff).
    bool read_expert(int64_t layer, int64_t expert, Tensor& up, Tensor& down, std::string& err);
    /// The expert blob layout of a block (the one the pack's `experts.layout` names).
    const ExpertLayer* expert_layer(int64_t layer) const;

private:
    const Pack* pack_ = nullptr;
    const core::Json* tensors_ = nullptr;
    core::FileRange gguf_;
    core::FileRange experts_;
    std::map<int64_t, ExpertLayer> expert_layout_;
};

}  // namespace basalt::models::mistral5
