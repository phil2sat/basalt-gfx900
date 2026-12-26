// src/models/museglimmer/pack.hpp - the Muse Glimmer .basalt pack as the loader sees it: the geometry from the meta's
// gguf_kv, and the tensor table: the GGUF quantized tensors of the `gguf` section and the F32 norms of the `dense`
// pool (`tools/convert/arch/museglimmer.py` writes both).
#pragma once

#include "basalt/core/model_file.hpp"
#include "basalt/models/museglimmer/shape.hpp"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace basalt::models::museglimmer {

struct TensorRef {
    std::string name;
    int type = 0;                    ///< ggml type id (F32 = 0 for the norms)
    std::vector<uint64_t> shape;     ///< GGUF order, innermost first (the norms' packed shape)
    uint64_t offset = 0;             ///< absolute file offset
    uint64_t bytes = 0;
};

struct Pack {
    core::ModelFile file;
    int64_t context_length = 0;      ///< the longest context the metadata states
    float rms_eps = kRmsEps;
    float logit_scale = kLogitScale;
    float softcap = kSoftcap;
    std::map<std::string, TensorRef> tensors;

    const TensorRef* find(const std::string& n) const {
        auto it = tensors.find(n);
        return it == tensors.end() ? nullptr : &it->second;
    }
    const TensorRef* find(int layer, const char* suffix) const {
        return find("blk." + std::to_string(layer) + "." + suffix);
    }
};

/// Opens the pack and fills `p`. False with `err` when it is not a museglimmer pack, is malformed, or holds a geometry
/// this engine does not run.
bool open_pack(const std::string& path, Pack& p, std::string& err);

}  // namespace basalt::models::museglimmer
