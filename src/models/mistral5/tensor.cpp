// src/models/mistral5/tensor.cpp
#include "models/mistral5/tensor.hpp"

#include "basalt/ggml/ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace basalt::models::mistral5 {

bool TensorReader::open(const Pack& pack, std::string& err) {
    pack_ = &pack;
    const core::Json& meta = pack.file.meta();
    tensors_ = meta.get("tensors");
    if (!tensors_ || !tensors_->is_object()) {
        err = "the pack has no tensor table";
        return false;
    }
    gguf_ = pack.file.range("gguf");
    experts_ = pack.file.range("experts");
    if (gguf_.empty() || experts_.empty()) {
        err = "the pack has no gguf or experts section";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!pack.file.read("experts.layout", raw, err)) return false;
    const std::string text(raw.begin(), raw.end());
    size_t at = 0;
    while (at < text.size()) {
        size_t nl = text.find('\n', at);
        if (nl == std::string::npos) nl = text.size();
        const std::string line = text.substr(at, nl - at);
        at = nl + 1;
        int64_t layer = 0;
        ExpertLayer e;
        if (std::sscanf(line.c_str(), "%lld %d %d %llu %llu", (long long*) &layer, &e.gu_type, &e.d_type,
                        (unsigned long long*) &e.offset, (unsigned long long*) &e.blob_bytes) == 5)
            expert_layout_[layer] = e;
    }
    if (expert_layout_.size() != (size_t) std::count_if(pack.blocks.begin(), pack.blocks.end(),
                                                       [](const Block& b) { return b.ffn == Ffn::Moe; })) {
        err = "experts.layout does not cover the pack's MoE blocks";
        return false;
    }
    return true;
}

bool TensorReader::has(const std::string& name) const { return tensors_ && tensors_->get(name) != nullptr; }

const ExpertLayer* TensorReader::expert_layer(int64_t layer) const {
    const auto it = expert_layout_.find(layer);
    return it == expert_layout_.end() ? nullptr : &it->second;
}

bool TensorReader::read(const std::string& name, Tensor& out, std::string& err) {
    const core::Json* t = tensors_ ? tensors_->get(name) : nullptr;
    if (!t) {
        err = "no tensor " + name + " in the pack";
        return false;
    }
    const core::Json* ty = t->get("type_id");
    const core::Json* off = t->get("offset");
    const core::Json* bytes = t->get("bytes");
    const core::Json* shape = t->get("shape");
    if (!ty || !off || !bytes || !shape) {
        err = "tensor " + name + ": the pack's entry is incomplete";
        return false;
    }
    out.type = (int) ty->i64();
    for (int i = 0; i < 4; ++i)
        out.ne[i] = i < (int) shape->items.size() ? shape->items[(size_t) i].i64() : 1;
    out.bytes.resize((size_t) bytes->i64());
    // the tensor table's offsets are relative to the gguf section
    const uint64_t rel = (uint64_t) off->i64(), n = (uint64_t) bytes->i64();
    if (rel + n > gguf_.bytes) {
        err = "tensor " + name + " lies outside the pack's gguf section";
        return false;
    }
    core::FileRange r(gguf_.path, gguf_.offset + rel, n);
    return core::read_range(r, out.bytes, err);
}

bool TensorReader::read_expert(int64_t layer, int64_t expert, Tensor& up, Tensor& down, std::string& err) {
    const ExpertLayer* e = expert_layer(layer);
    if (!e) {
        err = "no experts in block " + std::to_string(layer);
        return false;
    }
    const Geometry& g = pack_->g;
    const uint64_t base = e->offset + (uint64_t) expert * e->blob_bytes;
    const uint64_t up_row = ggml_row_size((ggml_type) e->gu_type, g.latent);
    const uint64_t down_row = ggml_row_size((ggml_type) e->d_type, g.n_ff_exp);
    if (up_row == 0 || down_row == 0) {
        err = "expert types " + std::to_string(e->gu_type) + "/" + std::to_string(e->d_type) + " have no row size";
        return false;
    }
    const uint64_t up_bytes = up_row * (uint64_t) g.n_ff_exp, down_bytes = down_row * (uint64_t) g.latent;
    if (up_bytes + down_bytes != e->blob_bytes) {
        err = "block " + std::to_string(layer) + ": blob_bytes " + std::to_string(e->blob_bytes) + " is not up+down ("
              + std::to_string(up_bytes + down_bytes) + ")";
        return false;
    }
    if (base + e->blob_bytes > experts_.bytes) {
        err = "expert " + std::to_string(expert) + " of block " + std::to_string(layer) + " lies outside the section";
        return false;
    }
    up.type = e->gu_type;
    up.ne[0] = g.latent; up.ne[1] = g.n_ff_exp; up.ne[2] = up.ne[3] = 1;
    up.bytes.resize((size_t) up_bytes);
    down.type = e->d_type;
    down.ne[0] = g.n_ff_exp; down.ne[1] = g.latent; down.ne[2] = down.ne[3] = 1;
    down.bytes.resize((size_t) down_bytes);
    core::FileRange r(experts_.path, experts_.offset + base, e->blob_bytes);
    std::vector<uint8_t> blob;
    if (!core::read_range(r, blob, err)) return false;
    std::memcpy(up.bytes.data(), blob.data(), (size_t) up_bytes);
    std::memcpy(down.bytes.data(), blob.data() + up_bytes, (size_t) down_bytes);
    return true;
}

}  // namespace basalt::models::mistral5
