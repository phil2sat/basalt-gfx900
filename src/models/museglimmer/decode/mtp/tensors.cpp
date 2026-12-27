#include "basalt/models/museglimmer/shared_compat.hpp"
#include <chrono>
#include <hip/hip_runtime.h>
#include "common.hpp"

namespace basalt::models::museglimmer::core {

using namespace mtp_detail;

const float* MtpDrafter::f32(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "f32") return (const float*) (dense_ + t.off);
    return nullptr;
}
const uint16_t* MtpDrafter::bf16(const char* name) const {
    for (const auto& t : tensors_)
        if (t.name == name && t.kind == "bf16") return t.dev ? (const uint16_t*) t.dev : (const uint16_t*) (dense_ + t.off);
    return nullptr;
}
const void* MtpDrafter::q8(const char* name) const {
    for (const auto& t : tensors_) if (t.name == name && t.kind == "q8_0") return dense_ + t.off;
    return nullptr;
}

const ModelGeometry& mtp_geometry(const MtpFiles& files, const ModelGeometry& g) {
    if (!files.experts_layout.empty() && files.experts_layout.exists()) return g;
    static const ModelGeometry canonical{};
    return canonical;
}

bool MtpDrafter::parse_index(const FileRange& index, std::vector<Tensor>& out, std::string& err) {
    std::vector<uint8_t> idx_text;
    if (!read_file(index, idx_text)) { err = "mtp: cannot open " + index.path; return false; }
    std::istringstream idx(std::string(idx_text.begin(), idx_text.end()));
    std::string line;
    while (std::getline(idx, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        Tensor t;
        is >> t.name >> t.kind >> t.rows >> t.cols >> t.off >> t.bytes;
        if (!is) { err = "mtp: malformed dense index line: " + line; return false; }
        out.push_back(t);
    }
    return true;
}

bool MtpDrafter::is_hc8_matrix(const Tensor& t) {
    return t.kind == "bf16" && t.name.find("hyper_connection") != std::string::npos &&
           t.name.find("input_mix_weight_") != std::string::npos && (uint64_t) t.rows * (uint64_t) t.cols * 2 == t.bytes;
}

bool MtpDrafter::plan_bytes(const MtpFiles& files, const ModelGeometry& g, uint64_t& out, std::string& err) {
    uint64_t dense = files.dense.size();
    if (basalt::models::museglimmer::kernels::hc8_only()) {   // the dense blob without the matrices that are held as 8-bit copies only
        std::vector<Tensor> tensors;
        if (!parse_index(files.index, tensors, err)) return false;
        uint64_t kept = 0;
        for (const Tensor& t : tensors) {
            if (is_hc8_matrix(t)) continue;
            kept = ((kept + 255) & ~(uint64_t) 255) + t.bytes;
        }
        dense = kept;
    }
    // the experts' blob: the layout's (native GGUF blocks) or the drafter's Q2_0 blob
    uint64_t blob = basalt::models::museglimmer::kernels::cpu::BLOB;
    if (!files.experts_layout.empty() && files.experts_layout.exists()) {
        std::vector<uint8_t> text;
        if (!read_file(files.experts_layout, text)) { err = "mtp: cannot read " + files.experts_layout.path; return false; }
        std::istringstream ls(std::string(text.begin(), text.end()));
        std::string line;
        int gu = -1, dn = -1, up = -1;
        bool got = false;
        while (std::getline(ls, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream is(line);
            long long layer = 0, off = 0, b = 0;
            if (!(is >> layer >> gu >> dn >> off >> b)) { err = "mtp: malformed expert layout line: " + line; return false; }
            if (!(is >> up)) up = gu;
            got = true;
            break;
        }
        if (!got) { err = "mtp: the expert layout has no row"; return false; }
        blob = basalt::kernels::native_expert_layout(gu, dn, g.n_embd, g.n_ff, 0.0f, up).bytes;
    }
    out = dense + (uint64_t) g.n_expert * blob;
    return true;
}

}
