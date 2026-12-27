#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "basalt/models/museglimmer/decode/native_head.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/museglimmer/kernels/q6k_head.hpp"
#include "basalt/models/museglimmer/kernels/q80_vhead.hpp"
#include "basalt/platform/memory.hpp"

#include <hip/hip_runtime.h>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include "basalt/log.hpp"

namespace basalt::models::museglimmer::core {

NativeHead::~NativeHead() {
    if (vproxy_) hip_check_log(hipFree(vproxy_), "hipFree");
    if (scratch_) hip_check_log(hipFree(scratch_), "hipFree");
    if (weights_) hip_check_log(hipFree(weights_), "hipFree");
}

bool NativeHead::plan_bytes(const std::vector<std::string>& shards, uint64_t& out, std::string& err) {
    try {
        const basalt::GgufModel model(shards);
        const basalt::TensorInfo* tensor = model.find("output.weight");
        if (!tensor || !basalt::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2) {
            err = "native head: expected a natively supported output.weight";
            return false;
        }
        out = basalt::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) tensor->shape[0],
                                                        (int) tensor->shape[1]);
        if (tensor->type == 14 && basalt::models::museglimmer::kernels::q6k_vhead_supported((int) tensor->shape[0], (int) tensor->shape[1], 1))
            out += basalt::models::museglimmer::kernels::q6k_vproxy_bytes((int64_t) tensor->shape[1]);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::load(const std::vector<std::string>& shards, int64_t n_in, int64_t n_out, LoadPlan& reads, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const basalt::GgufModel model(shards);
        err = basalt::model::check_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const basalt::TensorInfo* tensor = model.find("output.weight", &at);
        const basalt::GgufFile& gguf = model.shard(at);
        if (!tensor || !basalt::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = basalt::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        int dev = 0;
        if (hipGetDevice(&dev) != hipSuccess) dev = 0;
        void* weights = nullptr;
        void* scratch = nullptr;
        hipError_t status = hipMalloc(&weights, bytes);
        if (status == hipSuccess)
            status = hipMalloc(&scratch, basalt::kernels::native_q8_1_bytes((int) n_in, 8));
        if (status != hipSuccess) {
            if (scratch) hip_check_log(hipFree(scratch), "hipFree");
            if (weights) hip_check_log(hipFree(weights), "hipFree");
            err = std::string("native head upload: ") + hipGetErrorString(status);
            return false;
        }
        LoadItem it;   // read in the caller's pass; finish() rewrites the rows once they have landed
        it.file = reads.file(gguf.path());
        it.off = gguf.data_start() + tensor->offset;
        it.bytes = bytes;
        it.dev = weights;
        it.device = dev;
        reads.add(it);
        weights_ = weights;
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        // the verify head's 2-bit copy (packed by finish(); without it the exact head runs), held now with the rows
        if (type_ == 14 && basalt::models::museglimmer::kernels::q6k_vhead_supported((int) n_in, (int) n_out, 1)) {
            if (hipMalloc(&vproxy_, basalt::models::museglimmer::kernels::q6k_vproxy_bytes(n_out)) != hipSuccess) vproxy_ = nullptr;
            (void) hipGetLastError();
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::finish(std::string& err) {
    if (!loaded()) return true;
    // a Q8_0 head in bit planes, rewritten in place: the same bytes per row, read by every kernel of this head
    if (type_ == 8 && basalt::models::museglimmer::kernels::q80p_supported(n_in_, 1)) {
        basalt::models::museglimmer::kernels::q80p_pack(weights_, n_out_, nullptr);
        if (hipDeviceSynchronize() != hipSuccess) {
            err = "native head: the bit planes failed";
            return false;
        }
        planes_ = true;
    }
    if (vproxy_ != nullptr) {   // packed once from the landed rows
        basalt::models::museglimmer::kernels::q6k_vproxy_pack(weights_, n_out_, vproxy_, nullptr);
        if (hipDeviceSynchronize() != hipSuccess) {
            hip_check_log(hipFree(vproxy_), "hipFree");
            vproxy_ = nullptr;
        }
        (void) hipGetLastError();
    }
    return true;
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    return run_rows(mixed, logits, 1, stream, err);
}

bool NativeHead::run_rows(const float* mixed, float* logits, int rows, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream || rows < 1 || rows > 8) {
        err = "native head requires loaded weights, device buffers, an explicit stream and 1..8 rows";
        return false;
    }
    try {
        if (type_ == 13) {
            basalt::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, rows, stream);
        } else {
            basalt::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, rows, stream);
            if (planes_) {
                basalt::models::museglimmer::kernels::q80p_mmvq(weights_, scratch_, logits, n_in_, n_out_, rows, stream);
            } else {
                basalt::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, rows, stream);
            }
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const hipError_t status = hipPeekAtLastError();
    if (status != hipSuccess) {
        err = std::string("native head launch: ") + hipGetErrorString(status);
        return false;
    }
    return true;
}

// ================================ THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (hot_) hip_check_log(hipFree(hot_), "hipFree");
    if (host_) hip_check_log(hipFreeHost(host_), "hipFreeHost");
    else if (dev_) hip_check_log(hipFree(const_cast<void*>(dev_)), "hipFree");   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, LoadPlan& reads, std::string& err) {
    try {
        const basalt::GgufModel model(shards);
        err = basalt::model::check_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const basalt::TensorInfo* t = model.find("token_embd.weight", &at);
        const basalt::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !basalt::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = basalt::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || basalt::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        LoadItem it;   // the table, read in the caller's pass
        it.file = reads.file(gguf.path());
        it.off = gguf.data_start() + t->offset;
        it.bytes = bytes_;
        if (hipHostMalloc(&host_, bytes_, hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            (void) hipGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (hipMalloc(&d, bytes_) != hipSuccess) {
                (void) hipGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB, nor place it in VRAM";
                return false;
            }
            it.dev = d;
            hip_check_log(hipGetDevice(&it.device), "hipGetDevice");
            reads.add(it);
            basalt::log::warn("basalt", "native embedding: cannot pin %llu MiB, kept in VRAM instead",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            it.host = (uint8_t*) host_;
            reads.add(it);
            void* d = nullptr;
            if (hipHostGetDevicePointer(&d, host_, 0) != hipSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
            dev_ = d;
            // the hot rows: without the VRAM for them every row stays on the mapped path
            const int64_t n_hot = kHotRows < n_vocab ? kHotRows : n_vocab;
            if (hipMalloc(&hot_, (size_t) n_hot * row_) == hipSuccess) {
                n_hot_ = n_hot;
                hip_check_log(hipGetDevice(&hot_device_), "hipGetDevice");
                LoadItem hot;   // copied from the table once it has landed
                hot.from = (const uint8_t*) host_;
                hot.bytes = (uint64_t) n_hot * row_;
                hot.dev = hot_;
                hot.device = hot_device_;
                hot.count = 0;
                reads.add(hot);
            } else {
                if (hot_) hip_check_log(hipFree(hot_), "hipFree");
                hot_ = nullptr;
                (void) hipGetLastError();
            }
        }
        type_ = (int) t->type;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    int dev = 0;
    hip_check_log(hipGetDevice(&dev), "hipGetDevice");
    const bool hot = dev == hot_device_;
    basalt::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream, hot ? hot_ : nullptr,
                                   hot ? n_hot_ : 0);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    int dev = 0;
    hip_check_log(hipGetDevice(&dev), "hipGetDevice");
    const uint8_t* table = (const uint8_t*) (token < n_hot_ && dev == hot_device_ ? hot_ : dev_);
    basalt::kernels::iq_dequant_f32(type_, table + (size_t) token * row_, n_embd_, out, stream);
}

}  // namespace basalt::models::museglimmer::core
