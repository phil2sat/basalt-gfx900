#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/kernels/hip_check.hpp"
#include "basalt/models/museglimmer/decode/native_dense.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/core/loader.hpp"
#include <cstdlib>
#include "basalt/core/model_file.hpp"
#include "basalt/core/weights.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/platform/memory.hpp"

#include <hip/hip_runtime.h>
#include <algorithm>
#include <climits>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <set>
#include <array>
#include <map>
#include <memory>

namespace basalt::models::museglimmer::core {
namespace {
int g_layer_lb = -1, g_layer_le = -1;   // set_layer_range; -1: every layer
bool in_range(const std::string& name) {
    if (g_layer_lb < 0 || name.rfind("blk.", 0) != 0) return true;
    const int l = std::atoi(name.c_str() + 4);
    return l >= g_layer_lb && l < g_layer_le;
}
bool eligible(const basalt::TensorInfo& tensor, bool include_ple_key) {
    const auto& name = tensor.name;
    if (name.rfind("blk.", 0) != 0) return false;
    // Match the native PLE kernel: Q2_0, IQ3_XXS, IQ4_XS and Q8_0 (UD-Q4_K_XL). Other keys retain the packed BF16
    // fallback.
    if (name == "blk.1.ple_key.weight")
        return include_ple_key && (tensor.type == 42 || tensor.type == 18 || tensor.type == 23 || tensor.type == 8);
    static const char* suffixes[] = {".attn_qkv.weight", ".attn_gate.weight", ".ssm_out.weight",
        ".attn_q.weight", ".attn_k.weight", ".attn_v.weight", ".attn_output.weight",
        ".ffn_gate_shexp.weight", ".ffn_up_shexp.weight", ".ffn_down_shexp.weight",
        // a dense model's own feed-forward (Muse Glimmer): `ffn_gate`, `ffn_up` and `ffn_down` are its only FFN
        // projections - there are no `*_shexp` tensors in such a pack
        ".ffn_gate.weight", ".ffn_up.weight", ".ffn_down.weight"};
    for (const char* suffix : suffixes) if (name.ends_with(suffix)) return true;
    return false;
}
struct DeviceFree { void operator()(void* p) const { if (p) hip_check_log(hipFree(p), "hipFree"); } };
using DevicePtr = std::unique_ptr<void, DeviceFree>;
struct Pending {
    WeightRef* ref;
    const TensorInfo* source;
    size_t shard;
    int type;
    uint64_t bytes;
    void* data;       // inside the slab, or the owned allocation below when the slab ran out
    DevicePtr owned;
};
}

bool NativeDense::served_names(const std::vector<std::string>& shards, bool include_ple_key,
                               std::set<std::string>& out, std::string& err) {
    try {
        for (const auto& path : shards) {
            basalt::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors())
                if (eligible(tensor, include_ple_key) && basalt::kernels::native_mmvq_supported(tensor.type) &&
                    tensor.shape.size() == 2)
                    out.insert(tensor.name);
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

bool NativeDense::plan_bytes(const std::vector<std::string>& shards, bool include_ple_key, int64_t layer_lo,
                             int64_t layer_hi, uint64_t& out, std::string& err) {
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    out = 0;
    try {
        for (const auto& path : shards) {
            basalt::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (!basalt::kernels::native_mmvq_supported(tensor.type) || tensor.shape.size() != 2 ||
                    tensor.shape[0] == 0 || tensor.shape[0] > INT_MAX || tensor.shape[1] == 0 || tensor.shape[1] > INT_MAX)
                    continue;
                out += basalt::kernels::native_mmvq_weight_bytes(tensor.type, (int) tensor.shape[0],
                                                                 (int) tensor.shape[1]);
            }
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

bool NativeDense::plan_bytes_by_layer(const std::vector<std::string>& shards, bool include_ple_key, int64_t n_layers,
                                      std::vector<uint64_t>& per_layer, uint64_t& shared, std::string& err) {
    per_layer.assign((size_t) n_layers, 0);
    shared = 0;
    try {
        for (const auto& path : shards) {
            basalt::GgufFile gguf(path);
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || !basalt::kernels::native_mmvq_supported(tensor.type) ||
                    tensor.shape.size() != 2 || tensor.shape[0] == 0 || tensor.shape[0] > INT_MAX ||
                    tensor.shape[1] == 0 || tensor.shape[1] > INT_MAX)
                    continue;
                const uint64_t bytes = basalt::kernels::native_mmvq_weight_bytes(tensor.type, (int) tensor.shape[0],
                                                                                 (int) tensor.shape[1]);
                const long l = std::strtol(tensor.name.c_str() + 4, nullptr, 10);
                if (tensor.name.find("ple") == std::string::npos && l >= 0 && l < n_layers) per_layer[(size_t) l] += bytes;
                else shared += bytes;
            }
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}

void NativeDense::set_layer_range(int lb, int le) { g_layer_lb = lb; g_layer_le = le; }
bool NativeDense::keep_unquantized_ple_key(const PackFiles& pack, std::set<std::string>& skip, std::string& err) {
    const std::string key = "blk.1.ple_key.weight";
    if (!skip.count(key)) return true;
    int code_bits = -1;
    if (!WeightTable::index_code_bits(pack, key, code_bits, err)) return false;
    if (code_bits == 0) skip.erase(key);
    return true;
}

bool arena_skip(const std::vector<std::string>& shards, const Json& meta, const PackFiles& pack,
                std::set<std::string>& skip, std::string& err) {
    // Tensors served from the GGUF view are not also loaded into the weight arena: the native projections, the head
    // and the token embedding.
    if (!NativeDense::served_names(shards, true, skip, err)) return false;
    skip.insert("output.weight");
    // a PLE key the dense index holds in BF16 stays in the arena
    if (!NativeDense::keep_unquantized_ple_key(pack, skip, err)) return false;
    skip.insert("token_embd.weight");
    // A row with a shape only (no bytes at all) has nothing for the arena to load: its bytes are the GGUF view's, or
    // the hc8 section's for a hyper-connection matrix the engine holds as an 8-bit copy alone.  The row stays, so the
    // shape checks (core::check_all) and the copies still see it - and the index is still checked to be describing a
    // tensor the model file really has.
    std::vector<std::string> shape_only;
    if (!WeightTable::index_shape_only(pack, shape_only, err)) return false;
    const Json* tensors = meta.get("tensors");
    for (const std::string& name : shape_only) {
        const Json* t = tensors != nullptr && tensors->is_object() ? tensors->get(name) : nullptr;
        if (t == nullptr || t->get("bytes") == nullptr) {
            err = name + ": the dense index lists it with a shape only (no bytes), and the model file's GGUF view "
                        "does not hold it";
            return false;
        }
        skip.insert(name);
    }
    return true;
}


namespace {

constexpr const char* kMuseDenseRoles[] = {
    ".attn_q.weight",
    ".attn_gate.weight",
    ".attn_k.weight",
    ".attn_v.weight",
    ".attn_output.weight",
    ".ffn_gate.weight",
    ".ffn_up.weight",
    ".ffn_down.weight",
};
constexpr size_t kMuseDenseRoleCount = sizeof(kMuseDenseRoles) / sizeof(kMuseDenseRoles[0]);

int muse_dense_role(const std::string& name) {
    for (size_t i = 0; i < kMuseDenseRoleCount; ++i)
        if (name.ends_with(kMuseDenseRoles[i])) return (int) i;
    return -1;
}

bool parse_dense_layer(const std::string& name, int64_t& layer) {
    if (name.rfind("blk.", 0) != 0) return false;
    const char* begin = name.c_str() + 4;
    char* end = nullptr;
    const long value = std::strtol(begin, &end, 10);
    if (end == begin || end == nullptr || *end != '.') return false;
    layer = (int64_t) value;
    return layer >= 0;
}

struct DenseStreamRecord {
    const TensorInfo* tensor = nullptr;
    size_t shard = 0;
    int64_t layer = -1;
    int role = -1;
    uint64_t bytes = 0;
    WeightRef* ref = nullptr;
};

bool collect_dense_stream_records(const std::vector<std::string>& shards, int64_t layer_lo, int64_t n_layers,
                                  WeightTable* table, std::vector<DenseStreamRecord>& records,
                                  std::array<uint64_t, kMuseDenseRoleCount>& role_max, uint64_t& scratch_bytes,
                                  std::string& err, std::unique_ptr<GgufModel>* keep_model) {
    if (shards.empty()) {
        err = "native dense stream: no source GGUF shards";
        return false;
    }
    if (layer_lo < 0 || layer_lo >= n_layers) {
        err = "native dense stream: layer range must begin inside the target model";
        return false;
    }
    try {
        auto model = std::make_unique<GgufModel>(shards);
        const std::string architecture_error = basalt::model::check_architecture(model->meta());
        if (!architecture_error.empty()) {
            err = "native dense stream: " + architecture_error;
            return false;
        }
        for (size_t shard = 0; shard < model->size(); ++shard) {
            const GgufFile& file = model->shard(shard);
            for (const TensorInfo& tensor : file.tensors()) {
                const int role = muse_dense_role(tensor.name);
                if (role < 0) continue;
                int64_t layer = -1;
                if (!parse_dense_layer(tensor.name, layer) || layer < layer_lo || layer >= n_layers) continue;
                if (!basalt::kernels::native_mmvq_supported(tensor.type) || tensor.shape.size() != 2) continue;
                if (!model->in_bounds(tensor, shard)) {
                    err = "native dense stream: truncated source tensor " + tensor.name;
                    return false;
                }
                const uint64_t bytes = basalt::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) tensor.shape[0], (int) tensor.shape[1]);
                if (bytes != tensor_payload_bytes(tensor)) {
                    err = "native dense stream: source/destination byte mismatch for " + tensor.name;
                    return false;
                }
                WeightRef* ref = table != nullptr ? table->row(tensor.name) : nullptr;
                if (table != nullptr) {
                    if (ref == nullptr || !ref->quantized() || ref->ne0 != (int64_t) tensor.shape[0] ||
                        ref->ne1 != (int64_t) tensor.shape[1] || ref->native_data != nullptr) {
                        err = "native dense stream: tensor is absent, incompatible, or already bound: " + tensor.name;
                        return false;
                    }
                }
                if (tensor.shape[0] == 0 || tensor.shape[0] > INT_MAX || tensor.shape[1] == 0 ||
                    tensor.shape[1] > INT_MAX) {
                    err = "native dense stream: tensor dimensions exceed native kernel limits: " + tensor.name;
                    return false;
                }
                records.push_back({&tensor, shard, layer, role, bytes, ref});
                role_max[(size_t) role] = std::max(role_max[(size_t) role], bytes);
                scratch_bytes = (std::max)(scratch_bytes,
                    basalt::kernels::native_q8_1_bytes((int) tensor.shape[0]));
            }
        }
        if (records.empty()) {
            err = "native dense stream: no supported Muse Glimmer dense projection tensors in the selected layers";
            return false;
        }

        // Every streamed layer has the same eight dense projection roles. Some source quantization types have
        // different byte counts, so the shared slot reserves the largest encoding seen for each role.
        for (int64_t layer = layer_lo; layer < n_layers; ++layer) {
            size_t found = 0;
            for (const DenseStreamRecord& record : records) found += record.layer == layer;
            if (found == 0) {
                err = "native dense stream: layer " + std::to_string(layer) +
                      " has no supported native projection; refusing an incomplete streaming range";
                return false;
            }
        }
        if (keep_model != nullptr) *keep_model = std::move(model);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense stream: ") + error.what();
        return false;
    }
}

uint64_t dense_stream_slot_bytes(const std::array<uint64_t, kMuseDenseRoleCount>& role_max,
                                 std::array<uint64_t, kMuseDenseRoleCount>* offsets) {
    uint64_t cursor = 0;
    for (size_t role = 0; role < kMuseDenseRoleCount; ++role) {
        if (offsets != nullptr) (*offsets)[role] = cursor;
        cursor = (cursor + 255ull) & ~255ull;
        cursor += role_max[role];
    }
    return cursor;
}

}  // namespace

NativeDenseStream::~NativeDenseStream() {
    int previous = -1;
    const bool have_previous = hipGetDevice(&previous) == hipSuccess;
    if (device_ >= 0 && (!have_previous || previous != device_)) (void) hipSetDevice(device_);
    if (scratch_ != nullptr) hip_check_log(hipFree(scratch_), "hipFree");
    if (slot_ != nullptr) hip_check_log(hipFree(slot_), "hipFree");
    if (have_previous && previous >= 0 && previous != device_) (void) hipSetDevice(previous);
}

bool NativeDenseStream::plan_bytes(const std::vector<std::string>& shards, int64_t layer_lo, int64_t n_layers,
                                   uint64_t& slot_bytes, uint64_t& scratch_bytes, std::string& err) {
    slot_bytes = 0;
    scratch_bytes = 0;
    std::vector<DenseStreamRecord> records;
    std::array<uint64_t, kMuseDenseRoleCount> role_max{};
    if (!collect_dense_stream_records(shards, layer_lo, n_layers, nullptr, records, role_max,
                                       scratch_bytes, err, nullptr))
        return false;
    slot_bytes = dense_stream_slot_bytes(role_max, nullptr);
    return slot_bytes != 0 && scratch_bytes != 0;
}

bool NativeDenseStream::load(const std::vector<std::string>& shards, WeightTable& table, int64_t layer_lo,
                             int64_t n_layers, std::string& err) {
    if (slot_ != nullptr || scratch_ != nullptr || model_ != nullptr) {
        err = "native dense stream: already loaded";
        return false;
    }
    std::vector<DenseStreamRecord> records;
    std::array<uint64_t, kMuseDenseRoleCount> role_max{};
    uint64_t scratch_bytes = 0;
    std::unique_ptr<GgufModel> model;
    if (!collect_dense_stream_records(shards, layer_lo, n_layers, &table, records, role_max,
                                      scratch_bytes, err, &model))
        return false;

    std::array<uint64_t, kMuseDenseRoleCount> offsets{};
    const uint64_t slot_bytes = dense_stream_slot_bytes(role_max, &offsets);
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess) {
        err = "native dense stream: cannot query the active HIP device";
        return false;
    }
    void* slot = nullptr;
    void* scratch = nullptr;
    if (slot_bytes == 0 || slot_bytes > (std::numeric_limits<size_t>::max)() ||
        hipMalloc(&slot, (size_t) slot_bytes) != hipSuccess) {
        (void) hipGetLastError();
        err = "native dense stream: cannot allocate the reusable layer slot (" +
              std::to_string(slot_bytes >> 20) + " MiB)";
        return false;
    }
    if (scratch_bytes == 0 || scratch_bytes > (std::numeric_limits<size_t>::max)() ||
        hipMalloc(&scratch, (size_t) scratch_bytes) != hipSuccess) {
        (void) hipGetLastError();
        (void) hipFree(slot);
        err = "native dense stream: cannot allocate the shared Q8_1 scratch";
        return false;
    }

    std::map<int64_t, std::vector<Entry>> layers;
    for (const DenseStreamRecord& record : records) {
        Entry entry;
        entry.tensor = record.tensor;
        entry.shard = record.shard;
        entry.role = record.role;
        entry.bytes = record.bytes;
        entry.slot_offset = offsets[(size_t) record.role];
        entry.ref = record.ref;
        if (entry.ref == nullptr) {
            (void) hipFree(scratch);
            (void) hipFree(slot);
            err = "native dense stream: an internal tensor reference is missing";
            return false;
        }
        entry.ref->native_data = (uint8_t*) slot + entry.slot_offset;
        entry.ref->native_type = (int) entry.tensor->type;
        entry.ref->native_q8_1 = scratch;
        layers[record.layer].push_back(entry);
    }

    model_ = std::move(model);
    layers_.swap(layers);
    slot_ = slot;
    scratch_ = scratch;
    device_ = device;
    layer_lo_ = layer_lo;
    n_layers_ = n_layers;
    slot_bytes_ = slot_bytes;
    scratch_bytes_ = scratch_bytes;
    basalt::log::info("basalt native dense", "streaming target layers %lld-%lld through a %.2f MiB slot "
                      "(%.2f MiB Q8_1 scratch) on HIP%d",
                      (long long) layer_lo_, (long long) n_layers_ - 1,
                      (double) slot_bytes_ / 1048576.0, (double) scratch_bytes_ / 1048576.0, device_);
    return true;
}

bool NativeDenseStream::stage_layer(int64_t layer, void* stream, std::string& err) const {
    if (slot_ == nullptr) return true;
    const auto it = layers_.find(layer);
    if (it == layers_.end()) return true;
    int current = -1;
    if (hipGetDevice(&current) != hipSuccess || current != device_) {
        err = "native dense stream: layer " + std::to_string(layer) + " was staged on the wrong HIP device";
        return false;
    }
    const hipStream_t cs = (hipStream_t) stream;
    for (const Entry& entry : it->second) {
        const GgufFile& source = model_->shard(entry.shard);
        const void* src = source.tensor_data(*entry.tensor);
        const hipError_t status = hipMemcpyAsync((uint8_t*) slot_ + entry.slot_offset, src,
                                                 (size_t) entry.bytes, hipMemcpyHostToDevice, cs);
        if (status != hipSuccess) {
            err = "native dense stream: layer " + std::to_string(layer) + ", tensor " +
                  entry.tensor->name + ": " + hipGetErrorString(status);
            return false;
        }
    }
    return true;
}

NativeDense::~NativeDense() {
    if (scratch_) hip_check_log(hipFree(scratch_), "hipFree");
    for (void* p : allocs_) hip_check_log(hipFree(p), "hipFree");
}

bool NativeDense::borrowable() const {
    if (slab_base_ == nullptr || model_ == nullptr || restore_.empty() || slab_bytes_ == 0) return false;

    const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(slab_base_);
    if (slab_bytes_ > (uint64_t) (std::numeric_limits<std::uintptr_t>::max)() - base) return false;
    const std::uintptr_t limit = base + (std::uintptr_t) slab_bytes_;
    for (const RestoreEntry& entry : restore_) {
        if (entry.tensor == nullptr || entry.shard >= model_->size() || entry.destination == nullptr) return false;
        const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(entry.destination);
        if (address < base || address > limit || entry.bytes > (uint64_t) (limit - address)) return false;
    }
    return true;
}

bool NativeDense::restore(void* stream, std::string& err) const {
    if (!borrowable()) {
        err = "native dense: there is no contiguous, restorable projection slab";
        return false;
    }

    int previous = -1;
    if (hipGetDevice(&previous) != hipSuccess) {
        (void) hipGetLastError();
        err = "native dense: cannot query the current HIP device before restoring weights";
        return false;
    }
    const bool switched = previous != device_;
    if (switched && hipSetDevice(device_) != hipSuccess) {
        err = "native dense: cannot select the projection slab's HIP device";
        (void) hipGetLastError();
        return false;
    }

    const hipStream_t copy_stream = (hipStream_t) stream;
    bool enqueue_ok = true;
    for (const RestoreEntry& entry : restore_) {
        if (entry.tensor == nullptr || entry.destination == nullptr ||
            entry.shard >= model_->size() || entry.bytes > (uint64_t) (std::numeric_limits<size_t>::max)()) {
            err = "native dense: an invalid source entry prevents restoring the projection slab";
            enqueue_ok = false;
            break;
        }
        const GgufFile& source = model_->shard(entry.shard);
        const void* src = source.tensor_data(*entry.tensor);
        const hipError_t status = hipMemcpyAsync(entry.destination, src, (size_t) entry.bytes,
                                                 hipMemcpyHostToDevice, copy_stream);
        if (status != hipSuccess) {
            err = "native dense: restoring " + entry.tensor->name + ": " + hipGetErrorString(status);
            enqueue_ok = false;
            break;
        }
    }

    // Drain every transfer already queued, even if a later copy could not be enqueued.
    // The caller must stop inference if any part of the restore failed.
    const hipError_t sync = hipStreamSynchronize(copy_stream);
    if (!enqueue_ok) {
        if (sync != hipSuccess)
            err += std::string("; pending restore copies did not drain: ") + hipGetErrorString(sync);
        if (switched) (void) hipSetDevice(previous);
        return false;
    }
    if (sync != hipSuccess) {
        err = std::string("native dense: synchronization after restoring projections: ") + hipGetErrorString(sync);
        if (switched) (void) hipSetDevice(previous);
        return false;
    }
    if (switched && hipSetDevice(previous) != hipSuccess) {
        err = "native dense: cannot restore the previous HIP device";
        (void) hipGetLastError();
        return false;
    }
    return true;
}

namespace {
constexpr uint64_t kSlabAlign = 256;   // matrices start at 256-byte offsets, as separate allocations do
}
uint64_t NativeDense::slab_bytes(uint64_t plan_total) { return plan_total + kSlabAlign * 1024; }

bool NativeDense::load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
                       bool include_ple_key, int64_t layer_lo, int64_t layer_hi, void* slab_at, uint64_t slab_cap,
                       LoadPlan* into) {
    auto outside = [&](const std::string& name) {   // a blk.<l>. tensor of another stage's layers
        if (layer_hi < 0 || name.rfind("blk.", 0) != 0) return false;
        const long l = std::strtol(name.c_str() + 4, nullptr, 10);
        return l < layer_lo || l >= layer_hi;
    };
    if (scratch_ || !weights_.empty() || model_ != nullptr) { err = "native dense: already loaded"; return false; }
    if (shards.empty()) { err = "native dense: at least one GGUF shard is required"; return false; }
    try {
        // Keep a mapped source view alive for the lifetime of the device slab. Dynamic vision borrows
        // this slab in place and then restores the original native matrices from these exact GGUF spans.
        auto source_model = std::make_unique<GgufModel>(shards);
        std::vector<Pending> pending;
        std::set<std::string> seen;
        // the bytes the uploads below will write (for the progress lines)
        uint64_t plan_total = 0;
        if (!plan_bytes(shards, include_ple_key, layer_lo, layer_hi, plan_total, err)) return false;
        int load_dev = 0;
        if (hipGetDevice(&load_dev) != hipSuccess) load_dev = 0;
        LoadPlan own;   // every matrix's bytes, read after the checks below (or by the caller's pass)
        LoadPlan& file_plan = into != nullptr ? *into : own;
        // One allocation holds every matrix: separate hipMalloc calls each round up to the allocator's granularity,
        // which costs about a MiB per matrix.  Matrices start at 256-byte offsets, as separate allocations do.
        constexpr uint64_t kAlign = kSlabAlign;
        const uint64_t slab_bytes = NativeDense::slab_bytes(plan_total);
        if (slab_at != nullptr && slab_cap < slab_bytes) {
            err = "native dense: the block given for the matrices is too small";
            return false;
        }
        DevicePtr slab;
        void* slab_base = slab_at;
        if (slab_base == nullptr) {
            void* a = nullptr;
            if (plan_total > 0 && hipMalloc(&a, slab_bytes) == hipSuccess) slab.reset(a);
            else (void) (void) hipGetLastError();
            slab_base = slab.get();
        }
        uint64_t slab_used = 0;
        int max_in = 0;
        uint64_t total = 0;
        uint64_t split_count = 0, split_tensors = 0;
        std::set<uint64_t> split_numbers;
        bool have_architecture = false;
        for (size_t shard_index = 0; shard_index < source_model->size(); ++shard_index) {
            const basalt::GgufFile& gguf = source_model->shard(shard_index);
            const auto* count = gguf.get("split.count");
            const auto* number = gguf.get("split.no");
            const auto* tensors = gguf.get("split.tensors.count");
            if (gguf.get("general.architecture")) {
                err = basalt::model::check_architecture(gguf);
                if (!err.empty()) return false;
                have_architecture = true;
                if (count && number && tensors && number->u == 0 && count->u > 1) {
                    split_count = count->u;
                    split_tensors = tensors->u;
                }
            } else if (!have_architecture || !split_count || !count || !number || !tensors ||
                       count->u != split_count || number->u == 0 || number->u >= split_count ||
                       tensors->u != split_tensors) {
                err = "native dense: additional shard must match the architecture-validated first shard's split metadata";
                return false;
            }
            if (number && !split_numbers.insert(number->u).second) {
                err = "native dense: duplicate split shard number"; return false;
            }
            std::vector<uint64_t> offsets;
            for (const auto& tensor : gguf.tensors()) offsets.push_back(tensor.offset);
            std::sort(offsets.begin(), offsets.end());
            if (std::adjacent_find(offsets.begin(), offsets.end()) != offsets.end()) {
                err = "native dense: tensor payload offsets overlap"; return false;
            }
            // Validate every directory span, including tensors we do not upload:
            // an ignored tensor must not overlap the native matrix that follows it.
            const uint64_t payload = gguf.file_size() - gguf.data_start();
            for (const auto& tensor : gguf.tensors()) {
                int block_elements = 0, block_bytes = 0;
                uint64_t elements = 1;
                if (tensor.shape.empty() || !basalt::block_geometry(tensor.type, block_elements, block_bytes) ||
                    tensor.shape[0] % (uint64_t) block_elements != 0) {
                    err = "native dense: invalid block geometry " + tensor.name; return false;
                }
                for (uint64_t dimension : tensor.shape) {
                    if (!dimension || elements > (std::numeric_limits<uint64_t>::max)() / dimension) {
                        err = "native dense: invalid tensor extent " + tensor.name; return false;
                    }
                    elements *= dimension;
                }
                const uint64_t blocks = elements / (uint64_t) block_elements;
                if (blocks > (std::numeric_limits<uint64_t>::max)() / (uint64_t) block_bytes) {
                    err = "native dense: tensor byte count overflow " + tensor.name; return false;
                }
                const uint64_t bytes = blocks * (uint64_t) block_bytes;
                if (tensor.offset > payload || bytes > payload - tensor.offset) {
                    err = "native dense: truncated payload " + tensor.name; return false;
                }
                const auto next = std::upper_bound(offsets.begin(), offsets.end(), tensor.offset);
                if (next != offsets.end() && bytes > *next - tensor.offset) {
                    err = "native dense: overlapping payload " + tensor.name; return false;
                }
            }
            for (const auto& tensor : gguf.tensors()) {
                if (!eligible(tensor, include_ple_key) || outside(tensor.name)) continue;
                if (!in_range(tensor.name) && tensor.name.find("ple") == std::string::npos) continue;
                if (!seen.insert(tensor.name).second) {
                    err = "native dense: duplicate tensor " + tensor.name; return false;
                }
                auto* row = table.row(tensor.name);
                if (row == nullptr) {
                    err = "native dense: tensor absent from canonical table: " + tensor.name; return false;
                }
                auto& ref = *row;
                if (ref.native_data) { err = "native dense: override already attached"; return false; }
                if (!basalt::kernels::native_mmvq_supported(tensor.type)) continue;
                // the file keeps an unquantized key here, which the PLE reads from the arena
                if (tensor.name == "blk.1.ple_key.weight" && !ref.quantized()) continue;
                if (!ref.quantized() || tensor.shape.size() != 2 ||
                    ref.ne0 <= 0 || ref.ne0 > INT_MAX || ref.ne1 <= 0 || ref.ne1 > INT_MAX ||
                    tensor.shape[0] != (uint64_t) ref.ne0 || tensor.shape[1] != (uint64_t) ref.ne1) {
                    err = "native dense: incompatible matrix " + tensor.name; return false;
                }
                const auto bytes = basalt::kernels::native_mmvq_weight_bytes(
                    tensor.type, (int) ref.ne0, (int) ref.ne1);
                void* where = nullptr;
                DevicePtr own;
                if (slab_base != nullptr && slab_used + bytes <= slab_bytes) {
                    where = (char*) slab_base + slab_used;
                    slab_used += (bytes + kAlign - 1) / kAlign * kAlign;
                } else if (slab_at != nullptr) {
                    err = "native dense: the matrices outgrow the block given for them";
                    return false;
                } else {
                    void* allocation = nullptr;
                    if (hipMalloc(&allocation, bytes) == hipSuccess) own.reset(allocation);
                    where = allocation;
                }
                if (where == nullptr) {
                    err = "native dense upload " + tensor.name + ": no device memory";
                    return false;
                }
                LoadItem it;
                it.file = file_plan.file(gguf.path());
                it.off = gguf.data_start() + tensor.offset;
                it.bytes = bytes;
                it.dev = where;
                it.device = load_dev;
                file_plan.add(it);
                max_in = (std::max)(max_in, (int) ref.ne0);
                total += bytes;
                pending.push_back(Pending{&ref, &tensor, shard_index, (int) tensor.type, bytes, where, std::move(own)});
            }
        }
        if (pending.empty()) { err = "native dense: no supported GDN/QSA matrices in supplied shards"; return false; }
        if (into == nullptr) {
            Loader loader;
            std::string upload_err;
            if (!loader.run(file_plan, upload_err)) { err = "native dense upload: " + upload_err; return false; }
        }
        void* allocation = nullptr;
        const auto status = hipMalloc(&allocation, basalt::kernels::native_q8_1_bytes(max_in));
        DevicePtr scratch(allocation);
        if (status != hipSuccess) { err = std::string("native dense scratch: ") + hipGetErrorString(status); return false; }
        // All checks and allocations finish before publishing any reference.
        weights_.reserve(pending.size());
        restore_.reserve(pending.size());
        for (auto& item : pending) {
            item.ref->native_data = item.data;
            item.ref->native_type = item.type;
            item.ref->native_q8_1 = scratch.get();
            weights_.push_back(item.data);
            restore_.push_back(RestoreEntry{item.source, item.shard, item.bytes, item.data});
            if (item.owned) allocs_.push_back(item.owned.release());
        }
        if (slab) allocs_.push_back(slab.release());
        slab_base_ = slab_base;
        slab_bytes_ = slab_base != nullptr ? (slab_at != nullptr ? slab_cap : slab_bytes) : 0;
        device_ = load_dev;
        model_ = std::move(source_model);
        scratch_ = scratch.release();
        bytes_ = total;
        return true;
    } catch (const std::exception& error) {
        err = std::string("native dense: ") + error.what();
        return false;
    }
}
} // namespace basalt::models::museglimmer::core
