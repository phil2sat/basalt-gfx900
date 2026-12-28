#pragma once
#include "basalt/models/museglimmer/shared_compat.hpp"

#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

namespace basalt { struct TensorInfo; class GgufModel; }
namespace basalt::core { class LoadPlan; class WeightTable; struct WeightRef; struct Json; struct PackFiles; }

namespace basalt::models::museglimmer::core {

// Experimental GDN/QSA/shared-expert projection overrides. Upload unchanged native GGUF
// blocks once, then attach them to the matching canonical WeightRef. Unsupported
// types retain their canonical paths. Owns one Q8_1 scratch vector shared by all
// these projections, so use one ordered session stream and keep this object
// alive until all graphs that reference it have been destroyed and synchronized.
class NativeDense {
public:
    NativeDense() = default;
    ~NativeDense();
    NativeDense(const NativeDense&) = delete;
    NativeDense& operator=(const NativeDense&) = delete;
    /// With layer_hi >= 0, only the `blk.<l>.` matrices with layer_lo <= l < layer_hi are uploaded (a layer
    /// split's stage holds its own layers' projections, not the whole model's); the others keep data == nullptr.
    /// `slab_at`: the device block (`slab_cap` bytes, `slab_bytes` long at least) the matrices go in instead of one this
    /// object allocates and owns.  With `into` the reads are queued there for the caller's pass.
    bool load(const std::vector<std::string>& shards, WeightTable& table, std::string& err,
              bool include_ple_key = false, int64_t layer_lo = 0, int64_t layer_hi = -1, void* slab_at = nullptr,
              uint64_t slab_cap = 0, LoadPlan* into = nullptr);
    /// The bytes of the block the matrices of `plan_bytes`' total take (their alignment included).
    static uint64_t slab_bytes(uint64_t plan_total);
    /// Plan v0.3 P1: the canonical tensor names `load` would serve natively from these shards (eligible name,
    /// supported type, 2-D), read from the GGUF headers only - so the canonical arena can skip them.
    static bool served_names(const std::vector<std::string>& shards, bool include_ple_key,
                             std::set<std::string>& out, std::string& err);
    /// The bytes `load` with the same arguments will write to the device, from the GGUF headers only.
    static bool plan_bytes(const std::vector<std::string>& shards, bool include_ple_key, int64_t layer_lo,
                           int64_t layer_hi, uint64_t& out, std::string& err);
    /// The bytes `plan_bytes` counts, by block: `per_layer[l]` for the `blk.<l>.` matrices, `shared` for the PLE key (a
    /// stage always holds it).
    static bool plan_bytes_by_layer(const std::vector<std::string>& shards, bool include_ple_key, int64_t n_layers,
                                    std::vector<uint64_t>& per_layer, uint64_t& shared, std::string& err);
    /// Layer split: load only blocks [lb, le) (every other `blk.N.` projection belongs to another GPU's stage; the
    /// PLE tensors are loaded everywhere).  Process-wide, read by the next `load`; (-1, -1) = all layers.
    static void set_layer_range(int lb, int le);
    /// A model whose dense index holds `blk.1.ple_key.weight` unquantized serves the PLE from that row, so the key is
    /// taken out of `skip` and `load` does not upload the source tensor over it.  A quantized row leaves `skip`
    /// unchanged.
    static bool keep_unquantized_ple_key(const PackFiles& pack, std::set<std::string>& skip, std::string& err);
    uint64_t weight_bytes() const { return bytes_; }
    size_t tensor_count() const { return weights_.size(); }

    // Dynamic vision temporarily reuses this exact allocation. Every native_data pointer stays stable,
    // so captured inference graphs remain valid after restore().
    bool borrowable() const { return slab_base_ != nullptr && model_ != nullptr && !restore_.empty(); }
    void* borrow_base() const { return slab_base_; }
    uint64_t borrow_capacity() const { return slab_bytes_; }
    bool restore(void* stream, std::string& err) const;

private:
    struct RestoreEntry {
        const TensorInfo* tensor = nullptr;
        size_t shard = 0;
        uint64_t bytes = 0;
        void* destination = nullptr;
    };

    std::vector<void*> weights_;   // each matrix
    std::vector<void*> allocs_;    // the device allocations holding them
    std::unique_ptr<GgufModel> model_;  // keeps the original .basalt GGUF view mapped for weight restoration
    std::vector<RestoreEntry> restore_;
    void* slab_base_ = nullptr;
    uint64_t slab_bytes_ = 0;
    int device_ = -1;
    void* scratch_ = nullptr;
    uint64_t bytes_ = 0;
};


/// Streams the quantized Muse Glimmer dense projections of a contiguous tail of target layers through one fixed
/// device slot. The WeightRefs keep stable pointers into that slot, so per-layer HIP graphs remain valid; stage_layer
/// replaces the slot contents immediately before the host launches that layer's graph.
class NativeDenseStream {
public:
    NativeDenseStream() = default;
    ~NativeDenseStream();
    NativeDenseStream(const NativeDenseStream&) = delete;
    NativeDenseStream& operator=(const NativeDenseStream&) = delete;

    /// Header-only estimate of the one-layer device slot. Includes role alignment and the shared Q8_1 scratch.
    static bool plan_bytes(const std::vector<std::string>& shards, int64_t layer_lo, int64_t n_layers,
                           uint64_t& slot_bytes, uint64_t& scratch_bytes, std::string& err);

    /// Map the source shards and bind their [layer_lo, n_layers) projections to one reusable slot.
    bool load(const std::vector<std::string>& shards, WeightTable& table, int64_t layer_lo,
              int64_t n_layers, std::string& err);
    /// Queue the selected target layer's original GGUF matrices into their stable slot addresses.
    bool stage_layer(int64_t layer, void* stream, std::string& err) const;

    bool loaded() const { return slot_ != nullptr; }
    int64_t layer_lo() const { return layer_lo_; }
    int64_t n_layers() const { return n_layers_; }
    uint64_t slot_bytes() const { return slot_bytes_; }
    uint64_t scratch_bytes() const { return scratch_bytes_; }

private:
    struct Entry {
        const TensorInfo* tensor = nullptr;
        size_t shard = 0;
        int role = -1;
        uint64_t bytes = 0;
        uint64_t slot_offset = 0;
        WeightRef* ref = nullptr;
    };

    std::unique_ptr<GgufModel> model_;
    std::map<int64_t, std::vector<Entry>> layers_;
    void* slot_ = nullptr;
    void* scratch_ = nullptr;
    int device_ = -1;
    int64_t layer_lo_ = 0;
    int64_t n_layers_ = 0;
    uint64_t slot_bytes_ = 0;
    uint64_t scratch_bytes_ = 0;
};

/// The dense index's rows the weight arena does NOT load, because the
/// projections NativeDense uploads from the GGUF view (`served_names`), the head and the token embedding, a PLE key
/// the index keeps in the arena when it is unquantized, and every row the index lists with a shape alone
/// (`dst_bytes == 0`) - the hyper-connection matrices the engine reads from their 8-bit copies are that case.  Those
/// rows stay in the table with their metadata (skipped rows keep it), so the shape checks and the 8-bit copies still
/// find them; `meta` is the model file's meta, whose `tensors` must hold each shape-only row (the GGUF view does).
bool arena_skip(const std::vector<std::string>& shards, const Json& meta, const PackFiles& pack,
                std::set<std::string>& skip, std::string& err);
} // namespace basalt::models::museglimmer::core
