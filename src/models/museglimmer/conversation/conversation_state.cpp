#include "basalt/models/museglimmer/shared_compat.hpp"
#include <chrono>
#include <hip/hip_runtime.h>
#include "basalt/core/device_copy.hpp"
#include "basalt/models/museglimmer/decode/conversation_snapshot.hpp"
#include "basalt/models/museglimmer/decode/kv_arena.hpp"
#include "basalt/models/museglimmer/kernels/kv_q4.hpp"
#include "conversation_checked.hpp"

#include <algorithm>
#include <array>
#include <limits>
#include <cstring>
#include <memory>
#include <unordered_set>

namespace basalt::models::museglimmer::core {
namespace {
using conversation_detail::add;
using conversation_detail::product;

std::array<int64_t, 18> geometry_key(const ModelGeometry& g) {
    return {g.n_embd, g.n_layers, g.qsa_interval, g.ssm_state_size, g.ssm_k_heads,
            g.ssm_v_heads, g.ssm_d_conv, g.ssm_conv_channels, g.ssm_value_dim,
            g.n_head, g.n_head_kv, g.head_dim, g.idx_q_heads, g.idx_key_dim,
            g.hc, g.hc_lr, g.n_expert, g.n_ff};
}

bool fail(std::string& error, const char* message) {
    error = std::string("conversation snapshot: ") + message;
    return false;
}

bool sync(std::string& error) {
    const auto status = hipDeviceSynchronize();
    if (status == hipSuccess) return true;
    error = std::string("conversation snapshot synchronize: ") + hipGetErrorString(status);
    return false;
}

bool copy(void* dst, const void* src, size_t bytes, std::string& error) {
    if (!bytes) return true;
    if (!dst || !src) return fail(error, "missing running-state buffer");
    const auto status = basalt::core::device_copy(dst, src, bytes, hipMemcpyDefault);
    if (status == hipSuccess) return true;
    error = std::string("conversation snapshot running-state copy: ") + hipGetErrorString(status);
    return false;
}

// The session's carve: `qsa_states` keeps global ordinals and holds the owned ones
// [qsa_ord0, qsa_ord0 + qsa_alloc); `gdn_state` holds `gdn_alloc` rows. A whole-model session owns every layer.
size_t owned_qsa(const SessionState& ss) { return (size_t) std::max<int64_t>(ss.qsa_alloc, 0); }
const QsaState& owned(const SessionState& ss, size_t j) { return ss.qsa_states[(size_t) ss.qsa_ord0 + j]; }

bool kv_storage_present(const QsaState& st) {
    if (st.max_cells <= 0 || !st.page_table) return false;
    if (st.kv_mode != 0) return st.n_slots > 0 && st.host.present();
    if (st.kv_hybrid) return st.k_q != nullptr && st.k_scale != nullptr && st.v_q4 != nullptr;
    if (st.kv_q4) return st.k_q4 != nullptr && st.v_q4 != nullptr;
    if (st.kv_int8) return st.k_q != nullptr && st.v_q != nullptr &&
                          st.k_scale != nullptr && st.v_scale != nullptr;
    return st.k_pool != nullptr && st.v_pool != nullptr;
}

bool image_keys(const std::vector<ConversationImageKey>& images, size_t tokens) {
    int64_t previous = -1;
    for (const auto& image : images) {
        if (image.start <= previous || image.start < 0 || (uint64_t) image.start >= tokens) return false;
        previous = image.start;
    }
    return true;
}

bool checkpoint_targets(const SessionState& ss, const ModelGeometry& g, size_t tokens,
                        ConversationStateSizes& z, std::string& error) {
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (ss.max_cells < 0 || tokens > (uint64_t) ss.max_cells || (z.gdn && !ss.gdn_state) ||
        (owned_qsa(ss) && !ss.qsa_states)) return fail(error, "invalid session running-state targets");
    const bool dense_kv = conversation_kv_only_dense(g);
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        if (!kv_storage_present(st) || (!dense_kv && tokens > (uint64_t) st.max_cells))
            return fail(error, "invalid attention K/V running-state target");
        if (dense_kv) continue;
        const auto block = basalt::models::museglimmer::kernels::qsa_real_shapes().idx_block;
        size_t pooled_bytes = 0;
        if (!st.idx_tail || !st.idx_dead || !st.idx_block_pos || !st.idx_pooled ||
            (tokens && tokens / (uint64_t) block >= (uint64_t) std::max<int64_t>(0, st.idx_pooled_rows)) ||
            !product(pooled_bytes, {tokens / (uint64_t) block + 1, (uint64_t) g.idx_key_dim, sizeof(float)}))
            return fail(error, "invalid indexer running-state target");
    }
    return true;
}

bool view_validate(const ConversationView& view, const SessionState& ss,
                   const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, view.ids.size(), z, error)) return false;
    if (view.ids.empty() || !image_keys(view.images, view.ids.size()) ||
        std::any_of(view.ids.begin(), view.ids.end(), [](int32_t id) { return id < 0; }))
        return fail(error, "invalid live token/image metadata");
    for (const auto& c : view.checkpoints) {
        if (!c.stage_parts.empty() || c.ids.empty() || c.ids.size() > view.ids.size() ||
            !std::equal(c.ids.begin(), c.ids.end(), view.ids.begin()))
            return fail(error, "checkpoint is not a live token prefix");
        if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
        size_t image = 0;
        for (const auto& key : view.images) {
            if ((uint64_t) key.start >= c.ids.size()) break;
            if (image >= c.imgs.size() || !(c.imgs[image++] == key))
                return fail(error, "checkpoint image identity differs");
        }
        if (image != c.imgs.size()) return fail(error, "checkpoint image prefix differs");
    }
    return true;
}

bool metadata_bytes(const ConversationCheckpoint& c, size_t& total) {
    size_t ids = 0, images = 0;
    if (!product(ids, {c.ids.size(), sizeof(int32_t)}) ||
        !product(images, {c.imgs.size(), sizeof(ConversationImageKey)})) return false;
    for (size_t n : {ids, images, c.state_a.size(), c.state_b.size(), c.state_c.size(),
                     c.state_d.size(), c.state_e.size(), c.state_f.size(),
                     c.extension ? c.extension->bytes() : size_t(0)})
        if (!add(total, n)) return false;
    return true;
}

constexpr int64_t kDenseRingPageCells = 4;
constexpr uint32_t kDenseRingDeltaMagic = 0x44524B56u;
constexpr uint32_t kDenseRingDeltaVersion = 1;

struct DenseRingBacking {
    uint8_t* data = nullptr;
    size_t bytes = 0;
    ~DenseRingBacking() {
        if (data != nullptr) (void) hipHostFree(data);
    }
};

struct DenseRingPage {
    std::shared_ptr<DenseRingBacking> backing;
    size_t offset = 0;
};

struct DenseRingLayer {
    int64_t ordinal = 0;
    int64_t capacity = 0;
    int format = 0;
    int n_buffers = 0;
    std::array<size_t, 4> stride{};
    std::vector<std::shared_ptr<DenseRingPage>> pages;
};

bool dense_ring_layer_layout(const QsaState& st, const ModelGeometry& g, int64_t ordinal,
                             DenseRingLayer& out, std::string& error, bool allocate_pages = true) {
    if (st.max_cells <= 0 || st.max_cells % kDenseRingPageCells != 0 ||
        st.kv_mode != 0 || (st.kv_arena != nullptr && st.kv_arena->cells() < st.max_cells) || st.kv_k8v5 ||
        g.n_head_kv <= 0 || g.head_dim <= 0) {
        error = "dense sliding K/V ring: unsupported layer storage or geometry";
        return false;
    }
    out = {};
    out.ordinal = ordinal;
    out.capacity = st.max_cells;
    const size_t heads = (size_t) g.n_head_kv;
    const size_t dim = (size_t) g.head_dim;
    if (st.kv_hybrid) {
        out.format = 3;
        out.n_buffers = 3;
        out.stride[0] = heads * dim;
        out.stride[1] = heads * (dim / 64) * sizeof(uint16_t);
        out.stride[2] = heads * (size_t) basalt::models::museglimmer::kernels::kv_q4_bytes_per_head((int) g.head_dim);
        if (!st.k_q || !st.k_scale || !st.v_q4) goto missing;
    } else if (st.kv_q4) {
        out.format = 2;
        out.n_buffers = 2;
        out.stride[0] = heads * (size_t) basalt::models::museglimmer::kernels::kv_q4_bytes_per_head((int) g.head_dim);
        out.stride[1] = out.stride[0];
        if (!st.k_q4 || !st.v_q4) goto missing;
    } else if (st.kv_int8) {
        out.format = 1;
        out.n_buffers = 4;
        out.stride[0] = heads * dim;
        out.stride[1] = heads * dim;
        out.stride[2] = heads * (dim / 64) * sizeof(uint16_t);
        out.stride[3] = out.stride[2];
        if (!st.k_q || !st.v_q || !st.k_scale || !st.v_scale) goto missing;
    } else {
        out.format = 0;
        out.n_buffers = 2;
        out.stride[0] = heads * dim * sizeof(uint16_t);
        out.stride[1] = out.stride[0];
        if (!st.k_pool || !st.v_pool) goto missing;
    }
    if (allocate_pages) {
        out.pages.resize((size_t) (st.max_cells / kDenseRingPageCells));
        for (auto& page : out.pages) page = std::make_shared<DenseRingPage>();
    }
    return true;

missing:
    error = "dense sliding K/V ring: a K/V buffer is missing";
    return false;
}

bool dense_ring_buffers(const QsaState& st, const DenseRingLayer& layer,
                        std::array<void*, 4>& buffers) {
    buffers = {};
    switch (layer.format) {
        case 0: buffers[0] = st.k_pool; buffers[1] = st.v_pool; break;
        case 1: buffers[0] = st.k_q; buffers[1] = st.v_q;
                buffers[2] = st.k_scale; buffers[3] = st.v_scale; break;
        case 2: buffers[0] = st.k_q4; buffers[1] = st.v_q4; break;
        case 3: buffers[0] = st.k_q; buffers[1] = st.k_scale; buffers[2] = st.v_q4; break;
        default: return false;
    }
    for (int i = 0; i < layer.n_buffers; ++i) if (buffers[(size_t) i] == nullptr) return false;
    return true;
}

size_t dense_ring_page_bytes(const DenseRingLayer& layer, size_t page) {
    const size_t cells = (size_t) std::min<int64_t>(
        kDenseRingPageCells, layer.capacity - (int64_t) page * kDenseRingPageCells);
    size_t bytes = 0;
    for (int i = 0; i < layer.n_buffers; ++i) bytes += cells * layer.stride[(size_t) i];
    return bytes;
}

bool dense_ring_page_copy(const QsaState& st, const DenseRingLayer& layer, size_t page,
                          const std::shared_ptr<DenseRingBacking>& backing, size_t offset,
                          hipStream_t stream, hipMemcpyKind direction, std::string& error) {
    std::array<void*, 4> buffers{};
    if (!dense_ring_buffers(st, layer, buffers)) {
        error = "dense sliding K/V ring: invalid page buffers";
        return false;
    }
    const size_t cells = (size_t) std::min<int64_t>(
        kDenseRingPageCells, layer.capacity - (int64_t) page * kDenseRingPageCells);
    size_t at = offset;
    for (int i = 0; i < layer.n_buffers; ++i) {
        const size_t bytes = cells * layer.stride[(size_t) i];
        if (bytes == 0) continue;
        void* device = static_cast<uint8_t*>(buffers[(size_t) i]) +
                       page * (size_t) kDenseRingPageCells * layer.stride[(size_t) i];
        void* host = backing->data + at;
        const hipError_t status = direction == hipMemcpyDeviceToHost
            ? hipMemcpyAsync(host, device, bytes, direction, stream)
            : hipMemcpyAsync(device, host, bytes, direction, stream);
        if (status != hipSuccess) {
            error = std::string("dense sliding K/V ring page copy: ") + hipGetErrorString(status);
            return false;
        }
        at += bytes;
    }
    return true;
}

bool dense_ring_same_geometry(const DenseRingLayer& x, const DenseRingLayer& y) {
    return x.ordinal == y.ordinal && x.capacity == y.capacity && x.format == y.format &&
           x.n_buffers == y.n_buffers && x.stride == y.stride;
}

bool dense_ring_same_layout(const std::vector<DenseRingLayer>& a, const std::vector<DenseRingLayer>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!dense_ring_same_geometry(a[i], b[i]) || a[i].pages.size() != b[i].pages.size()) return false;
    return true;
}

struct DenseRingDeltaHeader {
    uint32_t magic = kDenseRingDeltaMagic;
    uint32_t version = kDenseRingDeltaVersion;
    uint32_t layers = 0;
    uint32_t entries = 0;
};
struct DenseRingDeltaEntry {
    uint32_t layer = 0;
    uint32_t page = 0;
    uint32_t bytes = 0;
    uint32_t reserved = 0;
};

class DenseKvRingSnapshot final : public basalt::core::ConversationCheckpointExtension {
public:
    std::vector<DenseRingLayer> layers;

    size_t bytes() const override {
        size_t total = sizeof(*this) + layers.capacity() * sizeof(DenseRingLayer);
        std::unordered_set<const DenseRingBacking*> seen;
        for (const auto& layer : layers) {
            total += layer.pages.capacity() * sizeof(std::shared_ptr<DenseRingPage>);
            for (const auto& page : layer.pages) {
                if (!page) continue;
                if (page->backing && seen.insert(page->backing.get()).second)
                    total += page->backing->bytes;
            }
        }
        return total;
    }

    bool save_delta(const basalt::core::ConversationCheckpointExtension* base,
                    basalt::core::CheckpointBytes& out, std::string& error) const override {
        const auto* previous = dynamic_cast<const DenseKvRingSnapshot*>(base);
        if (previous == nullptr || !dense_ring_same_layout(layers, previous->layers)) {
            error = "dense sliding K/V ring: incompatible checkpoint baseline";
            return false;
        }
        struct Changed { uint32_t layer; uint32_t page; size_t bytes; const DenseRingPage* data; };
        std::vector<Changed> changed;
        size_t payload = 0;
        for (size_t li = 0; li < layers.size(); ++li) {
            for (size_t pi = 0; pi < layers[li].pages.size(); ++pi) {
                if (layers[li].pages[pi] == previous->layers[li].pages[pi]) continue;
                const auto& page = layers[li].pages[pi];
                const size_t n = dense_ring_page_bytes(layers[li], pi);
                if (!page || !page->backing || page->offset > page->backing->bytes ||
                    n > page->backing->bytes - page->offset ||
                    n > std::numeric_limits<uint32_t>::max() || li > UINT32_MAX || pi > UINT32_MAX ||
                    n > SIZE_MAX - payload) {
                    error = "dense sliding K/V ring: a checkpoint page has no preserved version";
                    return false;
                }
                changed.push_back({(uint32_t) li, (uint32_t) pi, n, page.get()});
                payload += n;
            }
        }
        if (changed.size() > UINT32_MAX ||
            changed.size() > (SIZE_MAX - sizeof(DenseRingDeltaHeader)) / sizeof(DenseRingDeltaEntry) ||
            payload > SIZE_MAX - sizeof(DenseRingDeltaHeader) - changed.size() * sizeof(DenseRingDeltaEntry)) {
            error = "dense sliding K/V ring: checkpoint delta is too large";
            return false;
        }
        const size_t header_bytes = sizeof(DenseRingDeltaHeader) + changed.size() * sizeof(DenseRingDeltaEntry);
        out.resize(header_bytes + payload);
        DenseRingDeltaHeader header;
        header.layers = (uint32_t) layers.size();
        header.entries = (uint32_t) changed.size();
        std::memcpy(out.data(), &header, sizeof header);
        size_t data_at = header_bytes;
        for (size_t i = 0; i < changed.size(); ++i) {
            const Changed& item = changed[i];
            DenseRingDeltaEntry entry{item.layer, item.page, (uint32_t) item.bytes, 0};
            std::memcpy(out.data() + sizeof header + i * sizeof entry, &entry, sizeof entry);
            const auto& page = *item.data;
            std::memcpy(out.data() + data_at, page.backing->data + page.offset, item.bytes);
            data_at += item.bytes;
        }
        return true;
    }

    std::shared_ptr<basalt::core::ConversationCheckpointExtension> apply_delta(
        const basalt::core::CheckpointBytes& delta, std::string& error) const override {
        auto result = std::make_shared<DenseKvRingSnapshot>(*this);
        if (delta.empty()) return result;
        if (delta.size() < sizeof(DenseRingDeltaHeader)) {
            error = "dense sliding K/V ring: truncated checkpoint delta";
            return {};
        }
        DenseRingDeltaHeader header{};
        std::memcpy(&header, delta.data(), sizeof header);
        if (header.magic != kDenseRingDeltaMagic || header.version != kDenseRingDeltaVersion ||
            header.layers != layers.size() ||
            header.entries > (delta.size() - sizeof header) / sizeof(DenseRingDeltaEntry)) {
            error = "dense sliding K/V ring: invalid checkpoint delta header";
            return {};
        }
        const size_t table_bytes = (size_t) header.entries * sizeof(DenseRingDeltaEntry);
        const size_t data_start = sizeof header + table_bytes;
        size_t payload = delta.size() - data_start;
        std::shared_ptr<DenseRingBacking> backing;
        if (payload > 0) {
            backing = std::make_shared<DenseRingBacking>();
            if (hipHostMalloc(reinterpret_cast<void**>(&backing->data), payload, hipHostMallocPortable) != hipSuccess) {
                error = std::string("dense sliding K/V ring: cannot allocate pinned checkpoint pages: ") +
                        hipGetErrorString(hipGetLastError());
                return {};
            }
            backing->bytes = payload;
            std::memcpy(backing->data, delta.data() + data_start, payload);
        }
        size_t at = 0;
        std::vector<std::vector<uint8_t>> seen(result->layers.size());
        for (size_t i = 0; i < result->layers.size(); ++i)
            seen[i].resize(result->layers[i].pages.size(), 0);
        for (uint32_t i = 0; i < header.entries; ++i) {
            DenseRingDeltaEntry entry{};
            std::memcpy(&entry, delta.data() + sizeof header + (size_t) i * sizeof entry, sizeof entry);
            if (entry.layer >= result->layers.size() ||
                entry.page >= result->layers[entry.layer].pages.size() ||
                seen[entry.layer][entry.page] ||
                entry.bytes != dense_ring_page_bytes(result->layers[entry.layer], entry.page) ||
                at > payload || entry.bytes > payload - at) {
                error = "dense sliding K/V ring: invalid page in checkpoint delta";
                return {};
            }
            seen[entry.layer][entry.page] = 1;
            auto page = std::make_shared<DenseRingPage>();
            page->backing = backing;
            page->offset = at;
            result->layers[entry.layer].pages[entry.page] = std::move(page);
            at += entry.bytes;
        }
        if (at != payload) {
            error = "dense sliding K/V ring: checkpoint delta has trailing data";
            return {};
        }
        return result;
    }
};

} // namespace

class DenseKvRingManager {
public:
    std::vector<DenseRingLayer> layers;

    static std::shared_ptr<DenseKvRingManager> make(const SessionState& ss, const ModelGeometry& g,
                                                    std::string& error) {
        if (!conversation_kv_only_dense(g)) return {};
        auto manager = std::make_shared<DenseKvRingManager>();
        for (size_t j = 0; j < owned_qsa(ss); ++j) {
            const QsaState& st = owned(ss, j);
            if (st.max_cells >= ss.max_cells) continue;
            DenseRingLayer layer;
            const int64_t ordinal = ss.qsa_ord0 + (int64_t) j;
            if (!dense_ring_layer_layout(st, g, ordinal, layer, error)) return {};
            manager->layers.push_back(std::move(layer));
        }
        return manager;
    }

    bool compatible(const SessionState& ss, const ModelGeometry& g, std::string& error) const {
        size_t li = 0;
        for (size_t j = 0; j < owned_qsa(ss); ++j) {
            const QsaState& st = owned(ss, j);
            if (st.max_cells >= ss.max_cells) continue;
            DenseRingLayer expected;
            if (!dense_ring_layer_layout(st, g, ss.qsa_ord0 + (int64_t) j, expected, error, false)) return false;
            if (li >= layers.size() || !dense_ring_same_geometry(layers[li], expected) ||
                layers[li].pages.size() != (size_t) (expected.capacity / kDenseRingPageCells)) {
                error = "dense sliding K/V ring: session layout changed";
                return false;
            }
            ++li;
        }
        if (li != layers.size()) {
            error = "dense sliding K/V ring: session layout changed";
            return false;
        }
        return true;
    }

    std::shared_ptr<DenseKvRingSnapshot> snapshot() const {
        auto out = std::make_shared<DenseKvRingSnapshot>();
        out->layers = layers;
        return out;
    }

    bool prepare(SessionState& ss, const ModelGeometry& g, int64_t pos0, int64_t count,
                 hipStream_t stream, std::string& error) {
        if (count <= 0 || layers.empty()) return true;
        if (!compatible(ss, g, error) || pos0 < 0 ||
            count > std::numeric_limits<int64_t>::max() - pos0 || pos0 + count > ss.max_cells) {
            if (error.empty()) error = "dense sliding K/V ring: invalid write interval";
            return false;
        }
        struct Pending { size_t layer; size_t page; size_t offset; size_t bytes; };
        std::vector<Pending> pending;
        size_t total = 0;
        const auto for_touched_pages = [&](const DenseRingLayer& layer, auto&& visit) {
            const size_t page_count = layer.pages.size();
            if (count >= layer.capacity) {
                for (size_t pi = 0; pi < page_count; ++pi) visit(pi);
                return;
            }
            const int64_t start = pos0 % layer.capacity;
            const size_t first_page = (size_t) (start / kDenseRingPageCells);
            const size_t touched_count = std::min(
                page_count, (size_t) ((start % kDenseRingPageCells + count + kDenseRingPageCells - 1) /
                                      kDenseRingPageCells));
            for (size_t p = 0; p < touched_count; ++p) visit((first_page + p) % page_count);
        };
        for (size_t li = 0; li < layers.size(); ++li) {
            const auto& layer = layers[li];
            for_touched_pages(layer, [&](size_t pi) {
                if (layer.pages[pi].use_count() <= 1 || layer.pages[pi]->backing) return;
                const size_t bytes = dense_ring_page_bytes(layer, pi);
                if (bytes > SIZE_MAX - total) {
                    error = "dense sliding K/V ring: preservation allocation overflow";
                    return;
                }
                pending.push_back({li, pi, total, bytes});
                total += bytes;
            });
            if (!error.empty()) return false;
        }
        std::shared_ptr<DenseRingBacking> backing;
        if (total > 0) {
            backing = std::make_shared<DenseRingBacking>();
            const hipError_t alloc = hipHostMalloc(reinterpret_cast<void**>(&backing->data), total, hipHostMallocPortable);
            if (alloc != hipSuccess) {
                error = std::string("dense sliding K/V ring: pinned page allocation failed: ") + hipGetErrorString(alloc);
                return false;
            }
            backing->bytes = total;
            for (const Pending& p : pending) {
                const DenseRingLayer& layer = layers[p.layer];
                const QsaState& st = ss.qsa_states[layer.ordinal];
                if (!dense_ring_page_copy(st, layer, p.page, backing, p.offset, stream,
                                          hipMemcpyDeviceToHost, error)) {
                    (void) hipStreamSynchronize(stream);
                    return false;
                }
            }
            for (const Pending& p : pending) {
                auto& page = layers[p.layer].pages[p.page];
                page->backing = backing;
                page->offset = p.offset;
            }
        }
        for (auto& layer : layers) {
            for_touched_pages(layer, [&](size_t pi) {
                auto& page = layer.pages[pi];
                // A unique restored page can be mutated in place, but its backing then becomes stale.
                // Give every backed page a fresh version before the physical ring is written.
                if (page.use_count() > 1 || page->backing)
                    page = std::make_shared<DenseRingPage>();
            });
        }
        return true;
    }

    bool restore(SessionState& ss, const ModelGeometry& g, const DenseKvRingSnapshot& snapshot,
                 hipStream_t stream, std::string& error) {
        if (!compatible(ss, g, error) || !dense_ring_same_layout(layers, snapshot.layers)) {
            if (error.empty()) error = "dense sliding K/V ring: incompatible restored checkpoint";
            return false;
        }
        struct Pending { size_t layer; size_t page; size_t offset; size_t bytes; };
        std::vector<Pending> pending;
        size_t total = 0;
        bool changed = false;
        for (size_t li = 0; li < layers.size(); ++li) {
            const DenseRingLayer& current = layers[li];
            const DenseRingLayer& saved = snapshot.layers[li];
            for (size_t pi = 0; pi < current.pages.size(); ++pi) {
                if (current.pages[pi] == saved.pages[pi]) continue;
                changed = true;
                const auto& page = current.pages[pi];
                if (!page) {
                    error = "dense sliding K/V ring: current page version is missing";
                    return false;
                }
                // Preserve only current pages that the restore will overwrite and that
                // another checkpoint still references. Unchanged checkpoint pages must
                // not be detached: their bytes may still live only in the physical ring.
                if (page.use_count() <= 1 || page->backing) continue;
                const size_t bytes = dense_ring_page_bytes(current, pi);
                if (bytes > SIZE_MAX - total) {
                    error = "dense sliding K/V ring: restore preservation size overflow";
                    return false;
                }
                pending.push_back({li, pi, total, bytes});
                total += bytes;
            }
        }
        if (!changed) return true;
        std::shared_ptr<DenseRingBacking> backing;
        if (total > 0) {
            backing = std::make_shared<DenseRingBacking>();
            const hipError_t alloc = hipHostMalloc(reinterpret_cast<void**>(&backing->data), total, hipHostMallocPortable);
            if (alloc != hipSuccess) {
                error = std::string("dense sliding K/V ring: restore preservation allocation failed: ") +
                        hipGetErrorString(alloc);
                return false;
            }
            backing->bytes = total;
            for (const Pending& p : pending) {
                const DenseRingLayer& layer = layers[p.layer];
                const QsaState& st = ss.qsa_states[layer.ordinal];
                if (!dense_ring_page_copy(st, layer, p.page, backing, p.offset, stream,
                                          hipMemcpyDeviceToHost, error)) {
                    (void) hipStreamSynchronize(stream);
                    return false;
                }
            }
            for (const Pending& p : pending) {
                auto& page = layers[p.layer].pages[p.page];
                page->backing = backing;
                page->offset = p.offset;
            }
        }
        for (size_t li = 0; li < layers.size(); ++li) {
            DenseRingLayer& current = layers[li];
            const DenseRingLayer& saved = snapshot.layers[li];
            const QsaState& st = ss.qsa_states[current.ordinal];
            for (size_t pi = 0; pi < current.pages.size(); ++pi) {
                if (current.pages[pi] == saved.pages[pi]) continue;
                const auto& page = saved.pages[pi];
                if (!page) {
                    error = "dense sliding K/V ring: checkpoint page version is missing";
                    return false;
                }
                const size_t bytes = dense_ring_page_bytes(saved, pi);
                if (page->backing) {
                    if (page->offset > page->backing->bytes || bytes > page->backing->bytes - page->offset) {
                        error = "dense sliding K/V ring: checkpoint page backing is out of range";
                        return false;
                    }
                    if (!dense_ring_page_copy(st, current, pi, page->backing, page->offset, stream,
                                              hipMemcpyHostToDevice, error)) return false;
                }
                // An unbacked checkpoint page has never been overwritten through the
                // managed ring path; its matching bytes are already in the physical ring.
                // Keep its version without inventing a host copy of potentially newer data.
                current.pages[pi] = page;
            }
        }
        return true;
    }
};


bool conversation_ring_prepare_write(SessionState& session, const ModelGeometry& g, int64_t pos0,
                                     int64_t count, void* stream, std::string& error) {
    if (!conversation_kv_only_dense(g)) return true;
    if (!session.kv_versions) {
        session.kv_versions = DenseKvRingManager::make(session, g, error);
        if (!error.empty()) return false;
    }
    if (!session.kv_versions) return true;
    return session.kv_versions->prepare(session, g, pos0, count, (hipStream_t) stream, error);
}

bool conversation_ring_copy_current(SessionState& source, SessionState& target,
                                    const ModelGeometry& g, std::string& error) {
    if (!conversation_kv_only_dense(g)) return true;
    // The target may have a different context cap. A session shorter than the sliding
    // window has no ring map, while a longer target may need a fresh one after the copy.
    auto target_map = DenseKvRingManager::make(target, g, error);
    if (!error.empty()) return false;
    if (!target_map || target_map->layers.empty()) {
        target.kv_versions = std::move(target_map);
        return true;
    }
    if (!source.kv_versions || source.kv_versions->layers.empty()) {
        target.kv_versions = std::move(target_map);
        return true;
    }
    if (!source.kv_versions->compatible(source, g, error)) return false;
    // The target has its own physical K/V buffers. Clone the version map without mutating
    // the source; unbacked pages are detached below, while immutable host-backed versions stay shared.
    const hipError_t sync_status = hipDeviceSynchronize();
    if (sync_status != hipSuccess) {
        error = std::string("dense sliding K/V ring: source version sync failed: ") +
                hipGetErrorString(sync_status);
        return false;
    }
    auto copy = std::make_shared<DenseKvRingManager>(*source.kv_versions);
    // Each session owns its unbacked physical page versions; only immutable pinned pages may be shared.
    for (auto& layer : copy->layers)
        for (auto& page : layer.pages)
            if (page && !page->backing) page = std::make_shared<DenseRingPage>();
    if (!copy->compatible(target, g, error)) return false;
    target.kv_versions = std::move(copy);
    return true;
}

bool conversation_ring_rebase(SessionState& session, const ModelGeometry& g, std::string& error) {
    if (!conversation_kv_only_dense(g)) return true;
    session.kv_versions = DenseKvRingManager::make(session, g, error);
    return error.empty();
}

bool conversation_ring_adopt(SessionState& session, const ModelGeometry& g,
                             const std::shared_ptr<ConversationCheckpointExtension>& extension,
                             bool restore_pages, void* stream, std::string& error) {
    if (!conversation_kv_only_dense(g) || !extension) return true;
    auto snapshot = std::dynamic_pointer_cast<DenseKvRingSnapshot>(extension);
    if (!snapshot) {
        error = "dense sliding K/V ring: checkpoint extension has an unknown type";
        return false;
    }
    if (!session.kv_versions) {
        session.kv_versions = DenseKvRingManager::make(session, g, error);
        if (!error.empty()) return false;
    }
    if (!session.kv_versions) return true;
    if (restore_pages) return session.kv_versions->restore(session, g, *snapshot, (hipStream_t) stream, error);
    if (!session.kv_versions->compatible(session, g, error) ||
        !dense_ring_same_layout(session.kv_versions->layers, snapshot->layers)) {
        if (error.empty()) error = "dense sliding K/V ring: incompatible adopted checkpoint";
        return false;
    }
    session.kv_versions->layers = snapshot->layers;
    return true;
}

bool conversation_ring_apply_delta(const std::shared_ptr<ConversationCheckpointExtension>& base,
                                   const CheckpointBytes& delta,
                                   std::shared_ptr<ConversationCheckpointExtension>& out,
                                   std::string& error) {
    auto snapshot = std::dynamic_pointer_cast<DenseKvRingSnapshot>(base);
    if (!snapshot) {
        error = "dense sliding K/V ring: missing base snapshot for checkpoint delta";
        return false;
    }
    out = snapshot->apply_delta(delta, error);
    return out != nullptr;
}


bool conversation_state_sizes(const ModelGeometry& g, ConversationStateSizes& z, std::string& error) {
    z = {};
    const auto key = geometry_key(g);
    for (size_t i = 0; i < key.size(); ++i)
        if (key[i] < 0) return fail(error, "invalid model geometry");
    if (conversation_kv_only_dense(g)) {
        if (g.n_embd <= 0 || g.n_layers <= 0 || g.n_head <= 0 ||
            g.n_head_kv <= 0 || g.head_dim <= 0)
            return fail(error, "invalid dense attention geometry");
        return true;
    }
    for (size_t i = 0; i < key.size(); ++i)
        if (i != 1 && key[i] == 0) return fail(error, "invalid model geometry");
    size_t recurrence = 0, convolution = 0;
    if (!product(recurrence, {(uint64_t) g.ssm_state_size, (uint64_t) g.ssm_v_heads, (uint64_t) g.ssm_state_size}) ||
        !product(convolution, {(uint64_t) g.ssm_conv_channels, (uint64_t) (g.ssm_d_conv - 1)}) ||
        !add(recurrence, convolution) ||
        !product(z.gdn, {(uint64_t) g.n_gdn_layers(), recurrence, sizeof(float)}) ||
        !product(z.ple, {basalt::models::museglimmer::kernels::NG_HIST, (uint64_t) basalt::models::museglimmer::kernels::ple_hc_dim(), sizeof(float)}) ||
        !product(z.tail, {(uint64_t) (basalt::models::museglimmer::kernels::qsa_real_shapes().idx_block - 1),
                          (uint64_t) g.idx_key_dim, sizeof(float)}) ||
        !product(z.dead, {(uint64_t) g.idx_key_dim, sizeof(float)}))
        return fail(error, "running-state byte count overflow");
    z.block_pos = sizeof(int32_t);
    size_t total = 0;
    if (!product(total, {(uint64_t) g.n_qsa_layers(), z.tail}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.dead}) ||
        !product(total, {(uint64_t) g.n_qsa_layers(), z.block_pos}))
        return fail(error, "indexer byte count overflow");
    return true;
}

bool conversation_session_sizes(const ModelGeometry& g, const SessionState& ss, ConversationStateSizes& z,
                                std::string& error) {
    if (!conversation_state_sizes(g, z, error)) return false;
    const int64_t n_gdn = conversation_kv_only_dense(g) ? 0 : g.n_gdn_layers();
    const int64_t n_qsa = n_attn_states(g);
    if (ss.gdn_alloc < 0 || ss.gdn_alloc > n_gdn || ss.qsa_ord0 < 0 || ss.qsa_alloc < 0 ||
        ss.qsa_ord0 > n_qsa || ss.qsa_alloc > n_qsa - ss.qsa_ord0)
        return fail(error, "invalid session layer carve");
    // z.gdn is n_gdn whole rows; the session holds gdn_alloc of them (all of them for the default full range)
    z.gdn = n_gdn > 0 ? z.gdn / (size_t) n_gdn * (size_t) ss.gdn_alloc : 0;
    return true;
}

bool conversation_checkpoint_validate(const ConversationCheckpoint& c, const SessionState& ss,
                                      const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (c.state_a.size() != z.gdn || c.state_b.size() != (ss.ple_hist ? z.ple : 0) ||
        c.state_c.size() != layers * z.tail || c.state_d.size() != layers * z.dead ||
        c.state_e.size() != layers * z.block_pos || !image_keys(c.imgs, c.ids.size()) ||
        (c.extension && !std::dynamic_pointer_cast<DenseKvRingSnapshot>(c.extension) && conversation_kv_only_dense(g)) ||
        (!conversation_kv_only_dense(g) && (c.extension || !c.state_f.empty())))
        return fail(error, "invalid checkpoint running-state payload");
    return true;
}

namespace {
// The running state as the checkpoint's five byte parts, each a packed list of this session's device regions.
template <class P, class C>
std::vector<Segment<P>> state_segments(C& c, const SessionState& ss, const ConversationStateSizes& z) {
    std::vector<Segment<P>> v(5);
    v[0] = {c.state_a.data(), {{ss.gdn_state, z.gdn}}};
    v[1] = {c.state_b.data(), {{ss.ple_hist, ss.ple_hist ? z.ple : 0}}};
    v[2].host = c.state_c.data();
    v[3].host = c.state_d.data();
    v[4].host = c.state_e.data();
    for (size_t j = 0; j < owned_qsa(ss); ++j) {
        const auto& st = owned(ss, j);
        v[2].regions.push_back({st.idx_tail, z.tail});
        v[3].regions.push_back({st.idx_dead, z.dead});
        v[4].regions.push_back({st.idx_block_pos, z.block_pos});
    }
    return v;
}

void size_parts(ConversationCheckpoint& c, const SessionState& ss, const ConversationStateSizes& z) {
    const size_t layers = owned_qsa(ss);
    c.state_a.resize(z.gdn); c.state_b.resize(ss.ple_hist ? z.ple : 0);
    c.state_c.resize(layers * z.tail); c.state_d.resize(layers * z.dead); c.state_e.resize(layers * z.block_pos);
}
} // namespace

size_t conversation_checkpoint_bytes(const SessionState& ss, const ModelGeometry& g) {
    ConversationStateSizes z;
    std::string error;
    if (!conversation_session_sizes(g, ss, z, error)) return 0;
    const size_t layers = owned_qsa(ss);
    return z.gdn + (ss.ple_hist ? z.ple : 0) + layers * (z.tail + z.dead + z.block_pos);
}

bool conversation_checkpoint_save(ConversationCheckpoint& c, const SessionState& ss,
                                  const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    size_parts(c, ss, z);
    if (!checkpoint_copy_out(state_segments<uint8_t>(c, ss, z), nullptr, error)) return false;
    if (conversation_kv_only_dense(g)) {
        if (!ss.kv_versions) {
            ss.kv_versions = DenseKvRingManager::make(ss, g, error);
            if (!error.empty()) return false;
        }
        if (ss.kv_versions) c.extension = ss.kv_versions->snapshot();
    }
    return true;
}

bool conversation_checkpoint_save_deferred(CheckpointDeferral& deferral, ConversationCheckpoint& c,
                                           const SessionState& ss, const ModelGeometry& g, std::string& error) {
    ConversationStateSizes z;
    if (!checkpoint_targets(ss, g, c.ids.size(), z, error)) return false;
    size_parts(c, ss, z);
    if (!deferral.save(state_segments<uint8_t>(c, ss, z), nullptr, c.state_a.data(), error)) return false;
    if (conversation_kv_only_dense(g)) {
        if (!ss.kv_versions) {
            ss.kv_versions = DenseKvRingManager::make(ss, g, error);
            if (!error.empty()) return false;
        }
        if (ss.kv_versions) c.extension = ss.kv_versions->snapshot();
    }
    return true;
}

bool conversation_checkpoint_save_layers(ConversationCheckpoint& c, const SessionState& part, const ModelGeometry& g,
                                         int64_t layer_lo, int64_t layer_hi, std::string& error) {
    ConversationStateSizes z;
    if (!conversation_state_sizes(g, z, error)) return false;
    const int64_t g0 = layer_lo - attn_states_below(g, layer_lo);
    const int64_t g1 = layer_hi - attn_states_below(g, layer_hi);
    const int64_t q0 = attn_states_below(g, layer_lo);
    const int64_t q1 = attn_states_below(g, layer_hi);
    const size_t n_qsa = (size_t) n_attn_states(g);
    if (layer_lo < 0 || layer_hi > g.n_layers || layer_lo >= layer_hi || c.state_a.size() != z.gdn ||
        c.state_c.size() != n_qsa * z.tail || c.state_d.size() != n_qsa * z.dead || c.state_e.size() != n_qsa * z.block_pos ||
        g0 < part.gdn_ord0 || g1 > part.gdn_ord0 + part.gdn_alloc || q0 < part.qsa_ord0 ||
        q1 > part.qsa_ord0 + part.qsa_alloc || (q1 > q0 && !part.qsa_states))
        return fail(error, "a layer range's running state outside the checkpoint or the session");
    const size_t row = !conversation_kv_only_dense(g) && g.n_gdn_layers() > 0
                           ? z.gdn / (size_t) g.n_gdn_layers() : 0;
    if (g1 > g0 && !copy(c.state_a.data() + (size_t) g0 * row,
                         reinterpret_cast<const uint8_t*>(part.gdn_state) + (size_t) (g0 - part.gdn_ord0) * row,
                         (size_t) (g1 - g0) * row, error))
        return false;
    for (int64_t q = q0; q < q1; ++q) {
        const QsaState& st = part.qsa_states[q];
        if (!copy(c.state_c.data() + (size_t) q * z.tail, st.idx_tail, z.tail, error) ||
            !copy(c.state_d.data() + (size_t) q * z.dead, st.idx_dead, z.dead, error) ||
            !copy(c.state_e.data() + (size_t) q * z.block_pos, st.idx_block_pos, z.block_pos, error))
            return false;
    }
    if (conversation_kv_only_dense(g) && part.kv_versions) c.extension = part.kv_versions->snapshot();
    return true;
}

bool conversation_checkpoint_restore(const ConversationCheckpoint& c, SessionState& ss,
                                     const ModelGeometry& g, std::string& error, bool restore_ring) {
    if (!conversation_checkpoint_validate(c, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    if (!checkpoint_copy_in(state_segments<const uint8_t>(c, ss, z), nullptr, error)) return false;
    if (!c.ids.empty()) {   // the indexer's spare pooled row is a copy of the partial block's dead keys
        const size_t row = c.ids.size() / basalt::models::museglimmer::kernels::qsa_real_shapes().idx_block;
        for (size_t j = 0; j < owned_qsa(ss); ++j) {
            const auto& st = owned(ss, j);
            if (!z.dead) continue;
            if (const auto status = hipMemcpyAsync(st.idx_pooled + row * g.idx_key_dim, st.idx_dead, z.dead,
                                                    hipMemcpyDeviceToDevice, nullptr); status != hipSuccess) {
                error = std::string("conversation snapshot running-state copy: ") + hipGetErrorString(status);
                return false;
            }
        }
    }
    const size_t tokens = c.ids.size();
    ss.ple_prev[0] = tokens >= 2 ? c.ids[tokens - 2] : -1;
    ss.ple_prev[1] = tokens >= 1 ? c.ids[tokens - 1] : -1;
    if (restore_ring && conversation_kv_only_dense(g) && ss.kv_versions && !c.extension) {
        error = "conversation snapshot: dense K/V checkpoint has no ring version map";
        return false;
    }
    if (restore_ring && c.extension && !conversation_ring_adopt(ss, g, c.extension, true, nullptr, error))
        return false;
    return sync(error);
}

bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss,
                                 const ModelGeometry& g, const QsaState* draft, size_t& bytes, std::string& error) {
    bytes = 0;
    if (!view_validate(view, ss, g, error)) return false;
    ConversationStateSizes z;
    if (!conversation_session_sizes(g, ss, z, error)) return false;
    size_t ids = 0, images = 0, checkpoints = 0, layers = 0, tails = 0, dead = 0, positions = 0;
    const auto qsa = (uint64_t) owned_qsa(ss);
    if (!product(ids, {view.ids.size(), sizeof(int32_t)}) ||
        !product(images, {view.images.size(), sizeof(ConversationImageKey)}) ||
        !product(checkpoints, {view.checkpoints.size(), sizeof(ConversationCheckpoint)}) ||
        !product(layers, {qsa + (draft ? 1 : 0), sizeof(ConversationKv)}) ||
        !product(tails, {qsa, z.tail}) || !product(dead, {qsa, z.dead}) ||
        !product(positions, {qsa, z.block_pos})) return fail(error, "snapshot metadata byte count overflow");
    for (size_t n : {ids, images, checkpoints, layers, tails, dead, positions, z.gdn, ss.ple_hist ? z.ple : 0})
        if (!add(bytes, n)) return fail(error, "snapshot byte count overflow");
    for (const auto& c : view.checkpoints)
        if (!metadata_bytes(c, bytes)) return fail(error, "checkpoint byte count overflow");
    const int64_t upto = (int64_t) view.ids.size(); // view_validate bounds this by signed max_cells
    for (uint64_t i = 0; i < qsa + (draft ? 1 : 0); ++i) {
        const auto& st = i == qsa ? *draft : owned(ss, (size_t) i);
        const size_t n = conversation_kv_bytes(st, g, upto, i != qsa && !conversation_kv_only_dense(g));
        if (!n || !add(bytes, n)) return fail(error, "invalid or overflowing K/V byte estimate");
    }
    return true;
}

bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g,
                                         const QsaState* draft, size_t& bytes, std::string& error) {
    if (!conversation_snapshot_bytes(view, ss, g, draft, bytes, error)) return false;
    if (reuse.kv.empty()) return true;
    const size_t layers = owned_qsa(ss) + (draft ? 1 : 0);
    if (reuse.kv.size() != layers || reuse.unchanged_tokens < 0 ||
        reuse.unchanged_tokens > reuse.captured_tokens || reuse.unchanged_tokens > int64_t(view.ids.size()))
        return fail(error, "invalid retained K/V prefix");
    for (size_t i = 0; i < layers; ++i) {
        const bool owned_state = i < owned_qsa(ss);
        const bool index = owned_state && !conversation_kv_only_dense(g);
        const auto& st = owned_state ? owned(ss, i) : *draft;
        if (!conversation_kv_validate(reuse.kv[i], st, g, reuse.captured_tokens, index, error)) return false;
        const size_t fresh = conversation_kv_bytes(st, g, int64_t(view.ids.size()), index);
        size_t retained = 0;
        if (!conversation_kv_capture_bytes(reuse.kv[i], st, g, int64_t(view.ids.size()), index, retained, error)) return false;
        bytes -= fresh;
        if (!add(bytes, retained)) return fail(error, "retained K/V allocation overflow");
    }
    size_t directory = 0;
    if (!product(directory, {reuse.kv.capacity() - layers, sizeof(ConversationKv)}) || !add(bytes, directory))
        return fail(error, "retained K/V directory overflow");
    return true;
}

bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view,
                                const SessionState& ss, const ModelGeometry& g,
                                const QsaState* draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes) {
    size_t estimate = 0;
    if (!conversation_snapshot_capture_bytes(reuse, view, ss, g, draft, estimate, error) || !sync(error)) return false;
    // Build into a new object so a failure cannot publish a partial snapshot.
    SavedConversation captured;
    captured.geometry = geometry_key(g);
    captured.layer_lo = ss.layer_lo; captured.layer_hi = ss.layer_hi;
    captured.live.ids = view.ids; captured.live.imgs = view.images;
    captured.cvec = view.cvec; captured.checkpoints = view.checkpoints;
    const int64_t unchanged = reuse.kv.empty() ? 0 : reuse.unchanged_tokens;
    captured.kv = std::move(reuse.kv);
    const size_t layers = owned_qsa(ss);
    captured.kv.resize(layers + (draft ? 1 : 0));
    if (!conversation_checkpoint_save(captured.live, ss, g, error)) return false;
    if (conversation_kv_only_dense(g) && captured.live.extension) {
        const auto base = captured.live.extension;
        for (auto& checkpoint : captured.checkpoints) {
            if (!checkpoint.extension ||
                !checkpoint.extension->save_delta(base.get(), checkpoint.state_f, error))
                return false;
            checkpoint.extension.reset();
        }
        captured.live.extension.reset();
    }
    const int64_t upto = (int64_t) view.ids.size();
    for (size_t j = 0; j < layers; ++j) {
        const auto& st = owned(ss, j);
        // Sliding Muse layers store a modulo-position ring, not a reusable linear token prefix.
        const int64_t keep = conversation_kv_only_dense(g) && upto > st.max_cells ? 0 : unchanged;
        if (!conversation_kv_save(captured.kv[j], st, g, upto, !conversation_kv_only_dense(g), error,
                                  keep, reused_bytes)) return false;
    }
    // The draft's final cell may not have been computed when the output cap
    // was reached. Refresh that page even when the main prefix continued unchanged.
    if (draft) {
        const int64_t draft_keep = conversation_kv_only_dense(g) && upto > draft->max_cells
                                       ? 0 : std::max<int64_t>(0, unchanged - 1);
        if (!conversation_kv_save(captured.kv.back(), *draft, g, upto, false, error,
                                  draft_keep, reused_bytes)) return false;
    }
    image = std::move(captured);
    return true;
}

bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss,
                                    const ModelGeometry& g, const QsaState* draft, std::string& error) {
    if (!image.live.stage_parts.empty())
        return fail(error, "a running checkpoint's stage parts belong in the stage images, not in live.stage_parts");
    if (image.geometry != geometry_key(g)) return fail(error, "incompatible runtime geometry");
    // an image holds exactly one carve's running state and K/V: same layer range or nothing
    if (image.layer_lo != ss.layer_lo || image.layer_hi != ss.layer_hi)
        return fail(error, "snapshot from another session layer range");
    const ConversationView view{image.live.ids, image.live.imgs, image.checkpoints, image.cvec};
    if (!view_validate(view, ss, g, error) || !conversation_checkpoint_validate(image.live, ss, g, error)) return false;
    const size_t layers = owned_qsa(ss);
    if (image.kv.size() != layers + (draft ? 1 : 0)) return fail(error, "invalid K/V layer count");
    const int64_t upto = (int64_t) image.live.ids.size();
    for (size_t j = 0; j < layers; ++j)
        if (!conversation_kv_validate(image.kv[j], owned(ss, j), g, upto, !conversation_kv_only_dense(g), error)) return false;
    return !draft || conversation_kv_validate(image.kv.back(), *draft, g, upto, false, error);
}

ConversationRestore conversation_snapshot_restore(SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState* draft, std::string& error) {
    if (!conversation_snapshot_validate(image, ss, g, draft, error)) return ConversationRestore::invalid;
    if (!sync(error)) return ConversationRestore::transfer_failed;
    const int64_t upto = (int64_t) image.live.ids.size();
    if (conversation_kv_only_dense(g) &&
        !conversation_ring_prepare_write(ss, g, 0, ss.max_cells, nullptr, error))
        return ConversationRestore::transfer_failed;
    for (size_t j = 0; j < owned_qsa(ss); ++j)
        if (!conversation_kv_restore(image.kv[j], owned(ss, j), g,
                                     image.kv[j].ring ? image.kv[j].extent_tokens : upto,
                                     !conversation_kv_only_dense(g), error))
            return ConversationRestore::transfer_failed;
    if (draft && !conversation_kv_restore(image.kv.back(), *draft, g, upto, false, error))
        return ConversationRestore::transfer_failed;

    if (conversation_kv_only_dense(g)) {
        if (!conversation_ring_rebase(ss, g, error)) return ConversationRestore::transfer_failed;
        std::shared_ptr<ConversationCheckpointExtension> base;
        if (ss.kv_versions) base = ss.kv_versions->snapshot();
        if (!base) return ConversationRestore::transfer_failed;

        // Rebuild every checkpoint against the same full-ring baseline before selecting the live prefix.
        bool live_is_checkpoint = false;
        for (auto& checkpoint : image.checkpoints) {
            if (!conversation_ring_apply_delta(base, checkpoint.state_f, checkpoint.extension, error))
                return ConversationRestore::transfer_failed;
            basalt::core::CheckpointBytes{}.swap(checkpoint.state_f);   // release the applied serialized delta
            if (checkpoint.ids == image.live.ids && checkpoint.imgs == image.live.imgs) {
                // A cache hit at a checkpoint has the exact same ring delta in both payloads.
                // Share its reconstructed page map instead of allocating a second pinned copy.
                image.live.extension = checkpoint.extension;
                live_is_checkpoint = true;
            }
        }
        if (!live_is_checkpoint &&
            !conversation_ring_apply_delta(base, image.live.state_f, image.live.extension, error))
            return ConversationRestore::transfer_failed;
        basalt::core::CheckpointBytes{}.swap(image.live.state_f);

        // The checkpoint maps now hold references to the baseline pages. The live restore preserves
        // those pages before replacing the physical ring with the selected prefix's versions.
        if (!conversation_ring_adopt(ss, g, image.live.extension, true, nullptr, error))
            return ConversationRestore::transfer_failed;
        if (!conversation_checkpoint_restore(image.live, ss, g, error, false))
            return ConversationRestore::transfer_failed;
    } else if (!conversation_checkpoint_restore(image.live, ss, g, error)) {
        return ConversationRestore::transfer_failed;
    }
    return ConversationRestore::restored;
}

// the draft layer's K/V included (the stage that owns the draft head, or no layer split)
bool conversation_snapshot_bytes(const ConversationView& view, const SessionState& ss, const ModelGeometry& g,
                                 const QsaState& draft, size_t& bytes, std::string& error) {
    return conversation_snapshot_bytes(view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_capture_bytes(const ConversationKvReuse& reuse, const ConversationView& view,
                                         const SessionState& ss, const ModelGeometry& g, const QsaState& draft,
                                         size_t& bytes, std::string& error) {
    return conversation_snapshot_capture_bytes(reuse, view, ss, g, &draft, bytes, error);
}
bool conversation_snapshot_save(SavedConversation& image, const ConversationView& view, const SessionState& ss,
                                const ModelGeometry& g, const QsaState& draft, std::string& error,
                                ConversationKvReuse reuse, size_t* reused_bytes) {
    return conversation_snapshot_save(image, view, ss, g, &draft, error, std::move(reuse), reused_bytes);
}
bool conversation_snapshot_validate(const SavedConversation& image, const SessionState& ss, const ModelGeometry& g,
                                    const QsaState& draft, std::string& error) {
    // the whole-session form: a layer split's image (stage images) is restored stage by stage, never through here
    if (!image.stage_images.empty()) return fail(error, "a layer split's image restored as a single session");
    return conversation_snapshot_validate(image, ss, g, &draft, error);
}
ConversationRestore conversation_snapshot_restore(SavedConversation& image, SessionState& ss,
                                                   const ModelGeometry& g, const QsaState& draft, std::string& error) {
    return conversation_snapshot_restore(image, ss, g, &draft, error);
}
} // namespace basalt::models::museglimmer::core
