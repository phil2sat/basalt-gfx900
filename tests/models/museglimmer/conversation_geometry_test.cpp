// tests/models/museglimmer/conversation_geometry_test.cpp
// Dense Muse Glimmer conversation geometry and sliding KV-ring regression checks.
// The fixture uses sentinel pointers: these paths validate metadata and sizing only.

#include "basalt/models/museglimmer/decode/conversation_snapshot.hpp"
#include "basalt/models/museglimmer/decode/layout.hpp"
#include "basalt/models/museglimmer/kernels/qsa.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

using namespace basalt::models::museglimmer::core;

namespace {

int failures = 0;

void check(bool condition, const char* label) {
    std::printf("%s  %s\n", condition ? "PASS" : "FAIL", label);
    if (!condition) ++failures;
}

template <class T>
T* sentinel(size_t index) {
    const uintptr_t address = uintptr_t{0x100000} + uintptr_t(index + 1) * uintptr_t{4096};
    return reinterpret_cast<T*>(address);
}

}  // namespace

int main() {
    ModelGeometry geometry;
    constexpr int64_t context_cells = 16384;
    constexpr int64_t prompt_tokens = 2153;
    constexpr int64_t window_cells = 2048;
    const int64_t page_size = basalt::models::museglimmer::kernels::qsa_real_shapes().page_size;

    SessionState session;
    QsaState states[52]{};
    session.max_cells = context_cells;
    session.qsa_states = states;
    session.qsa_ord0 = 0;
    session.qsa_alloc = geometry.n_layers;
    session.gdn_alloc = 0;
    session.layer_lo = 0;
    session.layer_hi = geometry.n_layers;

    for (int64_t layer = 0; layer < geometry.n_layers; ++layer) {
        QsaState& state = states[layer];
        state.max_cells = layer_kv_cells(geometry, layer, context_cells);
        state.n_pages = (state.max_cells + page_size - 1) / page_size;
        state.n_slots = state.n_pages;
        state.page_table = sentinel<int32_t>(size_t(layer) * 3);
        state.k_pool = sentinel<uint16_t>(size_t(layer) * 3 + 1);
        state.v_pool = sentinel<uint16_t>(size_t(layer) * 3 + 2);
    }

    std::string error;
    ConversationStateSizes sizes;
    check(conversation_state_sizes(geometry, sizes, error), "dense geometry is accepted");
    check(sizes.gdn == 0 && sizes.ple == 0 && sizes.tail == 0 && sizes.dead == 0 &&
              sizes.block_pos == 0,
          "dense running state has no GDN, PLE or indexer payload");

    check(conversation_session_sizes(geometry, session, sizes, error),
          "session carve accepts all 52 dense attention states");

    ConversationCheckpoint checkpoint;
    checkpoint.ids.resize(prompt_tokens);
    check(conversation_checkpoint_validate(checkpoint, session, geometry, error),
          "checkpoint validation accepts KV-only state without indexer pointers");
    check(checkpoint.state_a.empty() && checkpoint.state_b.empty() && checkpoint.state_c.empty() &&
              checkpoint.state_d.empty() && checkpoint.state_e.empty(),
          "dense checkpoint metadata contains no non-KV running-state payload");

    check(conversation_checkpoint_save_layers(checkpoint, session, geometry, 0, geometry.n_layers, error),
          "layer-split checkpoint accepts the dense 52-layer attention mapping");

    std::vector<int32_t> ids(prompt_tokens, 1);
    std::vector<ConversationImageKey> images;
    std::vector<ConversationCheckpoint> checkpoints;
    const ConversationView view{ids, images, checkpoints, false};
    size_t snapshot_bytes = 0;
    check(conversation_snapshot_bytes(view, session, geometry, static_cast<const QsaState*>(nullptr),
                                      snapshot_bytes, error),
          "snapshot sizing accepts a 2,153-token prompt with 2,048-cell sliding KV rings");
    check(snapshot_bytes > 0, "snapshot sizing includes the dense attention KV payload");

    bool sliding_ring_sizes_match = true;
    bool global_layers_keep_context = true;
    for (int64_t layer = 0; layer < geometry.n_layers; ++layer) {
        const int64_t expected = layer_kv_cells(geometry, layer, context_cells);
        sliding_ring_sizes_match &= states[layer].max_cells == expected;
        if (is_global_layer(geometry, layer))
            global_layers_keep_context &= expected == context_cells;
        else
            sliding_ring_sizes_match &= expected == window_cells;
    }
    check(sliding_ring_sizes_match, "39 sliding layers retain 2,048-cell KV rings");
    check(global_layers_keep_context, "13 global layers retain the full context KV");

    std::printf("%s (%d failures)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
