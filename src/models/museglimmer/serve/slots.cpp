#include "basalt/models/museglimmer/shared_compat.hpp"
#include <chrono>
#include <hip/hip_runtime.h>
// src/models/museglimmer/serve/slots.cpp - slots operations.
#include "basalt/models/museglimmer/shared_names.hpp"
#include "mgm_request.hpp"

namespace basalt::models::museglimmer::serve {

namespace {
bool sync_device(const char* what, std::string& e) {
    const hipError_t ce = hipDeviceSynchronize();
    if (ce != hipSuccess) {
        e = std::string(what) + ": " + hipGetErrorString(ce);
        return false;
    }
    return true;
}
}  // namespace

// a view of the solo session carrying slot b's state: what the request path and the solo verifier work on for a
// request that runs in that slot
void QfnRuntime::make_view(basalt::models::museglimmer::core::SessionState& v, int b) {
    const basalt::models::museglimmer::core::SessionState& t = *bslot_ss[0][(size_t) b];
    v = ss;
    v.gdn_state = t.gdn_state;
    v.qsa_states = t.qsa_states;
    v.kv_versions = t.kv_versions;
    v.ple_hist = t.ple_hist;
    v.ple.hist = t.ple_hist;
    v.ple_prev[0] = t.ple_prev[0];
    v.ple_prev[1] = t.ple_prev[1];
    v.ple_token = t.ple_token;
    v.ple.token = &v.ple_token;
    v.ple.prev = v.ple_prev;
}

// the session a request just left behind (its prompt) -> slot b's sessions, on every stage
bool QfnRuntime::copy_to_slot(int b, const std::vector<int32_t>& ids, std::string& e) {
    const int64_t upto = (int64_t) ids.size();
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        basalt::models::museglimmer::core::SessionState& from = k == 0 ? *rsp : stages[k - 1]->ss;
        basalt::models::museglimmer::core::SessionState& to = *bslot_ss[k][(size_t) b];
        if (from.gdn_state == to.gdn_state) continue;   // the same state (slot 0, or the request's own slot)
        const basalt::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        // the elastic KV: the slot backs the copied cells and its room past them, and gives back the rest
        if (k == 0 && (!kv_fit(to, upto + kKvGrowCells, e) || !kv_release(to, upto + kKvGrowCells, e)))
            return false;
        if (!sync_device("batch admission: device sync failed", e)) return false;
        if (!basalt::models::museglimmer::core::conversation_ring_prepare_write(to, g, 0, to.max_cells, nullptr, e))
            return false;
        basalt::core::ConversationCheckpoint ck;
        ck.ids = ids;
        if (!basalt::models::museglimmer::core::conversation_checkpoint_save(ck, from, g, e) ||
            !basalt::models::museglimmer::core::conversation_checkpoint_restore(ck, to, g, e, false))
            return false;
        for (int64_t j = 0; j < from.qsa_alloc; ++j) {
            basalt::core::ConversationKv img;
            if (!basalt::models::museglimmer::core::conversation_kv_save(img, from.qsa_states[from.qsa_ord0 + j], g, upto, true, e))
                return false;
            if (!sync_device("batch admission: device sync failed", e)) return false;
            if (!basalt::models::museglimmer::core::conversation_kv_restore(img, to.qsa_states[to.qsa_ord0 + j], g, upto, true, e))
                return false;
        }
        if (!basalt::models::museglimmer::core::conversation_ring_copy_current(from, to, g, e)) return false;
        if (!sync_device("batch admission: device sync failed", e)) return false;
    }
    if (batch_spec && !mtp.copy_store(mtp.main_store(), b, upto, e)) return false;   // the draft layer's K/V
    return true;
}

bool QfnRuntime::hold_slot(int b, const ConvCheckpoint* at, std::string& e) {
    (void) at;   // the held copy is always the slot's live state, whichever checkpoint the caller names
    slot_held = SlotHeld{};
    const int64_t upto = (int64_t) bs[(size_t) b].ids.size();
    slot_held.ck.resize(bslot_ss.size());
    slot_held.kv.resize(bslot_ss.size());
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        basalt::models::museglimmer::core::SessionState& from = *bslot_ss[k][(size_t) b];
        const basalt::models::museglimmer::core::SessionState& to = k == 0 ? *rsp : stages[k - 1]->ss;
        if (from.gdn_state == to.gdn_state) continue;
        const basalt::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        if (!sync_device("batch slot hold: device sync failed", e)) return false;
        slot_held.ck[k].ids = bs[(size_t) b].ids;
        if (!basalt::models::museglimmer::core::conversation_checkpoint_save(slot_held.ck[k], from, g, e)) return false;
        for (int64_t j = 0; j < from.qsa_alloc; ++j) {
            slot_held.kv[k].emplace_back();
            if (!basalt::models::museglimmer::core::conversation_kv_save(slot_held.kv[k].back(), from.qsa_states[from.qsa_ord0 + j], g,
                                                    upto, true, e))
                return false;
            if (!sync_device("batch slot hold: device sync failed", e)) return false;
        }
    }
    slot_held.b = b;
    return true;
}

// slot b's sessions -> the main ones (the reverse of copy_to_slot): a request that continues the
// conversation an idle slot holds reads on from there.  Every stage, the same calls.
// `at`: one of the slot's checkpoints - only the K/V up to it is copied and its state restored instead
bool QfnRuntime::copy_from_slot(int b, const ConvCheckpoint* at, std::string& e) {
    const int64_t upto = at != nullptr ? (int64_t) at->ids.size() : (int64_t) bs[(size_t) b].ids.size();
    const int64_t live_upto = (int64_t) bs[(size_t) b].ids.size();
    if (at != nullptr && at->stage_parts.size() != stages.size()) { e = "a checkpoint without its stage parts"; return false; }
    const bool held = slot_held.b == b;
    for (size_t k = 0; k < bslot_ss.size(); ++k) {
        basalt::models::museglimmer::core::SessionState& from = *bslot_ss[k][(size_t) b];
        basalt::models::museglimmer::core::SessionState& to = k == 0 ? *rsp : stages[k - 1]->ss;
        if (from.gdn_state == to.gdn_state) continue;   // the same state (slot 0, or the request's own slot)
        const basalt::core::OnDevice on_k(k == 0 ? 0 : stages[k - 1]->dev);
        if (!sync_device("batch slot restore: device sync failed", e)) return false;
        const basalt::core::ConversationCheckpoint* restore_ck = nullptr;
        basalt::core::ConversationCheckpoint current_ck;
        if (at != nullptr) {
            restore_ck = k == 0 ? at : &at->stage_parts[k - 1];
        } else if (held) {
            restore_ck = &slot_held.ck[k];
        } else {
            current_ck.ids = bs[(size_t) b].ids;
            if (!basalt::models::museglimmer::core::conversation_checkpoint_save(current_ck, from, g, e))
                return false;
            restore_ck = &current_ck;
        }
        if (!basalt::models::museglimmer::core::conversation_checkpoint_restore(*restore_ck, to, g, e, false))
            return false;
        if (!basalt::models::museglimmer::core::conversation_ring_prepare_write(to, g, 0, to.max_cells, nullptr, e))
            return false;
        for (int64_t j = 0; j < from.qsa_alloc; ++j) {
            // Copy the slot's complete live K/V. The checkpoint's ring map below rewinds only the overwritten pages.
            if (held ? !basalt::models::museglimmer::core::conversation_kv_restore(slot_held.kv[k][(size_t) j],
                                                              to.qsa_states[to.qsa_ord0 + j], g, live_upto, true, e)
                     : !basalt::models::museglimmer::core::conversation_kv_copy(from.qsa_states[from.qsa_ord0 + j],
                                                           to.qsa_states[to.qsa_ord0 + j], g, live_upto, true, e))
                return false;
        }
        if (held) {
            if (!basalt::models::museglimmer::core::conversation_ring_rebase(to, g, e) ||
                !basalt::models::museglimmer::core::conversation_ring_adopt(
                    to, g, slot_held.ck[k].extension, false, nullptr, e)) return false;
        } else if (!basalt::models::museglimmer::core::conversation_ring_copy_current(from, to, g, e)) {
            return false;
        }
        if (!basalt::models::museglimmer::core::conversation_ring_adopt(
                to, g, restore_ck->extension, true, nullptr, e)) return false;
        if (!sync_device("batch slot restore: device sync failed", e)) return false;
    }
    if (held) slot_held = SlotHeld{};
    if (batch_spec && !mtp.copy_store(b, mtp.main_store(), upto, e)) return false;
    return true;
}

// the solo conversation's draft K/V from slot 0's store back into the main sequence once a request in another slot
// has drafted there; `keep` false: the solo session gave its cells to that request, nothing comes back
void QfnRuntime::solo_draft_back(bool keep) {
    if (!solo_draft_in0) return;
    solo_draft_in0 = false;
    std::string e;
    if (keep && live_ok && !live.empty() && !mtp.copy_store(0, mtp.main_store(), (int64_t) live.size(), e))
        basalt::log::warn("basalt serve", "the solo conversation's draft K/V: %s", e.c_str());
}

}  // namespace basalt::models::museglimmer::serve
