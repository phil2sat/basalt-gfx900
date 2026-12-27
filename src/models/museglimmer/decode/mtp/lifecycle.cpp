#include "basalt/models/museglimmer/shared_compat.hpp"
#include <chrono>
#include <hip/hip_runtime.h>
// src/models/museglimmer/decode/mtp/lifecycle.cpp - see include/basalt/models/museglimmer/decode/mtp.hpp.
#include "common.hpp"

namespace basalt::models::museglimmer::core {

using namespace mtp_detail;

MtpDrafter::~MtpDrafter() {
    if (cs_) (void) hipStreamSynchronize(cs_);
    if (ev_done_) (void) hipEventDestroy(ev_done_);
    for (auto& e : prefill_exec_) if (e) (void) hipGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) (void) hipGraphExecDestroy(e);
    if (pf_dev_) (void) hipFree(pf_dev_);
    for (auto& st : stores_)
        for (void* a : st) if (a) (void) hipFree(a);
    if (rstage_) (void) hipFree(rstage_);
    if (rkeep_) (void) hipFree(rkeep_);
    if (own_R_) (void) hipFree(own_R_);
    if (relay_) (void) hipFree(relay_);
    for (float* r : pend_R_) if (r) (void) hipFree(r);
    for (auto& row : round_exec_)
        for (auto& e : row) if (e) (void) hipGraphExecDestroy(e);
    for (auto& row : step_exec_)
        for (auto& e : row) if (e) (void) hipGraphExecDestroy(e);
    for (auto& row : cond_exec_)
        for (auto& e : row) if (e) (void) hipGraphExecDestroy(e);
    if (cs_) (void) hipStreamDestroy(cs_);
    if (cs2_) (void) hipStreamDestroy(cs2_);
    if (cs3_) (void) hipStreamDestroy(cs3_);
    if (ev_pf_) (void) hipEventDestroy(ev_pf_);
    if (ev_pfj_) (void) hipEventDestroy(ev_pfj_);
    if (ev_fork_) (void) hipEventDestroy(ev_fork_);
    if (ev_join_) (void) hipEventDestroy(ev_join_);
    if (dense_) (void) hipFree(dense_);
    if (experts_) (void) hipFree(experts_);
    if (state_arena_) (void) hipFree(state_arena_);
    if (arena_) (void) hipFree(arena_);
    if (head_logits_) (void) hipFree(head_logits_);
    if (dhead_) (void) hipFree(dhead_);
    if (dvocab_) (void) hipFree(dvocab_);
    if (top_scratch_) (void) hipFree(top_scratch_);
    if (proxy_) (void) hipFree(proxy_);
    if (proxy_scratch_) (void) hipFree(proxy_scratch_);
    if (gstamp_) (void) hipFree(gstamp_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_};
    for (void* h : hosts) if (h) (void) hipHostFree(h);
}


}
