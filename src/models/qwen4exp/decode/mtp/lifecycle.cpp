#include <chrono>
#include <hip/hip_runtime.h>
// src/models/qwen4exp/decode/mtp/lifecycle.cpp - see include/basalt/models/qwen4exp/decode/mtp.hpp.
#include "common.hpp"

namespace basalt::core {

using namespace mtp_detail;

MtpDrafter::~MtpDrafter() {
    if (cs_) hipStreamSynchronize(cs_);
    if (ev_done_) hipEventDestroy(ev_done_);
    for (auto& e : prefill_exec_) if (e) hipGraphExecDestroy(e);
    for (auto& e : prefill_dev_exec_) if (e) hipGraphExecDestroy(e);
    if (pf_dev_) hipFree(pf_dev_);
    for (auto& st : stores_)
        for (void* a : st) if (a) hipFree(a);
    if (rstage_) hipFree(rstage_);
    if (rkeep_) hipFree(rkeep_);
    if (own_R_) hipFree(own_R_);
    if (relay_) hipFree(relay_);
    for (float* r : pend_R_) if (r) hipFree(r);
    for (auto& row : round_exec_)
        for (auto& e : row) if (e) hipGraphExecDestroy(e);
    for (auto& row : step_exec_)
        for (auto& e : row) if (e) hipGraphExecDestroy(e);
    for (auto& row : cond_exec_)
        for (auto& e : row) if (e) hipGraphExecDestroy(e);
    if (cs_) hipStreamDestroy(cs_);
    if (cs2_) hipStreamDestroy(cs2_);
    if (cs3_) hipStreamDestroy(cs3_);
    if (ev_pf_) hipEventDestroy(ev_pf_);
    if (ev_pfj_) hipEventDestroy(ev_pfj_);
    if (ev_fork_) hipEventDestroy(ev_fork_);
    if (ev_join_) hipEventDestroy(ev_join_);
    if (dense_) hipFree(dense_);
    if (experts_) hipFree(experts_);
    if (state_arena_) hipFree(state_arena_);
    if (arena_) hipFree(arena_);
    if (head_logits_) hipFree(head_logits_);
    if (dhead_) hipFree(dhead_);
    if (dvocab_) hipFree(dvocab_);
    if (top_scratch_) hipFree(top_scratch_);
    if (proxy_) hipFree(proxy_);
    if (proxy_scratch_) hipFree(proxy_scratch_);
    if (gstamp_) hipFree(gstamp_);
    void* hosts[] = {h_tok_, h_step_, h_pos_, h_row_, h_out_, h_prob_};
    for (void* h : hosts) if (h) hipHostFree(h);
}


}
