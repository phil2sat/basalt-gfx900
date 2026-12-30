// GFX900 fallbacks for optional high-throughput kernels that are not implemented for this architecture.
#include "basalt/models/museglimmer/shared_compat.hpp"
#include "basalt/models/museglimmer/kernels/dense_tc.hpp"
#include "basalt/models/museglimmer/kernels/hc_fused.hpp"
#include "basalt/models/museglimmer/kernels/mid_chain.hpp"
#include "basalt/models/museglimmer/kernels/q6k_head.hpp"
#include "basalt/models/museglimmer/kernels/qsa_dec_attn.hpp"
#include "basalt/models/museglimmer/kernels/qsa_dec_fused.hpp"
#include "basalt/models/museglimmer/kernels/qsa_mid.hpp"
#include "basalt/models/museglimmer/kernels/fused_gr.hpp"
#include "basalt/models/museglimmer/kernels/native_ple_postops.hpp"
#include "basalt/models/museglimmer/kernels/native_qsa_indexer.hpp"
#include "basalt/models/museglimmer/kernels/qsa_decode_attn.hpp"
#include "basalt/models/museglimmer/kernels/qsa_prompt_attn.hpp"
#include "basalt/models/museglimmer/kernels/pk_moe.hpp"
#include "basalt/models/museglimmer/kernels/qsa_seg.hpp"
#include "basalt/models/museglimmer/prefill/moe_fused.hpp"
#include "basalt/models/museglimmer/prefill/moe_fused_iq.hpp"
#include "dec_moe_peer.hpp"

#include <stdexcept>
#include <string>

namespace {
[[noreturn]] void unsupported(const char* name) {
    throw std::runtime_error(std::string("GFX900 fallback does not implement optional kernel: ") + name);
}
}  // namespace

namespace basalt::models::museglimmer::kernels {

bool qsa_block_scores_tc(const float*, const float*, const float*, const int32_t*, int64_t, int64_t,
                         const QsaShapes&, float*, void*, int64_t) {
    return false;
}
uint64_t qsa_two_pass_scratch_bytes(int64_t, int64_t) { return 0; }
bool qsa_two_pass_keys(const float*, int64_t, int64_t, int64_t, void*, uint64_t, void*) { return false; }
bool qsa_block_scores_two_pass(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, int64_t,
                               const QsaShapes&, float*, void*, uint64_t, void*, int64_t) {
    return false;
}
bool qsa_two_pass_check(const float*, const int32_t*, const float*, const int32_t*, const int32_t*,
                        int64_t, int64_t, int64_t, int64_t, void*, void*) {
    return false;
}
bool qsa_two_pass_stats(unsigned long long*, bool, void*) { return false; }

bool qsa_dec_fused_supported(const QsaShapes&) { return false; }
void qsa_dec_kv_post(const QsaDecKvPost&, int, const QsaShapes&, const RopeScaling&, void*) {
    unsupported("qsa_dec_kv_post");
}
void qsa_dec_q_post(const QsaDecQPost&, int, const QsaShapes&, const RopeScaling&, void*) {
    unsupported("qsa_dec_q_post");
}
void qsa_dec_kv_post_seg(const QsaDecKvPost&, const QsaSegTable&, int, const QsaShapes&, const RopeScaling&, bool, void*) {
    unsupported("qsa_dec_kv_post_seg");
}
bool qsa_dec_attn_supported(const QsaAttnPools&, const QsaShapes&) { return false; }
void qsa_dec_attn(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&,
                  float*, float*, int64_t, void*, const float*, float*, void*, void*) {
    unsupported("qsa_dec_attn");
}
void qsa_dec_attn_seg(const float*, const QsaSegTable&, bool, const int32_t*, const int32_t*, int64_t,
                      const QsaShapes&, float*, float*, int64_t, void*, const float*, float*, void*) {
    unsupported("qsa_dec_attn_seg");
}
bool qsa_prompt_attn_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t,
                           const QsaShapes&, float*, int64_t, void*) {
    return false;
}
bool qsa_qproj_half_supported(int, const void*, int, int) { return false; }
void qsa_qproj_half(int, const void*, const void*, float*, int, int, int, int, int, void*) {
    unsupported("qsa_qproj_half");
}

bool dense_tc_supported(int, int) noexcept { return false; }
bool dense_tc_supported(int, int, int, const void*) noexcept { return false; }
void dense_tc(int, const void*, const void*, float*, int, int, int, void*) { unsupported("dense_tc"); }
bool dense_tc_pair_supported(int, int, int) noexcept { return false; }
void dense_tc_pair(int, const void*, float*, int, int, const void*, float*, int, const void*, int, int, void*) {
    unsupported("dense_tc_pair");
}
int dense_tc_pair_mask() { return 0; }
void dense_tc_l2_prefetch(const void*, std::size_t, void*) {}
int dense_tc_mask() { return 0; }
bool dense_tc_type_on(int) noexcept { return false; }

void mid_chain_init() {}
bool mid_chain_supported(const MidChainArgs&) { return false; }
int mid_chain_ring_slots(int, int, int) { return 0; }
void mid_chain(const MidChainArgs&, void*) { unsupported("mid_chain"); }

bool hc8_enabled() { return false; }
bool hc_fused_q8_rows_ok() { return false; }
unsigned hc_fused_pub_arrivals() { return 0; }
void hc8_prepare(const uint16_t*, int, int) {}
const void* hc8_register(const uint16_t*, int, int, int8_t** q, uint16_t** s) {
    if (q) *q = nullptr;
    if (s) *s = nullptr;
    return nullptr;
}
bool hc8_lookup(const void*, const int8_t** q, const uint16_t** s, size_t* bytes) {
    if (q) *q = nullptr;
    if (s) *s = nullptr;
    if (bytes) *bytes = 0;
    return false;
}
size_t hc8_bytes() { return 0; }
bool hc8_only() { return false; }
const void* hc8_adopt(const uint16_t*, int, int) { return nullptr; }
bool hc8_view(const void*, Hc8View& view) {
    view = {};
    return false;
}
void hc8_dequant_bf16(const Hc8View&, int64_t, int64_t, uint16_t*, void*) {
    unsupported("hc8_dequant_bf16");
}
void hc_fused_init() {}
bool hc_fused_supported() { return false; }
void hc_fused_read(const HcFusedArgs&, void*) { unsupported("hc_fused_read"); }
void hc_fused_set_debug(unsigned long long*) {}
void hc_test_hold_sms(int, int*, int*, void*) {}

bool q6k_head_supported(int, int) { return false; }
void q6k_head_mmvq(const void*, const void*, float*, int, int, int, void*) { unsupported("q6k_head_mmvq"); }
size_t q6k_head_top1_scratch_bytes() { return 0; }
bool q6k_head_top1(const void*, const void*, float*, int, int, const int32_t*, int*, float*, void*, void*) {
    return false;
}
void q6k_proxy_pack(const void*, int64_t, int64_t, void*, int64_t, void*, const int32_t*) {
    unsupported("q6k_proxy_pack");
}
bool q6k_proxy_top1(const void*, const void*, const void*, int, int64_t, const int32_t*, int*, float*, void*, void*, bool) {
    return false;
}
size_t q6k_vproxy_bytes(int64_t) { return 0; }
void q6k_vproxy_pack(const void*, int64_t, void*, void*) { unsupported("q6k_vproxy_pack"); }
size_t q6k_vhead_scratch_bytes() { return 0; }
bool q6k_vhead_supported(int, int, int) { return false; }
void q6k_vhead(const void*, const void*, const void*, float*, int, int, int, void*, void*, const int*) {
    unsupported("q6k_vhead");
}

const void* dm_peer_fn_q0_m0() { return nullptr; }
const void* dm_peer_fn_q0_m1() { return nullptr; }
const void* dm_peer_fn_q1_m0() { return nullptr; }
const void* dm_peer_fn_q1_m1() { return nullptr; }

// The persistent PK-MoE fast path depends on device-specific cache, atomic and scheduling operations unavailable here.
bool pk_moe_ok(const NativeExpertLayout&) { return false; }
size_t pk_moe_scratch_bytes(int) { return 0; }
void pk_moe_experts(const NativeExpertLayout&, const PkMoeArgs&, void*, void*) { unsupported("pk_moe_experts"); }
void pk_moe_shared_done(unsigned int*, void*) { unsupported("pk_moe_shared_done"); }

// ---- the entry points of the per-shape kernel files qwen4exp compiles and Muse Glimmer does not
// (fused_gr.cu, native_ple_postops.cu, native_qsa_indexer.cu, qsa_decode_attn.cu): Muse Glimmer's dense layer reads
// its residual norm one way and has no per-layer embeddings and no indexer, so nothing here runs; the guards answer
// false and the calls refuse loudly rather than reading memory they were not handed.

bool fused_gr_supported(int64_t, int64_t, int64_t) { return false; }
void fused_gr_read(const FusedGrArgs&, void*) { unsupported("fused_gr_read"); }
void fused_gr_read_multi(const FusedGrArgs*, int, float*, void*, unsigned long long*, int) {
    unsupported("fused_gr_read_multi");
}
void fused_gr_check() {}
int fused_gr_variant() { return 0; }

void native_ple_postops(const float*, const float*, const float*, const float*, const PleWeights&,
                        const NativePlePostopsBuffers&, void*) {
    unsupported("native_ple_postops");
}
void native_ple_postops_batch(const float*, float*, const float*, float*, const PleWeights&, float*, float*, int,
                              void*) {
    unsupported("native_ple_postops_batch");
}
void native_ple_window(const PleWindowArgs&, const PleWeights&, void*) { unsupported("native_ple_window"); }

void native_qsa_indexer_append(const float*, const int32_t*, int32_t, const float*, float, const QsaIndexerBuffers&,
                               const QsaShapes&, int64_t, const RopeScaling&, void*) {
    unsupported("native_qsa_indexer_append");
}
void native_qsa_indexer_append_batch(const float*, int64_t, int64_t, int32_t, const float*, float,
                                     const QsaIndexerBuffers&, const QsaShapes&, int64_t, const RopeScaling&, void*) {
    unsupported("native_qsa_indexer_append_batch");
}
void native_qsa_indexer_commit_layers(const QsaCommitLayers&, const QsaShapes&, const RopeScaling&, void*) {
    unsupported("native_qsa_indexer_commit_layers");
}
void native_qsa_indexer_commit_seg(const QsaSegCommit&, const QsaShapes&, const RopeScaling&, void*) {
    unsupported("native_qsa_indexer_commit_seg");
}

uint64_t qsa_decode_attn_scratch_floats(int64_t, const QsaShapes&) { return 0; }
void qsa_decode_attn_step(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t, const QsaShapes&,
                          float*, float*, void*) {
    unsupported("qsa_decode_attn_step");
}
void qsa_decode_attn_batch(const float*, const QsaAttnPools&, const int32_t*, const int32_t*, int64_t,
                           const QsaShapes&, float*, float*, int64_t, void*) {
    unsupported("qsa_decode_attn_batch");
}

}  // namespace basalt::models::museglimmer::kernels

namespace basalt::models::museglimmer::prefill::fused {

bool built() { return false; }
bool available() { return false; }
bool enabled() { return false; }
bool requested() { return false; }
size_t act_bytes(int64_t, int64_t) { return 0; }
size_t group_bytes(int64_t, int) { return 0; }
void quantize_act(const float*, int64_t, int64_t, void*, void*) { unsupported("fused::quantize_act"); }
void group(const int32_t*, int64_t, int, int, void*, int32_t*, int32_t*, void*) { unsupported("fused::group"); }
void experts(const Batch&, int, int64_t, const void*, const void*, const int32_t*, void*, float*, void*) {
    unsupported("fused::experts");
}
bool native_supported(int, int, int) { return false; }
void quantize_act_native(const float*, int64_t, int64_t, void*, void*) { unsupported("fused::quantize_act_native"); }
void experts_native(const Batch&, const NativeGeom&, int, int64_t, const void*, const void*, const int32_t*,
                    void*, float*, void*) {
    unsupported("fused::experts_native");
}
void native_v2_override(int) {}
bool native_v2_ready() { return false; }

}  // namespace basalt::models::museglimmer::prefill::fused
