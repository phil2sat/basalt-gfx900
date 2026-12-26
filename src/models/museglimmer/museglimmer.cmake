if(NOT BASALT_BACKEND STREQUAL "HIP")
  message(FATAL_ERROR "Qwen4Exp in this repository requires the GFX900 HIP backend")
endif()

# QFN (Qwen4-35B-A3B) targets. Per-file flags (--use_fast_math) are set in CMakeLists.txt by source path.

# The Qwen4Exp HIP kernels: GDN, gated residual, QSA, heads, router, shared expert, verify, KV, and control vectors.
# Qwen4Exp kernels for the GFX900 HIP target. AMD-only variants are not part of this source list.
set(_museglimmer_kernel_sources
  src/models/museglimmer/kernels/ngram.cpp
  src/models/museglimmer/kernels/dec_moe.cu
  src/models/museglimmer/kernels/s_gemv.cu
  src/models/museglimmer/kernels/router_top10.cu
  src/models/museglimmer/kernels/rope.cu
  src/models/museglimmer/kernels/s2_gemv_q8.cu
  src/models/museglimmer/kernels/s2_expert_grouped.cu
  src/models/museglimmer/kernels/shared_expert.cu
  src/models/museglimmer/kernels/gr.cu
  src/models/museglimmer/kernels/gdn.cu
  src/models/museglimmer/kernels/qsa.cu
  src/models/museglimmer/kernels/native_gr_norm.cu
  src/models/museglimmer/kernels/native_moe.cu
  src/models/museglimmer/kernels/native_gdn.cu
  src/models/museglimmer/kernels/native_gr_postops.cu
  src/models/museglimmer/kernels/native_router.cu
  src/models/museglimmer/kernels/native_gdn_preprocess.cu
  src/models/museglimmer/kernels/native_qsa.cu
  src/models/museglimmer/kernels/native_rope.cu
  src/models/museglimmer/kernels/native_ple_postops.cu
  src/models/museglimmer/kernels/native_qsa_indexer.cu
  src/models/museglimmer/kernels/ple.cu
  src/models/museglimmer/kernels/kv_q8.cu
  src/models/museglimmer/kernels/kv_stream.cu
  src/models/museglimmer/kernels/kv_q4.cu
  src/models/museglimmer/kernels/fused_gr.cu
  src/models/museglimmer/kernels/cvec.cu
  src/models/museglimmer/kernels/qsa_decode_attn.cu
  src/models/museglimmer/kernels/q5k_head.cu
  src/models/museglimmer/kernels/q80_proxy.cu
  src/models/museglimmer/kernels/q80_vhead.cu
  src/models/museglimmer/kernels/fused_gdn.cu
  src/models/museglimmer/kernels/qsa_select.cu
  src/models/museglimmer/kernels/verify_kernels.cu
  src/models/museglimmer/kernels/hc8_gr.cu
)
set(_museglimmer_hip_device_sources ${_museglimmer_kernel_sources})
list(REMOVE_ITEM _museglimmer_hip_device_sources src/models/museglimmer/kernels/ngram.cpp)
set_source_files_properties(${_museglimmer_hip_device_sources} PROPERTIES LANGUAGE HIP)
list(APPEND _museglimmer_kernel_sources
  src/models/museglimmer/kernels/museglimmer_hip_fallbacks.cpp
  src/models/museglimmer/kernels/gdn_hip_fallbacks.cu
)
set_source_files_properties(
  src/models/museglimmer/kernels/gdn_hip_fallbacks.cu
  PROPERTIES LANGUAGE HIP
)
add_library(model_museglimmer_kernels STATIC ${_museglimmer_kernel_sources})
target_link_libraries(model_museglimmer_kernels PUBLIC kernels)

# The composed layer: layer and session, the verify windows, the MTP drafter, the conversation state.
add_library(model_museglimmer_engine STATIC src/models/museglimmer/decode/layer.cpp src/models/museglimmer/decode/expert_dispatch.cpp
  src/models/museglimmer/decode/session.cpp
  src/models/museglimmer/decode/kv_arena.cpp
  src/models/museglimmer/decode/layout.cpp
  src/models/museglimmer/decode/native_head.cpp
  src/models/museglimmer/decode/native_dense.cpp
  src/models/museglimmer/decode/verify/batch_capture.cpp
  src/models/museglimmer/decode/verify/batch_execution.cpp
  src/models/museglimmer/decode/verify/batch_sessions.cpp
  src/models/museglimmer/decode/verify/capture.cpp
  src/models/museglimmer/decode/verify/commit.cpp
  src/models/museglimmer/decode/verify/cpu_warm.cpp
  src/models/museglimmer/decode/verify/diagnostics.cpp
  src/models/museglimmer/decode/verify/execution.cpp
  src/models/museglimmer/decode/verify/expert_execution.cpp
  src/models/museglimmer/decode/verify/expert_plan.cpp
  src/models/museglimmer/decode/verify/expert_resources.cpp
  src/models/museglimmer/decode/verify/gdn_split.cpp
  src/models/museglimmer/decode/verify/hc8.cpp
  src/models/museglimmer/decode/verify/head_split.cpp
  src/models/museglimmer/decode/verify/lifecycle.cpp
  src/models/museglimmer/decode/verify/pipeline.cpp
  src/models/museglimmer/decode/verify/profile.cpp
  src/models/museglimmer/decode/verify/projection.cpp
  src/models/museglimmer/decode/verify/record.cpp
  src/models/museglimmer/decode/verify/record_gdn.cpp
  src/models/museglimmer/decode/verify/record_head.cpp
  src/models/museglimmer/decode/verify/record_inputs.cpp
  src/models/museglimmer/decode/verify/record_layer.cpp
  src/models/museglimmer/decode/verify/record_moe.cpp
  src/models/museglimmer/decode/verify/record_qsa.cpp
  src/models/museglimmer/decode/verify/sampling.cpp
  src/models/museglimmer/decode/mtp/helpers.cpp
  src/models/museglimmer/decode/mtp/lifecycle.cpp
  src/models/museglimmer/decode/mtp/tensors.cpp
  src/models/museglimmer/decode/mtp/load.cpp
  src/models/museglimmer/decode/mtp/head.cpp
  src/models/museglimmer/decode/mtp/forward.cpp
  src/models/museglimmer/decode/mtp/graphs.cpp
  src/models/museglimmer/decode/mtp/branches.cpp
  src/models/museglimmer/decode/mtp/conditional.cpp
  src/models/museglimmer/decode/mtp/prefill.cpp
  src/models/museglimmer/decode/mtp/context.cpp
  src/models/museglimmer/decode/mtp/draft.cpp
  src/models/museglimmer/decode/mtp/stores.cpp
  src/models/museglimmer/decode/mtp/batching.cpp
  src/models/museglimmer/conversation/conversation_snapshot.cpp
  src/models/museglimmer/conversation/conversation_state.cpp)
target_include_directories(model_museglimmer_engine PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(model_museglimmer_engine PUBLIC core model tiers model_museglimmer_kernels kernels_cpu ${_gpu_runtime_target})

# The prompt path: batched prompt processing.
set(_museglimmer_prefill_device_sources
  src/models/museglimmer/prefill/gemm_hip.cu
  src/models/museglimmer/prefill/kernels.cu)
set_source_files_properties(${_museglimmer_prefill_device_sources} PROPERTIES LANGUAGE HIP)
add_library(model_museglimmer_prefill STATIC ${_museglimmer_prefill_device_sources}
  src/models/museglimmer/prefill/lifecycle.cpp
  src/models/museglimmer/prefill/layout.cpp
  src/models/museglimmer/prefill/projection.cpp
  src/models/museglimmer/prefill/draft_kv.cpp
  src/models/museglimmer/prefill/peer.cpp
  src/models/museglimmer/prefill/pipeline.cpp
  src/models/museglimmer/prefill/statistics.cpp
  src/models/museglimmer/prefill/run.cpp
  src/models/museglimmer/prefill/inputs.cpp
  src/models/museglimmer/prefill/ple.cpp
  src/models/museglimmer/prefill/stream.cpp
  src/models/museglimmer/prefill/ahead.cpp
  src/models/museglimmer/prefill/layer.cpp
  src/models/museglimmer/prefill/gdn.cpp
  src/models/museglimmer/prefill/qsa.cpp
  src/models/museglimmer/prefill/shared_expert.cpp
  src/models/museglimmer/prefill/routing.cpp
  src/models/museglimmer/prefill/cpu_experts.cpp
  src/models/museglimmer/prefill/experts.cpp
  src/models/museglimmer/prefill/expert_fused.cpp
  src/models/museglimmer/prefill/expert_mmq.cpp
  src/models/museglimmer/prefill/expert_fp4.cpp
  src/models/museglimmer/prefill/expert_fp16.cpp
  src/models/museglimmer/prefill/peer_experts.cpp
  src/models/museglimmer/prefill/expert_stream.cpp
  src/models/museglimmer/prefill/combine.cpp
  src/models/museglimmer/prefill/handoff.cpp)
target_include_directories(model_museglimmer_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(model_museglimmer_prefill PUBLIC model_museglimmer_engine ${_gpu_blas_target} ${_gpu_runtime_target})
