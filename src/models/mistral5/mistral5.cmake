# src/models/mistral5/mistral5.cmake - the Mistral 5 model: its library and its tests.
add_library(model_mistral5 STATIC
  src/models/mistral5/adapter.cpp
  src/models/mistral5/pretok_mistral5.cpp
  src/models/mistral5/model.cpp
  src/models/mistral5/pack.cpp
  src/models/mistral5/tensor.cpp
  src/models/mistral5/cpu/mat.cpp
  src/models/mistral5/cpu/reference.cpp
  src/models/mistral5/engine.cpp
  src/models/mistral5/prefill.cpp)
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer ${_gpu_include_directories})
target_link_libraries(model_mistral5 PUBLIC model tokenizer engine_session grammar tiers kernels kernels_cpu mmq core
  model_qwen4exp_kernels mistral5_kernels mistral5_gemm ${_gpu_runtime_target})

set(_mistral5_kernel_sources src/models/mistral5/kernels/ops.cu src/models/mistral5/kernels/prefill_ops.cu)
if(BASALT_BACKEND STREQUAL "HIP")
  set_source_files_properties(${_mistral5_kernel_sources} PROPERTIES LANGUAGE HIP)
endif()
add_library(mistral5_kernels STATIC ${_mistral5_kernel_sources})
target_include_directories(mistral5_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mistral5_kernels PUBLIC kernels ${_gpu_runtime_target})

# the batched prompt GEMM (qwen4exp's prefill gemm: GGUF blocks dequantized to f16 + rocBLAS/cuBLAS)
if(BASALT_BACKEND STREQUAL "HIP")
  set(_m5_gemm_src src/models/mistral5/prefill/gemm_hip.cu)
  set_source_files_properties(${_m5_gemm_src} PROPERTIES LANGUAGE HIP)
else()
  set(_m5_gemm_src src/models/mistral5/prefill/gemm.cu)
endif()
add_library(mistral5_gemm STATIC ${_m5_gemm_src})
target_include_directories(mistral5_gemm PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
target_link_libraries(mistral5_gemm PUBLIC kernels ggml_quants model_qwen4exp_kernels ${_gpu_blas_target} ${_gpu_runtime_target})

# the reference's own oracle: token ids in, logits out (parity against llama.cpp's logits-all)
add_executable(mistral5_ref src/models/mistral5/cpu/ref_tool.cpp)
target_link_libraries(mistral5_ref PRIVATE model_mistral5 ggml_quants)
# The prompt path: batched prompt processing.
if(BASALT_BACKEND STREQUAL "HIP")
  set(_mistral5_gemm_source src/models/mistral5/prefill/gemm_hip.cu)
  set_source_files_properties(${_mistral5_gemm_source} PROPERTIES LANGUAGE HIP)
else()
  set(_mistral5_gemm_source src/models/mistral5/prefill/gemm.cu)
endif()
add_library(model_mistral5_prefill STATIC ${_mistral5_gemm_source} src/models/mistral5/prefill/kernels.cu
  src/models/mistral5/prefill/lifecycle.cpp
  src/models/mistral5/prefill/layout.cpp
  src/models/mistral5/prefill/projection.cpp
  src/models/mistral5/prefill/draft_kv.cpp
  src/models/mistral5/prefill/peer.cpp
  src/models/mistral5/prefill/pipeline.cpp
  src/models/mistral5/prefill/statistics.cpp
  src/models/mistral5/prefill/run.cpp
  src/models/mistral5/prefill/inputs.cpp
  src/models/mistral5/prefill/ple.cpp
  src/models/mistral5/prefill/stream.cpp
  src/models/mistral5/prefill/ahead.cpp
  src/models/mistral5/prefill/layer.cpp
  src/models/mistral5/prefill/gdn.cpp
  src/models/mistral5/prefill/qsa.cpp
  src/models/mistral5/prefill/shared_expert.cpp
  src/models/mistral5/prefill/routing.cpp
  src/models/mistral5/prefill/cpu_experts.cpp
  src/models/mistral5/prefill/experts.cpp
  src/models/mistral5/prefill/expert_fused.cpp
  src/models/mistral5/prefill/expert_mmq.cpp
  src/models/mistral5/prefill/expert_fp4.cpp
  src/models/mistral5/prefill/expert_fp16.cpp
  src/models/mistral5/prefill/peer_experts.cpp
  src/models/mistral5/prefill/expert_stream.cpp
  src/models/mistral5/prefill/combine.cpp
  src/models/mistral5/prefill/handoff.cpp)
target_include_directories(model_mistral5_prefill PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
if(BASALT_BACKEND STREQUAL "HIP")
  target_link_libraries(model_mistral5_prefill PUBLIC model_mistral5_engine ${_gpu_blas_target} ${_gpu_runtime_target})
else()
  target_link_libraries(model_mistral5_prefill PUBLIC model_mistral5_engine ${_gpu_blas_target} CUDA::cublasLt ${_gpu_runtime_target})
endif()
