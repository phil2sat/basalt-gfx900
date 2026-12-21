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
  model_qwen4exp_kernels model_qwen4exp_prefill mistral5_kernels ${_gpu_runtime_target})

set(_mistral5_kernel_sources src/models/mistral5/kernels/ops.cu src/models/mistral5/kernels/prefill_ops.cu)
if(BASALT_BACKEND STREQUAL "HIP")
  set_source_files_properties(${_mistral5_kernel_sources} PROPERTIES LANGUAGE HIP)
endif()
add_library(mistral5_kernels STATIC ${_mistral5_kernel_sources})
target_include_directories(mistral5_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mistral5_kernels PUBLIC kernels ${_gpu_runtime_target})

# the reference's own oracle: token ids in, logits out (parity against llama.cpp's logits-all)
add_executable(mistral5_ref src/models/mistral5/cpu/ref_tool.cpp)
target_link_libraries(mistral5_ref PRIVATE model_mistral5 ggml_quants)
