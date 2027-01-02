# Mistral 5 Nano: preserve the original GGUF tensor contract and the IQ2 expert path.

set(_mistral5_kernel_sources
  src/models/mistral5/kernels/ops.cu
  src/models/mistral5/kernels/prefill_ops.cu
  src/models/mistral5/kernels/vision.cu)
set_source_files_properties(${_mistral5_kernel_sources} PROPERTIES LANGUAGE HIP)
add_library(mistral5_kernels STATIC ${_mistral5_kernel_sources})
target_include_directories(mistral5_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(mistral5_kernels PUBLIC kernels ${_gpu_runtime_target})

add_library(model_mistral5 STATIC
  src/models/mistral5/adapter.cpp
  src/models/mistral5/model.cpp
  src/models/mistral5/pack.cpp
  src/models/mistral5/tensor.cpp
  src/models/mistral5/cpu/mat.cpp
  src/models/mistral5/engine.cpp
  src/models/mistral5/prefill.cpp
  src/models/mistral5/vision.cpp)
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer ${_gpu_include_directories})
target_link_libraries(model_mistral5 PUBLIC
  model tokenizer engine_session grammar tiers kernels kernels_cpu mmq core expert_tier
  model_qwen4exp_kernels model_qwen4exp_prefill mistral5_kernels
  ${_gpu_blas_target} ${_gpu_runtime_target})

option(MISTRAL5_TOKEN_TIME "Mistral5: log every decoded token's mixer/MoE/dense/head time (syncs the GPU)" OFF)
if(MISTRAL5_TOKEN_TIME)
  target_compile_definitions(model_mistral5 PRIVATE BASALT_MISTRAL5_TOKEN_TIME)
endif()

if(BUILD_TESTING)
  add_executable(mistral5_fp8_e4m3_test tests/models/mistral5/fp8_e4m3_test.cpp)
  target_include_directories(mistral5_fp8_e4m3_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_fp8_e4m3_test PRIVATE warnings)
  basalt_cpu_test(NAME mistral5_fp8_e4m3_test COMMAND mistral5_fp8_e4m3_test)
  add_executable(mistral5_vision_math_test tests/models/mistral5/vision_math_test.cpp)
  target_include_directories(mistral5_vision_math_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(mistral5_vision_math_test PRIVATE warnings)
  basalt_cpu_test(NAME mistral5_vision_math_test COMMAND mistral5_vision_math_test)
endif()
