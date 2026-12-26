# src/models/museglimmer/museglimmer.cmake - the Muse Glimmer model: its kernels, its library and its tests.
set(_museglimmer_kernel_sources
  src/models/museglimmer/kernels/glue.cu
  src/models/museglimmer/kernels/attn.cu)
set_source_files_properties(${_museglimmer_kernel_sources} PROPERTIES LANGUAGE HIP)
add_library(museglimmer_kernels STATIC ${_museglimmer_kernel_sources})
target_include_directories(museglimmer_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(museglimmer_kernels PUBLIC ${_gpu_runtime_target})

add_library(model_museglimmer STATIC
  src/models/museglimmer/adapter.cpp
  src/models/museglimmer/pack.cpp
  src/models/museglimmer/model.cpp
  src/models/museglimmer/session.cpp)
target_include_directories(model_museglimmer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${_gpu_include_directories} ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer)
target_link_libraries(model_museglimmer PUBLIC
  model tokenizer engine_session museglimmer_kernels kernels kernels_cpu mmq core artifact ${_gpu_runtime_target})

if(BUILD_TESTING)
  # the pack's geometry and tensor table read from the metadata (CPU)
  add_executable(museglimmer_meta_test tests/models/museglimmer/meta_test.cpp)
  target_include_directories(museglimmer_meta_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(museglimmer_meta_test PRIVATE model_museglimmer ${_gpu_runtime_target})
  basalt_cpu_test(NAME museglimmer_meta COMMAND museglimmer_meta_test)
  # the attention and glue kernels against a CPU reference (GPU)
  add_executable(museglimmer_kernels_parity tests/models/museglimmer/kernels_parity.cpp)
  target_include_directories(museglimmer_kernels_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${_gpu_include_directories})
  target_link_libraries(museglimmer_kernels_parity PRIVATE museglimmer_kernels kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME museglimmer_kernels COMMAND museglimmer_kernels_parity)
  set_tests_properties(museglimmer_kernels PROPERTIES SKIP_RETURN_CODE 77)
endif()
