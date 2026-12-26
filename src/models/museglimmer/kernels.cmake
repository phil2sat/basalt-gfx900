# GFX900-native Muse Glimmer attention primitives; this target does not register or enable the model adapter.
set(_museglimmer_kernel_sources
  src/models/museglimmer/kernels/attention.cu)
set_source_files_properties(${_museglimmer_kernel_sources} PROPERTIES LANGUAGE HIP)
add_library(museglimmer_kernels STATIC ${_museglimmer_kernel_sources})
target_include_directories(museglimmer_kernels PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(museglimmer_kernels PUBLIC ${_gpu_runtime_target})

if(BUILD_TESTING)
  add_executable(museglimmer_attention_parity tests/models/museglimmer/attention_parity.cpp)
  target_include_directories(museglimmer_attention_parity PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(museglimmer_attention_parity PRIVATE museglimmer_kernels ${_gpu_runtime_target})
  basalt_gpu_test(NAME museglimmer_attention_parity COMMAND museglimmer_attention_parity)
  set_tests_properties(museglimmer_attention_parity PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 120)
  add_executable(museglimmer_meta_test tests/models/museglimmer/meta_test.cpp)
  target_include_directories(museglimmer_meta_test PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(museglimmer_meta_test PRIVATE warnings)
  basalt_cpu_test(NAME museglimmer_meta COMMAND museglimmer_meta_test)
endif()
