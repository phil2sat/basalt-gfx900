# src/models/mistral5/mistral5.cmake - the Mistral 5 model: its library and its tests.
add_library(model_mistral5 STATIC
  src/models/mistral5/adapter.cpp
  src/models/mistral5/pretok_mistral5.cpp
  src/models/mistral5/model.cpp
  src/models/mistral5/pack.cpp
  src/models/mistral5/tensor.cpp)
target_include_directories(model_mistral5 PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src
  PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/program/tokenizer ${_gpu_include_directories})
target_link_libraries(model_mistral5 PUBLIC model tokenizer engine_session grammar tiers kernels kernels_cpu mmq core
  ${_gpu_runtime_target})
