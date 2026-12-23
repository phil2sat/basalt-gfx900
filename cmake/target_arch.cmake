# cmake/target_arch.cmake - the only supported accelerator target is AMD GFX900.
if(NOT BASALT_BACKEND STREQUAL "HIP")
  message(FATAL_ERROR "Basalt supports only the ROCm/HIP backend.")
endif()
if(NOT BASALT_HIP_ARCH STREQUAL "gfx900")
  message(FATAL_ERROR "Basalt supports only BASALT_HIP_ARCH=gfx900.")
endif()

set(BASALT_ARM64 OFF)
set(CMAKE_HIP_ARCHITECTURES "gfx900")
add_compile_definitions(BASALT_HIP=1 BASALT_HIP_GFX900=1 __HIP_PLATFORM_AMD__=1)
message(STATUS "basalt: AMD GFX900 only; ROCm/HIP backend; host CPU x86-64")
