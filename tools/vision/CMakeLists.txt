# tools/vision - basalt-vision, the image encoder for the multimodal path, on Basalt's own kernels (no ggml or
# llama.cpp).  Built with the root project, or on its own:
#
#   cmake -S tools/vision -B build-vision -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-vision --target basalt-vision
cmake_minimum_required(VERSION 3.24)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(BASALT_BACKEND "HIP" CACHE STRING "Only supported GPU backend")
  set(BASALT_HIP_ARCH "gfx900" CACHE STRING "Only supported GPU architecture")
  if(NOT BASALT_BACKEND STREQUAL "HIP" OR NOT BASALT_HIP_ARCH STREQUAL "gfx900")
    message(FATAL_ERROR "basalt-vision supports only HIP/ROCm on AMD gfx900")
  endif()

  if(DEFINED ENV{ROCM_PATH} AND NOT "$ENV{ROCM_PATH}" STREQUAL "")
    set(_vision_rocm_default "$ENV{ROCM_PATH}")
  elseif(DEFINED ENV{THEROCK_ROOT} AND NOT "$ENV{THEROCK_ROOT}" STREQUAL "")
    set(_vision_rocm_default "$ENV{THEROCK_ROOT}/.venv/lib/python3.12/site-packages/_rocm_sdk_devel")
  else()
    set(_vision_rocm_default "$ENV{HOME}/therock/.venv/lib/python3.12/site-packages/_rocm_sdk_devel")
  endif()
  set(BASALT_ROCM_PATH "${_vision_rocm_default}" CACHE PATH "ROCm 10.2 TheRock SDK root")
  set(BASALT_AMDCLANGXX "${BASALT_ROCM_PATH}/bin/amdclang++")
  if(NOT EXISTS "${BASALT_AMDCLANGXX}" OR NOT EXISTS "${BASALT_ROCM_PATH}/include/hip/hip_runtime.h")
    message(FATAL_ERROR "ROCm 10.2 TheRock SDK was not found at '${BASALT_ROCM_PATH}'. Source ~/therock/activate first.")
  endif()
  set(CMAKE_HIP_COMPILER "${BASALT_AMDCLANGXX}" CACHE FILEPATH "TheRock HIP compiler")
  list(PREPEND CMAKE_PREFIX_PATH "${BASALT_ROCM_PATH}")

  project(basalt_vision LANGUAGES CXX HIP)
  set(CMAKE_CXX_STANDARD 20)
  set(CMAKE_HIP_STANDARD 20)
  set(CMAKE_HIP_ARCHITECTURES "gfx900")
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  set(CMAKE_HIP_EXTENSIONS OFF)
  if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "" FORCE)
  endif()
  option(BUILD_TESTING "Build the parity programs" OFF)

  set(BASALT_HIP_DEVICE_LIB_PATH "${BASALT_ROCM_PATH}/lib/llvm/amdgcn/bitcode" CACHE PATH
      "TheRock AMDGPU device-library directory")
  if(NOT EXISTS "${BASALT_HIP_DEVICE_LIB_PATH}/ocml.bc")
    message(FATAL_ERROR "TheRock OCML library was not found under '${BASALT_HIP_DEVICE_LIB_PATH}'.")
  endif()
  set(ENV{ROCM_PATH} "${BASALT_ROCM_PATH}")
  set(ENV{HIP_DEVICE_LIB_PATH} "${BASALT_HIP_DEVICE_LIB_PATH}")
  set(CMAKE_HIP_COMPILER_LAUNCHER
      "${CMAKE_COMMAND};-E;env;ROCM_PATH=${BASALT_ROCM_PATH};HIP_DEVICE_LIB_PATH=${BASALT_HIP_DEVICE_LIB_PATH}")
  string(APPEND CMAKE_HIP_FLAGS
      " --rocm-path=\"${BASALT_ROCM_PATH}\" --hip-device-lib-path=\"${BASALT_HIP_DEVICE_LIB_PATH}\"")
  find_package(hip REQUIRED PATHS "${BASALT_ROCM_PATH}" "${BASALT_ROCM_PATH}/hip" NO_DEFAULT_PATH)

  add_library(basalt_hip_runtime INTERFACE)
  target_include_directories(basalt_hip_runtime BEFORE INTERFACE
    "${BASALT_ROCM_PATH}/include")
  target_compile_definitions(basalt_hip_runtime INTERFACE BASALT_HIP=1 __HIP_PLATFORM_AMD__=1
    BASALT_HIP_GFX900=1 HIP_ENABLE_WARP_SYNC_BUILTINS=1)
  target_link_libraries(basalt_hip_runtime INTERFACE hip::host)
  target_link_options(basalt_hip_runtime INTERFACE "-Wl,-rpath,${BASALT_ROCM_PATH}/lib")
  set(_gpu_runtime_target basalt_hip_runtime)
  set(_gpu_include_directories "${BASALT_ROCM_PATH}/include")

  include("${CMAKE_CURRENT_LIST_DIR}/../../cmake/platform.cmake")
  find_package(Threads REQUIRED)
endif()
if(NOT BASALT_BACKEND STREQUAL "HIP")
  message(FATAL_ERROR "The vision target in this branch requires native ROCm/HIP.")
endif()

set(VISION_ROOT ${CMAKE_CURRENT_LIST_DIR}/../..)

# host side: preprocessing, FFmpeg loaded at run time, projector file, CPU encoder
add_library(vision_core STATIC
  ${VISION_ROOT}/src/vision/preprocess.cpp
  ${VISION_ROOT}/src/vision/ffmpeg_api.cpp
  ${VISION_ROOT}/src/vision/video.cpp
  ${VISION_ROOT}/src/vision/mrope_positions.cpp
  ${VISION_ROOT}/src/vision/mmproj.cpp
  ${VISION_ROOT}/src/vision/encoder_cpu.cpp
  ${VISION_ROOT}/src/vision/gemm_cpu.cpp
  ${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp)
target_include_directories(vision_core PUBLIC ${VISION_ROOT}/include PRIVATE ${VISION_ROOT}/src/vision)
if(BASALT_ARM64)
  # the NEON matrix product in place of the AVX2 and AVX-512 BF16 ones
  basalt_drop_sources(vision_core "gemm_cpu(_avx512)?\.cpp$")
  target_sources(vision_core PRIVATE ${VISION_ROOT}/src/vision/gemm_cpu_neon.cpp)
endif()
if(MSVC)
  # /arch: selects the baseline; the intrinsics used below are available to a function that uses them either way.
  set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  # the AVX-512 BF16 file is only called after a run-time CPU check
  set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
  set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  # the AVX-512 BF16 file is only called after a run-time CPU check
  set_source_files_properties(${VISION_ROOT}/src/vision/gemm_cpu_avx512.cpp
                              PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx512bf16;-mfma")
endif()
target_link_libraries(vision_core PUBLIC model_file platform Threads::Threads)

# Device side. The GFX900 build uses native HIP APIs and the HIP language.
set(_vision_hip_sources
  ${VISION_ROOT}/src/vision/encoder_hip.cu
  ${VISION_ROOT}/src/vision/vision_kernels.cu)
set_source_files_properties(${_vision_hip_sources} PROPERTIES LANGUAGE HIP)
add_library(vision_hip STATIC ${_vision_hip_sources})
target_include_directories(vision_hip PUBLIC ${VISION_ROOT}/include ${VISION_ROOT}/src/vision ${_gpu_include_directories})
target_link_libraries(vision_hip PUBLIC vision_core ${_gpu_runtime_target})
if(BASALT_HIP_ARCH STREQUAL "gfx900")
  target_compile_definitions(vision_hip PRIVATE BASALT_HIP_GFX900=1)
endif()

add_executable(basalt-vision vision.cpp)
target_compile_definitions(basalt-vision PRIVATE BASALT_VISION_HIP)
target_link_libraries(basalt-vision PRIVATE vision_hip)
basalt_ship_to_bin(basalt-vision)

if(BUILD_TESTING)
  add_executable(vision_cpu_parity ${VISION_ROOT}/tests/vision/cpu_parity.cpp)
  target_link_libraries(vision_cpu_parity PRIVATE vision_core)
  if(BASALT_BACKEND STREQUAL "HIP")
    set_source_files_properties(${VISION_ROOT}/tests/vision/hip_parity.cu PROPERTIES LANGUAGE HIP)
  endif()
  add_executable(vision_hip_parity ${VISION_ROOT}/tests/vision/hip_parity.cu)
  target_link_libraries(vision_hip_parity PRIVATE vision_hip)
  # the parity program is outside src/vision now and needs the private kernel header
  target_include_directories(vision_hip_parity PRIVATE ${VISION_ROOT}/src/vision)
  # Hy4-flash's tower on random weights (the position table against torch, CUDA against the CPU encoder)
  add_executable(hy4_encoder_parity ${VISION_ROOT}/tests/vision/hy4_encoder_parity.cpp)
  target_link_libraries(hy4_encoder_parity PRIVATE vision_hip)
  target_include_directories(hy4_encoder_parity PRIVATE ${VISION_ROOT}/src/vision)
  # the class-token tower on random weights (patch rows, the position table, the rotation, CUDA against the CPU encoder)
  add_executable(cls_encoder_parity ${VISION_ROOT}/tests/vision/cls_encoder_parity.cpp)
  target_link_libraries(cls_encoder_parity PRIVATE vision_hip)
  target_include_directories(cls_encoder_parity PRIVATE ${VISION_ROOT}/src/vision)
endif()
