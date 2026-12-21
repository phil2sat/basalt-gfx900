# Qwen4Exp GFX900 Baseline

## Scope

This document records the current Qwen4Exp implementation used as the GFX900 migration baseline.

- Target architecture: AMD GFX900 (Vega 10, wave64).
- GPU programming model: ROCm/HIP.
- Active model: Qwen4Exp.
- Mistral5 is out of scope until the shared HIP foundation is stable.
- The private TheRock SDK path in the top-level CMake configuration remains intentional.

## Current build configuration

The HIP build is selected by default and the architecture is restricted to `gfx900`.

The current build is not yet a native-HIP-only source tree:

- `basalt_hip_runtime` still adds `include/basalt/hip_shim` to the public include path.
- The top-level CMake configuration still adds the shim directory globally.
- `CMAKE_HIP_FLAGS` still force-includes `include/basalt/hip_shim/cuda_runtime.h`.
- Qwen4Exp `.cu` sources are compiled as HIP language sources.
- The Qwen4Exp HIP source list excludes NVIDIA peer/TMA/tensor-core implementations and uses explicit HIP fallback sources where configured.

Consequently, a source file that compiles in the current HIP configuration is not evidence that it is independent of the compatibility layer.

## Shared kernel migration status

The following shared operations have native HIP runtime usage in their implementation:

- `src/kernels/cuda/elementwise.cu`
- `src/kernels/cuda/dequant_bf16.cu`

The elementwise public API exposes `hipStream_t`. The dequantization implementation uses HIP runtime types and launch-error handling, but its public header still exposes `void* stream`. That API mismatch remains an item for a coordinated interface migration; changing the header alone would risk breaking existing callers.

The GFX900 dot-product helpers are in `include/basalt/kernels/dp4a.hpp`. They contain an explicit GFX900 compile guard and native AMDGPU assembly. A parity test exists in `tests/kernels/hip_gfx900_compat.cu`, but it has not been executed on GFX900 in this environment.

## Compatibility layer

The current shim is not a thin runtime-name alias. It also contains device-level compatibility behavior, including:

- CUDA runtime and graph API forwarding.
- CUDA half and other numeric type compatibility.
- Logical wave32 behavior on a physical wave64 architecture.
- Shuffle, synchronization, byte permutation, and integer dot-product compatibility paths.
- CUDA-style vector and helper definitions used by migrated and unmigrated sources.

These responsibilities must be separated before the global forced include can be removed. Runtime API migration and device-intrinsic migration should be tracked independently.

## Numerical and behavioral invariants

The migration must preserve all existing Qwen4Exp behavior unless a separately reviewed change explicitly authorizes otherwise:

1. Quantized block layouts, field offsets, packing order, and row strides.
2. Dequantization formulas, conversion rounding, NaN handling, and output bit patterns.
3. Kernel launch geometry, grid/block dimensions, and per-thread work assignment.
4. Reduction order, synchronization scope, and cross-lane communication semantics.
5. Accumulation precision, fused-operation behavior, and fast-math settings.
6. Stream ordering, graph capture behavior, and asynchronous error handling.
7. Existing fallback selection and unsupported-operation behavior.

In particular, physical GFX900 wave64 execution must not be substituted for a logical wave32 algorithm without proving equivalent lane mapping and synchronization semantics.

## Required validation

Before removing the global shim:

- Inventory every Qwen4Exp translation unit that relies on shim-provided runtime names, types, macros, or device intrinsics.
- Classify each dependency as runtime API, data type, launch syntax, synchronization, lane operation, or architecture-specific instruction.
- Port and compile each dependency group against the native HIP headers.
- Keep the existing Qwen4Exp arithmetic and launch geometry unchanged.
- Run the existing CPU tests and GFX900 GPU parity tests on the target machine.
- Compare representative Qwen4Exp outputs against the current baseline before and after each migration group.

## Known validation limitation

No GFX900 device build or GPU test has been run as part of this repository update. The native DP4A and existing parity-test changes are source-level changes only until verified with the private TheRock SDK on actual GFX900 hardware.
