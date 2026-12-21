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

The GFX900 path now uses the native HIP wavefront width of 64. The former logical Wave32 emulation has been removed:

- No GFX900-specific `warpSize = 32` override remains.
- `HIP_DISABLE_WARP_SYNC_BUILTINS` is no longer defined by the project.
- The shim no longer implements Wave32 ballot, shuffle, match, or synchronization emulation.
- Native HIP shuffle and ballot operations use the physical Wave64.
- Data formats that define 32-element quantization blocks still keep those layouts. Their kernels use explicitly bounded 32-lane sub-wave operations only where that is part of the data-format contract.

The shim remains for CUDA runtime and graph API forwarding, CUDA numeric-type aliases, and CUDA-style vector/helper definitions. Those runtime and type dependencies must still be separated before the global forced include can be removed.

## Numerical and behavioral invariants

The migration must preserve all existing Qwen4Exp behavior unless a separately reviewed change explicitly authorizes otherwise:

1. Quantized block layouts, field offsets, packing order, and row strides.
2. Dequantization formulas, conversion rounding, NaN handling, and output bit patterns.
3. Quantized data layouts and logical work coverage. Native Wave64 conversion may change grid/block dimensions and per-thread lane ownership where required by the physical architecture.
4. Numerical reduction contracts, synchronization scope, and cross-lane communication semantics. Any reduction-tree change requires the existing parity tolerances and target-hardware validation.
5. Accumulation precision, fused-operation behavior, and fast-math settings.
6. Stream ordering, graph capture behavior, and asynchronous error handling.
7. Existing fallback selection and unsupported-operation behavior.

GFX900 kernels must use native Wave64 semantics. A 32-lane sub-wave is permitted only where the algorithm intentionally processes an independent 32-element data block; in that case, the mask and shuffle width must isolate each half of a Wave64.

## Required validation

Before removing the global shim:

- Inventory every Qwen4Exp translation unit that relies on shim-provided runtime names, types, macros, or device intrinsics.
- Classify each dependency as runtime API, data type, launch syntax, synchronization, lane operation, or architecture-specific instruction.
- Port and compile each dependency group against the native HIP headers.
- Preserve Qwen4Exp data layouts and output contracts while adapting lane ownership and launch geometry to Wave64.
- Run the new Wave64 primitive test and existing Qwen4Exp parity tests on the WX 9100.
- Run the existing CPU tests and GFX900 GPU parity tests on the target machine.
- Compare representative Qwen4Exp outputs against the current baseline before and after each migration group.

## Known validation limitation

No GFX900 device build or GPU test has been run as part of this repository update. The native DP4A and existing parity-test changes are source-level changes only until verified with the private TheRock SDK on actual GFX900 hardware.

## Additional shared-kernel audit: IQ kernels

The shared IQ kernel translation unit `src/kernels/cuda/iq_kernels.cu` already contains AMD-specific implementations for selected operations, including AMD byte-permutation code and GFX900-compatible workgroup barriers. However, the translation unit still includes CUDA-named FP16, FP8, and runtime headers and uses CUDA runtime types and calls for host-side launch checks and device attribute queries.

This is a mixed implementation, not a fully native HIP translation unit. Its migration must preserve the existing `__HIP_PLATFORM_AMD__` device paths and separately resolve:

- FP16 and FP8 type/header compatibility on the pinned TheRock SDK.
- Runtime status and device-attribute APIs.
- Stream type boundaries in the public IQ-kernel API.
- Any CUDA-only implementation branches that remain compiled or referenced in the HIP build.

Do not replace the CUDA FP8 header with a guessed HIP header. Verify the actual headers and supported types in the pinned SDK first. GFX900 does not provide the newer hardware FP8/tensor-core features, so existing GFX900 fallback behavior must remain unchanged.

## IQ kernel migration update

The IQ kernel implementation has been updated to include the HIP FP16, FP8, and runtime headers directly. Its shared error-checking path now uses `hipError_t`, `hipGetLastError`, `hipSuccess`, and `hipGetErrorString`. Kernel launch helpers and stream casts use `hipStream_t`.

CUDA device-attribute and function-attribute calls remain in the NVIDIA-only preprocessor branch for tensor-core and persistent-stream implementations. Those branches are excluded from the AMD HIP compilation path; they have not been ported or removed as part of this GFX900 change.

The public IQ-kernel API still accepts opaque `void* stream` parameters. This is intentionally unchanged in this step to avoid an uncoordinated API break across model and runtime call sites. Internally, launch sites convert the opaque handle to `hipStream_t`.

This is a source migration only. The availability and exact definitions of `hip/hip_fp8.h` in the pinned TheRock SDK, compilation, and numerical parity remain to be verified on the target build environment.

## User-reported GFX900 FP8 smoke test

A runtime smoke test was reported on an AMD Radeon Pro WX 9100 using HIP 7.17.26422:

- FP8 E4M3 decoded to `[2.0, 4.0, 6.0, 8.0]`.
- FP8 E5M2 decoded to `[2.0, 4.0, 6.0, 8.0]`.

This confirms the reported conversion path for these four test values on the target GPU. It does not establish exhaustive FP8 conversion correctness, edge-case behavior (including subnormals, infinities, and NaNs), kernel parity, or a successful full Qwen4Exp build. Those checks remain required.

## Native GFX900 Wave64 migration

The GFX900 compatibility path no longer forces CUDA-style Wave32 behavior. The shim uses native HIP wave operations, and CMake no longer defines the former `BASALT_HIP_GFX900` Wave32 switch.

The initial Wave64 conversion covers the BF16 GEMV reductions, Q8 activation quantization, native MMVQ reductions and Q8-plane GEMV, grouped S2 expert kernels, Qwen4Exp native router kernels, and sampler narrow/wide selection and radix reductions. The 32-element Q8 quantization blocks remain unchanged as a file-format requirement; the quantizers isolate the two 32-lane subgroups within each physical Wave64. All other migrated reductions use Wave64 lanes.

A hardware regression test now checks the reported wave size, the 64-lane XOR reduction, and the 64-bit ballot mask. The test has been added but has not yet been run against the WX 9100. Full sampler, MMVQ, router, and Qwen4Exp parity still need target-hardware verification.

### Extended Wave64 conversion

The conversion was extended beyond the initial Qwen4Exp kernels to include:

- Shared sampler, router, dense, BF16 GEMV, MHC, row normalization, and Q80 head-proxy kernels.
- Shared expert-plan counting, prefix scans, and stable scatter.
- Qwen4Exp S-GEMV, GDN, QSA scoring and radix top-k, verify GDN, KV streaming, KV-Q8, KV-Q4, CVEC, fused GDN, and HC8 grouped reductions.
- Native MMVQ Q8-plane GEMV and the remaining Wave64 row-reduction paths.

The remaining 32-lane operations are intentional sub-wave partitions for 32-value Q8/Q4 data blocks, or are confined to CUDA/NVIDIA-only conditional code. They are not a project-wide HIP warp-size override.

**Validation status:** Source edits and static text checks have been performed. A TheRock/GFX900 build, the Wave64 primitive test, Qwen4Exp parity tests, and runtime validation on the WX 9100 have not been executed. The migration is not considered hardware-validated until those checks pass.

## Wave64 deep audit update (2026-12-21)

The native GFX900 Wave64 pass now also covers the active Qwen4Exp attention and head kernels and the shared log-probability path:

- `src/models/qwen4exp/kernels/qsa.cu`: the indexer uses up to 16 native Wave64 groups per block, and attention max/sum reductions use 64-lane shuffles with a 64-entry shared reduction area.
- `src/models/qwen4exp/kernels/q5k_head.cu`: row and multi-column reductions use Wave64 geometry and retain the four-part accumulation order used by the HIP MMVQ reference.
- `src/models/qwen4exp/kernels/q80_proxy.cu` and `q80_vhead.cu`: Q8_0 row ownership and partial accumulation follow the native HIP MMVQ block order; the value-head screen, histogram reduction, and peer merge use Wave64.
- `src/kernels/cuda/logprobs.cu`: the 256-thread block reductions now use four Wave64 groups rather than eight Warp32 groups.
- Sampler, router top-10, grouped S2, native router, and native MMVQ shuffles now specify the Wave64 width explicitly.
- Dense BF16 reduction scratch is sized for native Wave64 groups. Q8 prefetch promotion is guarded on the final iteration so an unused, uninitialized next-row buffer is not copied.

The active Qwen4Exp HIP source list and shared HIP kernel source list were rescanned for Warp32 lane indexing, 32-bit shuffle masks, and implicit shuffle widths. Remaining matches are either CUDA-only sections excluded by the HIP preprocessor configuration, GFX12-only WMMA code not targeted by GFX900, or 32-value quantization-format addressing. The latter remains a data-layout constraint, not a Wave32 execution mode. The CUDA-only Q6K tensor-core verify source is excluded from the Qwen4Exp HIP source list.

Existing Q5K, Q8_0 proxy/value-head, QSA, and Wave64 primitive regression tests remain the validation targets. No TheRock/GFX900 compilation, GPU test, or runtime parity check has been executed in this environment. These source-level changes are not hardware-validated.
