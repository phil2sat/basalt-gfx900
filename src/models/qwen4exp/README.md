# Qwen4Exp GFX900 Source Map

Qwen4Exp is the reference model for the GFX900 port. The supported GPU target is AMD GFX900 with ROCm/HIP and physical Wave64 execution.

## Build boundary

- `CMakePresets.json`: the `gfx900` configure/build preset and pinned TheRock SDK paths.
- `qwen4exp.cmake`: the HIP-only Qwen4Exp target graph, device source list, and GFX900 fallbacks.
- `adapter.cpp` / `adapter.hpp`: model registration and integration with the shared model interface.
- `meta.hpp`: model geometry and tensor metadata.
- `prefill/`: prompt-time projections, expert dispatch, and GEMM orchestration.
- `decode/`: token-time layer execution, KV layout, expert dispatch, and verification.
- `serve/`: request lifecycle, slots, KV ownership, and prompt/decode serving.
- `conversation/`: conversation state and snapshots.
- `load/`, `plan/`, `measure/`, `cli/`: loading, execution planning, measurement, and model-specific CLI support.

## Kernel ownership

| Location | Responsibility |
| --- | --- |
| `kernels/` | Qwen4Exp-specific device kernels and their small host launch wrappers. |
| `src/kernels/cuda/` | Legacy directory name for shared GPU kernel sources. In the GFX900 build, selected `.cu` files are compiled as HIP language sources. |
| `src/kernels/cpu/` | CPU reference implementations and host fallback operations. |
| `qwen4exp_hip_fallbacks.cpp` | Explicit unsupported/false-return implementations for optional NVIDIA-only kernels not built on GFX900. |
| `gdn_hip_fallbacks.cu` | HIP implementation of GDN fallback operations. |

Keep model-independent quantization formats and operations in shared kernel components. Keep Qwen4-specific algorithms and tensor-layout assumptions in this directory. Do not make shared kernels depend on Qwen4Exp types. The decode MoE implementation uses native HIP runtime calls and the generic multi-launch grouped expert path; NVIDIA TMA and cooperative-grid implementations are excluded from this GFX900 target.

## Wave semantics

GFX900 has physical Wave64. New reductions, ballots, and shuffles must use all 64 lanes unless an algorithm intentionally partitions the wave.

The decode MoE path retains independent 32-lane row groups because its quantized expert-row work is laid out in 32-value blocks. Those collectives must use:

- `iq_subwave_mask(32)` to select the correct lower or upper half of the physical wave;
- an explicit shuffle width of `32`;
- `iq_wave_sum<32>` for reductions;
- a 32-lane iteration stride in `row_dot_multi`.

Do not replace these operations with an unmasked Wave64 reduction: adjacent logical rows would then be mixed. Conversely, do not apply the 32-lane subwave to native Qwen4 router or grouped S2 kernels, which use physical Wave64.

## Important parity tests

- `tests/models/qwen4exp/kernels/dec_moe_parity.cpp`: decode MoE route, grouped expert execution, and output parity.
- `tests/models/qwen4exp/kernels/s2_expert_grouped_parity.cpp`: grouped S2 expert kernels.
- `tests/models/qwen4exp/kernels/router_top10_parity.cpp`: native router selection.
- `tests/models/qwen4exp/kernels/route_prior_parity.cpp`: residency-biased router.
- `tests/kernels/hip_gfx900_compat.cu`: physical Wave64 and isolated 32-lane subwave primitive checks.

## Change and validation rules

1. Read the implementation, all callers, CMake source registration, and parity tests before changing a kernel.
2. Preserve tensor layout, quantization bytes, accumulation order, and launch geometry unless a parity test proves a required change.
3. Add a test for every new shared interface or lane primitive.
4. Run CPU tests for host-only changes and the relevant parity tests on GFX900 for GPU changes.
5. Record exact commands and results. A source edit is not evidence of a successful ROCm build or GPU parity.
