# Grouped S2 Expert Kernels

The S2 expert implementation is compiled as one HIP translation unit from `s2_expert_grouped.cu`. The source file is now an aggregation point for four internal modules.

## Module map

| Module | Responsibility |
| --- | --- |
| `s2_expert_grouped/per_hit_kernels.cuh` | S2 blob geometry, quantized row-dot helpers, baseline per-hit gate/up and down kernels, and private launch helpers. |
| `s2_expert_grouped/per_hit_api.cuh` | Per-hit public entry points, resident-hit selection kernels, and the device-count hit path. |
| `s2_expert_grouped/grouped_kernels.cuh` | Grouped expert kernels, staged activation layouts, and grouped gate/up/down device work. |
| `s2_expert_grouped/grouped_api.cuh` | Device-side resident group construction and grouped S2 host launchers. |

These are internal fragments. Include them only through `s2_expert_grouped.cu`; their declarations share the translation unit's anonymous namespace and depend on definitions in earlier modules.

## Arithmetic and wave contract

The S2 row-dot path evaluates the packed 2-bit weights using `DP4A`. For each 32-value activation chunk, it accumulates the code-weighted dot product and the activation-only correction term, then applies the weight and activation scales. Keep the integer accumulation and float expression in the same order when refactoring.

The grouped implementation assigns one physical Wave64 per output row. Lane `L` processes chunks `L, L + 64, ...`; the wave reduction is therefore a Wave64 operation. Do not convert this kernel to 32-lane subwaves without changing and testing its row ownership and reduction design.

The group capacity is bounded by `GMAX` and checked against `kVerifyMaxT` at compile time. Any change to verify-window capacity must update and validate this contract.

## Validation

Use `tests/models/qwen4exp/kernels/s2_expert_grouped_parity.cpp` for grouped S2 parity. The per-hit path is also compared by the model's MoE hit parity coverage. Preserve packed blob offsets, activation quantization scales, gate/up interleave, output indexing, and accumulation order.
