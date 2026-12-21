# Qwen4Exp Validation

## Decode and kernel parity

The focused parity targets are:

- `tests/models/qwen4exp/kernels/dec_moe_parity.cpp`: decode MoE routing, grouped expert execution, and output parity.
- `tests/models/qwen4exp/kernels/s2_expert_grouped_parity.cpp`: grouped S2 expert kernels.
- `tests/models/qwen4exp/kernels/router_top10_parity.cpp`: native router selection.
- `tests/models/qwen4exp/kernels/route_prior_parity.cpp`: residency-biased routing.
- `tests/kernels/hip_gfx900_compat.cu`: physical Wave64 and isolated 32-lane subwave primitive checks.

## Change workflow

1. Read the implementation, every caller, CMake source registration, and the relevant parity tests.
2. Preserve tensor layout, quantization bytes, accumulation order, and launch geometry unless a parity test proves a change is required.
3. Add a test for every new shared interface or lane primitive.
4. Run CPU tests for host-only changes.
5. Run the relevant HIP build and parity tests on GFX900 for device changes.
6. Record exact commands, target device, and results.

A source edit, static inspection, or header split is not proof of a successful ROCm build or GPU execution. Report unavailable hardware or skipped validation explicitly.
