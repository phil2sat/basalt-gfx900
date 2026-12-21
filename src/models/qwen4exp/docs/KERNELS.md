# Qwen4Exp Kernel Conventions

## Ownership

- `kernels/`: Qwen4Exp-specific device kernels and small host launch wrappers.
- `src/kernels/cuda/`: shared GPU kernel sources with a legacy directory name; selected sources compile as HIP for GFX900.
- `src/kernels/cpu/`: CPU reference implementations and host fallback operations.
- `qwen4exp_hip_fallbacks.cpp`: explicit unsupported implementations for optional NVIDIA-only operations not built on GFX900.
- `gdn_hip_fallbacks.cu`: HIP fallback operations for GDN.

Do not make shared kernels depend on Qwen4Exp types. Keep model-specific tensor layouts and scheduling in this model directory.

## Physical Wave64 and logical subwaves

GFX900 executes physical Wave64. New reductions, ballots, and shuffles must use all 64 lanes unless the algorithm explicitly partitions the wave.

The decode MoE path intentionally uses two independent 32-lane subwaves because its quantized expert-row work is organized in 32-value blocks. Those collectives must use:

- `iq_subwave_mask(32)` to select the matching lower or upper half-wave;
- an explicit shuffle width of `32`;
- `iq_wave_sum<32>` for reductions;
- a 32-lane iteration stride in `row_dot_multi`.

Do not replace these operations with an unmasked Wave64 reduction: adjacent logical rows would mix. Do not apply this 32-lane subwave pattern to router or grouped S2 kernels that use physical Wave64.

Shared format operations are implemented in [the IQ kernel modules](../../../kernels/cuda/IQ_KERNELS.md). See [Decode MoE module map](DECODE_MOE.md) and [Grouped S2 expert kernels](S2_EXPERTS.md) for model-specific module boundaries and include contracts.
