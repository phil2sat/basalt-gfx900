# Qwen4Exp on GFX900

Qwen4Exp is the reference model for the AMD GFX900 port. The supported GPU path is ROCm/HIP with physical Wave64 execution.

## Documentation

- [Architecture and source map](docs/OVERVIEW.md)
- [Build configuration](docs/BUILD.md)
- [Kernel ownership and wave semantics](docs/KERNELS.md)
- [Shared quantized dot kernels](../../kernels/cuda/IQ_KERNELS.md)
- [Decode MoE module map](docs/DECODE_MOE.md)
- [Grouped S2 expert kernels](docs/S2_EXPERTS.md)
- [Validation and parity tests](docs/TESTING.md)

## Porting boundary

Keep model-independent quantization formats and operations in shared kernel components. Keep Qwen4-specific algorithms and tensor-layout assumptions in this model directory. Shared kernels must not depend on Qwen4Exp types.

A source-level port or successful file split is not evidence of a successful ROCm build or GPU parity. Record build and test results separately.
