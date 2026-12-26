# Qwen4Exp Build Boundary

Qwen4Exp in this repository is built through the HIP backend for AMD GFX900. The model CMake file rejects a non-HIP backend.

## Configuration ownership

- `CMakePresets.json`: the repository's `gfx900` configure/build preset and pinned TheRock SDK paths.
- `src/models/qwen4exp/qwen4exp.cmake`: Qwen4Exp kernel source registration, HIP language properties, and library composition.
- `src/models/qwen4exp/kernels/`: model-specific device source files and their included device headers.
- `src/models/qwen4exp/prefill/gemm_hip.cu`: the HIP prompt-time GEMM implementation.

## Source registration rules

1. Register compiled translation units in `qwen4exp.cmake`.
2. Header-only `.cuh` modules included by an already registered translation unit do not need a separate library source entry.
3. Set HIP language properties on HIP device translation units explicitly, as done by the model CMake file.
4. Keep NVIDIA-only kernels and runtime dependencies out of the GFX900 target.
5. Do not silently substitute a CPU fallback for a GPU kernel and report it as GPU support.

Use the repository's GFX900 preset rather than inventing local SDK paths. Record the exact configure and build commands used for validation.
