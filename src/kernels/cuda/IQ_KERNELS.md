# Shared IQ Kernel Modules

`iq_kernels.cu` remains the single compiled translation unit and the stable include entry point. Its implementation is divided into ordered internal headers under `iq_kernels/`. This keeps template specializations and device kernels in the same translation unit, with no CMake source-list change.

## Module map

| Module | Responsibility |
| --- | --- |
| `iq_kernels/helpers.cuh` | Common device helpers, runtime error check, and shared load/barrier primitives. |
| `iq_kernels/format_dots.cuh` | Quantized format dot products, format traits, output-scale helpers, and format lists. |
| `iq_kernels/row_ops.cuh` | Wave reductions, row-dot templates, decode-once `Split` traits, and matrix-vector kernels. |
| `iq_kernels/grouped_experts.cuh` | Grouped gate/up and down expert kernels, staged activation paths, and architecture-specific variants. |
| `iq_kernels/quantize.cuh` | Q8_1 quantization and fused SwiGLU-to-Q8_1 kernels. |
| `iq_kernels/dequantize.cuh` | Device-side format dequantization, embedding, expert launch selection, and device launch helpers. |
| `iq_kernels/host_api.cuh` | Host entry points, dispatch, scratch sizing, and optional non-AMD host implementations. |

## Include contract

- Include the implementation through `iq_kernels.cu`; do not include a detail module directly.
- Preserve the module order. Format traits and row-dot templates are consumed by later expert kernels and host launch dispatch.
- Keep the original `IQ_DEV_ONLY` behavior: device-only inclusion must not emit host entry points.
- The host fragment is located one directory below the original source. Its relative include of `nvfp4_grouped_mma.cuh` is adjusted accordingly.
- The historical `src/kernels/cuda/` directory name does not determine the compiler language; GFX900 builds compile the selected source as HIP.

## Wave contract

GFX900 uses physical Wave64. The shared default reduction uses 64 lanes. A caller may explicitly choose a 32-lane subwave only when it owns one independent 32-value quantized row segment; the mask, shuffle width, reduction width, and iteration stride must agree. Qwen4Exp decode MoE relies on that 32-lane contract, while the native grouped expert kernels use Wave64.

The split is structural. It retains the original non-empty source lines in order; it is not evidence that ROCm compilation or GPU parity has passed.
