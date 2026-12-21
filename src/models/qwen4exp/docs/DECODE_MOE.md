# Decode MoE Device Modules

The decode MoE implementation is entered through `dec_moe_prelude.cuh`. The prelude includes the shared quantized row-dot device implementation and then `dec_moe.cuh`.

## Include structure

`dec_moe.cuh` is the stable aggregation header. It includes the internal modules below in dependency order. Each module is a header fragment in the same `basalt::kernels` unnamed namespace and must be included through the aggregation header, not included directly by a translation unit.

| Module | Responsibility |
| --- | --- |
| `dec_moe/route_plan.cuh` | Tier planning, expert grouping, staged residency split, and common route helpers. |
| `dec_moe/route_ring.cuh` | Ring headers, mapped-memory publication, doorbells, and completion polling. |
| `dec_moe/gu_glue.cuh` | Gate/up glue kernels, per-device work counters, and their launch-sizing helpers. |
| `dec_moe/grouped_rows.cuh` | Grouped gate/up and down projection work items. |
| `dec_moe/expert_pipeline.cuh` | Shared expert block state, synchronization, expert pipeline, and warm/predictor path. |
| `dec_moe/mixed_rows.cuh` | Mixed-format row-dot paths, including mapped-output storage. |
| `dec_moe/native_rows.cuh` | Multi-row quantized dot products and the native grouped gate/up kernel. |

## Maintenance contract

- Preserve the include order. Later modules use types and helpers defined by earlier modules.
- Include this implementation through `dec_moe.cuh`; do not include a detail module directly.
- Keep the 32-lane subwave mask, shuffle width, reduction width, and row ownership aligned.
- Keep shared kernel format definitions in the shared kernel layer.
- Treat changes to layout, accumulation order, synchronization, or launch geometry as behavioral changes and validate them with parity tests.

The split is structural: the original function bodies and their order are retained. It does not itself establish that the HIP translation units compile or that GPU output parity passes.
