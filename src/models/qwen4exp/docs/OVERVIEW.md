# Qwen4Exp Architecture

Qwen4Exp is organized around model lifecycle boundaries. Model-independent execution primitives remain in shared libraries; Qwen4Exp owns model-specific layouts, scheduling, and kernels.

## Model areas

| Directory or file | Responsibility |
| --- | --- |
| `adapter.cpp`, `adapter.hpp` | Model registration and shared model-interface integration. |
| `meta.hpp` | Model geometry and tensor metadata. |
| `load/` | Model weights and tensor loading. |
| `plan/` | Execution planning and resource decisions. |
| `prefill/` | Prompt-time projections, expert dispatch, and GEMM orchestration. |
| `decode/` | Token-time layer execution, KV layout, expert dispatch, and verification. |
| `serve/` | Request lifecycle, slots, KV ownership, and prompt/decode serving. |
| `conversation/` | Conversation state and snapshots. |
| `measure/` | Model-specific measurement and profiling. |
| `cli/` | Model-specific command-line integration. |
| `kernels/` | Qwen4Exp device kernels and host launch wrappers. |

## GPU source ownership

The shared GPU sources remain under `src/kernels/cuda/` for historical reasons. In the GFX900 build, selected `.cu` files are compiled as HIP language sources. CPU reference implementations and host fallbacks live under `src/kernels/cpu/`.

Keep shared quantization formats and math independent of Qwen4Exp structures. Move an algorithm into shared code only when its data contract is model-independent and covered by tests.
