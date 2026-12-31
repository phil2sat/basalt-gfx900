# Mistral5 GFX900 Port Status

## Implemented in source

- Text model loading, expert placement, prompt execution and decode sessions use the native GFX900 HIP path.
- The model-specific kernels are included through the GFX900 HIP build path.
- The Pixtral image encoder is connected to the active Mistral5 session interface. It reads `vision/mmproj`, uses the projector's dynamic image grid and normalization metadata, and sends image embeddings through the regular Mistral5 prefill graph.
- Vision matrix products use hipBLAS; preprocessing and activation operations use the Mistral5 HIP kernels.
- SDSA E4M3 conversion uses scalar OCP E4M3 arithmetic and does not rely on native FP8 instructions.
- Runtime status handling is centralized in `runtime.hpp`; checked failures include the operation and HIP error string.
- A CPU test covers E4M3 edge cases and all 256 encoded byte values.

## Not implemented

- MTP/speculative decoding is not connected to the active Mistral5 session. The drafter is supplied as a separate GGUF, while the active Mistral5 loader does not load its dense weights, expert sections or draft vocabulary. Requests using the MTP drafter are rejected rather than silently running without drafts.

## Remaining validation

- Configure and build the `gfx900` preset with the project's ROCm 10.2 SDK.
- Run the registered CPU tests and the Mistral5 model-loading, prompt and decode checks.
- Validate Pixtral image execution, numerical parity, memory use and multi-GPU expert placement on GFX900 hardware.
- Implement and validate the separate MTP drafter lifecycle before enabling speculative decoding.

This source status is not a build or runtime result. No successful ROCm compilation or GFX900 model run is claimed.
