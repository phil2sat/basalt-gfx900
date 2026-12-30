# Mistral5 GFX900 Port Status

## Implemented

- Model loading, vision staging, expert placement, prompt execution, decode sessions and MTP orchestration use native HIP runtime types and APIs.
- The model-specific GPU kernels are included through the GFX900 HIP build path.
- Vision matrix products use hipBLAS; preprocessing and activation operations use local HIP kernels.
- SDSA E4M3 conversion uses scalar OCP E4M3 arithmetic and does not rely on native FP8 instructions.
- Runtime status handling is centralized in `runtime.hpp`; checked failures include the operation and HIP error string.
- A CPU test covers E4M3 edge cases and all 256 encoded byte values.

## Remaining validation

- Configure and build the `gfx900` preset with the project's ROCm 10.2 SDK.
- Run the registered CPU tests and the Mistral5 model-loading, prompt, decode and MTP checks on GFX900 hardware.
- Validate vision execution, numerical parity and multi-GPU expert placement on hardware.

This source status is not a build or runtime result. No successful ROCm compilation or GFX900 model run is claimed.
