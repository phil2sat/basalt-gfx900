# Mistral5 GFX900 Port Status

## Implemented

- Mistral5 model loading, vision staging, expert placement, prompt execution, decode sessions and MTP orchestration use native HIP runtime types and APIs.
- The model's GPU kernels are compiled through the HIP build path for GFX900.
- Vision matrix products use hipBLAS; vision preprocessing and activation operations use local HIP kernels.
- SDSA E4M3 conversion uses a scalar OCP E4M3 implementation, avoiding unsupported native FP8 instructions on GFX900.
- Runtime status handling is centralized in `runtime.hpp`; checked failures carry the failing operation and HIP error string.
- A CPU test covers E4M3 edge cases and all 256 encoded byte values.

## Remaining work

- Remove the repository-wide CUDA compatibility shim and migrate the shared core, tools and build system to native HIP interfaces.
- Audit all remaining CUDA-named configuration, helper APIs and documentation outside the Mistral5 directory.
- Build with ROCm 10.2 for `gfx900`, run the registered CPU tests, and execute model-loading, prompt, decode and vision smoke tests on hardware.
- Validate numerical parity and benchmark the GFX900 kernels.

The Mistral5 source audit does not replace a real ROCm build. No successful ROCm 10.2 compilation or GFX900 runtime test is claimed.
