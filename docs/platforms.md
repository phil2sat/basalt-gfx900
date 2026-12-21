# Target platform

This WIP branch targets one GPU architecture only:

- AMD GFX900 (Vega 10).
- Linux x86-64.
- ROCm/HIP from the repository's configured local TheRock SDK.
- hipBLAS for the supported dense matrix operations.

There is no supported CUDA/NVIDIA backend and no support target for gfx1201, RDNA, or other AMD architectures in this branch. The hardcoded TheRock SDK location in CMake is intentional for this private development setup.

## Runtime model

The intended implementation uses the HIP runtime directly. The current code still contains a transitional CUDA-to-HIP compatibility shim; removing it is part of the first foundation milestone. GFX900-specific instructions and wave behavior belong in the GFX900 backend layer. The hardware uses wave64, so code that depends on logical 32-lane behavior must use an explicit, tested helper rather than assuming that a HIP wave has 32 lanes.

## Validation

The GFX900 build and GPU parity tests must be run on the target machine with the configured TheRock SDK. Hosted CI that builds a different architecture or only runs CPU tests does not establish GFX900 correctness.

```sh
cmake -S . -B build-gfx900 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DBASALT_BACKEND=HIP -DBASALT_HIP_ARCH=gfx900 -DBASALT_MODELS=qwen4exp
cmake --build build-gfx900 -j
ctest --test-dir build-gfx900 -L cpu --output-on-failure
```
