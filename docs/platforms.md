# Supported platform

This branch supports exactly one host and accelerator combination:

- Linux x86-64.
- AMD GFX900 / Vega 10 (MI25 or Radeon Pro WX 9100).
- TheRock ROCm/HIP 10.2 SDK installed by [phil2sat/triton-gfx900](https://github.com/phil2sat/triton-gfx900).
- An AVX2-capable host CPU.

Windows, Windows on Arm, Linux Arm64, macOS, NVIDIA/CUDA, RDNA GPUs and other AMD GPU architectures are not supported. Multi-GPU is kept (peer expert tier, layer split, GDN mixer / vocabulary head split on a second GFX900 card). CMake rejects non-Linux and non-x86-64 hosts and fixes the HIP target to `gfx900`.

## Build

Activate the shared TheRock environment before configuring:

```sh
source ~/therock/activate axolotl
cmake --preset gfx900
cmake --build --preset gfx900 --parallel "$(nproc)"
```

The preset builds the `qwen4exp` and `mistral5` model adapters and the HIP vision encoder. The HIP compiler, headers, hipBLAS and device libraries are taken from the activated `ROCM_PATH`.

## Runtime

The application requires the AMDGPU kernel driver, accessible `/dev/kfd` and `/dev/dri/renderD*` devices, and membership in the `video` and `render` groups. User-space ROCm libraries come from the same TheRock environment used for the build.
