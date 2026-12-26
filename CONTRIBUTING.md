# Contributing to Basalt

This branch targets Linux x86-64 and one AMD GFX900 (Vega 10) GPU with ROCm/HIP 10.2 from [phil2sat/triton-gfx900](https://github.com/phil2sat/triton-gfx900). It is not a multi-platform branch.

## Scope

- **GFX900 only.** No CUDA backend, NVIDIA/Blackwell code paths, RDNA/gfx1201 paths, or other GPU targets.
- **HIP only.** Production GPU code uses HIP runtime types and functions directly. Do not add CUDA aliases, wrapper headers, compatibility macros, or a CUDA-to-HIP shim.
- Use the TheRock SDK selected by `source ~/therock/activate axolotl` (the `axolotl` overlay: the repository's `.venv` links to `~/therock/apps/axolotl/.venv`; a login shell gets it from `~/.zshenv`). CMake reads `ROCM_PATH` from that environment; do not introduce a separate ROCm installation or another toolkit.
- Keep CPU reference implementations and CPU expert execution where they are required for validation or runtime fallback.
- Do not add Windows, Arm64, macOS, CUDA, RDNA, other GPU targets, or cross-platform build configuration.

## Architecture

- **Qwen4Exp is the working baseline.** It is the reference implementation for behavior on GFX900. Preserve its math, quantization, tensor layouts, state layout, launch geometry, memory behavior, and output.
- **Runtime is native HIP.** Use HIP runtime types and functions directly, such as hipMalloc, hipFree, hipMemcpyAsync, hipStream_t, hipEvent_t, and hipError_t. CUDA-named runtime calls and compatibility type aliases must not remain in active production code.
- **GFX900-specific device behavior has an explicit home.** Put GCN5/GFX900 intrinsics and wave helpers in a small backend module. GFX900 is wave64; any emulation of logical 32-lane groups must be explicit and covered by tests.
- **Shared code is model-agnostic.** It must not include or name a model implementation.
- **Model code owns model mathematics.** GDN, QSA, PLE, and Qwen4-specific state stay with Qwen4Exp. A different model's DeltaProduct or SDSA math stays with that model.
- **Shared quantization lives once.** Format definitions, block layouts, scalar conversion references, device conversion kernels, and generic quantized operations belong in shared quantization/kernel components. Model code consumes those APIs rather than copying implementations.
- **Share operations, not abstractions for their own sake.** Two implementations should be unified only when their input/output contract and numerical behavior are genuinely the same.
- **Keep files focused.** Split host orchestration, device kernels, format definitions, and tests by responsibility. Avoid giant source files and generic headers that hide dependencies.
- **No dead paths or compatibility layers.** Once all callers have moved to native HIP, delete the obsolete CUDA shims, aliases, and unreachable code in the same logical migration sequence.

## Required validation

1. Before refactoring Qwen4Exp, configure and build the current GFX900 target and run the existing relevant parity tests. Record the tested commit and results outside source comments.
2. For every changed kernel, compare random inputs and real Qwen4 geometry against the previous kernel and an independent CPU reference. Report maximum absolute and relative error. Preserve bitwise identity where the previous path was bitwise-stable.
3. For quantization changes, test block bytes and decoded values against the existing scalar reference, including rounding boundaries, zero blocks, tails, and special values.
4. For runtime and intrinsic changes, run dedicated GFX900 tests for allocation, copies, streams, events, graphs, wave operations, packed-byte operations, and mapped host memory as applicable.
5. Run model-level Qwen4 regression after shared changes. Do not infer model correctness from isolated kernel tests.
6. Run CPU tests for host-side changes. State exactly which tests were run and on what target.

The repository's current hosted CI is not a GFX900 hardware test. A passing CI run must not be reported as proof of GFX900 correctness.

## Build and test

The default CMake configuration is intended for the local TheRock SDK and the Qwen4Exp target. A normal local validation cycle is:

```sh
cmake -S . -B build-gfx900 -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DBASALT_BACKEND=HIP -DBASALT_HIP_ARCH=gfx900 -DBASALT_MODELS=qwen4exp
cmake --build build-gfx900 -j
ctest --test-dir build-gfx900 -L cpu --output-on-failure
```

Run the GFX900 GPU parity tests by their registered CTest names on the target machine. Do not run or report them as passed on a machine without a GFX900 GPU and the configured TheRock runtime.

## Code and commits

- Keep APIs explicit and narrow. Avoid hidden global behavior, forced compatibility includes, broad macros, or model-specific state in shared code.
- Keep comments short and explain invariants or non-obvious behavior, not development history.
- Preserve third-party license notices when adapting code.
- Make small, logical commits with messages in the form area: what it does.
- Never amend or force-push. Do not update another branch or publish changes without explicit approval.
- Do not add scratch notes, generated reports, or one-off tools to the repository.
