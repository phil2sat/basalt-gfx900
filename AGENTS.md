# AGENTS.md

Basalt is a work-in-progress inference engine for one target only: AMD GFX900 (Vega 10) using ROCm/HIP and the local TheRock SDK. The active model baseline is Qwen4Exp. The repository is a private development workspace, not a release tree.

## Fixed scope

- Target GFX900 only. Do not add support paths for Blackwell, NVIDIA, CUDA, RDNA, gfx1201, or any other GPU.
- HIP is the only GPU runtime and device-language interface. Remove CUDA compatibility aliases and shims rather than extending them.
- The hardcoded local TheRock SDK configuration in CMake is intentional for this WIP repository. Do not generalize it into a release-ready SDK discovery system or remove the local path.
- Do not spend effort on packaging, release archives, Windows support, or public-facing portability.
- Preserve CPU code where it is used for reference tests, quantization references, or expert fallback execution.

## Refactoring order

The first foundation milestone has three parts, in this order:

1. Establish and record the working Qwen4Exp/GFX900 baseline using the existing build and parity tests.
2. Replace CUDA compatibility code with direct HIP APIs and GFX900-native device helpers.
3. Move genuinely reusable quantization formats, conversions, and kernels into shared model-independent components.

Do not start the Mistral5 port or add further model adapters until this foundation is stable.

## Non-negotiable invariants

- Qwen4Exp already runs. Treat its current output, weight layouts, quantization behavior, launch geometry, state layout, and memory behavior as the regression reference.
- Refactoring must not intentionally change Qwen4Exp mathematics or numerical ordering. A required numerical change needs an explicit parity result and a separate explanation.
- GFX900 is physically wave64. Any existing logical wave32 behavior must be retained deliberately and tested; replacing CUDA-style shuffle names with similarly named HIP operations is not sufficient by itself.
- Shared code must not depend on a model. A model must not depend on another model.
- A shared quant format or genuinely common operation has one implementation. Model-specific algorithms remain in the model.
- Keep translation units and headers focused. Split files when responsibilities are independent; avoid oversized implementation files and broad umbrella headers.
- Read existing implementations, callers, build definitions, and tests before moving code. Do not duplicate a working implementation merely to create a cleaner-looking directory.

## Validation

- Run the Qwen4Exp GFX900 build and relevant GPU parity tests on the target machine after changes to runtime, intrinsics, quantization, or kernels.
- Run the applicable CPU tests for host-side changes.
- Preserve existing parity tests and add tests for any new shared interface or operation.
- Report exactly which tests ran. Do not describe a GFX900 build or hardware test as successful unless it was actually executed on GFX900.
- GitHub CI is not a substitute for GFX900 validation when its runner builds a different GPU target or runs CPU tests only.

## Agent workflow

[CONTRIBUTING.md](CONTRIBUTING.md) is the project rulebook.

- Design the end state before editing and inspect similar code first.
- Make small, logical commits. Each source-code commit must build and its relevant tests must pass.
- Never amend commits or force-push.
- Do not publish, push, or modify another branch without the user's approval.
- Do not add tools, scripts, reports, or scratch files unless they are needed for the requested work.
