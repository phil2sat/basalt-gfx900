# Mistral5 / NemoChonk GFX900 port status

## Branch baseline

- Branch: `mistral5`
- Base: `main`, the working GFX900 Qwen4Exp baseline.
- Upstream runtime reference: `jesdga95/basalt@16301bcdd37715446a51e3d009aefea252fa8ed9`.
- The local `nemochonk` branch is converter/reference material only; its runtime is not merged.

## Committed

1. NemoChonk converter architecture, including gateless `[up | down]` expert packing and pack validation.
2. NemoChonk tokenizer pre-tokenization, Mistral5 chat template, server dialect and converter license text.
3. Initial upstream runtime source snapshot: model metadata/loader, model types, expert tier, session forward, MXFP8/SDSA kernel interfaces and CUDA reference kernels.

## GFX900 port findings

- The local tree already provides GFX900 HIP support, Qwen4Exp HIP fallbacks, CPU MXFP4 support and an ExpertTier implementation.
- Dense Mistral5 projections use MXFP8. A GFX900-compatible MXFP8 matvec path is still required.
- Routed experts use gateless MXFP4 `[up | down]`; the local NativeExpert path currently models `[gate | up | down]`. The executor/layout API needs an explicit gateless/ReLU2 mode.
- The referenced upstream model sources depend on shared headers/APIs not yet present in this branch.
- CUDA-only vision, FP8 cache and Blackwell paths are not enabled for gfx900. The first target remains single-card HIP text inference with BF16 cache storage.

## Not yet complete

- Runtime source integration and HIP build wiring.
- GFX900 MXFP8 dense matvec kernel.
- GFX900 gateless MXFP4 grouped-expert path.
- DeltaProduct/SDSA parity tests on gfx900.
- Real GFX900 model-load and token-generation test.

The imported CUDA files are reference sources only and are not added to the GFX900 build yet. This commit does not claim that Mistral5 inference is functional.
