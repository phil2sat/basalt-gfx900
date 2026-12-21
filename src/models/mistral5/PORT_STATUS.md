# Mistral5 GFX900 Port Status

This branch is based on the GFX900 Qwen4 runtime and retains the existing NemoChonk converter, tokenizer and chat-template work.

## Imported baseline

The Mistral5 model/runtime implementation and upstream CUDA kernel sources were imported from upstream Basalt at commit 16301bcdd37715446a51e3d009aefea252fa8ed9 as a reference baseline.

## Porting work still required

- Replace CUDA runtime dependencies and launch paths with local HIP/GFX900 abstractions.
- Integrate model registration and build targets into the GFX900 CMake layout.
- Add a GFX900-compatible MXFP8 dense matvec path.
- Extend the native MXFP4 expert executor for gateless [up | down] blobs and relu2.
- Audit SDSA/DeltaProduct kernels for gfx900 instruction and synchronization compatibility.
- Build on gfx900, run converter-to-runtime smoke tests, then benchmark and tune.

The imported CUDA sources are not claimed to compile or run on gfx900 yet. This is an intermediate source baseline, not a functional port.
