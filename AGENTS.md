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

- Agents do not build or run tests. The user builds and tests locally on the GFX900 machine. This overrides the build and test rules in CONTRIBUTING.md for agents.
- Agents without hardware access (cloud reviewers such as Claude or ChatGPT) never build, never run a test or a
  benchmark, and never start an engine: they read code and measurements and review them. An agent that runs on the
  GFX900 machine itself (the local model) is the only one that builds, tests and measures, and it does so only when
  the user asks for a measurement; a reviewer waiting on a build would burn hours with nothing to show.
- Never describe a change as built or tested. Say that it is untested.

## Agent workflow

[CONTRIBUTING.md](CONTRIBUTING.md) is the project rulebook.

- Design the end state before editing and inspect similar code first.
- Make small, logical commits. The user verifies build and tests locally.
- Never amend commits or force-push.
- Do not publish, push, or modify another branch without the user's approval.
- Do not add tools, scripts, reports, or scratch files unless they are needed for the requested work.

## Model artefacts: `.basalt`, not `.gguf`

- Basalt loads **only** `.basalt` packs (converter output, e.g. `/models/qwen4/Qwen4-35B-A3B-Unbound-Q8_0-LoRA.basalt`). Llama.cpp's `.gguf` container is never an input; shard files (`*-00001-of-00002.gguf`) belong to llama.cpp.
- "GGUF"/"gguf" in this repository always means the **GGML quantisation format** (`type_a = q8_0`, `GGML_TYPE_*`), never a container file. The tensor bytes inside a `.basalt` pack are the same quantised tensors a llama.cpp `.gguf` carries.
- Tool and test arguments take the `.basalt` pack, not a GGUF: `build/dec_moe_parity /models/qwen4/….basalt [layer,…] [--bench]`.

## The model shape (do not hallucinate another architecture)

Qwen4-35B-A3B, `kA3b` in `include/basalt/models/qwen4exp/shape.hpp`:
40 layers, 256 experts, top-k 8, hidden 2048, expert-FF 512, hyper-connection rank 256, k 8, Q8_0 gate/up/down,
`hyper_connection.count 4`, `indexer.top_k 2048`, `compress_ratios` every 4th layer 4, `ple.layers [1]`,
`ssm.state_size 128`, `full_attention_interval 4`.
`kFlash` (hidden 2560, FF 640, 512 experts, k 10) and "qwen-flash-next" are different shapes — do not reason from them.
`docs/handover-triton.md` is a work log; `shape.hpp`, `qwen4exp-40x256.prof` and the pack's `meta` are authoritative.

## Runs, logs, timing

- Engine runs go through llama-swap only: `POST http://192.168.1.100:12434/api/models/unload/qwen4` before any build,
  parity run or benchmark; logs `http://127.0.0.1:5810/api/logs?limit=N`, engine log
  `/var/lib/llama-swap/.cache/basalt/7fe79dc3f44b1a53/engine.log`. `cmd:` runs without a shell, so env vars only via
  `/etc/systemd/system/llama-swap.service.d/*.conf`.
- **The model is unloaded before every build job** (`POST http://192.168.1.100:12434/api/models/unload/qwen4`), first
  thing, no exception: a build with the model loaded eats the RAM the pack needs.
- **No `sleep`, no poll loop, no wait-for-nothing.** Never block on a background job, never `while ...; do sleep; done`.
  Start the command, report it, and let the user or the next turn pick up the result. Waiting on a job is a rule
  violation, not a style question.
- Long commands: background with output to a log file and an explicit `timeout`; the user polls.
- Answers to the user come first and immediately: no tool call before a direct answer when the user asks something.
- Run a test or bench **once per configuration**; do not repeat suites that are already green, and do not run
  measurement passes that were not asked for. Cold rounds (10 per case, model unloaded, fresh process, 256 MB L2 flush)
  only when parity or timings are explicitly ordered.

## Porting rules (learned the hard way)

- **main is the reference; a port is not a rewrite.** Take the file from main, remove the CUDA branches
  (`#if !defined(__HIPCC__)`), rename `cuda*`/`Cuda*` to HIP names, fix the unavoidable API differences
  (`hipGraphInstantiateWithFlags`, `hipDeviceAttributeMemoryBusWidth`, `hipDeviceProp_t`, `hipDeviceAttribute_t`,
  `GGML_COMMON_DECL_CUDA -> _HIP`, `gs_rocm0_bytes -> main's gs_cuda0_bytes`). Do not restructure, split or
  "improve" the file while porting — a rewritten kernel is a different kernel.
- **The 32-lane logical warp is the port mechanism.** main compiles CUDA-style 32-lane code on gfx900 through
  `include/basalt/hip_shim/cuda_runtime.h` (`#define warpSize 32`, `__shfl*_sync(mask, v, x)` -> `__shfl*(v, x, 32)`,
  half-wave ballot/match). Our equivalent is `include/basalt/kernels/wave32.hpp` (`__shfl_w32`, `__shfl_xor_w32`,
  `__shfl_up_w32`, `__shfl_down_w32`, `wave32_ballot`, `wave32_any`, `wave32_all`, `wave32_match_any`).
  A raw `__shfl_*_sync(0xffffffffull, ...)` on gfx900 is a bug: the wave is 64 lanes and the mask leaves the upper
  half undefined. 64-lane shuffles keep the full `0xffffffffffffffffull` mask and width 64.
- **Multi-GPU is part of the tree** (peer expert tier, layer split, GDN mixer split by key head, vocabulary head
  split, `prefill::PeerShare`). Do not delete it; it only has to stay free of CUDA.
- Parity/timing numbers from before a 1:1 restore are void: re-run `dec_moe_parity <pack>` after kernel restores.
- The build uses ccache for HIP (CMakeLists) and for C/CXX in `build-gfx900`.
- The environment is the TheRock **axolotl overlay**: `source ~/therock/activate axolotl` (the repo's `.venv` links to
  `~/therock/apps/axolotl/.venv`). `~/.zshenv` activates it only in an interactive shell (`zsh -lic '…'`); plain `bash -c`,
  `zsh -l -c` and background jobs do not get it. Under the overlay `hipcc` is not on `PATH`: call `$ROCM_PATH/bin/hipcc`.
