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

- NVIDIA formats are forbidden: do not add NVFP4, NVFP8, or any NVFP* type, metadata, converter, test, decoder, CPU path, or HIP path. Do not retain them as generic GGML formats.
- GFX900 has no WMMA. Do not add WMMA intrinsics, tensor-core code, SM120/Blackwell kernels, RDNA/GFX12 specializations, or architecture compatibility paths.
- The only supported platform is Linux x86-64 on AMD GFX900 through native HIP/ROCm. Windows, ARM, CUDA, NVIDIA, and other GPU targets are out of scope.

- Qwen4Exp already runs. Treat its current output, weight layouts, quantization behavior, launch geometry, state layout, and memory behavior as the regression reference.
- Refactoring must not intentionally change Qwen4Exp mathematics or numerical ordering. A required numerical change needs an explicit parity result and a separate explanation.
- GFX900 is physically wave64. Any existing logical wave32 behavior must be retained deliberately and tested; replacing CUDA-style shuffle names with similarly named HIP operations is not sufficient by itself.
- Shared code must not depend on a model. A model must not depend on another model.
- A shared quant format or genuinely common operation has one implementation. Model-specific algorithms remain in the model.
- Keep translation units and headers focused. Split files when responsibilities are independent; avoid oversized implementation files and broad umbrella headers.
- Read existing implementations, callers, build definitions, and tests before moving code. Do not duplicate a working implementation merely to create a cleaner-looking directory.

## HIP runtime status handling

- Never discard a `hipError_t` return value. Every HIP runtime call must be checked through the existing error path (`ck`, an explicit status branch, or `hip_check_log` for best-effort cleanup).
- Device-scope guards must check both `hipGetDevice` and `hipSetDevice`. The constructor reports failures; the destructor logs restoration failures without throwing.
- Do not simplify checked device switching into bare `hipSetDevice(...)` calls. Before committing shared HIP changes, inspect the diff for unchecked HIP calls and compare with existing fixes.
- Treat `-Wunused-result` and related `nodiscard` diagnostics as defects to eliminate, not harmless build noise.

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

**`bin/basalt` und `bin/basalt-vision` sind zwei getrennte Ziele.** Aenderungen unter `src/vision/` landen in
`basalt-vision` (Tool, `tools/vision`), der Serve-Pfad laeuft aber im `basalt`-Target. Wer nur `--target
basalt-vision` baut, misst im Tool die neuen Kernels und im Serve/Engine-Pfad die alten (hier: 7,8 s gegen 70 s
fuer dasselbe Bild). Nach jeder Aenderung an `src/vision/`, geteilten Kernels oder `src/models/*/decode`: **beide
Ziele bauen** (`--target basalt basalt-vision`) oder gleich den ganzen Baum.

## Local machine (phawk-pc): paths, shell, what trips you up

**The repo is `/models/basalt-gfx900` and nothing else.** `/home/phil2sat/basalt-gfx900` is a symlink to it (a
stale second checkout used to live there and made `./bin/basalt` pick an old binary). Always call the binary by its
absolute path `/models/basalt-gfx900/bin/basalt`.

**Shell: `zsh -lic '…'` for anything that needs the Python overlay** (converter, `serve.server`, `hfget`). Plain
`bash -c`, `zsh -l -c` and background jobs do not get it (`ModuleNotFoundError: regex`, no `hfget`). The repo's
`.venv/bin/python` works without the overlay for the `serve` package. Builds: `zsh -lc` with
`source ~/therock/activate axolotl`.

- Build: `source ~/therock/activate axolotl && cmake --build build-gfx900 --target basalt -j$(nproc)` (~2–4 min,
  ccache). **Unload the model first**: `curl -s -X POST http://192.168.1.100:12434/api/models/unload/museglimmer`.
- Run standalone HIP probes: `$ROCM/bin/amdclang++ -x hip --rocm-path=$ROCM --hip-device-lib-path=$ROCM/lib/llvm/amdgcn/bitcode
  -O3 -DNDEBUG --offload-arch=gfx900 -std=c++17 -I include X.cu -x none -o X <archives>.a -L$ROCM/lib` with
  `ROCM=~/therock/.venv/lib/python3.12/site-packages/_rocm_sdk_devel`; `-x none` before the `.a` files or clang parses
  them as source. At run time `LD_LIBRARY_PATH=$ROCM/lib:$ROCM/../_rocm_sdk_core/lib`. No `hipcc` on PATH. **`rocprofv3` 1.4.2 is available** as `~/therock/.venv/bin/rocprofv3`
  (on PATH in `zsh -lic`), plus `amd-smi` in `_rocm_sdk_devel/bin`; `rocprof` itself does not exist.
- Downloads: `zsh -lic 'hfget <url>'` (`hfget` is a zsh function in `~/.zshrc`: aria2c with `$HF_TOKEN`).

**Files (all under `/models/museglimmer/`)**
- `Amuse-Glummer-30B-v1h-Q3_K_M.basalt` — the pack (18.122 GiB; sections `tokenizer/*`, `dense`, `dense.index`,
  `gguf` 12.73 GiB, `vision/mmproj` 3.585 GiB, `vision/text_vocab`, `dflash/gguf` 1.755 GiB, `meta`).
- `Amuse-Glummer-30B-v1h-Q3_K_M.gguf` — the same target as a GGUF, arch `museglimmer` (what basalt reads).
- `Amuse-Glummer-30B-v1h-Q3_K_M.muse-glimmer-arch.gguf.orig` — the pre-rename copy, arch `muse-glimmer`; **llama.cpp
  needs this one** (its arch table has `muse-glimmer`, not `museglimmer`).
- `Muse-Glimmer-1.5-30B.mmproj-f16.gguf`, `dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` (the DFlash-2 assistant).
- `basalt_config.json` — what llama-swap serves (`engine`: prefill 512, spec 2, spec-draft-p-min 0.6).
- llama-swap: `http://192.168.1.100:12434` (`/v1/chat/completions`, model id `museglimmer`,
  `/api/models/unload/museglimmer`), config `/etc/llama-swap/config.yaml`; engine log
  `/var/lib/llama-swap/.cache/basalt/<hash>/engine.log` (read with `sudo -n`).
- llama.cpp reference: `/home/phil2sat/llama.cpp` (ROCm; supports `dflash`/`draft-dflash2`, needs
  `-fa on -c 1024 -ngl 99 --fit off` and the `.orig` GGUF). `/models/llama.cpp` is a Vulkan build and dies with
  `ErrorDeviceLost` on this card. In the `/home` tree the drafter's block lines are logged as
  `dflash2 block pos0=… anchor=… drafted: …` and `dflash2 prompt N=…: <ids>` (patched for debugging).

**How to drive `basalt --serve` on stdin (no llama-swap)**: it prints `READY` **once** at start, then takes
`GEN <n> [key=value …] <comma ids>` → one `T <id>` line per token, then a `DONE <n> <prompt> <prefill_ms> <gen_ms>
length <accepted> <drafted> …` line; `QUIT` at the end. Do **not** wait for another `READY` between `GEN`s (that
deadlocks). Sampling keys go on the `GEN` line: `GEN 200 temperature=0.7 seed=47 …` — there is no `--temp` option.
Useful flags: `--spec N` (window rows, anchor included), `--spec-draft-n-max N` (sets window N+1),
`--spec-draft-sampling greedy|probabilistic`, `--spec-draft-p-min P`, `--draft-log FILE` (W/D/V records),
`--decode-timing`, `--profile`, `--exp name=value`.

**Numbers that explain most of the timing**
- Card: WX 9100 / gfx900, 64 CU, 15.98 GiB, measured peaks **fp32 17.5 TFLOP/s, packed fp16 (`__hfma2`) 38.2
  TFLOP/s, VRAM read 408 GB/s**; the core clock moves between 852 and 1269 MHz, so micro-benchmarks scatter ±30 %
  — compare end-to-end (`--decode-timing`, tok/s) only.
- **gfx900 has no `V_DOT4`/`V_DOT2`**: an int8 dot is 4 × `v_mul_i32_i24` (quarter-rate pipe) + 2 adds → the mmq
  int8 path tops out near 3.1 TFLOP/s (measured 1.74 = 28.6 tok/s prefill). 100 tok/s prefill needs 6 TFLOP/s
  (34 % of fp32 peak, 16 % of packed fp16 peak) via a dequant-in-registers GEMM.
- Limits in the kernels: `native_quantize_q8_1` ncols ≤ 320; `native_mmvq` ncols ≤ 8 (dispatch);
  `mmq` at J≈8 (verify) is slow (~37 GB/s), so verify uses MMQ only from T ≥ 6.
- Prefill 171 tokens: 5.99 s (28.6 tok/s). Decode: 6.0–6.3 tok/s without spec, 6.6 (`spec 2, p-min 0.6`),
  7.6 (`--spec-draft-n-max 3` probabilistic, p-min 0). VRAM: ~14.96 GB loaded, ~610–640 MiB free; verify window
  8.6 MiB per row, DFlash sequence state 136.39 MiB; only one model fits.
- Branches: `museglimmer` = known-good; `museglimmer-q3k-planes` = Q3_K four-plane experiment (decode 6.3→7.9,
  prefill 28.6→11.5 — not a net win).

**Code traps already paid for** (do not re-introduce): `serve::Context context{…}` in `load/dispatch.cpp` shadowed
the load context (`.dflash = context.dflash` read the new member → `nullptr`); `read_windows` must run
`ingest_verify_taps` + `encode_prefill_chunk` after `commit`; the selector lattice needs two launches (top-k, then
scores — row r read row r-1's candidates from another block); the block attention masks the sliding window per
query row (`pos0+row-window+1`), `block_uniform` is DSpark-only; pack `meta.gguf_kv` arrays keep only 64 items
(`Json::kJsonArrayKeep`) with the real length in `count`; GGUF shapes are padded to four dims (trim trailing 1s);
selector `logit_scale`/`softcap` come from the draft GGUF (absent → none); conv coefficients are
`[side][tap][group]`; `--reasoning-budget-tokens` in `basalt_config.json`'s `server` block stops the server from
starting.
