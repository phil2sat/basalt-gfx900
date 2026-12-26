# Building and testing

The build commands are in the [README](../README.md). This branch builds only on Linux x86-64 for AMD GFX900.

## What is in the repository

- `src/`, `include/`: the engine (`basalt`, `basalt-bench`, `basalt-probe`, `basalt-vision`).
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converter (`tools/convert/convert.py`), the `.basalt` reader (`model_file.py`), the quality gate (`ppl_gate.py`), the
  greedy-identity check and the tokenizer.
- `tests/`: parity and unit tests. `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

The build fetches nothing. The ggml and llama.cpp parts Basalt uses (quantization formats, CPU dot products, MMQ) are in `src/` and
`include/basalt/ggml/`, under the MIT licence in `THIRD_PARTY_LICENSES`.

## AMD GFX900 (MI25 / Radeon Pro WX 9100) — ROCm 10.2 / HIP

Use the same TheRock SDK installed by [phil2sat/triton-gfx900](https://github.com/phil2sat/triton-gfx900). Activate it before configuring so CMake uses the matching HIP compiler, headers, hipBLAS and device libraries.

**Activate the `axolotl` overlay, not the base environment**: `~/therock/activate` alone selects `~/therock/.venv`, while the
repository's `.venv` (the converter and the Python server) is a link to `~/therock/apps/axolotl/.venv`, whose `.pth` exposes the
base packages. On this machine every login shell already runs `source "$THEROCK_ROOT/activate" axolotl` (`~/.zshenv`); a
non-login shell (`bash -c`, a script, a build job) must do it itself:

```sh
source ~/therock/activate axolotl
cmake --preset gfx900
cmake --build --preset gfx900 --parallel "$(nproc)"
```

`~/therock/activate` prints which environment it chose (`Activated application overlay: axolotl`, `Overlay Python: …`) and
exports `ROCM_PATH`, `THEROCK_ROOT`, `THEROCK_APP`, `AXOLOTL_ROOT` and `PYTORCH_ROCM_ARCH=gfx900`.

`~/.zshenv` activates the overlay only in an **interactive** shell (`[[ -o interactive ]]`): a terminal is ready as it is, and
an interactive login shell is `zsh -lic '…'`. A non-interactive shell — `bash -c '…'`, `zsh -l -c '…'`, a build job, a
script — gets none of it and must `source ~/therock/activate axolotl` itself. Under the overlay `ROCM_PATH` is set but
`hipcc` is not on `PATH` (CMake finds it through `ROCM_PATH`); an ad-hoc compile calls `$ROCM_PATH/bin/hipcc`.

The preset writes to `build-gfx900/`, targets `gfx900`, and builds the `qwen4exp` and `mistral5` adapters plus `basalt-vision`. The equivalent explicit configure is:

```sh
cmake -S . -B build-gfx900 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DBASALT_BACKEND=HIP \
  -DBASALT_HIP_ARCH=gfx900 \
  -DBASALT_MODELS="qwen4exp;mistral5" \
  -DBASALT_ROCM_PATH="$ROCM_PATH"
cmake --build build-gfx900 --parallel "$(nproc)"
```

Requirements: Linux x86-64, an AVX2-capable host CPU, one AMD GFX900 GPU, the AMDGPU kernel driver, and the activated TheRock ROCm 10.2 environment. CUDA, Windows, Arm64 and other GPU targets are not supported.

Parity tests for this target (`-DBUILD_TESTING=ON`):

```sh
cmake -S . -B build-gfx900 -G Ninja -DBUILD_TESTING=ON
cmake --build build-gfx900 --parallel "$(nproc)"
ctest --test-dir build-gfx900 --output-on-failure
```

Building, converting a GGUF, runtime configuration, measured performance and GFX900 limitations:
**[ROCm / GFX900](rocm-gfx900.md)**.

`-DWERROR=ON` treats project C++ and HIP warnings as errors.
 
## Supported model adapters

Only two model adapters are available in this branch:

| Model | Id |
| --- | --- |
| Qwen4Exp / Qwen4-Flash-Next | `qwen4exp` |
| Mistral 5 | `mistral5` |

Both are selected by default. You can build one explicitly with `-DBASALT_MODELS=qwen4exp` or `-DBASALT_MODELS=mistral5`. Any other model id is rejected during CMake configuration.

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run `ctest --test-dir build`.

- Kernel parity tests need the GPU. `expert_parity` and `pool_test` use a synthetic fixture; `--file experts.bin` checks real blobs.
- Server tests: `python -m unittest discover -s serve/tests -t .` after `pip install -r requirements-test.txt`.
- Tokenizer parity: register `tokenizer_parity` with `-DBASALT_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

`basalt-bench` reads its prompts from `data/bench` (run from the repository root, or pass `--fixtures DIR`).
