# Building and testing

The build commands are in the [README](../README.md). Windows: [platforms](platforms.md).

## What is in the repository

- `src/`, `include/`: the engine (`basalt`, `basalt-bench`, `basalt-probe`, `basalt-vision`).
- `serve/`: the Python server with the OpenAI and Anthropic API and the stats page.
- `tools/`: the converter (`tools/convert/convert.py`), the `.basalt` reader (`model_file.py`), the quality gate (`ppl_gate.py`), the
  greedy-identity check and the tokenizer.
- `tests/`: parity and unit tests. `data/`: expert profiles (`data/profiles`) and benchmark fixtures (`data/bench`).

The build fetches nothing. The ggml and llama.cpp parts Basalt uses (quantization formats, CPU dot products, MMQ) are in `src/` and
`include/basalt/ggml/`, under the MIT licence in `THIRD_PARTY_LICENSES`.

## AMD GFX900 (MI25 / Radeon Pro WX 9100) — ROCm / HIP

The repository includes a TheRock HIP preset for the single-GPU `gfx900` build. It uses the SDK path configured in the top-level
`CMakeLists.txt`, builds `qwen4exp` in Release mode, disables tests, and selects only the `basalt` target.

```sh
cmake --preset gfx900
cmake --build --preset gfx900 -j"$(nproc)"
```

The preset requires CMake 3.24 or newer. The configure preset writes to `build-gfx900/`; the build preset targets `basalt`
(`bin/basalt`, plus `bin/basalt-vision` from the same build). The equivalent explicit configure is `cmake -S . -B build-gfx900`;
the backend, architecture, model, SDK path, compiler, Release mode and test default are already set by the repository.

Requirements: AMD's TheRock HIP SDK (Clang HIP + hipBLAS), no CUDA, an x86-64 CPU with AVX2 for the expert pool. The HIP
backend defines `BASALT_HIP_GFX900=1` (GCN5 / wave64 compatibility paths). **`BASALT_HIP_ARCH=gfx900` supports only
`BASALT_MODELS=qwen4exp`**; any other model id stops the configure and says so (the `gfx1201` / RDNA4 target is for
`inkling2`, see [rocm-gfx1201](rocm-gfx1201.md)).

Parity tests for this target (`-DBUILD_TESTING=ON`):

```sh
cmake -S . -B build-gfx900 -DBUILD_TESTING=ON
cmake --build build-gfx900 -j8 --target gdn_parity gr_parity ple_parity qsa_parity hip_gfx900_compat
./build-gfx900/gdn_parity        # GDN prompt kernels vs the reference: 0 failures
```

Building, converting a GGUF, the configuration, the measured performance and what is refused on that card:
**[ROCm / gfx900](rocm-gfx900.md)**.

`-DWERROR=ON` makes project warnings errors (CI sets it on Linux).

## Building only some models

`-DBASALT_MODELS=<ids>` is a semicolon list of architecture ids, or `all`, which builds every model and follows the
models a later version adds. The option is required: a configure that leaves it out stops and says so. A model left out is not compiled at
all: its C++ and CUDA sources, its kernels and its tests are skipped, which is most of the build time for DeepSeek.

| Model | Id |
| --- | --- |
| Qwen3.8-Flash-Next | `qwen4exp` |
| DeepSeek-V4.1-Flash | `deepseek41` |
| Qwen3.8-27B | `qwen35` |
| Hy4-flash | `hy4flash` |
| Inkling 2 Mini | `inkling2` |
| ERNIE-5.5-Flash | `ernie55` |

```sh
cmake -S . -B build -DBASALT_MODELS=qwen4exp                  # Flash-Next only
cmake -S . -B build -DBASALT_MODELS=deepseek41                # DeepSeek only
cmake -S . -B build -DBASALT_MODELS=qwen35                    # the 27B only
cmake -S . -B build -DBASALT_MODELS=hy4flash                  # Hy4-flash only
cmake -S . -B build -DBASALT_MODELS=inkling2                  # Inkling 2 Mini only
cmake -S . -B build -DBASALT_MODELS=ernie55                   # ERNIE-5.5-Flash only
cmake -S . -B build "-DBASALT_MODELS=qwen4exp;deepseek41"     # two of them; quote the semicolon
```

An unknown id, an empty value or no value stops the configure and names the valid ids. A pack of a model the build left out fails at load with
`architecture is 'deepseek41', a Basalt model this build left out (built with BASALT_MODELS=qwen4exp); rebuild with cmake
-DBASALT_MODELS="qwen4exp;deepseek41;qwen35" to load it`. The value is kept in the build folder's cache: to change it, pass the option again (`-DBASALT_MODELS=all` goes back to every
model).

## Tests

Configure with `-DBUILD_TESTING=ON`, build, and run `ctest --test-dir build`.

- Kernel parity tests need the GPU. `expert_parity` and `pool_test` use a synthetic fixture; `--file experts.bin` checks real blobs.
- Server tests: `python -m unittest discover -s serve/tests -t .` after `pip install -r requirements-test.txt`.
- Tokenizer parity: register `tokenizer_parity` with `-DBASALT_TOKENIZER_DIR=<a pack's tokenizer/ directory>`.

`basalt-bench` reads its prompts from `data/bench` (run from the repository root, or pass `--fixtures DIR`).
