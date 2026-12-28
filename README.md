<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt is a local inference engine for AMD **GFX900 / Vega 10** GPUs. This branch supports only the `gfx900` accelerator through **native HIP/ROCm 10.2**. The build, runtime, kernel dispatch and release pipeline are restricted to one AMD GPU architecture. NVIDIA GPUs, CUDA toolkits and RDNA targets are not supported. Multi-GPU stays in the tree: a second GFX900 card can take the peer expert tier, a layer split (incl. the GDN mixer split by key head) or a vocabulary head split.

The supported model adapters in this branch are **Qwen4Exp** (`qwen4exp`), **Mistral 5** (`mistral5`) and **Muse Glimmer 1.5 30B** (`museglimmer`, from a llama.cpp `muse-glimmer` GGUF). Muse text inference is supported; its converter can package the optional vision projector, but Muse-specific image inference is not ready yet. See [Muse Glimmer](docs/models/museglimmer.md). The server exposes the OpenAI and Anthropic APIs. Details: [ROCm / GFX900](docs/rocm-gfx900.md).

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare GFX900 hardware for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

Questions, help or just hanging out: join the [Discord](https://discord.gg/HMakYWw9G6).

<p align="center">
  <a href="https://github.com/sponsors/jesdga95"><img src="assets/donate/github.svg" height="44" alt="Sponsor on GitHub"></a>
  <a href="https://ko-fi.com/jesdga"><img src="assets/donate/kofi.svg" height="44" alt="Support on Ko-fi"></a>
  <a href="https://paypal.me/jesdga"><img src="assets/donate/paypal.svg" height="44" alt="Donate on PayPal"></a>
</p>

## Requirements

- Linux x86-64 with an AVX2-capable CPU.
- One AMD GFX900 / Vega 10 GPU (MI25 or Radeon Pro WX 9100), with the AMDGPU kernel driver and `/dev/kfd` access.
- TheRock ROCm/HIP 10.2 SDK installed by [phil2sat/triton-gfx900](https://github.com/phil2sat/triton-gfx900) under `~/therock`.
- CMake 3.24+, Ninja, GCC, Python 3.12 and enough system RAM for the experts that do not fit in VRAM.
- **No CUDA toolkit, NVIDIA runtime or non-GFX900 GPU is used or supported.**

## Quick start

Activate the same ROCm 10.2 environment used by the Triton stack, then configure and build the GFX900 target:

```sh
git clone https://github.com/phil2sat/basalt-gfx900.git
cd basalt-gfx900
source ~/therock/activate axolotl   # the TheRock overlay the repo's .venv links to (~/.zshenv does it for login shells)
cmake --preset gfx900
cmake --build --preset gfx900 --parallel "$(nproc)"
```

The preset builds the `qwen4exp` and `museglimmer` adapters and `basalt-vision`. It obtains the HIP compiler and SDK from the activated `ROCM_PATH`; no CUDA installation or other GPU architecture is queried.



## AMD Radeon (ROCm / HIP, `gfx900`)

The `gfx900` preset builds the HIP backend for one AMD Vega 10 card using the TheRock ROCm 10.2 SDK. It builds both supported adapters: `qwen4exp` (Qwen4 / Flash-Next) and `mistral5`.

```sh
cmake --preset gfx900
cmake --build --preset gfx900 -j"$(nproc)"     # bin/basalt, bin/basalt-vision
```

Convert a GGUF (shard 1; the PLE table comes from its own GGUF, the vision projector from the mmproj file):

```sh
.venv/bin/python tools/convert/convert.py \
  --gguf MODEL-00001-of-00002.gguf --ple PLE-BF16.gguf --mmproj mmproj-BF16.gguf \
  --compat-bf16 --out MODEL.basalt
```

`basalt_config.json` for it (16-bit KV is **BF16** on this card — fp16 overflows; `"vision": "dynamic"` encodes images
on the GPU inside the engine, borrowing expert-cache slots only while it encodes — `prefill` has to be 2048 for that;
`"0"` is a sidecar on the card, `"cpu"` is the host):

```json
{
  "version": 2,
  "models": [{ "model": "MODEL.basalt", "alias": "qwen4", "gpu": "0", "max-context": 65536, "kv": "bf16", "vision": "dynamic" }],
  "engine": { "expert-cache": "auto", "prefill": 2048, "spec": 2 },
  "server": { "host": "0.0.0.0", "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

What works, what is refused, the expert tiers on a 16 GB card, MTP drafting, the prompt cache, the prefill breakdown and the measured numbers: **[docs/rocm-gfx900.md](docs/rocm-gfx900.md)**.

## Supported model adapters

| Architecture | Build identifier | GPU backend |
|---|---|---|
| Qwen4Exp / Qwen4-Flash-Next | `qwen4exp` | HIP on `gfx900` |
| Mistral 5 | `mistral5` | HIP on `gfx900` |
| Muse Glimmer 1.5 30B (dense, text) | `museglimmer` | HIP on `gfx900` |

## Video

Qwen4Exp accepts video input when `--vision` is enabled. On GFX900, FFmpeg decodes frames on the CPU and the HIP vision encoder processes the sampled frames on the GPU. No CUDA/NVDEC path is used.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [diagnostics](docs/configuration/diagnostics.md), [basalt-probe](docs/probe.md).
- **Supported model:** [Qwen4Exp / Flash-Next](docs/models/qwen38-flash-next.md), [conversion](docs/rocm-gfx900.md#2-packs-converting-a-gguf-for-gfx900).
- **Build:** [GFX900 ROCm/HIP guide](docs/rocm-gfx900.md), [building](docs/building.md), [contributing](CONTRIBUTING.md).

## Credits

- **Code:** [Strata](https://github.com/Niko1221/Strata), the project Basalt forks (MIT); [Infernix](https://github.com/Wallawalla47/Infernix)
  (Ian Ranson and contributors, Apache-2.0), whose kernels are adapted; [ggml and llama.cpp](https://github.com/ggml-org/llama.cpp)
  (MIT); and ideas from [NInfer](https://github.com/Neroued/ninfer). Licences: [THIRD_PARTY_LICENSES](THIRD_PARTY_LICENSES).
- **Models:** [Qwen](https://huggingface.co/Qwen), [DeepSeek](https://huggingface.co/deepseek-ai), [Tencent](https://huggingface.co/tencent) (Hy4-flash), Thinking Machines Lab (Inkling 2 Mini) and [Baidu](https://huggingface.co/baidu) (ERNIE-5.5-Flash), under the licences on their cards;
  [Unsloth](https://huggingface.co/unsloth)'s GGUFs; [NVIDIA](https://huggingface.co/nvidia)'s NVFP4 checkpoints;
  [QUASAR-QAT](https://huggingface.co/QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4)'s NVFP4 27B (Apache-2.0); [z-lab](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)'s DFlash 2 drafter.

Thank you to everyone who has [contributed](https://github.com/jesdga95/basalt/graphs/contributors) or
[sponsored](https://github.com/sponsors/jesdga95) the project.

## License

MIT, see [LICENSE](LICENSE).
