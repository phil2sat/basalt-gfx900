<p align="center"><picture><source media="(prefers-color-scheme: dark)" srcset="assets/basalt-lockup-dark.png"><img src="assets/basalt-lockup-light.png" alt="Basalt" width="480"></picture></p>

Basalt is a local inference engine for AMD **GFX900 / Vega 10** GPUs. This branch supports only the `gfx900` accelerator through **native HIP/ROCm 10.2**. The build, runtime, kernel dispatch and release pipeline are restricted to one AMD GPU architecture. NVIDIA GPUs, CUDA toolkits, RDNA targets and multi-GPU execution are not supported.

The supported model adapters in this branch are **Qwen4Exp** (`qwen4exp`) and **Mistral 5** (`mistral5`). The server exposes the OpenAI and Anthropic APIs. Details: [ROCm / GFX900](docs/rocm-gfx900.md).

<p align="center"><img src="docs/img/frontend.gif" alt="The Basalt web UI while a reply streams" width="720"></p>

**Help wanted:** spare Blackwell compute for testing? See [Contributing](CONTRIBUTING.md#other-ways-to-help).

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
source ~/therock/activate
cmake --preset gfx900
cmake --build --preset gfx900 --parallel "$(nproc)"
```

The preset builds both supported model adapters (`qwen4exp` and `mistral5`) and `basalt-vision`. It obtains the HIP compiler and SDK from the activated `ROCM_PATH`; no CUDA installation or other GPU architecture is queried.

```json
{
  "version": 2,
  "models": [{ "model": "models/Qwen3.8-FN-NVFP4-DQ6_K.basalt", "gpu": "0,1", "gpu-mode": "peer", "kv": "int8" }],
  "engine": { "resident-experts": true },
  "server": { "port": 8080 }
}
```

```sh
bin/basalt serve --config basalt_config.json
```

The server listens on 127.0.0.1. Every setting: [configuration](docs/configuration/index.md). More examples:
[example configurations](docs/configuration/examples.md).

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

## Models

| | Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash | Qwen3.8-27B | Hy4-flash | Inkling 2 Mini | ERNIE-5.5-Flash |
|---|---|---|---|---|---|---|
| Packs | default `Qwen3.8-FN-NVFP4-DQ6_K`, [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | default `DeepSeek-V4.1-Flash-1017-UD-IQ1_M`, [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) | `Qwen3.8-27B-QUASAR-NVFP4`, [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt) | `Hy4-flash-NVFP4`, [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt) | `Inkling-2-Mini-NVFP4-MX8`, [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt) | `ERNIE-5.5-Flash-Preview-MXFP4`, [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt) |
| Context | up to 262,144 (longer with YaRN) | up to 1,048,576 | up to 262,144 | up to 1,048,576 | up to 1,048,576 | up to 1,048,576 |
| Drafting | MTP, on by default | DSpark, on by default | DFlash 2, on by default | DFly2, on by default | DSpark, on by default | DSpark, on by default |
| Images | yes | yes | yes | yes | yes | no |
| Documents (PDF, text) | yes | yes | yes | yes | yes | yes |
| Guide | [guide](docs/models/qwen38-flash-next.md) | [guide](docs/models/deepseek41.md) | [guide](docs/models/qwen38-27b.md) | [guide](docs/models/hy4-flash.md) | [guide](docs/models/inkling2.md) | [guide](docs/models/ernie55.md) |
| Precision | [precision](docs/precision/qwen38-flash-next.md) | [precision](docs/precision/deepseek41.md) | [precision](docs/precision/qwen38-27b.md) | [precision](docs/precision/hy4-flash.md) | [precision](docs/precision/inkling2.md) | [precision](docs/precision/ernie55.md) |

All models compared, with each one's context limit, flags and cards: [models](docs/models/index.md).

## Video

Qwen3.8-Flash-Next and Qwen3.8-27B read video; DeepSeek, Hy4-flash, Inkling 2 Mini and ERNIE-5.5-Flash do not. A video is named like an image in a chat message, and needs
`--vision` and FFmpeg on the machine. Flash-Next decodes frames on the GPU with NVDEC; the 27B decodes them on the CPU.
How a request names a video, and the limits: [video](docs/running.md#video).

## Documentation

- **Run:** [running](docs/running.md), [configuration](docs/configuration/index.md), [models and the router](docs/configuration/models.md),
  [sampling](docs/configuration/sampling.md), [image sources](docs/configuration/image-sources.md),
  [documents](docs/configuration/documents.md),
  [diagnostics](docs/configuration/diagnostics.md), [basalt-probe](docs/probe.md), [platforms](docs/platforms.md).
- **Models:** [models](docs/models/index.md), [Flash-Next](docs/models/qwen38-flash-next.md), [DeepSeek](docs/models/deepseek41.md),
  [Qwen3.8-27B](docs/models/qwen38-27b.md), [Hy4-flash](docs/models/hy4-flash.md), [Inkling 2 Mini](docs/models/inkling2.md),
  [ERNIE-5.5-Flash](docs/models/ernie55.md),
  [the `.basalt` file](docs/model-file.md), [file format changes](docs/basalt-file-changelog.md).
- **Quality:** [precision](docs/precision/index.md), [method](docs/precision/quality.md).
- **Build and develop:** [building](docs/building.md), [adding a model](docs/adding-a-model.md), [community runs](docs/community.md),
  [changelog](docs/changelog/index.md), [contributing](CONTRIBUTING.md).
- **AMD ROCm / HIP:** [`gfx900` (Vega 10) — this fork](docs/rocm-gfx900.md).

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
