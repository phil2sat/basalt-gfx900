# Models

A model is one `.basalt` file, mixture-of-experts or dense. The server reads the architecture from the
file and picks the chat format, tool syntax and thinking switch. Several models can share one address ([router](../configuration/models.md)). What each model supports:

| | Qwen3.8-Flash-Next | DeepSeek-V4.1-Flash | Qwen3.8-27B | Hy4-flash | Inkling 2 Mini | ERNIE-5.5-Flash | Muse Glimmer 1.5 30B |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Architecture id | `qwen4exp` | `deepseek41` | `qwen35` | `hy4flash` | `inkling2` | `ernie55` | `museglimmer` (GGUF `muse-glimmer`) |
| Packs | default `Qwen3.8-FN-NVFP4-DQ6_K`, [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt) | default `DeepSeek-V4.1-Flash-1017-UD-IQ1_M`, [Hugging Face](https://huggingface.co/jesdga/DeepSeek-V4.1-Flash-1017-Basalt) | `Qwen3.8-27B-QUASAR-NVFP4`, [Hugging Face](https://huggingface.co/jesdga/Qwen3.8-27B-Basalt), built from QUASAR's checkpoint ([model file](../model-file.md#qwen38-27b-pack)) | `Hy4-flash-NVFP4`, [Hugging Face](https://huggingface.co/jesdga/Hy4-flash-Basalt), built from Tencent's BF16 checkpoint ([model file](../model-file.md#hy4-flash-nvfp4-pack)) | `Inkling-2-Mini-NVFP4-MX8`, [Hugging Face](https://huggingface.co/jesdga/Inkling-2-Mini-Basalt), built from the official release ([guide](inkling2.md#pack)) | `ERNIE-5.5-Flash-Preview-MXFP4`, [Hugging Face](https://huggingface.co/florian862-art/ERNIE-5.5-Flash-Preview-Basalt), built from Baidu's official release ([guide](ernie55.md#pack)) | `Amuse-Glummer-30B-v1h-Q3_K_M`, from BeaverAI's llama.cpp GGUF ([guide](museglimmer.md#pack)) |
| Layers, experts | 48 (36 GDN, 12 QSA); 512 per layer, top-10 | 40; 384 per layer, top-6, plus one shared | 64 (48 GDN, 16 gated attention); dense | 42 (12 sparse MLA with an indexer, 30 sliding-window); layer 0 dense, then 512 per layer, top-16, plus one shared | 24 visited 48 times a token (a core of 12 run three times; 4 full attention, 20 sliding-window); 128 per layer, top-8 | 43 (37 HCA, 6 sparse MLA-DSA with an indexer); layer 0 dense, then 512 per layer, top-10, plus one shared | 52 (39 sliding-window with RoPE, 13 global NoPE); dense |
| Context | default 8,192; `--max-context` sets it | default 8,192; `--max-context` sets it, 1,024 to 1,048,576 | default 8,192; `--max-context` sets it, up to 262,144, past it with `--rope-scaling yarn` | default 8,192; `--max-context` sets it, up to 1,048,576 | default 8,192; `--max-context` sets it, up to 1,048,576 | default 8,192; `--max-context` sets it, 1,024 to 1,048,576 | default 32,768; `--max-context` sets it, up to 1,048,576 |
| Drafting | MTP drafter in the pack, on; `--spec` default 8 | DSpark drafter in the pack, on; `--spec` default 6 | DFlash 2 block drafter in the pack (else the MTP layer), on; `--spec` default 16 | DFly2 block drafter in the pack, on; `--spec` default 6 | DSpark drafter in the pack, on; `--spec` default 8 | DSpark drafter in the pack, on; `--spec` default 8 | none in this build (DFlash 2 not packed) |
| Chat, tools, thinking | yes; `<tool_call>` tools | yes; DSML tools | yes; `<tool_call>` tools | yes; `<tool_calls>` tools | yes; JSON tool calls | yes; `<ernie:tool_call>` XML tools | yes; ATEM `<atem:function_calls>` tools |
| Reasoning effort | `none`, `low`, `medium`, `high`, `max` (`high` = `max`); a number is refused | `none`, `low` (50), `medium` and `high` (75), `max` (100), or 1 to 100 | as Flash-Next | `none`, `low`, `medium`, `high`, `max` (all but `none` and `max` are `high`); a number is refused | `none`, `minimal`, `low`, `medium`, `high`, `xhigh`, `max`, or 1 to 100 | `none`, `low`, `medium`, `high`, `max` (`high` = `max`); a number is refused | `low`, `medium`, `high`, `xhigh`; a number is refused |
| Images | `--vision dynamic`, a GPU number or `cpu` | `--vision dynamic` only | `--vision dynamic` | `--vision dynamic` only | `--vision dynamic` only | no (text-only preview) | no (text only) |
| Video | with images, and FFmpeg on the machine ([video](../running.md#video)) | no | with images, and FFmpeg on the machine | no | no | no | no |
| `--kv` | fp16 (default), int8, q4_0, k8v4 | fp8 (default: FP8 window, FP4 compressed rows), fp16 | fp16 (default), int8, nvfp4 | fp16 (default), fp8 | fp16 (default), fp8 | fp8 (default: compressed HCA, FP8 MLA-DSA, MXFP4 indexer), fp16 | fp16 (default) |
| `gpu-mode peer` | up to 4 cards: experts and prompt layers | up to 5 cards: experts | 2 cards: the last layers of long prompts | up to 4 cards: experts | 2 cards: the experts that spill from the main card | up to 4 cards: experts, a block of layers each | refused (dense) |
| `gpu-mode split` | up to 8 cards | refused | 2 cards | refused | 2 cards | refused | refused (this build) |
| Cards by default | the main card alone | the main card alone | the main card alone | the main card alone | the main card, experts in RAM when the context needs their room | the main card alone | the main card alone |
| Parallel slots | yes; each slot drafts | yes; each slot drafts | yes; each slot drafts | not measured | not measured | sequential (1 slot per pass) | sequential (1 slot) |
| Lossy flags | `--relaxed-drafting`, `--route-prior`, `--route-tail-skip` (off) | none | none | none | none | `--route-prior`, `--route-tail-skip` (off) | none |
| Prompt skip | no | yes (`--no-prompt-skip` turns it off) | no | no | no | no | no |
| Idle sleep, wake | yes (Linux) | yes (Linux); a second-card sleep may be refused | no | yes (Linux) | yes (Linux) | yes (Linux); a second-card sleep may be refused | no |
| `basalt-bench --quality` | yes | yes, one row per window | yes | yes | yes | yes | not measured yet |
| Guide | [guide](qwen38-flash-next.md) | [guide](deepseek41.md) | [guide](qwen38-27b.md) | [guide](hy4-flash.md) | [guide](inkling2.md) | [guide](ernie55.md) | [guide](museglimmer.md) |
| Precision | [precision](../precision/qwen38-flash-next.md) | [precision](../precision/deepseek41.md) | [precision](../precision/qwen38-27b.md) | [precision](../precision/hy4-flash.md) | [precision](../precision/inkling2.md) | [precision](../precision/ernie55.md) | not measured yet |

### Qwen4-35B-A3B from a GGUF (AMD `gfx900`)

Qwen4-35B-A3B is the smaller member of the `qwen4exp` architecture and the block shape the AMD `gfx900` build is sized for:
40 layers (30 GDN + 10 QSA, every 4th layer full attention), 256 routed experts top-8 of width 512, `n_embd` 2048, 16 query /
2 KV heads × 256, hyper-connection multiplicity 4 with low rank 256, vocabulary 248 320, and the PLE (n-gram) table streamed
from the SSD. Any llama.cpp-style GGUF of it (Q8_0, IQ3_XXS, …) converts with `tools/convert/convert.py --gguf … --ple
… --mmproj … --compat-bf16`; the drafter comes from the GGUF's own next-n block. Pack layout, the `gfx900` build and the
measurements: [the `.basalt` file](../model-file.md#qwen4-pack-from-a-gguf-and-the-amd-gfx900-path) and
[ROCm / gfx900](../rocm-gfx900.md).
