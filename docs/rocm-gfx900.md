# ROCm / HIP on `gfx900` (Vega 10: MI25, Radeon Pro WX 9100)

This fork runs Basalt's **Qwen4 (`qwen4exp`) architecture** — Qwen4-35B-A3B and the Flash-Next family — on an
**AMD `gfx900` / Vega 10** card through AMD's HIP (TheRock SDK), with no NVIDIA runtime at all.

The reference machine these numbers come from:

| | |
|---|---|
| GPU | AMD Radeon Pro WX 9100 (`gfx900`, Vega 10 / GCN5, **wave64**, no matrix cores, no fp16 fast-math pairs for the engine's kernels, 16 GB HBM2) |
| CPU | 8 cores, **AVX2 only** (no AVX-512) |
| RAM | 32 GB, headless |
| Model | `Qwen4-35B-A3B`: 40 layers (30 GDN + 10 QSA, every 4th layer full attention), 256 routed experts top-8, `n_embd` 2048, expert width 512, 16 query heads / 2 KV heads × 256, hyper-connection multiplicity 4 with low rank 256, vocabulary 248 320, per-layer-embedding (PLE / n-gram) table of 20.5 G values streamed from the SSD |

What it does today, measured on that machine (both packs in this document):

| | IQ3_XXS pack (55.1 GiB, experts 11.3 GiB) | Q8_0 pack (75.7 GiB, experts 31.9 GiB) |
|---|---|---|
| Start: weights + expert tiers | 20 s VRAM (14.1 GiB) + 47 s RAM (21.8 GiB) | same |
| Decode, short prompt (`--spec 2`, MTP) | 22–35 token/s | **33–35 token/s** (84 % drafts accepted, 2.3 tokens per window) |
| Prefill, 959-token prompt | 130–140 token/s | **234 token/s** |
| Long prompt TTFT (5 555 tokens, Q8_0) | — | 41 s (the prompt read), 0 reused at the time; 2 258 of 3 083 reused after the checkpoint fix |
| Vision (image encoder) | **GPU**: `"vision": "dynamic"` encodes in the engine, borrowing 284 expert-cache slots for ~1 s per image and giving them back (no VRAM held between images); `"vision": "0"` runs a sidecar on the card (421 ms/image, 1.7 GiB held); `"cpu"` 6.8 s/image, no VRAM | same |

---

## 1. Requirements and build

### 1.1 Toolchain

- AMD's **TheRock** HIP SDK (this repository's preset points at
  `/home/phil2sat/therock/.venv/lib/python3.12/site-packages/_rocm_sdk_devel`, override with `-DCMAKE_HIP_COMPILER` /
  `-DCMAKE_PREFIX_PATH` / `-DBASALT_ROCM_PATH`).
- **hipBLAS** (`hipblasCreate`, `hipblasSgemm`) — used by the prompt path's BF16/FP16 products
  ([GEMM](#43-prompt-gemm-dense-projections)).
- CMake 3.24+, Python 3.10+ with `requirements.txt` in `.venv` (the converter and the Python server).
- **No CUDA** is required or used. Everything NVIDIA-only is either absent from a `gfx900` build or refuses at load
  with a message (see [§7](#7-what-is-refused-and-why)).

### 1.2 Configure and build (preset)

The repository carries a `gfx900` preset (`CMakePresets.json`): Release, HIP backend, `BASALT_HIP_ARCH=gfx900`,
`BASALT_MODELS=qwen4exp;mistral5`, tests off, targets `basalt` and `basalt-vision`.

```sh
source ~/therock/activate axolotl   # the overlay: the repo's .venv is ~/therock/apps/axolotl/.venv; ~/.zshenv does it for login shells
cmake --preset gfx900
cmake --build --preset gfx900 --parallel "$(nproc)"
```

The equivalent explicit configure is `cmake -S . -B build-gfx900` (the preset's cache variables are the same).
`ccache` makes the rebuilds fast; `make -C build-gfx900 -j8 basalt` is the quick iteration loop after the first
configure.

Notes:

- `BASALT_HIP_ARCH=gfx900` supports only **`BASALT_MODELS=qwen4exp;mistral5`**. Both are enabled by the preset; any other model id is rejected during configure.
- The `gfx900` target executes GCN5 Wave64. The 32-lane logical warp the sources are written in is mapped onto the two halves of the wave (`include/basalt/kernels/wave32.hpp`: width-32 shuffles, half-wave ballot/match) - the same mapping main's `hip_shim/cuda_runtime.h` used. RDNA and NVIDIA variants are not built.
- The kernels use HIP's synchronized cross-lane builtins (`__shfl_*_sync`, `__ballot_sync`); CMake enables `HIP_ENABLE_WARP_SYNC_BUILTINS=1` for HIP headers where those builtins are opt-in (introduced in ROCm 6.2).
- With `-DBUILD_TESTING=ON` the parity tests build: `gdn_parity`, `gr_parity`, `ple_parity`, `qsa_parity`,
  `hip_gfx900_compat`, `moe_mxfp8_test` (the CUDA-only prompt-attention parity tests are skipped by CMake on HIP).

```sh
cmake -S . -B build-gfx900 -DBUILD_TESTING=ON
cmake --build build-gfx900 -j8 --target gdn_parity gr_parity ple_parity qsa_parity
./build-gfx900/gdn_parity          # gdn: 0 failures
```

### 1.3 Files this fork adds to the tree

| Path | What it is |
|---|---|
| `tools/make_profile.py` | builds an expert profile (flat layer-major, or from a pack's routing) for packs that ship none; `data/profiles/qwen4exp-40x256.prof` is the Qwen4-35B-A3B one |
| `data/profiles/qwen4exp-40x256.prof` | 40 layers × 256 experts, so a Q8_0/IQ pack of Qwen4-35B-A3B starts with `--expert-cache auto` without an explicit profile |
| `src/models/qwen4exp/kernels/gdn_hip_fallbacks.cu` | GDN prompt kernels for HIP (gates, conv, the recurrence, output norm) |
| `src/models/qwen4exp/kernels/qwen4exp_hip_fallbacks.cpp` | refusals / fallbacks for the NVIDIA-only pieces |
| `src/kernels/hip_stubs/` | stubs that keep the API linkable and refuse what gfx900 cannot run (the vision encoder's stub `src/vision/encoder_hip_stub.cpp` is no longer linked: the encoder is built for HIP, see §3.3) |
| `include/basalt/hip_shim/`, `include/basalt/core/hip_arch.hpp` | the CUDA→HIP shim and `kHipTargetArch` |

---

## 2. Packs: converting a GGUF for `gfx900`

Basalt does not run a GGUF directly: a `.basalt` pack holds the same weights in the layout the engine's kernels read
(`dense`, `experts`, `gguf`, `hc8`, `mtp/*`, `vision/*`, `meta`). `tools/convert/convert.py` builds one from GGUF
shards (plus the vision projector and, for Qwen4-35B-A3B, the separate PLE table GGUF).

### 2.1 What a Qwen4-35B-A3B pack contains

| Section | IQ3_XXS (RCO) pack | Q8_0 pack | Contents |
|---|---|---|---|
| `dense` | 1.740 GiB | 0.723 GiB | the tensors the engine reads as BF16/F32 matrices (hyper-connection matrices as BF16 with `--compat-bf16`, norms, …) |
| `experts` + `experts.layout` | 11.277 GiB | 31.875 GiB | the 40 × 256 routed experts as **native GGUF blocks** (`Q8_0` in the Q8_0 pack) with their per-layer format table |
| `gguf` | 40.878 GiB | 41.018 GiB | the source GGUF's tensors kept verbatim (the dense projections, `token_embd`, the head) **and the PLE table** (38.15 GiB BF16, streamed from the SSD at run time) |
| `mtp/dense` + `.index` | — | 0.063 GiB | the drafter's dense tensors (from the GGUF's next-n block `blk.40`) |
| `mtp/experts` + `.layout` | — | 0.797 GiB | the drafter's 256 routed experts as native GGUF blocks |
| `hc8` | 0.339 GiB | 0.351 GiB | the hyper-connection matrices' int8 copies (exact repack of the source's Q8_0 blocks) |
| `vision/mmproj` + `vision/text_vocab` | 0.841 + 0.010 GiB | same | the vision projector GGUF, read in place by `basalt-vision` |
| `meta` | 0.008 GiB | 0.008 GiB | `gguf_kv`, tensor table, converter records, license |

### 2.2 Command line

Q8_0 pack (`nokeepai/Qwen4-35B-A3B-Unbound-GGUF`, shard 1 only; see below), with vision and the drafter:

```sh
.venv/bin/python tools/convert/convert.py \
  --gguf  /server/qwen4/Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf \
  --ple   /server/qwen4/Qwen4-35B-A3B-Unbound-engram-BF16.gguf_file \
  --mmproj /server/qwen4/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --compat-bf16 \
  --out   /models/qwen4/Qwen4-35B-A3B-Unbound-Q8_0.basalt --force
```

The RCO (IQ3_XXS) pack is the same command with
`--gguf /models/qwen4/Qwen4-35B-A3B-Unbound-RCO-IQ3_XXS-00001-of-00002.gguf` and `--out …/Qwen4-35B-A3B-Unbound.basalt`.

Add `--dry-run` first: it validates the geometry and prints the section table and the size without writing.

What each argument does here:

- **`--ple FILE`** — the PLE (n-gram / per-layer-embedding) table lives in its own GGUF for this model
  (`per_layer_token_embd.weight`, BF16, 38 GiB). `--ple` takes the table from that file and leaves the model's own
  second shard out: **only shard 1 of the GGUF is needed** (`--gguf …-00001-of-00002.gguf`), which is why the 20 GiB
  Q8_0 PLE shard is not downloaded. The table is read from the SSD at run time (`--ple-io direct`, the default) and is
  never loaded into RAM; BF16 versus Q8_0 for it makes no speed difference, so the BF16 table is used as is.
- **`--mmproj FILE`** — writes `vision/mmproj` + `vision/text_vocab`. Without it the pack has no vision (use
  `--no-vision` to skip it explicitly).
- **`--compat-bf16`** — writes BF16 copies of the dense tensors whose source is quantized (the hyper-connection
  matrices are Q8_0 in the Q8_0 pack) into `dense`. The engine's hyper-connection kernels on `gfx900` read BF16, and
  the `hc8` int8 copies (used on NVIDIA) are packed exactly from the Q8_0 blocks regardless of this flag.
  `meta.conversions` records every conversion and its error (`max_abs_err`).
- **The drafter** comes from the GGUF itself. Qwen4 GGUFs from llama.cpp conversions carry the next-n draft layer as
  their last block (`blk.40`, `qwen4exp.nextn_predict_layers = 1`); the converter writes it to the `mtp/*` sections in
  the drafter's own tensor names and formats (see [§3.4](#34-mtp-drafting)). No `--mtp-source` (Hugging Face drafter
  fetch) is needed.

Check a finished pack against its source:

```sh
.venv/bin/python tools/convert/convert.py --verify PACK.basalt --gguf SHARD1.gguf
```

### 2.3 What the converter does with the next-n block (`mtp/*`)

`tools/convert/model_sections.py: MtpFromGguf` + `arch/qwen4exp.py`:

- The main model's metadata is the GGUF's without the next-n block (block count 40, per-layer arrays one entry
  shorter, no `nextn_predict_layers`), the block's tensors are routed to `mtp/*` instead of the main sections, and the
  pack's `dense`/`experts` never see them.
- The drafter's tensor names are the engine's (`fc_embedding.weight`, `fc_hidden.weight`, `self_attn.*`,
  `mlp.shared_expert.*`, `attn_hyper_connection.*`, `mlp_hyper_connection.*`, `hyper_connection_mixer.*`, …) mapped
  from the block's tensors (`nextn.eh_proj`, the attention/MoE tensors, `hc_*`, `nextn.hc_head_*`).
- **Nothing is requantized:** the Q8_0 projections are copied as their own blocks; `nextn.eh_proj` (`[4096, 2048]`
  Q8_0) is split column-wise into the embedding and hidden halves (block aligned, exact); `hc_*_down_inject` is split
  by rows into the down (256) and inject (4) matrices. The BF16 copies are the dequantized values of the Q8_0/F32
  tensors whose kernels read BF16 (the hyper-connection matrices and the router), the same treatment the main model
  gets from `--compat-bf16`.
- **The draft experts stay native GGUF blocks** (`mtp/experts` + `mtp/experts.layout` v5, one row for the drafter's
  layer), the same layout the main `experts` section uses. On a pack whose draft layer is not Q8_0 in the dense parts
  the converter stops with a message (the drafter's dense kernels read Q8_0).

---

## 3. Running

### 3.1 Configuration (`basalt_config.json`)

```json
{
  "version": 2,
  "models": [{
    "model": "/models/qwen4/Qwen4-35B-A3B-Unbound-Q8_0.basalt",
    "alias": "qwen4",
    "gpu": "0",
    "max-context": 65536,
    "kv": "bf16",
    "vision": "dynamic",
    "parallel": 1
  }],
  "engine": {
    "expert-cache": "auto",
    "expert-profile": "/home/phil2sat/basalt-gfx900/data/profiles/qwen4exp-40x256.prof",
    "prefill": 2048,
    "spec": 2,
    "ram-reserve-mib": 1024,
    "checkpoint-pool-mib": 2048
  },
  "server": { "host": "0.0.0.0", "port": 8080 }
}
```

| key | value | why on `gfx900` |
|---|---|---|
| `kv` | **`bf16`** | 16-bit KV is stored as **BF16** on HIP. fp16 saturates at 65 504 (`70000 -> inf`) and one bad V row poisons every later attention page on this card; BF16 is native and has fp32's range. `--kv bf16` is accepted as an alias of the engine flag. The other usable formats are `q8_0`, `q4_0`, `q5_0`, `q5_1`, `q4_1`, `iq4_nl`. `fp16`/`int8`/`k8v4`/`fp8`/`nvfp4` are not usable here (`int8` requires the NVIDIA-only i8 path). |
| `vision` | `dynamic` | the encoder runs **inside the engine and borrows VRAM only while it encodes**: its 864 MiB of weights stay in pinned host RAM, an image lends 284 expert-cache slots (0.88 GiB) for ~1 s (weights 74 ms, encode 407 ms, refill 619 ms) and gives them back — the expert cache keeps all 3 406 slots between images. It needs the prompt path's loan region to be at least that large, i.e. **`prefill` ≥ 2048** (the loan region is 177 slots at 512, 258 at 1024, 420 at 2048; an image needs 284 → the engine refuses with `the image needs 284 expert-cache slots and N can be lent`). `0` runs a `basalt-vision` sidecar on the card instead (421 ms/image, 1.4 s load, 43 s warm-up, but it holds ~1.7 GiB of VRAM for the whole run: `placed cuda0` 14.1 → 12.4 GiB, ~180 experts spill to the SSD). `cpu` runs the encoder on the host (6.8 s/image, 248 s load, no VRAM). `off` turns images off. |
| `expert-cache` | `auto` | sizes the VRAM expert slots from what is free after weights, the session and the 700 MiB reserve. On the 16 GB card with the Q8_0 pack that is **3 406 slots (10.6 GiB, 33 % of the 10 240 experts)**; with the IQ3_XXS pack all 10 240 fit. |
| `expert-profile` | `qwen4exp-40x256.prof` | the server is not started from the repository root, so the profile path is absolute. `auto` places the profile's hottest experts first (a flat profile without one leaves the GPU with 40 % hits on a long prompt). |
| `prefill` | `2048` | the prompt chunk size, and with it the prompt path's loan region (`--vision dynamic` borrows from it). `256` is slower; `512`/`1024` measure ~234 tok/s, `2048` ~268 tok/s (1 623-token prompt). With image input the chunk must be large enough for the encoder's arena (see `vision`). |
| `spec` | `2` | verify windows of up to 2 drafts (a window of 3 tokens). The pack has an MTP drafter, so the server would default to 8, but this drafter's acceptance drops past 2 drafts (the same finding as llama.cpp's `--spec-draft-n-max 2`). `0` turns speculation off. |
| `ram-reserve-mib` | `1024` | RAM kept free beside the expert copy (default 2048). Lowering it (and the checkpoint pool) is what lets the Q8_0 pack hold **all** its experts in VRAM + RAM on a 32 GB machine. |
| `checkpoint-pool-mib` | `2048` | page-locked RAM shared by the conversation checkpoints (default 4096). Two checkpoints of this model need ~0.9 GiB each. |

Start (headless) and stop:

```sh
cd /home/phil2sat/basalt-gfx900
nohup ./bin/basalt serve --config /models/qwen4/basalt_config.json > /tmp/serve.log 2>&1 &
# stop:
pkill -f "serve[.]server"
```

The server listens on `0.0.0.0:8080` (LAN) with the alias `qwen4`:

```sh
curl http://192.168.1.100:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":64}'
```

There is no API key by default (the server warns `no api key, open to the network`); pass `--api-key KEY` on the
command line if the LAN is not trusted (it also switches off the DNS-rebinding / Origin checks).

A **server restart takes ~1.5–2 min** on this machine: the vision sidecar loads its projector in 1.4 s on the GPU and
warms up once (`basalt-vision: warmed up at 4096 image tokens in 43.1 s`), then the engine loads the weights (19 s) and
the RAM expert tier (47 s). With `"vision": "cpu"` the sidecar's own load takes 248 s instead (the CPU encoder pulls the
mmproj out to FP32); `"vision": "off"` skips the sidecar entirely.

### 3.2 The expert tiers on a 16 GB card

The engine keeps experts in three tiers: **VRAM** (`expert-cache` slots), **RAM** (a page-locked copy of the experts the
GPU cache does not hold, `--resident-experts`, the default with a profile) and the **file** (the rest, read through the
OS file cache / mapping). Log lines at start:

```
expert cache auto: 11.45 GiB free, 700 MiB reserved (+3 MiB for the draft head, +158 MiB for what loads after) -> 3406 slots
FileExpertSource: RAM budget 22.6 GiB: 6549 of the 21.27 GiB of experts the GPU cache does not hold, by profile rank; ...
FileExpertSource: 384 free places for the adaptive swaps (1 blob sizes, 1224 MiB)
resident RAM mode: 21.36 GiB of experts in RAM (page-locked), 3406 in the GPU cache; adaptive swaps exchange them with the GPU cache
experts live in VRAM 10.6 GiB (33%), RAM 21.3 GiB (67%), file (SSD) 0.0 GiB (0%); 31.9 GiB in all
```

- The **adaptive expert tier** swaps the hottest experts into the VRAM cache every `--adapt-every` window (1 in a
  server), using **free places** in the RAM copy as the eviction target (384 places = 1.2 GiB by default,
  `--adapt-swaps 96` × 4). Without those places the tier is off and the VRAM cache keeps its start-up placement —
  on a long prompt that was 40 % hits instead of 95 %. The automatic RAM sizing now leaves room for the places
  (`src/core/expert_source.cpp: plan_cache_complement`), packing the complement by profile rank into what is left.
- `warning: N experts on SSD (0.9 GiB) · free 0.9 GiB RAM, or a smaller quant, gpu 0,1 with gpu-mode peer` means the
  RAM budget (available RAM minus the reserve, the checkpoint pool, the driver's pin tracking and the file-cache
  floor) did not reach the complement + the swap places. `ram-reserve-mib` / `checkpoint-pool-mib` above are the knobs
  (they took the Q8_0 pack from 285 experts on the SSD to 0).
- `the device-planned MoE tail is off: an expert format the kernels do not cover` — Q8_0 experts have no
  device-planned tail kernel in this build; the grouped per-hit kernels and the CPU pool run instead. Harmless.

### 3.3 Vision

`bin/basalt-vision --model PACK.basalt` reads `vision/mmproj` in place and speaks a line protocol on stdin
(`ENC <image> <out>`, `ENCV <video> <out> [fps=F] [max_frames=N]`, `QUIT`):

```sh
printf 'ENC assets/basalt-lockup-dark.png /tmp/enc.bin\n' | bin/basalt-vision --model PACK.basalt
# basalt-vision: model files loaded in 1.2 s
# basalt-vision: on the CPU, 4 threads, no warm-up
# READY 2048
# OK 232 29 8 6746          <- tokens, grid x, grid y, ms
```

- **`basalt-vision --gpu`** runs the encoder on the card: one image (232 tokens) **421 ms** against 6 806 ms on the
  CPU, and the sidecar's model load **1.4 s** against 248 s for the CPU encoder (which pulls the mmproj's tensors out
  to FP32). The GPU sidecar warms up once at 4096 image tokens (`warmed up at 4096 image tokens in 43.1 s`).
  Embeddings match the CPU encoder: rel L2 **5.0e-3**, min row cosine **0.99972** (BF16 rounding).
- **In the server, `"vision": "dynamic"` is the setting that keeps the VRAM free**: the encoder lives in the engine
  process, its weights are staged in pinned host memory at start (`image encoder staged: 864 MiB of weights in pinned
  memory, an image borrows up to 1.51 GiB of expert-cache slots while it is read`), and an image request lends the
  expert cache's tail slots, runs the encode and gives them back:

  ```
  image encoder: 1 image(s) up to 232 tokens in 284 cache slots (0.88 GiB), 284 expert rows lent;
                 decode 8 ms, lend 1 ms, weights 74 ms, encode 407 ms, refill 619 ms
  ```

  Per request that is ~1 s of borrowed VRAM; between images the cache keeps all 3 406 slots (`placed cuda0
  14.1 GiB`). The borrowable room is the prompt path's loan region: it is sized by `--prefill` (177 slots at 512,
  258 at 1024, 420 at 2048) and an image needs 284 (the weights plus work buffers for a 232-token image), so
  **`prefill` has to be 2048** for images on the Q8_0 pack (with 512 the engine answers `the image needs 284
  expert-cache slots and 177 can be lent`). The engine's start takes ~45 s longer in this mode: the one-time warm-up
  encode (a 2048×2048 grey image at 4096 tokens) runs before the expert cache is sized.
- `"vision": "0"` starts a `basalt-vision --gpu` **sidecar** on the card instead: it answers in ~0.4 s per image and
  does not need the loan region, but it holds ~1.7 GiB of VRAM for the whole run: on the 16 GB card `placed cuda0`
  drops from 14.1 to 12.4 GiB (3 406 → ~2 900 slots) and ~180 experts go to the SSD
  (`warning: 181 experts on SSD (0.6 GiB)`). `"vision": "cpu"` runs the encoder on the host (6.8 s per image, no VRAM,
  248 s load). `"off"` turns images off.
- On a HIP build the server checks a numbered sidecar card against the cards the engine's `--gpu-plan` reports (there
  is no `nvidia-smi`).

### 3.4 MTP drafting

The drafter is the model's own next-n block (`blk.40`), converted into `mtp/dense` + `mtp/dense.index` +
`mtp/experts` + `mtp/experts.layout`. At load the engine prints:

```
basalt mtp: draft layer loaded, ... MiB of VRAM (experts ..., dense ...)
```

- **Geometry**: with a native `mtp/experts.layout` the drafter loads with the **pack's own geometry** (256 experts,
  2048/512, 16 heads); without it the canonical Flash-Next MTP head (512 experts of 2560/640) is assumed, which is
  what the HF-checkpoint drafter packs (`--mtp-source`) carry. A pack whose draft layer has other dimensions must
  come with its layout (`mtp: … is missing or shorter than the draft layer's experts` is the symptom of a geometry
  mismatch).
- **Experts**: native GGUF blocks run through `native_expert_grouped` on q8_1 activations (the grouped hits the
  decode path uses); the legacy Q2_0 "blob" layout (`moe_grouped_s2`) is still read when there is no layout section.
- In the server log speculation reports per request:

  ```
  [server] s1 done pp=5555/0c 41.1s 135t/s tg=548 26.3t/s acc=84% dl=2.3 ...
  ```
  `acc` = drafts accepted, `dl` = tokens per window. `--spec 2` measured best; `--spec 4`/`8` accept fewer drafts per
  window and are slower.

### 3.5 Prompt cache (checkpoints)

The server checkpoints the conversation state (KV + running state + the draft K/V) so a following request of the same
chat reads only the new tokens. Two checkpoints are kept per request: a **root** at the end of the system prompt
(pinned; shared by every chat of the same client) and one at the **turn boundary** (the last `<|im_start|>` of the
prompt). `prompt 3083 tokens = 2258 reused + 825 read in 6640 ms (124.3 tok/s)` is the normal picture.

Two fixes make this work for templates like this model's:

- `root_boundary` (`src/program/serve/prompt_parts.hpp`) took the prompt's *first* turn token as the root boundary; the
  Qwen4 chat template opens with a short system turn (`Reasoning effort is set to low.`) before the real system prompt,
  so the first boundary was ~15 tokens in, below `--prompt-cache-root` (2048), and no root checkpoint was ever made.
  The boundary too early to be the system prompt's end is now passed over: 2 258 of 3 083 tokens reused instead of 0.
- The last-token checkpoint fallback (`turn_checkpoint_at_last_token`, a session-model path) no longer overrides a turn
  boundary the prompt has; it applies only when the prompt has no turn token of its own. A client that continues its
  last assistant message in other pieces than the tokenizer cut it into (an assistant prefill, a re-rendered reply)
  now reuses the system prompt instead of reading the whole history again.

Relevant flags: `--prompt-cache N` (6), `--prompt-cache-root N` (2048), `--checkpoint-pool-mib N`, `--turn-token N`
(248045 = `<|im_start|>`), `--prompt-cache-every`, `--conversation-cache-disk-mib` (parking conversations on disk).

### 3.6 Running under llama-swap (start on demand)

llama-swap starts the model on the first request for it and swaps it out for another. Two things make that work with
basalt on this machine:

- **`/ready`** (`serve/handler.py`) is the readiness endpoint for a proxy: `200` only while the engine is loaded, else
  `503` with `{"progress": 0..1, "message": "loading the model, N GiB placed"}` — llama-swap polls `checkEndpoint`
  and waits (showing the progress) instead of sending a request while the engine is still loading (its default
  `/health` answers 200 from the first second).
- **A load takes ~95 s** here (encoder warm-up 45 s, weights 20 s, RAM expert tier 47 s over the run) — the first
  request after a start waits that long, the next ones answer in <1 s. `healthCheckTimeout` has to be above it.

`/etc/llama-swap/config.yaml`:

```yaml
healthCheckTimeout: 300
models:
  qwen4:
    name: "Qwen4-35B-A3B Unbound Q8_0 (basalt, AMD gfx900)"
    description: "basalt engine (ROCm/HIP gfx900), MTP drafting, bf16 KV, images"
    checkEndpoint: /ready
    cmd: |
      /home/phil2sat/basalt-gfx900/bin/basalt serve
      --config /models/qwen4/basalt_config.json
      --host 0.0.0.0
      --port ${PORT}
groups:
  chat:
    swap: true
    exclusive: true
    members: [qwen4, ...]
```

The llama-swap service runs as a dynamic user (`DynamicUser=yes`, home `/var/lib/llama-swap`), so the tree it execs
must be reachable: `/home/phil2sat` is `700` by default and needs `chmod o+x /home/phil2sat` (traverse only); the
repo, the `.venv` and the TheRock HIP libraries are world-readable already. The engine log lands in
`/var/lib/llama-swap/.cache/basalt/<hash>/engine.log`; the totals file beside the config (`/models/qwen4`) is not
writable for that user and the server warns once and carries on.

### 3.6 Profiling the prompt path

`BASALT_PREFILL_PROF=1` prints the layers' phase times from GPU events (a diagnostic; nothing is recorded without it):

```sh
BASALT_PREFILL_PROF=1 ./bin/basalt --model PACK.basalt --tokens "$IDS" --max-new 2 \
  --max-context 2048 --kv bf16 --expert-cache auto --spec 2 --prefill 512
```

```
basalt prefill prof: gdn               889.7 ms  (60 x, 14.83 ms avg)
basalt prefill prof: hc_attn_prep      369.0 ms  (80 x, 4.61 ms avg)
basalt prefill prof: hc_ffn_prep       238.2 ms  (80 x, 2.98 ms avg)
basalt prefill prof: moe              2246.6 ms  (80 x, 28.08 ms avg)
basalt prefill prof: qsa               251.1 ms  (20 x, 12.56 ms avg)
basalt prefill 959 tokens in 2 chunks, 4101.6 ms (233.8 tok/s); experts streamed 2786 (2786 by DMA, host 9.2 ms),
  resident 1840, on the CPU 2611 (share 0.60); PLE 1.5 ms
```

---

## 4. What the `gfx900` port changes

### 4.1 Backend selection and the wave64 paths

- `BASALT_BACKEND=HIP` + `BASALT_HIP_ARCH=gfx900` defines `__HIP_PLATFORM_AMD__`, `BASALT_HIP`, enables
  `HIP_ENABLE_WARP_SYNC_BUILTINS`, and adds the source-compatibility layer under `include/basalt/hip_shim/`. Its CUDA-shaped names are wrappers mapped to HIP APIs; they do not include or link an NVIDIA CUDA toolkit or runtime.
- `gfx900` is **Wave64** (GCN5) with no matrix cores: every active HIP reduction and shuffle uses 64 lanes and an
  explicit Wave64 width; 32-element quantization blocks are storage-format units, not execution waves. Every kernel uses
  the generic/portable form (no
  WMMA, `__builtin_amdgcn_perm` where RDNA4 has `v_perm_b32`, standard workgroup barriers). The RDNA4-only code paths
  (`hip_wmma`, the `gfx1201` MMQ tiles, the FP4/MXFP8 prefill) are compiled out or stubbed.
- The MMQ library (`src/prefill/mmq/`) selects the GCN5/wave64 tile configuration on `gfx900`
  (`mmq_config.cuh`, `mmq_config_gcn.cuh`); the expert prompt path runs on it (`prefill MMQ` in the load log).

### 4.2 Model shapes and runtime widths

Qwen4-35B-A3B (`kA3b`: `n_embd` 2048, 16 heads, expert width 512, 256 experts, 4 hyper-connection streams of low rank
256) is a **different shape** from Flash-Next (`kFlash`: 2560, 24 heads, 640, 512, rank 320), which the engine was
written for. `include/basalt/models/qwen4exp/shape.hpp` names the shapes; the kernels are instantiated per shape
(`Q4_NS`/`Q4_SHAPE` macros, dispatch in the entry points) and the engine reads the geometry from the pack's
`meta.gguf_kv` (`geometry_from_meta`, `select_shape`) instead of compile-time constants:

- PLE buffers use `ple_hc_dim()` / `ple_n_embd()` (the table's row width and the hyper-connection width) instead of
  `NG_HC_DIM`/`NG_N_EMBD` (those constants remain only as the parity tests' Flash-Next oracles).
- The QSA prompt path uses `T * n_head`, `n_head * head_dim`, `idx_q_heads`, `idx_key_dim`, `idx_block`, `idx_top_k`,
  `n_rot`; the expert width is `g.n_ff` everywhere (18 sites in the prefill layout); the verify window uses the pack's
  width (`ExpertDispatch::n_embd`).
- `shape.hpp` refuses a pack whose geometry matches none of the built shapes.

### 4.3 Prompt GEMM (dense projections)

`src/models/qwen4exp/prefill/gemm_hip.cu` (HIP) implements the prompt path's products:
`Gemm::native` dequantizes native GGUF blocks to FP16 (`dequant_f16`) and runs `hipblasSgemm` on the FP32 images of
both operands; `Gemm::bf16`/`bf16_w` do the same for the BF16 matrices (hyper-connections). That measures ~2.3 TFLOP/s
on the reference card for these matrix sizes.

Tried and rejected: routing `Gemm::native` through the MMQ library instead (`mmq::Context` + `mmq::Product` on q8_1
activations) measured **11 % slower** on `gfx900` for these shapes (147 vs 159 tok/s on the reference prompt), so the
hipBLAS path stays.

### 4.4 16-bit KV is BF16 on HIP

`include/basalt/kernels/f16_bits.hpp` provides `kv16_from_f32` / `kv16_to_f32` / `kv16x2_to_f32x2`: fp16 on CUDA,
**BF16 on HIP** (`bf16_bits.hpp`). Every 16-bit KV store/load goes through them (QSA append, q8/q4 scratch rows,
attention kernels, the prompt path). Reason: fp16 on this card saturates at 65 504 and produces `inf`/NaN for large
values; with BF16 the pool has fp32's range at the same 2 bytes per value. `--kv bf16` is accepted as an alias and the
docs' "fp16" KV means "16-bit, BF16 on HIP".

### 4.5 GDN prompt path on HIP

`src/models/qwen4exp/kernels/gdn_hip_fallbacks.cu` is the portable HIP implementation of the GDN (gated delta net)
prompt kernels: gates, convolution over the 4-tap history, the delta-rule recurrence, the output RMSNorm.

The **recurrence** was the single largest cost of the prompt (47 % of a 959-token prompt, 47 ms per 512-token layer):
the first version walked each state column's 128 floats in global memory once per token with one block per value head
(32 blocks of 128 threads = 4 096 threads). It now keeps **64 columns of one head's state in shared memory** per block
(33 KiB LDS, 64 blocks), read once per chunk and written once, with the same per-token arithmetic. 2.8 s → 0.9 s;
`gdn_parity` checks the values against the reference (`rel ~1e-7`, 0 failures).

The GDN gates take `qwen4exp.ssm.output_gate_activation` into account (SiLU vs sigmoid). `gdn_prompt_supported`
requires state 128, 16 key heads, 32 or 48 value heads and a 4-tap convolution — the Qwen4-35B-A3B and Flash-Next
shapes.

### 4.6 What the engine refuses on `gfx900`

Everything that is NVIDIA-only is either absent from a `gfx900` build, or refuses with a message instead of running
half-implemented:

| Feature | On `gfx900` |
|---|---|
| int8 tensor-core GEMM plane, FP8 hyper-connection chain, K8V5 KV rotation, NVFP4/FP4 experts and prefill, MXFP8 prefill | **refused / stubbed**: `NVFP4 WMMA prefill is unavailable on GFX900`, `peer prompt sharing is disabled in the GFX900 baseline`; `hc8` int8 copies are not used by the kernels (`hc8_enabled()` false), the BF16 `dense` matrices are read instead |
| GPU image encoder | **supported**: the encoder's CUDA/WMMA kernels have plain wave64 SIMT forms (`attention_simt_k`, `gemm_bf16_simt_k` in `src/vision/vision_kernels.cu`); the CPU encoder stays as the fallback |
| Multi-GPU (peer card, layer split, GDN mixer split by key head, vocabulary head split) | **in the tree** (peer tier, `gdn_split` / `head_split`, `prefill::PeerShare`); one card is the default |
| Video frame decoding on the GPU | CPU (FFmpeg) |
| `--kv int8`, `k8v4`, `fp8`, `nvfp4` | refused by the pack/engine; use `bf16`, `q8_0`, `q4_0`, `q5_0`, `q5_1`, `q4_1`, `iq4_nl` |
| Expert formats | native GGUF blocks of the **I-quants and K-quants** the grouped kernels cover (Q2_0, Q4_0, Q5_0, Q8_0, Q3_K..Q6_K, IQ1..IQ4, NVFP4); a layer with another format stops with `format not supported for decode` |

Known lines that are **not** errors: the warning `the device-planned MoE tail is off: an expert format the kernels do
not cover` (Q8_0 experts, see §8: the tail's 640 gate) and the info line `CPU expert kernels: AVX-2 fallback active`
(a CPU without AVX-512 runs the AVX2 kernels, as this one does; the multi-token I-quant gate/up rows are AVX2).

---

## 5. Measured performance (reference machine)

All numbers on the WX 9100 / 32 GB / 8-core AVX2 machine, `--kv bf16`, `--expert-cache auto`,
`data/profiles/qwen4exp-40x256.prof`.

### 5.1 Load and start

| | |
|---|---|
| Weight allocation + load | 14.1 GiB VRAM in 19 s, 21.8 GiB RAM in 47 s (Q8_0 pack) |
| Vision sidecar (CPU) | 248 s for the 862 MB `vision/mmproj` (with `"vision": "cpu"`; `"off"` skips it) |
| First token after start | ~20 s from process start without vision |

### 5.2 Decode

| Configuration | tok/s |
|---|---|
| IQ3_XXS pack, `--spec 2`, short prompt, `expert-cache auto` | 22–25 (warm run: 22.8) |
| IQ3_XXS pack, no speculation (`--spec 0`), short prompt | 35.5 |
| Q8_0 pack, `--spec 2` (MTP), long prompt (5 555 tokens) | 26.3 (cache hit 39.8 % before the adaptive-tier fix), 33–35 after |
| Q8_0 pack, `--spec 2`, short prompt | ~35 |

`--spec 2` with the MTP drafter: 84 % drafts accepted, 2.3 tokens per window.

### 5.3 Prefill (959-token prompt, chunk 512, Q8_0 pack)

| Build | ms | tok/s |
|---|---|---|
| First working build (before the GDN fix) | 6 023 | 158.6 |
| + GDN recurrence in shared memory | 4 086 | 234.7 |
| + `--prefill-cpu-share 0` (all experts on the GPU) | 4 930 | 194.5 |
| + dense projections through MMQ (rejected) | 4 594 | 208.8 |

`--prefill-cpu-share 0.6` (the default) is the best setting: the CPU pool (8 AVX2 cores) computes 60 % of the
streamed experts while the GPU stages and computes the rest.

Phase breakdown after the GDN fix (959 tokens, 2 chunks, 80 layer-halves):

| Phase | ms | Share | Notes |
|---|---|---|---|
| MoE (`moe`) | 2 247 | 55 % | grouped MMQ of the experts in the VRAM cache, 2 786 streamed experts (9.3 GB of PCIe copies at 12.2 GB/s = 0.76 s), 2 611 expert evaluations on the AVX2 pool |
| GDN (`gdn`) | 890 | 22 % | now mostly its five projections (qkv/gate/alpha/beta/out, hipBLAS SGEMM); the recurrence is ~0.2 s |
| hyper-connection reads (`hc_*_prep`) | 607 | 15 % | BF16→FP32 hipBLAS products |
| QSA (`qsa`) | 251 | 6 % | 10 full-attention layers |
| hyper-connection writes | 64 | 2 % | |

Long prompt: 5 555 tokens read in 41.1 s (135 token/s) — linear in tokens, so the same as a short prompt.

### 5.4 Expert cache behaviour

| Setup | VRAM cache | hit rate | decode |
|---|---|---|---|
| Q8_0 pack, `expert-cache 4096`, RAM auto | 7.2 GiB + RAM 7.1 GiB | 57 % (`pcie 12.5 %`) | 22.5 tok/s |
| Q8_0 pack, `expert-cache 4096`, `resident-budget-gib 2` | 7.2 GiB + RAM 2.9 GiB + **4.1 GiB on the SSD** | 52 % (`pcie 3.9 %`, `ssd 34.3 %`) | 17.8–19.1 tok/s |
| Q8_0 pack, `expert-cache auto` (10.6 GiB, 3 406 slots) + RAM 21.3 GiB | — | 95 % (long prompt, adaptive tier on) | 33–35 tok/s |

---

## 6. Differences from the NVIDIA build worth knowing

- **KV format**: the NVIDIA docs say `fp16`; here 16-bit KV is **BF16** (`"kv": "bf16"`).
- **`--compat-bf16` is effectively required** for a quantized GGUF (the hyper-connection matrices are Q8_0 in the
  source; the engine reads BF16). Without it the converter stops with
  `blk.0.hc_attn_down.weight is Q8_0, but the engine requires BF16; use --compat-bf16`.
- **`hc8`** exists in the pack (exact repack from the Q8_0 blocks, `tools/convert/hc8.py`) but the `gfx900` kernels do
  not read it; the BF16 copies in `dense` are what runs.
- **The drafter is built from the GGUF** (`mtp/*`, native expert blocks) rather than fetched from a Hugging Face
  checkpoint (`--mtp-source` / `mtp_fetch.py`, which is pinned to Flash-Next's repository).
- **The vision encoder runs on the CPU** (`basalt-vision`), and the server's `vision` setting must be `cpu`.
- **The expert profile** for Qwen4-35B-A3B is `data/profiles/qwen4exp-40x256.prof` (built with `tools/make_profile.py`);
  a pack without one gets a flat layer-major profile.
- **`--prefill-cpu-share`** matters on this CPU (no AVX-512): 0.6 measured best (0 → 194 tok/s, 0.6 → 234 tok/s).

---

## 7. What is refused, and why

| Message | Meaning |
|---|---|
| `NVFP4 WMMA prefill is unavailable on GFX900` | an FP4/NVFP4 pack or flag; `gfx900` has no such kernels |
| `format not supported for decode` | a layer's expert format has no grouped kernels (see [§4.6](#46-what-the-engine-refuses-on-gfx900)) |
| `mtp: … is missing or shorter than the draft layer's experts` | the pack has `mtp/*` of another geometry than the model (a Flash-Next 512-expert drafter beside a 256-expert model); use a pack whose drafter came from its own next-n block |
| `prefill: geometry differs from the artifact's` / `verify: geometry differs from the artifact's` | the pack was built for another shape than the built kernels (`kFlash`/`kMoe`/`kA3b`); rebuild with the shape's model id or use the matching pack |
| `warning: N experts on SSD (…)` | the RAM tier could not hold the complement + the swap places; lower `ram-reserve-mib` / `checkpoint-pool-mib` or use `resident-budget-gib` |
| `mtp: prefill (device inputs) instantiate: out of device memory` + `… its rows run without a graph from here on` | the draft layer's prompt graph could not be instantiated (a long context has the KV pools grown, the cache in its last slots); its rows run through the same recording launched directly — the request is served, one `basalt mtp` warning names the free VRAM |
| `warning: the device-planned MoE tail is off: …` | the layer's expert format/width has no device tail (`dec_moe_glue_ok` / `dec_moe_formats_ok`; the width gate is `dm_width_ok`: `n_ff` a multiple of 32 and at most 640, so this pack's 512 is in) |
| `CPU expert kernels: AVX-2 fallback active (no AVX-512 on this CPU …)` | an info line, not a warning: a CPU without AVX-512 runs the AVX2 kernels; only a CPU with neither AVX-512 nor AVX2 warns (`this CPU has no AVX2 …`) |
| `amdgpu: SVM mapping failed, exceeds resident system memory limit` in dmesg, requests 10–30× slower at long context | the machine ran out of RAM beside the engine (23 GiB pinned expert copy + encoder staging + embedding copy + pools — check `VmRSS` and `MemAvailable`): the kernel swaps, mapped pages fault, and each refused mapping prints a line |

---

## 8. What was wrong on the way here (the port's log)

Kept as a map for anyone touching these paths again: each line was a real failure on the reference machine, in the order
they showed up.

| Symptom | Cause | Fix |
|---|---|---|
| `unsupported or truncated tensor per_layer_token_embd.weight` / the PLE table had to come from shard 2 | the table lives in a GGUF of its own (`--ple`) | converter reads the table from the external GGUF as its own input (`SourceModel.external`, `meta.sources`), shard 1 is enough |
| pack built, engine refuses `hc_*` of the Q8_0 source | hyper-connection matrices are Q8_0, the kernels read BF16 | `--compat-bf16` BF16 copies in `dense` + `tools/convert/hc8.py: repack_q8_0` (exact Q8_0 → `hc8`, no second rounding) |
| `native experts: expert geometry is not whole blocks` / `prefill: geometry differs from the artifact's` | engine used Flash-Next's compile-time widths | geometry from `meta.gguf_kv` (`geometry_from_meta`, `select_shape`), per-shape kernel instantiations, runtime widths everywhere (PLE buffers, expert width, QSA prompt strides, verify window) |
| correct text? — **no: garbage / NaN / zeros**, `fused_gr_read_multi: … during capture`, `SIGSEGV` in the verify window | 16-bit KV stored as fp16 on a card where fp16 saturates; and the PLE n-gram hash constants were Flash-Next's, not the pack's | `kv16_*` = BF16 on HIP (`f16_bits.hpp`, `--kv bf16`); PLE constants read from `qwen4exp.ple.*` metadata instead of `ple_artifact_consts()` |
| `SIGSEGV … in verify window: the CPU experts of layer 4` at position 83 | the verify window's CPU experts used `n_embd` 2560 and the FF width 640 | `ExpertDispatch::n_embd`, `g.n_ff`, `swiglu_pair` width: the pack's width in every path |
| garbage grading / logits from GDN layers | `qwen4exp.ssm.output_gate_activation` (SiLU vs sigmoid) ignored | gates take the metadata flag |
| QSA indexer and attention pool read the wrong head count | `qsa_real_shapes()` was Flash-Next's 24 heads | shapes from the geometry (`g.n_head`, `n_head_kv`, `head_dim`, indexer fields, `n_rot`) |
| pack had no drafter | converter dropped the GGUF's next-n block; the engine's drafter only read the HF-checkpoint layout | `MtpFromGguf` (`mtp/*` sections, native expert blocks) + `mtp_geometry` (pack geometry when the layout is present) |
| draft layer refused: `… is missing or shorter than the draft layer's experts` | the drafter loaded with the canonical Flash-Next geometry (512 experts of 2560/640) | `mtp_geometry()`: the pack's geometry when `mtp/experts.layout` exists |
| decode slower with the drafter than without (26 vs 35 tok/s) | the drafter took ~1 GiB of VRAM; the auto RAM tier then took the whole complement and left the adaptive tier's 1.2 GiB of free places no room: swaps off, 40 % cache hits | `plan_cache_complement` packs the complement by profile rank into the room left after the places (20.7 GiB RAM, swaps on, 95 % hits) |
| `warning: 283 experts on SSD (0.9 GiB)` with 30 GB free RAM | the RAM floor (2 GiB reserve + 4 GiB checkpoint pool + pin tracking + file-cache floor) left only 21.6 GiB for the copy | `ram-reserve-mib 1024`, `checkpoint-pool-mib 2048` → 0 experts on the SSD |
| every chat message re-read the whole history (`0 reused`) | `root_boundary` stopped at the template's leading short system turn (`Reasoning effort is set to low.`), below `--prompt-cache-root`, so no root checkpoint was made; and the last-token checkpoint overwrote the turn one | `prompt_parts.hpp: root_boundary` passes over a boundary too early to be the system prompt's end; the last-token fallback applies only when there is no turn token (2 258 of 3 083 tokens reused, 7 s instead of 24 s) |
| prefill 159 tok/s where llama.cpp gets 330 | the GDN prompt recurrence walked the 2 MB state per layer through global memory per token with 32 blocks | `gdn_recurrence_lds_kernel`: 64 state columns in shared memory per block, 64 blocks (GDN 2.8 s → 0.9 s, prefill 159 → 234 tok/s) |
| `GPU vision encoding is not implemented for GFX900` | the gfx900 build linked `encoder_hip_stub.cpp`: the encoder's `vision_kernels.cu` leans on WMMA (`mma16816`, `ldsm`, the RDNA4 `wmma_bf16` intrinsic) | SIMT forms for gfx900 (`attention_simt_k`, `gemm_bf16_simt_k`), the encoder built for HIP for both `basalt-vision` and the engine; `basalt-vision --gpu`: 421 ms/image (CPU 6.8 s), sidecar load 1.4 s (CPU 248 s), rel L2 5.0e-3 |
| `the image needs 284 expert-cache slots and N can be lent` with `vision: dynamic` | the borrowable room is the prompt loan region, sized by `--prefill` (177 at 512, 258 at 1024, 420 at 2048) | `prefill: 2048` (also the fastest chunk here: 268 tok/s on a 1 623-token prompt) |
| `vision: GPU 0 is not found by nvidia-smi` | the server checked the sidecar's card with nvidia-smi only | the check also accepts the cards the engine's `--gpu-plan` reports (a HIP build has no nvidia-smi) |
| a 75 GiB conversion over a CIFS mount took 2 h | a numpy memmap over a network file page-faults a page at a time | `SourceModel.bytes_len` reads a tensor with one big read (`f.read(n)`) |
| at 42k context a request died with `mtp: prefill (device inputs) capture: no error` | `finish_capture` printed `cudaGetErrorString(EndCapture)` — `cudaSuccess`, "no error" — while `cudaGraphInstantiate` was what failed (no device memory: the elastic KV had taken the cache's tail slots) | the failing step and its own CUDA status are named; an instantiation out of memory marks that `T` graphless and runs `record_forward` directly (`prefill_dev_graphless_`, one `basalt mtp` warning) — the request completes |
| the same session's requests at 41–42k context ran at 1–7 tok/s for minutes | the box was out of RAM (engine `VmRSS` 29.7 GiB of 31.2 GiB; dmesg: 1644 × `amdgpu: SVM mapping failed, exceeds resident system memory limit`, `task sync … waiting for writeback for more than 287 seconds`) — swap and page-cache thrash, one printk per refused mapping | nothing in the engine to fix: `ram-reserve-mib` cannot grow without pushing experts to the SSD (the 4 GiB file-cache floor then triggers), so free RAM elsewhere (a desktop on the same box, a second engine's leftovers — check `fuser -v /dev/dri/renderD128`) |
| `warning: the device-planned MoE tail is off …` | the tail's gate is still `n_ff == 640`; lifting it to the pack's 512 (`dm_width_ok`) makes the tail run and the verify window hang at the first layer with CPU-tier entries (`ring published, host flag raised, GPU spinning`) — the glue kernels themselves are bitwise right at 2048/512 (`native_grouped_parity --glue --bench-gu 8 --bench-down 8 --bench-ff 512 --bench-h 2048`) | gate left at 640; `dm_down_item` takes the q8_1 stride from the layout (`hb = n_ff / 32`) so the kernel side is ready |

### Verification done on this port

- `gdn_parity`, `gr_parity`, `ple_parity`, `qsa_parity`, `hip_gfx900_compat` pass; `tools/convert/test_convert.py`
  (48 tests) pass; the pack verifies against its source GGUF (`convert.py --verify`).
- Generated text is coherent and deterministic with the default flags: `The capital of France is` → ` Paris, and the
  capital of the UK is London.`; `One, two, three, four,` → ` five, six, seven, eight, nine, ten,`; the pangram; a
  Rayleigh-scattering explanation of a blue sky; a Python Fibonacci function.
- Cross-checks against the reference maths: hyper-connection chain rel 1.6e-3 (BF16 rounding), Q8_0 shared-expert
  projection rel 6.8e-4, prompt vs decode GDN state bit-identical (rel 0.0), chunk T = n vs n × T = 1 identical after
  the PLE fix.
- Vision: `basalt-vision` (CPU) encodes an image to embeddings (`OK 232 29 8 6746`).

## 9. A complete walk-through

```sh
# 1. build
cd /home/phil2sat/basalt-gfx900
cmake --preset gfx900 && cmake --build --preset gfx900 -j"$(nproc)"

# 2. convert (sources on a slow disk? the converter reads the GGUF with one big read per tensor)
.venv/bin/python tools/convert/convert.py \
  --gguf /server/qwen4/Qwen4-35B-A3B-Unbound-Q8_0-00001-of-00002.gguf \
  --ple  /server/qwen4/Qwen4-35B-A3B-Unbound-engram-BF16.gguf_file \
  --mmproj /server/qwen4/mmproj-Qwen4-35B-A3B-BF16.gguf \
  --compat-bf16 --out /models/qwen4/Qwen4-35B-A3B-Unbound-Q8_0.basalt --force

# 3. start the server (config in /models/qwen4/basalt_config.json, see §3.1)
nohup ./bin/basalt serve --config /models/qwen4/basalt_config.json > /tmp/serve.log 2>&1 &
sleep 60; tail -5 /tmp/serve.log                     # [server] ready … then weights loaded

# 4. ask something
curl -s http://192.168.1.100:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"Say hi in three words."}],"max_tokens":64}'

# 5. stop
pkill -f "serve[.]server"
```

Engine log: `~/.cache/basalt/<hash>/engine.log` (the hash is per config/model), server log: `/tmp/serve.log`.
