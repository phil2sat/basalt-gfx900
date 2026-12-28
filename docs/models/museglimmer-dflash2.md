# Muse Glimmer 1.5 DFlash-2 integration

## Target and constraints

- Work branch: `museglimmer`, based on `triton` at `9cec8b13279d38a39fc0d72ead08bcb71a045e5c`.
- Model: Muse Glimmer 1.5 30B, dense 52-layer target, hidden width 6656, FFN width 19968, 32 query heads, 2 target KV heads, head dimension 128, vocabulary 202048.
- GPU target: AMD gfx900 (Radeon Pro WX 9100, 15.98 GiB VRAM). Validated locally on that card (see "Measured status").
- Keep shared engine files under `src/core/**` and `src/model/**` unchanged. Muse-specific code belongs under `src/models/museglimmer/**`, `include/basalt/models/museglimmer/**`, and `tools/convert/**`.

## Correct drafter architecture

The requested file
`dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf` is the Muse Glimmer 1.5 DFlash-2 assistant checkpoint, not a Qwen4Exp MTP head.

The published MuseGlimmerAssistant contract is:

- Five sliding-window draft layers; hidden width 6656; intermediate width 19968.
- 32 query heads, 8 KV heads, head dimension 128; sliding window 2048.
- Block size 16; mask token ID 201818.
- Each draft block uses non-causal self-attention over its available sliding-window context; the five-layer assistant has no causal mask.
- No independent token embedding or LM head. The drafter consumes the target model's input embeddings and shares its output projection.
- Context is the concatenation of five target hidden-state taps. The assistant HF config defaults to target output layers `[1, 13, 25, 37, 49]` (zero-based). The llama.cpp GGUF conversion adds one and stores `dflash.target_layers = [2, 14, 26, 38, 50]`; these are direct zero-based indices of the corresponding target layer inputs. The runtime must use each GGUF ID unchanged when capturing the input to that layer. ID `n_layers`, when present, denotes the residual after the final target block and is captured before the target's final output norm.
- The target verifies the drafted block in one verify window; DFlash is not autoregressive MTP.

References:
- [MuseGlimmerAssistant Transformers contract](https://huggingface.co/docs/transformers/v5.27.0/en/model_doc/muse_glimmer_assistant)
- [Meta Muse Glimmer 1.5 assistant checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)
- [DFlash-2 serving and draft-length guidance](https://dev.meta.ai/docs/muse-glimmer/spec-decode)
- [Requested ISTA-DASLab GGUF file](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/blob/main/dflash-Muse-Glimmer-1.5-30B-Q4_K.gguf)

The ISTA-DASLab file is listed as 1.88 GB. Its published SHA-256 is
`0293c28e24edb27727b0609e0bcf26a19dc1b9b3d19bdf5f34274e08a0be1745`.
The actual tensor inventory and GGUF metadata still must be checked against the file during conversion; do not infer missing tensor names or shapes from the filename.

## Existing code that must not be confused

- `src/models/museglimmer/decode/mtp/**` in `triton` is the existing Muse MTP drafter path inherited from the Qwen4Exp engine. It does not implement Muse Glimmer DFlash-2.
- `tools/convert/model_sections.py` and the existing `mtp/*` pack sections describe the MTP pack format; they are not automatically the DFlash GGUF layout.
- `src/models/inkling2/dflash2.cpp` and `src/models/inkling2/kernels/dflash2.cu` are an Inkling-2 implementation. They hard-code a different hidden width and model geometry, use GFX12-specific WMMA/NVFP4 paths, and are not a gfx900 implementation. Reuse algorithms only after checking each contract.
- Muse Glimmer is dense. Do not copy expert-tier, router, or MoE residency logic into its DFlash path.

## Integration plan

1. **Checkpoint and converter**
   - The target is a `museglimmer` GGUF; the assistant is a separate `dflash` GGUF. Convert them together with `--dflash ASSISTANT.gguf`.
   - Store the assistant GGUF byte-for-byte in the dedicated `dflash/gguf` `.basalt` section, with the validated geometry recorded in `meta.dflash`. Do not place it in `mtp/*` or rewrite it as a target `museglimmer` GGUF.
   - The C++ reader already supports opening a GGUF from a `(path, offset, bytes)` range inside a `.basalt` section; the Muse loader can therefore consume `dflash/gguf` without an external source file.
   - Inspect the supplied GGUF metadata and tensor inventory.
   - Add a Muse-specific DFlash GGUF converter/import path with explicit validation of architecture, dimensions, block size, target-layer IDs, mask ID, and every tensor's source type and shape.
   - Store the drafter as a dedicated DFlash section in the Basalt pack; do not mislabel it as `mtp/dense` or `mtp/experts`.

2. **Dense-layer VRAM budget**
   - Reserve VRAM for DFlash weights, draft scratch, and its KV state before sizing target dense-layer residency.
   - The reserve must reduce the target's resident dense-layer budget. All 52 target layers still execute; moving a target layer out of VRAM is a residency/streaming decision, never permission to skip that layer.
   - Implement this only in Muse-specific loading/residency code. Do not route dense layers through the MoE expert cache.
   - Account for the 15.98 GiB device limit, target weights, target KV, DFlash weights, per-session DFlash KV, prefill/verify scratch, and allocator headroom. Fail early with a byte-level plan if the complete configuration cannot fit.

3. **Target taps and DFlash-2 execution**
   - Capture the five target hidden states required by the drafter at the exact layer boundaries defined by the GGUF metadata/converter.
   - Feed the shared target embeddings and the five concatenated hidden-state taps to the five-layer block-diffusion draft model.
   - Implement the block-size-16 draft path, selector/convolution pieces only where confirmed by the checkpoint tensor inventory, and the target's exact output transforms.
   - Preserve Muse's dense verify graph and its existing T-row sampling/commit semantics.

4. **Lifecycle and correctness**
   - Add per-session DFlash KV/cache allocation, growth, trim, reset, checkpoint/restore, and cleanup.
   - Make drafter allocation part of the preflight memory plan; no late allocation after target arenas occupy VRAM.
   - Keep speculative verification distribution-correct. A draft proposal may change acceptance and speed, not target sampling semantics.

5. **Tests and validation**
   - CPU tests: GGUF metadata/tensor-layout validation, converter section layout, tap-index mapping, byte planner, invalid/missing tensor rejection.
   - GPU parity: GFX900 kernels against a scalar/CPU reference, including block boundaries, sliding-window wrap, mask/anchor rows, and selector tie-breaking if the checkpoint uses the selector.
   - End-to-end owner-run tests: greedy token parity with speculation on/off, sample-distribution checks, context/window wrap, memory pressure, and measured tokens/s/acceptance.

## Progress commits

Commit each independently reviewable stage to this branch. Never leave a large uncommitted batch as the only copy of work. The initial branch point is the `triton` commit above.


## Probabilistic selector sampling

The serving engine supports DFlash2's selector proposal sampling and passes the selected proposal distributions to the target verifier's exact rejection sampler.

Use the llama.cpp-compatible controls:

```bash
basalt serve --spec-draft-n-max 2 --spec-draft-sampling probabilistic --spec-draft-p-min 0
```

- `--spec-draft-n-max N` sets the number of proposed tokens; Basalt accounts for the anchor row internally. The equivalent target window is `--spec N+1`.
- `--spec-draft-sampling probabilistic` samples each selector transition using the request temperature and enables target rejection sampling with the recorded proposal distribution. `greedy` retains argmax selector walks.
- `--spec-draft-p-min P` stops the proposal block at the first position whose maximum conditional selector probability is below `P`. Zero disables this cutoff.

The DFlash assistant and proposal buffers are resident on the target GPU. CPU draft priority and draft-layer offload controls from llama.cpp do not apply to this embedded path. N-gram-map options are a separate drafter and are not combined with DFlash2.


### DFlash draft diagnostics

When `--draft-log` is enabled, each DFlash window also emits a `D` record after its `W` record:

```text
D encoder_ms block_ms candidate:drafted:head_p:head_top_token:head_top_p:q_selected:q_max ...
```

`encoder_ms` measures accepted target-tap ingestion and assistant KV refresh through a stream synchronization. `block_ms` measures the DFlash block from its first input upload through completion of the selector kernel; diagnostic downloads and CPU probability calculations are excluded. The diagnostic mode synchronizes the encoder before the block to keep these timings separate, so `--draft-log` adds synchronization overhead and should not be used for throughput measurements. `head_p` is the drafted token's probability under the transformed full-vocabulary assistant head distribution at temperature 1. `head_top_token` and `head_top_p` identify the highest-probability token and its probability under that same distribution. `q_selected` is the conditional selector probability of the drafted token, or -1 when stopped; `q_max` is the maximum conditional selector probability among the 16 candidates. A drafted token of `-1` marks the first row stopped by `--spec-draft-p-min`; its candidate and `q_max` still describe that row. The `W` record's final time column remains the combined commit-plus-draft interval.


### Shared target-head transforms

The DFlash2 selector uses the target model's shared LM head. Its logit scale and final softcap come from the DRAFT GGUF's `dflash.logit_scale` and `dflash.final_logit_softcapping`, as in llama.cpp; an absent key means no transform. The dynamic convolution coefficients (`*_conv_proj` outputs) are laid out `[token][side][tap][group]`, group fastest.

### Measured status (WX 9100 / gfx900, pack 18.122 GiB with `dflash/gguf`)

Speculation is on by default in the pack's `basalt_config.json` (`spec-draft-n-max 3`, probabilistic,
`p-min 0`); without the extra flags the drafter is off (`--spec 0`).

| config (171-token prompt, temp 0.7, seed 47, 200 tokens) | tok/s | drafts accepted |
|---|---|---|
| no speculation (`--spec 0`) | 6.0 | - |
| **`--spec-draft-n-max 3`, probabilistic, p-min 0 (default)** | **7.6–8.0** | 124/225 (55 %) |
| `--spec-draft-n-max 4` | 6.7 | 127/288 (44 %) |
| `--spec-draft-n-max 5` | 6.6 | 137/325 (42 %) |
| `--spec-draft-n-max 5 --spec-draft-p-min 0.5` | 7.3 | 63/116 (54 %) |
| `--spec-draft-n-max 7 --spec-draft-p-min 0.5` | 5.9 | 115/295 (39 %) |

llama.cpp (ROCm build, same drafter GGUF, same prompt): 8.2–8.7 tok/s with `n-max 5 p-min 0.5`
(at `n-max 3`: 7.7–8.5). 2462-token prompt: llama.cpp 6.9 tok/s / 40 of 68 accepted, basalt 6.1 tok/s /
40 of 85 accepted. The remaining gap is the verify/draft kernel cost (`native_mmvq` Q3_K at ~73 GB/s of
the card's 484 GB/s, i.e. ALU-bound, and the draft block attention scanning its 2048-wide window serially).

Draft parity with llama.cpp (same prompt token ids, greedily matched blocks):
- `inp_noise_embd`, `result_norm`, `result_output` and the selector candidate lists are bit-identical.
- Fixed bugs that broke the drafts before:
  1. `read_windows` (the windowed prompt-tail read) never fed the target taps into the assistant KV, so
     the positions of every window-read prompt segment stayed zero in the assistant rings; the gap grew
     with the prompt length. It now runs `ingest_verify_taps` + `encode_prefill_chunk` after each commit.
  2. `dflash_selector_lattice_kernel` read the candidate ids of row `r-1` from the lattice that another
     block of the same launch had still to write (race, non-deterministic selector scores, drafts like
     `392 392 392`). The lattice is now two launches: top-k per row, then the score edges.
  3. The block attention used one sliding-window start for all 16 rows (`pos0 - window + 1`). llama.cpp
     sets `block_uniform` only for DSpark; DFlash masks per query row: `pos0 + row - window + 1`.
     The difference only shows from `pos0 > ~2033` (window 2048).
- Known remaining difference: `--spec-draft-p-min` compares the selector's top probability against a
  threshold; basalt and llama.cpp differ by ~1 % there (e.g. q_max 0.4847 vs 0.50), which flips a block's
  length at the knife edge and with it the token stream after ~45 tokens.

Measured volume split (basalt, 8-row block): 337 ms prompt read (28.5 tok/s), 7.4 tok/s generation,
verify `170 ms + 40 ms per row`, draft block `57–103 ms`.
