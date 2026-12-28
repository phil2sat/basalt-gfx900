# Muse Glimmer 1.5 30B (`museglimmer`, GGUF architecture `muse-glimmer`)

A dense 30B transformer from Meta, packed from a llama.cpp GGUF as it is (no NVIDIA format). Text inference runs with the
same command as any model: `basalt serve PACK` (or through llama-swap). The converter can also package the Muse Glimmer
1.5 vision projector with `--mmproj`; the model-specific runtime image encoder is not complete yet. The optional DFlash 2
assistant is added separately with `--dflash`.

## Geometry

| | |
|---|---|
| Layers | 52, dense: 32 query heads over 2 KV heads of 128, SwiGLU FFN 19,968 wide, `n_embd` 6,656 |
| Attention | 39 sliding layers with a 2,048 window and rotary positions (theta 500000, **consecutive pairs**); 13 global layers (3, 7, ..., 51) with no rotary positions (NoPE) |
| Norms | centered RMS norms (`1 + w`, folded in the GGUF) before and after attention and MLP; the post norms with eps 1e-8, the rest 1e-5 |
| Attention extras | weightless RMS norm on q and k (the query scale 3.87 is the stored `attn_q_norm` weight), a sigmoid gate on the attention output |
| Embedding | weightless RMS norm on the embedding rows |
| Head | 202,048 tokens, untied; `20 tanh(0.19611613 x / 20)` |

## Pack

`tools/convert/convert.py --gguf MODEL.gguf --out MODEL.basalt` (arch module `tools/convert/arch/museglimmer.py`). Every tensor keeps its GGUF bytes: the quantized projections, embedding and head are served from the `gguf` section as they are
(Q3_K/Q4_K/Q5_K/Q6_K; also Q4_0/Q5_0/Q8_0/IQ4_NL/IQ4_XS), the F32 norms are in it too. There are no routed experts.
When `--mmproj` is supplied, the converter adds `vision/mmproj` and `vision/text_vocab`; `--dflash` adds `dflash/gguf`.
The base text-only pack has neither optional section.

A pack on the WX 9100 (15.98 GiB of VRAM, one card):

| Quant | File | Weights | Fits with 32K context |
|---|---|---|---|
| **Q3_K_M** | 13.68 GB | 12.73 GiB | yes: 0.46 GiB KV + ~0.3 GiB scratch, ~2 GiB left |
| Q4_K_M | 16.94 GB | 15.78 GiB | no (the start refuses and names the shortfall) |

`Amuse-Glummer-30B-v1h-Q3_K_M.gguf` (BeaverAI's finetune of `meta-models/Muse-Glimmer-1.5-30B`) converts in ~70 s
(9 sections, 12.77 GiB). The start checks the card's free VRAM against the weights plus every session's caches and
refuses before it places anything.

## Arithmetic and kernels

Everything is the branch's proven gfx900 path; this model adds two kernels and reuses the shared set:

| Step | Kernel |
|---|---|
| Projections, decode window (≤ 8 rows) | `native_mmvq` on `native_quantize_q8_1` activations (Qwen4Exp's dense decode path) |
| Projections, prompt chunk (≤ 512 rows) | `prefill::mmq` (Qwen4Exp's prompt-expert path); `BASALT_MG_NOMMQ=1` forces the 8-row `native_mmvq` loop for an A/B (same bits) |
| Norms, SwiGLU, residual, embedding dequant | shared `rms_norm_rows`, `swiglu_scaled`, `add_scaled`, `dequant_f32` |
| q/k norm + RoPE + KV write | shared `attn_qk_prepare` (head width 128, `rot` 0 for the global layers, `RopeSpec::consecutive` for the GGUF's normal RoPE) |
| Attention | `attn_decode` / `attn_prompt` (`src/models/museglimmer/kernels/attn.cu`): one wave64 per (head, row block), lane l holds dims l and l+64, causal, a ring of `p % cap` (window on a sliding layer, context on a global one); the decode form splits a long context over up to 8 blocks a head and merges |
| Glue | `rms_norm_rows_noweight`, `attn_gate_mul`, `logit_softcap` (`kernels/glue.cu`) |

KV cache: fp16 (`--kv fp16`, the only format in this build), 1,024 bytes a position a layer; a sliding layer's ring is
2 MiB, a global layer's cache grows with the context. At 32,768 positions: 0.46 GiB.

## Measured (WX 9100, Q3_K_M, 4096 context, greedy)

| | basalt | llama.cpp (ROCm master 9835ebd03, same GGUF, `-ngl 99`, no flash attention) |
|---|---|---|
| Prompt, the model's 148-token chat prompt | 24.4 t/s | 45.3–46.6 t/s |
| Decode, steady (300 tokens, 3 runs, median 2nd half) | **5.20 t/s** (191 ms/token) | **5.95 t/s** (168 ms/token) |
| Decode, server-reported prompt cache | reused (prompt_n 2 on a repeat) | — |

Parity of the first-token distribution (our `/v1/chat/completions` `logprobs` against llama.cpp's `/v1/completions`
`logprobs`; llama.cpp needs `--override-kv tokenizer.ggml.add_bos_token=bool:false` because the server otherwise prepends a
second BOS to a prompt that already starts with one):

- 1-token prompt (`<|begin_of_text|>`): top-6 within 0.01 nats (15 -0.40, 40 -2.46, 198 -3.32, …).
- 2-token prompt: top-5 the same tokens, within 0.02 nats.
- the 148-token chat prompt: top-6 the same tokens in the same order within 0.26 nats — ` to` -0.0, `<|start|>` -13.06
  (llama.cpp -12.88), ` user` -14.94 (-15.10), ` tothe` -15.11 (-15.23), `:` -15.85 (-15.77), `\n` -15.90 (-15.81) — and the
  greedy reply starts ` to=self<|message|>` like llama.cpp's.

Kernel parity (`museglimmer_kernels_parity`, CPU reference in double): `attn_decode` sliding 1.2e-7 / global 6.4e-8,
`attn_prompt` 1.0e-7, the glue 3e-7, the shared `attn_qk_prepare` (NeoX, consecutive, NoPE) q 2e-6, fp16 K/V 1e-3 (one
fp16 step). Microbench in the same test: `attn_decode` T=1 2048 cells 150 µs, 4096 cells 178 µs; `attn_prompt` T=12 211 µs.

Decode phase split (`BASALT_MG_TIMING=1`, T=1, 4096 context, ms per token over the 52 layers):

| phase | ms | note |
|---|---|---|
| attention projections (norm + q/k/v/gate) | 21.4 | isolated `native_mmvq`: q 100 µs, k/v 13 µs, gate 100 µs a layer (117 GB/s Q3_K) |
| attention (qk prepare + kernel + gate) | 7.7 | 39 sliding × 150 µs + 13 global × 178 µs = 8.2 ms — matches the kernels |
| o projection + post norm + add | 11.8 | isolated o 121 µs a layer (127 GB/s Q4_K) |
| FFN (norm + gate + up + swiglu + down + post) | 129.1 | norm+gate 39.1, up 38.3, swiglu 0.7, down 48.9, post 2.1 |
| head (Q6_K 6656 → 202048) | ~6.8 | isolated 6771 µs at 163 GB/s |

Isolated `native_mmvq` bandwidths on this card (ncols 1): Q3_K 6656→19968 606 µs = 94 GB/s, Q3_K 6656→4096 100 µs = 117 GB/s,
Q4_K 19968→6656 597 µs = 125 GB/s, Q4_K 4096→6656 121 µs = 127 GB/s, Q6_K 6656→202048 6771 µs = 163 GB/s; the FFN's three
GEMVs in the engine's order with the quantize calls between them: 1906 µs a layer = 99 GB/s = 99 ms/token, against 129 ms
measured in the engine — so ~30 ms/token of the FFN phase is the small kernels and their gaps (norm, 3 quantizes, swiglu),
and the decode is bandwidth-bound in the Q3_K/Q4_K GEMVs, not in the attention.

## Settings

`basalt_config.json` (the model is dense; no expert keys):

```json
{
  "version": 2,
  "models": [{ "model": "/models/museglimmer/Amuse-Glummer-30B-v1h-Q3_K_M.basalt", "alias": "museglimmer",
               "gpu": "0", "max-context": 32768, "kv": "fp16", "parallel": 1 }],
  "engine": { "prefill": 512, "spec": 0 },
  "server": { "host": "0.0.0.0", "port": 8080 }
}
```

- The context is capped by the metadata (1,048,576); the default is 32,768.
- A DFlash 2 assistant is optional: include it with `--dflash`; a base pack does not contain one.
- Muse Glimmer image inference is not ready yet. `--mmproj` packages the projector, but the current encoder implementation
  does not implement Muse Glimmer 1.5's ViT geometry and attention.
- Conversations: the checkpoint's running state is the KV cache plus the position (`running_state`), so prompt caching and
  the conversation cache work.

## Vision: packaging versus runtime

The converter accepts `--mmproj MMPROJ.gguf` for Muse Glimmer 1.5. It writes the original projector to
`vision/mmproj` and a tokenizer-only GGUF to `vision/text_vocab`; the pack format and source metadata are therefore
ready to carry vision data. This does **not** make the pack image-capable yet.

The runtime has the dense-weight lending mechanism: it reuses the `NativeDense` projection slab, runs the encoder in that
same allocation, and restores each original quantized projection to its original address. This avoids an expert cache,
which Muse Glimmer does not have, and preserves captured graph pointers. The current generic `CpuEncoder` / `HipEncoder`
still implements a different 1,152-wide, patch-16 vision tower with global attention. Muse Glimmer 1.5 needs its own
ViT-G/14 path, including patch-pair temporal merging, 2D RoPE, sparse window attention, inverse raster permutation,
video spatial pooling and the adapter / projection layers. Until those kernels and their parity tests are in place,
`--vision` must remain disabled for Muse Glimmer.

## Chat, tokens

- Tokenizer: llama4's o200k BPE (`tokenizer.ggml.pre = llama4`) with `ignore_merges`: the shared `pretok_cased` split
  (`src/program/tokenizer/pretok_cased.cpp`) and the o200k pattern in `tools/tokenizer.py` for `llama4`/`gpt-4o`. The
  rendered chat prompt tokenizes to the release's own 148 tokens.
- Chat template: the pack's `tokenizer/chat_template.jinja` (the ATEM protocol), rendered by the server's Jinja engine;
  `bos_token` is supplied by the dialect because the template opens with it.
- Reply: channels `<|start|>assistant to=RECIPIENT<|message|>...` ended by `<|eom|>` (more channels) or `<|eot|>` (the turn
  ends); `to=self` is the thinking, `to=user` the answer, `to=NAME` a tool call written as an ATEM block:

```
<|start|>assistant to=get_time<|message|><atem:function_calls>
<atem:invoke name="get_time">
<atem:parameter name="tz">Europe/Berlin</atem:parameter>
</atem:invoke>
</atem:function_calls><|eot|>
```

  `serve/models/museglimmer.py` parses the channels and the parameters (JSON for lists, objects and numbers, the text
  otherwise). Reasoning effort: `low`, `medium`, `high`, `xhigh` (the template's levels).
- EOS: `<|eot|>` and `<|end_of_text|>`; the turn token is `<|start|>`, the reply role `assistant`.

## Open work

1. **Attention kernel speed.** `attn_decode` is 426 µs for 512 cells × 32 heads (≈ 2.4 GB/s of KV) and `attn_prompt`
   519 µs for 12 rows: the per-key shuffle chain is latency bound. Unrolling several keys per step (4 scores in flight)
   and reading the KV rows as `half2` pairs is the first lever; at 32K context the 13 global layers' decode attention is
   estimated ~40 ms/token at today's kernel.
2. **Prompt speed.** 24 t/s against llama.cpp's 53: the prompt GEMM is `prefill::mmq` at 512-row chunks; the
   `prefill::Gemm` (dequant + hipBLAS) path and larger chunks are the A/B to measure.
3. **Muse Glimmer 1.5 vision runtime.** The converter already embeds `vision/mmproj` and the tokenizer-only
   `vision/text_vocab` when given `--mmproj`. Dynamic loading now borrows the dense projection slab in place and restores
   the original quantized matrices to their stable addresses afterwards. The actual vision forward is still missing:
   patch-14 preprocessing, temporal patch-pair merge, 2D RoPE, sparse window attention and the 1.5 video pooling / projector
   path must match upstream `conversion/muse_glimmer.py` and `tools/mtmd/models/muse-glimmer.cpp`.
4. **KV formats** `fp8`, `int8`, `nvfp4` (upstream's `--kv`): only fp16 here.
5. **Prefill/prompt-cache grid**: upstream checks `--prompt-cache-every` against a 16-row grid (a cut inside a chunk's
   first window can switch rows from prompt to decode arithmetic); this build's rows do not depend on the cut (both paths
   give the same bits on the 148-token prompt: `BASALT_MG_NOMMQ=1` A/B).
6. **`gpu-mode split`** over several cards: upstream cuts the layers; here one card (the dense model fits one card as
   Q3_K_M).
7. **Not implemented yet:** `--parallel` > 1 (batch slots; `max_slots` is 1), conversation parking to disk
   (`save_cells`/`restore_cells`), SLEEP (`set_low_memory`), `basalt-probe` (`probe_env`), and the pack's own vision
   tower. `row_logprobs` (the API's `logprobs`) and the checkpoint running state (prompt cache) work.
8. **Diagnostics:** `BASALT_MG_TIMING=1` prints the GPU milliseconds of each forward phase (attn_proj, attn, attn_out,
   ffn) to stderr; `BASALT_MG_NOMMQ=1` forces the 8-row `native_mmvq` loop for a prompt A/B.
