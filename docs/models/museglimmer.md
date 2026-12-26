# Muse Glimmer 1.5 30B (`museglimmer`, GGUF architecture `muse-glimmer`)

A dense 30B transformer from Meta, packed from a llama.cpp GGUF as it is (no NVIDIA format). Runs with the same command as
any model: `basalt serve PACK` (or through llama-swap). Text only in this build: the vision tower and Meta's DFlash 2
drafter are not packed (see [open work](#open-work)).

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

`tools/convert/convert.py --gguf MODEL.gguf --out MODEL.basalt` (arch module `tools/convert/arch/museglimmer.py`). Every
tensor keeps its GGUF bytes: the quantized projections, embedding and head are served from the `gguf` section as they are
(Q3_K/Q4_K/Q5_K/Q6_K; also Q4_0/Q5_0/Q8_0/IQ4_NL/IQ4_XS), the F32 norms are in it too. There are no routed experts and no
side sections (no `hc8`, no `mtp/*`, no `vision/*`).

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

| | basalt | llama.cpp (ROCm, same GGUF) |
|---|---|---|
| Prompt | ~24 t/s | ~53 t/s |
| Decode | ~5.5 t/s | ~6.1 t/s |

Parity of the first-token distribution (`--diag-logits` against llama.cpp's `/v1/completions` `logprobs`):

- 1-token prompt (`<|begin_of_text|>`): top-6 logits within 0.01 nats of llama.cpp's (15 at -0.40, 40 at -2.46, ...).
- 2-token prompt: top-5 the same tokens, within 0.02 nats.
- the 148-token rendered chat prompt: top-6 the same tokens, within 0.25 nats at the tail (328 at logprob 0; then
  200022, 1941, 153830, 38, 198) and the greedy text starts ` to=self<|message|>` like llama.cpp's.

Kernel parity (`museglimmer_kernels_parity`, CPU reference in double): `attn_decode` sliding/global max abs 1.1e-7,
`attn_prompt` 1.5e-7, the glue 3e-7. Microbench in the same test: `attn_decode` T=1 window 64 = 58 µs, global 512 cells =
426 µs, `attn_prompt` T=12 = 519 µs.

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
- No drafter (`--spec` > 1 is refused): the pack carries none.
- No images (`--vision` is refused): the vision tower is not packed.
- Conversations: the checkpoint's running state is the KV cache plus the position (`running_state`), so prompt caching and
  the conversation cache work.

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
3. **Vision tower** (ViT-G/14 + projector) and **DFlash 2 drafter** from the release are not packed; upstream's
   `checkpoint_museglimmer*.py` and `src/models/museglimmer/vision/`, `drafter*.cpp` are the reference.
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
