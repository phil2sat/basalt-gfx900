# Mistral 5 Nano (`mistral5`, `nemochonk`)

Mistral 5 Nano, 95B-A7B, IQ2_XXS experts on the AMD `gfx900` build (Radeon Pro WX 9100): the fork's engine
(`src/models/mistral5/`), the qwen4exp code paths (prefill `Gemm`/`mmq`, `ExpertCache` + `ExpertPool`, the plan-based
MoE dispatch), and the serve dialect ([`serve/models/mistral5.py`](../../serve/models/mistral5.py)). This page records
what was measured, what was wrong and what is still open.

## Geometry and pack

| | |
|---|---|
| blocks | 40: 32 DeltaProduct (GDP: 24 heads d128 v64, r = 3, conv 4), 8 sparse attention (SDSA: 16 heads × 256, 1 KV head, indexer 4 × 128, top-2048) |
| FFN | 28 MoE (512 experts, top-10, latent 768, ff 4096, 1 shared expert), 4 dense MLP (ff 12288), 8 without |
| width | `n_embd` 3072, 3 residual streams, vocabulary 262144, context 1048576, relu² cap 16 |
| packed types | 518 F32, 184 Q6_K, 123 Q8_0, 87 Q5_K, 72 F16 (only `hc_*` mixes), 8 IQ2_XXS |
| experts | blob 1.92 MiB, arena 22.7 GiB pinned (`cudaHostRegister PORTABLE`, no HUGETLB), 4994 VRAM slots (9.4 GiB) |
| sampling defaults (pack) | `general.sampling.{temp 1.0, top_p 1.0, min_p 0.005, top_k 0}` |

## Machine and build

- i7-4790K (4 cores / 8 threads, AVX2), 31 GiB RAM, WX 9100: 16 GB HBM2, **wave64**, no matrix cores, PCIe 3.0 ~12 GB/s.
- `BASALT_HIP_ARCH=gfx900`, `-DBASALT_MODELS="qwen4exp;mistral5"`, `make -C build-gfx900 -j 8 basalt`.
- serve config: `max-context 32768`, `kv bf16`, `prefill 2048`, `spec 0`, `ram-reserve-mib 1024`,
  `checkpoint-pool-mib 2048`, `expert-profile data/profiles/mistral5-40x512.prof`.

## Measurements (gfx900)

Prefill of a 4600-token prompt, chunks of 2048 (`MISTRAL5_PREFILL_TIME`), seconds:

| | chunk 1 (2048) | chunk 2 (2048, > 2048 → indexer) | chunk 3 (503) |
|---|---|---|---|
| dense GEMM | 5.10 | 5.00 | 1.55 |
| GDP | 1.00 | 0.98 | 0.24 |
| SDSA | 0.42 | **32.42** | 7.97 |
| MoE host | 0.36 | 0.35 | 0.09 |
| MoE device | 8.59 (copy stream 7.70) | 8.64 | 3.01 |

- 4599 tokens in 76.4 s = **60 tok/s** end to end (before the per-row MQA attention kernel, since reverted: 150.2 s).
- 2051-token prompt, `--prefill 2048`: 16.25 s = **126 tok/s**; 24 tokens: 1.5 s (bf16 GEMM) / 2.2 s (f32 GEMM).

Decode:

| run | result |
|---|---|
| 400 tokens greedy, 24-token prompt | 23.85 s = **16.8 tok/s**, cache 56.4 % (63144 / 112000), 48856 on the CPU |
| 19-token warm request | 4 tokens in 255 ms = 15.7 tok/s, cache 91.9 % (1029 / 1120) |
| per-token sections (`MISTRAL5_TOKEN_TIME`) | GDP 17.6, SDSA 7.6, FFN 28.2, embed+head 3.6 ms ≈ 57 ms → 17–18 tok/s |
| MoE sections | router 1.9, top-k 1.6, latent_down 0.6, route_copy 0.7, hits 9.7–12.6, promo+cpu 0.1, tail 10.9 ms |
| SDSA split-K (decode) | 136.5 → **7.6 ms/token** at 2114 context |

Reference points on the same card: qwen4exp 35.5 tok/s decode / 234–268 tok/s prefill (95 % hits), llama.cpp ~25 tok/s /
177 tok/s.

### Kernel and subsystem timings (measured in the sessions of 12-21/12-22)

Per token, sections (`MISTRAL5_TOKEN_TIME`, 24-token prompt, 4 decode tokens; the splits synchronise, so they read a
little high):

| section | ms/token | share | note |
|---|---|---|---|
| GDP (32 blocks) | 15.0–17.6 | ~30 % | projections + conv + DeltaProduct scan + out projection |
| SDSA (8 blocks) | 7.6 | ~13 % | was 136.5 before the split-K attention rewrite (2114 context) |
| FFN / MoE (28 blocks) | 26.0–28.2 | ~48 % | detailed below |
| embedding + head | 2.0–3.6 | ~5 % | `output.weight` Q5_K (553.6 MB) + sampling |
| **token** | **~53–57** | 100 % | 17–18 tok/s |

MoE block sections (`MISTRAL5_TOKEN_TIME`, one token, T = 1):

| section | ms/token (28 blocks) | what |
|---|---|---|
| router | 1.9 | `f32_rows_dot` 512 × 3072 (was 12.5 before the parallel top-k; 1.7 with the BF16 copy, now F32 again) |
| top-k | 1.6 | `router_sigmoid_topk` (sigmoid + bias + 10 rounds of argmax) |
| latent_down | 0.6 | 3072 → 768 GEMV per block |
| route copy | 0.7 | doorbell: latent + ids + weights to mapped pinned memory, host reads them |
| hits | 9.7–12.6 | the 5–6 VRAM residents: `native_expert_grouped` (Q4/Q5 quantised dots, 1 row a group) |
| promo + cpu | 0.1 | `combine_weighted_rows` + the CPU pool's result copy (the pool overlaps the GPU launch) |
| tail | 10.9 | shared expert 3072→4096→3072 + latent_up 768→3072 + routed RMS norm |
| **MoE total** | **~26–28** | |

SDSA block (`MISTRAL5_SDSA_TIME`, decode): proj (`attn_q/k/v` + `indexer.attn_k` GEMVs) → split-K attention 16 heads ×
chunks of 128 cells → merge → `attn_output`. The whole block is 7.6 ms/token at 2114 context (136.5 ms before: one warp
per head per cell with the top-k on the host).

Prefill, 4600-token prompt, chunk 2048 (`MISTRAL5_PREFILL_TIME`, seconds, one chunk each):

| op | chunk 1 (2048, dense window) | chunk 2 (2048, indexer path) | chunk 3 (503) |
|---|---|---|---|
| dense GEMM (bf16, `Gemm::bf16` → hipblasSgemm f32) | 5.10 | 5.00 | 1.55 |
| GDP (conv + scan + norms) | 1.00 | 0.98 | 0.24 |
| SDSA + indexer | 0.42 | 32.42 | 7.97 |
| MoE host (routing, gather, scatter) | 0.36 | 0.35 | 0.09 |
| MoE device (expert MMQ + staging copies) | 8.59 | 8.64 | 3.01 |
| copy stream span (staging H2D) | 7.70 | 7.35 | 2.11 |
| **chunk** | **15.5** | **47.9** | **12.9** |

Rates: dense GEMM ≈ 4 TFLOP/s; expert MMQ ≈ 830 GFLOP/s (258 GFLOP a layer for 2048 tokens); the 32.4 s of chunk 2
are 2048 rows × 2048 selected cells × 2 KB (MQA K/V) × 8 layers, at the time served by 4 warps a block (16 blocks a row,
3 of 4 warps idle). The per-row MQA kernel (one block a row, all 16 heads sharing the K/V row) cut the whole 4600-token
prefill from 150.2 s to 76.4 s; not in the tree today.

Sampler (wide path, top_k 0, 262144 entries, 4 radix passes of 8 bits, one row): the histogram kernel counts all
262144 entries (256/256 bins match a host histogram); the wave-scan bin offsets were wrong (bin 255 block 0 at
162,379 instead of 260,411, max 186,299) and the warp-ballot scatter wrote 147,263 of 262,144 slots in pass 0
(27,491 with a stable scatter and the wrong offsets); both replaced by the serial scan/scatter, since when the wide path
returns sensible ids again.

## Accuracy against the CPU reference

`build-gfx900/mistral5_ref` (fp32 oracle, matches llama.cpp) vs the GPU logits:

| comparison | mean abs Δ | max | top-100 corr | argmax |
|---|---|---|---|---|
| 1-token prompt | 0.062 | 0.465 | **0.998** | same |
| 24-token prompt | 0.169 | 1.817 | 0.982 | same |
| 25-token prompt | 0.229 | 1.847 | 0.964 | same |
| 24 tokens with dense GEMM in f32 | 0.188 | 1.911 | 0.976 | same (no gain, reverted) |

- `blk.0.attn_q` row 0, token 1: exact float64 dot **-0.27907**, GPU f32 **-0.27907**, CPU reference **-0.27858**.
  The oracle does not dot in f32 for quantized weights: it calls ggml's `vec_dot`, which quantizes the activation to
  q8_K first (llama.cpp's CPU dot). A GPU-vs-oracle comparison therefore always reads ~0.985–0.995 although the GPU's
  f32 value is the exact one; the 0.995–0.999 in `PORT_PLAN.md` is oracle-vs-llama.cpp, not GPU-vs-oracle.
- Per block (trace of block 0 at 2 tokens, `MISTRAL5_REF_TRACE=0` / `MISTRAL5_GPU_TRACE=0`): attn_norm exact
  (0.625612 both), wq rms 1.0853 vs 1.0847 (0.055 %), gdp_wo 0.5544 vs 0.5532, ffn_down 11.906 vs 11.943 - about
  0.1–0.3 % per block, the source of the 0.1–0.2 logit drift at the end.
- Prefill chunking is consistent: 2051 tokens with `--prefill 4096` (every row through the indexer path) vs
  `--prefill 2048` (chunk 1 dense, chunk 2 indexer): corr 0.9954, same argmax 1032.

## Bugs found and fixed

The card is **wave64** and HIP's default shuffle width is `warpSize` = 64; a 32-lane group must name its width.

| | cause | symptom | evidence | fix |
|---|---|---|---|---|
| 1 | `__shfl_*_sync` without `width`, 32-bit `__ballot_sync(0xffffffff, …)` in 32-lane groups (`kernels/cuda/sampler.cu`) | wrong greedy picks, duplicated/wrong top_k lists, wrong wide prefix sums: nonsense at temperature > 0 | - | `width = 32`, `ballot32()` (`__ballot(pred) >> (threadIdx.x & 32)`) |
| 2 | radix histogram `s_wave_hist[wave][d] += …` over 4 items without atomics | lost counts, scrambled sort | histogram check: 256/256 bins equal to a host histogram | `atomicAdd` |
| 3 | radix bin-offset scan (two-stage wave scan) | **bin 255 block 0 at 162,379 instead of 260,411**, max offset 186,299 instead of ~262k → scatter wrote into `w.ids` (key bits), rest of the row left zero | bin 0 block chain was right (0, 9, 19, … 2305 + 3 = 2308) | serial 256-bin prefix (one thread) + simple stable scatter per block - the wide path (top_k 0) samples sensible ids again |
| 4 | `warp_scan_incl` and `k_router` without `width = 32` (`models/mistral5/kernels/ops.cu`) | indexer top-k with junk ids: every prompt > 2048 and every decode step past 2048, and the decode router picked wrong/duplicate experts | - | `width = 32` |
| 5 | router dot in BF16 (84 MiB) | every router logit rounded, a flipped expert is a wrong token | - | F32 dot on the pack rows (3 ms instead of 1.7 ms a token) |
| 6 | `cpu_rows` as a `std::vector` filled from `cudaHostAlloc`, freed with `cudaFreeHost(vector.data())` | `prefill mmq: quantize: invalid argument`: the CPU share never ran | code | raw page-locked buffer (`1ee69285a`) |
| 7 | penalty history uploaded only when `!greedy` | engine exit `penalty_last_n … needs a history` for a penalty without temperature | code | history whenever `penalty_last_n > 0` |
| 8 | `bos_token` / `eos_token` not passed to Jinja | prompt started at `[SYSTEM_PROMPT]` (17) instead of `<s>` (1); assistant turns without `</s>` | token list `[1, 17, …]` | `modelfile.special_tokens()` → `Service.special_tokens` → `_render` |
| 9 | `<think>` prefill translated to `[THINK]` and appended | thinking never closed: 600 tokens, no `[/THINK]` | A (`[THINK]` + list) 600 ∞, B (literal `<think>`) `[/THINK]` at 378, C (no prefill) at 363 | drop the trailing assistant message when the template has no generation prompt (llama.cpp's `chat_mark_continuation`) |

Every place carries a comment with the cause and the symptom it produced.

## Serve / template

The rendered mistral5 prompt now matches llama.cpp:
`<s>[SYSTEM_PROMPT]…[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]…[/INST]`.

- `chat_template_kwargs.reasoning_effort` reaches the template (`low/high/max`; `medium` → `high`, `xhigh` → `max`; the
  template's default stays `high`).
- the effort works on the model: greedy with a 29-token prompt, `low` closes thinking at ~420 tokens (`[/THINK]` = token
  35), `high` ran into the 512 cap.
- a trailing assistant message is continued only when the template has a generation prompt (Qwen); mistral5's has none,
  so it is dropped, as llama.cpp does.
- the dialect stops at `</s>`, thinks in `[THINK] … [/THINK]`, calls tools as `[TOOL_CALLS]NAME[ARGS]{json}`, and the
  parser strips the model's own `[THINK]`.

## Pros

- Prompt, template and sampling path behave like llama.cpp (BOS, `</s>`, effort, no forced thinking).
- Sparse attention beyond 2048 is consistent (prefill chunk variants corr 0.9954) and 18× faster in decode (split-K).
- The wave64 failure class in the sampler and the model kernels is closed and documented in place.
- Expert cache: 91 % hits on short prompts, 56–59 % on long runs (4994 slots, 9.4 of ~10.4 GiB free).

## Cons / open

- **Decode 15–17 tok/s** vs qwen4exp 35.5 and llama.cpp ~25: no speculative/MTP window (T = 1), no CUDA graphs (~1000
  launches a token), no matrix-core / fused paths, KV in f32, router now 3 instead of 1.7 ms a token.
- **Prefill 60–126 tok/s** vs qwen4exp 234–268: the per-row sparse attention dominates chunk 2 (32.4 of 47.9 s); the
  per-row MQA kernel (one block a row, all 16 heads sharing the K/V row) was measured at 150 → 76 s for 4600 tokens but
  is not in the tree; expert MMQ 8.6 s a chunk (~830 GFLOP/s); dense GEMM 5 s (~4 TFLOP/s).
- The prefill CPU share only takes experts with ≤ 8 rows (none in a 2048 chunk).
- GPU-vs-oracle parity stays ~0.985–0.998 because the oracle quantizes activations; an exact f32 oracle and f32 prefill
  would be needed for a real 0.999 statement (the attempt was too slow and was reverted).
- "start reply with" of the UI is ignored for mistral5 (as in llama.cpp).
- The wide sampling path (top_k 0) is correct but serial in its scan and scatter (one thread per block).
