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

### Kernel attribution: what ran, what it cost, why this one

Per token, derive every rate from the pack sizes and the measured section times (weights at the pack's mix: Q5_K
0.6875 B/param, Q6_K 0.8203, Q8_0 1.0625, F32 4):

| kernel / op | work per token | measured | derived rate | why this one, and why not the other |
|---|---|---|---|---|
| head GEMV `iq_mmvq` (Q5_K, 3072→262144) | 553.6 MB weights | 2.0–3.6 ms (incl. embed row + sampling) | **154–277 GB/s** | the same kernel as the projections; 262144 output rows give full occupancy, so this is what `iq_mmvq` reaches on this card |
| GDP projections (`proj` → `iq_mmvq`, 32 blocks) | ≈ 61.7 M params a block (attn_q 9.4, k 28.3, v 14.2, gate 4.7, out 4.7, beta/alpha 0.3) ≈ 1.5 GB | 15.0–17.6 ms including conv + recurrence + norms | ≈ 90–105 GB/s (weights) | Q5_K/Q6_K/Q8_0 GEMVs; one pass each; the 1.57 MB f32 state a block (24 × 128²) is read and written once in `gdp_scan` (100 MB a token) |
| delta-product scan (`gdp_scan`, 24 heads) | 3 steps × 24 heads × 128×128 state, f32 | inside the GDP 15–17.6 ms | - | one block a head, state in registers; qwen4exp's verified kernels |
| SDSA projections + split-K attention (8 blocks) | ≈ 28.7 M params a block (attn_q 12.6, out 12.6, indexer q_b 1.6, k/v 1.6, indexer k 0.4) ≈ 172 MB, + 2048 cells × 2 KB K/V a layer = 34 MB | 7.6 ms | ≈ 27 GB/s | split-K (`k_sdsa_attend_split` / `k_sdsa_merge`, 128-cell chunks): 16 heads × 16 chunks instead of 16 heads serial - 136.5 → 7.6 ms at 2114 context. Before: one warp a head, one cell loop, host top-k |
| MoE router `f32_rows_dot` | 512 × 3072 f32 = 6.29 MB a block, 176 MB | 1.9 ms | ≈ 93 GB/s | F32 on the pack rows. The BF16 copy (84 MiB, `bf16_gemv_fp32_mmvf`) measured 1.7 ms but rounds every router logit and can flip an expert (= wrong token) - rejected |
| MoE top-k `router_sigmoid_topk` | 512 sigmoids, 10 argmax rounds, one block | 1.6 ms | - | replaces the 12.5 ms serial scan (the top-10 kernel is 1.6 ms of which most is the 10 block-wide reductions) |
| latent_down (3072→768) | 2.36 M params ≈ 1.8 MB a block, 50 MB | 0.6 ms | ≈ 84 GB/s | `iq_mmvq`, one launch |
| expert hits `native_expert_grouped` (5–6 residents) | 5.5 × 1.92 MB = 10.6 MB a block, 296 MB | 9.7–12.6 ms | **≈ 24–30 GB/s** | the slowest part: one row a group, the grouped kernel is latency-bound (the same data as a plain `iq_mmvq` per expert would read at 40–90 GB/s). Tried and kept: the grouped form saves one launch a expert; the CPU pool for the misses overlaps it (0.1 ms for the copy-back) |
| shared expert + latent_up + routed norm (tail) | 25.2 M (shexp) + 2.36 M (latent_up) params ≈ 20 MB a block, 554 MB | 10.9 ms | ≈ 51 GB/s | `proj_from` → `iq_mmvq` twice + relu² + add; the shexp weights are Q6_K, 3072→4096→3072 |
| CPU misses (`ExpertPool`, 0–4 a block) | 1.92 MB a miss from RAM (page-locked), 3 workers + host | overlapped, promo+cpu 0.1 ms | - | qwen4exp's pool; a miss runs beside the GPU hits |
| token total | ≈ 2.0 GB weights (VRAM) + ≈ 0.15 GB KV/state | **53–57 ms** | ≈ 40 GB/s of the card's 484 GB/s | 17–18 tok/s |

Prefill, per 2048-token chunk, derived from the chunk splits:

| op | work | measured | derived rate | why, and why not |
|---|---|---|---|---|
| dense `Gemm::bf16` (dequant to bf16 scratch, hipblasSgemm on f32 images) | ≈ 3.6 Gparams → ≈ 15 TFLOP | 5.10 s | ≈ 3 TFLOP/s | gfx900 has no matrix cores, so the f32 images are the compute. An f32 path (`Gemm::f32`, `dequant_f32` weights, no bf16 rounding) was built and measured: 5.0 s, same rate, **no accuracy gain** (24-token parity 0.976 vs 0.982) - reverted |
| expert MMQ (`prefill::mmq`, W stays quantised, activations q8_1) | 2048 × 10 × 28 × 12.6 MFLOP = 7.2 TFLOP; 9352 non-resident blobs × 1.92 MB = 18 GB staged | 8.59–8.64 s (copy stream 7.7 s) | ≈ 840 GFLOP/s; staging ≈ 2.3 GB/s over PCIe 3.0 | llama.cpp's MMQ. An f32 dequant + Sgemm expert path was tried: no parity gain, slower - reverted. The staging copy runs on a second stream with a 32-slot ring and 8 experts look-ahead; 1.92 MB a copy reaches only 2.3 GB/s of the ~10 GB/s the link has |
| SDSA chunk 1 (dense window, 2048 rows) | 2048 rows × ≈ 1024 keys × 2 KB × 8 layers | 0.42 s | - | `k_sdsa_attend_rows` (4 rows a block, 128 threads) over all visible keys |
| SDSA chunk 2 (indexer path, 2048 rows) | 2048 rows × 2048 selected cells × 2 KB = 8.4 GB a layer, 67 GB | **32.42 s** | ≈ 2.1 GB/s | each row attends its own top-2048 cells; with 4 rows a block and one warp active (`t >= T` leaves 3 of 4 idle) this is the whole prefill bottleneck. The per-row MQA kernel (one block a row, 16 heads share the K/V row) measured 150.2 → 76.4 s end to end; not in the tree |
| GDP prefill (`gdp_conv_rows` + `gdp_scan_rows`) | 2048 tokens, 24 heads | 1.00 s | - | one block a head, 512 threads, state in registers |
| MoE host (`h_latent`/`h_ids` D2H, sort, gather) | 2048 × 768 f32 + 2048 × 10 ids/weights | 0.36 s | - | grouping by expert on the host, one upload of the sorted row ids (no per-expert copy) |
| sampler wide path (top_k 0) | 262144 entries, 4 radix passes | not timed; serial scan 256 adds, serial scatter 1024 elements a block | - | the wave-scan offsets were wrong (bin 255 at 162,379 instead of 260,411) and the ballot scatter wrote 147,263 of 262,144 slots; correctness over speed here |

Tried and rejected, with the number that decided it:

- dense GEMM in f32 (no bf16 rounding): 0.976 vs 0.982 top-100 parity, same 5.0 s - reverted.
- expert dequant to f32 + Sgemm: no parity gain over MMQ, slower - reverted.
- oracle in exact f32 (`MISTRAL5_REF_EXACT`): > 4 min for 24 tokens - aborted; the normal oracle quantises activations
  to q8_K itself (it reported -0.27858 where the exact dot is -0.27907, the GPU -0.27907).
- router in BF16: 1.7 ms vs 1.9 ms F32, flips experts - rejected.
- PCIe share of the misses (`--pcie-frac`): 0.55 gave 20.1 tok/s at 78.1 % hits and 13.7 % over PCIe, but qwen4exp on
  one card has none; default 0 (`pcie_num_ = 0`), flag retained.
- prefill CPU share (`g_prefill_cpu_share` 0.6): only experts with ≤ 8 rows qualify (qwen4exp's `MAXT`); a 2048 chunk
  has ~40 rows an expert, so it takes none.
- prefill SDSA per-row MQA kernel: 150 → 76 s, reverted with the rest of that rework; the biggest remaining prefill win.

### Every run recorded (chronological)

Serve runs (llama-swap, port 12434), engine log lines as written:

| when | request | prompt | decode | cache | note |
|---|---|---|---|---|---|
| 12-21 21:03 | 149-token prompt, 70.2 % run | 147 reused + 2 read in 827 ms (2.4 tok/s) | 109 in 6756 ms = **16.1 tok/s** | 70.2 % (21435 / 30520) | 0 drafts, 1 checkpoint, coherent |
| 12-21 21:10 | 2115-token prompt | 0 reused + 2115 read in 29595 ms (71.5 tok/s) | 1347 in 243891 ms = 5.5 tok/s | 73.7 % (277992 / 377160) | long run with the 8-worker pool, pre-indexer-fix |
| 12-22 06:37 | 6169-token prompt, temp 0.7, top_k 0 | read (no timing line, killed) | 172 tokens, then `IndexError: token id -1075784949` | 58.1 % (27962 / 48160, 20198 on CPU, 0 PCIe) | the "best run" whose log was sent |
| 12-22 08:47 | warm request, greedy | 19 tokens in 2022 ms (9.4 tok/s) | 4 in 255 ms = **15.7 tok/s** | 91.9 % (1029 / 1120) | after the wave64 sampler fixes, router F32 |
| 12-22 09:08 | warm request, greedy | 19 in 2188 ms (8.7 tok/s) | 4 in 344 ms = **11.6 tok/s** | 91.9 % (1029 / 1120) | |

Decode rates seen in the CLI: 16.8 tok/s (400 tokens in 23845 ms, 56.4 % hits, 48856 CPU), 20.4 tok/s (32 tokens in
1566 ms at temp 0.7 top_k 20 seed 1), 22.6 tok/s (6 tokens in 266 ms greedy). With `--pcie-frac 0.55`: 20.1 tok/s at
78.1 % hits and 13.7 % over PCIe.

Prefill rates: 23 tokens in 1495 ms (bf16 GEMM) / 2227 ms (f32 GEMM); 24 tokens 1573 ms; 2051 tokens 16254 ms = 126 tok/s;
4599 tokens in 150.19 s = 30.6 tok/s before the per-row MQA kernel, in 76.45 s = 60 tok/s with it (chunk table above);
2113 tokens ~27.6 s = ~76 tok/s and a 65-token second chunk ~13 s before the device indexer; 2115 tokens 29.6 s = 71.5 tok/s
in the serve run of 21:10.

CPU reference (`mistral5_ref`): 1 token 8.48 s, 25 tokens 30.42 s, 24 tokens 31.22 s, 25 tokens 31.45 s (whole forward).
The exact f32 oracle (dequantised weights, f32 dots) took > 4 min for 24 tokens and was aborted.

Accuracy runs:

| run | value |
|---|---|
| 1-token prompt, GPU vs CPU ref | mean abs Δ 0.062, max 0.465, top-100 corr **0.998**, argmax 1035 both |
| 24-token prompt, bf16 dense GEMM | 0.169 / 1.817 / **0.9923** / argmax 1295 |
| 25-token prompt | 0.229 / 1.847 / **0.9847** / argmax 1381 |
| 25-token prompt, after the router F32 change | 0.9847, top-5 identical |
| 24-token prompt, dense GEMM in f32 | 0.188 / 1.912 / 0.9762 / argmax 1295 (no gain) |
| 2051 tokens, `--prefill 4096` vs `--prefill 2048` | corr **0.99541**, argmax 1032 both |
| block 0 trace, 1 token | attn_norm 0.707973 / 0.707973; wq 2.379323 / 2.377624; wv 3.894868 / 3.892927; mixed 0.049368 / 0.049350; beta 0.707220 / 0.706932; g 853.183 / 852.624; gdp_wo 0.430885 / 0.430535; streams_attn 0.026130 / 0.026127; ffn_norm 1.300423 / 1.299971; ffn_up 1.521869 / 1.520440; relu² 5.759027 / 5.754816; ffn_down 20.713616 / 20.699639 |
| block 0 trace, 2 tokens (position 1) | attn_norm 0.625612 / 0.625612; wq 1.084674 / 1.085272; wv 1.510648 / 1.511214; beta 0.619013 / 0.618927; g 1322.939 / 1325.697; gdp_wo 0.553189 / 0.554361; streams_attn 0.028418 / 0.028451; ffn_norm 1.330344 / 1.332334; ffn_up 1.635949 / 1.638410; relu² 3.659497 / 3.645319; ffn_down 11.942615 / 11.905760 |
| 24-token block table, `l_out` rms per block (ref / GPU) | b0 0.635 / 0.556, b5 0.849 / 0.735, b19 0.620 / 1.130, b25 1.470 / 6.156, b36 4.637 / 3.828, b39 6.978 / 7.696 (last position; the pre-indexer build) |
| `blk.0.attn_q` row 0, token 1 | exact float64 -0.27907, GPU f32 -0.27907, CPU ref -0.27858 |
| 24-token prompt greedy sequence | 1295, 1381, 1044, 43321, 1295, 1381 (a 4-cycle after 6 tokens) |

Reasoning effort A/B (29-token prompt, greedy, max 600, `MISTRAL5_*_TRACE` off): `[THINK]` + "Denk Prozess: 1." prefill:
600 tokens and **no `[/THINK]`**; literal `<think>` + list: `[/THINK]` (token 35) at line 389 (~378 tokens); no prefill
(prompt ends `[/INST]`): `[/THINK]` at line 374 (~363). Separate run at low effort, 29-token prompt: `[/THINK]` at ~420;
high effort: no `[/THINK]` within 512.

Sampler debugging runs (wide path): histogram total 262144 (bins 0, 1, 255: 2308, 687, 1733 - zero bins differing from a
host count); scan bin 0 block chain 0, 9, 19, … 2305 (+3 = 2308), bin 255 block 0 = 162379 (expected 260411), max offset
186299; scatter output non-zero entries 147263 (warp-ballot version, pass 0) and 27491 (stable scatter with the wrong
offsets); after the fix the wide path samples 7583, 2594, 1258, 5886, 10793, 224948, 11143.

Crashes and errors seen on the way: `SIGSEGV at 0x55BA700AE6A0 in reading the prompt, from token (0)` (the long prompt,
before the device indexer); GPU memory fault in `k_sdsa_attend_row_mqa<8>` (grid 512, block 512); `prefill mmq: quantize:
invalid argument`; `sample_tokens launch: invalid resource handle` (events created with `DisableTiming`); `RAM at READY:
0.32 GiB MemFree … reserve 1.00 GiB`; `no progress for 60 s during a request (reading the prompt, from token 0)` (61 s
stall report); `sampler returned id -1075097204 (bits 0xbfeb518c) at position 2376, temp 0.7 top_k 0` and
`-1075477064 (bits 0xbfe585b8) at position 2325`; `IndexError: token id -1075784949 is outside the vocabulary`.

Memory at RUN: 952 MiB VRAM free with everything loaded; checkpoint pool 6 × 54.2 MiB + one save, 380 MiB page-locked;
experts 22.7 GiB in RAM pinned (`cudaHostRegister PORTABLE`, no HUGETLB); 4994–4995 VRAM slots of 1.92 MiB (9.4 GiB),
1672–1679 placed from the profile; 3 CPU pool workers + host thread; session state 134 MiB at 4096 context.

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

## Reproduce, and the raw lines each number came from

Everything above was measured on this machine in the sessions of 12-21/12-22. The commands, the flags that produce the
numbers, and the verbatim log lines follow, so nobody has to run the measurements again to check them.

### Commands

```sh
# build
make -C build-gfx900 -j 8 basalt mistral5_ref

# logits of a prompt (greedy), and the CPU oracle's
./bin/basalt --model /models/mistral5/NemoChonk-Nano-95B-A7B-IQ2_XXS.basalt --kv bf16 --max-context 4096 \
    --spec 0 --ram-reserve-mib 1024 --tokens "$TOKENS" --max-new 1 --diag-logits /tmp/gpu.bin
./build-gfx900/mistral5_ref /models/mistral5/NemoChonk-Nano-95B-A7B-IQ2_XXS.basalt "$TOKENS" --dump /tmp/ref.bin

# timings: prefill chunk split, token sections, SDSA split, GEMV ledger
MISTRAL5_PREFILL_TIME=1 ./bin/basalt ... --tokens "$TOK24" --max-new 8
MISTRAL5_TOKEN_TIME=1   ./bin/basalt ... --tokens "$TOK24" --max-new 8
MISTRAL5_SDSA_TIME=1    ./bin/basalt ... --tokens "$TOK24" --max-new 8
MISTRAL5_GEMV_TIME=1    ./bin/basalt ... --tokens "$TOK24" --max-new 8      # per-tensor ledger (not captured here)

# intermediate traces: block 0 for the GPU, the same block for the oracle
MISTRAL5_REF_TRACE=0 MISTRAL5_REF_TRACE_BLOCKS=1 ./build-gfx900/mistral5_ref <pack> "1,36"
```

Token lists used: `$TOK24 = 1,36,3745,69242,1322,7435,1719,1449,1557,1418,34037,23665,37,3,79436,1044,44630,2109,
10548,103945,1044,5986,2298,43321` (the first 24 ids of a 6000-id real prompt), `$LONG` its first 4600 ids, and a
2051-id file. Parity metrics: Pearson on all 262144 logits and on the top-100 of the oracle, mean/max abs difference,
argmax.

### Verbatim engine log lines (quoted from the runs)

```
basalt mistral5: experts: 22.7 GiB in RAM (cudaHostRegister PORTABLE ok; MAP_HUGETLB unavailable (needed 11617 2 MiB pages, vm.nr_hugepages=0); transparent huge pages requested (MADV_HUGEPAGE))
basalt mistral5: experts: 4994 VRAM slots of 1.92 MiB (9.4 GiB), 3 CPU pool workers
basalt mistral5: experts: 1672 of 4994 VRAM slots placed from /home/phil2sat/basalt-gfx900/data/profiles/mistral5-40x512.prof (20480 pairs ranked)
basalt mistral5: prefill chunk 2048 tokens (1.07 GiB workspace)
basalt mistral5: routers: 28 MoE blocks as BF16 (84.0 MiB) for bf16_gemv_fp32_mmvf
basalt load: weights 3828606976 3828606976
basalt serve: 952 MiB of VRAM free with everything loaded
basalt serve: checkpoint pool: 6 checkpoints of 54.2 MiB and one for a save, 380 MiB page-locked
basalt serve: RAM at READY: 5.40 GiB MemFree, 5.99 GiB available, reserve 1.00 GiB, memory stalls 0% some / 0% full
basalt serve: prompt 19 tokens = 0 reused + 19 read in 2022 ms (9.4 tok/s), 4 generated in 255 ms (15.7 tok/s), drafts accepted 0 of 0, 1 checkpoints
basalt serve: decode expert cache hit rate: 91.9% (1029 hits / 1120 lookups)
basalt serve: prompt 149 tokens = 147 reused + 2 read in 827 ms (2.4 tok/s), 109 generated in 6756 ms (16.1 tok/s), drafts accepted 0 of 0, 1 checkpoints
basalt serve: decode expert cache hit rate: 70.2% (21435 hits / 30520 lookups)
basalt serve: prompt 2115 tokens = 0 reused + 2115 read in 29595 ms (71.5 tok/s), 1347 generated in 243891 ms (5.5 tok/s), drafts accepted 0 of 0, 1 checkpoints
basalt serve: decode expert cache hit rate: 73.7% (277992 hits / 377160 lookups)
basalt mistral5: experts: 27962 of 48160 lookups in the VRAM cache (58.1%), 0 admitted, 0 over PCIe, 20198 on the CPU
```

CLI lines:

```
basalt generate: batched prefill 4599 tokens in 150194 ms      (400 tokens in 23845 ms; experts 63144 of 112000, 56.4%, 48856 CPU)
mistral5 prefill time: T=2048: gemm 5.10 gdp 1.00 sdsa 0.42 moe_host 0.36 moe_dev 8.59 (copy stream 7.70)
mistral5 prefill time: T=2048: gemm 5.00 gdp 0.98 sdsa 32.42 moe_host 0.35 moe_dev 8.64 (copy stream 7.35)
mistral5 prefill time: T=503: gemm 1.55 gdp 0.24 sdsa 7.97 moe_host 0.09 moe_dev 3.01 (copy stream 2.11)
basalt generate: batched prefill 4599 tokens in 76449 ms       (with the per-row MQA attention kernel)
basalt generate: prompt 16254 ms, 1 tokens in 0 ms             (2051-token prompt, token 1032)
basalt generate: prompt 139 ms, 1 tokens in 0 ms               (1-token prompt)
basalt generate: batched prefill 23 tokens in 1495 ms          (bf16 GEMM) / 2227 ms (f32 GEMM)
basalt mistral5: experts: 255 of 280 lookups in the VRAM cache (91.1%), 0 admitted, 0 over PCIe, 25 on the CPU
```

Traces (`TR` = block 0 intermediates, ref / GPU; `BL` = per-block streams rms, last position of a 24-token prompt):

```
TR attn_norm  rms=0.707973 ...      (ref)   TR attn_norm  rms=0.707973 ...      (GPU, 1 token)
TR attn_norm  rms=0.625612 ...      (ref)   TR attn_norm  rms=0.625612 ...      (GPU, 2 tokens, position 1)
TR wq         rms=2.379323 ...      (ref)   TR wq         rms=2.377624 ...      (GPU)
TR wq         rms=1.084674 ...      (ref)   TR wq         rms=1.085272 ...      (GPU, position 1)
TR ffn_down   rms=20.713616 ...     (ref)   TR ffn_down   rms=20.699639 ...     (GPU)
TR ffn_down   rms=11.942615 ...     (ref)   TR ffn_down   rms=11.905760 ...     (GPU, position 1)
BL 0 l_out rms=0.635398 ...   BL 25 l_out rms=1.470431 ...   BL 39 l_out rms=6.977840 ...   (ref)
BL 0 l_out rms=0.555768 ...   BL 25 l_out rms=6.156278 ...   BL 39 l_out rms=7.696233 ...   (GPU)
```

Sampler (wide path, while hunting the out-of-vocabulary ids):

```
basalt: radix hist check: bins differing 0 (dev0 2308 true0 2308, dev1 687 true1 687, dev255 1733 true255 1733)
basalt: radix scan check: bin0 block0 0 block1 9 block2 19 blocklast 2305 | bin255 block0 162379 bin255 blocklast 164109 | max 186299
basalt: radix pass 0: dst nnz 147263 first c00a6600 c0067700 c004d100
basalt: radix pass 1: dst nnz 71627  first 00000000 bb240000 00000000
basalt: radix pass 2: dst nnz 39511  first 00000000 00000000 00000000
basalt: radix pass 3: dst nnz 22596  first 00000000 00000000 00000000
basalt: wide sort: in keys c0055a62 c0043954 40ddc22d in ids 0 1 2 | out keys 00000000 ... | keys nnz 22449 max c1414e1e | n_keep 262144 cut 262144 below 262144 pick 2147483647 total1 0
```

Errors seen (before their fix):

```
basalt crash: error: SIGSEGV at 0x55BA700AE6A0 in reading the prompt, from token (0)
Memory access fault ... kernel: k_sdsa_attend_row_mqa<8> ... grid=[512, 1, 1], workgroup=[512, 1, 1]
basalt: error: prefill mmq: quantize: invalid argument
basalt: error: sample_tokens launch: invalid resource handle
basalt serve: error: RAM at READY: 0.32 GiB MemFree is below the 1.00 GiB the plan keeps free
basalt serve: error: no progress for 60 s during a request (reading the prompt, from token 0)
warning: the engine ended (no exit status), last log line: ...
mistral5: sampler returned id -1075097204 (bits 0xbfeb518c) at position 2376, temp 0.7 top_k 0
mistral5: sampler returned id -1075477064 (bits 0xbfe585b8) at position 2325, temp 0.7 top_k 0
IndexError: token id -1075784949 is outside the vocabulary (262144)
```

The rates in the kernel table (`GB/s`, `TFLOP/s`) are derived: work per token from the pack's tensor table (params ×
bytes/param: Q5_K 0.6875, Q6_K 0.8203, Q8_0 1.0625, F32 4) or FLOPs (2 × MACs), divided by the measured section time.
The section timings come from CUDA events around each section, so they read slightly high; the per-tensor GEMV ledger
(`MISTRAL5_GEMV_TIME`, one line a tensor with ms, calls, MB, GB/s) was not captured in this chat.

## Run ledger (every run of the sessions, with what it measured and why)

`serve` = through llama-swap (`127.0.0.1:12434`, model `mistral5`), `CLI` = `bin/basalt` standalone, `ref` =
`build-gfx900/mistral5_ref` (CPU oracle). Times in ms unless noted.

| # | when | how | prompt / config | measured | result | kernel / op under test | why this run, verdict |
|---|---|---|---|---|---|---|---|
| 1 | 12-21 21:03 | serve | 149-token prompt, default sampling | prompt reuse + decode | 2 read in 827 ms; 109 gen in 6756 ms = **16.1 t/s**; hits 70.2 % (21435/30520) | all (T = 1) | baseline serve run, coherent, 8 pool workers |
| 2 | 12-21 21:10 | serve | 2115-token prompt | long prompt + 1347 tokens | read 29595 ms = 71.5 t/s; gen 243891 ms = 5.5 t/s; hits 73.7 % (277992/377160) | prefill chunk, decode | long-context serve baseline; 5.5 t/s from CPU misses |
| 3 | 12-21 | CLI | 2113-token prompt | prefill | ~27.6 s = ~76 t/s; 65-token chunk 2 ~13 s | prefill dense + experts | prefill before the device indexer; chunk 2 slow |
| 4 | 12-21 | CLI+serve | 5999-token prompt | prefill | `SIGSEGV at 0x55BA700AE6A0 in reading the prompt, from token (0)` | prefill host loop | long-prompt crash; fixed by the device indexer (`1ee69285a`) |
| 5 | 12-21 | CLI | 4600 tokens (4296 prompt), `--prefill-cpu-share 0.6` | CPU share | `prefill mmq: quantize: invalid argument`; with share 0: prompt 5513 ms, 4 tokens 153 ms | `mmq::quantize` after `cudaFreeHost(vector)` | CPU share bug; fixed with the pinned raw buffer (`1ee69285a`) |
| 6 | 12-21 | CLI | 2114-token prompt, `MISTRAL5_SDSA_TIME` | SDSA | sdsa 136.5 → **7.6 ms/token** after split-K | `k_sdsa_attend_split`/`merge` (128-cell chunks) | 16 heads × 16 chunks instead of 16 serial heads |
| 7 | 12-21 | CLI | 24-token prompt, `MISTRAL5_TOKEN_TIME` | per-token sections | gdp 17.6, sdsa 7.6, ffn 28.2, embed+head 3.6; MoE: router 1.9, topk 1.6, latent_down 0.6, route_copy 0.7, hits 9.7, promo+cpu 0.1, tail 10.9 | all | attribution of the 53–57 ms token |
| 8 | 12-21 | serve | 110 tokens, default | decode with PCIe share off | **16.7 t/s** (6568 ms), hits 61.8 % (19042/30800), 0 over PCIe | `native_expert_grouped` + CPU pool | the "A" decision: no PCIe share (qwen4 on one card) |
| 9 | 12-21 | serve | 110 tokens, `--pcie-frac 0.55` | PCIe share | **20.1 t/s**, hits 78.1 %, 13.7 % over PCIe | `esrc_->device_alias` PCIe reads | faster but not qwen4's single-card behaviour; flag kept, default 0 |
| 10 | 12-21 | CLI | 24-token prompt, BF16 router | router | router section 12.5 → 1.7 ms | `bf16_gemv_fp32_mmvf` (84 MiB copy) | faster router, but rounds logits - later reverted to F32 (1.9 ms) |
| 11 | 12-22 06:33 | serve | 6169-token prompt | start + prompt | `RAM at READY: 0.32 GiB MemFree < 1.00 GiB`; `no progress for 60 s (reading the prompt, from token 0)`; killed at 61 s | prefill (no `progress_beat` then) | RAM guard + stall watchdog; fixed by `progress_beat` per layer |
| 12 | 12-22 06:37 | serve | 6169-token prompt, temp 0.7, top_k 0 | prompt + 172 tokens | prompt read (< 60 s), 172 tokens, then `IndexError: token id -1075784949`; hits 58.1 % (27962/48160, 20198 CPU, 0 PCIe) | decode sampler (wide path) + prefill indexer | the log sent for analysis: garbage id from the wave64 sampler |
| 13 | 12-22 06:53 | serve | benchmark request (18414 chars, temp 0) | prefill | same crash path (wide sort / indexer) | prefill + sampler | reproduced on the bench request |
| 14 | 12-22 07:02 | serve | 6169-token prompt | prefill | `Memory access fault … k_sdsa_attend_row_mqa<8> grid=[512,1,1] block=[512,1,1]`; server `s1 read pp=12/6169 11 t/s 11s/21s/31s` | experimental MQA attention kernel | the MQA kernel faulted; reverted with the whole rework |
| 15 | 12-22 07:16 | serve | same | prefill | `prefill mmq: quantize: invalid argument` | `mmq::quantize` | the `cudaFreeHost` bug back after a revert; fixed again in `1ee69285a` |
| 16 | 12-22 08:47 | serve | 19-token prompt, greedy (warm) | start + 4 tokens | prompt 2022 ms (9.4 t/s), 4 in 255 ms = **15.7 t/s**, hits 91.9 % (1029/1120) | sampler after wave64 width fix, router F32 | first post-fix serve run, no errors |
| 17 | 12-22 09:08 | serve | 19-token prompt, greedy (warm) | start + 4 tokens | prompt 2188 ms (8.7 t/s), 4 in 344 ms = **11.6 t/s**, hits 91.9 % | same | second post-fix serve run, no errors |
| 18 | 12-22 | CLI | 4600 tokens, max-new 400, greedy | prefill + decode | `batched prefill 4599 in 150194 ms` (30.6 t/s); 400 tokens in 23845 ms = 16.8 t/s; hits 56.4 % (63144/112000, 48856 CPU) | `k_sdsa_attend_rows` per row (16 blocks a row) | pre-MQA measurement of the indexer-path prefill |
| 19 | 12-22 | CLI | 4600 tokens, `MISTRAL5_PREFILL_TIME`, with the MQA kernel | chunk splits | T=2048: gemm 5.10, gdp 1.00, sdsa 0.42, moe_host 0.36, moe_dev 8.59 (copy 7.70); T=2048: 5.00 / 0.98 / **32.42** / 0.35 / 8.64 (7.35); T=503: 1.55 / 0.24 / 7.97 / 0.09 / 3.01 (2.11); total 76449 ms (60 t/s) | dense `Gemm::bf16`, `prefill::mmq`, SDSA | chunks attributed; chunk 2 SDSA dominates |
| 20 | 12-22 | CLI | 24 tokens, greedy, `--diag-logits` | logits vs oracle | prompt 1576 ms (23 tokens 1495 ms); token 1295; **corr 0.9923**, mean\|Δ\| 0.169, max 1.817, top-100 0.982, same argmax | section `prefill` (bf16 GEMM + MMQ) | parity baseline of the dense window |
| 21 | 12-22 | ref | 24 tokens | CPU oracle | 30.42 s; argmax 1295; top 1295=12.5259, 43321=12.0498, 1260=11.8979, 7583=11.7791, 3486=11.5353, 1320=11.4287, 3929=10.8803, 2799=10.7439 | fp32 oracle (ggml vec_dot, q8_K activations) | the comparison point for #20 |
| 22 | 12-22 | CLI | 24 tokens, max-new 6, greedy | decode sequence | 6 tokens in 266 ms (22.6 t/s): 1295, 1381, 1044, 43321, 1295, 1381 (4-cycle) | decode `token()` | decode matches the oracle for step 1 (1381) |
| 23 | 12-22 | ref | 25 tokens (24 + 1295) | CPU oracle | 31.45 s; argmax 1381 (16.4057), 14393, 7555, 8986, 9227 | oracle | comparison for #24 |
| 24 | 12-22 | CLI | 25 tokens, `--diag-logits` | decode step 1 logits | prompt 1573 ms, token 1381; **corr 0.9847/0.984** (old and new router), top-5 identical | decode (`iq_mmvq`, grouped experts) | decode parity, limited by the oracle's q8_K |
| 25 | 12-22 | CLI | 24 tokens, temp 0.7, top_k 20, top_p 0.95, seed 1 | narrow sampled path | 23 tokens 1388 ms; 32 tokens in 1566 ms (20.4 t/s); tokens 1260, 1320, 43321, 1260, 1063, 1418, 107924, … | `sampler_sort_kernel` (k = 20) | proves the narrow path works after the width fix |
| 26 | 12-22 | CLI | 2051-token prompt, old and new binary | indexer-path prefill | `prompt 16254 ms` (126 t/s), token 1032; `--prefill 4096` vs `--prefill 2048`: **corr 0.99541**, argmax 1032 both | indexer (`indexer_scores_rows`, `sdsa_topk_rows`) | proves the sparse path is consistent across chunk boundaries |
| 27 | 12-22 | CLI | 1-token prompt, `--diag-logits` | decode-path logits | prompt 139 ms, token 1035; **corr 0.998**, mean\|Δ\| 0.062, max 0.465 | single-token path | best parity seen |
| 28 | 12-22 | ref | 1 token | CPU oracle | 8.48 s; argmax 1035 (11.6515), 1468 (11.5814), 1377, 8058, 1832 | oracle | comparison for #27 |
| 29 | 12-22 | CLI | 24 tokens, dense GEMM forced to f32 | logits vs oracle | prefill 2227 ms (vs 1495); **corr 0.9762**, mean\|Δ\| 0.188 | `Gemm::f32` + `dequant_f32` | no parity gain, slower - reverted |
| 30 | 12-22 | CLI | 24 tokens, `MISTRAL5_REF_TRACE=0` / GPU trace | block 0 intermediates | attn_norm 0.707973 = 0.707973; wq 2.379323 / 2.377624; ffn_down 20.713616 / 20.699639 (1 token); attn_norm 0.625612 = 0.625612, wq 1.084674 / 1.085272, gdp_wo 0.553189 / 0.554361, ffn_down 11.942615 / 11.905760 (2 tokens) | block 0: rms_norm, dense GEMM, gdp, ffn | 0.1–0.3 % a block; the drift source |
| 31 | 12-22 | CLI | 24 tokens, `MISTRAL5_GPU_TRACE_BLOCKS=1` | per-block streams | BL 0 0.635 / 0.556, BL 5 0.849 / 0.735, BL 19 0.620 / 1.130, BL 25 1.470 / 6.156, BL 36 4.637 / 3.828, BL 39 6.978 / 7.696 (last position, pre-fix build) | whole trunk | found the same-scale drift over the blocks |
| 32 | 12-22 | CLI | `blk.0.attn_q` row 0, token 1 | exact dot | float64 **-0.27907**, GPU f32 -0.27907, oracle -0.27858 | oracle's `vec_dot` q8_K activations | proves the oracle itself is 0.18 % off the exact value |
| 33 | 12-22 | CLI | 24 tokens, greedy, 20 blocks | wide sort debug | hist: total 262144, bins differing 0 (2308/687/1733); scan: bin0 block0 0, block1 9, block2 19, blocklast 2305 (+3 = 2308), **bin255 block0 162379** (expected 260411), max 186299; scatter nnz 147263 (ballot) / 27491 (stable + wrong offsets) | `hip_radix_*` (wide path) | localized the out-of-vocabulary ids to the bin-offset scan |
| 34 | 12-22 | CLI | 24 tokens, temp 0.7, top_k 0, seed 1 | wide path end to end | before: `T 0` × 8; after the serial scan/scatter: 7583, 2594, 1258, 5886, 10793, 224948, 11143 | `sample_wide` | wide path fixed |
| 35 | 12-22 | serve | 6169-token prompt, temp 0.7, top_k 0 | wide path in serve | `sampler returned id -1075097204 (bits 0xbfeb518c) at position 2376` / `-1075477064 (bits 0xbfe585b8) at position 2325` | same | the errors that drove #33 |
| 36 | 12-22 | CLI | 29-token rendered prompt, reasoning_effort low/high | thinking length | low: `[/THINK]` (35) at ~420 tokens; high: none within 512 | model effort control | the effort reaches the template and acts |
| 37 | 12-22 | CLI | 29-token prompt, 3 prefill variants, greedy, max 600 | thinking length | A (`[THINK]` + "Denk Prozess: 1.") 600 tokens, **no `[/THINK]`**; B (literal `<think>` + list) `[/THINK]` at 378; C (no prefill) at 363 | prompt rendering | the `<think>`→`[THINK]` translation was the "thinking of doom" cause |
| 38 | 12-22 | CLI | 4600-token prompt, `--ram-reserve-mib 1024` | memory | 4994 slots of 1.92 MiB (9.4 GiB), 1672 from profile, 22.7 GiB pinned experts, 952 MiB VRAM free, checkpoint pool 6 × 54.2 MiB | cache/attach | memory baseline of the build |
