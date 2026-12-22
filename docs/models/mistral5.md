# Mistral 5 Nano on gfx900 — handover

State of `mistral5` (`nemochonk`) on the AMD `gfx900` build after the sessions of 12-21/12-22. Read this first; it
says what works, what is broken, what was measured and what is left to do.

## 1. Where it stands

| | |
|---|---|
| runs? | yes: serves prompts through `llama-swap` (`127.0.0.1:12434`), coherent output at `temperature` 0 and 0.7 |
| accuracy | GPU matches the fp32 CPU oracle to corr 0.985–0.998 (argmax identical everywhere; see §5 for why not 0.999) |
| decode speed | **15–17 tok/s** (qwen4exp on the same card: 35.5; llama.cpp: ~25) |
| prefill speed | **60–126 tok/s** at `--prefill 2048` (qwen4exp: 234–268; llama.cpp: 177) |
| prompt / template | same shape as llama.cpp: `<s>[SYSTEM_PROMPT]…[/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort":"low"}[/MODEL_SETTINGS][INST]…[/INST]`, turns closed with `</s>` |
| open | speed (both phases), sparse-attention prefill, no speculative window |

## 2. Model and machine

- Mistral 5 Nano 95B-A7B, IQ2_XXS experts. 40 blocks: 32 DeltaProduct (`gdp`: 24 heads, d 128, v 64, r 3, conv 4), 8
  sparse attention (`sdsa`: 16 heads × 256, 1 KV head, indexer 4 × 128, top-2048 over cells), 28 MoE (512 experts,
  top-10, latent 768, ff 4096, 1 shared), 4 dense MLP, 8 blocks without FFN. Width 3072, 3 residual streams,
  vocabulary 262144.
- Pack: 518 F32, 184 Q6_K, 123 Q8_0, 87 Q5_K, 72 F16 (only `hc_*`), 8 IQ2_XXS. Expert blob 1.92 MiB, arena 22.7 GiB
  pinned in RAM, 4994 VRAM slots (9.4 GiB) filled from `data/profiles/mistral5-40x512.prof` (1672 placed at start).
- Card: WX 9100 (Vega 10, gfx900), 16 GB HBM2, **wave64**, no matrix cores, PCIe 3.0. CPU i7-4790K (4 cores), 31 GiB.
- Build: `BASALT_HIP_ARCH=gfx900`, `-DBASALT_MODELS="qwen4exp;mistral5"`. 3 CPU pool workers + the host thread.
- Serve config: `max-context 32768`, `kv bf16`, `prefill 2048`, `spec 0`, `ram-reserve-mib 1024`,
  `checkpoint-pool-mib 2048`, `expert-profile …/mistral5-40x512.prof`.

## 3. The code path (what runs where)

One decode token (`src/models/mistral5/engine.cpp`, `Engine::token`), per block:

```
streams (3 × 3072, f32)
  hc_read  -> rms_norm                     stream_read + rms_norm_rows
  mixer:
    gdp block   : proj q/k/v/gate/beta/alpha (iq_mmvq, q8_1 activations)
                  gdp_conv (4-tap) -> gdp_scan (24 heads × 128×128 state, f32) -> out_norm -> attn_output GEMV
    sdsa block  : proj q/k/v + indexer.k (iq_mmvq); K/V/indexer rows appended to the session caches (f32)
                  indexer scores (one warp a key row) -> radix top-k on the device (k_topk_select)
                  split-K attention: k_sdsa_attend_split (128-cell chunks) -> k_sdsa_merge -> attn_output GEMV
  hc_write
  ffn:
    moe  block  : router f32_rows_dot (F32 pack weights) -> router_sigmoid_topk (sigmoid + bias, 10 argmax rounds)
                  latent_down GEMV; the plan: VRAM resident (hit) / free slot / CPU pool miss
                  hits: native_expert_grouped (gateless relu², q8_1) + combine_weighted_rows
                  misses: ExpertPool (3 workers + host), started before the GPU launch, combined after
                  ffn_routed_norm -> latent_up GEMV + shared expert (up/relu²/down GEMV) -> add
    dense block : ffn_up GEMV -> relu² -> ffn_down GEMV
  hc_write
head: hc_head_read -> rms_norm -> output.weight GEMV (Q5_K, 553.6 MB) -> sampler
```

Prefill (`prefill.cpp`, `Engine::prefill_tokens`, chunks of 2048): dense projections through `prefill::Gemm` (weights
dequantized to bf16 scratch, hipblasSgemm on f32 images), expert matmuls through `prefill::mmq` (weights stay
quantized, activations q8_1) with a 32-slot staging ring on a second stream; SDSA dense while `pos + T ≤ 2048`, the
indexer + device top-k (`sdsa_topk_rows`) beyond.

The serve (`serve/models/mistral5.py`, `serve/service.py`): `[THINK]…[/THINK]` reasoning, stops at `</s>`,
`[TOOL_CALLS]NAME[ARGS]{json}` calls, `bos_token`/`eos_token` passed to the Jinja template, `reasoning_effort`
forwarded, a trailing assistant message only continued when the template has a generation prompt.

## 4. What the numbers mean

All timings are CUDA-event spans around the named section, so they read slightly high; the GPU is idle between
sections only when an env switch is on.

| switch | what it prints |
|---|---|
| `MISTRAL5_PREFILL_TIME=1` | one line a chunk in the log: `gemm` (dense projections), `gdp`, `sdsa` (attention + indexer), `moe_host` (routing on the host, gather/scatter), `moe_dev` (expert MMQ incl. wait for the staging ring), `copy stream` (the span the staging copies occupy) |
| `MISTRAL5_TOKEN_TIME=1` | token sections (`gdp`, `sdsa`, `ffn`, `embed+head`) averaged over the run, and per MoE block `look`/`gpu`/`cpu` |
| `MISTRAL5_SDSA_TIME=1` | per SDSA call: proj, indexer, attend, out |
| `MISTRAL5_GEMV_TIME=1` | per-tensor ledger (ms, calls, MB, GB/s) for the GEMV path (not captured in these sessions) |

Measured, one decode token (24-token prompt, so 1–2 experts miss to the pool):

| section | ms/token | what it contains | derived load |
|---|---|---|---|
| GDP (32 blocks) | 15.0–17.6 | projections (≈ 1.5 GB weights), conv, recurrence (100 MB f32 state) | ≈ 90–105 GB/s |
| SDSA (8 blocks) | 7.6 | projections (≈ 172 MB) + split-K attention over ≤ 2048 cells (34 MB K/V) | ≈ 27 GB/s |
| MoE (28 blocks) | 26–28 | router F32 (176 MB, 1.9 ms), top-k (1.6 ms), latent_down (0.6 ms), expert hits (296 MB, 9.7–12.6 ms), tail: shared expert + latent_up (554 MB, 10.9 ms) | hits ≈ 24–30 GB/s, tail ≈ 51 GB/s |
| head + embed | 2.0–3.6 | `output.weight` Q5_K 553.6 MB | 154–277 GB/s |
| **token** | **53–57** | ≈ 2.0 GB of VRAM traffic | ≈ 40 GB/s of 484 |

Slowest single op: expert hits at 24–30 GB/s (the grouped kernel with one row a group is latency-bound). The head GEMV
with 262144 rows shows what the same `iq_mmvq` reaches when there is enough parallelism (154–277 GB/s).

Measured, prefill of a 4600-token prompt in chunks of 2048 (seconds):

| op | chunk 1 (2048) | chunk 2 (2048, indexer path) | chunk 3 (503) |
|---|---|---|---|
| dense GEMM | 5.10 | 5.00 | 1.55 |
| GDP | 1.00 | 0.98 | 0.24 |
| SDSA | 0.42 | **32.42** | 7.97 |
| MoE host | 0.36 | 0.35 | 0.09 |
| MoE device (incl. staging) | 8.59 | 8.64 | 3.01 |

- Dense GEMM ≈ 3 TFLOP/s (gfx900 has no matrix cores; the GEMM runs on f32 images), expert MMQ ≈ 840 GFLOP/s, staging
  over PCIe ≈ 2.3 GB/s (a 1.92 MB copy, 8 experts look-ahead).
- The 32.4 s of chunk 2 are the per-row sparse attention: 2048 rows, each with its own top-2048 cells, 67 GB of K/V
  read at ~2.1 GB/s because a block takes 4 rows of one head and 3 of its 4 warps idle at T = 1.
- 2051-token prompt: 16.3 s (126 tok/s). 24-token prompt: 1.5 s. Serve warm request: 19 tokens of prompt in 2.0–2.2 s
  (mostly the first-token overhead), 4 tokens in 255–344 ms.

Rates and totals seen in serve runs: 16.1 tok/s (149-token prompt, 70.2 % cache hits), 16.7 tok/s (61.8 % hits, no PCIe
share), 20.1 tok/s with `--pcie-frac 0.55` (78.1 % hits, 13.7 % over PCIe), 15.7 / 11.6 tok/s on warm 19-token
requests (91.9 % hits), 5.5 tok/s on a 1347-token run with the old 8-worker pool and a third of the experts on the CPU.

## 5. Accuracy: how it was checked, and the caveat

Oracle: `build-gfx900/mistral5_ref`, fp32 arithmetic that matched llama.cpp (0.995–0.999, same argmax). Compare with
`--diag-logits FILE` on the engine and `--dump FILE` on the oracle, then Pearson over 262144 logits.

| prompt | corr | mean abs Δ | top-100 corr |
|---|---|---|---|
| 1 token | 0.998 | 0.062 | - |
| 24 tokens | 0.992 | 0.169 | 0.982 |
| 25 tokens (after one decode step) | 0.985 | 0.229 | 0.964 |
| 2051 tokens, chunking variants (`--prefill 4096` vs `2048`) | 0.995 | - | - |

**Why not 0.999:** the oracle does not dot in f32. For a quantized weight it calls ggml's `vec_dot`, which quantizes the
activation to q8_K first (llama.cpp's CPU path). Checked on `blk.0.attn_q` row 0: exact float64 dot −0.27907, GPU f32
−0.27907, oracle −0.27858 (0.18 % off). The GPU path is therefore at least as accurate as llama.cpp's own
quantized-activation paths; a real 0.999 would need an f32 oracle (dequantized weights, f32 dots). The oracle's error
is what the 0.985–0.995 reflects; per block the GPU differs from the oracle by 0.05–0.3 % (block 0 trace:
attn_norm identical to 6 digits, wq 1.0847 vs 1.0853, ffn_down 11.943 vs 11.906).

## 6. What was broken, and how each bug looked

All four GPU bugs were the same class: **gfx900 is wave64 and HIP's shuffle default width is warpSize = 64**; code
written in 32-lane groups silently crossed the halves.

1. **Sampler** (`src/kernels/cuda/sampler.cu`): `__shfl_*_sync` without `width`, 32-bit `__ballot_sync(0xffffffff, …)`.
   Symptoms: wrong greedy picks, duplicated top_k lists, wrong wide-path prefix sums: nonsense text at temperature > 0,
   ids that were not even token ids. Fix: width 32 everywhere, `ballot32(pred) = __ballot(pred) >> (threadIdx.x & 32)`.
2. **Radix sort of the wide path (`top_k` 0)**: the two-stage wave-prefix scan of the bin offsets gave too-small
   offsets (bin 255 started at 162379 instead of 260411), so the scatter wrote into the neighbour buffer and left the
   row mostly zero: `sampler returned id -1075477064 (bits 0xbfe585b8) at position 2325, temp 0.7 top_k 0`, or `T 0`.
   The histogram was checked against a host count (all 256 bins equal). Fix: serial 256-bin prefix by one thread and
   a simple stable scatter per block. The `+=` in the histogram kernel became `atomicAdd`.
3. **Router** (`models/mistral5/kernels/ops.cu`, `k_router`): the same width bug in the top-10 reduction: wrong and
   duplicated experts, decoded from position 0. `warp_scan_incl` (the indexer top-k selector) had it too: every
   prompt beyond 2048 and every decode step past 2048 attended to junk cells. Fix: width 32.
   The router also ran in BF16 (84 MiB): faster (1.7 ms vs 1.9 ms) but it rounds logits and can flip an expert;
   back to F32.
4. **Prefill CPU share** (`prefill.cpp`): `cpu_rows` was a `std::vector` filled from `cudaHostAlloc` and freed with
   `cudaFreeHost(vector.data())` → `prefill mmq: quantize: invalid argument` (the sticky error surfaced at the next
   `ck()`). Fix: a raw page-locked buffer.
5. **Long prompts**: `SIGSEGV … in reading the prompt, from token (0)` with the host top-k loop; fixed by the device
   indexer path (`indexer_scores_rows` + `sdsa_topk_rows`). Then the serve's 60 s watchdog killed the engine on long
   prompt reads: the prefill now calls `progress_beat()` a layer.
6. **Penalty without temperature**: history was uploaded only when not greedy → `sample_tokens: penalty_last_n … needs
   a history` (engine exit). Fix: upload whenever `penalty_last_n > 0`.
7. **Serve / template**:
   - `bos_token`/`eos_token` were not passed to Jinja, so the prompt had no `<s>` and turns no `</s>` (visible as the
     first token id 17 instead of 1). Fixed in `modelfile.special_tokens()` → `Service.special_tokens`.
   - `reasoning_effort` reaches the template and works (low closes thinking at ~420 tokens where high runs past 512).
   - the "thinking of doom": the client's `<think>` prefill was translated to the model's special `[THINK]` token and
     appended. Measured at low effort: 600 tokens without `[/THINK]`, vs 378 with the literal `<think>` and 363 with no
     prefill at all (what llama.cpp does: its `chat_mark_continuation` drops the trailing assistant message when the
     template has no generation prompt). Fixed: drop it for mistral5.

## 7. Open, in order of value

1. **Sparse-attention prefill** (32.4 of 47.9 s in chunk 2). The per-row MQA kernel written during the session (one
   block a row, 16 warps = 16 heads sharing the K/V row) cut the 4600-token prefill from 150 to 76 s end to end; it was
   lost in a revert. Re-port it first (`k_sdsa_attend_row_mqa` in `prefill_ops.cu`); better still, share the selected
   cell list across a block of rows (qwen4exp's block top-k) so K/V is read once per block.
2. **Decode 17 → 30+ tok/s**: no speculative window (`spec 0`, T = 1). The fork's engine has `decode/verify` (window,
   drafts, graphs) but mistral5 does not use it; a 2–4 token window amortises the weight traffic 2–4×. Second: fuse
   the 28 MoE tails and the GDP projections or capture CUDA graphs (~1000 launches a token). Third: the expert-hit
   kernel at 24–30 GB/s (one row a group) - pack the hits of a layer into one wider grouped call.
3. **Prefill dense GEMM / MMQ** at 3 TFLOP/s / 840 GFLOP/s: the staging ring reaches only 2.3 GB/s over PCIe; larger
   copies or fewer experts per copy, or admit the hot experts into the VRAM cache during the prompt (the profile has
   the ordering).
4. **Prefill to 200 tok/s** also needs the experts and the dense projections to overlap (the CPU share only takes
   experts with ≤ 8 rows; a 2048 chunk has ~40 rows an expert, so it takes none).
5. KV in f32 (a `--kv bf16` flag exists; sparse attention's caches are still f32 in `session_new`).

## 8. Commands

```sh
make -C build-gfx900 -j 8 basalt mistral5_ref
./build-gfx900/mistral5_ref <pack> "1,36,3745" --dump /tmp/ref.bin            # CPU oracle logits
./bin/basalt --model <pack> --kv bf16 --max-context 4096 --spec 0 --ram-reserve-mib 1024 \
    --tokens "1,36,3745" --max-new 1 --diag-logits /tmp/gpu.bin              # engine logits of the last row
MISTRAL5_PREFILL_TIME=1 ./bin/basalt ...                                     # prefill chunk split
MISTRAL5_TOKEN_TIME=1 MISTRAL5_SDSA_TIME=1 ./bin/basalt ...                  # token sections
sudo systemctl restart llama-swap                                            # serve on 127.0.0.1:12434
```

Model facts and the serve dialect live in `src/models/mistral5/ARCHITECTURE.md` (geometry, math) and
`serve/models/mistral5.py`. The expert profile is `data/profiles/mistral5-40x512.prof`.

## 9. Tried and rejected (with the number that decided it)

- dense GEMM in f32 instead of bf16: same time (5.0 s), no parity gain (0.976 vs 0.982) — reverted.
- expert matmuls dequantized to f32 + Sgemm: no parity gain over MMQ, slower — reverted.
- exact f32 oracle: > 4 min for 24 tokens — aborted.
- router in BF16: 1.7 ms vs 1.9 ms, flips experts — rejected.
- PCIe share of the misses (`--pcie-frac`): 0.55 gave 20.1 tok/s, 78.1 % hits, 13.7 % over PCIe; qwen4exp on one card
  has none, so the default stays 0 and the flag remains for experiments.
- shared-expert / latent projections as one big grouped kernel: not attempted.
