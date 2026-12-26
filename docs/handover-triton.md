# Handover: Branch `triton` — Qwen4Exp auf gfx900, Stand 2025-12-24

Karte: Radeon Pro WX 9100 (Vega 10, gfx900, 64 CU, wave64, 16 GiB, 110-W-Power-Cap), Pack
`/models/qwen4/Qwen4-35B-A3B-Unbound-Q8_0-LoRA.basalt` (40 Layer × 256 Experten, `n_embd 2048`, `n_ff 512`,
k 8, bf16-KV, hyper-connection 4 Streams × `hc_lr 256`).

## 0. Wo wir stehen

| Größe | Wert |
|---|---|
| Prefill, 16 556 Tokens ungecacht | 250 t/s (3 400: 205, 2 758: 211–223) |
| Decode mit MTP (spec 2) | 30.4 / 31.7 / 32.9 t/s, 45.5–47.1 ms/Fenster |
| Decode ohne MTP (spec 0), Stand `962e37b5`/`b216f253` | 27.9 / 28.8 / 28.8 t/s, 34.7–35.8 ms/Token |
| Decode, Wellen64-MoE-GU-Versuch (`962e37b5`) | 27.2 t/s (zurückgenommen) |
| Referenz llama.cpp, gleiche Karte, `--moe-cache-mib 10240 --moe-cache-cpu-share 0.95 --flash-attn on --spec-type draft-mtp` | 36 t/s stabil |
| Expert-Cache | 3399 Slots bf16-HC (3489 mit hc8), Treffer 94–98 %, 21 GiB page-locked RAM, 3 Pool-Worker |

Decode-Fenster bei T=1 (Stempel, ms/Fenster, 30 GDN + 10 QSA Layer):
GDN: q8+qkv 2.18 · conv 0.28 · ab 0.37 · z 1.08 · rec 0.80 · out-proj 1.44 · hc-read1+router 4.33 ·
shared+quant 1.54 · VRAM hits 6.44 · copy+combine 0.42 · head 1.94 · hc0: norm 0.56 / down 1.34 / up 1.21
QSA: q+q-idx 1.42 · attention 1.08 · out-proj 0.41 · hc-read1+router 1.38 · shared+quant 0.49 · VRAM hits 1.95 ·
hc0: norm 0.14 / down 0.42 / up 0.38 · total ≈ 33 ms

## 1. Der komplett gelesene llama.cpp-Pfad (HIP/ROCm, gfx900)

Quellen: `src/models/qwen4exp.cpp`, `src/llama-graph.cpp` (`build_moe_ffn`), `src/models/delta-net-base.cpp`,
`src/llama-moe-cache.cpp`, `ggml/src/ggml-cuda/{mm.cu, mmvq.cu, mmvf.cu, mmq.cu, fusion.cu, dsv4-hc.cu,
gated_delta_net.cu, internal-ops.cu, ggml-cuda.cu, fattn.cu, top-k-mask.cu, common-math.cuh, vecdotq.cuh}`,
`ggml/src/ggml-hip/CMakeLists.txt`, `device-pass.h`.

### Graph je Layer (T=1)
- **hc_mix** (`qwen4exp.cpp:402`): `rms_norm` gruppiert pro Stream → `mul w_norm` (mit `rms_norm+mul`-Fusion) →
  **ein** Matmul `[8192, 260]` (lo + inject zusammen) → `scale 1/4` → `silu(lo)` → Matmul `[256, 8192]` →
  `dsv4_hc_pre_gated` (sigmoid + Mittel über die Streams, `dsv4-hc.cu:107`, Grid `n_embd*T/256`).
- **hc_combine**: `sigmoid(inject)*2` → `dsv4_hc_post` (Residual + Gate, `dsv4-hc.cu:160`).
- **GDN** (`:1412`): **ein** Matmul `wqkv_z [2048, 12288]` (q,k,v **und** z) · **ein** Matmul
  `ssm_beta_alpha_cat [2048, 64]` · sigmoid/softplus/`*ssm_a` · `ssm_conv`(K=4)+`silu` · L2-Norm q,k ·
  `gated_delta_net` (Zustand in Registern, Snapshot-Schreiben in denselben Kernel fusioniert, `fusion.cu:450`;
  Grid `H × n_seqs × ceil(S_v/(cols_per_warp*num_warps))`, `num_warps` schrumpft auf `H*n_seqs*(S_v/(2*num_warps)) >= nsm`)
  · `rms_norm(ssm_norm)*sigmoid(z)` · Matmul `ssm_out [4096, 2048]`.
- **QSA** (`:1318`): Indexer (k_proj/norm, q_proj/norm, Scores, `top_k` über Pools, `qsa_top_k_rows` =
  `ggml_internal_top_k_rows`) · Maske `sel` · `wq [2048, 8192]` (q+gate gepackt), `wk`/`wv [2048, 512]` ·
  q/k-Norm · IMRoPE (**rope+set_rows in den KV-Cache fusioniert**, `fusion.cu:315`) · `flash_attn_ext` ·
  `sigmoid(gate)*attn` · `wo [4096, 2048]`.
- **MoE** (`build_moe_ffn:2436`): Router `gate_inp [2048, 256]` + softmax + `argsort_top_k(8)` (topk-moe-Fusion,
  `fusion.cu:2103`) → Cache-Lookup (`assign/fill/book`, s. u.) → `mul_mat_id` gate_up **mit GLU im Epilog** →
  `mul_mat_id` down → gewichtete Summe **ein** Kernel (`fusion.cu:936`). Shared Expert über `fusion.shared_up`
  im selben Launch (s. u.).

### Kernel-Wahl bei T=1 (`mm.cu:560`, `mmvq.cu:1396`)
- `ggml_cuda_mul_mat_id`, Q8_0, `ne2 <= get_mmvq_mmid_max_batch(Q8_0, gfx900) = 4` →
  **`ggml_cuda_mul_mat_vec_q`** — derselbe Kernel wie dense, mit `ids`. `mul_mat_vec_q_moe` nur bei `ncols_dst > 1`.
- `mul_mat_vec_q` bei `ncols_dst == 1`: `nwarps = calc_nwarps(Q8_0,1,GCN) = 2` (128 Threads = 2 Wellen64),
  `rows_per_block = 1`, `small_k`/`halve_iters` GB10-only → `blocks_per_iter = vdr(2)*2*64/qi(8) = 32`,
  Thread `tid = 64*y + x`, `kbx = tid/4`, `kqs = 2*(tid%4)` → bei `n_embd 2048` **2 Iterationen**;
  Grid = `((nrows+rpb-1)/rpb, nchannels_dst + shared, nsamples)` → **(512, 8+1)** gate/up, **(2048, 8+1)** down.
  Reduktion: `tmp_shared[threadIdx.y-1]` + `__syncthreads()` + `warp_reduce_sum<64>`.
- `fusion.shared_up` (`mmvq.cu:800, 1664`): `shared_expert = blockIdx.y == gridDim.y-1`, `vx = shared_up`,
  `vgate = shared_gate`, `dst = shared_dst`; gilt nur `ne11==1 && ne03==1 && ne13==1` (also T=1).
- **GLU im Epilog** (`mmvq.cu:965-1060`): `tmp` (up) und `tmp_gate` (gate) derselben Zeile im selben Block,
  `result *= silu(gate)` bzw. `SWIGLU_OAI`/`SWIGLU_CLAMP` mit `glu_limit`. Kein Zwischenpuffer.
- Dense bf16/f32: `should_use_mmvf` → `mul_mat_vec_f` (`mmvf.cu:18`): Grid = `n_out`, Block 64–256
  (`mmvf_block_size(n_in)`), 4 B je Thread je Iteration, ein Akkumulator — gemessen 197 GB/s (4096×14336).
- **Aktivierungen**: `quantize_row_q8_1_cuda` läuft in `ggml_cuda_mul_mat_vec_q`, außer der Produzent hat die
  q8_1-Zeilen schon geschrieben (`[TAG_CONVERT_SCRATCH]`, `common-context.cuh:163`: **der fusionierte
  RMS_NORM→MUL-Kernel schreibt sie mit**).
- **MMQ** (`mmq.cu:526`): gfx900 → `return n_experts > 0;` (MMQ nur MoE; dichte quantisierte Matrizen =
  Dequant + hipBLAS).
- **Flash-Attention** (`fattn.cu`): gfx900 ohne Tensor Cores → TILE/VEC; Masken über
  `flash_attn_mask_to_sparse_indices`, QSA-Zelllisten via `top_k_mask_kernel`/`top_k_rows_{,grouped}_kernel`
  (`top-k-mask.cu`).
- **PDL** nur bei PTX ≥ 90 (`ggml-cuda.cu:947`) → auf HIP/gfx900 nicht aktiv.
- Graph: Capture in 512-Knoten-Chunks, `ggml_cuda_graph_check_compability` schaltet Graphs ab, wenn
  `mul_mat_id_needs_sync` (Host-Sortier-Fallback); Concurrent Events (Fork/Join über Events) für
  Fill/Book/Host-Call.

### MoE-Cache (`llama-moe-cache.cpp` + `internal-ops.cu`)
- Class-LRU, 8 Klassen, CRF mit Halbwertszeit 128 Tokens, `slot_map` als Host-Gewicht bzw. im Graph
  `ggml_internal_cache_assign` (ein Block, 32-Lane-Warps, 4/5-Ebenen-Ausgabe: Slot, zu kopierender Experte,
  Hit-Slot, Miss-Slot, Host-Experte; Carry in 1/65536 für die Share-Quote; Misses nach Expertennummer sortiert).
- `cache_fill` auf 3 Nebenströmen („few blocks: the source is read over the bus"), `cache_book` (CRF/Uhr) auf
  einem eigenen Nebenstrom.
- Graph: **Zwei-Pass** — `mul_mat_id(slots)` (Treffer) läuft, während die Misses kopiert werden, dann
  `mul_mat_id(slots_miss)` + `ggml_add`; Host-Anteil über `ggml_internal_host_call` (Kernel kopiert die Args in
  Pinned-Host-Speicher, ein CUDA-Runtime-Thread führt einen **CPU-ggml-Graph** aus, `get_host_part`), Ergebnis
  über `build_host_add`.

### Build (`~/llama.cpp/build`, `ggml-hip/CMakeLists.txt`)
`GGML_HIP=ON`, `GPU_TARGETS=gfx900`, `GGML_HIP_GRAPHS=ON`, `GGML_CUDA_FA=ON`, `GGML_HIP_MMQ_MFMA=ON`,
`GGML_HIP_NO_VMM=ON`; force-include `ggml-cuda/device-pass.h`. gfx900-DP4A = dieselbe 6-Instruktionen-Asm
(`common-math.cuh:38`) wie in `include/basalt/kernels/dp4a.hpp`.

## 2. Messungen dieses Abschnitts (alle auf der WX 9100)

- **hc-Read im Motor** (bf16-Pfad, T=1): norm 20 µs + down 47 µs + up 37 µs = **104 µs/Read** (30 GDN Layer:
  0.60 / 1.42 / 1.11 ms; QSA: 0.14 / 0.42 / 0.38). Byte-Volumen 2 × (8192×256 + 256×8192) bf16 = 8.45 MB/Read.
- **`bf16_gemv` isoliert** (tools/bf16_gemv_bench.cpp, 8 rotierte Matrizen): 8192×260 = **22.4 µs (190 GB/s)**,
  256×8192 = **18.0 µs (234 GB/s)**, 2048×2048 = 54.8 µs (153 GB/s). 14 Läufe à 2000 Wiederholungen stabil.
- **Derselbe Kernel im Motor**: 45 µs (down+inject) / 40 µs (silu+up+mix) → **~1.9× langsamer als isoliert**;
  das gilt für alle Stufen (dense Q8_0 258 GB/s im Motor gegen 389 GB/s im Bench).
- **GPU-Takt** (`/sys/kernel/debug/dri/1/amdgpu_pm_info`): während des Dekodierens **99–100 % Last bei
  1020–1030 MHz** (PSTATE 1269, Top-State 1500); im `bf16_gemv`-Bench **1262 MHz**. Screenshot: VDDGFX 1050 mV,
  **GPU Power 110 W (Cap 110 W)**, Edge 64 °C → Power-Cap. Faktor 1269/1023 = 1.24 erklärt nur einen Teil.
- **MoE-Glue-Bench** (`native_grouped_parity --glue --bench-only --bench-h 2048 --bench-ff 512 --bench-gu 8
  --bench-down 8 --glue-t 1 --glue-pool 8`, 7 Gruppen = 23.4 MB): 174.9 µs (134 GB/s); mit 4-fachem
  Gewichts-Prefetch 168.8 µs; Wellen64-GU 174.5 µs (kein Gewinn, Bits ändern sich); `BASALT_GLUE_ITEMS=1`
  (feste Verteilung statt Work-Stealing) 164.2 µs, `=2` (ein Item je Block) 191.9 µs.
  Aufteilung via `BASALT_GLUE_SKIP`: GU 120 µs (15.6 MB → **130 GB/s**), down 40 µs (7.8 MB → **195 GB/s**),
  SwiGLU 4 µs.
- **Triton als Instrument** (`/tmp/tri/*.py`): reine Lesebandbreite 2 MB = 15 µs (140 GB/s), 8 MB = 35 µs
  (240 GB/s), 16 MB = 56.6 µs (296 GB/s), 64/256 MB = 347/370 GB/s. Gruppierte Q8_0-MoE-Matvec (2048×512, 8
  Experten) bestes Ergebnis 86 µs = 170 GB/s — deckt sich mit llama.cpps 176 GB/s (Muster-Grenze der Karte).
  hc-Projektionen in Triton: down 65 µs (256×8192), up 49 µs (8192×256) — schlechter als unser HIP-Gemv.
- **llama.cpp-Referenz** (`test-backend-ops perf`, gleiche Karte): Q8_0 `mul_mat_id` n_used 8, m 768, k 2048 =
  76.1 µs (176 GB/s); dense Q8_0 4096×14336 = 339 µs (184 GB/s); bf16 4096×14336 = 595 µs (197 GB/s);
  f16 4096×14336 = 598 µs (196 GB/s).
- **Stempel-Erkenntnis**: die Summe der Stage-Stempel (33 ms) übersteigt die echte GPU-Arbeit, weil jeder
  Stempel ein 1-Block-Kernel ist, der auf einen freien CU wartet (~800 Stempel/Token). Deshalb sind Stufen
  1.5–2× schlechter als dieselben Kernel isoliert — und deshalb hat Kernel-Tuning einzeln nichts gebracht.
- **Kernelzahl je Layer**: llama.cpp ~12–14, basalt ~20–22.

## 3. Was implementiert wurde und was es brachte

| Commit | Sache | Wirkung |
|---|---|---|
| `43c0d417` | `BASALT_HC8=0/1` (bf16- gegen 8-Bit-HC-Pfad) | beide im Motor gleich (30.4–32.9 vs 30.8–32.2 t/s) |
| `962e37b5` | hc-Read über `bf16_gemv` (`BASALT_GR_GEMV`), MoE-GU Wellen64, 4-facher Prefetch | 28.7 t/s (hc: keine Änderung), Wellen64-MoE 27.2 → zurückgenommen |
| `b216f253` | hc: Inject-Zeilen im selben Launch wie down (65 Blöcke, Welle64 je Zeile) | 28.8–29.0 t/s |
| `d03a377c` | Shared Expert: Gate-Dot + Skalieren in einem Kernel (`gate_scale_rows_kernel`) | — |
| `5ceb80f4` | `__launch_bounds__(threads, minBlocksPerCU)` auf Dekodier-Kernels (dein Patch); `dm_hit_gu_kernel`/`dm_hit_down_kernel` (llama.cpps T=1-Geometrie, GLU im Epilog) in `dec_moe_vram` für Q8_0 | — |
| `--exp`/`BASALT_EXP` | Exp-Flags per Env (llama-swap startet ohne Shell) | — |
| `7f7f7d00`, `eb6fb861` (User) | `e >= plan->counts[1]`-Guard in den Hit-Kernels; Shuffle-Maske 64 Bit | — |

Diagnose-Knöpfe: `BASALT_GR_GEMV`, `BASALT_GR_TIMING` (nur außerhalb von Graphs), `BASALT_GLUE_ITEMS`,
`BASALT_GLUE_SKIP`, `BASALT_EXP=profile=1,decode_timing=1,host_ev=1`, `BASALT_PREFILL_PROF=1`,
`BASALT_HC8*`, `tools/{mmvq_bench,bf16_gemv_bench,router_bench}.cpp`, `tools/triton_hc8*.py`.

## 4. Offen (die Lücke zu 36 t/s, nach Größe)

1. **Shared Expert in den MoE-Launch** (llama.cpp `mmvq.cu:800`, `fusion.cu:191`): unser Shared Expert läuft
   auf einem Nebenstrom mit 5–7 Launches (`shared_expert.cu`: quantize, gate, up, swiglu_quant, down,
   gate_scale) = 52 µs/Layer = **2.1 ms**.
2. **GLU im gate/up-Epilog + gewichtete Summe ein Kernel** (`mmvq.cu:965`, `fusion.cu:936`): bei uns
   `swiglu_q8_1_entries_pdl_kernel` + `dec_moe_wait` + `dec_moe_combine` = 3 Launches/Layer.
3. **MoE-GU-Geometrie**: eine Zeile je Block, 128 Threads, Grid (512, 9) statt 8 Zeilen je Arbeitspaket in 224
   persistenten Blöcken mit globalem Work-Stealing-Zähler (GU 130 GB/s gegen llama.cpps 176).
4. **`[TAG_CONVERT_SCRATCH]`**: die q8_1-Zeilen im Norm-Kernel mitschreiben statt separater
   `native_quantize_q8_1`-Launch.
5. **hc pre_gated/post als je ein Kernel** (`dsv4-hc.cu`), `ssm_conv+silu`, `rms_norm+mul(+rope+set_rows)`,
   `topk-moe` (Softmax+Argsort+GetRows) — 4–5 Launches/Layer.
6. **Die 1.9× Motor-gegen-Bench-Lücke** (gleicher Kernel, isoliert 23 µs, im Motor 45 µs): Kandidaten sind
   Takt/Power-Cap (1023 gegen 1262 MHz = 1.24×) plus ~0.6 ms/Token Stempel-/Übergabekosten; noch nicht
   abschließend geklärt.
7. `BASALT_HC8`-Parität: `hc8_parity` FAILED gegen die bf16-Referenz, seit der `BASALT_GR_GEMV`-Pfad die
   bf16-Aktivierungen rundet (Toleranz nachziehen oder Pfad default aus lassen).
8. T=3/8: der `BASALT_GR_GEMV`-Pfad ist dort schlechter (259/666 µs gegen 159/343) → nur T=1 verwenden.

## QSA decode attention on GFX900 (rocm-gfx900 resource/occupancy process)

Sources: `src/models/qwen4exp/kernels/qsa_decode_attn_body.inc` (included twice by `qsa_decode_attn.cu`, `Q4_NS q4_flash`
and `Q4_NS q4_moe`), logical warp mapping `include/basalt/kernels/wave32.hpp`.

- **The wave32 fix is intact and is not to be touched**: `warp_sum()` / `warp_max()` use
  `basalt::kernels::__shfl_xor_w32()` on 32-lane groups (`THREADS 256`, `WARPS THREADS/32`, `lane = t & 31`,
  `warp = t >> 5`). `0xffffffffull` is a 32-lane mask, nothing about VGPRs; physical wave is 64.
- **Resource metadata** (`tools/kernel_resources.py build-gfx900 '<pattern>'`, now also prints private segment and LDS):

| kernel | VGPR | SGPR | spill | private | LDS |
|---|---|---|---|---|---|
| `q4_flash::attn_chunk_kernel<0..3>` | 34/36/38/36 | 39/42/43/40 | 0 | 0 | 10 752, 15 872, 15 872, 15 872 |
| `q4_moe::attn_chunk_kernel<0..3>` | 34/36/38/36 | 38/42/42/40 | 0 | 0 | 10 752, 15 872, 15 872, 15 872 |
| `attn_merge_kernel` | 10 | 26 | 0 | 0 | 15 872 |

  ⇒ no register pressure, no scratch: `amdgpu_waves_per_eu` has nothing to win here; the occupancy limit of this kernel
  family is the LDS footprint (10.7–15.9 KB per workgroup against 64 KB per CU). Register tuning candidates stay
  `gdn_step_norm_multi_kernel` (128 VGPR, 30 spill stores) and the F8/`q6_k` staging kernels.
- **Decode baseline** (model loaded, realistic prompt 108 tokens, 1024 generated): **31.5 t/s**, 31.7 ms/token,
  prompt read 88.4 t/s, expert cache hit 95.0 %. With `--profile` on the engine command line: 29.1 t/s (the stamps cost
  ~2.4 t/s).
- **Stage profile**: `--profile` / `--decode-timing` are CLI flags of the engine (`flags.cpp:127/130`), there is no env
  equivalent; the numbers do not appear in the llama-swap engine log, the print path still has to be located
  (`prof_on_`, `collect_profile()` in `decode/verify`). Config change for it: `/etc/llama-swap/config.yaml` `cmd:`.
- **CUDA residue**: log strings still said `CUDA0`, and `src/core/vmm.cpp` carried a dead CUDA driver-API `#else`
  branch; both removed. Rule: no CUDA wording in core or qwen4exp, other model directories are out of scope.
- Open: QSA attention-ms per decode step (needs the profile print path), and only then the launch-geometry /
  occupancy sweep for `attn_chunk_kernel`.

## Decode-Stage-Profil 2025-12-25 (spec 0, 1024 Token, `--profile --decode-timing`)

Baseline ohne Flags: **31.5 t/s** (31.7 ms/Token, Prompt 108 Token). Mit `--profile --decode-timing`:
**29.0 t/s** (34.5 ms/Token) — die Stempel kosten ~2.7 ms/Token. Fensterprofil (1027 Fenster,
32.56 ms/Fenster, T=1.00), ms/Fenster:

| Stage | GDN (30 Layer) | QSA (10 Layer) | Summe | Anteil |
|---|---|---|---|---|
| VRAM hits (echte Experten-GEMMs) | 4.91 | 1.64 | **6.55** | 20 % |
| hc-read1 + router | 4.02 | 1.34 | **5.36** | 16 % |
| hc0 norm/down/up | 0.54 / 1.21 / 1.04 | 0.14 / 0.38 / 0.35 | **3.66** | 11 % |
| dense GEMMs (q8+qkv 2.29, z 2.09, q+q-idx 1.96, head 1.69, out-proj 1.24+0.38) | 7.31 | 2.34 | **9.65** | 30 % |
| shared+quant | 1.33 | 0.44 | **1.77** | 5 % |
| waitCPU (CPU-Pool-Experten) | 1.05 | 0.36 | **1.41** | 4 % |
| rec 0.74 · ab 0.47 · conv 0.28 · attention 0.64 · copy+combine 0.56 · scores 0.10 · Kleinkram | | | **2.79** | 9 % |
| waitA/waitB/PCIe/gap | 0.35 | 0.15 | 0.50 | 2 % |

Verbesserung gegenüber 12-23 schon drin: `attention` **1.08 → 0.64 ms** (Head-Split-2, `38b534ae`).

**Ziele für 36 t/s (27.8 ms/Token, also −3.9 ms):**
1. **hc-Read 7.4 ms/Token** (2 Reads × 40 Layer × ~93 µs): isoliert messen dieselben Kernel
   `bf16_gemv`: 22.4 µs (down+inject 8192×260) + 18.0 µs (up 256×8192) = ~40 µs, also **2.3×** unter dem
   Motorwert. Der Grund ist Geometrie, nicht Bandbreite: `gr_down` läuft mit 41 Blöcken auf 64 CUs und
   wiederholt die Norm in jedem Block (40 KB LDS ⇒ 1 Block/CU); die hc8-Variante (halb so viele Bytes)
   bringt im Motor nichts ⇒ latency-bound. Hebel: Norm als eigener Kernel + Down/Up mit mehr Blöcken
   (Ziel ~50 µs/Read ⇒ −3.4 ms/Token ⇒ ~35.5 t/s).
2. **Dense GEMMs 9.65 ms**: `z` 2.09 und `q+q-idx` 1.96 ms sind für ihre Größe zu teuer (je Layer ~70 µs) —
   gegen die 190–260 GB/s der isolierten `bf16_gemv`-Bench prüfen.
3. **VRAM hits 6.55 ms**: MoE-Glue bei 130–176 GB/s (llama.cpp 176 GB/s; Karte ~230 GB/s) — Fusion
   Shared-Expert/GLU-Epilog/gew. Summe (Punkte 1–4 der Offen-Liste).
4. **shared+quant 1.77 ms**: Fusion in den MoE-Launch.

Werkzeuge: `tests/models/qwen4exp/kernels/qsa_decode_attn_bench.cu` (QSA, mit Bit-Vergleich),
`tools/decode_parts_bench.cpp` (hc-Read-Varianten, shared-expert-Gate, kalte 256-MB-Messung),
`tools/kernel_resources.py build-gfx900 '<regex>'` (VGPR/SGPR/Spill/Private/LDS je Kernel).

## hc-Read isoliert gemessen (2025-12-25, `tests/models/qwen4exp/kernels/gr_read_bench.cu`)

kA3b (embd 2048, hc 4, lr 256), T=1, 8 rotierte Gewichtskopien, 256 MB L2-Flush vor jedem Lauf,
hipEvents, 40 Iterationen, Median:

| Variante | µs |
|---|---|
| (Kalibrierung) leerer Kernel | **7.3** |
| ganzer Read `kHcStaged` — **Stand vor den zwei Fixes** (`234238e7`) | 79.2 |
| ganzer Read `kHcStaged` — **Stand nach den zwei Fixes** (`2e9e4200`, heute im Baum) | 72.5 |
| ganzer Read `kHcSplit` | 77.3 |
| ganzer Read `kHcPlain` | 89.3 |
| `gr_norm_split_kernel` (Grid 1×4) | 16.5 |
| `gr_down_staged` 8 Warps/Block (33 Blöcke) | 42.1 |
| `gr_down_staged` 4 Warps/Block (65 Blöcke) | 51.6 |
| `gr_down_staged` 2 Warps/Block (129 Blöcke) | 56.8 |
| `gr_up_multi_kernel` (UPM_COLS 8 → 256 Blöcke) | 35.9 |

- **Der leere Kernel misst 7.3 µs** — jede Einzelmessung hier trägt ~7 µs Launch/Schluss-Overhead, und der
  Profiler-Stempel (`gpu_stamp` = 1-Block-Kernel) kostet dasselbe. Deshalb zeigt das Motorprofil 18+40+35 = 93 µs
  für einen Read, während die drei Kernel zusammen nur ~72 µs Arbeit sind.
- Echte Arbeit: norm ~9 µs, down ~35 µs (5.3 MB → 150 GB/s), up ~29 µs (5.2 MB → 180 GB/s).
  Der Read läuft 40 Layer × 2 = 80× pro Token ⇒ **~5.8 ms/Token** bei 79 µs, Ziel 50 µs ⇒ −2.3 ms.
- **Was nichts brachte:** 8-Zeilen-Gewichts-Prefetch im up-Kernel (42.7 → 65.4 µs, Registerdruck),
  4 bzw. 2 Warps/Block im gestagten down (52 / 57 µs gegen 40).
- **Was blieb:** Norm-Loop auf den eigenen Stream begrenzt (gleiche Elemente, gleiche Ordnung) und
  `UPM_COLS` 16 → 8 (128 → 256 Blöcke): Read 79.4 → 72.5 µs, gepusht `2e9e4200`.

## Dense Q8_0-Projektionen und Launch-Kosten (2025-12-25, `tests/models/qwen4exp/kernels/dense_mmvq_bench.cu`)

Produktions-`native_mmvq`, ncols=1, 8 rotierte Gewichtskopien, hipEvents, 40 Iterationen, Median (min):

| Shape | 256 MB Flush | 4 MB Flush | Bytes |
|---|---|---|---|
| QSA q+gate 2048×8192 | 95.2 µs (57.2) = 187 GB/s | 77.7 µs (54.2) = **229 GB/s** | 17.8 MB |
| GDN out 4096×2048 | 82.1 µs (65.6) = 108 GB/s | 64.5 µs (63.3) = 138 GB/s | 8.9 MB |
| GDN q/k 2048×2048 | 27.0 µs (21.2) = 165 GB/s | 23.3 µs (21.5) = 191 GB/s | 4.5 MB |
| indexer q 2048×128 | 12.4 µs = 22 GB/s | 10.3 µs = 27 GB/s | 0.3 MB |
| (bf16-GEMV gleicher Shape) q+gate | 177.6 µs = 189 GB/s | 178.6 µs = 188 GB/s | 33.6 MB |

- **Der 256-MB-Flush verteuuert den folgenden Kernel um ~20 %** (L2 ist 4 MB, ein 4-MB-Flush evictet genauso):
  q+gate 95.2 → 77.7 µs. Große Flush-Mengen verzerren also die Messung nach oben.
- **Leere Kernel, kumulativ**: 1 = 7.7 µs, 2 = 9.6, 4 = 13.5, 8 = 21.5, 16 = 39.3, 32 = 69.4 µs
  ⇒ **~2.0 µs je zusätzlichem Kernel** (nicht 7.3; die 7.3 sind der Sockel eines einzelnen Events-Paars).
  320 zusätzliche Launches pro Token (8 je Layer × 40) ≈ **0.64 ms/Token**.
- **`q+q-idx` (91 GB/s im Motorprofil) ist kein Kernel-Problem**: derselbe GEMV erreicht isoliert 229 GB/s
  (77.7 µs für 17.8 MB). Die Stage misst 196 µs/Layer, weil dort vier Ströme (wq, v, indexer k, indexer q, kv_post)
  parallel laufen, jeder Stempel ~2 µs kostet und die kleinen Indexer-Projektionen (0.3 MB) mit ~10 µs fast
  vollständig Launch-Sockel sind.
- **Konsequenz**: der Hebel in den QSA-Layern ist nicht der GEMV, sondern weniger Kleinkernel/Stempel; in den
  GDN-Layern lohnt `out`/`z` (138 GB/s statt 229 bei gleicher Bauart) eine Geometrie-Prüfung.

## Q8_0-Einzeilenkern: Zeilen pro Block (2025-12-25, `dense_mmvq_bench.cu`)

`native_small_q80_kernel` (Q8_0, ncols=1, gfx900) hatte 4 Zeilen je Block bei 128 Threads (4 Warp-Gruppen).
`ROWS` ist jetzt Template-Parameter; der Schreibpfad behält einen Warp je Zeile und jede Lane ihre kbx-Kette,
also sind alle Zeilen **bitweise gleich** (Bench gibt einen Hash der Ausgabe aus: bei ROWS 1/2/4 identisch).

p50/p90 in µs, 4 MB Flush, 60 Iterationen, Median aus gespeicherten Einzelwerten:

| Shape | rows 4 | rows 2 | rows 1 |
|---|---|---|---|
| GDN out / GDN z 4096×2048 | 65,5 / 172,5 | 36,2 / 36,9 | **34,7 / 36,7** |
| QSA q+gate 8192×2048 | 56,6 / 96,7 | 55,7 / 57,0 | **54,1 / 55,6** |
| GDN q/k 2048×2048 | 21,5 / 91,1 | 66,8 / 92,0 | **21,3 / 22,4** |
| shared up 2048×512 | 12,4 | 12,3 | 12,3 |
| shared dn 512×2048 | **11,4** | 11,4 | 13,2 |
| indexer q 2048×128 | 9,6 | 10,2 | 9,6 |

⇒ **Default ist jetzt eine Zeile je Block** (`5da0fae4`); `BASALT_Q80_ROWS=2|4` schaltet für ein A/B im Motor zurück.
Erwartung im Motor: `out-proj` 1,24 ms und `z` 2,09 ms (beide 4096×2048) zusammen etwa halbiert → ~1,5 ms/Token.

## hc-Read: Variantenwahl (2025-12-25, `gr_read_bench.cu`, kA3b, T=1, kalt, 100 Iterationen, p50/p90)

| Variante | p50 | p90 |
|---|---|---|
| leerer Kernel (Sockel) | 7,7 | 8,3 |
| **Read `kHcSplit`** (Norm je Stream, dann `gr_down_multi_kernel`) | **77,8** | 79,4 |
| Read `kHcStaged` (mit LDS-Staging) | 88,9 | 91,6 |
| Read `kHcPlain` | 90,2 | 92,9 |
| `gr_down_staged` allein | 40,6 | 43,4 |
| `gr_down_reg` (ohne LDS, 33 Blöcke) | 33,3 | 34,7 |
| `gr_norm_split` (Grid 1×4) | 16,7 | 18,1 |
| `gr_up_multi` (UPM_COLS 8) | 34,2 | 35,4 |

- **Der Motor fährt jetzt `kHcSplit`** (vorher `kHcStaged`): −11 µs/Read × 80 Reads ≈ **−0,9 ms/Token**, vom
  `fused_gr_selftest` weiterhin bitweise gegen den Plain-Read geprüft (Rückfall auf plain, wenn ein Bit abweicht).
- Urasche: das LDS-Staging des gestagten Kerns kostet **jeden Block** eine volle Kopie der Aktivierungskacheln
  (33 Blöcke × 40 KB gegen 4,2 MB Gewichte) und frisst den Gewinn wieder auf. Eine Register-Variante ohne Staging
  (`gr_down_reg`, 33,3 µs allein) bringt im Gesamtablauf nichts (88,9 µs) — im Bench nachgestellt, nicht eingebaut.
- 4 und 2 Warps/Block im gestagten Kern: 49,8 / 56,3 µs (verworfen). `gr_down_reg` bei 8 Warps bitgleich zum
  gestagten Kern (0 von 260 Werten), bei 2 Warps 2 Abweichungen — deshalb bleibt die Split-Variante.

## MoE-T=1-Hit-Kernel im Motor gemessen (2025-12-26): kein Gewinn

`dm_hit_gu_kernel`/`dm_hit_down_kernel` (llama.cpps T=1-Geometrie, GLU im Epilog, `57fb91a8`) gegen den Default
`native_expert_grouped`, Schalter `BASALT_DM_HIT=1` (`dm_->vram = 0`), sonst identische Bedingungen
(`BASALT_Q80_ROWS` ungesetzt, 1200 Token Streaming, Median-Tokenzeit der zweiten Hälfte, Modell je Variante frisch):

| Variante | Läufe (t/s, Median-Tokenzeit) | Mittel | Hitrate |
|---|---|---|---|
| default `native_expert_grouped` | 30,95 · 30,94 · 30,78 · 31,01 | **30,92** | 95,5 % |
| `BASALT_DM_HIT=1` (Hit-Kernel) | 30,82 · 30,64 · 30,90 · 31,12 | **30,87** | 95,3–96,0 % |

⇒ **Im Rauschen gleich** (±0,2 t/s). Die Experten-GEMMs sind damit als Engpass ausgeschlossen — konsistent mit
163 GB/s im Profil gegen 176 GB/s bei llama.cpp: der Unterschied liegt nicht in der Kernel-Geometrie der MoE.
Der Schalter bleibt Default aus; die Kernel bleiben im Baum (Parity bitgleich bei T=1/3/8) als A/B-Option.

Messprotokoll für weitere A/B: `/tmp/bench.py` (greedy `temperature: 0`, `seed: 47`, sha256 über den Text),
`/tmp/steady.py` (Streaming, erste 64 / Mitte / letzte 400 / Median-Tokenzeit). Kurze Bursts (100+ t/s am Anfang)
sind kein Maß; über den ganzen Lauf gemittelt streut derselbe Build um ±4 %, im Median der zweiten Hälfte um ±0,01 t/s.

## Greedy-Reproduzierbarkeit (2025-12-26): die Expertenplatzierung ist die Ursache, keine Race

- Ohne Pin: zwei identische Requests (`temperature: 0, seed: 47`, 600 Token, gleicher Prozess) divergieren nach ~24
  Zeichen (`Das Leuchten im Erz` gegen `Das Licht im Erz`), 129 gegen 155 Token.
- Mit `--diag-fixed-experts` (Decode: kein Experte im VRAM, alles rechnet der CPU-Pool, Platzierung fest):
  zwei identische Requests, 128 Token → **sha256 beide `a14c046717dfc457`**, Output byteidentisch.
  (Dekodierrate dabei 1,5–1,8 t/s, Hitrate 0 % — die Variante taugt nur als Determinismus-Test.)
- ⇒ Die Numerik des Motors ist reproduzierbar, solange die Platzierung feststeht; im Normalbetrieb kippt greedy,
  weil der Cache-Zustand pro Request andere Experten auf CPU gegen GPU legt (CPU- und GPU-Experten addieren in
  anderer Reihenfolge). Ein Output-Hash-Vergleich über Varianten braucht daher feste Platzierung.
- Nebenbei: die Antworten des Modells stehen im Stream in `reasoning_content` (content bleibt null bis `</think>`);
  der Bench-Client muss beides zusammensetzen, sonst zählt er null Token.

## gr_down_reg eingebaut und wieder zurueckgenommen (2025-12-26)

`gr_down_reg_kernel` (Down-Projektion ohne LDS-Staging, Aktivierungen je Chunk direkt aus `m.xn`) ist **bitgleich**
zum Split-Read: `whole read kHcSplit vs kHcPlain: lo 0/256, inject 0/4, mixed 0/2048 -> bitgleich`.
Isoliert ist er schneller (33,8 gegen 40,5 us p50), **im Ablauf aber langsamer**:

| ganzer Read (p50, 100 Iter., 3 Laeufe) | us |
|---|---|
| `kHcSplit` mit `gr_down_multi_kernel` (Stand `abb6efef`) | 77,8 / 78,1 / 78,1 |
| `kHcSplit` mit `gr_down_reg_kernel` | 89,6 / 89,6 / 90,4 |
| `kHcStaged` | 77,9 / 78,2 / 78,4 |

⇒ Die Einzelkernel-Zeit sagt den Ablauf nicht voraus (L2-Zustand nach dem Norm-Kernel, Startverhalten). Die
Änderung ist zurückgenommen; `kHcSplit` und `kHcStaged` sind im Ablauf gleich schnell (78 us).
Lehre für weitere hc-Arbeit: nur die Summe des ganzen Reads zählt, Einzelmessungen täuschen hier um bis zu 12 us.

## hc-`up`: Epilog je Zeile parallel statt seriell auf Lane 0 (2025-12-26) — +0.54 t/s

`gr_up_multi_kernel` rechnete den Epilog (R, w_norm, rs, sigmoid, R_out, g) auf **Lane 0, eine Zeile nach der
anderen** (der Code parallelisierte nur ueber Tokens; bei T=1 also ein Thread fuer 32 Zeilen). Jetzt werden die Dots
je Zeile in Shared abgelegt (`dots[T][HC*UPM_COLS]`, 1 KB) und danach **ein Thread je Zeile** epilogisiert; jede Zeile
macht dieselben Operationen in derselben Reihenfolge.

| | vorher | jetzt |
|---|---|---|
| `gr_up_multi` isoliert (p50) | 34,5 us | **26,7 us** |
| ganzer Read `kHcSplit` | 77,9 us | **69,6 us** |
| ganzer Read `kHcPlain` | 90,2 us | 81,5 us |
| Motor, Median-Tokenzeit 2. Haelfte | 30,92 t/s (4 Laeufe) | **31,46 t/s** (31,47 / 31,40 / 31,51) |

Bitgleichheit gegen den Vorher-Kernel (Kopie im Bench, gleiche Norm+Down-Ausgabe): `up-Projektion alt vs neu
(mixed): 0 von 2048 -> bitgleich`. Hitrate in beiden Messreihen 95,5 %.

Lehre: die hc-Kernel waren bei T=1 **epilog-seriengebunden** (ein Thread, 32 Zeilen, je 2-5 L2-lastige Skalare +
sigmoid). Fuer weitere Kandidaten lohnt der Blick auf dieselbe Form: skalare Nacharbeit auf `lane == 0`/`threadIdx.x == 0`
bei T=1.

## CPU-Expertenpfad auf dem i7-4790K (2025-12-26)

Ein Q8_0/Q8_0-Experte im Pack-Format (gate 512x2048 + up 512x2048 + down 2048x512 = 3,34 MB),
`tests/kernels/cpu_expert_bench.cpp`, ein Thread:

| Fall | vorher | mit Prefetch (+8 Bloecke) | mehrzeilig (2 / 4 Zeilen) |
|---|---|---|---|
| L3-resident (eine Kopie) | 203 us / 16,4 GB/s | 204 us / 16,3 | 167 / 155 us = 20,0 / 21,6 GB/s |
| DDR3 (16 Kopien, 53 MB — wie im Motor) | 260 us / 12,9 GB/s | **239 us / 14,0 GB/s** | 299 / 301 us = 11,2 / 11,1 GB/s |

- **Mehrzeilige Q8_0-Dots (nrc 2/4, ein Aktivierungs-Load fuer 2-4 Gewichtszeilen, unabhaengige FMA-Ketten)**
  helfen nur im L3-Fall (+32 %) und **schaden im DDR3-Fall** (−14 %): die 2-4 Zeilenströme kosten den
  Hardware-Prefetcher mehr, als die zusaetzliche ILP bringt. Der Motor liest die Experten aus dem RAM
  (22,9 GiB) → **nicht eingebaut**, die Varianten sind wieder aus dem Baum.
- **Bleibt: `_mm_prefetch(x + ib + 8)` im `ggml_vec_dot_q8_0_q8_0`** (272 B voraus): 12,9 → 14,0 GB/s (+8 %),
  bitgleich (Prefetch aendert keine Werte). Groessere Abstaende (24/32/48 Bloecke) sind schlechter (12,4 / 9,6 / 9,6).
- Bandbreiten-Decke: DDR3-1600 dual channel = 25,6 GB/s theoretisch, auf diesem Board gemessen 20-22 GB/s;
  unser Expertenstream liegt bei 14,0 GB/s = ~65 % davon.
- `--pool-workers 6` statt der automatischen 3: kein Unterschied (31,64/31,51 gegen 31,76/31,51 t/s) — die Worker
  teilen sich dieselbe Speicher- und Kernressource. Config wieder auf auto.
- `checkpoint-pool-mib` 512 statt 2048: 32,01 gegen 31,64 t/s, aber Hitrate und freier VRAM unveraendert und der
  Abstand innerhalb der Tagesdrift → zurueckgestellt, Setting bleibt 2048.

## CPU-Pfad: Gate-dann-Up-Streaming + Prefetch, im Motor gemessen (2025-12-26)

- `gu_rows_ggml` liest jetzt **erst alle Gate-Zeilen, dann alle Up-Zeilen** (der Gate-Wert wartet in `ff[t][r]`), statt
  Gate- und Up-Zeile abwechselnd (zwei Stroeme 1,1 MB auseinander). Dazu `_mm_prefetch(x + ib + 8)` im
  `ggml_vec_dot_q8_0_q8_0`. Ergebnis im Experten-Bench (DDR3, 16 Kopien): 12,9 -> **14,4 GB/s** (260 -> 232 us).
- **Motor** (1200 Token Streaming, Median-Tokenzeit 2. Haelfte, 3 Laeufe): **31,89 / 31,74 / 31,74 t/s** (Mittel 31,79)
  gegen 31,46 (31,47/31,40/31,51) vorher und 31,64 in der Config-Messreihe. Also ~+0,2 t/s — klein, aber die
  Ausgabe-Hashes sind **identisch** zu den Laeufen vor der Aenderung (`42bb2a981238d9ed`, `58e5984392873f69`,
  `e350843c22f504b8`): der CPU-Pfad rechnet bitgleich.

## Shared-Expert Gate/Up in einem Launch (2025-12-26): bitgleich, im Motor neutral

`native_small_q80_pair_kernel` + `native_mmvq_pair` (native_mmvq.cu): zwei Q8_0-Matrizen gleicher Form gegen eine
Aktivierung in einem Launch, Blocks [0, n_out) erste Matrix, [n_out, 2 n_out) zweite; jeder Block ruft denselben
`small_q80_body<true,false,1>` → jede Zeile hat die Bits eines eigenen `native_mmvq`-Aufrufs.
`shared_expert_multi_rows` nutzt es bei `n_tok == 1 && gate_type == up_type == 8` (ein Launch statt zwei, kein
Stream-Event mehr). `shared_expert_parity`: 0 failures.
Motor (3 Laeufe, 1200 Token): 32,10 / 31,80 / 31,66 = **31,85 t/s** gegen 31,79 vorher — **im Rauschen**, die
Ausgabe-Hashes sind unveraendert. Bleibt drin (ein Launch und ein Event weniger je Layer), bringt aber nichts Messbares:
der Launch-Sockel ist im Graph-Betrieb offenbar kleiner als die 2 us aus dem Einzelkernel-Bench.

## waitCPU ist kein Engpass — `--wait-stats` (2025-12-26)

Das Stage-Profil nennt `waitCPU` 1,20 ms/Fenster (GDN 0,89 + QSA 0,31). `--wait-stats` (Zaehler im
`dm_wait_kernel`, Bericht alle 200 Fenster) zeigt dagegen:

```
peer 0 : 40.00 layers/window, 8.8-9.9 % waited, wait 1.9-2.4 us/layer (past GPU0: peer 0.00, CPU 2.35)
         GPU0 done 210.6 us after the doorbell, 8.8-9.9 % with CPU entries
total:   0.074-0.159 ms/window waited (the peer past GPU0 0.000, the CPU pool 0.094)
```

⇒ Die GPU wartet **0,09 ms/Token** auf den CPU-Pool, nicht 1,2 ms: bei ~9 % der Layer (rund 4 von 40) liegt ein
CPU-Experte an, und der GPU-Stall ist dann nur ~2 us — die CPU-Experten sind praktisch vollstaendig von der
GPU-Arbeit im selben Layer ueberlagert (GPU braucht 210 us nach dem Doorbell bis zum Ende ihres MoE-Teils, die CPU
~80 us). Die 1,20 ms im Stage-Profil sind zum groessten Teil Stempel- und Ring-/Doorbell-Launch-Kosten, nicht Warten.

Konsequenz: CPU/GPU-Transfer, Experten-Prefetch und Pool-Aufteilung sind **nicht** der Hebel; der Posten ist
abgehakt. Auch die Zahl der CPU-Experten (0,41 je Layer) ist kein Thema mehr.

## Abschluss Kernel- und Tokensuche Qwen4Exp (2025-12-26)

**Ergebnis: 31,85 t/s steady** (Median-Tokenzeit der zweiten Haelfte, 1200 Token Streaming, Hitrate 95,5 %),
Session-Start 30,92 t/s. Jede uebernommene Aenderung ist bitgleich verifiziert (Parity-Suiten bzw. Hash der
generierten Tokens unveraendert).

| Aenderung | Commit | Effekt |
|---|---|---|
| QSA-Decode-Attention: Value-Pass auf zwei Head-Gruppen (512 Threads) | `38b534ae` | 78 -> 47 us je Chunk-Kernel, 102 -> 70 us je Call; `attention` im Profil 1,08 -> 0,64 ms |
| Q8_0-Einzeilenkern: eine Ausgabezeile je Block (`BASALT_Q80_ROWS`), 1,9x bei 4096 Zeilen | `936ff9b1` | `z` 2,09 -> 0,99 ms, `out-proj` 1,24 -> 1,32 (Rauschen) |
| hc-Read: `kHcSplit` statt `kHcStaged` (LDS-Staging kostete je Block eine Aktivierungskopie) | `fbfd18fd` | Read 88,9 -> 77,9 us |
| hc-`up`: Epilog je Zeile parallel statt seriell auf Lane 0 | `9c5f5a08` | Read 77,9 -> 69,6 us; Motor 30,92 -> 31,46 t/s |
| CPU-Experten: Gate-dann-Up-Streaming + Prefetch 8 Bloecke | `b042674f` | Expertenstream 12,9 -> 14,4 GB/s; Motor -> 31,79 t/s |
| Shared-Expert Gate/Up in einem Launch (`native_mmvq_pair`) | `d739cf35` | bitgleich, im Motor neutral (31,85) |
| MoE-T=1-Hit-Kernel (`dm_hit_gu_kernel`/`dm_hit_down_kernel`) wieder im Baum, Schalter `BASALT_DM_HIT=1`, Default aus | `57fb91a8` | gemessen kein Gewinn (30,87 gegen 30,92) |

**Gemessen und verworfen** (nicht wiederholen): MoE-Hit-Kernel; `gr_down_reg` (isoliert 6,7 us schneller, im Ablauf
11,5 us langsamer); hc-Warpzahlen 4/2; `UPM_COLS` 4/2/1; 1-Zeilen-Prefetch im `up`; mehrzeilige CPU-Q8_0-Dots
(L3 +32 %, DDR3 -14 %); `--pool-workers 6`; `checkpoint-pool-mib 512`; Prefetch-Abstaende 24/32/48;
`waitCPU` als Engpass (real 0,09 ms/Token laut `--wait-stats`).

**Was am Motor noch offen bleibt, aber nicht ohne Numerik-Entscheidung geht:** hc-`down` mit mehr Bloecken
(33 auf 64 CUs, ~40 us isoliert) — nicht bitgleich aufteilbar; `--spec 2` (MTP) ist aus (Nutzer-Setting).

**Der Expert-Profile (`data/profiles/qwen4exp-40x256.prof`)**: Binaerdatei, Kopf 5 x uint32
{version=1, n_layers=40, n_expert=256, slots=10240, n_ranked=10240}, danach `n_ranked` Paare (uint16 layer,
uint16 expert) in Rangfolge. Es ist die **Routing-Haeufigkeit** aller (Layer, Experte)-Paare aus echtem Betrieb
(`--expert-profile-save`/`-save-every`, aus den Nutzungszaehlern des adaptiven Tiers). Beim Laden fuellt
`load/cache_fill.cpp` den VRAM-Experten-Cache **einmalig** in dieser Reihenfolge (Log: "pre-filled 3703 of 3703
slots from the profile"), bis die Kapazitaet voll ist; danach findet die Decode-Zuteilung keinen Platz mehr, d. h.
jeder nicht im Profil gefuehrte Experte bleibt ein CPU-Miss. Das Profil ist damit die **Richtlinie** (welche
Experten im VRAM wohnen), nicht nur ein Hinweis.

**Tokensuche/Kernelarbeit Qwen4Exp: abgeschlossen.**

## Expert-Profil: flaches Platzhalter-Profil gegen gelerntes gemessen (2025-12-26)

Das ausgelieferte `data/profiles/qwen4exp-40x256.prof` ist **flach**: die Rangfolge ist die Identitaet
(0,0),(0,1)...,(39,255) — Commit `f8d6d883` nennt es selbst einen Platzhalter ("Flat (every pair ranked,
layer-major) so any --expert-cache takes a prefix; an adaptive run replaces it"). Kopf: 5 x uint32
{version 1, 40 Layer, 256 Experten, 10240 Slots, 10240 Paare}, danach 10240 Paare (uint16 Layer, uint16 Experte).

Gelerntes Profil erzeugt: standalone `basalt serve --expert-profile-save /tmp/q4_real.prof
--expert-profile-save-every 0.5` (nicht ueber llama-swap — dessen systemd-Sandbox laesst /tmp nicht mitschreiben),
6 verschiedene Prompts x 500 Token, danach 81940 Bytes, Rangfolge echt (Spitze (5,133),(4,14),(30,15)...).

| Profil | t/s (3 Laeufe, Median 2. Haelfte) | Hitrate | VRAM-Tausch je Request |
|---|---|---|---|
| flach (ausgeliefert) | 31,89 / 31,74 / 31,74 = **31,79** | 95,5 % | ~6546 |
| gelernt (3000 Token) | 31,96 / 31,67 / 31,74 = **31,79** | 95,1-95,5 % | ~5500-5700 |

⇒ **Kein Unterschied.** Der adaptive Tier regelt die Platzierung innerhalb eines Requests so oder so auf ~95,5 %
(3703 Slots fuer 10240 Paare = 36 % der Experten passen nur in den VRAM); das Profil bestimmt nur den Startzustand.
Die 4-6 t/s liegen nicht im Profil. `basalt_config.json` steht wieder auf dem ausgelieferten Profil, das gelernte
liegt als `/models/qwen4/qwen4exp-40x256-learned.prof` fuer spaetere Versuche daneben.
Nebenbefund: `pkill -f "<befehlstext>"` killt auch die eigene Shell, wenn der Text in der Kommandozeile steht.

## MTP an (`spec: 2`) und die llama.cpp-Draft-Flags (2025-12-26)

`basalt_config.json`: `spec` 0 -> **2** (bleibt an), Server neu gestartet.

| Einstellung | 1200 Token, Tokenrate 2. Haelfte (3 Laeufe) | Engine-Log | Acceptance |
|---|---|---|---|
| spec 0 (aus) | 31,55 / 31,51 / 31,60 = **31,55 t/s** | 31,5 t/s | – |
| **spec 2** | 32,29 / 32,65 / 32,54 = **32,49 t/s** | 32,7 t/s | 376 von 553 = 68 % |
| spec 3 | 31,68 / 31,71 / 31,29 = 31,56 t/s | 32,6 t/s | 453 von 682 = 66 % |

⇒ **spec 2 ist das Optimum** (+0,9 t/s gegen aus); spec 3 bringt nichts mehr (mehr Verifikationsarbeit pro Fenster).
Messhinweis: bei MTP kommen Tokens in Schueben, die Median-Luecke zwischen Chunks taeuscht (27 t/s) — maszgeblich ist
Tokens/Zeit ueber die zweite Haelfte (`/tmp/bench.py` rechnet das jetzt so).

**llama.cpp-Flags gegen basalt:**
| llama.cpp | basalt |
|---|---|
| `--spec-type draft-mtp` | `--spec 2` (MTP-Drafter, Fenster bis 2; mit Suffix-Drafter bis 4) |
| `--spec-ngram-map-k4v`, `-size-n/-m` | Suffix-/Prompt-Lookup-Drafter `--suffix-draft N` (Default 3, an) — kein n-gram-Statistik-Drafter, sondern Wiederholungssuche im Kontext; Auswahl ueber `DraftPolicy` (gelernte Erwartung Nutzen/Kosten je Fenstergroesze) |
| `--spec-draft-n-max 2` | `--spec 2` |
| `--spec-draft-p-min 0.6` | **nicht vorhanden**; stattdessen die gelernte `DraftPolicy` (`include/basalt/spec/draft_policy.hpp`), die Lookup- gegen MTP-Fenster und die Fenstergroesze nach erwarteten committeten Tokens je ms waehlt. `--relaxed-drafting P` ist etwas anderes (verlustbehaftetes Akzeptieren, nicht benutzen) |
| `--spec-draft-prio 2`, `-prio-batch 2` | automatisch: Seitenzweige laufen auf Stream-Prioritaet -1 ("verify: side branches at stream priority -1"), kein Flag |
| `--spec-draft-ngl 999` | entfaellt (eine GPU) |

## `--spec-draft-p-min` in basalt: die kumulative Schwelle (`draft_cum.hpp`) (2025-12-26)

llama.cpp bricht die Draft-Kette ab, wenn die Wahrscheinlichkeit eines Draft-Tokens unter `--spec-draft-p-min`
faellt. basalt hat dasselbe als **kumulative** Regel (`include/basalt/core/draft_cum.hpp`):
`draft_keep(probs, j, th)` = prod_{i<=j} acc(p_i) >= th, mit einer Annahmequoten-Tabelle `draft_cum_acc`
(p<0.30 -> 0.12, p<0.50 -> 0.26, p<0.70 -> 0.43, p<0.80 -> 0.51, p<0.90 -> 0.59, p<0.95 -> 0.66, p<0.99 -> 0.79,
sonst 0.96). Basis `kDraftCumBase0 = 0.35`, skaliert mit den im RAM liegenden Expertenbytes je Slot
(`draft_cum_scale`, 1.0-1.5x); fuer diesen Pack (22,7 GiB / 10240 Paare = 2,38 MB je Slot) ist der Startwert **0,44**.
Das entspricht fuer den ersten Draft etwa `p-min 0.6` (acc(0.6) = 0.43); faellt die Schwelle adaptiv auf 0,32, wenn
die Annahme besser laeuft als die Tabelle sagt (`DraftCumAdapt`, 0,97-Decay, Rampe 0.9-1.1 Beobachtung/Erwartung).

**A/B der Basisschwelle** (Schalter `BASALT_DRAFT_CUM_BASE`, nur Host; spec 2, je 2 Laeufe, 1200 Token):

| Basis | Tokenrate 2. Haelfte | Ausgabe-Hash |
|---|---|---|
| 0,30 | 31,65 / 32,61 = 32,13 t/s | 7821e815 / 83077b39 |
| 0,44 (Default) | 31,71 / 32,13 / 31,91 / 32,59 = 32,09 t/s | identisch |
| 0,55 | 31,75 / 32,61 = 32,18 t/s | identisch |

⇒ **Kein Unterschied** (Rauschen), und die Ausgaben sind in allen Varianten bitgleich — die Schwelle bestimmt nur,
welche Drafts vorgeschlagen werden, nicht das Ergebnis. Der Schalter bleibt als A/B-Option im Code (Default = Regel).

## Muse Glimmer 1.5 30B (dense) auf gfx900 — Port, Stand 2025-12-26

Quelle: `BeaverAI/Amuse-Glummer-30B-v1h-GGUF` (TheDrummer-Finetune von `meta-models/Muse-Glimmer-1.5-30B`) als GGUF,
**keine NVIDIA-Formate**: jeder Tensor behaelt seine GGUF-Bytes (Q3_K/Q4_K/Q5_K/Q6_K, F32-Norms). Referenz fuer die
Mathematik und die GGUF-Konventionen: llama.cpp `src/models/muse-glimmer.cpp` (ROCm-Build in `~/llama.cpp`), Upstream
`jesdga95/basalt` `src/models/museglimmer/` (CUDA/FP4 — nur als Vorlage gelesen, nicht kopiert), Mathe-nah: qwen4exp-Pfade.

**Quant-Wahl:** Q3_K_M (13.68 GB, 12.73 GiB Gewichte) passt auf die 15.98 GiB der Karte (32K Kontext: 0.46 GiB KV +
~0.3 GiB Scratch); Q4_K_M (16.94 GB) wird beim Start mit der Fehlmenge abgelehnt (die Pruefung laeuft *vor* dem Platzieren).

**Pack:** `tools/convert/arch/museglimmer.py` (GGUF-Arch `muse-glimmer` -> Pack-Id `museglimmer`, keine Side-Sections).
`--gguf … --out …`, 9 Sections, 12.77 GiB, 68 s. `docs/models/museglimmer.md` beschreibt Geometrie, Kernel, Messungen.

**Kernels — nichts neu erfunden:**
- Decode-Projektionen: `native_mmvq` auf `native_quantize_q8_1` (qwen4exp-Dense-Pfad), ncols 1..8.
- Prompt-Projektionen: `prefill::mmq` (qwen4exp-Prompt-Experten-Pfad), A/B `BASALT_MG_NOMMQ=1` (8-Zeilen-`native_mmvq`
  Schleife) gibt auf dem 148-Token-Prompt bitgleiche Picks.
- q/k-Norm + RoPE + KV-Write: shared `attn_qk_prepare` (hd 128). Zwei Erweiterungen dort noetig: `rot == 0` (NoPE der
  globalen Layer) und `RopeSpec::consecutive` (llama.cpp "normal RoPE": Paare (2i, 2i+1)) — **die GGUFs sind in
  llama.cpp-Layout gespeichert, HF `rotate_half` (NeoX, Paare (i, i+64)) ist fuer diesen GGUF falsch**.
- Eigene Kernel nur fuer die Attention (`attn_decode`/`attn_prompt`: 32 Heads ueber 2 KV-Heads x 128, kausal, Ring
  `p % cap`, Decode zusaetzlich mit bis zu 8 Key-Splits je Head) und drei Glue-Ops (`rms_norm_rows_noweight`,
  `attn_gate_mul`, `logit_softcap`) — die shared `gqa_*`-Kernel koennen G=16 nicht (GMAX=8) bzw. hd nur 256 im Decode.

**Zwei vermeidbare Fehler, die Zeit gekostet haben (Lehre):**
1. *Tokenisierung*: `tools/tokenizer.py` fiel fuer `tokenizer.ggml.pre = llama4` auf das qwen35-Muster zurueck (154 statt
   148 Tokens) -> das Modell redete Unsinn. Fix: o200k-Muster + `ignore_merges` fuer `llama4`/`gpt-4o` (wie Upstream),
   C++-Seite: Upstreams `pretok_cased.{hpp,cpp}` + `unicode_flags.{hpp,cpp}` + `pretok_qwen35.cpp` geportert.
2. *RoPE-Paarung* (oben): mit NeoX waren die Top-5 dieselben, aber 0.3 Nats daneben; mit `consecutive` 0.02 Nats.

Ausserdem: `pick_h_` muss `hipHostMalloc` (Host) sein, nicht `hipMalloc` — `std::memcpy` darauf war der SIGSEGV
("SIGSEGV at 0x7f… in reading the prompt").

**Paritaet gegen llama.cpp** (ROCm `~/llama.cpp`, gleicher GGUF, `--override-kv tokenizer.ggml.add_bos_token=bool:false`,
weil llama-server sonst ein zweites BOS anhaengt; `/v1/completions` mit `logprobs`):
- 1 Token (`<|begin_of_text|>`): Top-6 innerhalb 0.01 Nats (15 -0.40, 40 -2.46, 198 -3.32, …).
- 2 Tokens: Top-5 gleiche Tokens, innerhalb 0.02 Nats.
- 148-Token-Chat-Prompt: Top-6 gleiche Tokens, Schwanz innerhalb 0.25 Nats (328 bei Logprob 0), Greedy-Text beginnt
  ` to=self<|message|>` wie llama.cpp.

**Tempo** (WX 9100, Q3_K_M, 4096 Kontext, greedy; llama.cpp = ROCm master 9835ebd03, gleicher GGUF, `-ngl 99`, ohne
Flash-Attention, `--override-kv tokenizer.ggml.add_bos_token=bool:false`): Prompt 148 Tokens 24.4 gegen 45.3-46.6 t/s;
Decode steady 300 Tokens 5.20 gegen 5.95 t/s (191 gegen 168 ms/Token, 3 Laeufe).

Phasensplit je Decode-Token (`BASALT_MG_TIMING=1`): attn_proj 21.4 ms, attn 7.7 ms, attn_out 11.8 ms, FFN 129.1 ms
(norm+gate 39.1, up 38.3, swiglu 0.7, down 48.9, post 2.1), head ~6.8 ms. Attention-Kernel (nach dem Umbau: 4 Query-Heads
je Wave64-Block, half2-Paare, 4 Keys je Schritt, Splits alle 64 Keys): `attn_decode` 2048 Zellen 150 us, 4096 Zellen
178 us; `attn_prompt` T=12 211 us — die Attention ist **nicht** mehr der Engpass (8 ms von 190). Der Engpass sind die
Q3_K/Q4_K-GEMVs in `native_mmvq`: isoliert 94-127 GB/s (Q3_K 6656->19968 606 us, Q4_K 19968->6656 597 us), die drei
FFN-GEMVs in der Reihenfolge des Motors 1906 us/Layer = 99 GB/s = 99 ms/Token gegen 129 ms gemessen -> ~30 ms/Token
stecken in den Kleinkerneln und ihren Luecken (Norm, 3 Quantizes, SwiGLU, je ~15 Launches/Layer). Naechste Hebel:
`native_mmvq` selbst (llama.cpp erreicht mit denselben Dateien 5.95 t/s = 81 GB/s ueber alles) und die Kleinkernel
zusammenlegen (Norm+SwiGLU+Quantize in einem Launch, q8_1 einmal je Eingabe statt je Projektion).

**Nicht drin (offen):** Vision-Tower, DFlash-2-Drafter, `--kv fp8|int8|nvfp4`, `gpu-mode split`, `--parallel`.
Der `muse`-Branch (Kollege) hat einen ersten Stand (Meta, Wave64-Attention) mit **interleaved** RoPE — das passt nicht
zum llama.cpp-GGUF; dort ist `consecutive` noetig.

## Muse Glimmer: der Weg ist der Port von qwen4exp (Neuausrichtung 2025-12-26)

Die eigene Session/Modell-Neuschrift (`src/models/museglimmer/{session,model,pack}.cpp`, eigenes `attn.cu`) wird
verworfen — sie hat genau die Fehler wiederholt, die in qwen4exp geloest sind (Serve-Watchdog-Heartbeat `progress_beat`
je Layer, `pick_h_` als Host-Puffer, RoPE-Paarung, o200k-Pretokenizer, Checkpoints). **Basis ist qwen4exp** (Cache,
Promptverarbeitung, Template, Slots, Checkpoints, KV-Arena, Kernel-Auswahl, Wave-Zuweisung, Ladepfad, Build); die
Modell-Fakten kommen aus llama.cpp `src/models/muse-glimmer.cpp` und Upstream `src/models/museglimmer/`.

Stand im Baum (uncommitted, kompiliert noch nicht): `src/models/museglimmer/` und
`include/basalt/models/museglimmer/` sind die qwen4exp-Baeume mit umbenanntem Namespace/Include-Pfaden
(`qwen4exp.`-Metadatenpraefix -> `muse-glimmer.`). Der letzte lauffaehige Stand (6,20 t/s Decode, Paritaet zu
llama.cpp, Tests gruen, Docs) liegt in `de1dc179` (+ `3eea965c` K-quant-Rows-Default); die verworfenen Dateien liegen
unter `/tmp/mg_keep/museglimmer_mine`.

Naechste Schritte, in dieser Reihenfolge:
1. `shape.hpp`/`geometry.hpp`: Muse-Geometrie (52 dichte Layer, 6656, 32/2 Heads x 128, Fenster 2048 auf 39 Layern,
   global NoPE auf 13, FFN 19968, Vocab 202048) statt kFlash/kMoe/kA3b (GDN/Indexer/hc).
2. `load/layer_plan.cpp` + `load/model.cpp`: Tensortabelle = Muse-Namen (`attn_q/k/v/output/gate`, `attn_q_norm/k_norm`,
   `attn_norm`, `post_attention_norm`, `ffn_norm`, `post_ffw_norm`, `ffn_gate/up/down`, `token_embd`, `output`,
   `output_norm`), kein Experten-Tier, kein `sources`/`cache_size`, Gewichte komplett ins VRAM.
3. `decode/layer.cpp`: Layer-Mathe ersetzen (Attention-only, Ring-Fenster/global, qk-norm 3.87/1.0, sigmoid-Gate,
   post-norms eps 1e-8, gewichtslose Embedding-Norm, SwiGLU, logit_scale + Softcap 20). Produkte ueber die vorhandenen
   Pfade (`gemv_quantized`/`native_mmvq`, `dense_tc` wo passend).
4. `prefill/`: Projektionen ueber `prefill::Gemm`/`mmq`; GDN/QSA/Experten/PLE-Dateien entfallen.
5. `serve/`: `qfn_*` 1:1 behalten (Template, Prompt-Cache, Heartbeat, Sampling, Logit-Bias, Konversation, Parken,
   Batching, Vision-Loan) und nur an die Dense-Session anbinden; Experten-Tier-Teile (`tiers.cpp`, `tier_profile.cpp`)
   entfernen.
6. Drafting (DFlash 2, `--spec 2` — Einstellung wie bei qwen4 MTP) und Vision-Tower modular wie qwen4
   (`"vision": "dynamic"`, kein VRAM im Normalbetrieb, leiht sich Platz von einem/wenigen Layern).

Verifiziert und unveraendert gueltig (bleiben): Converter-Arch `tools/convert/arch/museglimmer.py`,
`--verify` ueber das Pack (731 Tensoren, OK), `serve/models/museglimmer.py` (ATEM-Dialect, 13 Tests),
o200k-Pretokenizer-Port (`pretok_cased`, `tools/tokenizer.py` llama4), `attn_qk_prepare` mit `rot == 0` und
`RopeSpec::consecutive`, `BASALT_KQ_ROWS` (Default 4: 188,2 -> 166,7 ms/Token, bitgleich).

### Port-Fortschritt (Nachtrag)

Erledigt im qwen4exp-Baum unter `src/models/museglimmer/` (weiterhin uncommitted, baut noch nicht):
- Alle Dateien/Namen umgestellt: `qfn_*` -> `mgm_*`, `qwen4exp` -> `museglimmer`, Include-Pfade, `muse-glimmer.`-
  Metadatenpraefix; `museglimmer.cmake` enthaelt jetzt auch den Host-Block (`model_museglimmer`, aus CMakeLists
  uebernommen); `cmake --preset gfx900` konfiguriert (Modelle `qwen4exp;museglimmer`).
- `include/basalt/models/museglimmer/shape.hpp`: Muse-Form (52 Layer, 6656, 32/2 x 128, 39 Fenster-Layer 2048,
  13 globale NoPE-Layer, FFN 19968, Vocab 202048, eps 1e-5/1e-8, logit_scale, Softcap 20, theta 5e5).
- `include/basalt/models/museglimmer/decode/layout.hpp` + `decode/layout.cpp`: `ModelGeometry` = Muse-Felder
  (`qsa_interval` = 4 = globale Layer, `window`, `rope_theta`, `attn_scale`, `rms_eps`, `post_eps`, `logit_scale`,
  `softcap`, `n_ff`, `n_expert` 0) und `check_one`/`check_all` mit den Muse-Tensornamen (q/k/v/output/gate,
  attn_q_norm/k_norm, die vier Norms, ffn_gate/up/down).  `geometry.hpp` (Experten-Blob-Layout) geloescht.
- `src/models/museglimmer/meta.hpp` (validate/describe, `muse-glimmer.`-Schluessel) und `adapter.cpp` (Arch
  `muse-glimmer` + `museglimmer`, o200k-Pretokenizer `pretok_cased {true,false}` + ignore_merges, TokenNames,
  ATEM-ToolForm/ReplyForm, keine PLE-Side-Tables, `planned_spec` 0).

- `flags.cpp`: Router-Flags (`--route-prior`/`--route-tail-skip`, `finish_route_flags`) entfernt; `--kv` wird auf
  `fp16` geprueft (alles andere abgelehnt); der Rest der qwen4exp-Flags bleibt stehen (Experten-Flags sind auf einem
  dichten Modell wirkungslos und fallen beim Ausduennen der Load-/Serve-Pfade weg).

Offen (Reihenfolge): `options.hpp` (unbenutzte Experten-Felder ausduennen), `load/*` (layer_plan/weights/model/
sessions/sources/cache_* — Dense: keine Experten, alle Gewichte ins VRAM), `decode/layer.{hpp,cpp}` (Muse-Layer-Mathe),
`decode/session.cpp` + `kv_arena` (Ring 2048 auf 39 Layern, global 13), `prefill/*` (Projektionen via `prefill::Gemm`,
GDN/QSA/Experten/PLE raus), `serve/mgm_*` (an die Dense-Session anbinden, `tiers.cpp`/`tier_profile.cpp` raus),
`kernels/` (nur Embedding-Norm, Attention Fenster/global, Softcap; Rest shared), `museglimmer.cmake` Kernel-Liste
ausduennen, Tests.

### Korrektur (Gesetz: umbauen, nicht erfinden)

Die Loeschungen und der Neuschreib-Versuch von `decode/layer.{hpp,cpp}` waren ein Verstoss gegen die Vorgabe. Der
Baum ist auf die vollstaendige qwen4exp-Basis zurueckgesetzt: `src/models/museglimmer/` und
`include/basalt/models/museglimmer/` = qwen4exp 1:1, nur Namen umgestellt (`qfn_` -> `mgm_`, `qwen4exp` ->
`museglimmer`, `muse-glimmer.`-Praefix). Keine Datei geloescht, keine eigenen Kernel im Modellbaum (die .bak-Dateien
liegen nur unter /models/museglimmer-mine.bak).

Regel fuer alle weiteren Schritte: jede Aenderung ist eine AENDERUNG an der vorhandenen qwen4exp-Datei
(Geometrie-Konstanten, Tensornamen, Layer-Mathe, KV-Kapazitaet, Aufrufstellen); nichts wird geloescht oder neu
geschrieben. Wo ein shared Kernel die Muse-Form nicht kann (z.B. `gqa_window_attn`: GMAX 8 Query-Heads je KV-Head,
Muse hat 16), wird der vorhandene Kernel erweitert (Schleife ueber die Kopfgruppen im Block / Lead-Stride) statt ein
zweiter daneben gesetzt.

### Der Andockpunkt: was qwen4exp liefert, was Muse einsetzt

Die gesamte Ansteuerung bleibt qwen4exp und wird NICHT angefasst: `decode/session.cpp` (SessionState, Graphs,
Capture/Replay, Zero, Copy-Cells), `decode/kv_arena.cpp` (elastische KV-Pools), `decode/verify/*` (Fenster-Verify,
Batch-Runden, Commit/Rewind), `serve/mgm_*` (Slots, Prompt-Cache, Checkpoints, Konversation, Parken, Sampling),
`load/*` (Plan, `place_start`, `WeightTable`, `NativeDense`, Sessions), `prefill/gemm_hip.cu` + `projection.cpp`
(GEMM ueber hipBLAS).  Auch `gemv_quantized`/`plane_ptrs`/`project_bf16`/`s_gemv`/`native_mmvq` in `decode/layer.cpp`
bleiben.

Ausgetauscht wird nur die Layer-Mathe an genau drei Stellen in `decode/layer.cpp`:
- `block_layer(...)`        : eine Schicht = Attention-Sublayer + SwiGLU-FFN (Muse), statt hc+GDN/QSA+MoE.
- `block_layer_pre/post(...)`: fuer den Capture-Pfad; bei Muse (keine CPU-Experten, kein Doorbell) ist `pre` die
                              ganze Schicht und `post` leer.
- `embed_row`/`lm_head`     : bleiben in der Struktur; `embed_row` = `dequant_f32` + gewichtslose RMS-Norm
                              (Kernel aus dem .bak: `rms_norm_rows_noweight`), `lm_head` = `native_mmvq`-Head +
                              `logit_scale` + Softcap 20 (Kernel `logit_softcap` aus dem .bak).
Die Attention selbst: `attn_qk_prepare` (shared, `rot == 0` fuer die 13 globalen Layer, `RopeSpec::consecutive`) +
die getesteten Fenster-/Global-Kernels aus dem .bak (`attn_decode`, `attn_prompt`, `attn_gate_mul`).

Session-seitig bleiben `SessionState`/`session_init`/`session_token`/`session_capture_*` wie sie sind; geaendert wird
nur die je-Schicht-Auswahl: jedes der 52 Layer ist eine Attention-Schicht, die KV-Zellen je Layer sind
`layer_kv_cells(g, l, max_cells)` (Ring 2048 auf 39, Kontext auf 13), der `is_qsa_layer`-Zweig wird zum
`is_global_layer`-Zweig (dieselbe Menge: jeder 4. Layer) und der GDN-Zweig entfaellt, weil es keine GDN-Schicht gibt.

### Stand des Ports (qwen4exp-Basis, umgebaut in place)

Fertig umgebaut (qwen4exp-Struktur erhalten, nur Werte/Namen/Tabellen):
- `include/basalt/models/museglimmer/shape.hpp`: qwen4exp-Shape-Tabelle mit der einen Muse-Form (6656/32/2/19968/2048).
- `include/basalt/models/museglimmer/decode/layout.hpp`: `ModelGeometry` auf Muse (52 Layer, Fenster 2048, 13 globale
  Layer = `is_qsa_layer` = `is_global_layer`, ssm_*/idx_*/hc/ple = 0, `n_expert = 0` -> `dense()`, plus rms_eps/post_eps/
  rope_theta/logit_scale/softcap/rope_consecutive).  Neue Helfer: `layer_kv_cells`, `n_attn_states`,
  `attn_state_index`, `attn_states_below`, `attn_state_cells_of` (qwen4exp: ein State je QSA-Layer; Muse: je Layer).
- `src/models/museglimmer/decode/layout.cpp`: `check_one`/`check_all` mit Muse-Tensorliste (attn_q/-gate 4096, attn_k/v
  256, attn_output, ffn_gate/up/down, 4 Layer-Normen + q/k-Norm; 13 global / 39 sliding).
- `src/models/museglimmer/meta.hpp`: `geometry_from_meta` liest `muse-glimmer.*` (block_count, embedding_length,
  feed_forward_length, head_count/kv, key_length, sliding_window, sliding_window_pattern gegen `is_global_layer`,
  rope.dimension_count == head_dim, expert_count == 0; eps/theta/softcap/logit_scale als double-Keys), `validate_meta`,
  `describe_meta`, `shape_of`/`select_shape`.
- `src/models/museglimmer/decode/session.cpp`: je Layer ein `QsaState` (`attn_state_index`), Arena-Groesse und Carve
  je State mit `attn_state_cells_of` (Ring 2048 auf den 39 sliding Layern, Kontext auf den 13 globalen), Prompt-Session
  ebenso; `session_token`/`session_capture_token`/`session_capture` holen `qst = qsa_states[attn_state_index(g,l)]`.
- `src/models/museglimmer/kernels/{attn.cu,glue.cu}` + `include/.../kernels/attn.hpp` = die .bak-Muse-Kernels.

NAECHSTER SCHRITT (genau hier steht es):
1. `kernels/attn.cu` capturable machen (qwen4exp captured jeden Layer als HIP-Graph, also darf kein Kernel-Argument
   vom Token abhaengen):
   - Position aus dem Device: `attn_decode`/`attn_decode_kernel`/`attn_prompt`/`attn_prompt_kernel` bekommen
     `const int32_t* pos_dev` statt `int64_t pos0` (im Kernel `const int64_t pos0 = pos_dev[0];`; der Layer uebergibt
     `qst.pos_dev`, das `qsa_step_fill`+Upload schon pro Token setzt).
   - `splits` als Kapazitaet vom Aufrufer (`splits_for(window)` je Layer) statt host-seitig aus der Position.
   - KV-Zugriff auf qwen4exp's gepooltes Layout: `[page][kv_head][page_size][head_dim]` mit `page_table`
     (`page_size = 4`, `qsa_real_shapes()`): pro Key-Zelle `page = table[cell/page_size];
     row = (page*kv_heads + kvh)*page_size + cell%page_size; addr = pool + row*head_dim`, wobei
     `cell = p & cap_mask` (Ring) bzw. `p % cap`.  Also neue Kernel-Argumente `k_table, v_table, page_size, kv_heads`.
2. `decode/layer.cpp`: Muse-Layer als `dense_layer(...)` (T=1, capturable) und Aufruf in `block_layer_pre` /
   `block_layer_post` (Muse-Zweig: `g.hc == 0`), Reihenfolge:
   `rms_norm_rows(res, attn_norm, xn)` -> q/k/v/gate ueber `gemv_quantized` (native Pfad: `w.native_data`,
   `w.native_q8_1`, `x_f32`) -> `attn_qk_prepare(q, k, v, q_norm, k_norm, eps, rope, pos_dev, 1, 32, 2, q_out,
   k_pool, v_pool, cell0=0, st, hd=128, gated=false, cap=st.max_cells, cell0_dev=<step pos>)` mit
   `rope.rot = 128` (sliding) bzw. `0` (global, `is_global_layer`) und `rope.consecutive = true`,
   `rope.theta = g.rope_theta` -> `attn_decode` -> `attn_gate_mul` -> o-Proj -> `rms_norm_rows(tmp, post_attention_norm,
   tmp, 1, n, post_eps)` -> `add_scaled(res, tmp)` -> `rms_norm_rows(res, ffn_norm, xn)` -> gate/up ->
   `swiglu_scaled(gu, up, nullptr, nullptr, hf, 1, n_ff, n_ff)` -> down -> post-norm (post_eps) -> `add_scaled(res, tmp)`.
   `block_buffers_bytes`/`block_buffers_init`: Muse-Scratch in `BlockBuffers` ergaenzen (res, xn, q, gate, attn,
   out_proj, kcur, vcur, gu, up, hf, tmp je einzeilig); `qst.pos_dev`/`qst.step` fuer die Positionen.
   `block_layer_post` ist fuer Muse leer (keine CPU-Experten, kein Doorbell), `block_layer` ruft beides.
3. `embed_row` (dequant_f32 + `rms_norm_rows_noweight`), `lm_head` (`rms_norm_rows` mit output_norm + native
   Q6_K/Q5_K/Q8_0-Head ueber `gemv_quantized` + `logit_softcap(x, n_vocab, g.logit_scale, g.softcap)`).
4. `museglimmer.cmake`: Quellliste = nur was Muse referenziert (die .bak-`attn.cu`/`glue.cu` dazu); die
   qwen4exp-Kernel-Quellen bleiben im Baum, werden aber nicht gebaut.  Danach `model_museglimmer` bauen, Tests, Parity.

### Pflicht-Feature, vorgemerkt (User-Anweisung): Layer-Auslagerung wie die Experten-Leihe

Ein grosses Q6/Q8 (und Q3, wenn der Kontext waechst) passt nicht in die 16 GiB.  Dann muessen **Layer** ausgelagert
werden - und zwar mit demselben Apparat, der heute schon die Experten auslagert, nicht mit einem zweiten daneben:

- **Modell**: die Layer-Gewichte sind der neue "Cache" (`LayerCache` statt `ExpertCache`): `n_gpu_layers` Layer
  residieren in VRAM (Default: alle, die passen), die uebrigen liegen in Host-RAM (pageable/pinned, je Layer ein
  Block aus attn_q/k/v/output/gate, q/k-Norm, die 4 Normen, ffn_gate/up/down, fertig als GGUF-Blob wie die
  Experten-Blobs), und ein Layer, der rechnet, wird **schnell ueber RAM in den VRAM** geholt (dieselbe Mechanik wie
  `prefill/expert_*`-Streaming + `serve/loans.cpp`/`tier_profile.cpp`, inkl. Leihe von Platz: Vision-Tower und
  Nachbar-Layer geben Slots frei).
- **Steuerung wie `-ngl`**: `--n-gpu-layers N` (Default: so viele wie passen; `0` = alles Host), zusaetzlich in
  `basalt_config.json` (`"gpu_layers": N`) und per llama-swap-Request, damit es direkt aus der Config testbar ist.
- **UI/Anzeige genau wie die Experten**: Tier-Profil mit "Expert layers" (die Layer, die auf der CPU liegen), in
  `/stats` bzw. der Serve-Statusausgabe dieselbe Tabelle wie `tiers.cpp`/`tier_profile.cpp` heute fuer Experten.
- **RNG/Plan**: `load/cache_size.cpp`, `load/layer_plan.cpp`, `load/dispatch.cpp` kennen die Layer-Slots; der
  Start lehnt nicht mehr mit "shortfall" ab, sondern plant `n_gpu_layers` Layer in den VRAM und den Rest in Host-RAM
  (Warnung mit der Zahl der ausgelagerten Layer).
- **KV** bleibt, wo sie ist (VRAM, elastisch via `KvArena`), solange die Layer-Co-Residenz es zulaesst.

### Befund: was upstream `/tmp/upstream-basalt` (9be972d) fuer museglimmer hat

- `src/models/museglimmer/`: `adapter.cpp`, `meta.hpp`, `pack.cpp`, `model.cpp`, `prompt.cpp`, `session*.cpp`
  (state/decode/forward/prompt), `places.{hpp,cpp}` (Adapter-Places: Q+Gate, K+V, Stream), `placement.cpp`
  (NVFP4/STQ-Slab-Packing, Single-Card-Embedding), `split*.cpp` (Karten-/Host-Split: `split.py`-artig, `split_heads`,
  `split_blas`, `split_run`), `drafter*.cpp` + `batch_draft.cpp` (DFlash 2 + Draft-Ring), `vision/` (+ `vision.cmake`),
  `kernels/{attn.cu, attn_mma.cu, attn_prompt.cu, glue.cu}`.
- Es ist eine EIGENE Host-Rahmenstruktur (`engine_session`, `session_core`, `places`-Injektionen, `basalt_core`;
  NVFP4/STQ-Pack-Typen 45/192..227, MXFP8) — NICHT der qwen4exp-Rahmen unseres Branches (`decode/`, `load/`,
  `prefill/`, `serve/`, `cli/`, `plan/`).  Der Branch-Standard bleibt qwen4exp, wie befohlen.
- Deshalb: upstream-museglimmer ist die **Modell-Gehirn-Referenz** (Geometrie, Attention/RoPE/Fenster/Glue-Mathe,
  Places, Drafter-, Vision- und Split-Verdrahtung) — mein Port in den qwen4exp-Rahmen bleibt richtig; die Werte und
  die Mathe lassen sich 1:1 gegen upstream gegenpruefen (`kernels/attn.cu/glue.cu` haben dort dieselben Aufgaben).
- **Upstream hat KEIN `-ngl`/Layer-Auslagerung** und keine UI-Anzeige "expert layers" ausserhalb des qwen4exp-Tier-
  Profils (`glm5next/model.cpp` loggt "N expert layers in the tier"; `core/expert_tier.*`).  Die gewuenschte
  Layer-Auslagerung (`--n-gpu-layers`, Anzeige wie die Experten-Schichten, Leihe an Vision/Nachbar-Layer) ist also
  NEU und baut auf unserer vorhandenen Experten-Leihe auf (`core/expert_tier.*`, `serve/loans.cpp`,
  `serve/tier_profile.cpp`, `load/cache_size.cpp`, `load/layer_plan.cpp`) - genau wie im Abschnitt darueber notiert.
  Upstreams `places.cpp` (Q/Gate, K/V, Stream) zeigt, welche Tensor-Gruppen eine Layer-Einheit sind: die Offload-
  Einheit eines Layers ist genau diese Gruppe (attn_q/gate, attn_k/v, attn_output, q/k_norm, die 4 Normen,
  ffn_gate/up/down).

### Pflicht: Placement portieren (Kernfunktionalitaet identisch, HIP statt CUDA)

Upstreams Placement ist der Bauplan, der in unseren qwen4exp-Rahmen portiert wird (CUDA/NVFP4 -> HIP/GGUF-Bloecke):

| upstream (`src/models/museglimmer/`) | was es tut | unser Ziel im Branch |
|---|---|---|
| `places.hpp` (`enum At {Q,Gate,K,V,O,MlpGate,MlpUp,Down,Stream}`, `place_of(layer, at)`, `embed_place(g)`, `adapter_places(g)`) | die Plaetze, die ein Adapter aendern darf; Q+Gate, K+V sind Zeilen der gestapelten Projektion, Stream ist das Residual nach dem Layer | Places-API unseres `adapter.hpp` mit denselben Orten fuellen (unser Rahmen hat die Adapter-Schnittstelle schon; Muse liefert die Orte) |
| `placement.cpp`: `make_layer_slab` / `is_layer_proj_weight` / `layer_proj_slab_bytes` / `mlp_formats_mixed` / `packed_layer_weight_bytes` / `packed_card_weight_bytes` | **Layer = eine Einheit** (ein Slab je Layer), Karten-Gewichtsbytes inkl. Drafter und RoPE-Tabellen | `LayerSlab` ueber den GGUF-Blob-Bytes eines Layers (`attn_q/gate`, `attn_k/v`, `attn_output`, `q/k_norm`, 4 Normen, `ffn_gate/up/down`) - dieselbe Einheit, die `--n-gpu-layers` verschiebt und die die Tier-/Loan-Mechanik ein-/auslagert |
| `conv_host_bytes` / `conv_bytes` / `global_layers` / `ring_cells` | KV-Bedarf: Ring (`ring_cells`) auf den sliding Layern, Kontext auf den globalen (`global_layers`: 13) | dieselbe Rechnung gegen `layer_kv_cells`, `KvArena`-Floor und `session_bytes` (haben wir: `load/cache_size.cpp`) |
| `SingleCardPlacement`, `decide_single_card_placement`, `plan_single_card_placement`, `try_map_embedding`, `embedding_spill_fits` | VRAM-Bilanz (Gewichte + Workspace + Reserve + KV) und wenn es klemmt: **Embedding-Tabelle in Host-RAM** (gemappt/pinned), sonst nichts | in `load/cache_size.cpp`/`layer_plan.cpp`: dieselbe Bilanz; bei Knappheit zuerst Embedding auf Host (gemappt), dann **Layer-Offload** (`--n-gpu-layers`), statt wie heute mit "shortfall" abzulehnen |
| `staging_fits`, `prompt_aliases_two`, `core::KvFloorPlan` | Prompt-Staging teilt/aliast Speicher mit dem KV-Floor, wenn es passt | unsere `prefill/staging.hpp` + `KvArena`-Floor (vorhanden) um dieselbe Aliasing-Entscheidung ergaenzen |
| `split*.cpp` (Karten-Split), `placement.cpp` NVFP4/STQ-Slabs, `cuda_malloc_bytes` | NVIDIA-spezifisch (Multi-GPU-Split, FP4-Pack) | **nicht** portieren; HIP-Aequivalent ist unsere `KvArena`/`vmm`-Granularitaet (`core/vmm.hpp`) fuer Vram-Reserve und -Freigabe |

`cuda_malloc_bytes(...)` -> die Granularitaets-Rundung unseres `core/vmm.hpp`; NVFP4/STQ-Slab-Bytes -> die
GGUF-Block-Bytes des Tensors (die der Pack schon traegt).  Ergebnis muss dieselbe Funktion haben: Layer-Einheiten,
Embedding-Spill, KV-Ring/Kontext-Bilanz, Staging-Aliasing, und darauf aufbauend `--n-gpu-layers` mit Anzeige wie die
Experten-Schichten.

### FESTGELEGTER UMFANG: Text + Vision von Anfang an (User-Anweisung)

Kein Text-only-Meilenstein.  Muse Glimmer 1.5 wird **vollstaendig** integriert: Text, Vision, KV-Cache und
Speicherverwaltung als ein zusammenhaengender Modellpfad.

**Modell-Datei:** `mradermacher/Muse-Glimmer-1.5-30B-GGUF` (BF16) als Quelle; mmproj liegt als
`/models/museglimmer/Muse-Glimmer-1.5-30B.mmproj-f16.gguf` (`clip.vision.projector_type = muse-glimmer-1.5`,
`image_size 896`, `patch_size 14`).  Pack-Arch = `museglimmer` (wie upstream basalt), GGUF-Arch = `muse-glimmer`.
Pack neu gebaut mit `--mmproj` -> `vision/mmproj` + `vision/text_vocab` (wie qwen4exp), `tools/convert/arch/museglimmer.py`:
`projector_type = "muse-glimmer-1.5"`, `vision_projector_types = True`.

**Speicherverwaltung = qwen4exp-Mechanik, nicht eine Vision-Sonderloesung:**
- Dynamisches GPU-Budget: ein GPU-Layer (Slot) wird fuer die Vision-Verarbeitung freigehalten.
- Vision-Onload: Gewichte/Daten bei Bedarf auf die GPU (Leihe aus dem Dense-Layer-Cache, Borrowing wie
  `qwen4exp/serve/vision.cpp` + `hy4flash/session.cpp` Shrinking/partielles/vollstaendiges Lending + Reclaim).
- Encoder + Bildvorverarbeitung komplett auf der GPU.
- Danach Vision-Speicher freigeben, Dense-Layer zurueckholen, Cache restaurieren, Text-Prefill, Decode.
- Expert-Tier-Prinzip auf austauschbare **Dense-Layer** erweitern (Muse hat keine gerouteten Experten):
  Dense Layer Cache mit `--n-gpu-layers`, Transfer/Sync nach dem Muster `core/expert_tier.*`,
  `serve/loans.cpp`, `serve/tier_profile.cpp`, `load/cache_size.cpp`, `load/layer_plan.cpp`.
- Freizugebende Menge aus dem tatsaechlichen Vision-Arena-Bedarf (inkl. dynamischer Bildaufloesung) berechnen, keine
  feste Reserve.
- KV: Session-/Cache-Verwaltung nach qwen4exp-Prinzip, F16 (Ring 2048 auf 39 Layern, Kontext auf 13).

**Muse braucht einen eigenen Vision-Kernel** (HipEncoder ist nicht wiederverwendbar):
50 ViT-Layer, 2D-RoPE, Sparse Window Attention mit periodischen Global-Attention-Layern, interpolierte Position
Embeddings, Pixel-Shuffle Faktor 2, dreistufige Projektion auf 6656, temporale Patch-Verarbeitung fuer Video.
Referenz: `~/llama.cpp/tools/mtmd/models/muse-glimmer.cpp` + `mtmd-image.cpp` (muse_glimmer grid/preprocess) +
`mtmd-graph.cpp` (`mtmd_graph_muse_glimmer`); upstream basalt `src/models/museglimmer/vision/` +
`tools/convert/checkpoint_museglimmer_vision.py` (Tensor-Namen `v.*`, Meta `<arch>.vision.*`).
