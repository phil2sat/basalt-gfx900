# Handover: Branch `triton` (ex `mistral5`) — Qwen4Exp auf gfx900, Stand 2025-12-23

Alles hier ist auf der WX 9100 (Vega 10, 64 CU, wave64, 16 GiB) mit dem Q8_0-Pack
`/models/qwen4/Qwen4-35B-A3B-Unbound-Q8_0-LoRA.basalt` gemessen (40 Layer, 256 Experten,
`n_embd 2048`, `n_ff 512`, `k 8`, bfs16-KV, `spec 2`, `prefill 2048`).

## 1. Wo wir stehen (Zahlen)

| Größe | Wert | Referenz |
|---|---|---|
| Prefill, 16 556 Tokens ungecacht | **250 t/s** | llama.cpp 330 |
| Prefill, 3 400 Tokens ungecacht | **205 t/s** | |
| Prefill, 2 758 Tokens ungecacht | **211–223 t/s** (MMQ aus) | |
| Decode mit MTP (spec 2) | **30.4 / 31.7 / 32.9 t/s**, 45.5–47.1 ms/Fenster (dl 1.5–1.6) | main 39.3 |
| Decode ohne MTP (spec 0) | **27.9 / 28.8 / 28.8 t/s**, 34.7–35.8 ms/Token | main 36 |
| Expert-Cache-Treffer | 94–98 % (3489 Slots mit 8-Bit-HC, 3399 mit bf16-HC) | |
| VRAM | 10.9 GiB Experten + 1.0 KV + 4.5 sonst von 16.0 | |

MTP bringt auf dieser Karte nur +10 % (28.5 → 31.7 t/s): ein Fenster mit 1.55 Tokens kostet 46 ms = 30 ms/Token,
ohne MTP 34.7 ms/Token — ein zusätzliches Token kostet im Verify-Pfad fast seine vollen 30 ms, weil MoE- und
Dense-GEMVs mit T linear mitwachsen.

## 2. Korrektheit (die „Garbage-Tokens"-Ursachen, in der Reihenfolge gefunden)

Wellen64-Fehler im Decode-Pfad, alle bitgenau gegen die Referenz geprüft:

| Commit | Fehler |
|---|---|
| `4041a946` | `native_router.cu`: Tabellen mit wave32-`REG` (16/8), `route_row` liest `logits[lane + i*64]` → `REG = experts/64` |
| `d190fd89` | `dec_moe_kernels.cuh`: Shared-Expert-Gate summierte jede Welle doppelt → Partials `(tid & 63) == 0`, `s_gp[kDmThreads/64]` |
| `404d2f10` | `dec_moe_prelude.cuh`: `DM_GU_ROWS = 8` (Sub-Wellen des Decode-MoE), nicht 4 (wave64-Familie) |
| `382622c5` | `verify_kernels.cu`: `gdn_ab_multi` Grid `2*h_v` statt halb (sonst halbe Beta-Matrix ungeschrieben → non-finite) |
| `4f339ab0` | `verify_kernels.cu`: `gdn_ab_multi_unrolled` `NJ` 10 → 5 (`kVerifyWave*NJ = n/8`) |
| `7107ee31` | `native_mmvq.cu`: Q6_K staged rows in 32-Lane-Sub-Wellen (war 0 non-finite danach 8187) |
| `d2e78cbe` | `dp4a.hpp`: die GCN5-Asm-Sequenz aus main zurück (4× `v_mul_i32_i24` + 2× `v_add3_u32`) |

Testfixturen mitgezogen: bf16-KV-Referenzen (`kv16_from_f32`), `hipGraphInstantiateWithFlags`,
`elementwise_parity` in-place, `dec_gdn_parity` (y von h getrennt, NVIDIA-Modi übersprungen).
Parität grün: gr, gdn, rope, elementwise, sampler, shared_expert, route_window, router_top10, bf16_gemv,
s_gemv, dec_commit, s2_expert_grouped, quantize_act, prefill_layout, prefill_route_count, q80_vhead,
q80_proxy, dec_gdn, dec_moe (alle außer dem bekannten `fused VRAM`-Fall), hc8.

## 3. Serve-Fixes (Anzeige/Zählung/Reasoning)

| Commit | Sache |
|---|---|
| `fe68ce48` | Server-eigene Tokens (geschlossenes Thinking `<think>`, forcierte Öffnung) zählten als `generated` → `tg=300` bei 297 erzeugten; jetzt eigenes `written` |
| `a3f4e2d2` | DONE-Zeile markiert, wenn ein Request mehrere Durchläufe hatte („N passes, all of them in the rate") |
| `76f7aa4f` | `--answer-room` Default `auto` setzte ohne Zutun ein Thinking-Budget (bei `max_tokens 300` → 150) → Default 0 (unbegrenzt) |
| `44ef8600`, `7c03e900` | Warnung nennt den richtigen Deckel (Kontextraum vs. `max_tokens`) und die Zahl |
| `cac2a06e` | Ein Turn, den das Modell im Thinking beendet (`<|im_end|>` ohne `</think>`), ist die Antwort — kein künstliches `</think>`, kein Zweitlauf |
| `1bf86f25` | Ein Prefill („start reply with") ersetzt die Thinking-Öffnung des Generation-Prompts (llama.cpp `continue_final_message`) — der Bug, der `<THINK> Denk Prozess: 1.` doppelt und die Antwort verdoppelte |
| `31c5895d` | `native_grouped_parity`: `--bench-h` formt jetzt die Bench-Geometrie, `--bench-only` |
| `35337aa4` | Prefill-Default auf den FP16-Pfad (hipBLAS), MMQ nur mit `--exp mmq=1` |

## 4. Prefill: Phasenprofil und was gewählt wurde

`BASALT_PREFILL_PROF=1`, 2 758 Tokens (`docs/prefill_profile_gfx900.md`):

| Phase | ms | Anteil |
|---|---|---|
| moe (FP16-Pfad) | 5 746 | 48 % |
| gdn | 2 600–2 970 | 23 % |
| qsa | 1 372 | 11 % |
| hc prep/write | 1 450 | 12 % |

- **MMQ gegen FP16-Pfad** (`prefill_mmq_kq_test --bench`): MMQ 1.3–1.8 TFLOP/s, FP16 (hipBLAS) 2.0–2.5 TFLOP/s;
  ab ~150 Zeilen/Experte ist FP16 schneller, im ganzen Fenster moe 6342 → 5746 ms (211 → 223 t/s). Auf gfx900
  fehlt `v_dot4_i32_i8`, `ggml_mmq_dp4a` emuliert mit 6 Instruktionen je 4 MACs.
- **MMQ-Genauigkeit ist kein Bug**: Slope MMQ gegen f32-Referenz 0.999979, rms 1.08e-2 = q8_1-Aktivierungs-
  quantisierung (FP16-Pfad 5.06e-4). `BASALT_MMQ_SLOPE=1` im Test.
- `Gemm::init(stream, 0, …)` funktioniert auf HIP nicht (kein Konvertierungspuffer) → Test nimmt `1<<23`.

## 5. Decode: wo die Zeit der Fenster liegt

`--exp decode_timing=1` / `--exp profile=1` / `--exp host_ev=1` (jetzt als exp-Flags gemappt):

```
49.8 ms/Fenster bei 211 Fenstern (T avg 1.7):
  GDN-Layer 35.7: VRAM hits 7.05, hc-read1+router 5.34, shared+quant 4.40, waitCPU 5.04,
                  gemv 2.33, head 2.13, hc0 down 2.01, out-proj 1.76, hc0 up 1.21, z 1.14, rec 0.94 …
  QSA-Layer 14.1: q+q-idx 1.68, VRAM hits 2.43, hc-read1+router 1.79, waitCPU 1.74, shared+quant 1.37 …
  Draft: idle verify->draft 1.63, draft GPU 3.42, idle draft->verify 3.78
GPU idle zwischen Kernels 0.047 ms/Fenster → Dispatch-Fusion ist *nicht* der Hebel.
```
- CPU-Tier kostet 5–10 ms/Fenster Host-Zeit plus `waitCPU` 5–7 ms (bei 1.0–1.7 CPU-Experten je Layer-Fenster);
  Trefferquote 92 % → 10.3 ms Host, 96.8 % → 5.4 ms.
- `--spec 4` ist langsamer (29.8 gegen 32.8 t/s, Annahme 59 % statt 77 %), `pool-workers 1` langsamer,
  `pool-workers 4` gleich wie 3.
- `d->tags = true` (Tag-Pfad, `dm_combine4_kernel` mit WAITC) hängt reproduzierbar: Ring 14 publiziert,
  Host-Flag 14, CPU-Pool 3/3 Jobs fertig, GPU spinnt → `d->tags = false` wie in main.
  `dm_combine4_kernel` ist portiert (`1c42ee0b`), `dec_moe_parity --kq` alle Combine-Fälle bitgenau.
- Router: `router_top10` 52.8 µs je Fenster (unabhängig von n) gegen `native_router` 10.1 µs je Token;
  ids gleich, weights 10/32 ULP verschieden. `moe_route_window` nimmt jetzt den gebündelten Projektor +
  `native_router` je Token (68.4 → 34.8 µs je Layer bei n=2) — und dieselbe Selektion für alle Fensterbreiten.

## 6. Mikrobenches und was sie entschieden haben

Werkzeuge, alle ohne Modell-Load, Sekunden pro Lauf:

| Werkzeug | Befund |
|---|---|
| `tools/mmvq_bench.cpp` (Q8_0 dense mmvq, 8 rotierte Matrizen) | **512-Block-Klippe**: 2048 Reihen/4 Zeilen je Block = 512 Blöcke = 8/CU → 53.9 µs gegen 18.1 µs bei einer Zeile je Block; „eine Zeile je Block ab 1024 Reihen" + Cliff-Band-Ausweichen bei 2–3 Spalten (`c036e4d7`, `98bc3a42`): 2048: 53.9 → 16.4 µs (1 Spalte), 54.3 → 20.7 (2 Spalten); head 151936: 1912 → 1487 µs |
| `tools/bf16_gemv_bench.cpp` | `bf16_gemv` lud 2 Byte je Lane: 2048×2048 132.5 → 55.9 µs (150 GB/s), 8192: 254 → 126 µs (267 GB/s) mit uint4-Ladungen, 4 Akkumulatoren; `bf16_gemv_fp32_mmvf_cols` 2048×2048 34.2 µs (246 GB/s) war schon gut |
| `tools/router_bench.cpp` | siehe oben (Router) |
| `native_grouped_parity --bench-only --bench-gu 8 --bench-down 8 --bench-ff 512 --bench-h 2048` | Experten-Dots für ein ganzes Fenster (48 Aufrufe, 28 Gruppen, 40 Einträge): 873–889 µs = **0.87 ms**, nicht 9.5 ms — der Stage-Stempel misst Wartezeit, nicht die Dots |
| `hc8_parity --bench` (kalt, 64-MiB-Flush) | 8-Bit-HC-Read gegen bf16-Read, siehe §7 |
| `tools/triton_hc8.py` / `tools/triton_hc8_tune.py` | Triton 3.9+rocm10.2 kompiliert für gfx900; HSACO 9 KB; ABI: `constexpr` fallen weg, **zwei** Scratch-Pointer hängen an (5 Args crashen, 5+2 stimmen); Graph-Capture funktioniert. Kalt: down 68.5 µs (warps 4, SPLIT 1, BLOCK 1024), up 57.2 µs (warps 1) — **langsamer** als unsere HIP-Kernel (42 / 45) |

Verworfene Ideen (mit Zahlen): Split-K down mit Atomics (56–66 µs gegen 42–50), `xn`-Prepass
(`src*w_norm` einmal je Token: 95.3/166/393 gegen 96.2/163/400 = neutral), DP4A-HC8-Reader
(327 → 174 µs gegen 123 float), HC8-T-Only-Triton (bricht bitweise Token-Unabhängigkeit),
`--spec 4`, `pool-workers 1`, `pool-workers 4`.

## 7. HC8 (8-Bit-Hyper-Connection-Kopien)

- Der Port hatte `hc_fused.cu` gelöscht und alle hc8-Funktionen als Attrappen hinterlassen; die Reads
  stroemten bf16 (4 Ströme × 2048 × 2048 × 2 B = 33 MB je Layer). Registry + Quantisierer sind jetzt da
  (`2fdaadd6`, `6ab29feb`, `hc8_hip.cu`), `hc8_parity` ok, 162 Matrizen = 347 MiB Kopien, +90 Expert-Slots.
- Read-Zeiten kalt (µs, T=1/3/8): Start 123/204/400 → jetzt **101/165/365** (bf16-Referenz 122/155/340).
  Schritte: T-Templating + `__launch_bounds__` (das fehlende Bound kostete allein 123 → 285),
  `lo` nicht mehr in Shared, `lo` einmal je Chunk für alle Ströme, Geometrie drows 2 / dth 64 / uth 128 (T≤2) bzw. 512.
- **Im Motor ist beides gleich**: `BASALT_HC8=0` (bf16) 30.4/31.7/32.9 t/s gegen hc8 30.8/32.2/31.0 t/s.
  Default ist hc8 an; `BASALT_HC8=0` schaltet auf bf16 zurück (A/B, `43c0d417`).
- `BASALT_HC8_DP4A=1` (Aktivierungen einmal je Aufruf quantisiert, Zeiger gehoist, Chunks außen) ist
  bitgenau, aber langsamer (174 gegen 123 µs) — aus.

## 8. Werkzeuge und Knöpfe

```
--exp decode_timing=1  profile=1  wait_stats=1  host_ev=1  spec_log=1  mmq=1   (Engine-Exp-Flags)
BASALT_PREFILL_PROF=1                                   Phasenprofil des Prefills
BASALT_HC8=0 | BASALT_HC8_TRITON=1 | BASALT_HC8_DP4A=1 | BASALT_HC8_XN=1 | BASALT_HC8_SPLIT=N
BASALT_HC8_DROWS / DTHREADS / UTHREADS | BASALT_HC8_TIMING=1 (norm/down/up)
tools/: mmvq_bench.cpp, bf16_gemv_bench.cpp, router_bench.cpp, triton_hc8.py, triton_hc8_tune.py
Tests mit Bench: hc8_parity --bench, native_grouped_parity --bench-only --bench-h 2048 --bench-ff 512,
                 prefill_mmq_kq_test --bench, mmvq_multi_parity, dec_moe_parity --kq
```

## 9. Fallstricke (teuer gelernt)

- **Vor jedem Bauen/Testen das Modell über llama-swap entladen** (`POST /api/models/unload/qwen4`), sonst OOM
  bzw. zwei Instanzen auf einer Karte.
- llama-swap startet `cmd:` **ohne Shell** — `VAR=1 prog` scheitert („failed to start command"); Umgebungs-
  variablen über ein systemd-Drop-in (`/etc/systemd/system/llama-swap.service.d/*.conf`).
- Ein Python-Bench ohne L2-Flush lügt (Triton-`up` 34 µs warm gegen 57 µs kalt).
- `__launch_bounds__` nicht verlieren: ohne Bound 123 → 285 µs bei identischer Geometrie.
- `hc8_knob` cached je Name — Defaults, die von TT abhängen, dürfen nicht durch den Cache laufen.
- Doppelte `qact`-Reihenfolge: `qact_up` muß **nach** dem down-Kernel laufen (sonst `mixed` 20 % daneben).
- `hc_parity --bench`-Zahlen sind µs je *Fenster* (48 Aufrufe), nicht je Aufruf.

## 10. Offen / nächste Schritte

1. **Ein-Token-Decode** (28.8 t/s gegen main 36): 34.7 ms/Token = ~28 ms Verify + 5.4 ms Host. Die 7 ms Lücke
   verteilen sich auf shared+quant 5.8, hc0 5.0, dense GEMVs ~8.5, Router+hc-read ~3, VRAM-Experten 9.5.
2. **MTP wieder lohnend machen**: zusätzliches Token kostet im Verify fast volle 30 ms, weil T linear mitrechnet.
3. **GDN-Prefill** (2.6 s von 12 s) und **qsa** (1.4 s, ~63 GFLOP/s) — beide weit unter dem, was die Karte kann.
4. `hc8` als Default behalten oder bf16? Im Motor gleich; hc8 spart 350 MiB VRAM (+90 Slots), bf16 ist einfacher.
5. Bekannt offene Testfälle: `dec_moe_parity --kq` „fused VRAM / VRAM kind 2/3" (DIFFERS), `mmvq_multi_parity`
   Q6_K-short (6 Fälle), `qsa_parity` zwei fp16-Toleranzzeilen, `dec_gdn_parity parity_seg/wide` (NVIDIA-only).
