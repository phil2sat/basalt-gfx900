# Prefill phasen-profil, gfx900 (WX 9100), 2025-12-23

Messung: `BASALT_PREFILL_PROF=1 bin/basalt serve --config /models/qwen4/basalt_config.json`,
ein Request mit 2758 Prompt-Tokens (max_tokens=1), 1 Chunk zu 2048 + 1 Rest.
Wand: 13.1 s fuer 2758 Tokens = **211 t/s**.  Der Prof-Report steht im engine.log
(`~/.cache/basalt/<hash>/engine.log`), nicht auf stdout.

| Phase | Summe | Anteil | Aufrufe | ms/Aufruf |
|---|---|---|---|---|
| moe | 6342.5 ms | 48.4 % | 80 | 79.28 |
| gdn | 2969.5 ms | 22.7 % | 60 | 49.49 |
| qsa (attention) | 1371.8 ms | 10.5 % | 20 | 68.59 |
| hc_attn_prep | 710.9 ms | 5.4 % | 80 | 8.89 |
| hc_ffn_prep | 588.7 ms | 4.5 % | 80 | 7.36 |
| hc_ffn_write | 131.6 ms | 1.0 % | 79 | 1.67 |
| hc_attn_write | 61.0 ms | 0.5 % | 80 | 0.76 |
| Summe | 12178 ms | 93 % | | |

## Effizienz der Phasen (2758 Tokens, ~3 Mrd. aktive Params => ~6 GFLOP/Token = 16.5 TFLOP)

* moe: 16.5 TFLOP / 6.34 s = **2.6 TFLOP/s**.  Passt exakt zur isolierten Messung des
  hipBLAS-FP16-Pfads (2.0-2.5 TFLOP/s bei 300-600 Zeilen, `prefill_mmq_kq_test --bench`).
  Peak der Karte: fp32 ~12 TFLOP/s, fp16 (v_dot2_f32_f16 / v_pk_fma_f16) ~24 TFLOP/s.
  => der MoE-GEMM laeuft bei ~10 % des Moeglichen; der Dequant-nach-fp16-Pfad
  (4.5 GB Schreib-/Leseverkehr pro Batch) ist der Bremsklotz.
* qsa: 20 Aufrufe.  2*T^2/2*d*n_heads pro Layer, mit T=2048, d=128, ~10 Layer
  => ~86 GFLOP in 1.37 s = **63 GFLOP/s** -> Faktor 30-100 unter Moeglichkeit.
* gdn: 60 Aufrufe, 49.5 ms je Aufruf.  Linear attention (chunked delta rule);
  hier ist nicht die FLOP-Zahl das Problem, sondern Kernel-Effizienz unter wave64.

## Konsequenz

Reihenfolge nach absolut gesparter Zeit:
1. moe (6.34 s): Gewichte quantisiert lassen, im Kernel entpacken, `v_dot2_f32_f16`
   (Pfad B, rows >= ~110) bzw. int8-MMQ (Pfad A, rows < ~110, 1.4x bei 64 Zeilen).
2. gdn (2.97 s)
3. qsa (1.37 s)
4. hc_prep/write (1.5 s zusammen)

Ziel-Rechnung: moe auf 8 TFLOP/s (3.5x) = 1.8 s, gdn 1 s, qsa 0.15 s, Rest 0.7 s
=> ~3.7 s fuer 2758 Tokens = **~750 t/s** (llama.cpp: 330 t/s).
