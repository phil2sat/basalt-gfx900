# Decode timing, gfx900, 2025-12-23 (--exp decode_timing=1)

`450`-token request ("harbour at dawn"), spec 2, llama-swap, engine line:

```
basalt decode timing: 224 windows, avg T 1.69, 1.46 tokens/window, 51.02 ms/window
  = verify 46.68 (GPU-reach wait 38.28 + per-layer host 5.39 [plan 0.04 actq 0.03 jobs 0.02 CPU 5.25]
    + stage 0.04) + commit/emit 0.00 + draft 3.61
  per layer-window: CPU experts 0.85 (0.97 entries), VRAM hits 12.53, PCIe 0.00
```

* **GPU-reach wait 38.28 ms per window** for avg T = 1.69 tokens is the whole story: the GPU work per
  window, not host issue (5.4 ms), not drafting (3.6 ms), not PCIe (0.00).
* Two points (T=1 without drafts ~28 ms/token per the user's measurement, T=1.69 -> 38.28 ms):
  fixed part ~13 ms (reading the weights) + **~15 ms per token of MoE work**.
* 15 ms for ~6 GFLOP (3 Mrd. aktive Parameter) = **~400 GFLOP/s** of a card with 12 TFLOP/s fp32 /
  24 TFLOP/s fp16 peak and 4.4 T instr/s. The decode MoE kernel (Q8_0 x q8_1, DP4A emulated on gfx900
  with 4 v_mul_i32_i24 + 2 v_add3_u32 per 4 bytes) is an order of magnitude off.
* Consequence: drafting pays 22.6 ms/token at dl 2.03 vs 28 ms/token at T=1 - only 12 % gain, so spec 2
  gives 32.8 t/s and spec 4 (worse acceptance, 59 %) 29.8 t/s.
* Fix target: the per-token 15 ms in the decode MoE kernel; the fixed 13 ms is the weight read
  (3 GB at ~230 GB/s, near the VRAM bound).
