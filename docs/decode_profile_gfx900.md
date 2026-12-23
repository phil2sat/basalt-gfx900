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

## GPU stage profile (--exp profile=1), 300-token request, spec 2

```
total 49.76 ms/window over 211 windows
GDN layers  35.70: q8+qkv/q-idx gemv 2.33 conv 0.32 ab 0.53 z 1.14 rec 0.94 out-proj 1.76
                   hc-read1+router 5.34 shared+quant 4.40 waitA 0.11 VRAM hits 7.05 waitB 0.14
                   PCIe grp 0.10 waitCPU 5.04 copy+combine 0.47 head 2.13 hc0 norm 0.58
                   hc0 down 2.01 hc0 up 1.21
QSA layers  14.06: q8+kv-idx 0.21 k/v+norm-rope 0.91 kv+idx append 0.27 q+q-idx 1.68
                   scores+topk 0.45 kv-resolve 0.04 attention 1.00 gate 0.08 out-proj 0.59
                   hc-read1+router 1.79 shared+quant 1.37 VRAM hits 2.43 waitCPU 1.74
                   hc0 norm 0.14 hc0 down 0.64 hc0 up 0.42
gap/draft    : idle verify->draft 1.63 draft GPU 3.42 idle draft->verify 3.78
```

Ranked (ms/window):

| stage | GDN+QSA | share |
|---|---|---|
| VRAM hits (the real expert GEMMs) | 9.48 | 19 % |
| hc-read1 + router | 7.13 | 14 % |
| waitCPU (CPU-pool experts stall the GPU) | 6.78 | 14 % |
| shared expert + quantisation | 5.77 | 12 % |
| hc0 down/up/norm | 5.00 | 10 % |
| head, out-proj, q+q-idx, gemv, z, rec | ~10.0 | 20 % |
| draft (idle + GPU) | 8.83 | of the 53.8 ms window |

Measured levers:
* `--spec 4`: 29.8 t/s vs 32.8 t/s at spec 2 (acceptance 59 % vs 77 %) - worse.
* `pool-workers: 1`: host CPU experts 7.99 ms and waitCPU 7.28 ms (vs 5.42 / 5.04 auto) -> 26.7 t/s - worse.
* The router costs 175 us per layer (5.34 + 1.79 ms over 40 layers) and the shared expert + activation
  quantisation 5.77 ms - both far above their FLOP count; the same for the "many small dispatches" the
  llama.cpp-Vulkan gfx900 analysis names (15-20 ms per token of small operations).

## Decode events (--exp host_ev=1,decode_timing=1), 150-token request, hit 92 %

```
100 windows, avg T 1.72, 1.50 tokens/window, 59.62 ms/window
  verify 47.85 (GPU-reach wait 34.36 + per-layer host 10.48 [plan 0.05 actq 0.05 jobs 0.02 CPU 10.28]
               + stage 0.05) + draft 11.12
per layer-window: CPU experts 1.52 (1.71 entries), VRAM hits 12.05, PCIe 0.00
GPU idle between kernels 0.047 ms/window (p99 0.130) - no launch gaps
```

Two runs side by side, same model, same config:

| hit | CPU experts (entries/layer-window) | host CPU ms/window | GPU-reach wait | ms/window | t/s |
|---|---|---|---|---|---|
| 92 % | 1.71 | 10.28 | 34.36 | 59.62 | 25.2 |
| 96.8 % | 1.02 | 5.42 | 40.14 | 53.82 | 28.2 |

The CPU tier's share of the decode experts is what costs: each entry runs on the host thread inside the
window (CPU ms) and the GPU waits for it. Launch gaps are negligible (0.047 ms), so fusing dispatches is
not the lever on this engine - the CPU experts and the verify GPU work are.
