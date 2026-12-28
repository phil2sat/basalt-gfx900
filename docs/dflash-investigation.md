# DFlash Investigation Checkpoint

Date: 2026-12-28  
Branch: `museglimmer`  
Base commit: `a8fdebd98712cf8738e5ff3531a244b56728013c`

## Reproduced runtime result

The user built `a8fdebd98712cf8738e5ff3531a244b56728013c` successfully (0 errors, 0 warnings) and tested the same request-level sampling setup:

```text
GEN 24 temperature=0.7 <148 ids>
--spec-draft-n-max 2 --spec-draft-sampling probabilistic --spec-draft-p-min 0 --draft-log
```

Reported result: 23 verify windows, 44 draft/verify diagnostic rows, 2 accepted proposals, 6858 ms for 24 output tokens (about 3.4 tok/s), unchanged text output.

Reported diagnostic summary:

- Assistant `head_top_p`: mean (4.94e-5), median (4.66e-5), max (8.77e-5).
- Target `target_top_p`: mean 0.625, median 0.689, min 0.031, max 1.0.
- Target probability of the drafted token: median (1.26e-8).
- Drafted token equals target argmax: 1 of 44 rows.

This establishes a large distribution mismatch between the measured assistant head and the exact target verifier logits. It does not by itself identify which assistant tensor or forward stage is responsible.

## Reference implementation findings

Checked against the current upstream Transformers and llama.cpp source:

- The Transformers Muse Glimmer Assistant model applies its own final `self.norm(hidden_states)` before returning `last_hidden_state`.
- `DFlashTokenCandidateGenerator` passes that returned hidden state directly through the target model's output embedding/LM-head projection. It does not substitute the target model's final RMSNorm.
- The Transformers candidate generator requests target context states at hidden-state indices `target_layer_ids + 1`.
- The llama.cpp DFlash decoder likewise applies the assistant GGUF's `output_norm` to its decoder hidden state, then uses the shared target LM head.
- The assistant GGUF converter adds one to the configured target layer IDs when writing `dflash.target_layers`; its comment describes these as target layer-input states.

Therefore, replacing the assistant `output_norm.weight` with the target weight, or multiplying the result by a blanket factor of six, is not justified by the reference implementation.

## Basalt implementation points to verify

- `Verifier::set_target_taps()` converts each GGUF target-layer ID using `layer = id - 1`.
- `WindowRecorder::run()` iterates target layers with zero-based `l`, calls `pre(l)`, then `post(l)`.
- For Muse Glimmer, `pre(l)` calls `muse_pre(l)`; `muse_pre(l)` calls `capture_target_tap(l, ..., v_.emb_, ...)` before the current layer's attention work.
- Thus the Basalt tap currently captures the residual stream at the input of zero-based target layer `l`.

The exact mapping between HF's recorded `hidden_states[i + 1]`, the GGUF `target_layers` IDs, and Basalt's `capture_target_tap(l)` remains the highest-priority correctness check. The upstream conversion comment and Basalt's local one-based-ID comment are not sufficiently precise to resolve the mapping by themselves. Do not change the offset until this contract is traced end-to-end.

## Next diagnostic sequence

1. Trace the upstream target `layer_inp_dev` indexing and the HF output-recorder indexing to establish the exact activation represented by each GGUF `target_layers` entry.
2. Compare the five captured target tap tensors against the exact reference layer-input/output states for a small sequence, not merely their norms.
3. Only after tap parity is established, inspect assistant decoder hidden-state RMS, assistant final RMSNorm output, and output logits against the reference.
4. Keep debug-only diagnostics gated; do not use their timings as throughput measurements.

No runtime source change is made by this checkpoint.
