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

## Confirmed target-layer index contract

The upstream mapping is now resolved:

1. The HF assistant configuration uses `target_layer_ids = [1, 13, 25, 37, 49]`. Transformers requests hidden-state outputs at indices `target_layer_ids + 1`, i.e. the outputs of target layers 1, 13, 25, 37, and 49 (zero-based).
2. The upstream llama.cpp converter writes GGUF `target_layers = [2, 14, 26, 38, 50]` by adding one to those HF IDs. These values are **direct zero-based target layer-input indices**: the output of layer 1 is the input to layer 2, and so on.
3. Upstream `common/speculative.cpp` passes each GGUF ID unchanged to `llama_set_embeddings_layer_inp(ctx_tgt, id, true)` and `llama_get_embeddings_layer_inp(ctx_tgt, id)`.
4. Upstream `llama_context::get_embeddings_layer_inp(lid)` reads `embd_layer_inp[lid]`; `extract_layer_inputs()` obtains the same `res->get_layer_inp(il)`. Thus the GGUF value is already the zero-based target layer-input index. No subtraction is required.

Basalt's two capture paths currently subtract one:

- Verify: `Verifier::set_target_taps()` maps `id` to `id - 1`. `WindowRecorder::muse_pre(l)` captures `v_.emb_` before target layer `l`, so the current tap set is `[1, 13, 25, 37, 49]` instead of `[2, 14, 26, 38, 50]`.
- Prefill: `DFlashSession::capture_target_layer()` matches `geometry_.target_layers[tap] - 1 == layer`. `Prefill::Run::Chunk::muse_layer(l)` calls it before executing target layer `l`, so it has the same one-layer-early error.

**Confirmed defect:** Basalt feeds the DFlash encoder the input to each preceding target layer, not the input to the layer encoded by the assistant's GGUF metadata. Both the prompt-prefill tap path and the verify tap path are affected.

This is a strong explanation for the assistant/target distribution mismatch, but it does not prove that the tap offset is the only issue. The correction must update both paths together, then the user must rebuild and compare the D/V diagnostics and acceptance rate.

Reference source locations:

- [Transformers Muse Glimmer Assistant config](https://github.com/huggingface/transformers/blob/main/src/transformers/models/muse_glimmer_assistant/configuration_muse_glimmer_assistant.py)
- [Transformers DFlash candidate generator](https://github.com/huggingface/transformers/blob/main/src/transformers/generation/candidate_generator.py)
- [llama.cpp Muse Glimmer conversion](https://github.com/ggml-org/llama.cpp/blob/master/conversion/muse_glimmer.py)
- [llama.cpp DFlash target tap extraction](https://github.com/ggml-org/llama.cpp/blob/master/common/speculative.cpp)
- [llama.cpp layer-input indexing](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-context.cpp)

## Tap-index correction committed

The runtime correction uses the GGUF layer-input index directly in both capture paths:

- Verify configuration and capture now retain the GGUF ID unchanged.
- Prefill capture now matches the direct GGUF ID.
- The final-boundary ID `n_layers` is captured after the last target block and before the target's final `output_norm`, matching the upstream `llama_get_embeddings_nextn()` path.

The assistant's own `output_norm.weight` remains unchanged, and the target LM head remains shared.

## Next diagnostic sequence

1. Build the new branch HEAD on gfx900.
2. Repeat the same request and compare Assistant `head_top_p`, target `target_top_p`, `target_p_drafted`, and accepted proposals.
3. If the distributions remain mismatched, inspect assistant decoder hidden-state RMS, final RMSNorm output, and output logits against the reference.

Compilation and GPU execution of this commit have not yet been verified.

## Root causes (settled, gfx900)

1. **Conv coefficients** — `*_conv_proj` rows are `[side][tap][group]` (group fastest), not
   `[group][tap][side]`; fixed in `dflash_conv2_kernel`.
2. **Selector transform** — `logit_scale`/`final_logit_softcapping` come from the draft GGUF; the pack has
   neither key, so no transform (llama.cpp does the same).
3. **Windowed prompt read without taps** — `read_windows()` did not run `ingest_verify_taps` +
   `encode_prefill_chunk`, leaving zero KV cells in the assistant rings for every window-read prompt
   segment (found by dumping the assistant's layer-0 K cache: `kzero pos=169..174` for a 176-token prompt).
4. **Lattice race** — `dflash_selector_lattice_kernel` read row `r-1`'s candidate ids from the lattice
   written by another block of the same launch; split into two launches (top-k, then scores). Proven by
   identical hidden/norm/gate/logits and differing lattice scores between two runs.
5. **Block-attention sliding window** — per query row (`pos0 + row - window + 1`), not one window for the
   whole block (`block_uniform` is DSpark-only in llama.cpp).

After 3–5 the drafts match llama.cpp deterministically and acceptance is 55 % (n-max 3, probabilistic);
see `docs/models/museglimmer-dflash2.md` for the measured table.
