# Mistral 5 Nano (nemochonk) — the model as the pack carries it

Reference: llama.cpp `src/models/nemochonk.cpp` (graph: `build_trunk`, `build_mqa`, `build_moe`, `build_indexer_mask`,
`build_gdp`), llama.cpp `llama-model.cpp` / `llama-graph.cpp` `build_moe_ffn` / `llm_build_delta_net_base`
(`build_recurrent_attn` = delta-net) and basalt upstream `src/models/mistral5/`.

## Geometry (`nemochonk.*` in `meta.gguf_kv`)

| key | value |
|---|---|
| `block_count` | 40 (llama.cpp's blocks: 32 DeltaProduct + 8 sparse attention) |
| `embedding_length` | 3072 |
| `attention.head_count` / `key_length` / `value_length` | 16 / 256 / 256 (sparse attention: 16 q heads) |
| `attention.head_count_kv` | per block: 1 on the 8 attention blocks, 0 on the DeltaProduct blocks (`is_recr`) |
| `attention.indexer.*` | 4 heads, 128 key length, top_k 2048 |
| `expert_count` / `expert_used_count` / `expert_shared_count` | 512 / 10 / 1 (28 expert blocks, `expert_feed_forward_length` 4096) |
| `moe_latent_size` | 768 |
| `hyper_connection.count` | 3 (three residual streams) |
| `ssm.*` | `group_count` 24 (heads), `state_size` 128 (d), `inner_size` 1536 (v*24 → v=64), `conv_kernel` 4, `time_step_rank` 24, Householder steps **r = 3** (llama.cpp hardcodes 3) |
| `expert_weights_scale` | 3.16, `expert_weights_norm` true, `expert_gating_func` 2 = **sigmoid**, `router_bias_space` = `score` |
| `context_length` | 1048576, `rope.freq_base` 10000 (the attention blocks apply **no** rope: `nope`, head dim 256) |
| squared ReLU | `relu²`, cap 16 (`relu_clamp` 16 in llama.cpp: `min(max(x,0),16)^2`) |
| norms | `attention.layer_norm_rms_epsilon` 1e-5; the indexer's norms are plain LayerNorm (eps 1e-6, weight + bias) |

## Blocks (llama.cpp ids 0..39)

| blocks | mixer | FFN |
|---|---|---|
| 3, 7, 12, 17, 22, 27, 32, 36 | sparse attention + indexer (16 q heads of 256, 1 kv row, top-2048 of the indexer) | MoE (512, top 10) |
| 4, 5, 8, 9, 10, 13, 14, 15, 18, 19, 20, 23, 24, 25, 28, 29, 30, 33, 34, 37 | DeltaProduct | MoE |
| 0, 1, 38, 39 | DeltaProduct | dense MLP (`ffn_up` 3072→12288, `ffn_down` 12288→3072) |
| 2, 6, 11, 16, 21, 26, 31, 35 | DeltaProduct | none |

Every block also has the three-stream residual (`hc_attn_read/write/mix`, and with an FFN `hc_ffn_read/write/mix`;
`hc_moe_read` on the MoE blocks).

## Tensors of a block (`blk.N.*`; shapes as `[in, out]` of the GGUF, ne0 = in)

| tensor | shape | role |
|---|---|---|
| `attn_norm` | 3072 F32 | RMSNorm of the attn read |
| `hc_attn_read` / `hc_attn_write` / `hc_attn_mix` | [3] F32 / [3] F32 / [3,3] F16 | stream read weights, write weights, mix matrix |
| **DeltaProduct block** | | |
| `attn_q` | 3072→3072 | q (24 heads × d=128), projected from the normed read |
| `attn_k` | 3072→9216 | k, r=3 steps of 24 heads × 128 |
| `attn_v` | 3072→4608 | v, r=3 steps of 24 heads × 64 |
| `attn_gate` | 3072→1536 | output gate (SiLU) |
| `attn_output` | 1536→3072 | out projection |
| `ssm_conv1d` | [4, 16896] F32 | causal conv (4 taps) over the concatenated q|k|v channels (16896 = h*(d + r*(d+v)) = 24*(128+3*192)) |
| `ssm_beta` | 3072→72 | sigmoid → per head × step beta (72 = 24×3) |
| `ssm_alpha` | 3072→24 | softplus(alpha + `ssm_dt.bias`) × `ssm_a` → decay g |
| `ssm_a`, `ssm_dt.bias` | [24] F32 | |
| `ssm_norm` | [1536] F32 | per-head RMSNorm of the mixer's output (before `attn_output`) |
| **sparse attention block** | | |
| `attn_q` | 3072→4096 | 16 heads × 256, no rope |
| `attn_k`, `attn_v` | 3072→256 | one key/value row a position (MQA) |
| `attn_output` | 4096→3072 | |
| `indexer.attn_k` | 3072→128 Q8_0 | LayerNorm(`indexer.k_norm`) → one key row a position |
| `indexer.attn_q_b` | 3072→512 Q8_0 | from LayerNorm(`indexer.q_norm`) → 4 heads × 128 |
| `indexer.proj` | 3072→4 | per-head weight (softmax-free score scale 1/sqrt(128*4)) |
| `indexer.q_norm` / `indexer.k_norm` | 3072 F32 (+ bias) / 128 F32 (+ bias) | |
| **MoE block** | | |
| `ffn_norm` | 3072 | RMSNorm of the ffn read (`read(hc_ffn_read, ffn_norm)`) |
| `ffn_pre_exp_norm` | 3072 | RMSNorm of the *routed* input (`read(hc_moe_read, ffn_pre_exp_norm)`) — the shortcut stream |
| `ffn_gate_inp` | 3072→512 F32 | router on the shortcut |
| `exp_probs_b.bias` | [512] F32 | router bias in **score** space (added to the sigmoid scores, before top-10) |
| `ffn_latent_down` | 3072→768 | routed input → latent |
| `ffn_up_exps` | [768, 4096, 512] | per expert: latent → 4096 |
| `ffn_down_exps` | [4096, 768, 512] | per expert: 4096 → latent |
| `ffn_routed_norm` | [768] F32 | RMSNorm of the combined latent |
| `ffn_latent_up` | 768→3072 | combined latent → model width |
| `ffn_up_shexp` / `ffn_down_shexp` | 3072→4096, 4096→3072 | shared expert on the *ffn read* (`x`), relu², added to the latent_up result |
| **dense MLP block** | | |
| `ffn_up` / `ffn_down` | 3072→12288, 12288→3072 | relu² |
| **head** | | |
| `token_embd` | [3072, 262144] | embedding (row = token) |
| `output_norm` | 3072 | final RMSNorm (after `hc_head_read`) |
| `output` | 3072→262144 | untied head |
| `hc_head_read` | [3] F32 | stream read before the head |

## The math (llama.cpp `nemochonk.cpp`)

Three residual streams `streams[n_stream=3][n_embd]` start as the embedding replicated.

```
read(weights[3], norm):     x = rms_norm(sum_s weights[s] * streams[s], norm)
write(mix[3][3], w[3], u):  streams = mix @ streams + w (outer) u
```

Per block:

```
cur      = read(hc_attn_read, attn_norm)
shortcut = read(hc_moe_read, ffn_pre_exp_norm)          # MoE blocks only
cur      = delta_product(cur, state[il]) | sparse_attention(inp, cur, il)
write(hc_attn_mix, hc_attn_write, cur)
if ffn:
    cur = read(hc_ffn_read, ffn_norm)
    cur = moe(cur, shortcut) | dense_mlp_relu2(cur)
    write(hc_ffn_mix, hc_ffn_write, cur)
logits = head( rms_norm(sum_s hc_head_read[s] * streams[s], output_norm) )
```

DeltaProduct (`build_gdp`), h = 24 heads, d = 128, v = 64, r = 3:

```
qkv   = [wq(x) (h*d) | wk(x) (h*d*r) | wv(x) (h*v*r)]           # one vector of 16896
qkv   = conv_state(qkv)          # 4-tap causal conv over time, state of 3 past rows per channel
mixed = silu(ssm_conv(qkv, ssm_conv1d))
q     = l2norm(part(0, d, 1))                       # d per head, one step
k     = l2norm(part(h*d, d, r))                     # r steps of d per head
v     = part(h*d*(1+r), v, r)                       # r steps of v per head, zero-padded to d
beta  = sigmoid(ssm_beta(x))                        # r per head
g     = softplus(ssm_alpha(x) + ssm_dt.bias) * ssm_a  # per head
out   = delta_net(q, k, v, g, beta, state[il])      # r householder steps per token, state d x d per head
out   = out_last_step ⊙ silu(attn_gate(x))
out   = rms_norm(out per head) ⊙ ssm_norm
return attn_output(out)
```

Sparse attention (`build_mqa`): q = 16 heads of 256 (no rope); k, v = one row per position (MQA); attention over all
earlier positions when the context ≤ indexer_top_k (2048), else over the top-2048 positions the indexer picks:

```
indexer: k_row = LayerNorm(indexer.attn_k(x));  q_idx = LayerNorm(indexer.q_norm(x)) → attn_q_b → 4 × 128
         weights = indexer.proj(x) / sqrt(4*128)   # 4 per position
         score[j] = sum_h w_h * dot(q_idx_h, k_row_j)        # ggml_lightning_indexer: ReLU'd dot per head, weighted
         keep the top-2048 positions
```

MoE (`build_moe`), x = ffn read, routed = shortcut:

```
logits  = ffn_gate_inp(routed)                     # 512
latent  = ffn_latent_down(routed)                  # 768
per expert e of the top-10 (sigmoid scores, bias exp_probs_b added in score space, then top-10):
    h_e = relu2_cap16(ffn_up_exps[e] @ latent)     # 4096
    y_e = ffn_down_exps[e] @ h_e                   # 768
combine: sum_e (p_e / norm) * y_e * expert_weights_scale (3.16)   # weights_norm = true
latent  = rms_norm(combined, ffn_routed_norm)
return  ffn_down_shexp(relu2(ffn_up_shexp(x))) + ffn_latent_up(latent)
```

Dense MLP: `ffn_down(relu2(ffn_up(x)))`.
Head: `output(rms_norm(read(hc_head_read), output_norm))` → logits (fp32).

relu² with the cap: `y = min(max(x, 0), 16)`, then `y*y`.
