# mistral5 — Port von qwen4exp, nicht Eigenbau

Stand: die Mathematik stimmt (CPU-Referenz und GPU-Pfad treffen llama.cpp exakt), aber die **Engine-Hülle ist
Eigenbau** und muss durch die qwen4exp-Implementierung ersetzt werden. Das ist die Vorgabe.

## Was bleibt (verifiziert, wird wiederverwendet)

- `cpu/reference.cpp` + `mistral5_ref`: Referenz, Parität gegen llama.cpp (corr 0.995–0.999, Argmax identisch).
- `kernels/ops.{hpp,cu}`: die Glue-Kernel, die der Fork nicht hat (3-Stream-Residual read/write,
  soft-clamped relu2, Sigmoid-Router mit Bias im Score-Raum, DeltaProduct-Abschlussnorm mit SiLU-Gate,
  LayerNorm, SDSA-MQA-Attention, Indexer-Scores).
- Die Layer-Mathe in `engine.cpp` (`gdp_`, `sdsa_`, `moe_`, `dense_mlp_`, `token`) — bleibt als *layer*-
  Implementierung, wird aber in die qwen4exp-Struktur (`decode/layer.cpp`) eingehängt.
- `pack.cpp`/`tensor.cpp`/`ARCHITECTURE.md`, Converter (`tools/convert/arch/mistral5.py`), Dialect
  (`serve/models/mistral5.py`).

## Was ersetzt werden muss — Datei für Datei nach qwen4exp

| qwen4exp (Vorlage) | mistral5 (Ziel) | was übernommen wird |
|---|---|---|
| `load/qfn_run.cpp`, `load/model.cpp` | `load/model.cpp` | `Loader::prepare`, `core::LoadPlan`, `place_start`, `plan`/`attach`, Sessions-Anzahl |
| `load/weights.cpp` | `load/weights.cpp` | `core::WeightTable` (dense arena, skip-Set), `core::check_all`, Größen-/RAM-Prüfungen, Progress-Ausgaben (`weights …`) |
| `decode/native_dense.cpp`, `decode/native_head.cpp` | dieselben | GGUF-Quant-Tensoren (`token_embd`, `output`, Projektionen) als `LoadItem` hochladen, gemeinsamer Q8_1-Scratch |
| `load/layer_plan.cpp` | `load/layer_plan.cpp` | Layer-Tabelle, Skip-Namen, hc8 (mistral5: keine) |
| `load/sources.cpp` | `load/sources.cpp` | `ArenaExpertSource`/`FileExpertSource`, `ExpertFiles`, `expert_layout`-Text |
| `load/cache_size.cpp` | `load/cache_size.cpp` | `ExpertCache`-Größe aus freiem VRAM, `plan_cache_slots`, Profil (`read_expert_profile`), `--vram-elastic` |
| `decode/expert_dispatch.cpp` | `decode/expert_dispatch.cpp` | Hits/Misses-Split, PCIe-Kopie, Nullzeilen, `ExpertPool`-Arbeitsteilung |
| `decode/session.cpp`, `decode/kv_arena.cpp`, `decode/layout.cpp` | dieselben | Session-State, KV-Pool/elastic, Scratch-Carving (256-B-Alignment), `--kv`-Formate |
| `decode/verify/*` | `decode/verify/*` | Fenster-Verify, Graph-Capture, `decode_kept`/Rewind, Draft-Fenster |
| `serve/qfn_state.hpp`, `serve/prompt_read.cpp` | `serve/mqs_state.hpp`, … | Slot-Session (`model::BatchSession`), Checkpoints, Konversations-Cache, Parken/Spill |
| `load/vision.cpp` + `src/vision/` | `load/vision.cpp` | Pixtral aus `vision/mmproj` (Pixel-Shuffle, Grids, `prefill_embeddings`) |
| `mtp` (qwen4exp drafter) | `mtp` | Block 40 aus `mtp-Q8_0.gguf` (`nextn.*`), `draft_begin/batch/end` |
| `data/profiles/qwen4exp-40x256.prof` | `data/profiles/mistral5-<G>x<S>.prof` | Profil aus einem Routing-Lauf erzeugen (`--expert-profile-save`) |

## Was in der Eigenbau-Hülle konkret falsch/fehlt (die Beschwerden)

1. **Anzeige/Stats**: `expert_counts`, `experts_by_card`, `kv_bytes`, `info_words`, `expert_map`, `gpu_report`,
   `gpu_modes`, `shipped_profiles`, `quality_flags` — qwen4exp füllt sie über `adapter.cpp`/`flags.cpp` und die
   Session (`Verifier`). Erst damit zeigt Dashboard/Status etwas an.
2. **Ladepfad**: `load: total 0` / `weights 0 0` — es läuft kein `LoadPlan`; kein Fortschritt, keine Summen,
   kein `check_all`.
3. **Expert-Loading**: kein Profil, kein `plan_cache_slots`, kein Shrink/Grow/Elastic, keine CPU-Pool-Worker
   (`kernels::cpu::ExpertPool`), keine PCIe-Überlappung — `admit` on demand ist der billige Notnagel.
4. **KV**: f32-Festpuffer statt KV-Pool/elastic + `--kv`-Formate.
5. **Konversationen/Aufräumen**: nur Checkpoints, kein `ConversationCache`, kein Parken/Spill, kein
   `set_low_memory`/`kv_trim`.
6. **Prefill**: Token für Token statt `prefill::Gemm`.
7. **MTP, Vision, Profil, Doku**: fehlen.

## Priorität 1: Prefill (heute 12 t/s, Token für Token — unter 10% des Möglichen)

Der Prompt geht durch `prefill_chunk` → `token()` pro Token (28 Layer × 2 Host-Syncs + CPU-Experten).
Batched, mit den vorhandenen Fork-Pfaden:

| Schritt | Vorhandener Baustein |
|---|---|
| Projektionen T Zeilen × Gewicht (Q5_K/Q6_K/Q8_0) | `include/basalt/prefill/q8_gemm.hpp` (bzw. `moe_mmq.hpp`) statt `native_mmvq` je Token |
| RMSNorm/Read der T Zeilen | `kernels/row_norm.hpp` (`rms_norm_rows`), `stream_read`/`stream_write` auf T Zeilen erweitern |
| DeltaProduct über T Tokens | `include/basalt/kernels/gdn_prompt.hpp` (+ `gdn_commit.cuh` für den Zustand am Chunk-Ende), conv über T (`native_gdn_conv_*` mit T statt 1) |
| SDSA über T + Kontext | Attention über Block (alle T Zeilen gegen KV[0..pos+T), kausal), KV-Append in einem Lauf; Indexer erst ab top_k |
| MoE: T Tokens × top-10 | Router je Zeile (T Zeilen in einem Lauf), Experten gruppiert: `iq_mmvq` mit `ncols` (≤8) über die Zeilen eines Experten, oder `native_expert_grouped` um die relu2-Form erweitert (gu2/down-Kerne existieren) |
| Head nur letzte Zeile | wie jetzt |

Ziel: Chunk-Größe 512–2048 (Config `prefill: 2048`), `prefill_chunk` verarbeitet den ganzen Chunk in wenigen
Launches, kein Host-Sync pro Layer (Router-IDs bleiben auf dem Gerät für den GPU-Expertenpfad; CPU-Fallback nur
für die Misses mit einem Sync pro Layer).

Außerdem beim langen Prompt (2115 Tokens) gefunden: Abbruch bei pp≈2027 mit
`basalt: error: native MMVQ launch: invalid configuration argument` (Engine exit 1) — beim Umbau auf den
Prefill-Pfad mit prüfen (Grid-Grenze eines `native_mmvq`-Launches, vermutlich Head/Projektion mit n_out 262144).

## Reihenfolge

1. `load/*` + `decode/native_{dense,head}.cpp` übernehmen (LoadPlan, WeightTable, check_all, Stats-Grundlage).
2. `decode/expert_dispatch.cpp` + `cache_size.cpp` (Profil, `ExpertPool`, elastic cache).
3. `decode/session.cpp` + `kv_arena.cpp` (KV-Pool, `--kv`).
4. `decode/verify/*` + `serve/*` (Fenster, Rewind, Konversations-Cache).
5. Prefill-Batching — **siehe Priorität 1 oben**, zuerst.
6. MTP (Block 40), Vision (Pixtral), Profil-Datei, `docs/models/mistral5.md`.

## Stand des Prefill-Ports (590919e34 + cmake-Ziel)

`src/models/mistral5/prefill/` ist qwen4exp's Prefill (Namespaces/Pfade umgeschrieben) und als Ziel
`model_mistral5_prefill` in `mistral5.cmake` eingetragen (baut noch nicht, absichtlich nicht an `basalt` gelinkt).

Erster Fehlerstapel: der kopierte Code hängt an qwen4exp's Host-Typen, die mitmüssen:
- `models/mistral5/prefill/common.hpp` erwartet `basalt::models::mistral5::{ModelGeometry, Options, SessionState, ...}`
  (aus `load/context.hpp`, `decode/session.hpp`, `load/layer_plan.cpp` der qwen4exp-Seite)
- ebenso `prefill/layout.cpp`, `ple.cpp`, `peer.cpp`, `experts*.cpp` (PLE/Peer/QSA/MLA/HCA sind qwen4-spezifisch)

Nächster Schritt: die qwen4exp-Host-Schicht (`load/context.hpp`, Geometrie, Session-State, KV/QsaState →
mistral5's SDSA/GDP/MoE) mitkopieren und anpassen, dann baut das Ziel; danach `prefill_chunk` darauf umstellen
(Chunk 2048) und den mmvq-Abbruch bei ~2k Tokens (eigener KV-Puffer vs. qwen4exp-KV-Pool: Verdacht des Users)
mit erledigen.

## Prefill-Bau: erledigt / nächster Schritt

Erledigt und gebaut:
- `include/basalt/models/mistral5/prefill/gemm.hpp` + `src/models/mistral5/prefill/gemm_hip.cu` (qwen4exp's
  Batched-GEMM: GGUF-Blöcke -> f16-Scratch -> hipBLAS) als Ziel `mistral5_gemm` (an `model_mistral5` gelinkt).
- `kernels/prefill_ops.cu`: die T-Token-Formen — `stream_read_rows`, `stream_write_rows`, `gdp_conv_rows`
  (4-Tap-Conv + SiLU + History über T), `gdp_unpack_rows`, `gdp_gate_rows`, `gdp_scan_rows` (r Schritte, Decay
  Schritt 0, Read Schritt r-1, State-Layout wie `native_gdn_step`), `gdp_out_norm_rows`, `layernorm_rows`,
  `router_sigmoid_topk_rows`, `sdsa_attend_rows` (kausal, optional Top-k-ids), `indexer_scores_rows`.

Nächster Schritt: `Engine::prefill_tokens(s, tokens, T, pos0)` (T ≤ 512, Chunk 2048 wird intern in 512er
geschnitten) — Projektionen über `Gemm::native`, dann die `*_rows`-Kernel; MoE: Router/Latent/Shared über `Gemm`,
Experten gruppiert über `iq_mmvq` mit `ncols` (Gather-/Scatter-Add-Kernel) statt pro Token; danach
`Mistral5Session::prefill_chunk` darauf umstellen und messen.

## Entscheidung (Nutzer, nach dem bespoke Prefill)

Der selbstgebaute batched Prefill (`prefill.cpp`, `kernels/prefill_ops.cu`) ist **gelöscht** (Commit "drop the
bespoke batched prefill"). Der Prompt-Pfad ist wieder `token()`; der kopierte qwen4exp-Prefill
(`src/models/mistral5/prefill/*`, Ziel `model_mistral5_prefill`) wird der **einzige** Prompt-Pfad.

### Was dafür fehlt (Reihenfolge zum Kompilieren)

1. `include/basalt/models/mistral5/shape.hpp` — `Shape` mit mistral5-Maßen: embd 3072, heads 16 (head_dim 256),
   gdn_v 12 (`value() = 128*12 = 1536 = 24*64`), idx_dim 128 (`idx_q() = 512`), ff 4096, lr 0, `conv() = 16896`,
   **HC = 3 Streams** (qwen4exp: 4 — `common.hpp`'s `constexpr int64_t HC = 4` muss modellabhängig werden).
   Ein `Shape`, kein `kShapes`-Array; `shape_is_flash()` entfällt bzw. wird `true`.
2. Die Host-Schnittstellen, die `prefill.hpp` verlangt, als **mistral5-Kopie** (eigener Namespace, weil
   `qwen4exp;mistral5` zusammen in `basalt` linken und `basalt::core::ModelGeometry`/`SessionState` schon von
   qwen4exp belegt sind):
   - `decode/layout.hpp` (`ModelGeometry` mistral5: 40 Layer, 32 GDP / 8 SDSA, 28 MoE / 4 dense / 8 ohne FFN,
     n_expert 512, top 10, latent 768, ff 4096, `idx_top_k` 2048, `hc` 3, kein PLE, kein `norm_topk`-Flag ->
     Sigmoid-Router, `expert_scale` 3.16, relu_cap 16, rms 1e-5, idx_eps 1e-6),
   - `decode/session.hpp` (`SessionState`: 3-Stream-Residual `R` (4 Layer-Slices? nein: `hc*n_embd` = 3*3072),
     8 SDSA-KV/Indexer-Tiers, 32 GDP-Zustände (conv 3 Taps + GDN-Matrix), MoE-Scratch, Expert-Handoff),
   - `decode/layer.hpp` (`LayerView` + die Layer-Einstiegspunkte, die `prefill/layer.cpp` ruft),
   - `decode/native_head.hpp` (Kopf: `hc_head_read` + `output_norm` + `output.weight`).
3. `prefill/*` anpassen: `qsa.cpp` -> SDSA (NoPE + LayerNorm-Indexer top-2048), `gdn.cpp` -> DeltaProduct
   (h 24, d 128, v 64, r 3, conv 4 Taps, decay Schritt 0, Read Schritt r-1, 1/sqrt(128)), `ple.cpp` entfällt,
   `peer.cpp` entfällt (kein Peer), `routing.cpp`/`moe_fused*` -> latenter MoE (latent_down/up, relu2-Clamp,
   `weights_norm`, shared expert auf dem FFN-Read), `shared_expert.cpp` bleibt, `layer.cpp` -> 3-Stream-Residual.
   Die T-Token-Kernel (conv/scan/unpack/gate/out_norm, Stream-Read/Write, Router-Rows, SDSA-Rows, Indexer-Rows)
   kommen nach `prefill/kernels.cu` (die Mathematik ist in `cpu/reference.cpp` und `kernels/ops.cu` verifiziert).
4. `model.cpp`: `prefill_chunk` -> `basalt::prefill::Prefill::run(tokens, n, pos0)` in Chunks von `chunk` aus der
   Config (`prefill: 2048`); der Head läuft danach nur über die letzte Zeile.

### Bekannte Fehler, die beim Port mit geprüft werden müssen

- `native MMVQ launch: invalid configuration argument` bei pp > 2048 war **behoben** (Ursache: `k_layernorm`
  wurde mit `blockDim = cols` gestartet, und der Indexer-Q-Norm hat `cols = n_embd = 3072`; jetzt `min(cols,256)`).
- Der bespoke Prefill lieferte bei T > 2 falsche Logits (T=1 und T=2 stimmten, 2215-Token-Prompt `<unk>`), Ursache
  nicht mehr gesucht, da gelöscht.
