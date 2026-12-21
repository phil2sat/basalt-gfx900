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

## Reihenfolge

1. `load/*` + `decode/native_{dense,head}.cpp` übernehmen (LoadPlan, WeightTable, check_all, Stats-Grundlage).
2. `decode/expert_dispatch.cpp` + `cache_size.cpp` (Profil, `ExpertPool`, elastic cache).
3. `decode/session.cpp` + `kv_arena.cpp` (KV-Pool, `--kv`).
4. `decode/verify/*` + `serve/*` (Fenster, Rewind, Konversations-Cache).
5. Prefill-Batching (`prefill::Gemm`).
6. MTP (Block 40), Vision (Pixtral), Profil-Datei, `docs/models/mistral5.md`.
