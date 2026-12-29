# Muse Glimmer auf gfx900: gemessene Kernel-Varianten (nicht erneut testen)

Zufallsdaten, 110-W-Cap; Details in `outbox/000N.md`.

| Bereich | Variante | Ergebnis |
|---|---|---|
| Prefill | dequant + `hipblasHgemm` statt int8-MMQ | **uebernommen**: 28.6 -> 47.6 tok/s (0002) |
| Prefill | `hipblasGemmEx` f16->f32 | langsamer als hgemm (0002) |
| Prefill | handgeschriebene f32-Tiles, Plane-GEMM | langsamer bzw. falsch (0002) |
| Matvec T=2/4 | 2 oder 4 Zeilen je Block | kein Gewinn (0003) |
| Matvec T=2/4 | upstream-Layout | kein Gewinn (0003) |
| Matvec T=2/4 | `wide_mmvq` (einmal entpacken, fp32-FMA je Spalte, Byte-Loads) | 1.4-2.6x langsamer, q6k head 0.84-0.98x (0004); entfernt |
| Matvec Q3_K | Plane-Layout + fp32-FMA (Branch `museglimmer-q3k-planes`) | T=1 schneller, mehrspaltig nicht |
| Matvec Q3_K | Entpack-Hoisting, Aktivierungen im LDS | kein Gewinn |
