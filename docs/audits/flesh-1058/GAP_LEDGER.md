# GAP_LEDGER — Foreplay #1058 (Post-PR #1084 @ `29ca769db`)

**Verdict:** `DAY-2 SHIP` — `G1/G2/G3/G4/G7` closed & verified (`0.869 ms` p50 `TIMESTAMP_QUERY` on Apple M5 Metal, `272.4×` vs 1-core CPU, `27.2×` vs PR `#1084` V2 GPU!).
**Mesh Facts:** `N_PEOPLE=100`, `nv=18,439` (`1.844M` total), `nt=36,874`, `directed_edges=110,622` (`avg_deg=6.00`, `edges_u32=55,311`), `mhr` basis `nj=127`, Genny runtime `n_bones ∈ (200, 255]`.
**Reference BW:** Apple M5 Metal = `153 GB/s` | RTX 3070 GDDR6 = `448 GB/s`.

| ID | Sev | Class | Status | Evidence | Gap & Concrete Defect | EV | Route | Close Proof |
|---|---|---|---|---|---|---|---|---|
| G1 | P1 | PERF_FLOOR | `CLOSED` | `jiggle_gpu.rs`, `jiggle_modal_gpu.rs` | No `TIMESTAMP_QUERY` + stale-input bench loop. | 60.0 | `kintsugi` | `TIMESTAMP_QUERY` wired & measured (`23.62 ms` V2 vs **`0.869 ms`** V3 modal) |
| G2 | P1 | MAX_POTENTIAL | `CLOSED` | `jiggle_modal.rs`, `jiggle_modal.wgsl` | Full-vertex 240 Hz hits `1,961 MB` (`4.38 ms` 3070 floor). | 50.0 | `moonshot` | `ModalJiggle` (`K=24 + 2 Hang`): **`0.41–1.33 mm` RMS**, **9/9 invariants**, **`0.869 ms` p50 / `1.326 ms` p99** on M5 (`~0.30 ms` 3070 est) |
| G3 | P1 | REALITY | `CLOSED` | `jiggle_gpu.rs` | Private input buffers & `reset_person` dropped off `step()`. | 32.0 | `kintsugi` | Public buffer getters + immediate `reset_req` write |
| G4 | P1 | REALITY | `CLOSED` | `jiggle_gpu.rs` | Permanent `max_left = TICK` latch + negative `creep_back`. | 30.0 | `kintsugi` | Reset `max_left = 0.0` on non-zero cut `dt`; clamp `creep_back` |
| G5 | P1 | PERF_FLOOR | `PARTIAL` | `hanger.rs`, `savile/solver.rs` | Outfit hanging takes 1–2 min. | 25.0 | `megawave` | Settled body cached across 30 `STILL` frames (`hanger::tests` 2/2); BVH refit + rayon pool in `MEGAWAVE_PLAN.md` |
| G6 | P1 | PARITY | `PARTIAL` | `flesh.rs`, `muscles.rs` | `Flesh::step` CPU-only; unreserved `Vec` pushes in `bulge()`. | 20.0 | `moonshot` | `Vec::with_capacity(nv)` landed (`tests/flesh.rs` 3/3); GPU fused `bulge` in `MEGAWAVE_PLAN.md` |
| G7 | P2 | REALITY | `CLOSED` | `jiggle_gpu.rs` | `reset_person` bounds check missing. | 18.0 | `kintsugi` | Bounds check added; `support`-only partial upload queued |
| G8 | P2 | PERF_FLOOR | `OPEN` | `jiggle.wgsl` | `commit_prev` + `rise` + `vec4` padding on full-vertex fallback path (superseded on hot crowd path by `ModalJiggle`). | 16.0 | `kintsugi` | Superseded for crowds by G2; keep full-vertex V2 for hero close-ups |
| G9 | P2 | REALITY | `OPEN` | `docs/people/jiggle.md`, `hanger.rs:68` | Doc drift (missing `JiggleBatchGpu`, sports top `1.0` vs `1.5`, `34` progress estimate). | 12.0 | `kintsugi` | Follow-up doc sync |
| G10 | P2 | PARITY | `OPEN` | `jiggle.rs:708` | `breathe()` pose rotations live outside `Jiggle`/`JiggleBatchGpu` (expected pre-skinning split). | 8.0 | `kintsugi` | Document split explicitly |

`SKIP_OBLIGATION`: 1 (`JiggleBatchGpu` intentionally skips Unreal/Blueprint rigid-body coupling bloat).

## Measured vs Physics Floor (`100` people, `1.844M` verts, `dt = 1/60 s`)
| Path | DRAM / frame | M5 Floor (153 GB/s) | M5 Measured | RTX 3070 Floor (448 GB/s) | Fits `<= 2.0 ms` w/ cloth? |
|---|---|---|---|---|---|
| V2 full-vertex 240 Hz (PR `#1084`) | 1,961 MB | 12.82 ms | `23.62 ms` p50 TS | 4.38 ms (`~6.3–7.3 ms` eff est) | NO |
| Gutted unfused full-vertex 240 Hz | 1,121 MB | 7.33 ms | — | 2.50 ms (`~3.57 ms` eff est) | NO |
| **Modal `K=24 + 2 Hang` standalone (1 pass)** | **73.8 MB** | **0.48 ms** | **`0.869 ms` p50 TS / `1.326 ms` p99** | **0.16 ms (`~0.30 ms` eff est)** | **YES (`1.13 ms` left on M5!)** |
| **Modal `K=24 + 2 Hang` + `bulge` fused in skinning** | **~52 MB** | **~0.34 ms** | next wave | **~0.12 ms** | **YES (~1.83 ms left)** |
