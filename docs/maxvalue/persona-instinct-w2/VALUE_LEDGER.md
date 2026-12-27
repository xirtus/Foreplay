# MaxValue Portfolio Ledger — `persona-instinct-w2`

- **Started:** 2026-12-26
- **Completed:** 2026-12-27
- **Base Commit:** `xirtus/Foreplay` `origin/master` @ `23471fa3` (immediately post-merge of PR `#935`)
- **Branch:** `antigravity/maxvalue-w2-living-engine`
- **Host / RAM Guardrail:** Apple M5 (16 GiB RAM) — **strict serial compilation (`CARGO_BUILD_JOBS=2`, shared `/tmp/maxvalue-fp-target`)**, zero concurrent cargo processes.
- **EV Threshold:** `EV >= 10` (Stop cleanly when all unblocked moves clear or hit human decision boundary / true long pole).

## Portfolio Ranking & Final Disposition

| ID | Move | Impact | Unlock | Prob | Cost | EV | Route | Status | Commit |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `MV-1` | Merge green PR `#935` (`7/7` CI PASS) to `xirtus/Foreplay` `master` | 5 | 5 | 5 | 1.0 | **125.0** | `ship` | **DONE** | `23471fa3` |
| `MV-4` | `foreplay-motion` (`MPL-2.0`): 1,024-agent SoA Multi-Rate Vitals (`CrowdVitalsSoA`) + Multi-Species `RigClass` Crowd Isolation (`BipedCore`/`BipedFace`/`BipedAnatomy`/`Quadruped`/`Avian`/`Arachnid`) + Gate 3 nits (`G18`+`G19`) | 5 | 5 | 5 | 2.0 | **62.5** | `moonshot + kintsugi` | **DONE & VERIFIED** | `8caf4521` |
| `MV-2` | `foreplay-editor`: Kill `G8` twin crack (`SuperPersonaSession::default()` async starter) + `G13` precomputed sparse CSR Catmull-Clark stencil in `super_persona_pelvis.rs` (`>= 10x` faster, 0 runtime `HashMap`) | 4 | 4 | 5 | 1.5 | **53.3** | `kintsugi` | **DONE & VERIFIED** | `bfc75ae4` |
| `MV-3` | `foreplay-player` (`MPL-2.0`): Wire `LivingPlayerActor` + `PlayerLivingRuntime` unifying `SimLivingSnapshot`, `InstinctBus`, `CrowdInstinctBank`, `LivingPersonaFace`, and `SpectralSkinEvaluation` (`G10`+`G14`) | 5 | 5 | 5 | 2.5 | **50.0** | `kintsugi + fpdev` | **DONE & VERIFIED** | `5d10a471` |
| `MV-5` | `foreplay-persona` (`MPL-2.0`): Clean-room 8-Band Biophysical Spectral Skin Optics (`HbO2`/`Hb` hypoxia cyanosis, melanin, carotene, Burley MFP diffusion radii) integrated into `PhysiologicalSkinState` (`G16`) | 4 | 4 | 5 | 2.0 | **40.0** | `moonshot` | **DONE & VERIFIED** | `a0096b7e` |
| `MV-6` | Pre-existing `G1` (`foreplay-player` → `foreplay-showcase` GPL edge in `oxide_mst_view/genny.rs`) | 5 | 4 | 4 | 2.0 | **40.0** | `human_boundary` | **PARKED** (Rule 6 human license decision) | — |
| `LP-1` | `G17` GPU/XPBD soft-tissue solver & real-time hair/cloth coupling | 4 | 3 | 2 | 5.0 | **4.8** | `true_long_pole` | **PARKED** (`EV < 10`, multi-week R&D) | — |

## Stop-Condition Receipt (Rule 6)
- **Zero remaining unblocked moves with `EV >= 10`** (all 5 executable moves `MV-1..MV-5` shipped and passed fresh zero-trust Gate 3 Ashizukai audit with `0 P0 / 0 P1`).
- **`MV-6` (`G1`):** Pre-existing `foreplay-player -> foreplay-showcase` GPL dependency is parked intentionally as a **Human Decision Boundary** (requires owner choice on removing vs feature-gating `oxide_mst_view/genny.rs`).
- **`LP-1` (`G17`):** Below EV bar (`4.8 < 10.0`), classified as `TRUE_LONG_POLE`.
