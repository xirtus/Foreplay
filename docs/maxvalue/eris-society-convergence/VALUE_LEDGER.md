# VALUE_LEDGER — `eris-society-convergence` (Wave 2)

- **Base:** `origin/master` (`5c2a39314`, includes merged `#1147`, `#1153`, `#1154`, `#1182`, `#1200`, `#1210`, `#1212`).
- **Status:** **COMPLETE — HARD STOP #1 (`EV Exhausted`)** after Wave 2 shipped **5/5** convergence bets (**155/155** Apple M5 `--release` tests PASS, `GAP_AUDITOR` **`SHIP` `0 P0 / 0 P1`**).
- **Sibling Isolation:** Zero edits to `Cargo.toml`, `foreplay-audio/*`, `foreplay-showcase/*`, or any file touched by Claude's open `#1184`. Only +15 read-only lines in `src/living/street.rs` (`Car::current_road`, `Street::iter_car_roads`, `0 B` added).

## Wave 2 Completed Receipts (5/5 Shipped)

| Rank | ID | Candidate | Skill | EV | Before | After (Apple M5 `--release`) | Audit |
|---|---|---|---|---|---|---|---|
| 1 | `W2-A` | Closed-loop inverse-square acoustics (`AcousticBroadcast` ↔ `crate::acoustic`) + `32 B` `CrowdAcousticProfile` | `kintsugi` + `moonshot` | **125** | Static `8/45/90 m`, unwired to `crate::acoustic` | Real dB SPL/occlusion/ambient masking (`38..82 dB`), 4-effort LUT `filter_audible`, `CrowdMoodHistogram`-compatible (`5/5 PASS`) | `SHIP` |
| 2 | `W2-B` | Eliminate `O(C^2)` `Street::place_of` bottleneck → pure `O(C)` `sync_world` (`living/street.rs` +15L) | `kintsugi` + `moonshot` | **125** | `1,759.12 µs` at `C=1,500` cars (`O(C^2)`) | **`4.67 µs` (`376.9×` faster!)**, `0 B` on `Car`/`Person`, `nearest_road` parity (`3/3 PASS`) | `SHIP` |
| 3 | `W2-C` | `CitySocietyBridge` — zero-unfold `living::city::City` (`#1057`/`#1212`) ↔ `TimeCrystalTimeline` + `DualCultureField` | `moonshot` + `amok` | **104** | Unwired `living::city::City` vs `society` | Zero-unfold `&City` snapshot, `i128` cash conserved, 365d counterfactual forecast (`3/3 PASS`) | `SHIP` |
| 4 | `W2-D` | `ErisCityCartridge` v3 C-ABI (+5 exports → **26 total**) + strict C11/C++17 header & smoke | `kintsugi` + `amok` | **83** | 21 v1+v2 exports (no `DualCultureField`/ambient dB) | **26/26** bidirectional verified symbols (`cc -std=c11` + `c++ -std=c++17` `-Werror -pedantic`), `Aligned64` + `0xA5` guard (`6/6 + 2/2 PASS`) | `SHIP` |
| 5 | `W2-E` | `ConvergenceScorecard` (`const fn pass()` + strict RFC-8259 JSON) + 24 test `.unwrap()` cleanups | `kintsugi` | **67** | 24 raw `.unwrap()` calls; no convergence scorecard | `const fn pass()`, strict 11-key RFC-8259 JSON, **0 `.unwrap()`** across all society tests (`4/4 PASS`) | `SHIP` |

## Post-Wave-2 Re-Score (Hard Stop #1)

| Remaining Candidate | Reason Parked | EV | Decision |
|---|---|---|---|
| `foreplay-showcase` live audio/society HUD wiring | Active showcase PRs (`#1180`, `#1215`, `#1168`) open; avoid cross-crate churn | **6.0** | PARKED (`< 10`) |
| Standalone `foreplay-eris-c` `cdylib` workspace crate | No external host consumer yet (`docs/C_ABI.md` recipe ready) | **6.0** | PARKED (`< 10`) |
| `plugins/eris.fplugin` post-merge catalog refresh | Run `fpkit scan --write` once PR merges to `master` | **8.0** | PARKED (`< 10`) |
| Factor duplicated `barge_in` filter into `TownMedia::barge_in_count` | Minor DRY cleanup (P2 #4) | **4.0** | PARKED (`< 10`) |
