# GAP Ledger — Real Nature AMOK (Waves 0–3)

| Wave | Severity | Finding | Owner | Closure Evidence | Status |
| --- | --- | --- | --- | --- | --- |
| W1 | P1 | `Kind::Head` missing in `window.rs` & `report.html` showed `"0.0 pictures in one beat"` | `W2-B` | `report.html` head facts/SVG/table + `window.rs` radio + 12/12 tests + `--features app` + mock-DOM smoke | **CLOSED** |
| W1 | P1 | 14/17 `SceneGate`s had `low == high` (zero tolerance) | `W2-A` | Real ±5%/±10% tolerance intervals + `is_interval()` + test | **CLOSED** |
| W1 | P1 | `FeedingQueue::claim` double-claim leak & missing `release()` | `W2-A` | In-place update + `release()` + invalid-input rejection + test | **CLOSED** |
| W1 | P1 | NaN / negative `cut_height_m` / `GroundMap` mismatch guards missing | `W2-A` | Guards in `bite.rs`, `patch_water.rs`, `gut.rs` + `assert_matches_ground` | **CLOSED** |
| W1 | P1 | `PlantHealth::Drooping` unreachable while drying; `torn_tip` froze on shallow cuts | `W2-A` | `Thriving -> Stopped -> Drooping -> Browning -> Dead` + continuous `torn_tip` & slow `brown` recovery | **CLOSED** |
| W1 | P2 | `danger.rs:424` unguarded `carcasses.last_mut()` twin crack | `W2-C` | `.filter(|c| c.of == game)` + unit test | **CLOSED** |
| W1 | P2 | `GutState::step` single-tick cascade; `take_dung` no rollback; `MealLedger` no `target_id` check | `W2-A` | Backward `(0..n).rev()` pass + `return_dung()` + `try_record()` | **CLOSED** |
| W2 | P2 | `rushes/main.rs:76` printed `all.beat` for `Kind::Head` | `S2` | `summary_line()` + 2 unit tests | **CLOSED** |
| W2 | P3 | `env.slope`/`shade` NaN, `try_record` finite/residual check, reclaim freeing, `ProvenanceReport` | `S3` | All 4 fixed + 18/18 tests + clippy `-D warnings` | **CLOSED** |
| W3 | P1 | `Wound::step()` idle cleanup silently dropped detached flesh/skin via `crumbs(usize::MAX)` | Final fix | Tracks `dropped_idle: WoundBite` using `crumbs_kg(usize::MAX)`, exposed via `take_dropped()` and drained by `eats_conserved()`; `time` NaN/negative guarded; no-op `eats_conserved()` sets real `remaining_flesh_kg` | **CLOSED** |
| W3 | P2 | `window.rs` fallback printed `"One beat"` when `Kind::Head` had `all.head.is_none()` | Final fix | Explicit `else if all.kind == Kind::Head` branch | **CLOSED** |
| W3 | P2 | `patch_water.rs` `env.rain_m_s`/`stream_in_m_s`/`potential_et_m_s` could pass `INFINITY` into `soil_water` | Final fix | `finite_nonneg` helper (`is_finite()` guard) | **CLOSED** |

**Open P0:** 0  
**Open P1:** 0
