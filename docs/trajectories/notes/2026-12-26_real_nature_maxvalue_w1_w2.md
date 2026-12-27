# Trajectory Note: Real Nature `/maxvalue` Waves 1 & 2

- **Date:** 2026-12-26
- **Branch / Worktree:** `gemini/real-nature-shared` at `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine-work/gemini-real-nature-shared` (base `origin/master` `99906d74`)
- **Mode:** ENGINE R&D (`/maxvalue` autonomous loop)
- **Outcome:** Completed Wave 1 (5 disjoint crates) + fresh `GAP_AUDITOR` #1 (`HOLD_P1`: 0 P0 / 5 P1 / 8 P2) + Wave 2 (4 disjoint workers closing all 5 P1s, P2 #6–#9, and unlocked `RN-06` `haunch.rs`) + fresh `GAP_AUDITOR` #2 (**`PASS`**, 0 P0 / 0 P1).

## Key Findings & Repairs
1. **Wave 1 scouts caught real bugs before coding:** `Meat::eat` double-count/idempotency bug (`foreplay-rive`), `rough()` out-of-bounds Bird fallback for 6-spot `Kind::Head` (`foreplay-rushes`), `#[derive(Default)]` trap on `GrassPose.height_scale` (`foreplay-flora`), shifting `Act::Carcass(i)` index across hourly `retain` + `try_kill` overeat + empty-pond `Why::SalmonRun` + `fold.rs` lost `noticed` (`foreplay-eris`), and hollow swimmers lacking `innards()` (`foreplay-fauna`).
2. **Fresh `GAP_AUDITOR` #1 caught 5 real P1s + 1 twin crack:** `report.html` printing `"0.0 pictures in one beat"` and missing `Kind::Head` in `window.rs`; 14/17 zero-tolerance point `SceneGate`s; `FeedingQueue::claim` double-claim leak and missing `release()`; NaN/negative/`GroundMap` mismatch gaps across `foreplay-nature`; `PlantHealth::Drooping` unreachable while drying + frozen `torn_tip`; unguarded `danger.rs:424` `carcasses.last_mut()`.
3. **Wave 2 repaired every P1 + P2 #6–#9 and wired `RN-06` (`haunch.rs`):** Replaced hardcoded `1060.0e3` density and stale `piece` snapshot with `MealLedger`, `eat_kg`, `crumbs_kg`, `remaining_kg`, `Grain::with_tear_scale`, and printed `FLESH_TEAR_RESISTANCE_SCALE`.

## Verifier Gates (All Passed)
- `foreplay-nature`: 13/13 tests pass, `clippy --all-targets -D warnings` clean
- `foreplay-rive`: 17/17 tests pass (`mass_conservation` 4, `meat` 3, `rive` 10), 0 warnings in edited code
- `foreplay-rushes`: 12/12 tests pass, clippy clean, `--features app` builds cleanly, `report.html` JS mock-DOM smoke test pass
- `foreplay-flora`: 6/6 `grass::tests` pass (re-verified cross-crate post-Wave 2)
- `foreplay-eris`: 26/26 unit tests pass, 0 warnings in owned files
- `foreplay-fauna`: 4/4 `marine_innards` tests pass + `cargo check -p foreplay-fauna --example carcass` exit 0 (0 warnings in `haunch.rs`)
- Fresh `GAP_AUDITOR` #2: **`PASS`** (0 P0 / 0 P1)
