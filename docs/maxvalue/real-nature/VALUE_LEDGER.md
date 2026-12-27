# MaxValue Value Ledger — Real Nature Wave

**Slug:** `real-nature`  
**Worktree:** `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine-work/gemini-real-nature-shared` (`gemini/real-nature-shared`, base `origin/master` `99906d74`)  
**EV Formula:** `EV = (User_Impact × Ecosystem_Unlock × Ship_Probability) / Critical_Path_Cost`  
**Stop Bar:** `EV ≥ 10`  
**Final Wave 2 GAP_AUDITOR Verdict:** **`PASS`** (**0 P0 / 0 P1**)

## Completed Receipts (Waves 0–2)

| Wave | ID | Scope | Key Files | Verification Receipt | Status |
| --- | --- | --- | --- | --- | --- |
| 0 | `RN-00` | Shared contract crate `foreplay-nature` (`provenance`, `bite`, `patch_water`, `gut`, `measure`) + handoff doc | `crates/foreplay-nature/`, `docs/design/real-nature-wave.md` | 5/5 tests, clippy `-D warnings` clean | **DONE** |
| 1 | `RN-01` | `foreplay-rive` `Meat::eat_kg` idempotency fix, single-pass `crumbs_kg`, `Grain::with_tear_scale`, `Rive`/`Sheet` mass helpers | `crates/foreplay-rive/src/{meat,sheet}.rs`, `tests/mass_conservation.rs` | 17/17 tests (`mass_conservation` 4, `meat` 3, `rive` 10), 0 warnings in edited code | **DONE** |
| 1 | `RN-02` | `foreplay-rushes` `Kind::Head` reusing `FeedingHeadSpots`, `head::solve`, `rough()` OOB fix, `report.rs` skeleton | `crates/foreplay-rushes/src/{marks,head,measure,report,lib}.rs` | 11/11 tests, 0 warnings in owned files | **DONE** |
| 1 | `RN-03` | `foreplay-flora` `GrassPose::with_sward` (manual `Default` with `height_scale: 1.0`), droop bend, torn-tip geometry/tint | `crates/foreplay-flora/src/grass.rs` | 6/6 `grass::tests` (re-verified post-W2 against updated `foreplay-nature`) | **DONE** |
| 1 | `RN-04` | `foreplay-eris` stable `Act::Carcass(c.of)`, hunger-capped `try_kill`, unified `CARCASS_OFFER_MEAT`, `Why::SalmonRun`, `fold.rs` `noticed` | `crates/foreplay-eris/src/living/{animal,nature,life,fold}.rs` | 25/25 unit tests, 0 warnings in owned files | **DONE** |
| 1 | `RN-05` | `foreplay-fauna` moving `innards()` on `salmon`, 5 `dolphin` plans, and `whale::BLUE` (adult & calf) | `crates/foreplay-fauna/src/{salmon,dolphin,whale}.rs`, `tests/marine_innards.rs` | 4/4 `marine_innards` tests, 0 warnings in owned files | **DONE** |
| 2 | `W2-A` | Closed P1 #2–#5 & P2 #7–#9 in `foreplay-nature` (`SceneGate` intervals, `FeedingQueue` dedup+`release()`, NaN/`GroundMap` guards, `Drooping` drying state + `torn_tip`/`brown` recovery, backward `GutState::step` + `return_dung`, `MealLedger::try_record`) | `crates/foreplay-nature/src/{bite,patch_water,gut,measure}.rs`, `tests/shared_contracts.rs` | 13/13 tests, clippy `--all-targets -D warnings` 0 warnings | **DONE** |
| 2 | `W2-B` | Closed P1 #1 in `foreplay-rushes` (`report.html` feeding-head facts/charts/table, `window.rs` `Kind::Head` radio + hint) | `crates/foreplay-rushes/src/{report.html,report.rs,window.rs}` | 12/12 tests, clippy clean, `--features app` builds, JS DOM smoke test pass | **DONE** |
| 2 | `W2-C` | Closed P2 #6 twin crack in `foreplay-eris` (`danger.rs:424` `.filter(|c| c.of == game)` + test) | `crates/foreplay-eris/src/living/danger.rs` | 26/26 unit tests, 0 warnings in `danger.rs` | **DONE** |
| 2 | `W2-D` (`RN-06`) | Wired `eat_kg`, `crumbs_kg`, `remaining_kg`, `Grain::with_tear_scale`, `MealLedger`, and `FLESH_TEAR_RESISTANCE_SCALE` into `haunch.rs` | `crates/foreplay-fauna/examples/carcass/haunch.rs` | `cargo check -p foreplay-fauna --example carcass` exit 0, 0 warnings in `haunch.rs` | **DONE** |

## Residual Candidates & Re-Scored Stop Decision

| ID | Candidate | Status / Blocker |
| --- | --- | --- |
| `RN-07` | Wire `foreplay-nature::FeedingQueue` into `foreplay-eris` carcass feeding | Unlocked (`P1 #3` closed); requires adding `foreplay-nature` to `foreplay-eris` `[dependencies]` + design sign-off on pride dominance/pushing UX |
| `RN-12` | Wire `PatchField` + `GrassPose::with_sward` into live GPU `flora_forest` viewer | Unlocked; best run alongside real visual screenshot capture |
| `RN-08` | Eagle chicks, nest, bill-to-bill `HandOver`, mouse tear (~35 pieces) | Parked — awaiting measured eagle nest clip / rights check |
| `RN-09` | Neptune river + Ombre blood + bear catching/eating sockeye salmon | Parked — requires standalone clear-river visual test before bear enters |
| `RN-10` | Real third-party reference clips measured via Rushes | Parked — human action / rights boundary (never committed to repo) |
| `RN-11` | `Soft` / `swim::soft::BELLY` secondary slosh on swimmers | Parked — cross-crate bone changes across `foreplay-motion` + `foreplay-fauna` |
| `P2/P3` | `rushes/main.rs:76` CLI line prints `all.beat` for `Kind::Head`; `window.rs:496` wording; `patch_water.rs` `env.slope`/`shade` NaN guard; `bite.rs` `try_record` finite check; `measure.rs` separate tolerance vs citation + lower-target reclaim | Low-severity nits (below `EV ≥ 10` solo wave bar; bundle with next edit to each file) |
