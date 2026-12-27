# Trajectory Note: Real Nature `/comms` + AMOK Wave 3

- **Date:** 2026-12-26
- **Branch / Worktree:** `gemini/real-nature-shared` at `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine-work/gemini-real-nature-shared`
- **Mode:** ENGINE R&D (`/comms` + `/amok`)

## Summary
1. **`/comms` sync & comparison:**
   - Ran `scripts/fresh.sh`, merged `origin/master` (39 commits incl. `#960` `Wound`, `#971`, `#973`, `#978`, `#980` `handover.py`) with **zero merge conflicts**.
   - Pushed `origin/gemini/real-nature-shared` and answered Claude's `#889` inbox item (`8107087302`) plus posted `#980`-envelope updates to `#979` (Engine news + comparison), `#962` (`Wound` + `MealLedger`), and `#953` (`Eris` `animal.rs` overlap).
2. **AMOK Wave 3 (`S1`–`S4` parallel disjoint slices):**
   - `S1`: `Wound::eats_conserved` + `WoundBite` + `flesh_remaining_kg` using `eat_kg`/`crumbs_kg`.
   - `S2`: `foreplay-rushes/src/main.rs` `summary_line()` + `window.rs` feeding-head guidance.
   - `S3`: `foreplay-nature` residual P3 closures (`env.slope`/`shade` NaN guard, `MealLedger::try_record` finite/residual guard, `FeedingQueue::claim` reclaim freeing, `GutSpec::provenance_report`) + real `AMOK_DUMP=1` JSON telemetry.
   - `S4`: `marine_innards.rs` exact hull containment on `salmon` & `whale::BLUE` (adult & calf) + real mesh silhouette/organ dump (0 violations).
3. **Fresh Wave 3 `GAP_AUDITOR` catch & repair (`repaired: true`):**
   - Caught `[P1]` `Wound::step()` idle cleanup silently calling `crumbs(usize::MAX)` without recording dropped mass, plus `[P2]` `window.rs` fallback printing `"One beat"` for empty `Kind::Head` and `[P2]` `patch_water.rs` `INFINITY` propagation in `rain_m_s`/`stream_in_m_s`/`potential_et_m_s`.
   - Fixed all three cleanly: added `dropped_idle` accumulation + `take_dropped()` + `time` finite/non-negative guard + real `remaining_flesh_kg` on no-op `eats_conserved()`; updated `tests/wound.rs` to assert `remaining_flesh_kg` on no-op calls and explicitly test 26 idle ticks + `take_dropped()`.
4. **Standalone HTML Review:** Generated `docs/amok/real-nature-amok/review.html` embedding 4 real telemetry-generated SVGs (`ryegrass-drought.svg`, `dolphin-whale-gut.svg`, `cow-mouth-kernel.svg`, `marine-innards.svg`).

## Verifier Gates (All Passed)
- `foreplay-nature`: **18/18** passed, `clippy --all-targets -D warnings` clean
- `foreplay-rushes`: **12/12 lib + 2/2 bin** passed, `--features app` compiles cleanly
- `foreplay-fauna --test wound`: **2/2** passed (`any_animal_tears_anywhere` + `eats_conserved_tracks_flesh_mass` incl. idle cleanup)
- `foreplay-fauna --test marine_innards`: **5/5** passed (0 hull violations)
- `foreplay-rive`: **17/17** passed (post-Wave 1)
- `foreplay-flora --lib grass::tests`: **6/6** passed (post-Wave 2)
- `foreplay-eris --lib`: **26/26** passed (post-Wave 2)
