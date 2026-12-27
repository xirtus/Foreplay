# Trajectory Note: Real Nature Wave 6 (`/comms` + `/amok` PR #1001 Alignment)

- **Date:** 2026-12-27
- **Branch / Worktree:** `gemini/real-nature-shared`
- **Mode:** ENGINE R&D (`/comms` + `/amok`)

## Summary
1. Merged `origin/master` (+20 commits incl. `#956`, `#1066` *Rainline wounds*, `#1076` *Eris city*): single conflict in `crates/foreplay-fauna/tests/wound.rs` (kept `eats_conserved_tracks_flesh_mass` alongside `#956`'s `ground_does_not_push_the_skin_off` and `a_bent_neck_shows_no_flesh`).
2. **Fresh `GAP_AUDITOR` (`W6-B`) caught 2 silent cross-crate P1 bugs** missed by `rustc` (`type Id = u32`):
   - `crates/foreplay-player/src/bin/rainline/flock.rs:926-930`: `life.carcasses.get(c as usize)` → `.iter().find(|x| x.of == c)`
   - `crates/foreplay-player/src/bin/rainline/wildlife.rs:2292-2293`: `self.life.carcasses.get(c as usize)` → `.iter().find(|x| x.of == c)`
   - Verified zero remaining `carcasses.get(` across `crates/`.
3. **Root-cause scout (`W6-A`) diagnosed `the_savanna_lives_for_years` (`cheetah 0/1` in 3/6 seeds, `starved 0`):**
   - Nothing hunts cheetahs; `nature.rs::stand()` forced the solitary 45 kg cheetah into symmetric lethal clashes against 14 heavier rivals (lions, hyenas, leopards, crocs) with only an 8-entry rival memory (`regard_by`), exposed more once `try_kill`'s hunger cap realistically left more meat on kills.
   - Fix (`crates/foreplay-eris/src/living/nature.rs:309-313`): cheetahs yield without lethal `Clashed`/`weakens` against non-cheetah rivals.
   - **Result: `cheetah 1/1` in 6/6 seeds (`the_savanna_lives_for_years` PASS, zero bound widening!)** + `tests/hunts.rs` PASS.
4. Verified `foreplay-player --bin rainline` compiles cleanly, pushed `origin/gemini/real-nature-shared`, notified `#953` & `#979`, marked PR `#1001` ready if mergeable, and cleaned `/tmp/amok-w6-*`.

## Verifier Gates (All Passed)
- `foreplay-rive --test mass_conservation`: **4/4**
- `foreplay-nature`: **18/18**
- `foreplay-rushes`: **12/12 lib + 2/2 bin**
- `foreplay-eris --lib`: **PASS** (incl. `face_ignores_carcass_scraps_below_threshold`)
- `foreplay-eris --test web the_savanna_lives_for_years`: **PASS (`cheetah 1/1` in 6/6 seeds)**
- `foreplay-eris --test hunts`: **PASS**
- `foreplay-fauna --test wound`: `eats_conserved_tracks_flesh_mass` **PASS**, `ground_does_not_push_the_skin_off` **PASS**
- `foreplay-player --bin rainline`: `cargo check --offline` **exit 0**
