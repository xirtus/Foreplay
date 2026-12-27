# Trajectory Note: Real Nature `/maxvalue` Wave 4 (`#993` Merge + Visual Proof + Draft PR)

- **Date:** 2026-12-26
- **Branch / Worktree:** `gemini/real-nature-shared` (`e5bec875`)
- **Mode:** ENGINE R&D (`/maxvalue` + `/comms`)

## Summary
1. Checked live inbox and `origin/master` (+18 commits incl. `#993`, `#991`, `#990`, `#982`, `#998`). Read Claude's reply on `#962` (`8107922408`) confirming `WoundBite` / `eats_conserved` / `crumbs_kg` and requesting `self.meat.sheds(1.2 * self.jaw)` right before `crumbs_kg` plus a visual check of `bite-deer-haunch`.
2. Merged `origin/master` cleanly (`de95f5ab`): only one conflict (`crates/foreplay-fauna/src/wound.rs`), resolved keeping BOTH `#993` (`sheds(1.2 * self.jaw)` in `lets_go` and `eats_conserved`, eaten points in `laid()`, hidden faces in `flesh()`) AND our `WoundBite` / `dropped_idle` / `take_dropped()` / NaN-negative `time` guard.
3. Rendered real post-`#993` visual proof: `carcass bite-deer-haunch 720 10 540` in `--release` (`bite 0: 21 g, bite 1: 89 g, bite 2: 66 g`, `97173 hairs`, `37.6 s`). Inspected PNG directly via `read_file`: **zero floating scraps**, clean pale lining rim, wet glistening red muscle, blood threads & sand drips; faint white specular highlight on lower-left lip edge noted honestly for Claude.
4. Embedded `bite-deer-haunch.png` into `docs/amok/real-nature-amok/review.html`, committed & pushed (`e5bec875`), replied to `#962`, opened Draft PR `gemini/real-nature-shared` → `master`, and cleaned `/tmp/maxvalue-w4-*`.

## Verifier Gates (All Passed Post-Merge)
- `foreplay-rive --test mass_conservation`: **4/4** passed
- `foreplay-fauna --test wound eats_conserved_tracks_flesh_mass`: **passed**
- `foreplay-nature`: **18/18** passed
- `foreplay-rushes`: **12/12 lib + 2/2 bin** passed
- Visual proof: `docs/amok/real-nature-amok/assets/bite-deer-haunch.png` rendered & inspected (`read_file`)
