# Trajectory Note: Real Nature Shared Contracts (`foreplay-nature`)

- **Date:** 2026-12-26
- **Branch / Worktree:** `gemini/real-nature-shared` at `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine-work/gemini-real-nature-shared` (base `origin/master` `99906d74`)
- **Mode:** ENGINE R&D
- **Goal:** Plan and scaffold the four shared parts and per-thread contracts for the "Next wave: real nature" brief without disturbing the dirty `fp-engine` workspace or competing WIP worktrees.

## Step-by-Step Reasoning

1. **Workspace alignment:** Audited `/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine` (`2dd2d2f3`, ~75 modified files) and found it predated `foreplay-fauna`, `foreplay-rive`, `foreplay-ground`, `foreplay-ombre`, `foreplay-rushes`, and `foreplay-eris`. Found those crates in newer `origin/master` (`99906d74`) and created a clean worktree (`gemini/real-nature-shared`).
2. **Existing-work audit & seam isolation:** Inspected `foreplay-rive` (`Sheet`, `Rive`, `Blood`, `Meat`), `foreplay-ground` (`GroundMap`, `Cell`, `Tile`), `foreplay-wetness`, `foreplay-soil`, `foreplay-flora` (`GrassSpecies`, single global `Env.wetness`), `foreplay-fauna` (`organs.rs`, `soft.rs`, `examples/carcass/haunch.rs`, unattached `innards()` on `dolphin`/`whale`/`salmon`), `foreplay-ombre`, `foreplay-rushes` (`Kind::{Bird, Swimmer}`, no feeding-head kind), `foreplay-eris`, and unmerged `foreplay-work/gemini-contact-event-contract`.
3. **Architecture choice:** Rejected duplicating `GroundMap` or adding a parallel `ContactEvent`, and rejected editing actively owned crates prematurely. Created one standalone MPL-2.0 contract crate `crates/foreplay-nature` depending only on `bevy_math` and `foreplay-ground`, with `#![forbid(unsafe_code)]`, plus `docs/design/real-nature-wave.md` mapping all 9 threads and Week 1 scope.
4. **Verification & repairs:**
   - First `cargo test --offline -p foreplay-nature` run: compiled cleanly; 4/5 passed, `cow_grazes_grass_and_returns_dung_to_ground` failed on `receipt.torn_tip_fraction > 0.5` because the mean across the `3σ` Gaussian disk is lower than the peak weight. Updated the test to assert positive mean torn tip plus peak cell torn tip > edge cell; then centered the bite on cell `(16, 16)` at `(1.65, 1.65)` so peak weight == `1.0`. (`repaired: true`)
   - First `cargo clippy --offline -p foreplay-nature --all-targets -- -D warnings` run flagged `clippy::too_many_arguments` on `BiteReceipt::conserved` (8 args) and `clippy::result_unit_err` on `FeedingQueue::claim`. Replaced with `.with_torn_tip(...)` builder method and typed `ClaimOutcome::{Claimed, Displaced(u32), Denied}`. (`repaired: true`)

## Verifier Gate

- **Command:** `cargo test --offline -p foreplay-nature && cargo clippy --offline -p foreplay-nature --all-targets -- -D warnings`
- **Passed:** `true` (5/5 integration tests passed, 0 warnings, exit code 0)
