# 2026-12-18T11-28-00Z_oxide_mst_combat_ui_bridge

- **Timestamp:** `2026-12-18T11:28:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-egui-survival-ui`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo test -p foreplay-player --lib oxide_mst::combat_ui && CARGO_INCREMENTAL=0 cargo check -p foreplay-player --bin foreplay-player` (repaired=True)

## Task
Implement crates/foreplay-player/src/oxide_mst/combat_ui.rs (#![forbid(unsafe_code)], MPL-2.0, zero Unreal/Hyper trademarks) providing 6x6 Jigsaw Inventory, 8-sector Radial Building Wheel, Fishing/Farming/Oxide Network Lobby UI, and Creature Combat & Elemental Status Bridge with unit tests without modifying oxide_mst_view.rs.

## Context
Repo: fp-engine, crate: foreplay-player (egui 0.36, oxide-mst v0.1.0, bevy_math 0.20.1, edition 2024)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect foreplay-player module wiring, oxide-mst v0.1.0 APIs (JigsawContainer, HookedMinigameState, FarmPlot, LocalSessionDirectory, TargetLockState), egui 0.36 idioms, and fernbank_brand audit rules before designing combat_ui.rs.
**Action:**
```
read_file(foreplay-player/Cargo.toml, lib.rs, fernbank_brand.rs, oxide-mst inventory/fishing/farming/abilities/multiplayer)
```
**Observation:**
```
Verified oxide_mst::TargetLockState, HookedMinigameState, JigsawContainer, FarmPlot, PlotSize, FishBehavior, and LocalSessionDirectory can be bridged directly without duplicating simulation schemas; noted oxide_mst module does not yet exist in lib.rs and egui 0.36 requires clearing TexturesDelta.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Create oxide_mst/mod.rs, register pub mod oxide_mst in lib.rs, and implement combat_ui.rs covering JigsawGrid/JigsawItem (6x6, multi-cell footprints, R rotation, drag/click move/swap, auto_pack), RadialBuildWheel/BuildCategory (8 clockwise sectors from 12 o'clock), FishingMinigame, FarmPlotState, LobbyPanelState ('Oxide Network'), and CombatStatusState/ElementalStatus (0.22s parry -> stagger, 0.35s dodge i-frames, 20m target lock, Burn/Frost/Shock/Poison ticks).
**Action:**
```
write_file(oxide_mst/mod.rs, oxide_mst/combat_ui.rs) + edit_file(lib.rs) && CARGO_INCREMENTAL=0 cargo test -p foreplay-player --lib oxide_mst::combat_ui
```
**Observation:**
```
Initial compile failed with E0503 mutable/immutable borrow conflict on self.drag.origin_* while mutating self.item_mut(held_uid).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Copy origin coordinates into local variables before calling self.item_mut(held_uid) and re-run unit tests.
**Action:**
```
edit_file(combat_ui.rs) && CARGO_INCREMENTAL=0 cargo test -p foreplay-player --lib oxide_mst::combat_ui
```
**Observation:**
```
3/5 tests passed; 2 failed: (1) epaint 0.36 TexturesDelta drop assertion panicked without out.textures_delta.clear(), and (2) include_str! trademark check scanned its own #[cfg(test)] forbidden-token literal list.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Call out.textures_delta.clear() in headless egui smoke test, restrict raw source trademark audit to non-test production code before #[cfg(test)], expand tests for stacking/swap/oxide_mst sync and fishing tension snap/lobby filter, and verify both lib tests and bin check.
**Action:**
```
edit_file(combat_ui.rs) && CARGO_INCREMENTAL=0 cargo test -p foreplay-player --lib oxide_mst::combat_ui && CARGO_INCREMENTAL=0 cargo check -p foreplay-player --bin foreplay-player
```
**Observation:**
```
test result: ok. 7 passed; 0 failed; 0 warnings in combat_ui.rs; bin foreplay-player check passed cleanly with oxide_mst_view.rs untouched.
```

## Verifier Notes
All 7 combat_ui tests pass with zero warnings in combat_ui.rs; oxide_mst_view.rs remains untouched for Wave 2.
