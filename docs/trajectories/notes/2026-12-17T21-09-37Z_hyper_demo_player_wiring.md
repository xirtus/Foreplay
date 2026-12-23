# 2026-12-17T21-09-37Z_hyper_demo_player_wiring

- **Timestamp:** `2026-12-17T21:09:37Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-game-engine`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo check -p foreplay-player --bin foreplay-player && CARGO_INCREMENTAL=0 cargo test -p foreplay-sim --lib hyper_demo && CARGO_INCREMENTAL=0 cargo test -p foreplay-player --bin foreplay-player hyper_demo && CARGO_INCREMENTAL=0 cargo test -p foreplay-player --bin foreplay-player hyper_preferences && CARGO_INCREMENTAL=0 cargo test -p foreplay-player --bin foreplay-player hyper_widgets && RUST_MIN_STACK=8388608 ./target/debug/deps/foreplay_player-bb78cbafaf6df024 fernbank_live_combat_parry_gather_and_voyager_fire_gated_from_hyper` (repaired=True)

## Task
Wire foreplay_sim::hyper_demo::HyperDemoWorld into foreplay-player (hyper_view, hyper_draw, hyper_residents, hyper_widgets) with live 120Hz controls, Doe herd + pond + Ruin Behemoth boss + gather/craft/loot 3D rendering, and Demo HUD.

## Context
Repo: deluxeSoftware/fp-engine, crates: foreplay-player, foreplay-sim (MPL-2.0)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit pre-existing compile blockers in hyper_view.rs and hyper_widgets.rs (`hyper::world_position` module path, `FontFamily::Name`, and closure borrow conflicts inside `View::paint`), plus inspect exact `HyperDemoWorld` API (`step_input` instead of `step_120hz`, `MonsterState::MeleeSlam`, `MonsterAttackKind::Charge`).
**Action:**
```
edit_file(crates/foreplay-player/src/hyper_view.rs, crates/foreplay-player/src/hyper_widgets.rs)
```
**Observation:**
```
Fixed pre-existing bin compile blockers cleanly.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Extract shared Doe procedural leg-IK helper `pose_deer_limbs` in hyper_trail_ride.rs, add fallback `HyperActor::<Doe>::herd_rig` in hyper_deer.rs when no ragdoll exhibit node is present, and add instanced `demo_deer` GPU palettes & behavior-driven grazing/drinking/alert/fleeing animation in hyper_residents.rs.
**Action:**
```
edit_file(crates/foreplay-player/src/hyper_trail_ride.rs, hyper_deer.rs, hyper_residents.rs, hyper_actor.rs)
```
**Observation:**
```
Doe herd rendering integrated with zero duplicated leg-IK math and exhibit guard `doe_is_exhibit`.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Add `HyperDemoSceneSnapshot` and lazy `AssetProfile::Hyper`-only `FernbankWorldPropsPass` (`demo_props`) in hyper_draw.rs to render PondSite water disk + stone rim, scaled articulated Ruin Behemoth with pulsing ground telegraph rings and poise reactivity, 8 GatherSpots, Workbench/Campfire stations, Arrows, and BossLootDrops.
**Action:**
```
edit_file(crates/foreplay-player/src/hyper_draw.rs)
```
**Observation:**
```
Caught and fixed duplicated `#[cfg(test)]` match, missing `material_kind::GENERATIVE` constant (`GENERIC_PBR`), and unused `poise_ratio` warning.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Add `DemoHudState`/`DemoBossHud` + `Widgets::demo_hud` in hyper_widgets.rs (top-center boss HP/stagger bar + victory banner and bottom-left hero/resource/prompt status pill) and wire `HyperDemoWorld` (`Box<HyperDemoWorld>`) into `View::new`, `profile`, `ensure_showcase`, `(Play, 0)`, `input`, `click`, `simulate`, and `paint` in hyper_view.rs.
**Action:**
```
edit_file(crates/foreplay-player/src/hyper_widgets.rs, hyper_view.rs) && cargo check -p foreplay-player --bin foreplay-player
```
**Observation:**
```
First build flagged unclosed `impl Widgets`, missing `DefenseState::is_guarding` (fixed to `.blocking`), duplicate `fernbank_live_gameplay`, and `paint` borrow conflict; fixed cleanly and `cargo check` passed.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Add live Metal GPU tests in hyper_view.rs. Initial 2 MiB test worker thread overflowed in `naga::valid::Validator::validate_block_impl` (also observed on untouched camera tests) and simultaneous `melee_strike` + `guard_held` tick skipped `raise_guard`; moved test GPU threads to 8 MiB stack, stepped ticks between melee & guard, and verified non-empty pixel readback.
**Action:**
```
cargo test -p foreplay-player --bin foreplay-player hyper_demo -- --nocapture && cargo test -p foreplay-sim --lib hyper_demo && cargo test -p foreplay-player --bin foreplay-player hyper_preferences && cargo test -p foreplay-player --bin foreplay-player hyper_widgets
```
**Observation:**
```
All hyper_demo (2 bin + 6 sim), hyper_preferences (1), hyper_widgets (6 pass, 1 ignored), and asset_profile fernbank override tests passed; fernbank_live_combat_parry_gather_and_voyager_fire_gated_from_hyper passed under RUST_MIN_STACK=8388608.
```

## Verifier Notes
2/2 bin hyper_demo tests, 6/6 foreplay-sim hyper_demo tests, 1/1 hyper_preferences, 6/6 hyper_widgets (1 ignored), 1/1 fernbank_profile_resolves_override_then_falls_back passed. GPU tests using Land shader validation require 8 MiB stack in debug builds due to wgpu/naga Validator::validate_block_impl stack frame size.
