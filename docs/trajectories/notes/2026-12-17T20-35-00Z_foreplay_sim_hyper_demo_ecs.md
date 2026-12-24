# 2026-12-17T20-35-00Z_foreplay_sim_hyper_demo_ecs

- **Timestamp:** `2026-12-17T20:35:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-bevy-ecs-gameplay-sim`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo clippy -p foreplay-sim --tests --no-deps -- -D warnings && CARGO_INCREMENTAL=0 cargo test -p foreplay-sim hyper_demo -- --nocapture && CARGO_INCREMENTAL=0 cargo test -p foreplay-sim` (repaired=True)

## Task
Design and implement crates/foreplay-sim/src/hyper_demo.rs (exported as pub mod hyper_demo in lib.rs) as a pure-Rust bevy_ecs 0.20.1 headless simulation for the Hyper Demo adventure loop (CaveMenu/Quinn/Manny, forest pond + deer ecosystem, monster boss combat, gathering + crafting, and 10,000-tick benchmark/determinism tests).

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-sim (bevy_ecs 0.20.1, MPL-2.0, zero wgpu/windowing deps)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect foreplay-sim primitives (ids, clock, events, inventory, crafting, combat_defense, vitals, fernbank_encounter, HYPER_SPEC.md) and foreplay_rpg::WeaponDrawState before designing the schema-first ECS layout.
**Action:**
```
read_file(crates/foreplay-sim/src/{lib,ids,clock,events,inventory,crafting,combat_defense,vitals,fernbank_encounter}.rs, docs/ports/hyper-gamedev-suite/HYPER_SPEC.md)
```
**Observation:**
```
Identified reusable CraftingQueue/step_crafting, SimInventory/process_inventory_commands, SurvivalMeters/step_survival_vitals, WeaponCombatState/DefenseState/resolve_attack_hit, SimHasher, and WeaponDrawState.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Follow AGENTS.md schema-first rule by documenting the HyperDemo Adventure Loop contract in HYPER_SPEC.md, then write hyper_demo.rs with a genuine bevy_ecs World + Schedule and export pub mod hyper_demo in lib.rs.
**Action:**
```
edit_file(docs/ports/hyper-gamedev-suite/HYPER_SPEC.md) && write_file(crates/foreplay-sim/src/hyper_demo.rs) && edit_file(crates/foreplay-sim/src/lib.rs)
```
**Observation:**
```
Created HyperDemoWorld ECS host, DemoPhase/HeroKind, PondSite/DeerActor ecosystem, MonsterBoss/PlayerCombatState, GatherSpot/CraftingStation, and 5 unit tests.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Compile and run hyper_demo tests to surface Bevy 0.20 system parameter limits and Mut<T> deref borrow errors.
**Action:**
```
CARGO_INCREMENTAL=0 cargo test -p foreplay-sim hyper_demo -- --nocapture
```
**Observation:**
```
Failed with E0599 (step_player_input_system exceeded Bevy's 16-param tuple limit) and E0502 (Mut<DeerActor> / Mut<MonsterBoss> simultaneous &mut and field reads).
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Split Input handling into step_player_combat_input_system and step_player_interact_input_system, deduplicate melee/bow helpers between ECS and imperative World APIs, and hoist copy fields out of Mut<T> before mutable calls.
**Action:**
```
edit_file(crates/foreplay-sim/src/hyper_demo.rs) && CARGO_INCREMENTAL=0 cargo test -p foreplay-sim hyper_demo -- --nocapture
```
**Observation:**
```
Compiled cleanly with 0 warnings; 4/5 tests passed (10k benchmark at 33,449-34,824 ticks/s); big_monster_combat failed because at 14m bow range the boss already entered Windup->Charge before tick 60, and step 4 dropped guard 1 tick before MeleeSlam active frame.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Update boss test assertions to verify Patrol->Chasing->Windup->Charge and keep guard held through MeleeSlam impact; add 6th unit test for attack-scare fleeing, gather respawn, standard block, and OutOfArrows; optimize Schedule from 15 to 10 systems with zero-alloc step_input and fix clippy lints.
**Action:**
```
edit_file(crates/foreplay-sim/src/hyper_demo.rs) && CARGO_INCREMENTAL=0 cargo clippy -p foreplay-sim --tests --no-deps -- -D warnings && CARGO_INCREMENTAL=0 cargo test -p foreplay-sim hyper_demo -- --nocapture && CARGO_INCREMENTAL=0 cargo test -p foreplay-sim
```
**Observation:**
```
Clippy passed with 0 errors/warnings; hyper_demo tests passed 6/6 (10k benchmark 24,624-26,073 ticks/s, digest 0x306f74315010fd1c); full foreplay-sim suite passed 72/72 unit tests + convergence_perf_gate + throughput.
```

## Verifier Notes
6/6 hyper_demo tests and all 72 foreplay-sim unit tests + 2 integration perf/throughput tests passed after final edit with zero warnings.
