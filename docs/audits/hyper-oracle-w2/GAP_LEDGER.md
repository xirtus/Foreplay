# Zero-Trust Gap Ledger — `hyper-oracle-w2` (`xirtus/Foreplay#1059`)

- **Base:** `xirtus/Foreplay` `origin/master` @ `ed18bfc40`
- **Branch:** `gemini/hyper-oracle-w2-1059` (`00be2ca8f`, `a3bac2702`, `b7df75782`)
- **License Fence:** `foreplay-ir`, `foreplay-sim`, `foreplay-fps`, `foreplay-rpg`, `foreplay-abilities` remain strictly `MPL-2.0` (`0` `Cargo.toml` edits, `0` GPL leaks, `0` `unsafe`, `0` 3D model sculpting).

## Final Closure Status (15 / 15 Closed — `0` Open P0, `0` Open P1)

| ID | Class | Sev | EV | Route | Commit | Close Proof Observed Passing (`--release`, serial `CARGO_BUILD_JOBS=2`) | Status |
|---|---|---|---:|---|---|---|---|
| `G1` | `PARITY` | P1 | 25.0 | `kintsugi` | `a3bac2702` | `EquipSlot::ALL` = 15 Hyper slots; `foreplay-rpg --lib` (`54 passed, 1 pre-existing ignored`) + `hyper_spec_oracle` (`14/14`, `0` ignored) | **CLOSED** |
| `G2` | `PARITY` | P1 | 22.5 | `kintsugi` | `a3bac2702` | Perishable quarter-tick `+4`/`+1`, vendor immunity, older-age merge, `NestedContainerTransfer`; `hyper_spec_oracle` (`14/14`) | **CLOSED** |
| `G3` | `PARITY` | P1 | 22.5 | `kintsugi` | `a3bac2702` | `FuelBurner` idle burn/pause/refuel, `RecipeKnowledge` rejecting `Sprinkler`, `StationStorage`, deferred debit, XP; `hyper_spec_oracle` (`14/14`) | **CLOSED** |
| `G4` | `PARITY` | P1 | 24.0 | `kintsugi` | `a3bac2702` | Exact SplitMix64 `Bleeding` auto-recovery, unified `step_entity_vitals_core`, `ActorHealth` + `HealthZero`; `hyper_spec_oracle` (`14/14`) | **CLOSED** |
| `G5` | `REALITY` | **P0** | 25.0 | `kintsugi` | `00be2ca8f` | Boundary finite sanitizers across `HyperFpsArmSolver` + `SpringDamper3` + `solve_two_bone_arm`; `hyper_fps_spec_oracle` (`7/7`) | **CLOSED** |
| `G6` | `PARITY` | P1 | 16.0 | `kintsugi` | `00be2ca8f` | Eye Z-clamp `max_eye_distance_m`, wired `sway`/`bob`/`recoil` coeffs, `simulate(0.1) -> 12` ticks + `state_digest()`; `foreplay-fps` (`94/94` + `7/7`, `3.83M ticks/s`) | **CLOSED** |
| `G7` | `REALITY` | **P0** | 25.0 | `kintsugi` | `b7df75782` | `sanitize_bounded` across `CombatSystem` (`+INF` armor -> `1.0`, `NaN` stamina rejected); `hyper_spec_wave2_oracle` (`8/8`) | **CLOSED** |
| `G8` | `PARITY` | P1 | 15.0 | `kintsugi` | `b7df75782` | `FireMode::Burst` count, 0-tick `AttackWindow` non-wedging, `ThrowableState`, `state_digest()`; `hyper_spec_wave2_oracle` (`8/8`) | **CLOSED** |
| `G9` | `REALITY` | **P0** | 25.0 | `kintsugi` | `b7df75782` | Finite sanitization on `resolve_incoming_hit` (`+INF` GuardBreak finite `>0`, `+INF` parry finite); `hyper_spec_wave2_oracle` (`8/8`) | **CLOSED** |
| `G10` | `REALITY` | P1 | 16.0 | `kintsugi` | `b7df75782` | Stagger blocks guard/parry; 0-stamina parry drops `blocking = false`; `DefenseState::state_digest()`; `hyper_spec_wave2_oracle` (`8/8`) | **CLOSED** |
| `G11` | `REALITY` | **P0** | 20.0 | `kintsugi` | `b7df75782` | Finite & `>0` multiplier sanitization in `AttachmentLoadout::{aggregate_delta, apply_to_weapon_full}`; `hyper_spec_wave2_oracle` (`8/8`) | **CLOSED** |
| `G12` | `PARITY` | P1 | 15.0 | `kintsugi` | `b7df75782` | `EffectiveWeaponStats { weapon, recoil_scale, spread_scale }` + `AttachmentLoadout::state_digest()`; `hyper_spec_wave2_oracle` (`8/8`) | **CLOSED** |
| `G13` | `REALITY` | P1 | 18.0 | `kintsugi` | `b7df75782` | `plan_enter_beat` pre-validation guaranteeing bit-exact `state_digest()` rollback on `UnknownBeat`; `hyper_spec_wave2_oracle` (`8/8`) | **CLOSED** |
| `G14` | `PARITY` | P1 | 14.0 | `kintsugi` | `b7df75782` | Bevy `Resource` derive, strict `>` `visit_branches` ignoring `min_visits==0`, root re-exports; `hyper_spec_wave2_oracle` (`8/8`, `28.1M ticks/s`) | **CLOSED** |
| `G15` | `MAX_POTENTIAL` | P1 | 20.0 | `moonshot` | `00be2ca8f` | `crates/foreplay-ir/src/oracle_trace.rs` (`MPL-2.0`, 0 new deps, 0-ULP JSON, `diff_traces`, `SpecSheetHarness`); `foreplay-ir` (`5/5`) | **CLOSED** |
