# Voyager FPS v3 (`VoyagerThirdPersonShooter`) — Schema-First Port Specification

> **Track:** Phase A Priority #2 — Voyager FPS Port (Convergence / Unified Sandbox FPS mode)
> **Source Audit:** [01_feature_audit.md](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/docs/ports/voyager-fps/01_feature_audit.md) (`VoyagerThirdPersonShooter` v3.4.2, UE 5.8, inspected in-place; zero `.uasset`/`.umap` files copied)
> **Runtime Crate:** `crates/foreplay-fps/src/voyager_port.rs` (`MPL-2.0`, zero `unsafe`, `Debug` on all `pub` types)
> **Fixed Simulation Rate:** `120 Hz` (`VOYAGER_SIM_HZ = 120`, `VOYAGER_DT = 1.0 / 120.0`), matching `foreplay-sim` and `UnifiedPlayerController`

---

## 1. Scope & Architecture

This specification defines the clean-room, deterministic Rust runtime contract for the core Voyager FPS v3 combat loop:
1. **Weapons & Firing Cadence (`VoyagerWeaponController`):** 5 firearm archetypes (`Carbine`, `Sidearm`, `MarksmanRifle`, `Shotgun`, `Smg`), semi/burst/auto fire selectors, closed-bolt chambered round (`+1` tactical reload vs. empty reload), progressive recoil patterns with spring-damped recovery, thermal heat, and spread bloom.
2. **Optics & ADS (`VoyagerOpticSpec`):** 5 optic profiles (`IronSights`, `RedDot1x`, `Holo1_5x`, `Acog4x`, `Variable6x`) driving FOV zoom, ADS transition time, dual-render PiP activation, scope sway scaling, sensitivity scaling, and a subtle wide-angle peripheral distortion hint for the render pass.
3. **Ballistics & Hit Confirmation (`VoyagerBallisticSolver`):** Wraps `foreplay_fps::ballistics::{BallisticSolver, HitboxHistoryRing}` for parabolic gravity, quadratic aerodynamic drag, multi-material penetration energy loss, oblique grazing-angle ricochet, weakspot hitzone multipliers, and lag-compensated rewind hit confirmation.
4. **Tactical Stance & Movement (`VoyagerTacticalStance`):** Wraps `foreplay_fps::locomotion::TacticalLocomotion` with continuous free-form lean (`-1.0..=1.0`), sprint-to-crouch slide momentum boost, low-obstacle hurdle/vault/mantle traversal, and stance-dependent recoil/sway/spread multipliers.

All subsystems are pure-data, `serde`-serializable, allocation-light, and bit-exact at `120 Hz` for client prediction and rollback netcode.

---

## 2. Inputs

| Input Struct | Fields | Provenance / Notes |
|---|---|---|
| `VoyagerWeaponInput` | `trigger_held: bool`, `ads_held: bool`, `reload_pressed: bool`, `cycle_fire_mode_pressed: bool`, `stance_modifiers: VoyagerStanceModifiers` | Maps from Voyager `IA_Fire`, `IA_Aim`/`IA_FirstPersonAim`, `IA_Reload`, plus stance multipliers from `VoyagerTacticalStance`. |
| `VoyagerStanceInput` | `move_dir: Vec3`, `sprint_held: bool`, `crouch_pressed: bool`, `jump_pressed: bool`, `dash_pressed: bool`, `lean_axis: f32` (`-1.0..=1.0`), `lean_clearance_left: f32`, `lean_clearance_right: f32`, `ground_normal: Vec3`, `vault_probe: Option<TraversalProbe>` | Upgrades Voyager `IMC_FirstPersonPerspective` + `IMC_Cover` (`LeftLean`/`RightLean`) into continuous free-form lean and sprint-to-slide outside cover. |
| `VoyagerShotOrigin` | `shooter_id: u64`, `muzzle_position: Vec3`, `aim_direction: Vec3`, `tick: u64` | Consumed by `VoyagerBallisticSolver::spawn_shot_projectiles`. |

---

## 3. Typed Events

Processed once per fixed tick (`Vec<VoyagerWeaponEvent>` / `Vec<BallisticEvent>`):

- `VoyagerWeaponEvent::Fired { shot_sequence: u32, pellets: u8, mag_rounds: u16, chambered: bool, recoil_kick_deg: Vec2, spread_deg: f32 }`
- `VoyagerWeaponEvent::DryFire` — emitted on rising trigger edge when chamber and magazine are empty (or while overheated).
- `VoyagerWeaponEvent::ReloadStarted { tactical: bool, duration_s: f32 }`
- `VoyagerWeaponEvent::ReloadCompleted { tactical: bool, mag_rounds: u16, chambered: bool, reserve_ammo: u32 }`
- `VoyagerWeaponEvent::FireModeChanged { mode: VoyagerFireMode }`
- `VoyagerWeaponEvent::Overheated` — emitted when thermal heat reaches `1.0`.
- `VoyagerHitConfirmation` — wraps `RewindHit` / `HitFeedbackEvent` (`Normal`, `Critical`, `Kill`, `Ricochet`) with shooter/target IDs, hitzone, surface material, damage, and confirmed tick.

---

## 4. State & Transitions

### 4.1 Weapon Reload & Chamber State Machine (`VoyagerReloadState`)
- **Closed-bolt chamber model (`supports_chamber_round = true`):**
  - **Ready (`chambered = true`, `mag_rounds = N`):** Firing consumes the chambered round and immediately strips 1 round from the magazine (`if mag_rounds > 0 { mag_rounds -= 1; chambered = true; } else { chambered = false; }`).
  - **Tactical Reload (`+1`):** Triggered when `reload_pressed` and `chambered == true` and `mag_rounds < magazine_capacity` and `reserve_ammo > 0`. Duration = `tactical_reload_s`. On completion: `mag_rounds` refills up to `magazine_capacity` from `reserve_ammo` while `chambered` remains `true` (total loaded = `magazine_capacity + 1`).
  - **Empty Reload:** Triggered when `reload_pressed` and `!chambered` (or auto-triggered/manual when dry) and `reserve_ammo > 0`. Duration = `empty_reload_s` (longer than tactical reload to account for bolt/slide rack). On completion: up to `magazine_capacity` rounds are drawn from `reserve_ammo`; 1 round is immediately chambered (`chambered = true`), leaving `loaded - 1` in the magazine (total loaded = `magazine_capacity`).
  - **Shotgun / Open-chamber variant:** Uses the same chambered-round invariant when `supports_chamber_round = true`, or direct magazine feed when `false`.
- **Reload Cancellation:** Starting a reload cancels any active burst queue; firing is blocked while `Reloading { .. }` is active.

### 4.2 Fire Selector & Cadence (`VoyagerFireMode`)
- **`Semi`:** Fires 1 shot on trigger rising edge (`trigger_held && !prev_trigger_held`) once `fire_cooldown_s <= 0.0`.
- **`Burst`:** Trigger rising edge arms `burst_rounds_remaining = spec.burst_count`. Subsequent ticks fire at `60.0 / rpm` cadence until the burst completes, even if trigger is released early, or until out of ammo / overheated.
- **`Auto`:** Fires continuously while `trigger_held` whenever `fire_cooldown_s <= 0.0`.
- **Cadence Accrual:** `fire_cooldown_s` decrements by `dt`; on shot, `fire_cooldown_s += 60.0 / rpm` (clamped from `0.0`) to preserve exact 120 Hz RPM cadence without frame-rate drift.

### 4.3 Optics & ADS Transition
- `ads_alpha` moves linearly toward `1.0` (if `ads_held && !is_reloading`) or `0.0` at rate `1.0 / (optic.ads_time_s() * stance.ads_speed_multiplier)`.
- Interpolated FOV delegates to `foreplay_fps::weapon::OpticSpec::interpolated_fov_deg(ads_alpha)`.
- Dual-render Picture-in-Picture (`dual_render_pip`) activates when `optic.dual_render_pip() && ads_alpha >= 0.85`.
- `peripheral_distortion_hint` scales with `ads_alpha * optic.peripheral_distortion_hint()` (subtle `0.0..=0.10` lens-edge distortion hint for the render pass).

### 4.4 Tactical Stance & Movement (`VoyagerTacticalStance`)
- **Free-form Lean:** Continuous `lean_axis` in `[-1.0, 1.0]` clamped by `[ -lean_clearance_left, lean_clearance_right ]`, smoothed toward target at `lean_speed`. Produces camera roll (`±14°` default) and lateral eye shift (`±0.35 m` default).
- **Sprint-to-Slide:** Entering crouch while horizontal speed `>= slide_min_entry_speed` applies `slide_entry_boost` and transitions `TacticalLocomotion` into `LocomotionMode::Sliding` with downhill slope acceleration.
- **Low-Obstacle Vault:** `vault_probe` classifies obstacles into `VaultKind::{Hurdle, Vault, Mantle}` via `TraversalProbe::classify()` and executes smoothstep root-motion traversal without teleporting.
- **Stance Multipliers (`VoyagerStanceModifiers`):**
  - Standing: `recoil = 1.00`, `sway = 1.00`, `spread = 1.00`
  - Crouched: `recoil = 0.78`, `sway = 0.75`, `spread = 0.80`
  - Sliding: `recoil = 1.25`, `sway = 1.35`, `spread = 1.45`
  - Sprinting: `recoil = 1.20`, `sway = 1.30`, `spread = 1.50`
  - Traversing / Dashing: `recoil = 1.35`, `sway = 1.50`, `spread = 1.75`
  - Leaning penalty: adds `+0.08 * |lean_alpha|` to sway and `+0.05 * |lean_alpha|` to recoil.

---

## 5. Data Schemas

### 5.1 `VoyagerWeaponArchetype` Profiles

| Archetype | RPM | Mag | Chamber (+1) | Fire Modes | Tac / Empty Reload (s) | Muzzle (m/s) | Base Dmg | Pen Energy | Pellets |
|---|---:|---:|---|---|---:|---:|---:|---:|---:|
| `Carbine` | 720 | 30 | Yes | Auto, Burst(3), Semi | 1.85 / 2.45 | 860 | 32 | 560 | 1 |
| `Sidearm` | 420 | 15 | Yes | Semi | 1.35 / 1.85 | 390 | 28 | 260 | 1 |
| `MarksmanRifle` | 240 | 10 | Yes | Semi | 2.15 / 2.85 | 940 | 68 | 980 | 1 |
| `Shotgun` | 110 | 8 | Yes | Semi | 2.30 / 2.95 | 420 | 16 | 210 | 8 |
| `Smg` | 900 | 32 | Yes | Auto, Burst(3), Semi | 1.55 / 2.10 | 460 | 24 | 310 | 1 |

### 5.2 `VoyagerOpticSpec` Profiles

| Variant | Magnification | Hip / Base ADS FOV (deg) | ADS Time (s) | Dual-Render PiP | Scope Sway Scale | Peripheral Distortion Hint |
|---|---:|---:|---:|---|---:|---:|
| `IronSights` | 1.0x | 90 / 76 | 0.16 | No | 0.75 | 0.00 |
| `RedDot1x` | 1.0x | 90 / 74 | 0.18 | No | 0.68 | 0.015 |
| `Holo1_5x` | 1.5x | 90 / 72 | 0.21 | No | 0.62 | 0.030 |
| `Acog4x` | 4.0x | 90 / 72 | 0.28 | Yes | 0.45 | 0.065 |
| `Variable6x` | 6.0x | 90 / 72 | 0.34 | Yes | 0.35 | 0.095 |

---

## 6. Edge Cases

1. **Zero / Non-finite `dt`:** Ignored (no NaN propagation into springs, cooldowns, or projectile velocity).
2. **Reserve ammo smaller than missing mag rounds:** Reload loads `min(needed, reserve_ammo)`. On empty reload with `reserve_ammo == 1`, that 1 round chambers directly (`chambered = true`, `mag_rounds = 0`).
3. **Reload pressed when already full (`mag == cap && chambered`) or `reserve_ammo == 0`:** No-op; no reload event emitted.
4. **Unsupported fire mode requested:** `set_fire_mode` returns `false` and retains current valid mode; `cycle_fire_mode` wraps across `spec.supported_fire_modes`.
5. **Shotgun pellet determinism:** Pellet cone offsets are generated from a deterministic golden-angle spiral keyed by `(shot_sequence, pellet_idx)` — zero RNG state divergence across rollback replays.
6. **Oblique vs. direct obstacle impact:** Grazing angles `<= SurfaceMaterial::ricochet_max_grazing_deg()` with `ricochets_remaining > 0` deflect with `Ricocheted`; steeper angles evaluate thickness-adjusted penetration energy (`thickness / cos_incidence.max(0.15) * cost_per_meter`), yielding `Penetrated` or `Stopped`.
7. **Wall-clipped lean:** `lean_axis` is clamped to `[-lean_clearance_left, lean_clearance_right]` so players cannot clip cameras through cover.

---

## 7. Track H / Voyager Parity Notes

- **Clean-Room Provenance:** Mirrors Voyager v3.4.2's `WeaponComp`, `BP_WeaponParent`, `AimRecoilEnum`, `HeatStatusEnum`, `WeaponScopeCameraComp`, `BP_ProjectileParent`, `BP_PhysicalMaterialLibrary`, `AC_TraceTraversal`, and `CoverRepositioningTypeEnum` without copying any Blueprint graphs or UE assets.
- **Deliberate Foreplay Upgrades (Audited Gaps in Stock Voyager v3.4.2):**
  - Stock Voyager lacks procedural sway/bloom, multi-wall penetration/drag/ricochet, free-form lean outside cover, sprint-to-crouch slide, and multiplayer netcode (strictly single-player).
  - Foreplay's `voyager_port` implements all of these as deterministic 120 Hz fixed-tick systems backed by `HitboxHistoryRing` lag compensation.
- **Track Isolation:** Voyager FPS port progress is tracked under Phase A Priority #2 / Convergence and does **not** alter Track H Hyper parity accounting (`docs/ports/hyper-gamedev-suite/parity.json`).

---

## 8. Unified Sandbox Integration (`UnifiedPlayerController`)

`voyager_port` is designed to plug directly into `crates/foreplay-fps/src/unified_controller.rs`:
- **Mode Activation:** When `UnifiedPlayerController` is in `CameraMode::VoyagerFPS` (or blending into it via `ModeTransitionBlend`), `GameplayAction::{PrimaryFire, SecondaryFire, Reload, Crouch, Jump, Dash}` map directly to `VoyagerWeaponInput` and `VoyagerStanceInput`.
- **120 Hz Lockstep:** `VOYAGER_SIM_HZ == UNIFIED_SIM_HZ == 120` (`VOYAGER_DT == UNIFIED_DT`), so weapon cadence, recoil springs, ballistic steps, and `HyperFpsArmSolver` run on the exact same tick clock.
- **Camera & Arm Rig Handoff:**
  - `VoyagerWeaponController::current_fov_deg()` overrides the base `90°` `VoyagerFPS` FOV during ADS, while `peripheral_distortion_hint()` feeds the first-person post-process / PiP scope uniform.
  - `VoyagerTacticalStance::camera_roll_deg()`, `lateral_offset_m()`, and `eye_height_m()` compose with `PerspectiveRig` and `HyperFpsArmSolver` without momentum discontinuity on `Hyper3P <-> VoyagerFPS <-> HeroicFlight` swaps.
- **Rollback & Hit Confirmation:** `VoyagerBallisticSolver` shares `HitboxHistoryRing` with server-side lag compensation, enabling multiplayer PvP/co-op inside the unified sandbox.
