# Foreplay Ultimate Character — Locomotion, Parkour, Grapple, Swim & Aerial/Armor Template (`Tier 0` Scaffold)

A deterministic, **`MPL-2.0`** traversal, aquatic, aerial, and armored vehicle template built atop **`foreplay-physics::{parkour_climb, aerial_armor}`**, unifying UE4 `UltimateCharacter`'s 12-state climbing/vaulting/combat patterns with Foreplay's clean-room curved-wall climbing, grapple pendulum winch, 3D underwater diving, dual-mode flight (`Heroic Flight` / `ModernRPG`), and tracked tank dynamics.

> **Zero Binary Asset Duplication:** This Tier 0 scaffold contains pure JSON/Markdown locomotion, traversal, flight, tank, camera, and hero-archetype specifications only — zero `.uasset`, `.umap`, or `3.19 GB` Paragon/InfinityBlade heavy media binaries are copied into Git.

---

## 1. Architecture Overview

| Subsystem | Crate (`MPL-2.0`) | Key Capabilities |
| :--- | :--- | :--- |
| **Free-Climbing & Parkour** | `foreplay-physics::parkour_climb::FreeClimbController` | Multi-ray chest/head/foot/side + downward ledge-lip solver, curved-wall shimmy, inner/outer 90° corner wrap transitions, stamina-gated climb leaps, and clearance-checked ledge top-out mantles |
| **Grapple Pendulum & Winch** | `foreplay-physics::parkour_climb::GrapplePendulumSolver` | Constraint-enforced taut rope pendulum, active reel-in winch impulse, tangential air pump, and momentum-preserving detach launch |
| **3D Swimming & Buoyancy** | `foreplay-physics::parkour_climb::SwimController` | Surface tread vs. 3D pitch/yaw underwater dive propulsion, neutral-depth buoyancy trim, quadratic water drag, and head-submersion oxygen/hypoxia pool |
| **Heroic & Fixed-Wing Flight** | `foreplay-physics::aerial_armor::AerialFlightController` | Dual-mode VTOL hover-to-supersonic (`Mach >= 1.0` sonic boom edge trigger) + fixed-wing AoA lift/drag/stall polar, coordinated bank-turn roll/yaw, afterburner boost, and `FeelSpecKnob` export |
| **Tracked Tank Dynamics** | `foreplay-physics::aerial_armor::TrackedTankDynamics` | Dual-track differential torque steering (neutral pivot spin + moving turn), cannon fire hull recoil + suspension pitch/roll rock, and gyro-stabilized turret/barrel elevation solver |

---

## 2. Declarative Schema (`character_locomotion.json`)

[character_locomotion.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/ultimate-character/character_locomotion.json) captures:
- **`FreeClimbController` (`ClimbFeelSpec`):** Stamina, climb/shimmy/leap speeds, standoff, corner wrap & mantle durations, and all `12` `EClimbingState` / `6` `EJumpingState` / `3` `ELandMode` presets.
- **`GrapplePendulumSolver` (`GrappleFeelSpec`):** Max cable reach, winch reel speed/pull, swing pump, and detach momentum launch scaling.
- **`SwimController` (`SwimFeelSpec`):** Surface tread vs. 3D dive acceleration, neutral buoyancy trim, and oxygen drain/regen/hypoxia parameters.
- **`AerialFlightController` (`FlightFeelSpec`) & `TrackedTankDynamics` (`TankFeelSpec`):** `HeroicHover`, `ModernRPG` supersonic jet polar curves, and tracked battle tank steering/recoil/gyro turret parameters.
- **Character Archetypes, Camera & Combat Rules:** `Mannequin`, `Kwang`, `Narbash`, `TwinBlast`, `Wraith` hero presets, `T_PlayerCamera_Struct` / `T_CameraSpringArm_Struct` defaults, directional `EBlockTypes`, `Stun_Struct`, and `11` physical surface hit multipliers (`Water`, `Wood`, `Flesh`, `Glass`, `Stone`, `Metal`, `Head`, `Body`, `Hand`, `Leg`, `Rubber`).

---

## 3. Quickstart Verification

```bash
cargo test -p foreplay-physics && cargo clippy -p foreplay-physics --all-targets -- -D warnings
```
