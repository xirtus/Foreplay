# Foreplay Voyager FPS — Clean-Room Tactical FPS/TPS Template (`Tier 0` Scaffold)

A deterministic, **`MPL-2.0`** hybrid First-Person / Third-Person Shooter (FPS/TPS) template powered by **`foreplay-fps`**, matching and surpassing **Voyager: Third-Person Shooter V3** with spring-damped procedural weapon feel, deterministic multi-material ballistics, lag-compensated hit rewind, free-form tactical locomotion, and bit-exact rollback.

> **Zero Binary Asset Duplication:** This Tier 0 scaffold contains pure JSON/Markdown tuning and data schemas only — zero `.uasset`, `.umap`, or heavy media binaries are copied into git.

---

## 1. Architecture Overview

| Subsystem | Module (`foreplay-fps`, `MPL-2.0`) | Key Capabilities |
| :--- | :--- | :--- |
| **FPP/TPP Perspective Rig** | `foreplay_fps::weapon` | `PerspectiveMode` (`FppLock`, `FppToTpp`, `TppLock`, `TppToFppSwitch`), shadow-only head mesh hiding in FPP, TPP camera obstruction clearance checks, stance eye-height interpolation |
| **Procedural Weapon Rig** | `foreplay_fps::weapon` | Spring-damped weapon sway, idle figure-8 breathing + breath-hold, deterministic recoil kick & pitch/yaw recovery, ADS blend, optic magnification/FOV/sensitivity scaling, thermal `HeatStatus`, and live `FeelSpecKnob` export |
| **Deterministic Ballistics** | `foreplay_fps::ballistics` | Parabolic gravity, quadratic air drag, multi-material penetration (`Flesh`, `Metal`, `Concrete`, `Wood`, `Glass`), grazing-angle ricochet, weakspot hitzone multipliers (`Head` 2.5x, `Torso` 1.0x, `Limb` 0.75x, `Vulnerable` 4.0x), and lag-compensated `HitboxHistoryRing` rewind |
| **Tactical Locomotion** | `foreplay_fps::locomotion` | Free-form Q/E lean outside cover with wall-clearance clamping, sprint-to-crouch slide with downhill slope acceleration, analytical `Hurdle`/`Vault`/`Mantle` traversal state machine, directional dash, and ladder climb |
| **Feedback & Rollback** | `foreplay_fps::feedback` | Typed `HitFeedbackEvent` (`Normal`, `Critical`, `Kill`, `Ricochet`) and bit-exact `FpsAgentSnapshot` with FNV-1a state hashing |

---

## 2. Data & Tuning Schema (`fps_tuning.json`)

`fps_tuning.json` provides declarative starter **`FeelSpec`** tuning overrides and presets for:
- **Weapon Presets:** `assault_rifle_holo` (1.5x), `dmr_acog` (4.0x PiP scope), `sniper_8x` (8.0x PiP scope)
- **Ballistic Defaults:** Gravity, aerodynamic drag, hitzone multipliers, and surface penetration/ricochet parameters
- **Tactical Locomotion Tuning:** Free-form lean roll/offset, downhill slide acceleration, vault duration, dash speed/cooldown, and ladder climb speed

---

## 3. Quickstart Verification

```bash
cargo test -p foreplay-fps && cargo clippy -p foreplay-fps --all-targets -- -D warnings
```
