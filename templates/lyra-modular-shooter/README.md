# Foreplay Lyra Modular Shooter — Clean-Room Experience & GameFeature Template (`Tier 0` Scaffold)

A deterministic, **`MPL-2.0`** modular shooter & multi-experience template powered by **`foreplay-core::experience`** (`bevy_ecs` `0.20`), bringing Epic **Lyra Starter Game**'s `ExperienceDefinition`, `GameFeaturePlugin` dependency DAG, `PawnData` + `InputTagConfig`, and weighted `CameraModeStack` into Foreplay—with transactional rollback, cross-platform plugin refcounting, and strict FILO teardown.

> **Zero Binary Asset Duplication:** This Tier 0 scaffold contains pure JSON/Markdown schemas and tuning definitions only — zero `.uasset`, `.umap`, or proprietary binary assets are copied into git.

---

## 1. Architecture Overview

| Subsystem | Module (`foreplay-core::experience`, `MPL-2.0`) | Key Capabilities |
| :--- | :--- | :--- |
| **Experience & GameFeature Registry** | `ExperienceManager`, `GameFeatureRegistry`, `ExperienceDefinition`, `ExperienceActionSet`, `GameFeaturePlugin` | Topological plugin dependency sorting (`ShooterExplorer -> ShooterCore`), cycle detection, refcounted shared-plugin lifecycle, late-spawned entity hydration, transactional mid-activation rollback, and strict FILO deactivation via `ExperienceActivationReceipt` |
| **Declarative Feature Actions** | `GameFeatureAction` | `InjectComponents`, `GrantAbilitySet`, `BindInputTagConfig`, `RegisterWidgetLayout`, and `RegisterCameraMode` tracked by handle for non-destructive undo |
| **`PawnData` & `InputTagConfig`** | `PawnData`, `InputTagConfig`, `InputTagRouter`, `GameplayTag` | `InputAction -> GameplayTag` routing for native movement/camera actions and `OnInputTriggered` / `WhileInputActive` / `OnSpawn` abilities, with handle-keyed dynamic overlay unbinding |
| **Weighted `CameraModeStack`** | `CameraModeStack`, `CameraModeSpec`, `CameraModeView`, `CameraBlendFunction` | Smoothly interpolates `fov_deg`, `pivot_offset`, and `arm_length` across `ThirdPersonOffset`, `FirstPersonAds`, `TopDownArena`, and `DeathOrbit`, preserving mid-blend interruption weights, culling occluded lower layers at `weight >= 1.0`, and exporting `FeelSpecKnob`s |

---

## 2. Declarative Schema (`lyra_experience.json`)

[lyra_experience.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/lyra-modular-shooter/lyra_experience.json) defines:
- **Camera Mode Presets:** `CM_ThirdPerson`, `CM_FirstPersonADS`, `CM_TopDownArena`, and `CM_DeathOrbit` plus live `feel_spec_overrides`.
- **PawnData Archetypes:** `HeroData_Shooter` and `HeroData_Arena` mapping `IA_*` actions onto hierarchical `InputTag.*` paths.
- **GameFeature Plugins & Experiences:** `ShooterCore`, `ShooterExplorer` (depending on `ShooterCore`), and `TopDownArena` wired into `B_ShooterGame_Elimination`, `B_ShooterExplorer`, and `B_TopDownArena`, plus shared `LAS_ShooterGame_StandardHUD`.

---

## 3. Quickstart Verification

```bash
cargo test -p foreplay-core && cargo clippy -p foreplay-core --all-targets -- -D warnings
```
