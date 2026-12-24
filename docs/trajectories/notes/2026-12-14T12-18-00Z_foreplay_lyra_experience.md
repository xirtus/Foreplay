# 2026-12-14T12-18-00Z_foreplay_lyra_experience

- **Timestamp:** `2026-12-14T12:17:02Z`
- **Teacher:** `google/gemini-4-antigravity` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-foreplay-core-lyra`
- **Verifier:** `PASS` via `cargo test -p foreplay-core && cargo clippy -p foreplay-core --all-targets -- -D warnings` (repaired=True)

## Task
Audit UE5 LyraStarterGame, write Stage A+C audit report, implement modular ExperienceDefinition/GameFeaturePlugin registry, PawnData/InputTagConfig routing, and weighted CameraModeStack in foreplay-core::experience, and create Tier-0 templates/lyra-modular-shooter.

## Context
Repo: /Users/xmacbookm5/Projects/sexlife/Foreplay, crate: foreplay-core (MPL-2.0, edition 2024, bevy_ecs 0.20)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect Foreplay workspace conventions (foreplay-core, foreplay-ir, existing Stage A/C audits) and audit LyraStarterGame (.uproject, Config/*.ini, Source/LyraGame, Plugins/GameFeatures) read-only.
**Action:**
```
python3 scripts/ue_extract.py "/Users/xmacbookm5/Documents/Unreal Projects/LyraStarterGame" --out docs/ports/lyra-starter-game/ue_extract.json && read_file(LyraExperienceDefinition.h, LyraExperienceManagerComponent.cpp, LyraPawnData.h, LyraInputConfig.h, LyraHeroComponent.cpp, LyraCameraMode.cpp, ShooterCore/TopDownArena/ShooterExplorer)
```
**Observation:**
```
Extracted 99 config tags, 482 C++ files (244 classes), 2967 Content files (1817.78 MB) + 5841 GameFeature files (218.86 MB). Observed UE5 C++ gaps: leaked GameFeatures, #if WITH_EDITOR-only refcounting, unimplemented RemoveAdditionalInputConfig, and inverted CameraModeStack::GetBlendInfo() reading .Last().
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Design foreplay-core::experience around pure-data specs + Bevy 0.20 ECS components so GameFeatureActions mutate World deterministically and unwind strictly FILO via ExperienceActivationReceipt, with mid-activation rollback and analytical CameraModeStack curve inversion.
**Action:**
```
write_file(crates/foreplay-core/src/experience.rs) && edit_file(crates/foreplay-core/src/lib.rs) && cargo test -p foreplay-core
```
**Observation:**
```
error[E0596]: cannot borrow `*router` as mutable, as it is behind a `&` reference on world.get::<InputTagRouter>(hero) in experience::tests.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Switch test queries to world.get_mut::<InputTagRouter>(hero), add explicit mid-activation rollback guard test and CameraBlendFunction roundtrip inversion test, and re-run test + clippy -D warnings.
**Action:**
```
edit_file(crates/foreplay-core/src/experience.rs) && cargo test -p foreplay-core && cargo clippy -p foreplay-core --all-targets -- -D warnings
```
**Observation:**
```
test result: ok. 59 passed; 0 failed; clippy passed with 0 warnings; cargo check --workspace exited 0.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Write Stage A+C feature audit report and Tier-0 modular shooter template (JSON + README) with zero .uasset copies, then validate JSON and re-verify foreplay-core.
**Action:**
```
write_file(docs/ports/lyra-starter-game/01_feature_audit.md, templates/lyra-modular-shooter/lyra_experience.json, templates/lyra-modular-shooter/README.md) && python3 -m json.tool ... && cargo test -p foreplay-core && cargo clippy -p foreplay-core --all-targets -- -D warnings
```
**Observation:**
```
All JSON valid, zero .uasset/.umap files in Foreplay targets, 59 tests pass, clippy -D warnings clean.
```

## Verifier Notes
59 passed, 0 failed; clippy -D warnings exited 0 after final edit; cargo check --workspace exited 0.
