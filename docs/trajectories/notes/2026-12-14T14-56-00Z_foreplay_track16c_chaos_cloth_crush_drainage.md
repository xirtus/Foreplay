# 2026-12-14T14-56-00Z_foreplay_track16c_chaos_cloth_crush_drainage

- **Timestamp:** `2026-12-14T14:56:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-foreplay-physics`
- **Verifier:** `PASS` via `cargo test -p foreplay-physics && cargo clippy -p foreplay-physics --all-targets -- -D warnings` (repaired=True)

## Task
Track 16C: Audit UE 5.9 Chaos Destruction & ChaosCloth plus `j3games/raingame` & `spider-city` sources, then implement deterministic `MPL-2.0` `StrainDestructionGraph`, `CoachworkCrushRig`, `XpbdClothMesh` (with LRA tethers, dihedral bending, aerodynamics & capsule/sphere colliders), `PendulumWebTether`, and `StormDrainageGrid` / `TireHydroplaneState` in `foreplay-physics::destruction_cloth_crush` with `>= 15` unit tests and 0 clippy warnings.

## Context
Repo: `xirtus/Foreplay`, crate: `foreplay-physics` (`MPL-2.0`, edition 2024, `missing_debug_implementations`, `clippy -D warnings`, `0 unsafe`, `0 todo!()`)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audit UE 5.9 Chaos clustering/strain/cloth headers, `j3games` `raingame` crush/fracture/bumpers/drainage files, `spider-city` `Player.js`/`WebLine.js`, and existing `foreplay-physics` exports so new symbols avoid glob name collisions.
**Action:**
```text
read_file(crates/foreplay-physics/src/{lib.rs,chaos_fracture.rs}, UE_5.9 Chaos headers, raingame/{crush,fracture,bumpers,mobility,pavement,wet,waterfield}.js, spider-city/Player.js)
```
**Observation:**
```text
Verified UE 5.9 uses FRigidClustering + TConnectivityEdge + FindIslandsInChildren across FGeometryCollectionPhysicsProxy/FClusterUnionPhysicsProxy, Chaos::Softs XPBD spring/bending/FXPBDLongRangeConstraints + FVelocityAndPressureField, raingame uses 4-corner+6-flank elasto-plastic crush + priority-flood drainage, and spider-city uses unilateral sphere projection; zero symbol collisions with existing foreplay-physics exports.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Write Stage A/C audit report `docs/ports/ue59-chaos-and-raingame/01_feature_audit.md` and implement all five physics subsystems plus 19 deterministic unit tests in `crates/foreplay-physics/src/destruction_cloth_crush.rs`, re-exported in `lib.rs`.
**Action:**
```text
write_file(01_feature_audit.md) && write_file(destruction_cloth_crush.rs) && edit_file(lib.rs) && cargo test -p foreplay-physics && cargo clippy -p foreplay-physics --all-targets -- -D warnings
```
**Observation:**
```text
All 126 foreplay-physics tests passed (19 in destruction_cloth_crush); clippy -D warnings failed on doc_lazy_continuation (+ shear at line start) and too_many_arguments (8/7) on XpbdClothMesh::new_cape_grid.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Introduce `CapeGridConfig` struct to bring `XpbdClothMesh::new_cape_grid` down to 2 parameters, replace private 9-arg helper with `IslandBuildContext` (removing `#[allow]`), and reword doc comment line to eliminate `clippy::doc_lazy_continuation`.
**Action:**
```text
edit_file(crates/foreplay-physics/src/destruction_cloth_crush.rs) && cargo test -p foreplay-physics && cargo clippy -p foreplay-physics --all-targets -- -D warnings
```
**Observation:**
```text
126 passed, 0 failed in foreplay-physics (19 tests in destruction_cloth_crush); clippy --all-targets -- -D warnings exited 0 with 0 warnings.
```

## Verifier Notes
126 passed (19 new in `destruction_cloth_crush::tests`), 0 failed; 0 clippy warnings under `-D warnings`; `#![forbid(unsafe_code)]` and 0 `todo!()`.
