# 2026-12-16T17-20-00Z_hyper_survival_world_module

- **Timestamp:** `2026-12-16T17:20:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-foreplay-world-ingestion`
- **Verifier:** `PASS` via `rustc --edition 2024 --test -D warnings -W missing-debug-implementations crates/foreplay-player/src/hyper_survival_world.rs -o /tmp/test_hsw && /tmp/test_hsw && rm -f /tmp/test_hsw` (repaired=True)

## Task
Inspect Map_Save_WorldPartition (3723 actors), Map_Save_Cave_Blockout (39 actors), LI_HyperVillage_Example (18 actors), LI_HyperVillage_02_Example (18 actors), and Map_GDS-C_Showcase (326 actors) in port_mounts/port-archives/hyper-gamedev-suite/scene/world.json and implement standalone pure-std crates/foreplay-player/src/hyper_survival_world.rs with UE-cm-to-Foreplay-meter transform conversion, embedded fallback, and standalone rustc unit tests.

## Context
Repo: deluxeSoftware/fp-engine, Crate: foreplay-player, File: crates/foreplay-player/src/hyper_survival_world.rs (MPL-2.0, pure std, zero external deps)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspected world.json schema, hyper.rs coordinate basis ([UE.Y * 0.01, UE.Z * 0.01, -UE.X * 0.01]), Frame::follow chain composition, and mesh-bounds.json (centered BasicShapes/Cube 1000001 vs corner-origined SM_Cube 7172) before designing the pure-std parser.
**Action:**
```
Inspected world.json maps (8873, 8872, 1904, 1903, 1907, 9446), hyper.rs, hyper/session/transfer.rs, hyper/session/village.rs, and mesh-bounds.json via python3 and read_file.
```
**Observation:**
```
Verified exact counts and layout: Map_Save_WorldPartition has 3723 actors (3580 BP_ChangeColor_Box_C: 3260 PCG at Z=0 and 320 manual at Z=556.67cm; 64 LandscapeStreamingProxy; 64 WorldPartitionHLOD; 1 WorldPartitionMiniMap [-1024..1024]m; 1 BP_PlayerStart_TransferPlayerToLevel_C with Spawn Tag='WorldPartition'; 1 BP_TransferPlayerToLevel_Base_C). Map_Save_Cave_Blockout has 39 actors (2 starts, 1 return gate, 4 Wooden_Log pickups, 3 info points, 3 color boxes, 13 StaticMeshActor walls/floor/plinths/panels). LI_HyperVillage_Example/02 have 18 actors each (16 StaticMeshActors) placed via LI_Level_Instance_Manager in Showcase at [-46.8325, 4.72, 135.1387] m.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Noticed JSON keys in world.json are alphabetically sorted so `actors` precedes `name`/`id` on map objects; used a two-pass JsonCursor that scans map metadata and byte spans first (<15ms) and selectively parses target maps without heap bloat on bulk actor fields.
**Action:**
```
Created crates/foreplay-player/src/hyper_survival_world.rs and ran rustc --edition 2024 --test -D warnings -W missing-debug-implementations.
```
**Observation:**
```
Initial compile caught two minor warnings/type errors (unused mut on File::open, &f32 deref in test, and unused Bool inner field in JsonVal).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Fixed unused mut and test closure deref, wired JsonVal::as_bool into bounds validity checking, and ensured parse_actor parses fields safely even if fields precedes class in hand-authored JSON.
**Action:**
```
Applied edit_file patches to hyper_survival_world.rs and re-ran rustc --edition 2024 --test -D warnings -W missing-debug-implementations crates/foreplay-player/src/hyper_survival_world.rs -o /tmp/test_hsw && /tmp/test_hsw && rm -f /tmp/test_hsw.
```
**Observation:**
```
test result: ok. 5 passed; 0 failed; 0 ignored; finished in 0.19s (including live parse & exact assertions on mounted 16.8 MB world.json).
```

## Verifier Notes
All 5 unit and mounted-world integration tests passed with 0 warnings after final edit.
