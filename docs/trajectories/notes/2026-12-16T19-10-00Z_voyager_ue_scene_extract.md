# 2026-12-16T19-10-00Z_voyager_ue_scene_extract

- **Timestamp:** `2026-12-16T19:10:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `ue5-asset-extraction`
- **Verifier:** `PASS` via `python3 scripts/ue_extract_voyager_scene.py --verify` (repaired=True)

## Task
Extract real VoyagerThirdPersonShooter UE5 StaticMeshes (.fpm), SkeletalMeshes (.fpa), and all 22 .umap worlds (world.json in Foreplay Y-up meters) into port_mounts/port-archives/voyager-fps/scene/ without editing crates/.

## Context
Repo: deluxeSoftware/fp-engine; scripts/ue_surface_mesh.py, scripts/ue_actor_mount.py, scripts/ue_extract_fluidflux_scene.py; source UE5 v1013 project.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Build foreplay-surface-codec and probe Voyager StaticMesh and SkeletalMesh parsing against existing ue_surface_mesh and ue_actor_mount.
**Action:**
```
cargo build --release --manifest-path scripts/ue_surface_codec/Cargo.toml && python3 probe over 436 StaticMeshes and 99 SkeletalMeshes
```
**Observation:**
```
434/436 StaticMeshes passed (2 failed sparse_geometry in PolygonGroups); 63/99 SkeletalMeshes passed initially (31 failed boolean in tail, 2 attribute_layout, 1 array_count, 1 sparse_geometry, 1 material_slots).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Diagnose UE 1013 binary layout differences: FSkeletalMaterial FMeshUVChannelInfo is 24 bytes instead of 28 bytes, Vertices has up to 195 morph-target attributes, PolygonGroups can have unused holes, SK_AssaultRifle has unskinned receiver vertices, and _UCX meshes omit UVs.
**Action:**
```
Inspect raw tail bytes, MeshDescription attributes, and FObjectImport FName::Number on failing meshes and maps.
```
**Observation:**
```
Confirmed 24-byte UVChannelInfo aligns 100% of FSkeletalMaterial records, root-bone weight (65535,) handles unskinned weapon vertices, and reading FName::Number (<7i) from FObjectImport recovers all numbered /Game/ references (SM_NYC_Sidewalks_Straight_3, SM_Hallway_Floor_600, etc.).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Write scripts/ue_extract_voyager_scene.py (GPL-3.0-only) using Foreplay Y-up meter conjugation [UE.Y*0.01, UE.Z*0.01, -UE.X*0.01], execute full extraction, and run offline --verify.
**Action:**
```
python3 scripts/ue_extract_voyager_scene.py && python3 scripts/ue_extract_voyager_scene.py --verify
```
**Observation:**
```
436/436 StaticMeshes (.fpm), 99/99 SkeletalMeshes (.fpa: 89 FPSKIN01, 10 FPSKIN02), and 22/22 .umaps (4,688 actors, 251 spawners, 79 destructibles, 335 lights, 308 ISM instances) extracted and verified with 0 errors.
```

## Verifier Notes
All 436 .fpm pass ue_surface_mesh.validate_mesh, all 99 .fpa pass validate_fpa, and all 22 .umaps / 4,688 actors / 3,925 parts / 308 ISM instances / 178 skeletal parts pass schema and integrity checks.
