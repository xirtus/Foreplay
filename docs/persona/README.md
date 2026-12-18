# `foreplay-persona` (`MPL-2.0`)

`foreplay-persona` is Foreplay Engine's lean, ECS-native character creation, facial deformation, grooming, skin-optics, garment, and clean-room REA/MetaHuman ingestion crate.

It combines and upgrades concepts from **UE5 MetaHuman** (`RigLogic` DNA Gen 2 v5, 263→808 PSD) and **`azakhary/humanoit`** (Apache-2.0 MHR parametric body, strand-to-card hair baking, 2-byte/vertex Separable SSS skin optics, 2D-to-3D garment sewing) into a single zero-`unsafe`, `bevy_ecs` 0.20 data-oriented crate.

## Module Overview

| Module | Responsibility |
| :--- | :--- |
| `dna_codec` | Clean-room DNA Gen 2 (v5) binary reader/writer and coordinate-space pose conversion (`dna_to_foreplay_pose`, `foreplay_to_dna_pose`). |
| `rig_eval` | Sparse 263 raw expression → 808 PSD solver (`PersonaRigSolver`, `PersonaRigOutput`, `PersonaJointDelta9`). |
| `body_mhr` | Parametric MHR body measurements, extremity profiles, and solver (`PersonaBodyParams`, `PersonaBodySolver`). |
| `skin_optics` | Packed 2-byte/vertex skin-optics vertex encoding and WGSL uniforms (`SkinOpticsVertex`, `SkinComplexionParams`, `pack_skin_optics_vertices`). |
| `hair_groom` | Strand grooming, lock clusters, sheen optics, and strand-to-card atlas baking (`StrandToCardBaker`, `HairCardAtlas`). |
| `garment_cloth` | 2D pattern panels, seam edges, drape solver, and bake cache (`PatternPanel2D`, `GarmentDrapeSolver`). |
| `ecs_components` | Bevy 0.20 ECS components (`PersonaLodTier`, `PersonaDirtyFlags`, `PersonaExpressionState`, `PersonaArchetype`, `PersonaToolCommand`) and `evaluate_dirty_personas_system`. |
| `rea_ingest` | Clean-room REA ingestion, budget validation (`ReaBudgetTarget`, `ReaExtractionPlan`), and `ingest_metahuman_dna_bytes`. |

## Clean-Room REA / MetaHuman Ingestion

1. **Schema-only extraction:** `ingest_metahuman_dna_bytes` parses DNA Gen 2 binary headers and layers via `DnaReader` to produce a `ReaCharacterSpec` without copying any Epic C++ `RigLogic` or Blueprint runtime code.
2. **Budget verification:** `ReaExtractionPlan::within_budget` enforces bone count (`<= 256` default), packed skin payload (`<= 2` bytes/vertex), and LOD0 triangle/microsecond budgets.
3. **Two-track asset hygiene:** Sources marked `NeedsAssetRemap` keep clean-room rig schemas while remapping proprietary textures/meshes to Fernbank/Foreplay-owned assets; `RejectedEulaViolation` blocks disallowed sources outright.

## Why It Outperforms UE MetaHuman

- **Dirty-flag ECS evaluation vs. per-frame `Tick` polling:** `evaluate_dirty_personas_system` skips every entity with `expression_dirty == false`, avoiding idle per-frame Blueprint/AnimNode graph traversal.
- **2-byte/vertex skin optics:** `SkinOpticsVertex` packs melanin, vascular flush, and subsurface weights into 2 bytes per vertex instead of heavyweight multi-texture GBuffer allocations.
- **Sparse 263→808 PSD evaluation:** Evaluates only active expression/PSD entries into compact `PersonaJointDelta9` transforms, runnable headlessly in `bevy_ecs::World` at high tick rates.
- **LOD-tiered grooming:** Seamless progression from `HeroLod0` strands to `NearLod1` baked hair cards, `CrowdLod2`, and `ImpostorLod3`.
