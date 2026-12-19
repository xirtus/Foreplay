# `foreplay-persona` (`MPL-2.0`)

`foreplay-persona` is Foreplay Engine's lean, ECS-native character creation, facial deformation, grooming, skin-optics, garment, and clean-room REA/MetaHuman ingestion crate.

It combines concepts from **UE5 MetaHuman** (layered DNA and pose-dependent rig evaluation) and **`azakhary/humanoit`** (parametric anatomy, strand-to-card hair baking, and 2D-to-3D garment sewing) into a Rust `bevy_ecs` character pipeline.

## Module Overview

| Module | Responsibility |
| :--- | :--- |
| `dna_codec` | Persona's native rig reader/writer and coordinate-space pose conversion (`dna_to_foreplay_pose`, `foreplay_to_dna_pose`). |
| `dna_interchange` | Structural validation for indexed OpenRigLogic DNA files. |
| `rig_eval` | Sparse native solver with 263 raw controls and 808 combined raw and corrective channels. |
| `body_mhr` | Parametric MHR body measurements, extremity profiles, and solver (`PersonaBodyParams`, `PersonaBodySolver`). |
| `identity_morph` | Neutral identity generation from same-topology sculpts with per-vertex regional weights. |
| `face_library` | Three authored face identities on a shared bust and their expression targets. |
| `skin_optics` | Packed 2-byte/vertex skin-optics vertex encoding and WGSL uniforms (`SkinOpticsVertex`, `SkinComplexionParams`, `pack_skin_optics_vertices`). |
| `skin_microdetail` | Offline pore-normal and skin SRMF texture baking for Persona materials. |
| `hair_groom` | Strand grooming, lock clusters, sheen optics, and strand-to-card atlas baking (`StrandToCardBaker`, `HairCardAtlas`). |
| `garment_cloth` | 2D pattern panels, seam edges, drape solver, and bake cache (`PatternPanel2D`, `GarmentDrapeSolver`). |
| `ecs_components` | Bevy 0.20 ECS components (`PersonaLodTier`, `PersonaDirtyFlags`, `PersonaExpressionState`, `PersonaArchetype`, `PersonaToolCommand`) and `evaluate_dirty_personas_system`. |
| `rea_ingest` | Clean-room REA ingestion, budget validation (`ReaBudgetTarget`, `ReaExtractionPlan`), and `ingest_metahuman_dna_bytes`. |

## Reference assets and native rig data

1. **Native rig ingestion.** `ingest_metahuman_dna_bytes` uses the Persona codec to produce a `ReaCharacterSpec`. Use `DnaInterchangeIndex` to inspect the OpenRigLogic layer table and Epic's reader to evaluate official DNA.
2. **Budget verification:** `ReaExtractionPlan::within_budget` enforces bone count (`<= 256` default), packed skin payload (`<= 2` bytes/vertex), and LOD0 triangle/microsecond budgets.
3. **Two-track asset hygiene:** Sources marked `NeedsAssetRemap` keep clean-room rig schemas while remapping proprietary textures/meshes to Fernbank/Foreplay-owned assets; `RejectedEulaViolation` blocks disallowed sources outright.

The [Halloween reference study](halloween-reference.md) records four package inspections, Unreal preview measurements, and pose checks using the MIT-licensed OpenRigLogic library.

The [face library guide](face-library.md) covers the Studio controls, asset provenance, and fixed-camera comparison renders.

## Runtime design

- **Dirty-flag ECS evaluation vs. per-frame `Tick` polling:** `evaluate_dirty_personas_system` skips every entity with `expression_dirty == false`, avoiding idle per-frame Blueprint/AnimNode graph traversal.
- **2-byte/vertex skin optics:** `SkinOpticsVertex` packs melanin, vascular flush, and subsurface weights into 2 bytes per vertex instead of heavyweight multi-texture GBuffer allocations.
- **Sparse expression evaluation.** Evaluates active values into compact `PersonaJointDelta9` transforms, runnable headlessly in `bevy_ecs::World`.
- **LOD-tiered grooming:** Seamless progression from `HeroLod0` strands to `NearLod1` baked hair cards, `CrowdLod2`, and `ImpostorLod3`.
