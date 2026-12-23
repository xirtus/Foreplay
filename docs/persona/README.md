# `foreplay-persona` (`MPL-2.0`)

`foreplay-persona` is Foreplay Engine's lean, ECS-native character creation, facial deformation, grooming, skin-optics, garment, and clean-room REA reference-character ingestion crate.

It combines concepts from the **reference character format** (layered DNA and pose-dependent rig evaluation) and **`azakhary/humanoit`** (parametric anatomy, strand-to-card hair baking, and 2D-to-3D garment sewing) into a Rust `bevy_ecs` character pipeline.

Product naming and trademark policy: [branding-and-trademark-scrub.md](branding-and-trademark-scrub.md). GPL release asset/license audit: [super-persona-release-clearance.md](super-persona-release-clearance.md).

## Module Overview

**Super Persona** is the program specification for the full Rust rewrite and replacement of the commercial-software character authoring stack. Start with [the Super Persona specification](super-persona.md) and [gap audit](super-persona-gap-audit.md). The initial `super-persona` crate provides a versioned `SuperPersonaProject` summary/CLI over the clean-room stack; it is a foundation, not a claim of full replacement or visual parity.


| Module | Responsibility |
| :--- | :--- |
| `dna_codec` | Persona's native rig reader/writer and coordinate-space pose conversion (`dna_to_foreplay_pose`, `foreplay_to_dna_pose`). |
| `dna_interchange` | Structural validation for indexed OpenRigLogic DNA files. |
| `dna_v28` | Clean-room indexed DNA 2.8 metadata and raw-behavior decoder: descriptor, definition names/LOD mappings/joint hierarchy/neutral transforms, full geometry payloads (positions/UVs/normals/layouts/faces/skin weights/blend targets), `bhvr`, RBF, twist/swing and joint-behavior metadata. |
| `dna_v28_eval` | Evaluates decoded DNA 2.8 RBF, PSD, animated-map and joint stages (Euler face, quaternion body + twist/swing), verified stage-by-stage against OpenRigLogic. |
| `dna_v28_skin` | FK + linear-blend skinning from decoded neutral transforms and evaluator joint outputs; neutral/blink/smile/jaw-open face skinning is within ~6e-7 m of the OpenRigLogic pose oracle. |
| `dna_v28_runtime` | Owned `DnaV28Character` runtime adapter: `from_bytes`, `evaluate`, `skin`/`skin_neutral`, and `evaluate_persona_output` mapping to legacy `PersonaRigOutput` (PSD zero-padded to 808, metre-converted translation deltas). |
| `dna_v28_ecs` | Bevy ECS bridge for v2.8: `DnaV28Rig { Arc<DnaV28Character> }` plus dirty-only `evaluate_dirty_dna_v28_personas_system`, driven by `PersonaExpressionState`/`PersonaLodTier` and writing `PersonaRigOutput`. |
| `rig_eval` | Sparse native solver with 263 raw controls and 808 combined raw and corrective channels. |
| `body_mhr` | Parametric MHR body measurements, extremity profiles, and solver (`PersonaBodyParams`, `PersonaBodySolver`). |
| `body_controls` | Canonical 128-control body registry (proportions, age, build, breast, glute, hip, calf, hand, foot, MetaHuman-shaped measurements), 27-value absolute measurement table and `to_measurements`/`from_measurements` converter, units/ranges/defaults, linked/independent symmetry and a deterministic evaluated geometry path. See [body-controls.md](body-controls.md). |
| `identity_morph` | Neutral identity generation from same-topology sculpts with per-vertex regional weights. |
| `face_library` | Three authored face identities on a shared bust and their expression targets. |
| `skin_optics` | Packed 2-byte/vertex skin-optics vertex encoding and WGSL uniforms (`SkinOpticsVertex`, `SkinComplexionParams`, `pack_skin_optics_vertices`). |
| `skin_microdetail` | Offline pore-normal and skin SRMF texture baking for Persona materials. |
| `skin_synthesis` | Deterministic layered skin-surface synthesis: physical-size pore grids, normal/roughness/specular/microcavity/flush/melanin/sebum/vellus/microsulci channels and versioned manifest. |
| `skin_synthesis_matsynth` | Adapter from `PersonaSkinSurface` to Matsynth `Material` + its map writer; Matsynth baseline is documented in [matsynth-baseline.md](matsynth-baseline.md). |
| `hair_groom` | Strand grooming, lock clusters, sheen optics, and strand-to-card atlas baking (`StrandToCardBaker`, `HairCardAtlas`). |
| `garment_cloth` | 2D pattern panels, seam edges, drape solver, and bake cache (`PatternPanel2D`, `GarmentDrapeSolver`). |
| `garment_contact` | Shared garment/body contact measurement kernel: welded classifier join, 3-ray parity, signed closest clearance, edge crossings, triangle-overlap pairs, shape report, JSON receipts. See [cloth-research.md](research/cloth-research.md#10-g0-implementation-receipt-implemented). |
| `garment_fit` + `garment_fit_glb` | Offline rest-space smooth fit solver (fixed-point projection over 31,808 samples with Laplacian smoothing) and a GLB linear-skinning reader for pose operators. G1 audit: 119 held-out frames pass, worst +0.486 mm. See [cloth-research.md](research/cloth-research.md#11-g1-implementation-receipt-implemented). |
| `garment_sim` | Offline first live-cloth slice over the stored CA_tt101 sim topology: XPBD stretch+bend, substepped contact via `garment_contact`, friction, render mapping. 121/121 full gate pass with seam-residual scale 0.55 (see §14); opt-in Player precomputed cloth-playback path re-passes the gate on Player capture (§15); gravity-on gate also passes 121/121 with 16×2, damping .5, friction 1.0 (§16); synthetic shoulder clip static gate passes 121/121, gravity-on fails 45/121; area projection 45→37 but breaks original gravity-on gate; lower/adaptive stiffness also no candidate; edge strain limiting 45→33 but flips; strain+light-area cap 35 fail/35 flips (§17–§22). See [cloth-research.md](research/cloth-research.md#15-round-15-opt-in-player-cloth-playback--121121-player-capture-gate-pass). |
| `ecs_components` | Bevy 0.20 ECS components (`PersonaLodTier`, `PersonaDirtyFlags`, `PersonaExpressionState`, `PersonaArchetype`, `PersonaToolCommand`) and `evaluate_dirty_personas_system`. |
| `rea_ingest` | Clean-room REA ingestion, budget validation (`ReaBudgetTarget`, `ReaExtractionPlan`), and `ingest_metahuman_dna_bytes`. |
| `mhpkg` | Pure-Rust ZIP64/UAsset inspection for `.mhpkg` reference-character packages, class-backed inventories, and validated indexed-DNA extraction (`inspect_mhpkg`). |
| `mhpkg_plan` | Resolves an inspection into face/body DNA, class-backed groom and outfit bundles, Fab groups, and Texture2D role classifications. |
| `mhpkg_look` | Typed authored-look import from the reference-character class reflection JSON: skin, eyes, makeup, teeth, viewport and assembly settings. |
| `super-persona` (crate) | Versioned `SuperPersonaProject` summary/CLI foundation for the Super Persona program: combines package inspection, plan, look, identity resolution and compact DNA 2.8 descriptors in JSON. |

## Reference assets and native rig data

1. **Native rig ingestion.** `ingest_metahuman_dna_bytes` uses the Persona codec to produce a `ReaCharacterSpec`. Use `DnaInterchangeIndex` to inspect the OpenRigLogic layer table and Epic's reader to evaluate official DNA.
2. **Budget verification:** `ReaExtractionPlan::within_budget` enforces bone count (`<= 256` default), packed skin payload (`<= 2` bytes/vertex), and LOD0 triangle/microsecond budgets.
3. **Two-track asset hygiene:** Sources marked `NeedsAssetRemap` keep clean-room rig schemas while remapping proprietary textures/meshes to Fernbank/Foreplay-owned assets; `RejectedEulaViolation` blocks disallowed sources outright.

The [Halloween reference study](halloween-reference.md) records four package inspections, preview measurements from the commercial DCC host, and pose checks using the MIT-licensed OpenRigLogic library. The [MC Tina package anatomy](mhpkg-mc-tina.md) records the actual MC Tina class inventory, character settings, both indexed DNA 2.8 streams, and the remaining Persona ingestion work.

The MC Tina follow-up studies cover the [class-backed character plan](mhpkg-plan.md), the [authored look-settings import](mhpkg-look-import.md) with its collection/slot evidence, the [DNA 2.8 reader/evaluator and geometry payloads](mhpkg-dna-v28.md), the [groom/binding/outfit/cloth reflection findings](mhpkg-groom-outfit-findings.md), the [texture taxonomy](mhpkg-texture-findings.md), the [groom/card export probe](mhpkg-groom-export-findings.md), the [C++ FHairDescription strand extraction](mhpkg-groom-cpp-findings.md), the [C++ ChaosCloth mesh extraction](mhpkg-cloth-cpp-findings.md), the [material/channel contract](mhpkg-material-contract.md), the [matched-camera visual boards](mhpkg-visual-board.md), and the [real 5.9 reference capture](mhpkg-ue-reference.md).

The [face library guide](face-library.md) covers the Studio controls, asset provenance, and fixed-camera comparison renders.

The [Persona Humans overhaul plan](overhaul.md) compares the current Studio with Humanoit and the commercial reference workflow and specifies the import, authoring, Foreplay, Polymour, and agent integration milestones.

The [integration megawave](integration-megawave.md) orders delivery and lists acceptance checks from the local sandbox through a branded release.

## Runtime design

- **Dirty-flag ECS evaluation vs. per-frame `Tick` polling:** `evaluate_dirty_personas_system` skips every entity with `expression_dirty == false`, avoiding idle per-frame node-graph traversal.
- **2-byte/vertex skin optics:** `SkinOpticsVertex` packs melanin, vascular flush, and subsurface weights into 2 bytes per vertex instead of heavyweight multi-texture GBuffer allocations.
- **Sparse expression evaluation.** Evaluates active values into compact `PersonaJointDelta9` transforms, runnable headlessly in `bevy_ecs::World`.
- **LOD-tiered grooming:** Seamless progression from `HeroLod0` strands to `NearLod1` baked hair cards, `CrowdLod2`, and `ImpostorLod3`.
