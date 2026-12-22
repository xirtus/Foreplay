# CitySample Crowds & EZRiver PCG Biome — Stage A Feature Audit & Stage C Clean-Room Architecture Mapping

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)
> **Source UE Packs (Read-Only):**
> - `/Users/xmacbookm5/Library/Application Support/com.epicgames.eglv2/FabLibrary/City Sample Crowds-903037e9`
> - `/Users/xmacbookm5/Documents/Unreal Projects/RiverGeneratorPCGBiome` (`EZRiver`)
> **Extract Manifests:**
> - [city_sample_crowds_deep_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/wave12-crowds-and-ezriver/city_sample_crowds_deep_scrape.json) (`227` deep-scraped assets, `0` parse errors)
> - [ezriver_pcg_biome_deep_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/wave12-crowds-and-ezriver/ezriver_pcg_biome_deep_scrape.json) (`104` deep-scraped assets, `0` parse errors)
> **Implementation Targets (`MPL-2.0` Runtime):**
> - [crates/foreplay-core/src/mass_city.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/mass_city.rs)
> - [crates/foreplay-core/src/pcg_biome_assemblies.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/pcg_biome_assemblies.rs)
> - [templates/ezriver-and-city-crowds/](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/ezriver-and-city-crowds/README.md)
> **Audit Policy:** Zero `.uasset` / `.umap` binary files copied into Foreplay. All runtime modules strictly obey Foreplay's **`MPL-2.0`** runtime vs. **`GPL-3.0-only`** editor boundary (`AGENTS.md`).

---

## 1. Executive Summary & Disk Footprint Matrix

| Source Pack / Project | UE Version / Format | Total Files | Total Size (MB) | Scraped Assets | C++ Files | Primary Subsystem Focus |
|---|---|---:|---:|---:|---:|---|
| **`City Sample Crowds-903037e9`** | UE 5 Fab Content Pack (`1,433` `.uasset`, `1` `.umap`) | 1,434 | 6,203.78 | 227 (`509` heavy, `697` media) | 0 | Modular MetaHuman crowd DataAsset (`BP_CrowdCharacterDataAsset`), 2 genders × 3 body weights (`unw`/`nrw`/`ovw`), 120 GroomBindings, `BodyColorAtlas` melanin/redness/roughness, `10- BoneAnimation` VAT shader switch |
| **`RiverGeneratorPCGBiome` (`EZRiver`)** | UE `5.6` (`PCG` plugin enabled; `445` `.uasset`, `7` `.umap`, `2` `.ini`, `1` `.uproject`) | 458 | 5,822.27 | 104 (`307` heavy, `34` media) | 0 | Spline-driven PCG river & riparian biome (`BP_Biome_River`, `PCG_Biome_River`, `PCG_SplineSampleQuanteezed`), `MSM_SingleLayerWater` (`M_Water`, `MI_RiverMuddy`), 5-layer `M_TerrainRiverDemo`, `BP_WorldManager` runtime HLOD spawner |
| **Combined Total** | — | **1,892** | **12,026.05** | **331** | **0** | — |

---

## 2. Stage A — Deep Subsystem Audit: `City Sample Crowds` (`Content/CitySampleCrowd/`)

### 2.1 Directory & Asset Inventory (`1,434` files, `6,203.78 MB`)

- **Scraped Class Distribution (`227` deep-scraped assets):** `GroomBindingAsset` (`120`), `PoseAsset` (`28`), `Material` (`18`), `MaterialFunction` (`16`), `UserDefinedStruct` (`15`), `GroomAsset` (`7`), `Blueprint` (`5`), `AnimBlueprint` (`4`), `ControlRigBlueprint` (`4`), `UserDefinedEnum` (`3`), `SubsurfaceProfile` (`3`), `MaterialParameterCollection` (`2`), `BP_CrowdCharacterDataAsset_C` (`1`), `ControlRigShapeLibrary` (`1`).
- **Media Inventory (`1,206` summarized heavy/media `.uasset`s):** `198` `Texture2D`, `151` `AnimSequence`, `150` `MaterialInstanceConstant`, `135` `SkeletalMesh`, `53` `StaticMesh`, `8` `PhysicsAsset`, `2` `Skeleton` (`SK_Base`, `metahuman_base_skel`), `Face_Archetype_Skeleton`.

| Directory (`Content/CitySampleCrowd/`) | Files | Size (MB) | Key Assets & Responsibilities |
|---|---:|---:|---|
| `AssetGuidelines/` | 2 | 0.01 | `CitySampleCrowdAssetGuideline_RigLogic`, `CitySampleCrowdAssetGuideline_VT_StaticLighting` (`r.VirtualTextures`, `r.AllowStaticLighting`) |
| `Blueprints/` | 3 | 1.52 | `BPI_CrowdCharacter` (`GetBodyType`), `BP_CrowdCharacter` (`SkeletalMeshActor`, `35` BP functions), `BP_CrowdCharacterDataAsset` (`PrimaryDataAsset`) |
| `Character/Accessories/` | 79 | — | `12` materials, `45` textures, `22` prop/backpack meshes (`briefcaseA..C`, `cupA..B`, `phoneA`, `purseA..C`, weight-fitted `f_{unw,nrw,ovw}_backpack{A,B}`, `m_{uvw,nrw,ovw}_backpack{A,B}`) |
| `Character/Anims/` | 123 | — | `6` facial anims (`Crowd_Angry`, `Concerned`, `Happy`, `Neutral`, `Reaction_002`, `Stare`), `HandsClosed_MetaHuman`, `116` locomotion clips across `FTN_Set`, `FTO_Set`, `FTU_Set`, `MTN_Set`, `MTO_Set`, `MTU_Set` |
| `Character/Female/` | 334 | — | `6` heads (`f_001`..`f_006`), `UnderWeight` (`19` meshes), `NormalWeight` (`19` meshes), `OverWeight` (`19` meshes), `36` `GroomBindingAsset`s, `f_tal_nrw_animbp` + `28` `PoseAsset`s |
| `Character/Male/` | 472 | — | `6` heads (`m_001`..`m_006`), `UnderWeight` (`22` meshes), `NormalWeight` (`22` meshes), `OverWeight` (`22` meshes), `84` `GroomBindingAsset`s, `m_tal_nrw_animbp` + `28` `PoseAsset`s |
| `Character/Shared/` | 415 | — | `CrowdCharacterDataAsset`, `Crowd_LODSettings`, `Face_Crowd_Archetype_LODSettings`, `3` Enums, `15` Structs, `170` Materials, `10` MaterialFunctions, `15` Rig assets (`ABP_CrowdCharacter_Head`, ControlRigs), `3` SubsurfaceProfiles (`SP_Head`), `195` Textures (`BodyColorAtlas`) |
| `Maps/` | 6 | 148.53 | `CitySampleCrowd_LVL.umap` + sky/lighting setup (`HDRI_SFCorner`, `M_SkyDome`, `M_Grey18`) |

### 2.2 `BP_CrowdCharacterDataAsset` & Modular Compatibility Tables

The entire crowd assembly pipeline is driven by **`BP_CrowdCharacterDataAsset`** (`Content/CitySampleCrowd/Character/Shared/Data/CrowdCharacterDataAsset.uasset`) and **`BP_CrowdCharacter`**:

- **Enums (`Character/Shared/Enums/`):**
  - `CrowdSkeleton` (`Skeleton A` / `Male`, `Skeleton B` / `Female`)
  - `CrowdBodyType` (`UnderWeight`, `NormalWeight`, `OverWeight`)
  - `CrowdPatternUsage` (`PatternList`, `Driven`)
- **Hierarchical Struct Graph (`15` `UserDefinedStruct`s):**
  - `CrowdSkeletonDefinition` splits every skeleton gender into `UnderWeight`, `NormalWeight`, and `OverWeight` `CrowdBodyOutfitDefinition` buckets, alongside `HairDefinitions`, `EyebrowsDefinitions`, `MustacheDefinitions` (male-only), `BeardDefinitions` (male-only), `GroomBindings`, `SkinMaterials`, and `OutfitMaterials`.
  - `CrowdBodyOutfitDefinition` binds `Body: CrowdBodyDefinition { Base, Body, BodyAnimInstance }`, `Heads: Vec<SkeletalMesh>` (`6` per gender), `Outfits: Vec<CrowdOutfitDefinition { Top, Bottom, Shoes }>`, `Accessories: Vec<CrowdAccessoryDefinition { Mesh, SocketName }>`, and `ScaleFactors` (`0` = baseline `1.0`, `1..2` shorter, `3..4` taller).
- **Exact Gender & Weight Non-Clipping Mesh Counts Observed on Disk:**
  - **Female (`f_tal_{unw,nrw,ovw}_*`, `19` meshes per weight tier):** `base`, `body`, `9` tops (`buttonDown`, `buttonDown_blazer`, `buttonOpen`, `buttonOpen_blazer`, `scoopneck`, `scoopneck_blazer`, `scoopneck_croppedJacket`, `turtleneck`, `turtleneck_blazer`), `5` bottoms (`jeans`, `jeans_belt`, `skirt`, `slacks`, `slacks_belt`), `3` shoes (`dressFlats`, `loafers`, `oxfords`).
  - **Male (`m_tal_{unw,nrw,ovw}_*`, `22` meshes per weight tier):** `base`, `body`, `12` tops (`buttonDown`, `buttonDown_blazer`, `buttonDown_tie`, `buttonDown_tie_blazer`, `buttonDown_tie_vest`, `buttonDown_tie_vest_blazer`, `buttonOpen`, `buttonOpen_blazer`, `crewneck`, `crewneck_blazer`, `turtleneck`, `turtleneck_blazer`), `6` bottoms (`jeans`, `jeans_belt`, `jeansLong`, `jeansLong_belt`, `slacks`, `slacks_belt`), `2` shoes (`loafers`, `oxfords`).
  - **Accessories & Anti-Clipping Socket Discipline:** Hand-held props (`briefcaseA..C`, `cupA..B`, `phoneA`, feminine `purseA..C`) attach to `weapon_l` / `weapon_r`, whereas backpacks (`f_{unw,nrw,ovw}_backpack{A,B}`, `m_{uvw,nrw,ovw}_backpack{A,B}`) attach to `Accessory_Backpack` and **must** match both `(gender, body_weight)` and unobstructed torso tailoring so shoulder straps do not interpenetrate character silhouettes.

### 2.3 Skin Melanin, Hair Color & `10- BoneAnimation` VAT Shader Switch

- **Skin Melanin & Atlas UV Lookup (`M_Crowd_BodySkin`, `M_Crowd_Head_v2`, `BodyColorAtlas`):**
  - `CrowdSkinTextureDefinition` exposes `{ TextureAtlasIndex, SourceU, SourceV, AlbedoMultiplier }`, modified by `CrowdSkinTextureModifierDefinition` `{ OffsetU, OffsetV }` (`MelaninRandomSeed`, `RednessRandomSeed`) to sample `BodyColorAtlas` (`77.6 MB`), coupled with `GlobalRoughness`, `MinRoughness`, `MaxRoughness`, `FresnelRoughness`, and Burley subsurface scattering (`SP_Head`).
- **Hair & Groom Shading (`CrowdHairColorDefinition`, `MPC_HairColor`, `MF_BakedGroomTextures`):**
  - Parameterizes `{ HairMelanin, HairRedness, HairRoughness }` (default `0.0`, `0.25`, `0.37`) across strand grooms (`GroomAsset`), LOD cards (`M_Crowd_Hair_Cards`), and helmet fallback meshes (`M_Crowd_Hair_Helmet`, `BakedGroomMap`, `BakedGroomMinimumLOD`).
- **Honest Audit Gap (`AnimToTexture` / BoneAnimation Atlas Layout):**
  - Every crowd master material (`M_Clothing`, `M_Crowd_BodySkin`, `M_Crowd_Head_v2`, `M_Crowd_Hair*`, `M_Crowd_EyeRefractive`) contains the **`10- BoneAnimation`** layer and **`UseBoneAnimation`** toggle for GPU Vertex/Bone Animation Texture playback (`AnimToTexture` plugin). However, the standalone `City Sample Crowds` Fab content pack ships `123` raw `AnimSequence`s and the shader switch **without** the `AnimToTexture` plugin's baked atlas textures or `AnimToTextureDataAsset` frame-layout metadata. Foreplay's [`AnimToTextureAtlasLayout`](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/mass_city.rs) closes this gap directly in pure `MPL-2.0` Rust.

---

## 3. Stage A — Deep Subsystem Audit: `RiverGeneratorPCGBiome` (`EZRiver`, `Content/EasyBiomes/`)

### 3.1 Project Configuration & Disk Inventory (`458` files, `5,822.27 MB`)

- **Project Settings (`RiverGeneratorPCGBiome.uproject`, `Config/`):** UE `5.6`, `PCG` plugin enabled, `has_cpp: false` (`0` `.cpp`/`.h`), `DefaultEngine.ini` + `DefaultInput.ini`, and `20` environment parameter bindings (`MPC_FoliageManager` / `NPC_FoliageManager`: `Water Level`, `Wind Direction`, `Wind Strength`, `Rain`, `Snow`, `Night`, `Interaction Fade`, `Character Scale`).
- **Scraped Class Distribution (`104` deep-scraped assets):** `SoundWave` (`25`), `PCGGraph` (`24`), `Blueprint` (`21`), `MaterialFunction` (`19`), `Material` (`15`), `UserDefinedStruct` (`10`), `DataTable` (`7`), `SoundAttenuation` (`5`), `CurveFloat` (`2`), `MaterialInstanceConstant` (`2`), `Texture2D` (`2`), `UserDefinedEnum` (`2`), `MaterialParameterCollection` (`1`), `NiagaraParameterCollection` (`1`), `NiagaraSystem` (`1`), `PhysicalMaterial` (`1`).

| Directory (`Content/EasyBiomes/`) | Files | `.umap` | Size (MB) | Key Assets & Responsibilities |
|---|---:|---:|---:|---|
| `Blueprints/` | 6 | 0 | 0.85 | `BP_FoliageManager`, `BP_FoliageInteraction`, `MPC_FoliageManager`, `NPC_FoliageManager`, `E_RenderQuality` |
| `FX/` | 2 | 0 | 0.39 | `BP_MosquitoRiver`, `N_MosquitoRiver` (riverbank Niagara insect swarm) |
| `Foliage/` | 200 | 0 | 3,639.04 | `DT_WaterPlants_Collection` + `HLOD` (`Reeds01..06`, `WaterLily`), `DT_BoxElder_River_Collection`, `DT_SnagRiver_Collection` (`SM_Snag*`), `DT_GrassPatches_Collection`, `SM_Boat_01` |
| `Maps/` | 7 | 7 | 223.91 | `EZ_River_Demo_01`, `EZ_River_Demo_01_RuntimeGeneration`, `EZ_River_Overview`, `4` lighting scenarios |
| `Materials/` | 49 | 0 | 2.32 | `M_Water` (`MSM_SingleLayerWater`), `MI_RiverMuddy`, `M_Terrain`, `M_TerrainRiverDemo`, `M_WaterPlants`, `MF_WaterInteraction`, `PP_Underwater`, `PP_Underwater_Muddy` |
| `PCG/` | 52 | 0 | 15.68 | `BP_Biome_River`, `BP_Biome`, `BP_SubBiome`, `BP_DistantBiome`, `BP_BiomeRemover`, `BP_WorldManager`, `FL_PCG_Biomes`, `DT_Biome_River`, `DT_Remover`, `24` `PCGGraph`s (`PCG_Biome_River`, `PCG_BiomeCore`, `PCG_SplineSampleQuanteezed`) |
| `Sound/` | 50 | 0 | 16.03 | `BP_Sound_RunningWater`, `BP_Sound_FrogsClose`, `BP_Sound_FrogsFar`, `BP_WindDeciduous_01`, `PM_River_Ground` (`SurfaceType9`), `CUE_WalkingInWater` |
| `StaticMeshes/` | 37 | 0 | 10.68 | `SM_WaterPlane`, `SM_ReedsPlane`, `Actors/` spline flags (`SM_FlagSpline*`), `WoodConstructions/` (`19` timber dock/bridge/fence meshes: `SM_PlatformLong_01a..c`, `SM_WoodenPillar_01..03`) |
| `Textures/` | 42 | 0 | 1,910.97 | `T_WaterNormal_01`, `T_WaterVectorNoise`, `T_RiverBank_01_BaseColor`, `T_RiverBank_01_NormalC`, `T_ErosionNoise_01` |

### 3.2 Spline PCG River Pipeline (`BP_Biome_River`, `PCG_Biome_River`, `FL_PCG_Biomes`)

- **`BP_Biome_River` -> `BP_Biome` & `BP_SubBiome`:**
  - Configures `DT_Biome_River` (`S_Biome` rows: `BiomeRiver`, `BiomeRiverNoBushes`) with `BiomeCoverage`, `BiomeDensity`, `BiomeSeason`, `ShoreDistance`, `WaterLevel`, `QualitySettings` (`E_QualitySettings::{Medium, High, Cinematic}` via `S_PCGCullingGroupSettings` and `S_PCG_SubmeshSettingsGraph` splitting trees into `Trunk`, `Branches`, `Leaves01..04`).
  - `FL_PCG_Biomes::ResampleSpline` and `ConstructSpline` maintain `MainSpline`, `MainSplineResampled`, `BorderSpline`, `LeftSpline`, and `RightSpline`, while `BP_WorldManager` coordinates runtime generation (`PCG_RuntimeCache`, `PCG_RuntimeSpawner`) and distant HLOD (`PCG_HLODSpawner`).
- **`PCG_Biome_River` + `PCG_SplineSampleQuanteezed`:**
  - Samples river splines (`PCGSplineSamplerParams`: `DistanceIncrement`, `InteriorSampleSpacing`, `InteriorDensityFalloffCurve`, `EPCGSplineSamplingDimension::OnInterior`), snaps grid positions (`PCG_QuanteezePosition`), queries `LandscapeHeight` and `Depth`, excludes `BP_BiomeRemover` splines (`KillRiver`, `KillReedsSpline`, `KillBushesSpline`, `KillCoverSpline`, `KillAllSpline`), and populates zoned riparian beds: `Reeds01Core`, `Reeds01Border`, `Reeds01Dry`, `ReedsPiles01`, `WaterLily`, `Snag`, `BoxElder`, `BP_MosquitoRiver`, and spatialized audio (`BP_Sound_RunningWater`, `BP_Sound_FrogsClose/Far`).
- **Water & Terrain Materials (`M_Water`, `MI_RiverMuddy`, `M_TerrainRiverDemo`, `PP_Underwater_Muddy`):**
  - `M_Water` runs `MSM_SingleLayerWater` with `AbsorptionCoefficients`, `ScatteringCoefficients`, `PhaseG`, panning `T_WaterNormal_01` / `T_WaterVectorNoise`, and `MPC_FoliageManager` global wind/water levels.
  - `M_TerrainRiverDemo` (instancing `M_Terrain`) blends 5 height-lerped layers (`01 Layer Meadow` .. `05 Layer Rocks`, `04 Layer River` with `RiverHeightOffset`, `RiverHeightScale`, `RiverBlendContrast`, `SlopeMaskContrast`, `WaterLevelOffset`, `WaterLevelContrastMask`) and binds `PM_River_Ground`.

### 3.3 Honest Audit Gaps in Upstream `EZRiver`

1. **No Longitudinal Slope / Waterfall Cascade & Plunge-Pool Detector:**
   - `PCG_Biome_River` samples spline distance and landscape elevation but performs **zero** automatic slope-regime segmentation (`CalmFlow` vs. `WhitewaterRapids` vs. `WaterfallDrop`) and does **not** automatically place plunge-pool mist/foam emitters at the foot of steep waterfall drops or evaluate shallow-narrows crossing sites for timber bridges / stepping stones (even though `WoodConstructions/` ships `SM_PlatformLong_01a..c` and `SM_WoodenPillar_01..03`).
2. **No Procedural Terrain Bed Carving (`evaluate_river_terrain_carve`):**
   - `EZRiver` assumes the Unreal Landscape has already been manually sculpted beneath `MainSpline` and relies on material masks (`04 Layer River`, `WaterLevelOffset`) rather than procedurally depressing heightfields into smooth U/V river channels with raised natural levees and terraced banks.

---

## 4. Stage C — Clean-Room Foreplay Architecture Mapping (`MPL-2.0` Runtime)

| Upstream UE5 / UE5.6 Subsystem | Upstream Limitation | Foreplay Clean-Room Target (`MPL-2.0`) | Template Preset |
|---|---|---|---|
| `BP_CrowdCharacterDataAsset`, `CrowdSkeleton`, `CrowdBodyType` | Blueprint + DataAsset structs bound to UE SkeletalMesh/Groom assets | `CrowdSkeletonGender`, `CrowdBodyWeight`, `CrowdCharacterDataAsset`, `ResolvedCrowdCharacter` in [mass_city.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/mass_city.rs) | `templates/ezriver-and-city-crowds/city_crowds_vat.json` |
| `CrowdSkinTextureDefinition`, `M_Crowd_BodySkin`, `MPC_HairColor` | Material-graph `BodyColorAtlas` UV lookup | `CrowdSkinMelanin` (`melanin 0.0..=1.0`, `redness`, `roughness`, `to_atlas_uv`, `to_skin_rgba8`) + `CrowdHairColorSpec` in [mass_city.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/mass_city.rs) | `city_crowds_vat.json` |
| `CrowdBodyOutfitDefinition` & `Character/Accessories` fit rules | Per-weight mesh folders without formal conflict validator | `CrowdOutfitCompatibility` (`validate_selection`, `CrowdOutfitConflict::{GenderMismatch, BodyWeightMismatch, FacialHairUnsupportedForGender, AccessoryTorsoClipping}`) in [mass_city.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/mass_city.rs) | `city_crowds_vat.json` |
| `10- BoneAnimation` / `UseBoneAnimation` shader hook (`AnimToTexture` omitted) | Shader switch present; baked `AnimToTextureDataAsset` missing from Fab pack | **`AnimToTextureAtlasLayout`** (`Bone` & `Vertex` modes, `rows_per_frame` auto-wrapping, `sample_texel` -> exact `(texel_x, texel_y)`, `(u, v, next_v)`, `frame_alpha`) + `VatCrowdInstance::sample_vat_uv` in [mass_city.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/mass_city.rs) | `city_crowds_vat.json` |
| `PCG_Biome_River`, `BP_SubBiome` spline sampling, `WoodConstructions/` | No slope regime classifier, plunge-pool emitters, or bridge/ford detection | **`ProceduralRiverGenerator`** (`RiverCrossSectionStation`, `RiverSegmentKind::{CalmFlow, WhitewaterRapids, WaterfallDrop}`, `PlungePoolAnchor`, `RiverCrossingCandidate::{SteppingStones, TimberBridge}`) in [pcg_biome_assemblies.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/pcg_biome_assemblies.rs) | `templates/ezriver-and-city-crowds/ezriver_pcg_tuning.json` |
| `M_TerrainRiverDemo` / manual Landscape river sculpting | Material-mask only; no procedural riverbed U/V carving or bank levees | **`ProceduralRiverGenerator::evaluate_river_terrain_carve`** & `carve_heightfield` (configurable U/V channel power, raised natural levee crest, smooth terraced bank shoulders) in [pcg_biome_assemblies.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/pcg_biome_assemblies.rs) | `ezriver_pcg_tuning.json` |

### Clean-Room & Licensing Compliance
- Zero `.uasset`, `.umap`, or proprietary textures/meshes from `City Sample Crowds-903037e9` or `RiverGeneratorPCGBiome` are copied into Foreplay.
- All runtime crowd DataAsset, `AnimToTexture` VAT layout, procedural river cascade/crossing, and terrain riverbed carving code in [crates/foreplay-core/src/mass_city.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/mass_city.rs) and [crates/foreplay-core/src/pcg_biome_assemblies.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/pcg_biome_assemblies.rs) remains strictly **`MPL-2.0`**, Rust Edition `2024`, zero-`unsafe`, `missing_debug_implementations`-clean, and `clippy -D warnings`-clean.
