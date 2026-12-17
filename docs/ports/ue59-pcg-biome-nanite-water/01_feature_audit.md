# UE 5.9 PCG Biome Core, Nanite Assemblies & PCG Water Interop — Stage A Feature Audit & Stage C Clean-Room Architecture Mapping

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Audited UE 5.9 Sources (Read-Only):**
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/PCGBiomeCore/`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/PCGInterops/PCGNaniteAssembliesInterop/`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/PCGInterops/PCGWaterInterop/`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/PCG/Source/PCG/` (core graph/subgraph, SoA point data, and GPU compute architecture)
> - Supporting engine references: `NaniteAssemblyEditorUtils`, `Engine/Classes/Engine/NaniteAssemblyData.h`, `NaniteBuilder/Private/NaniteAssemblyBuild.cpp`, `Shaders/Shared/NaniteDefinitions.h`, `Water/Public/WaterSplineMetadata.h`, `PCGBiomeSample/`
> **Licensing Boundary (`AGENTS.md`):** Zero `.uasset`/`.umap`/proprietary UE C++ copied into Foreplay. Clean-room **`MPL-2.0`** Rust runtime implementation in [pcg_biome_assemblies.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/pcg_biome_assemblies.rs), re-exported from [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/lib.rs).

---

## 1. Executive Summary & Audited UE 5.9 Inventory

UE 5.9 introduces a three-pillar procedural ecosystem on top of the core `PCG` / `PCGCompute` framework: **biome taxonomy & GPU ground-scatter blending (`PCGBiomeCore`)**, **hierarchical Nanite mega-assembly compilation (`PCGNaniteAssembliesInterop`)**, and **river/water spline sampling (`PCGWaterInterop`)**. Inspecting all four plugin source trees and `.uasset` graph/HLSL payloads directly on disk reveals both high-value architectural patterns and concrete production gaps that Foreplay eliminates in clean-room Rust:

| UE 5.9 Plugin | Module Type & Dependencies | On-Disk C++ & Asset Footprint | Key Mechanism Audited | Foreplay Clean-Room Target |
|---|---|---|---|---|
| **`PCG` (Core)** | Runtime (`PCG`, `PCGCompute`, `PCGEditor`) | `UPCGGraph` / `UPCGGraphInstance`, `UPCGSubgraphSettings`, `FPCGGraphCompiler`, `UPCGBasePointData`, `UPCGCustomHLSLSettings` | DAG compilation into `FPCGGraphTask`, HiGen grid linkages, `FPCGPointArrayProperty<T>` SoA value compression, ComputeGraph HLSL kernels | Existing [pcg.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/pcg.rs) + [pcg_graph.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/pcg_graph.rs) extended by [pcg_biome_assemblies.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/pcg_biome_assemblies.rs) |
| **`PCGBiomeCore` (`v0.2`)** | Runtime shell (`Core`, `CoreUObject`, `Engine`, `Slate`) + `PCG` + `PCGGeometryScriptInterop` | `3` C++ boilerplate files (`PCGBiomeCore.{h,cpp}`, `.Build.cs`) + **`129` `.uasset`** graphs, structs, BPs, and HLSL kernels (`PCGBiomeSample` adds sample biomes & micro-scatter assemblies) | Priority-based discrete `DifferenceByPriority` offline graph **plus** `GroundScatterGeneratorGraphGPU` HLSL radial biome blending | `BiomeDefinition`, `BiomePreset`, `ClimateSample`, `VoronoiBiomeSeed`, `BiomeTaxonomyResolver` (`sum == 1.0` continuous ecotone blending) |
| **`PCGNaniteAssembliesInterop` (`v0.1`)** | **Editor-only** (`PCG`, `NaniteAssemblyEditorUtils`) | `4` C++ files (`PCGNaniteAssemblyStaticMeshBuilder.{h,cpp}`, module files) + `NaniteAssemblyData.h`, `NaniteAssemblyDataBuilder.{h,cpp}`, `NaniteAssemblyBuild.cpp`, `NaniteDefinitions.h` | Attribute partition by `(Mesh, MaterialOverrides...)` -> `UNaniteAssemblyStaticMeshBuilder` -> `FNaniteAssemblyData` (`NANITE_HIERARCHY_MAX_ASSEMBLY_TRANSFORMS = 65535`) | `NaniteAssemblyPrefab`, `NaniteAssemblyPart`, `NaniteAssemblyCatalog`, `expand_nanite_assemblies` (runtime-capable, nested sub-assemblies, `meshlet_group_id` indirect-draw buckets) |
| **`PCGWaterInterop` (`v0.1`)** | Runtime (`PCG`, `Water`) | `6` C++ files (`PCGWaterSplineData.{h,cpp}`, `PCGGetWaterSpline.{h,cpp}`, module files) + `WaterSplineMetadata.h` | `UPCGGetWaterSplineSettings` wraps `UWaterSplineComponent` -> `UPCGWaterSplineData` with 4 `FInterpCurveFloat` curves (`Depth`, `WaterVelocityScalar`, `RiverWidth`, `AudioIntensity`) | `PcgWaterRiverSampler`, `WaterSplineNodeMeta`, `WaterPointAnnotation`, `WaterZoneKind` (`DeepChannel`, `RapidsFoam`, `WetShoreBoulders`, `RiparianReeds`, `DryUpland`) |

---

## 2. Stage A — Deep Subsystem Audit

### 2.1 Core `PCG` Graph, Subgraph, SoA Point & GPU Compute Architecture (`/Engine/Plugins/PCG/Source/PCG/`)

Inspection of UE 5.9's core PCG headers clarifies how graphs, subgraphs, point storage, and GPU compute nodes interact:

1. **Graph & Parameter Override Hierarchy (`Public/PCGGraph.h`, `Public/PCGSubgraph.h`):**
   - `UPCGGraphInterface` abstracts both root graphs (`UPCGGraph`) and child parameter-overriding instances (`UPCGGraphInstance` via `FPCGOverrideInstancedPropertyBag`).
   - `UPCGSubgraphSettings` (`UPCGBaseSubgraphSettings`) embeds a `TObjectPtr<UPCGGraphInstance> SubgraphInstance` plus an overridable `SubgraphOverride` pin. During compilation, static subgraphs are inlined directly into the parent task graph, whereas overridden/dynamic graphs defer scheduling through `FPCGSubgraphElement::ExecuteInternal` using `FPCGSubgraphContext` and `FPCGInputForwardingElement`.
   - Graphs natively encode **Hierarchical Generation (`bUseHierarchicalGeneration`, `EPCGHiGenGrid`, `HiGenGridSizeMultiplier`)** and **Cook Scope (`EPCGHiGenCookScope`)**.
2. **Task Compilation & HiGen Grid Linkages (`Private/Graph/PCGGraphCompiler.h`):**
   - `FPCGGraphCompiler` compiles `UPCGGraph` into flat `TArray<FPCGGraphTask>` cached in `FPCGGraphCompilerCache` (`TopGraphToTaskMap`, `TopGraphToComputeGraphMap`).
   - `ResolveGridSizes` / `CalculateGridRecursive` propagate execution grid sizes upstream-to-downstream (`Nodes execute at the minimum of all input grid sizes`), inserting automatic linkage tasks (`CreateGridLinkages`) when edges cross from coarse grid tasks to fine grid tasks, and pruning dead branches with `CullTasksStaticInactive`.
3. **SoA Constant-Compressed Point Storage (`Public/PCGPoint.h`, `Public/PCGPointArray.h`, `Public/Data/PCGBasePointData.h`):**
   - UE 5.9 moves beyond flat `TArray<FPCGPoint>` AoS storage toward `UPCGBasePointData` backed by `FPCGPointArrayProperty<T>`. If all points share a uniform `Transform`, `Density`, `BoundsMin/Max`, `Color`, `Steepness`, or `Seed`, `Values` remains unallocated (`Value` broadcast) until per-point divergence calls `Allocate()`.
   - Each `FPCGPoint` carries `Transform`, `Density` (default `1.0`), `BoundsMin/Max` (`[-1, 1]`), `Color`, `Steepness` (`0.5`), `Seed`, and `int64 MetadataEntry` indexing into `UPCGMetadata` attribute domains (`Elements` vs `Data`).
4. **GPU Custom HLSL Compute Kernels (`Private/Compute/Elements/PCGCustomHLSL.h`):**
   - `UPCGCustomHLSLSettings` (`EPCGSettingsType::GPU`) compiles authoring kernels across `EPCGKernelType` (`PointProcessor`, `PointGenerator`, `TextureProcessor`, `TextureGenerator`, `Custom`, `AttributeSetProcessor/Generator`, `TextureArray*`) with dispatch sizes driven by `FromFirstOutputPin`, `Fixed`, or `FromProductOfInputPins`.

---

### 2.2 `PCGBiomeCore` & `PCGBiomeSample` Audit (`/Experimental/PCGBiomeCore/`)

A surprising finding from reading `PCGBiomeCore/Source/` directly is that **`PCGBiomeCore`'s C++ module (`PCGBiomeCore.h/.cpp`, `PCGBiomeCore.Build.cs`) contains zero biome logic**—it is a pure `IMPLEMENT_MODULE(FPCGBiomeCoreModule, PCGBiomeCore)` stub! All biome orchestration lives in **129 `.uasset` Blueprints, DataAssets, PCG Subgraphs, and CustomHLSL GPU graphs** under `PCGBiomeCore/Content/` (with concrete examples in `PCGBiomeSample/Content/`).

Inspecting the `.uasset` schemas and embedded HLSL reveals **two distinct pipelines**:

#### A. Offline / Partitioned Priority-Difference Pipeline (`BiomeCore.uasset` & `LocalBiomeCore.uasset`)
- **Biome Authoring Primitives (`Blueprints/`):**
  - `BP_PCGBiomeCore` hosts the master `PCG_BiomeCore` graph (`BiomeCore.uasset`, `389 KB`), collecting `BP_PCGBiomeBaseActor` subclasses (`BP_PCGBiomeVolume`, `BP_PCGBiomeSpline`, `BP_PCGBiomeTexture`, `BP_PCGBiomeExclusionVolume`, `BP_PCGBiomeExclusionSpline`, `BP_PCGCustomBiomeData`).
  - `BiomeDefinitions/Setup/BiomeDefinition.uasset` defines the core per-biome struct: `{ BiomeName, BiomeColor (LinearColor), BiomePriority (int) }` (instanced in `PCGBiomeSample` as `BroadleafForest`, `ConiferousForest`, `Desert`, `Landslide`, `MountainForest`).
  - Each biome actor executes `LocalBiomeCore.uasset` (`848 KB`) -> `BiomeLocalCache_{Biome,Volume,Spline,Texture}` with `BlendingRange`, `BlendingDensity`, `BlendingNoise`, and `BiomeExclusion`.
- **Priority & Asset Spawning (`Core/` & `BiomeAssets/Setup/`):**
  - `BiomeCore_DifferenceByPriority.uasset` resolves overlapping biome regions via `EPCGDifferenceMode::Discrete` / `EPCGDifferenceDensityFunction::Binary` ordered by `BiomePriority`.
  - `BiomeAsset.uasset` aggregates `BiomeAsset_FilterOptions` (`DensityMin`, `DensityMax`, `HeightMin`, `HeightMax`), `BiomeAsset_AssetOptions` (`ExtentsMultiplier`, `ForceAssetScale`, `OrientUpward`, `SelfPrune`, `SelfPruningExtentsMultiplier`, `OverlapWithChildren`), `BiomeAsset_MeshOptions` (`Material`, `AllowCollision`, `CastShadow`, `EndCullDistance`, `IncludeInHLOD`), `BiomeAsset_AssemblyOptions` (`Assembly`, `AssemblyAllowCollision`, `AssemblyHashValue`), and `BiomeAsset_RunTimeOptions`.
  - `Filters/BiomeFilter_WaterDistance_Level.uasset` computes `PCGDistance` against `WaterLevel` bounded by `WaterLevelMaxDistance` (`Weight` remapping).

#### B. Runtime GPU GroundScatter Pipeline (`Runtime/GroundScatter/GroundScatterGeneratorGraphGPU.uasset`, `PointGeneratorLS.uasset`, `PointGeneratorRVT.uasset`)
- `PointGeneratorLS` / `PointGeneratorRVT` run CustomHLSL `CreateGrid2D` shaders sampling Landscape height/normals or `WorldHeightRVT`, applying `ValueNoise3D`, positive/negative `Influencers` (`InfluenceType == 1` add, `== 2` subtract over `InfluencePointsFalloffDistance`), and slope `smoothstep(SlopeDensityMax, SlopeDensityMin, NdotZup)`.
- `GroundScatterGeneratorGraphGPU.uasset` contains the exact HLSL biome-blending kernel extracted from disk:
  ```hlsl
  const uint maxBiomesCount = 16;
  uint biomeIndices[maxBiomesCount];
  float biomeWeights[maxBiomesCount];
  const float BiomesSearchDistance2 = BiomesSearchDistance * BiomesSearchDistance;

  for (uint i = 0; i < totalBiomesCount; ++i)
  {
      const float2 biomePosition = TileBiomePoints_GetFloat3(0, i, 'position').xy;
      const float2 offset = ptPos - biomePosition;
      const float dist2 = dot(offset, offset);
      if (dist2 <= BiomesSearchDistance2)
      {
          biomeIndices[biomesCount] = i;
          biomeWeights[biomesCount] = 1.0f - dist2 / BiomesSearchDistance2;
          if (biomesCount > 0) { biomeWeights[biomesCount] += biomeWeights[biomesCount - 1]; }
          ++biomesCount;
          if (biomesCount >= maxBiomesCount) {
              // TODO: This can drop biomes, evaluate if there is a better approach.
              break;
          }
      }
  }
  ```
  It then draws `FRand(Seed) * biomeWeights[biomesCount - 1]` to pick a single `selectedBiomeID` and culls points where `selectedBiomeID != assetBiomeID`.

#### C. Honest Audit Gaps in UE 5.9 `PCGBiomeCore`
1. **No Climate-Space Taxonomy:** `PCGBiomeCore` has no environmental parameter solver (`temperature, moisture, altitude, volcanic_ash`)—biomes only exist where level designers manually stamp volumes, splines, textures, or tile biome points.
2. **Hard `maxBiomesCount = 16` Truncation:** Epic's own HLSL carries `// TODO: This can drop biomes, evaluate if there is a better approach.`—if > 16 biome points fall within `BiomesSearchDistance`, trailing biomes are silently discarded.
3. **Stochastic Single-Winner Selection Instead of Normalized Blend Weights:** The GPU shader collapses radial distances into one `selectedBiomeID` via prefix-sum dice roll, preventing downstream terrain/foliage/shader systems from inspecting continuous normalized biome blend weights (`sum == 1.0`) across smooth ecotones.
4. **129 `.uasset` Graph/Blueprint Coupling:** Zero standalone math API for deterministic headless simulation, WebGPU/WASM builds, or rollback verification.

---

### 2.3 `PCGNaniteAssembliesInterop` & `NaniteAssembly` Builder Audit

Inspecting all files in `PCGNaniteAssembliesInterop`, `NaniteAssemblyEditorUtils`, `NaniteAssemblyData.h`, `NaniteAssemblyDataBuilder.cpp`, `NaniteAssemblyBuild.cpp`, and `NaniteDefinitions.h` establishes the exact UE 5.9 assembly pipeline:

- **PCG Node (`PCGNaniteAssemblyStaticMeshBuilder.{h,cpp}`):**
  - `UPCGNaniteAssemblyStaticMeshBuilderSettings` (`EPCGSettingsType::InputOutput`) accepts a single `EPCGDataType::Point` pin, `FPCGAssetExporterParameters ExportParams`, `MeshAttribute` (`FSoftObjectPath`), and `TArray<FPCGAttributePropertyInputSelector> MaterialOverrides`.
  - `PrepareDataInternal` enforces `NumPoints <= NANITE_HIERARCHY_MAX_ASSEMBLY_TRANSFORMS` (`65535`, `NaniteDefinitions.h:122`), partitions input points via `PCGMetadataPartitionCommon::AttributeGenericPartition` on `(MeshAttribute, MaterialOverrides...)`, and queues async/sync loading of referenced `UStaticMesh` and `UMaterialInterface` assets.
  - `ExecuteExportInternal` creates a `UStaticMesh` package via `UPCGAssetExporterUtils::CreateAsset<UStaticMesh>`, instantiates `UNaniteAssemblyStaticMeshBuilder`, calls `BeginAssemblyBuild`, submits each partition's `TArray<FTransform>` via `AddAssemblyParts(InMesh, Transforms, MaterialMergeOptions)`, and finalizes with `FinishAssemblyBuild` (enabling `TargetMesh->GetNaniteSettings().bEnabled = true`) and returning an `AssetPath` `UPCGParamData`.
- **Underlying Assembly Representation (`NaniteAssemblyData.h`, `NaniteAssemblyDataBuilder.h`, `NaniteAssemblyBuild.cpp`):**
  - `FNaniteAssemblyData` stores deduplicated `Parts: TArray<FNaniteAssemblyPart>` (`MeshObjectPath`, `MaterialRemap`) and `Nodes: TArray<FNaniteAssemblyNode>` (`PartIndex`, `TransformSpace`, `FTransform3f Transform`, `BoneInfluences`).
  - `Nanite::AddAssemblyParts` (`NaniteAssemblyBuild.cpp:196-363`) merges each part's `ClusterDAG` into `AssemblyPartData` + `AssemblyInstanceData`, remaps material indices, and validates `NumFinalTransforms <= 65535`.

#### Honest Audit Gaps in UE 5.9 `PCGNaniteAssembliesInterop`
1. **Strictly Editor-Only & Main-Thread-Locked:** Wrapped entirely in `#if WITH_EDITOR` (`PCGNaniteAssemblyStaticMeshBuilder.cpp:60, 220`), with `CanExecuteOnlyOnMainThread() == true`, `IsCacheable() == false`, and `IsCancellable() == false` (`PCGNaniteAssemblyStaticMeshBuilder.h:72-74`). It cannot generate or expand assemblies at runtime, in headless servers, or in background workers.
2. **No Nested Sub-Assemblies (Assemblies-of-Assemblies Forbidden):** Both `UNaniteAssemblyBuilder::ValidateCandidatePartMesh` (`NaniteAssemblyBuilder.h:202`) and `Nanite::AddAssemblyParts` (`NaniteAssemblyBuild.cpp:311-317`) explicitly reject nested assemblies (`"Assemblies of assemblies is not currently supported."`).
3. **Baked Asset Export vs. Single-Indirect-Draw Runtime Bucketing:** `PCGNaniteAssemblyStaticMeshBuilder` bakes a static `UStaticMesh` asset on disk instead of emitting instanced `meshlet_group_id` transform buckets (`GpuDrawIndexedIndirect`) with per-part `lod_max_distance` and deterministic seeded kitbash variation.

---

### 2.4 `PCGWaterInterop` Audit (`/Experimental/PCGInterops/PCGWaterInterop/`)

Inspecting all 6 files in `PCGWaterInterop/Source/` plus `WaterSplineMetadata.h` shows the exact data model and sampling behavior:

- **Actor Spline Getter (`PCGGetWaterSpline.{h,cpp}`):** `UPCGGetWaterSplineSettings` (`UPCGGetSplineSettings` subclass, `ParseActorComponents`) extracts every `UWaterSplineComponent` from matched `AActor`s and wraps each into a `UPCGWaterSplineData` tagged with component + actor tags.
- **Spline Data & Curves (`PCGWaterSplineData.{h,cpp}`, `WaterSplineMetadata.h`):**
  - `FPCGWaterSplineMetadataStruct` copies 4 `FInterpCurveFloat` channels from `UWaterSplineMetadata`:
    - `Depth` (default `150.f` cm)
    - `WaterVelocityScalar` (default `128.f` cm/s)
    - `RiverWidth` (default `2048.f` cm — river half-width from center in each direction)
    - `AudioIntensity` (default `1.f`)
  - Registers 4 interpolatable float metadata attributes (`"Depth"`, `"WaterVelocityScalar"`, `"RiverWidth"`, `"AudioIntensity"`).
  - Swizzles X/Y scale (`SetScale3D(FVector(Scale.Y, Scale.X, Scale.Z))`) in `SamplePoint` and `GetTransformAtDistance` because WaterSpline scales width along X instead of Y.
  - `SamplePoint` computes `NearestPointKey = SplineStruct.FindInputKeyClosestToWorldLocation(InPosition)`, transforms into local spline space, computes `Distance = LocalPoint.Length()`, **returns `false` if `Distance > 1.0f`**, and otherwise sets `Density = 1.0f - Distance` and calls `WriteMetadataToPoint`.

#### Honest Audit Gaps in UE 5.9 `PCGWaterInterop`
1. **Rejects All Points Outside the Water Channel (`if (Distance > 1.0f) return false`):** `UPCGWaterSplineData::SamplePoint` cannot report signed shoreline distance on riverbanks or dry uplands—users must run a separate coarse `PCGDistance` node (`BiomeFilter_WaterDistance_Level`) without river-width awareness.
2. **Scalar Velocity Only (No 3D Flow Vector):** Outputs scalar `WaterVelocityScalar`, lacking the oriented spline-tangent 3D flow vector needed for driftwood, rapids foam streaks, or current alignment.
3. **No Parabolic Channel Depth Profile or Wetness / Zone Classification:** Evaluates centerline `Depth` regardless of proximity to shore and provides neither a `wetness` gradient (`0.0..=1.0`) nor ecological zone classification (`DeepChannel`, `RapidsFoam`, `WetShoreBoulders`, `RiparianReeds`, `DryUpland`).
4. **Custom Curve Bypass (`// TODO` at `PCGWaterSplineData.cpp:97`):** `WriteMetadataToPoint` manually evaluates curves outside PCG's standard attribute interpolation pipeline.

---

## 3. Stage C — Clean-Room Foreplay Architecture Mapping (`foreplay-core::pcg_biome_assemblies`)

All three subsystems are implemented cleanly in **`MPL-2.0`** Rust inside [crates/foreplay-core/src/pcg_biome_assemblies.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/pcg_biome_assemblies.rs) (exported from [crates/foreplay-core/src/lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/lib.rs)), composing directly with `foreplay-core::pcg::CatmullRomSpline3D` and `foreplay-core::pcg_graph::PcgPoint` and targeting `foreplay-render::meshlet::GpuDrawIndexedIndirect`:

| UE 5.9 Concept & Gap | Foreplay Clean-Room Rust Type / Function | Key Improvements Over UE 5.9 |
|---|---|---|
| `PCGBiomeCore` `BiomeDefinition` + `GroundScatterGeneratorGraphGPU` radial HLSL (`maxBiomesCount = 16`, single winner) | **`BiomePreset`**, **`BiomeDefinition`**, **`ClimateSample`**, **`ClimateNiche`**, **`VoronoiBiomeSeed`**, **`BiomeTaxonomyResolver`**, **`BiomeBlendResult`** | Evaluates **continuous normalized weights (`sum == 1.0`)** from `(temperature, moisture, altitude, volcanic_ash)`, smooth Voronoi seeds with `blend_falloff_m`, or hybrid blending—zero hard `16`-biome truncation and built-in presets for all 5 Foreplay worlds (`TropicalCaribbeanCoast`, `VolcanicBasaltCaldera`, `NileOasisGarden`, `AegeanMarbleHill`, `AlpineForest`). |
| `PCGNaniteAssembliesInterop` (`UPCGNaniteAssemblyStaticMeshBuilderSettings`, Editor/Main-Thread-only, no nested assemblies) | **`AssemblyTransform`**, **`NaniteAssemblyPart`**, **`NaniteAssemblyPrefab`**, **`NaniteAssemblyCatalog`**, **`AssemblyScatterPlacement`**, **`AssemblyExpansionConfig`**, **`ExpandedAssemblyBatch`**, **`MeshletDrawBucket`**, **`expand_nanite_assemblies`** | Runs **deterministically at runtime or editor time** on any thread; supports **recursive nested sub-assemblies** (with depth + cycle guards) and seeded kitbash probability/jitter; outputs composed TRS + `lod_max_distance` pre-bucketed by **`meshlet_group_id`** (`BTreeMap<u32, MeshletDrawBucket>`) ready for single-indirect-draw `GpuDrawIndexedIndirect` batching. |
| `PCGWaterInterop` (`UPCGWaterSplineData`, `UWaterSplineMetadata`, rejects `Distance > 1.0`) | **`WaterSplineNodeMeta`**, **`WaterClassificationConfig`**, **`WaterZoneKind`**, **`WaterPointAnnotation`**, **`WaterAnnotatedPcgPoint`**, **`PcgWaterRiverSampler`** | Projects arbitrary 3D/XZ PCG points onto interpolated `CatmullRomSpline3D` river channels; computes parabolic `water_depth`, 3D tangent `flow_velocity`, continuous `shore_signed_distance` (`< 0` underwater, `> 0` on land), and smoothstep `wetness` (`0.0..=1.0`); classifies every point into **`DeepChannel`**, **`RapidsFoam`**, **`WetShoreBoulders`**, **`RiparianReeds`**, or **`DryUpland`**. |

### 3.1 Foreplay World Preset Alignment

| `BiomePreset` Variant | Foreplay World / Template Anchor | Canonical Climate Niche `(temp, moisture, altitude_m, volcanic_ash)` | Signature Kitbash Assembly & Water Coupling |
|---|---|---|---|
| `TropicalCaribbeanCoast` | `Havana1960s` (`havana_1960s.fscn`) | `(0.82, 0.84, 8.0, 0.02)` | `ColonialArcadePillar` plazas, coral seawalls, coastal palms, `WetShoreBoulders` / `RiparianReeds` |
| `VolcanicBasaltCaldera` | `AncientKrakatoa` (`krakatoa_eruption.fscn`) | `(0.86, 0.36, 185.0, 0.92)` | `CliffOutcropAssembly` basalt columns, obsidian ledges, pyroclastic ash slopes, `RapidsFoam` boiling inlets |
| `NileOasisGarden` | `AtlantisAliensEgypt` (`atlantis_egypt_saucers.fscn`) | `(0.92, 0.52, 35.0, 0.00)` | Aqueduct/colonade stone kits, `DeepChannel` + dense `RiparianReeds` river oasis margins |
| `AegeanMarbleHill` | `AncientAthensHills` (`ancient_athens_hills.fscn`) | `(0.68, 0.34, 145.0, 0.04)` | `ColonialArcadePillar` / Acropolis marble portico parts, olive terraces, dry limestone ridges |
| `AlpineForest` | `Tartarus & XTricky` / `FluidFlux` | `(0.22, 0.68, 460.0, 0.00)` | `CliffOutcropAssembly` alpine granite outcrops, conifers, `RapidsFoam` mountain streams |
