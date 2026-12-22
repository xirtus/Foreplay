# Electric Dreams Env (`ElectricDreamsSample` / `Opal`) — Stage A/C Deep Audit & Foreplay Port Mapping

> **Source Project:** `/Users/xmacbookm5/Library/Application Support/com.epicgames.eglv2/FabLibrary/Electric Dreams Env-d79688f5` (`ElectricDreamsSample.uproject`, `EngineAssociation: "5.9"`, internal codename `Opal`)  
> **Total Footprint Audited:** `57 GB` on disk (`23,225` `.uasset` + `163` `.umap`, `44,771.53 MB` raw `Content/`)  
> **Companion Artifacts:**
> - Lossless scrape archive: [deep_uasset_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/electric-dreams-env/deep_uasset_scrape.json) (`1.5 MB`, `0` parse errors across `23,225` `.uasset` files)
> - Distilled PCG & Substrate catalog: [pcg_graphs_and_substrate_catalog.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/electric-dreams-pcg/pcg_graphs_and_substrate_catalog.json) (`18` `PCGGraph`s, `46` `PCGBlueprintSettings` assemblies, `6` `PCGBlueprintElement` custom nodes, `65` Substrate/Material assets)
> - Playable Foreplay template scene: [electric_dreams_forest_ravine.fscn](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/electric-dreams-pcg/electric_dreams_forest_ravine.fscn)

---

## 1. Binary Provenance (REA Mach-O Evidence) & Module Inventory

### 1.1 Authenticated Mac `arm64` Binaries (`rea-agents@6.3.0 inspect-macho`)

| Binary | Architecture | SHA-256 | REA Evidence ID |
|---|---|---|---|
| `Binaries/Mac/libUnrealEditor-ElectricDreamsSample.dylib` | `arm64` | `a0e0c210d1229a520e42348a8395ba56214ce2db3a8245a102e9ccd640e5c192` | `ev_f36b29eadbec328106093a70c92c6c0494656624148ac70907f1297368b4590f` |
| `Plugins/SP_HoverDrone/Binaries/Mac/libUnrealEditor-HoverDrone.dylib` | `arm64` | `72900b25e7fe27504a031ff042abceac7bcd2274d4e2a492c906fb81f6ea923a` | `ev_25f8a22358f3a95a108d8e2ad0181811a85a1a50c67aefece47b361e215ae656` |
| `Plugins/SP_Camera/Binaries/Mac/libUnrealEditor-SP_Camera.dylib` | `arm64` | `2bc6cb3907313f94c43af54536fbccb9af9bf6ef68247614c371ef763cb58cf9` | `ev_ce59ae8d8d7f8b7e3b630070760bd4496a7f310089dc9555557ec002f4a1dc79` |
| `Plugins/SP_Interpolators/Binaries/Mac/libUnrealEditor-SP_Interpolators.dylib` | `arm64` | `318916024e6939bf7e5ad99a552b4710aca8413bedc6ef0d0c52cb90c6a41a71` | `ev_f909eddb81f94157b1f23d8cbcf0d6e71e8a1b13a03f06d26afc964c9b0cfd2c` |

### 1.2 Project C++ Modules & Custom Plugins

1. **`Source/ElectricDreamsSample/`** (`Runtime`, depends on `GameplayAbilities`, `ContextualAnimation`, `GameplayTags`, `GameplayTasks`, `GameplayBehaviorsModule`, `DeveloperSettings`, `RHI`, `AudioModulation`):
   - `FElectricDreamsSampleGameModule` (`ElectricDreamsSample.cpp`) — enables `GRHISupportsDynamicResolution = true` on D3D12.
   - `UEDSAudioSettings` (`Audio/EDSAudioSettings.h`) — `UDeveloperSettings` storing `DefaultControlBusMix` (`/Game/Audio/AudioModulation/CBM_BaseMix`) and `LiveControlBusMix` (`CBM_LiveMix`).
   - `UEDSMixManagerSubsystem` (`Audio/EDSMixManagerSubsystem.h/.cpp`) — `UWorldSubsystem` activating both `USoundControlBusMix` mixes in `OnWorldBeginPlay` for `Game`/`PIE` worlds.
2. **`Plugins/SP_Interpolators/` (`SP_Interpolators.uplugin`):**
   - `SPInterpolators.h` & `USPInterpolatorsBPLibrary` (`22` Blueprint functions) — templated Infinite Impulse Response (`TGenericIIRInterpolator<T>` with `1/120 s` substepping + partial-interval leftover rewinding), double-IIR (`FDoubleIIRInterpolator*`), acceleration-limited (`FAccelerationInterpolator*`), and critically damped spring (`FCritDampSpringInterpolator*`) filters.
3. **`Plugins/SP_HoverDrone/` (`SP_HoverDrone.uplugin`):**
   - `AHoverDronePawnBase` -> `AHoverDronePawn` (`BP_OpalHoverDrone`), `UHoverDroneMovementComponent` (`USpectatorPawnMovement` subclass with legacy + `bUseNewDroneFlightModel`, `FDroneSpeedParameters` arrays, FOV input scaling, auto-altitude, player tethering, `BeginLookat`/`EndLookat`, `FIIRInterpolatorRotator` banking tilt at speed `8.0`), `AHoverDroneSpeedLimitBox`, `UHoverDroneVolumeManager`.
   - Extracted binary `FRichCurveKey` curves:
     - `DroneLookInputCurve`: `(-1.0 -> -1.0)`, `(-0.6 -> -0.275)`, `(0.6 -> 0.275)`, `(1.0 -> 1.0)` (cubic S-curve deadzone/precision ramp).
     - `DroneMovementInputCurve`: `(0.0 -> 0.0)`, `(0.5 -> 0.25)`, `(1.0 -> 1.0)`, `(1.5 -> 0.0)`.
4. **`Plugins/SP_Camera/` (`SP_Camera.uplugin`):**
   - `ASPPlayerCameraManager` (`BP_OpalPlayerCamManager`) — camera blend stack (`FActiveSPCamera`, `FSPCameraModeInstance`) with `UCineCameraComponent` management, ambient camera shake (`DroneAmbientCameraShake`), and alternate camera mode switching.
   - `USPCameraMode` (`FOV=75.0`, `CineCam_CurrentFocalLength=30.0`, `CineCam_CurrentAperture=11.0`, velocity-scaled `FIIRInterpolatorFloat(5.0)` shake), `USPCam_AttachedCamera` (`CamMode_Drone`, `FDoubleIIRInterpolatorVector(4.f, 12.f)` + `FDoubleIIRInterpolatorRotator(4.f, 7.f)`), and `USPCam_ThirdPerson` (predictive penetration avoidance rays `FPenetrationAvoidanceRay`, lazy/full auto-follow).

### 1.3 Enabled Engine Plugins (`ElectricDreamsSample.uproject`, `31` enabled)
Key subsystems enabled: `PCG`, `VirtualHeightfieldMesh`, `NiagaraFluids`, `HairStrands`, `PoseSearch`, `MotionTrajectory`, `MotionWarping`, `AnimationWarping`, `AnimationLocomotionLibrary`, `ContextualAnimation`, `RigLogic`, `GameplayAbilities`, `StateTree`, `GameplayStateTree`, `PhysicsControl`, `Chooser`, `ChaosVehiclesPlugin`, `ChaosFlesh`, `Soundscape`, `AudioModulation`, `AudioGameplayVolume`, `MovieRenderPipeline`, `SP_HoverDrone`.

---

## 2. Exact `Config/*.ini` Rendering, Substrate, Water, TSR & Soundscape CVars

### 2.1 `DefaultEngine.ini` & `DefaultScalability.ini`
| Subsystem | CVar / Setting | Value | Foreplay Target |
|---|---|---|---|
| **Substrate** | `r.Substrate` | `True` | `megalights_substrate.rs` (`SubstrateMaterialGraph`) |
| **Substrate** | `r.Substrate.AccurateSRGB` | `1` | `megalights_substrate.rs` |
| **Substrate** | `r.Substrate.BytesPerPixel` | `170` | `SubstrateMaterialGraph::compile_and_simplify` G-buffer budget |
| **Lumen GI** | `r.DynamicGlobalIlluminationMethod` | `1` (Lumen) | `lumen_vsm_hair_volumes.rs` (`LumenClipmapRadianceCache`) |
| **Lumen Refl** | `r.ReflectionMethod` | `1` (Lumen) | `lumen_vsm_hair_volumes.rs` |
| **Lumen** | `r.Lumen.TraceMeshSDFs` / `r.Lumen.HardwareRayTracing` | `1` / `True` | `cwbvh_batch_ray.rs` + `lumen_vsm_hair_volumes.rs` |
| **Lumen** | `r.Lumen.HeightFog` / `r.Lumen.Reflections.Contrast` | `0` / `0.75` | `lumen_vsm_hair_volumes.rs` |
| **Lumen (Scalability@2/3)** | `r.Lumen.Reflections.MaxRoughnessToTraceForFoliage` / `GridPixelSize` | `0` / `64` | `lumen_vsm_hair_volumes.rs` |
| **VSM** | `r.Shadow.Virtual.Enable` / `TranslucentQuality` | `1` / `1` | `lumen_vsm_hair_volumes.rs` (VSM clipmap page cache) |
| **VSM (Scalability@3/2)** | `r.Shadow.Virtual.MaxPhysicalPages` | `1536` (`@3`) / `1024` (`@2`) | `lumen_vsm_hair_volumes.rs` |
| **Nanite** | `r.Nanite.ProjectEnabled` | `True` | `meshlet.rs` / `visbuf_pipeline.rs` |
| **Nanite** | `MaxVisibleClusters` / `MaxCandidateClusters` / `MaxNodes` | `10485760` / `16777216` / `10485760` | `meshlet.rs` |
| **Nanite** | `r.Nanite.RasterIndirectionMultiplier` | `1.1` | `meshlet.rs` |
| **Water** | `r.Water.SingleLayer.DepthPrepass` / `ShadersSupportVSMFiltering` / `VSMFiltering` | `True` / `True` / `True` | `water.rs` + `megalights_substrate.rs` (`RoughRefractionGlass`) |
| **RayTracing** | `r.RayTracing` / `Culling` / `Culling.Radius` / `Culling.Angle` | `True` / `3` / `10000` / `2` | `cwbvh_batch_ray.rs` |
| **RayTracing Niagara** | `r.RayTracing.Geometry.Niagara{Ribbons,Sprites,Meshes}` | `0` | `flux_swarm.rs` |
| **TSR** | `r.TSR.History.SampleCount` / `FrameRateCap` / `MaxParralaxVelocity` / `Period` | `32` / `30` / `2` / `3` | `cine_postprocess.rs` / `frame_pipeline_1000fps.rs` |
| **Virtual Textures** | `r.VirtualTextures` / `bEnableVirtualTextureOpacityMask` | `True` / `True` | `textures.rs` / `vram_lean.rs` |
| **Buffers** | `r.DefaultBackBufferPixelFormat` / `r.GBufferFormat` | `4` / `3` | `wgpu_backend.rs` |
| **Foliage** | `grass.Enable` | `0` (replaced by PCG) | `pcg_graph.rs` |

### 2.2 Physics Surfaces, Collision Channels & Soundscape (`DefaultEngine.ini` / `DefaultGame.ini` / `DefaultGameplayTags.ini`)
- **8 `PhysicalSurfaces`:** `Dirt`, `Grass`, `Gravel`, `LooseRock`, `SolidRock`, `Mud`, `Water`, `WaterShallow` (`10` `PhysicalMaterial` assets including `PM_Boulder`, `PhysMat_GravelOxidized`).
- **2 Custom Trace/Object Channels:** `Traversable` (`ECC_GameTraceChannel1`, Trace) and `ExclusionMask` (`ECC_GameTraceChannel2`, Object — used by PCG exclusion masks).
- **7 `Soundscape` Palettes & `23` Gameplay Tags:** `amb_ss_palette_{cave,foliage,insects,water,wildlife_close,wildlife_far,wildlife_distant}`, driven by tags `Soundscape.{Cave,Global,Grotto,IntroCam,OpenAir,RiverbedCanopyDense,RiverbedCanopyLight,TrenchCanopyDense,TrenchCanopyLight}` and `NPC.NPC_Wind.{Wind Speed,Wind Speed Scale,Wind Turbulence Frequency,Wind Turbulence Scale}`.

---

## 3. Hierarchical PCG Pipeline & Assembly Architecture

Electric Dreams disables UE's legacy `LandscapeGrass` (`grass.Enable=0`) and builds the entire biome through **18 `PCGGraph` assets**, **6 `PCGBlueprintElement` custom nodes** (+ **2 custom subgraph nodes**), and **46 `PCGBlueprintSettings` assembly prefabs** driven by `DataLayers` (`DL_BloodCreek`, `DL_Cave`, `DL_DustyRiver`, `DL_LookoutPeak`, `DL_Mantle`, `DL_MysteryFalls`, `DL_River`).

### 3.1 Graph-by-Graph Topology (`18` `PCGGraph`s)

| Graph | Nodes | Key PCG Node Classes | Role in Pipeline |
|---|---|---|---|
| `PCGDemo_Ditch` | `391` | `PCGSplineSamplerSettings`, `PCGGetSplineSettings`, `PCGDistanceSettings`, `PCGDifferenceSettings`, `PCGUnionSettings`, `PCGSubgraphNode`, `PCGSpawnActorNode`, `PCGStaticMeshSpawnerSettings`, `PCGAttributeNoiseSettings`, `PCGMetadataMathsSettings` | Samples `Active_Spline`, spawns `16` `ASM_RiverEmbankment_*` / `ASM_LargeBoulder_01A` / `ASM_HornBeamJungle_*` / `ASM_FlowerBush_00` / `ASM_SmallCliff_02` assemblies via `SG_CopyPointsWithHierarchy` + `ApplyHierarchy`, stamps `MI_Dirt` decals, and outputs `CullGroundTagsZHeight` exclusion masks. |
| `PCGDemo_Forest` | `404` | `PCGGetLandscapeSettings`, `PCGSurfaceSamplerSettings`, `PCGSplineSamplerSettings`, `PCGNormalToDensitySettings`, `PCGDistanceSettings`, `PCGDifferenceSettings`, `PCGIntersectionSettings`, `PCGPointMatchAndSetSettings`, `PCGStaticMeshSpawnerSettings` | Hero trees (`SM_EuropeanHornbeam_*`, `SM_DeadTree_*`), `Elderberry`, `MossyForestBoulder`, `ForestRockFormation`, `DeadLeaves`, and mist cards modulated by `PCGDemo_ForestSettings` (`HeroTreesPerSquaredMeter`, `HeroRocksPerSquaredMeter`, `ClearingsSearchDistance`, `ClearingsSpacing`, `ClutterDensity`). |
| `PCGDemo_ForestCliffs` | `175` | `PCGGetLandscapeSettings`, `PCGSurfaceSamplerSettings`, `PCGNormalToDensitySettings`, `PCGPointSamplerSettings`, `PCGStaticMeshSpawnerSettings` | Steep-slope cliff & boulder tier (`PL_LargeCliff_01b..02e_PCG`, `LichenedForestBoulder`, `SM_Embankment_07`) with `PointFromPCGVolume` volume bounds. |
| `PCGDemo_MountainTrees` / `_Cliff_01c` | `48` / `49` | `PCGWorldRayHitSettings`, `PCGProjectionSettings`, `PCGSurfaceSamplerSettings`, `PCGStaticMeshSpawnerSettings` | Distant mountain slope tree/shrub projection onto background cliff meshes. |
| `ForestToMountainsSwitch` | `11` | `PCGNormalToDensitySettings`, `PCGPointFilterSettings`, `PCGAttributeFilterSettings`, `PCGMergeSettings` | Splits `Forest Points` vs `Mountain Points` by `Landscape Height` & normal thresholds. |
| `DiscardPointsInBumpyAreas` | `52` | `PCGProjectionSettings`, `PCGDifferenceSettings`, `PCGInnerIntersectionSettings`, `PCGBoundsModifierSettings`, `PCGTransformPointsSettings` | Rejects placement points on high-curvature / bumpy micro-terrain. |
| `PCGDemo_Background` | `68` | `PCGGetLandscapeSettings`, `PCGSurfaceSamplerSettings`, `PCGCreatePointsGridSettings`, `PCGSubgraphNode`, `PCGStaticMeshSpawnerSettings` | Macro vista layer (`Asmbl_BG_Hoodoo_01b/02b`, `Asmbl_BG_Mountain_01b`, `PL_Vista_Cliff_01c`, `VistaCliffs_01_PCG`) parameterized by `PCGDemo_BackgroundSettings` (`RangeLowerBound`/`RangeUpperBound`, `ClusterSearchDistance`, `StackDensity`, `DistantTransformsPower`). |
| `PCGDemo_Background_PlacementSubGraph` | `86` | `PCGMetadataRotatorSettings`, `PCGAttributeNoiseSettings`, `PCGBlueprintSettings` (`LookAt`), `PCGTransformPointsSettings` | Computes 2D `LookAt` orientation toward world origin + distance-scaled vertical lift (`DistantMoveUp`, `DistantSizeScale`). |
| `PCGDemo_Background_VariantsSubGraph` / `_NoCulling` | `49` / `41` | `PCGPointMatchAndSetSettings`, `PCGMatchAndSetWeighted`, `PCGAddTagSettings` | Weighted material-variant assignment (`MI_EuropeanHornbeam_TwoSided_ColorVar_00..05`). |
| `LargeAssemblyGraph` | `242` | `PCGSplineSamplerSettings`, `PCGDistanceSettings`, `PCGDifferenceSettings`, `PCGCopyPointsSettings`, `PCGSubgraphNode` | Hero multi-layer kitbashing (`BP_PCG_LargeAssembly`: `FallenTree_PCG`, `EmbankmentRoots_00/01`, `EmbankmentTree`, `HornbeamJungleV1`, `LargeGround`, `RockLayer2`) with toggles `Enable Cliff`, `Enable Landslide`, `Enable Fallen Trees`. |
| `SmallAssemblyGraph` | `8` | `PCGDataFromActorSettings`, `PCGCopyPointsSettings`, `PCGMeshSelectorByAttribute`, `PCGStaticMeshSpawnerSettings` | Lightweight hierarchical instancing via `SmallAssembly_PCG` + `BP_PCG_SmallAssembly`. |
| `PCGDemo_Ground` | `230` | `PCGWorldRayHitSettings`, `PCGProjectionSettings`, `PCGDistanceSettings`, `PCGDifferenceSettings`, `PCGSpawnActorNode`, `PCGStaticMeshSpawnerSettings` | Ravine floor rocks (`Rock_A/B/D_BP`), `DryRiverBed`, `BeachSandWithPebbles`, `CloverVarieties`, `MI_Leakage_8k` decals, `SM_WaterPlane_01` puddles, and `PCG_GroundBump_01_PCG` subgraph. |
| `PCGDemo_FogCards` | `53` | `PCGGetLandscapeSettings`, `PCGSurfaceSamplerSettings`, `PCGBlueprintSettings` (`LookAt`), `PCGStaticMeshSpawnerSettings` | Places `SM_MistCard_v2` with `MI_MistCard_RGBTiling`, camera/origin `2D Look At`, and `bAffectDynamicIndirectLighting=false`. |
| `SplineExampleGraph` | `21` | `PCGSplineSamplerSettings`, `PCGAttributeGetFromPointIndexSettings`, `PCGSubgraphNode`, `PCGStaticMeshSpawnerSettings` | Canonical `Spline` -> `SG_CopyPointsWithHierarchy` -> `ApplyHierarchy` -> `PL_MediumGround_01_PCG` reference graph. |
| `SG_CopyPointsWithHierarchy` / `DistanceToNeighbors` | `6` / `5` | `PCGCopyPointsSettings`, `PCGDistanceSettings`, `PCGProjectionSettings`, `PCGBlueprintSettings` | Custom reusable subgraphs preserving `ActorIndex`, `ParentIndex`, `HierarchyDepth`, `RelativeTransform`, `IgnoreParentRotation`, `IgnoreParentScale`, and neighbor distance attributes. |

### 3.2 Custom `PCGBlueprintElement` Nodes (`Content/PCG/Assets/PCGCustomNodes/`)
- `SG_CopyPointsWithHierarchy` + `PostCopyPoints-OffsetIndices` + `ApplyHierarchy`: Recursive assembly expansion tracking `HierarchyDepth`, `ParentIndex`, `ActorIndex`, and relative transforms without flattening nested kitbashes.
- `LookAt`: `2D Look At` orientation node (`Forward X` toward `Look at Target`) used by `PCGDemo_Background_PlacementSubGraph` and `PCGDemo_FogCards`.
- `PointFromPCGVolume`: Extracts local bounds (`Box`) from owning PCG volume actor.
- `PointNormalToColor`: Encodes surface normal into point color attribute for downstream material/PCG filtering.
- `Passthrough`: Conditional branch gate (`Cancel Branch Execution when Disabled`).

---

## 4. Substrate & Dynamic Layering Material Recipes

All `42` `Material` assets in Electric Dreams store `StrataMaterialInput` / `ConvertedStrataMaterialInfo` (UE 5.9 `Substrate`, `170 B/px` budget in `DefaultEngine.ini`). Key production recipes:

1. **Dynamic Wet Mossy Cliff & Boulder (`M_MS_Default_Material_VT_DynamicLayering` + `MF_WaterEffect` + `MF_DFAO_MossGrowth` + `M_BlendMossFuzz`):**
   - Base Megascans rock/cliff VT (`T_IcelandicQuarryRock_01_*`, `T_MossyForestBoulder_04_*`, `T_DryRiverBed_01_*`) modulated by `MF_DetailNormalRoughness` and `MF_Custom_ObjAdjustments`.
   - `MF_DFAO_MossGrowth` uses DFAO (`Moss DFAO Contrast`) + noise (`T_CloudsGrey_01`, `Moss Breakup Scale`) to blend `T_NordicMoss_01_*` / `T_Lichen_01_*` with `Fuzz Amount`, `Fuzz Color`, `Fuzz Roughness`, `Material Layer F0`, `Material Layer F90`.
   - `MF_WaterEffect` & `M_MS_Default_Material_VT_WaterTest` layer `ClearCoat` / `ClearCoatRoughness` water films, `Leakage Mask`, and `Algae` tinting over rock crevices.
2. **Rain Puddle & Single-Layer Swamp Water (`M_PuddleWater` + `M_MudPuddle_01_PCG`):**
   - `MSM_SingleLayerWater` shading model with `IOR`, `WaterExtinction`, `ColorScaleBehindWater`, `T_SwampWater_01_{BC,N,AoRDp}`, and animated `T_RippleNormals` (`Ripple Flatness`, `Ripple Speed`, `Ripple Tiling`) blended via `BlendAngleCorrectedNormals`.
3. **Two-Sided Subsurface Foliage (`M_MS_CustomFoliage*` + `M_Foliage`):**
   - `BLEND_Masked` + `MSM_SubsurfaceProfile`, `MF_TwoSided_Leaves`, `MF_CustomTranslucency` (`Translucency Strength`, `Translucency Desaturation`), `MF_SimpleWind` / `MF_WindGust`, `MF_WorldspaceColorVariation`, and `bNormalCurvatureToRoughness`.
4. **Opal Iridescent Substrate (`M_Substrate_ShaderBall_Opal`):**
   - Hexagonal stochastic UV tiling (`MF_HexSample_RGB`, `MF_HexSample_NRM`, `MF_HexMask`, `MF_UVRandom`) feeding `IOR`, `BaseRoughness`, and `MSM_SubsurfaceProfile` interior/surface normal dual-slab shading.
5. **Material Layer Stack (`MLA_Master`, `MLA_Rock_01*`, `MLA_Rock_02`, `MLA_Lichen_01`, `MLBA_Master`):**
   - `EMaterialFunctionUsage::MaterialLayer` + `MaterialLayerBlend` (`MF_Blend_Through_Input`) unifying rock, sand, and lichen strata.

---

## 5. Exact Mapping onto Foreplay Crates

| Electric Dreams Subsystem | Foreplay Crate & Module | Exact Symbol / Struct Mapping | Status & Gaps |
|---|---|---|---|
| **Hierarchical Spline -> Ditch -> Forest -> Ground PCG** | `foreplay-core::pcg_graph` ([pcg_graph.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/pcg_graph.rs)) | `PcgGraph`, `PcgStage` (`FilterSlopeAndAltitude`, `ModulateDensityFbm`, `CarveSplineCorridor`, `SelfPruneBounds`), `BiomePcgGraphConfig`, `BiomeLayerSpec`, `execute_biome_pcg_pipeline`, `prune_points_against_blockers` | Ready (`MPL-2.0`). `island_groundcover_preset` mirrors the 5-tier cascade; adding a `RavineDitch` spline corridor + `CullGround` vertical Z-clearance mask maps directly onto `CarveSplineCorridor` + `prune_points_against_blockers`. |
| **46 Assembly Prefabs (`HierarchyDepth`, `ParentIndex`) & Water/River Carving** | `foreplay-core::pcg_biome_assemblies` ([pcg_biome_assemblies.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/pcg_biome_assemblies.rs)) | `BiomeDefinition`, `BiomeTaxonomyResolver`, `NaniteAssemblyPrefab`, `expand_nanite_assemblies`, `MAX_NANITE_ASSEMBLY_TRANSFORMS` (`65,535`), `PcgWaterRiverSampler`, `ProceduralRiverGenerator` (`canyon_v_gorge`) | Ready (`MPL-2.0`). `expand_nanite_assemblies` natively handles recursive sub-assembly hierarchies (`SG_CopyPointsWithHierarchy` + `ApplyHierarchy` equivalent) with `meshlet_group_id` instancing. |
| **`SP_HoverDrone`, `SP_Camera`, `SP_Interpolators`** | `foreplay-core::ue59_world_cameras_mass` ([ue59_world_cameras_mass.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/ue59_world_cameras_mass.rs)) & `camera_rig.rs` | `GameplayCameraStack`, `GameplayCameraPose`, `TraumaPerlinShake`, `LandmassSplineBrush` (`MinCarveRoad` / `AlphaLerp`) | `GameplayCameraStack` & `TraumaPerlinShake` map `ASPPlayerCameraManager` + `DroneAmbientCameraShake`; `TGenericIIRInterpolator` / `FDoubleIIRInterpolator` (`1/120 s` substepped rewind) and `AHoverDronePawn` XY-plane tilt flight are captured in [pcg_graphs_and_substrate_catalog.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/electric-dreams-pcg/pcg_graphs_and_substrate_catalog.json) for `camera_rig.rs` / drone preset parity. |
| **`Substrate` Dual/Triple-Slab BSDF (`170 B/px`)** | `foreplay-render::megalights_substrate` ([megalights_substrate.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/megalights_substrate.rs)) | `SubstrateMaterialGraph`, `SubstrateOperator` (`Slab`, `HorizontalMix`, `VerticalLayer`), `SubstrateSlabKind` (`StandardDfgPbr`, `ClearCoatSlab`, `SheenFuzzSlab`, `DualLobeSkinSss`, `ThinFilmIridescence`, `RoughRefractionGlass`, `StochasticMicrofacetGlint`) | Ready (`MPL-2.0`). Every Electric Dreams recipe (`wet_mossy_cliff_rock`, `rain_puddle_swamp_water`, `two_sided_forest_foliage`, `opal_iridescent_shaderball`) compiles cleanly through `SubstrateMaterialGraph::compile_and_simplify` with strict `(1 - F_top) * T_top` energy conservation. |
| **`Lumen` GI, `VSM`, `HeterogeneousVolumes`, `AVBOIT`** | `foreplay-render::lumen_vsm_hair_volumes` ([lumen_vsm_hair_volumes.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/lumen_vsm_hair_volumes.rs)) | `LumenCardAxis`, `octahedral_encode`/`octahedral_decode`, `HeterogeneousVolumeGrid3D`, `AvboitPixelAccumulator`, `VrsShadingRateImage` | Ready (`MPL-2.0`). Replaces `PCGDemo_FogCards` (`SM_MistCard_v2`) either via `AvboitPixelAccumulator` (order-independent transparent mist cards) or true `HeterogeneousVolumeGrid3D` raymarching. |
| **Holographic Preview (`HoloPrism` / Roadmap `#264`)** | `docs/ports/03_300_gaps_and_moonshots_roadmap.md` (`#264`) | Translucent holographic ghost-timeline preview over `CoW` `simd_multiverse_cow.rs` forks | Planned in [03_300_gaps_and_moonshots_roadmap.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/03_300_gaps_and_moonshots_roadmap.md#L930-L932); `gen2_moonshots.rs` / `HoloPrism` is not yet implemented in `crates/` (tracked for future moonshot wave, where PCG spline/ditch edits and drone paths can preview counterfactual `CoW` terrain/wetness states). |
