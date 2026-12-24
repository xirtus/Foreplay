# FluidFlux (UE5) — Offline Exhaustion Specification & Foreplay Gap Checklist

> **Lane 35A Audit Target (Read-Only Source):** `/Users/xmacbookm5/Documents/Unreal Projects/HyperGameDevSuiteCoreGDSC/Content/FluidFlux/` (`863` files: `851` `.uasset`, `12` `.umap`; **SHA-256 100% matched** (`863/863`) against `port_mounts/port-archives/fluid-flux/reference/index.sqlite`)
> **Foreplay Comparison Targets:** [fluid_flux_gpu.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/fluid_flux_gpu.rs), [fluid_particles_gpu.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/fluid_particles_gpu.rs), [water.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/water.rs), [fluid_surface.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/fluid_surface.rs), [hyper_land.wgsl](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-player/src/hyper_land.wgsl), [hyper_land.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-player/src/hyper_land.rs), [hyper_draw.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-player/src/hyper_draw.rs)
> **Cooked Mesh Output (Git-Ignored):** `port_mounts/port-archives/fluid-flux/scene/` (`12` validated `FPUE5MSH` `.fpm` meshes + `mesh-index.json` + `mesh-bounds.json`; **zero raw `.uasset`/`.umap` bytes stored in repo**)

---

## 1. Complete Asset & Class Inventory (`Content/FluidFlux/`)

Binary package parsing (`ue5=1009` for untouched FluidFlux pack assets; `ue5=1018` for re-saved maps/core BPs) across all `863` files (`421.95 MB`):

| Asset Class | Count | Role |
|---|---:|---|
| `MaterialFunction` | 250 | SWE integration, wave damping, foam advection, caustics, meniscus, optical scattering, Gerstner cascades |
| `Material` | 115 | Master water (`M_FluxSurfaceOver`, `M_FluxSurfaceUnder`), post-process (`M_FogVolumePostprocess`), SWE passes, photoscan rock/palm |
| `Blueprint` | 96 | Core domains (`BP_FluxSimulationDomain`, `BP_FluxCoastlineDomain`, `BP_FluxSurface`, `BP_FluxOceanWave`), modifiers, buoyancy, interaction |
| `Texture2D` | 81 | Baked domain height/velocity/coastline maps, rock/palm/boat/crate PBR maps, foam/detail wave maps |
| `MaterialInstanceConstant` | 73 | Surface template instances (`MI_OceanOver_*`, `MI_RiverSurfaceOver`, `MI_WaterOver`, `MI_WaterfallOver`), decals, underwater volumes |
| `StaticMesh` | 38 | Rocks, boat, palm, fish, crate, ball, bottle, river bed, glass containers, LOD grid planes |
| `NiagaraScript` | 37 | Fluid force/state/collision/fish/plant/rain modules (`NMS_FluxStateData`, `NMS_FluxForce`, `NMS_FluxFoamUpdate`, etc.) |
| `PDA_FluxSurfacePreset_C` | 29 | Water absorption / scattering / phase-g / clarity / overlay color presets (`CP_*`) |
| `NiagaraSystem` | 17 | Foam, splashes, rain, bubbles, fishes, duckweed, dust, plant bending, plankton, floating meshes, infinite grid, SDF rasterizer, readback |
| `World` (`.umap`) | 12 | 8 showcase maps, 2 use-case maps, 2 offline texture/profile generator maps |
| `SoundWave` / `SoundCue` / `SoundAttenuation` | 22 | Spatialized river/waterfall/ocean audio cues & attenuation profiles |
| `AnimSequence` / `BlendSpace1D` / `AnimBlueprint` | 14 | Swimming/treading mannequin animations (`ABP_FluxSwimming`) |
| `UserDefinedStruct` / `UserDefinedEnum` | 21 | `BS_FluxRectBlend`, `BS_FluxBuoyancyPontoon`, `BS_FluxPhysicsPacket`, `BE_FluxShape`, `BE_FluxMode`, `BE_SurfaceMesh`, `BE_SurfaceDensity`, `BE_UnderwaterVisibility` |
| `EditorUtilityBlueprint` / `EditorUtilityWidgetBlueprint` / `WidgetBlueprint` | 11 | Surface/buoyancy editor tools, exporters, demo HUD & preset selector |
| `MaterialParameterCollection` | 4 | `MPC_FluidFlux`, `MPC_Weather`, `MPC_Glass`, `MPC_Helicopter` |
| `NiagaraEmitter` | 4 | Base reusable Niagara emitters (`NE_Bubbles`, `NE_FluxEmitter`, `NE_FluxFloatingMeshes`, `NE_FluxData`) |
| `PDA_FluxSimulationState_C` / `CoastlineState` / `WaveProfile` / `BuoyancyData` / `SDF` | 10 | Baked states, wave-breaking lookup profiles, pontoon buoyancy configs, tunnel SDF |
| Other (`InputAction`, `InputMappingContext`, `SkeletalMesh`, `Skeleton`, `PhysicsAsset`, `PhysicalMaterial`, `VolumeTexture`, `LevelSequence`, `MapBuildDataRegistry`, `LandscapeLayerInfoObject`, `Curve*`, `RenderTarget*`) | 19 | Demo inputs, mannequin physics/swimming rig, baked caustics/ocean `VolumeTexture`s |

---

## 2. Level (`.umap`) Inventory & Per-Map Simulation Overrides (`12` Maps)

| Level (`.umap`) | UE5 | Size (MB) | Obj | Simulation / Coastline / Ocean Configuration | Modifiers, Niagara & Environment Mesh Counts |
|---|---:|---:|---:|---|---|
| `Demo/Maps/FluxWaterfallMap.umap` | 1018 | 2.22 | 759 | `BP_FluxSimulation`: `AreaResolution=[1024, 256]`, `AreaWorldSize=[51200, 12800]` cm (`512×128 m`), `AreaWorldPixelSize=50 cm`, `AreaWorldHeight=6250 cm`, `AreaWorldSlope=0.8`, `SlopeScale=-1`, `SimulationDeltaTime=0.17`, `IterationsPerFrameMax=3`, `Friction=0.0015`, `FoamFadeSpeed=0.0009`, `WetmapDryingSpeed=0.1`, `WetmapDryingDelay=0.5`, `VelocityLimit=4.0`, `AccelerationLimit=10.0`, `FluidTransportLimit=350.0`, `SurfaceSmoothing=0.4`. `BP_FluxSurface_River`: `MI_WaterfallOver/Under`, `CP_OceanBlue_02` + `CP_RiverGrey_01`, `InfiniteGridLevelsOver=2`, `Under=1`, `Scale=14`. `BP_FluxInteractionCapture`: `768×768`, `WorldPixelSize=8`, `AreaSize=6144`, `AreaHeight=3500`. | `BP_FluxModifierSource` (`Vel=[-0.2, 0]`, `Scale=[500, 6500, 200]`), `M_FluxModifierWhirlpool` (`Scale=[2000, 20500, 200]`), `NS_FluxSplashArea` (×2, `SpawnRate=50, 60`), `NS_FluxRain` (`900`), `NS_FluxDust` (`70`), `NS_FluxFishes` (`4`), `NS_FluxPlantBending` (`500`), `NS_FluxFloatingMeshes`. Meshes: `SM_GroundRevealRock001` (9), `002` (96), `SM_River_Rock_01` (47). |
| `Demo/Maps/FluxCoastlineMap.umap` | 1009 | 36.68 | 2757 | `BP_FluxCoastlineDomain`: `CoastlineMap_Coastline` (`512×512`, `WorldPixelSize=600 cm`, `3072×3072 m`, `CoastlineMaxWidth=18000 cm`, `DistanceFieldEdgeIterations=12`, `WaterSurfaceHeight=1000`). `BP_FluxSimulationDomain` (baked `CoastlineMap_Simulation`, editor-only): `512×256`, `20480×10240×5000 cm`, `IterationsPerSecond=220`, `dt=0.08`, `AreaWorldSlope=1.1`, `FoamFadeSpeed=0.0015`, `FoamShallowDepth=350`, `FoamShallowGenerate=0.07`. `BP_FluxOceanWave`: `OceanWaveRange=27000`, `Falloff=22000`, `Wind=[-100, 100]`, `Speed=0.3`, `ShoreColorHeight=1200`. `BP_FluxSurface_Coastline`: `CP_OceanBlue_07` + `CP_ShoreGreen_06`. `InteractionCapture`: `1024×1024`, `AreaSize=6144`. | `BP_FluxModifierSource` (`Edge=0.5`, `Scale=[2500, 5000, 100]`), `BP_FluxModifierWave` (`VelScale=0.04`), `NS_FluxSplashArea` (×3, `30, 120, 120`), `NS_FluxFishes` (`3`), `NS_FluxPlantBending` (`300, 1000`), `NS_FluxFloatingMeshes` (`20, 50`), `NS_FluxSimulationPlankton` (`300`), `NS_FluxDust` (`15`). Meshes: `SM_GroundRevealRock001` (29), `002` (5), `SM_River_Rock_01` (36), `SM_Palm` (16), `SM_Crate` (3). |
| `Demo/Maps/FluxIslandMap.umap` | 1018 | 5.75 | 1373 | `BP_FluxSimulation`: `IslandMap_Flux` (`512×512`, `10240×10240×1700 cm`, `IterationsPerSecond=140`, `dt=0.17`, `AreaWorldSlope=2.3`, `Friction=0.0004`, `FoamFadeSpeed=0.0004`, `FoamWaveGenerate=0.5`, `WetmapDryingSpeed=0.07`, `WetmapDryingDelay=0.2`, `AccelerationLimit=10`, `FluidTransportLimit=140`, `EvaporationHeight=0.02`, `SurfaceSmoothing=0.5`, `AreaBlend=[0.1,0.1,0.1,0.1]`). `BP_FluxOceanWave`: `120 Hz`, `WaveLength=12000`, `Height=220`, `Range=20000`, `Falloff=50000`, `Wind=[30,-100]`, `Drag=0.001`, `Speed=0.22`. `BP_FluxSurface_Ocean`: `CP_OceanBlue_05` + `CP_OceanBlue_07` + `CP_RiverRed`. | `BP_FluxModifierForce`, `BP_FluxModifierWave` (`15000×15000`), `NS_FluxFoam` (`160, 1500`), `NS_Bubbles` (×6), `NS_FluxSplashArea` (`300, 180`), `NS_FluxFishes` (×2, `2`), `NS_FluxPlantBending` (×4), `NS_FluxFloatingMeshes`, `NS_FluxSimulationPlankton` (`600`), `NS_FluxDust` (`50`). Meshes: `SM_Boat` (1), `SM_Crate` (1), `SM_Palm` (6), `SM_Leaf` (5), `SM_GroundRevealRock001` (5), `002` (42), `SM_River_Rock_01` (18). |
| `Demo/Maps/FluxOceanMap.umap` | 1009 | 1.08 | 442 | `BP_FluxOceanWave`: `M_TextureWaveGenerator` (non-Substrate), `HighPrecision=true`, `OceanWaveLength=45000` (`450 m`), `OceanWaveHeight=1100` (`11 m`), `WindSurface=0.1`, `Wind=[-10, -200]`, `WindDrag=1.0`, `Speed=0.12`. `BP_FluxSurface_Ocean`: `DomainSize=[3000000, 3000000, 50000]` (`30×30 km`), `MI_OceanOver_Waves_Large` / `MI_OceanUnder_Waves_Large`, `InfiniteGridMeshScale=20`, `CP_OceanBlue_07` + `CP_RiverBlack`. `InteractionCapture`: `AreaSize=4096`, `WorldPixelSize=8`. | `NS_FluxRain` (`1500`), `NS_FluxDust` (`50`), `NS_FluxFishes` (`5`), `NS_FluxFloatingMeshes` (`100`). |
| `Demo/Maps/FluxBeachMap.umap` | 1009 | 2.99 | 762 | `BP_FluxSimulation`: `1024×256`, `20480×5120×1400 cm`, `dt=0.17`, `IterationsPerFrameMax=3`, `AccumMax=2`, `AreaWorldSlope=1.5`, `Damping=0.0055`, `Friction=0.00045`, `FoamFadeSpeed=0.0001`, `FoamShallowDepth=30`, `FoamShallowGenerate=0.15`, `FoamWaveGenerate=0.5`, `WetmapDryingSpeed=0.08`, `WetmapDryingDelay=0.4`, `FluidTransportLimit=120`, `SurfaceSmoothing=0.6`, `AreaBlend={X-:0.15, X+:0.15, Y+:0.30}`. `BP_FluxOceanWave`: `WaveLength=12000`, `Height=220`, `Offset=-20`, `Wind=[-30,-40]`, `Drag=0.02`, `Speed=0.22`. `BP_FluxSurface_Ocean`: `CP_ShoreDirt_02` + `BP_FluxSurfaceCutMask`. | `BP_FluxModifierWave` (`Scale=[20000, 3000, 1]`, `VelScale=0.10`, `WaveCalming=0.011`, `BlendY+=0.15`), `BP_FluxBoatPawn`, `BP_FluxCrate`, `NS_Bubbles` (×2), `NS_FluxRain` (`1200`), `NS_FluxFishes` (`5, 5`), `NS_FluxPlantBending` (`580, 800`), `NS_FluxSplashArea` (`200, 140`), `NS_FluxFloatingMeshes`. Meshes: `SM_Palm` (4), `SM_Leaf` (2), `SM_GroundRevealRock001` (3), `002` (33), `SM_River_Rock_01` (5). |
| `Demo/Maps/FluxRiverDynamicMap.umap` | 1009 | 1.08 | 549 | `BP_FluxSimulation`: `512×256`, `10240×5120×1250 cm`, `IterationsPerSecond=150`, `dt=0.2`, `AreaWorldSlope=1.5`, `Friction=0.0002`, `FoamFadeSpeed=0.0015`, `FoamShallowGenerate=0.08`, `WetmapDryingSpeed=0.1`, `WetmapDryingDelay=0.5`, `SurfaceSmoothing=0.3`. `BP_FluxSurface_River`: `CP_RiverGrey_03` + `CP_RiverBlue`. `InteractionCapture`: `AreaSize=3072`. | `BP_BreakableDam`, `BP_FluxRotatorActor` (`Radius=225`), `BP_FluxModifierSource` (×2, `Circle Edge=12 Scale=[400,400,100]` and `Edge=1 Scale=[350,350,100]`), `NS_FluxDuckweed` (`2500`), `NS_FluxRain` (`900`), `NS_FluxSplashArea` (`150, 25`), `NS_FluxPlantBending` (`600, 400, 200`). Meshes: `SM_GroundRevealRock001` (13), `002` (22), `SM_River_Rock_01` (23). |
| `Demo/Maps/FluxRiverStaticMeshMap.umap` | 1009 | 0.83 | 418 | Baked river (`RiverMap_Flux` `512×256`, `10240×5120×1250 cm`, `Slope=1.75`) + `BP_FluxSurfaceMeshGenerator` (`MI_RiverSurfaceOverStatic`). | Rocks: `SM_GroundRevealRock001` (13), `002` (21), `SM_River_Rock_01` (23). |
| `Demo/Maps/FluxSectionMap.umap` | 1018 | 0.83 | 249 | Cutaway aquarium/section (`128×128`, `2560×2560×600 cm`, `Slope=2.3`, `dt=0.15`), `InteractionCapture` (`3072`). | `NS_FluxDuckweed` (`3000`), `NS_FluxRain` (`500`), `NS_FluxPlantBending` (`800`), rocks (`001`×3, `River_Rock_01`×2). |
| `Demo/Maps/UseCases/UseCase_01_Buoyancy.umap` | 1009 | 1.66 | 416 | `BP_FluxSimulationDomain` + `BP_FluxSurface_Water` + `BP_FluxBuoyancyActor` + `NS_FluxDefault` buoyancy testbed. | `SM_FluxPlane1024x1024` (4), `SM_FluxPlane512x512` (12). |
| `Demo/Maps/UseCases/UseCase_02_InverseTube.umap` | 1009 | 1.92 | 270 | `BP_FluxGlassSplineActor` (`SM_Tunnel_Frame` + `SDF_Tunnel`) + source (`Volume=-10`) + `AreaWorldHeight=1800`. | `SM_FluxPlane1024x1024` (1), `SM_FluxPlane512x512` (3). |
| `Demo/Tools/CausticsGenerator/Maps/FluxCausticsGeneratorMap.umap` | 1009 | 0.09 | 119 | Offline flipbook/volume caustics baking rig (`BP_FluxTextureGenerator`). | DirectionalLight (`Intensity=1.0`), PostProcess (`Exposure 0.3..0.7`). |
| `Tools/WaveProfile/WaveProfileMap.umap` | 1009 | 0.41 | 65 | Offline forward/inverse breaking-wave profile LUT generator (`BP_FluxWaveProfileGenerator`). | DirectionalLight (`bAtmosphereSunLight=false`). |

---

## 3. Core Blueprint CDO & DataAsset Exact Defaults (`BP_Flux*` & `PDA_Flux*`)

### 3.1 Shallow-Water Simulation Domain (`BP_FluxSimulationDomain.uasset`)

| Property Name | CDO Default | Map Range Observed | Meaning / Units |
|---|---|---|---|
| `AreaResolution` | `[256, 256]` | `[128,128]` .. `[1024,256]` | Ping-pong grid texels `(nx, ny)` |
| `AreaWorldSize` / `AreaWorldSize(m)` | `[256.0, 256.0]` | `[2560,2560]` .. `[51200,12800]` cm | World domain extent (`100 cm = 1 m`) |
| `AreaWorldPixelSize` | `20.0` | `20.0` .. `50.0` cm | Cell spacing (`0.20..0.50 m`) |
| `AreaWorldHeight` | `1500.0` | `600.0` .. `6250.0` cm | Vertical terrain/water depth range (`6..62.5 m`) |
| `AreaWorldSlope` / `SlopeScale` | `1.0` / `35.0` | `0.8..2.3` / `-1.0..35.0` | Gravity-slope projection scale |
| `IterationsPerSecond` | `120` | `120..220` Hz | Fixed SWE substep frequency |
| `IterationsPerFrameMax` / `IterationsAccumulatedMax` | `4` / `4` | `2..4` | Substep frame & backlog caps |
| `SimulationDeltaTime` | `0.18` | `0.08..0.20` | Internal integration step scale |
| `Gravity` | `9.807` | `9.807` m/s² | Gravitational acceleration |
| `Damping` / `Friction` | `0.02` / `0.0005` | `0.0055..0.02` / `0.0002..0.0015` | Linear damping & quadratic bed drag |
| `VelocityLimit` / `AccelerationLimit` | `10.0` / `16.0` | `4.0..10.0` / `10.0..16.0` | Stability velocity & acceleration clamps |
| `FluidTransportLimit` | `500.0` | `120.0..500.0` | Per-step mass transport cap |
| `OvershootingEdge` / `OvershootingBlend` | `2.0` / `0.3` | `MF_ShallowIntegrateVelocity`: `40.0` / `0.2` | Steep cliff waterfall velocity blend (`HC - HL > Limit && HC > HR`) |
| `EvaporationHeight` | `0.001` | `0.001..0.02` | Dry-bed depth drain per tick |
| `FoamShallowDepth` / `FoamShallowGenerate` / `FoamFadeSpeed` | `400.0` / `0.1` / `0.001` | `30..400` / `0.07..0.15` / `0.0001..0.0015` | Shoreline foam thresholds & decay |
| `WetmapDryingDelay` / `WetmapDryingSpeed` | `1.0` / `0.0005` | `0.1..1.0` / `0.0005..0.1` | Shore wetness hysteresis delay & drying rate |
| `PreparationStepsCount` / `ReferencePlane` | `20` / `0.25` | `0.25..0.5` | Warmup pre-steps & height reference fraction |
| `RuntimeCaptureDelay` / `HeightmapUpdateFrequency` | `0.2` s / `0.4` s | `0.1..1.0` | Ground heightmap recapture cadence |
| `IntegrationFloatPrecision` / `UseSubstrate` | `true` / `true` | `true` | FP32/FP16 integration + UE Substrate paths |

Additional shader constants extracted from `Simulation/Functions/`:
- **`MF_DampWave.uasset`:** `Edge = 0.15`, `Scale = -0.1`, `Scale2 = 0.1` (asymmetric slope opposing-wave attenuation + oscillatory sign-reversal zeroing).
- **`MF_ShallowIntegrateVelocity.uasset`:** `Gravity = 9.8`, `DeltaTime = 0.2`, `VelocityClamp = 8.0`, `ScaleZ = 500.0`, `Damping = 0.05`, `Friction = 0.005`, `AccelerationClamp = 20.0`, `OvershootingBlend = 0.2`, `OvershootingLimit = 40.0`.
- **`MF_ShallowIntegrateHeight.uasset`:** `FluxEnergy = 1.0`, `EvaporationHeight = 0.01`, `DeltaTime = 0.1`.
- **`M_HeightWetUpdate.uasset`:** `DryingSpeed = 0.0001`, `DryingOffset = 10.0`, `MinWater = 0.1`, `NoWaterBlend = 0.7`, `FoamThickness = 1.0`, `Thickness = 5.0`, `BorderBlend = 2.0`, `DryingBlur = 0.1`, `WetnessLimit = 100.0`.

### 3.2 Coastline, Ocean Waves & Wave-Breaking Profiles

- **`BP_FluxCoastlineDomain.uasset`:** `AreaResolution=[512, 512]`, `AreaWorldSize=[512, 512]` (map override `307200×307200 cm`), `AreaWorldPixelSize=500`, `AreaWorldHeight=10000`, `MaxTileSize(m)=500`, `CoastlineMaxWidth=4000` (map `18000`), `DistanceFieldFullPrecision=true`, `DistanceFieldEdgeIterations=16`, `HeightmapUpdateFrequency=0.4`, `RuntimeCaptureDelay=0.5`, `PostLoadRefreshDelay=5.0`.
- **`MF_CoastlineWater.uasset`:** `WaveProfileWidth=500.0`, `WaveGroundPrediction=200.0`.
- **`BP_FluxOceanWave.uasset`:** `UseRenderTarget=true`, `UseSubstrateMode=true`, `TextureResolution=256`, `UpdateFramerate=60.0` (`TickInterval=0.02`, map override `120 Hz`), `OceanWaveLength=11500.0` (ocean map `45000`), `OceanWindChoppiness=1.5`, `OceanWaveHeight=230.0` (ocean map `1100`), `OceanWaveRange=80000.0`, `OceanWaveFalloff=40000.0`, `OceanWaveDetails=1.3`, `OceanWaveWindSurface=1.0`, `OceanWaveWindDirection=[-150.0, 50.0]`, `OceanWaveWindDrag=0.5`, `OceanWaveAnimationSpeed=0.25`, `WaveProfile=WP_DefaultWaveProfile`, `WaveProfileSize=600.0`, `WaveMovementSpeed=0.245`, `WaveAnimationSpeed=0.7`, `WaveProfileAreaWidth=450.0`, `WaveProfileAreaBlend=3.0`, `WaveAnimationDistance=2.3`, `ShoreGroundPrediction=250.0`, `ShoreColorDistance=20000.0`, `ShoreColorHeight=1600.0`, `BlendServerState=0.2`, `ServerTimeOffset=1e10`.
- **`MF_GerstnerOcean.uasset`:** `GerstnerNormalScale=1.0`, cluster 0 defaults `Direction_00=0.25`, `Direction_Offset_00=0.4`, `Speed_00=800.0`, `Wavelength_00=7550.0`, `Amplitude_00=48.0`, `Steepness_00=4.0`.
- **`PDA_FluxWaveProfile_C` (`WP_DefaultWaveProfile` / `WP_SimpleWaveProfile`):** `Frames=21`, `WaveHeight=1000`; `WaveProfileDecode`: `[-0.33032, 0.0, 0.47053, 0.12496]` (default) and `[-0.29168, 0.0, 0.41940, 0.12994]` (simple).

### 3.3 Surface Renderer, Modifiers & Dynamic Interaction

- **`BP_FluxSurface.uasset`:** `DomainSize=[1000,1000,1000]`, `ExtendVolumeSize=[1000,1000,1000]`, `InfiniteGridBoundsScale=100.0`, `InfiniteGridLevelsOver=5`, `InfiniteGridLevelsUnder=2`, `InfiniteGridMeshScale=12.0`, `MinRepositionDistance(km)=6.0`, `AudioFalloffDistance=500.0`, `InitVolumeRendered=true`, `IsBottomSurfaceVisible=true`, `IsUnderwaterVolumeVisible=true`, `UseVertexOffsetInRayTracing=true`. Templates: `BP_FluxSurface_{Coastline,Ocean,River,Water,Debug}`.
- **`BP_FluxModifier*` (`Source`, `Force`, `Wave`):**
  - `BP_FluxModifierComponent`: `SortPriority=1000`, `MaxSupportedPixelSize=1e7`.
  - `BP_FluxModifierSourceComponent`: `Edge=10.0`, `Intensity=1.0`, `Velocity=[0,0]`, `Mode=BE_FluxMode::NewEnumerator5` (`Adjust`), `Shape=BE_FluxShape::NewEnumerator1` (`Circle`).
  - `BP_FluxModifierForceComponent`: `Duration=-1.0`, `Intensity=1.0`, `MinVelocity=0.01`, `M_FluxModifierForce` / `M_FluxModifierWhirlpool`.
  - `BP_FluxModifierWaveComponent`: `Duration=-1.0`, `VelocityScale=0.085`, `WaveCalming=0.015`, `SimulationAreaBlend={X-:0.1, Y-:0.1, X+:0.1, Y+:0.1}`.
- **`BP_FluxInteractionCapture` / `BP_FluxSolverComponent` / `BP_FluxInteractionComponent`:**
  - `BP_FluxInteractionCapture`: `AreaResolution=512`, `AreaSize=1536.0`, `AreaHeight=1000.0`, `WorldPixelSize=6`.
  - `BP_FluxSolverComponent`: `SimulationResolution=256`, `SimulationFormat=RTF_R16f`, `NormalFormat=RTF_RGBA8`, `UpdateRate=60.0`, `FrameDelta=0.02`, `MaxIterationsPerFrame=2`, `TimeAccumulator=0.1`, `WaveTravelSpeed=1.0`, `WaveDamping=0.99`, `BorderFalloff=8.0` (`M_InteractionSolverRipple` uses `2.0`), `UseWorldPositionOffset=true`, `WorldPositionOffsetRange=0.25`.
  - `BP_FluxInteractionComponent`: `OwnerMinSpeed=1.0`, `OwnerScale=1.0`, `SourceSpeedLimit=50.0`, `SplashDetection=3.0`.
- **Tools (`BP_FluxJumpFloodComponent`, `BP_FluxHeightMapComponent`):**
  - `BP_FluxHeightMapComponent`: `AreaWorldHeight=2000.0`, `AreaWorldPixelSize=20.0`, `AreaWorldSize=[256, 256]`, `CaptureLimitTileSize=100000`.

### 3.4 Buoyancy, Vehicle, Swimming & Async Readback

- **`PDA_FluxBuoyancyData_C` Presets:**
  - `DA_BuoyancyBoat`: `5` pontoons (`R=70` at `[110,60,50]`, `[-190,80,50]`, `[115,-60,50]`, `[-190,-80,50]`; central `R=120` at `[-30,0,50]` with `DensityWeight=0.05`, `DragWeight=0.5`), `Density=0.24`, `Drag=0.1`, `DragAxes=[0.15, 0.5, 1.0]`, `Mass=6108.93`, `CenterOfMass=[-38.23, 0, 50]`.
  - `DA_BuoyancyCrate`: `1` pontoon (`R=70` at `[0,0,5]`), `Density=0.8`, `Drag=0.005`, `Mass=1436.75`.
  - `DA_BuoyancyRagdoll`: `8` skeletal bone pontoons (`spine_02` R=40, `neck_01` R=30, `lowerarm_l/r` R=17, `thigh_l/r` R=20.5, `calf_l/r` R=18), `Density=0.8`, `Drag=0.017`, `DragAxes=[0.5, 0.5, 1.0]`, `Mass=543.37`.
- **`BP_FluxBoatPawn` & `BP_FluxBuoyancyVehiclePawn`:** `MotorForwardForce=9000.0`, `MotorDepthDetection=-25.0`, `MotorLocation=[-250,0,20]`, `MotorRotationLimit=14.0`, `PhysicsReplicationMode=PredictiveInterpolation`, `ReplictationDelay=0.06`, `ReplicaitonSoft=0.65`, `RepSamplesCount=4`, `InputGamepadScale=3.0`.
- **`BP_FluxSwimmingComponent`:** `FloatingForce=35.0`, `FloatingDamping=8.0`, `FluidHeightToActivation=145.0`, `FluidHeightToDeactivation=130.0`, `DistanceToFluidActivation=50.0`, `ActorSurfacDistanceZOffset=-30.0`, `SwimmingRotationSpeed=180.0`, `MinDirectionLength=2.0`.
- **`BP_FluxDataComponent` / `BP_FluxDataAudioComponent`:** `FluxFluidHeight=-1e6`, `UseGroundMap=true`, `UseSDF=true`, `UseWave=true`; Audio readback: `SearchGridDivisions=10`, `SearchGridWidth=6000.0` (`60 m`), `SourceLocationChange=0.3`, `SourceVolumeChange=0.4`, `VelocityScale=0.002`.
- **`BP_FluxRotatorActor` / `BP_BreakableDam`:** Waterwheel `Radius=150.0` (river map `225.0`), breakable dam mesh actor.

---

## 4. Niagara Fluid Particle Ecosystem (`17` Systems, `4` Emitters, `37` Scripts)

All parameters below were decoded directly from `RapidIterationParameters` (`SortedParameterOffsets` + `ParameterData`) and `NiagaraSpriteRendererProperties` / `NiagaraMeshRendererProperties`:

| Niagara System (`NS_*` / `NE_*`) | Spawn Rate / Burst | Max Dist (cm) | Gravity / Buoyancy (cm/s²) | Drag / Friction | Curl / Velocity / Collisions | Lifetime & Size (cm) |
|---|---|---:|---|---|---|---|
| `Demo/Environment/Foam/NS_FluxFoam.uasset` | `SpawnRate=1.0` (map override `160..1500`) | `1500` | N/A (surface-locked) | `VelocityDecayDepth=50.0` | `SpeedLimit=1000`, `AccelLimit=9999`, `SpriteRot=[0, 360]` | `Life=7.0 s`, `Size=5..6 cm`, `Color=(0.99,1.0,0.97,1.0)` |
| `Demo/Environment/Splash/NS_FluxSplashArea.uasset` | `SpawnRate=1.0` (map override `25..300`) | `8000` | `Gravity=(0,0,-980.0)`, `FluidBuoyancy=30.0` | `FluidDrag=3.0`, `GroundFriction=0.2` | `FluidForce=10.0`, `VelocityScale=400`, `HeightDist=7`, `GroundRepulsion=0.04`, `GroundRestitution=0.17`, `SpeedLimit=1500` | `Life=5.0 s`, `InitOffsetZ=-5.0`, `VelDecayDepth=50.0` |
| `Interaction/Splash/Effects/NS_SimpleSplash.uasset` | `Burst=1` (per splash trigger) | `5000` | Ballistic curve | Curve-driven | `VelocityAligned` + `4×2` flipbook sub-image | `Life=0.35..0.44 s`, `Size=25..45 cm`, `SphereR=2.0` |
| `Demo/Environment/Rain/NS_FluxRain.uasset` | `SpawnRate` map `500..1500` | `1200` | `AccelLimit=10.0` | `LoopInBox` wrap | `NMS_RainCollision`: `Distance=15.0`, `SplashLifetime=0.65 s`, `VelocityScale=0.8` | `Life=5.0 s`, `Size=6..12 cm` |
| `Demo/Environment/Bubbles/NS_Bubbles.uasset` (`NE_Bubbles`) | `SpawnRate=70.0` (`NE_Bubbles` `1.0`) | `1200` (`NE`: `5000`) | Upward buoyancy `Gravity=(0,0,+150.0)` (`NE`: `+260.0`) | `Drag=1.0`, `RotDrag=1.0` | `ConeAngle=20°`, `VelocityScale=8.333` (`NE`: `2000`), `SpeedLimit=1000` | `Life=1.7..2.3 s` (`NE`: `5.0`), `Size=3..5 cm` (`NE`: `6..12`) |
| `Demo/Environment/Fish/NS_FluxFishes.uasset` | `SpawnRate=1.0` (map `2..5`) | `5500` | Water-column clamped | `GroundFriction=0.5` | `VelocityMin=150`, `VelocityMax=1000`, `GroundRepulsion=10.0`, `GroundRestitution=0.1`, `ObjectRadius=10`, `InteractionRadius=300`, `ImpulsePen=0.25`, `ImpulseRest=5.0` | `Life=16..18 s`, `MeshUniformScale=0.6..1.0`, `SM_Fish` |
| `Demo/Environment/Duckweed/NS_FluxDuckweed.uasset` | `SpawnRate` map `2500..3000` | `5000` | Surface floating | `VelocityDecayDepth=50.0` | Advected by `NMS_FluxStateData` | `Life=7.0 s`, `Size=5..6 cm` |
| `Demo/Environment/Plant/NS_FluxPlantBending.uasset` | `SpawnRate` map `140..1000` | `4000` | `Gravity=(0,0,+10.0)` (restoring stiffness) | `Friction=0.9` | `FluidForce=0.08`, `InteractionForce=7.0`, `InteractionRadius=70.0` | `Life=20..30 s`, `Size=5.0 cm`, `SM_PlantBending` |
| `Demo/Environment/Dust/NS_FluxDust.uasset` | `SpawnRate` map `10..70` | `1200` | `HeightForce=-0.001` | `Drag=0.5`, `RotDrag=1.0` | `CurlNoiseForce`: `NoiseFrequency=40.0`, `NoiseStrength=45.0`, `ConeMask=45°`, `FluxVelScale=2.0`, `AccelLimit=8.0` | `Life=6..12 s`, `Size=2.0..2.5 cm` |
| `Demo/Environment/Plankton/NS_FluxSimulationPlankton.uasset` | `SpawnRate` map `300..600` | `1700` | Neutrally buoyant | `VelocityDecayDepth=50.0` | Advected by SWE flow, `SpeedLimit=1000` | `Life=6.0 s`, `Size=5..6 cm` |
| `Demo/Environment/Floating/NS_FluxFloatingMeshes.uasset` | `Leaf=1.0`, `Bottle=2.0`, `Ball=0.25` (`NE=10`) | `5000..6000` | `Gravity=(0,0,-980.0)`, `Buoyancy=230.0` | `BaseLinearDrag=1.0`, `BaseAngularDrag=3.0`, `FluidLinearDrag=8.0`, `FluidAngularDrag=2.0`, `FluidFriction=0.4` | `FluidVelocity=0.333`, `ObjectRadius=10.0`, `RotationForce=2.0` | `Life=20..45 s`, meshes `SM_Leaf`/`SM_Bottle`/`SM_Ball` |
| `Environment/Niagara/Default/NS_FluxDefault.uasset` | `SpawnRate=1.0` (`BP` default `80.0`) | `4000` | `NMS_FluxFloatingUpdate.Buoyancy=400.0` | `VelocityDecayDepth=50.0` | `AddVelocity=(0,40,0)`, `ObjectRadius=5.0` | `Life=5..10 s`, `Size=10 cm` |
| Readback / Grid / SDF (`NS_FluxDataReadbackLoop`, `Event`, `Audio`, `NS_InfiniteSurfaceMesh`, `NS_RasterizeSDF`, `NS_ShapeRasterizerSDF`) | Burst=1 | `5000` | N/A | `VelocityDecayDepth=50.0` | GPU-to-CPU async readback, `8`-LOD infinite surface grid, 3D SDF tile rasterizer | `bDeterminism=true`, `InfiniteBounds=±1e7` |

---

## 5. Materials, Water Optics, Foam, Caustics & Underwater Post-Process (`M_*`, `MI_*`, `CP_*`, `MPC_*`)

### 5.1 `MPC_*` Material Parameter Collections
- **`MPC_FluidFlux`:** `TimeScale=1.0`, `ShowPhantoms=0.0`, `CaptureProjection=0.0`, `CaptureHeightmap=0.0`, `CoastlineHeight=-2962.77`, `SimulationTopPlane=1e9`, `CaptureDistanceField=0.0`, `WindDirection=[0,0,0,0]`.
- **`MPC_Weather`:** `WetSurface=0.0`, `WindForce=[2,0,0,1]`, `WindBaseX=[1,0,0,0]`, `DisplacementUV=[0.5,0.5,1,1]`.
- **`MPC_Glass`:** `GenerateZ=0.0`, `DistanceRange=200.0`.
- **`MPC_Helicopter`:** `PositionRadius=[0,0,0,0]`.

### 5.2 Key Water Surface, Foam, Caustics & Underwater Parameters

| Subsystem | Asset | Extracted Exact Parameters |
|---|---|---|
| **Ocean Surface** | `MI_OceanOver_Waves_Large` / `MI_OceanOver_SCW` (`M_FluxSurfaceOver`, `MSM_SingleLayerWater`) | `SurfaceAbsorption0=[60,130,350,12]`, `SurfaceAbsorption1=[70,180,330,1]`, `SurfaceAbsorptionShoreline=[333,270,200,16]`, `SurfaceScattering0=[0.10,0.22,0.30,0.0001]`, `SurfaceScattering1=[0.20,0.40,0.30,0.0003]`, `PhaseGDeepSunHigh=0.4`, `PhaseGDeepSunLow=0.6`, `PhaseGShallowSunHigh=-0.2`, `PhaseGShallowSunLow=0.4`, `WaterRefractionNear=1.04..1.06`, `WaterRefractionFar=1.01`, `WaterRefractionDistanceScale=8000..12000`, `WaterRoughnessMin=0.07`, `DetailWaveHeight=25..50`, `DetailWaveLength=1000..2100`, `CoastlineFoamDistance=400`, `CoastlineFoamScale=2.0`, `CoastlineNormalRange=14`, `CoastlineNormalFalloff=30000` |
| **River / Water / Waterfall Surface** | `MI_RiverSurfaceOver`, `MI_WaterOver`, `MI_WaterfallOver` | `MI_RiverSurfaceOver`: `DetailWaveHeight=18`, `Length=800`, `FoamUVScale=0.0015`, `FoamUVSpeed=0.8`, `WaterRefractionNear=1.03`, `Far=1.02`, `RoughnessMin=0.05`. `MI_WaterOver`: `DetailWaveHeight=22`, `Length=900`, `InteractonChoppiness=40`, `StateSteepnessFromHeight=0.025`, `RoughnessMin=0.02`. `MI_WaterfallOver`: `DetailWaveHeight=33`, `Length=1200`, `SurfaceMeshTangentSpeed=-1.0`, `WaterDitherMasking=0.3`, `WaterDitherSlope=50.0` |
| **Foam Advection & Thresholds** | `MF_FluidFoam`, `MF_FluidFoamShallow`, `MF_FluxFoam` | `MF_FluidFoam`: `FoamUVScale=0.0022`, `FoamUVSpeed=1.5`, `FoamUVAdvectionOffset=-0.5`, `FoamSoftBase=0.5`, `FoamSoftMax=2.0`, `FoamHardnessIntensity=1.0`, `FoamRoughness=0.3`, `FoamSpecular=0.4`, `FoamDitheringScale=40`, `FoamColorBase=[0.6,0.6,0.6,1.0]`. `MF_FluidFoamShallow`: `Offset=0.05`, `Scale=1.0`. `MF_FluxFoam`: `FoamHeightScale=-0.01`, `FoamFadeSpeed=0.001`, `FoamShallowGenerate=0.1`, `FoamShallowDepth=400.0` |
| **Caustics Projection & Foam Shadow** | `MF_CausticsSample`, `MF_CausticsFoamShadow`, `MI_OceanCausticsDecal`, `MI_CoastlineCausticsDecal`, `MI_RiverCausticsWetDecal`, `MI_WaterCausticsWetDecal` | `MF_CausticsSample`: `LightDirectionShift=0.008` (chromatic RGB shift), `AdvectionUVScale=0.0045`, `AdvectionVelocity=1.0`, `AdvectionSpeed=-0.8`, `AdvectionTurbulenceScale=0.03`, `AdvectionTurbulenceRepeats=0.7`, `CausticsAnimationSpeed=-2.0`, `ZBasedFalloffBlur=0.003`, `ZBasedAnimationSpeed=0.02`, `CausticsIntensityScale=4.0` (instances up to `9.0`), `CausticsIntensityAdd=0.3` (instances `0.4..0.6`). `MF_CausticsFoamShadow`: `ShadowFromFoamScatter=2.0` (`0.2..0.5` in MI), `ShadowFromFoamDepthFalloff=0.035`, `ShadowFromFoamDark=0.2..0.3`, `ShadowFromFoamCover=1.0..6.0` |
| **Underwater Meniscus, Aberration, Blur & Volumetric Fog** | `M_FogVolumePostprocess`, `MI_OceanFogPostProcess`, `MI_RiverPostprocess`, `MI_WaterFogPostProcess`, `MF_Aberration`, `MF_Blur`, `MF_FluidLine`, `MF_FluidLineDistortion`, `MF_WaterlineCurve`, `MF_FogScatteringVolume`, `MI_WaterFogAbsorptionVolume`, `M_FogVolumeGlass` | `NearPlane=10.0`, `AberrationDistance=0.012..0.016`, `DistortionIntensity=0.02..0.04`, `DistortionScale=0.5`, `DistortionSpeed=0.3`, `BlurStartDistance=100..300`, `BlurFalloff=400..900`, `FluidBlur=0.25..0.5`, `WorldSharpen=1.0`, `VignetteDark=0.5`, `VignetteDistortion=0.005..0.05`, `VignetteEdge=0.25`, `WaterLineDistanceFalloff=0.015`, `WaterlineCurveOffset=0.3`, `WaterlineCurveWidth=1.0`, `WaterlineRefractionScale=0.1`, `GodRaysIntensity=-0.3..0.2`, `GodRaysSize=2.0..2.5`, `GodRaysDepthFalloff=0.0004..0.004`, `FogScatterngScale=82.37..202.96`, `FogScatterngShift=59.18..59.37`, `MI_WaterFogAbsorptionVolume`: `Absorption=[1,3.5,20,0.004]`, `FogAmbientColor=[0.036,0.085,0.601,0.25]`, `FogScatterColor=[0,1,0.7,1]`, `M_FogVolumeGlass`: `Border=30.0`, `GlassAbsorptionAbove=[0.75,0.9,1,0.8]`, `Below=[0.95,1,1,0.95]` |

### 5.3 All `29` Color & Absorption Presets (`PDA_FluxSurfacePreset_C`)

| Preset | `Absorption` `(R, G, B, scale)` | `Scattering` `(R, G, B, scale)` | `PhaseG` | `Clarity` | `Overlay` `(R, G, B, A)` | `Behind` `(R, G, B, A)` |
|---|---|---|---:|---:|---|---|
| `CP_OceanBlue_01` | `[120, 250, 350, 4.0]` | `[0.60, 1.00, 1.00, 3e-5]` | — | — | `[0.118, 0.294, 0.471, 0.0]` | `[1.0, 1.2, 1.15, 0.65]` |
| `CP_OceanBlue_02` | `[70, 180, 350, 7.0]` | `[0.05, 0.25, 0.30, 1.5e-4]` | — | `3.0` | `[0.150, 0.300, 0.450, 0.0]` | `[1.0, 1.2, 1.15, 0.65]` |
| `CP_OceanBlue_03` | `[140, 180, 300, 4.5]` | `[0.14, 0.33, 0.36, 2.0e-4]` | — | — | `[0.078, 0.203, 0.333, 0.0]` | `[0.9, 1.0, 1.1, 0.60]` |
| `CP_OceanBlue_04` | `[120, 180, 300, 4.2]` | `[0.21, 0.27, 0.32, 2.5e-4]` | — | `1.715` | `[0.196, 0.244, 0.318, 0.0]` | `[0.8, 1.0, 1.1, 0.70]` |
| `CP_OceanBlue_05` | `[120, 250, 350, 4.0]` | `[0.50, 0.90, 1.00, 4.0e-5]` | — | — | `[0.090, 0.180, 0.200, 0.0]` | `[0.9, 1.0, 1.0, 0.75]` |
| `CP_OceanBlue_06` | `[115, 190, 300, 5.0]` | `[0.052, 0.096, 0.150, 3.0e-3]` | `0.1` | `1.2` | `[0.196, 0.244, 0.318, 0.0]` | `[0.9, 0.95, 1.0, 0.70]` |
| `CP_OceanBlue_07` | `[2.86, 14.29, 33.33, 100.0]` | `[0.07, 0.21, 0.25, 1.0e-4]` | `0.1` | — | `[0.090, 0.180, 0.200, 0.0]` | `[0.9, 0.96, 1.0, 0.50]` |
| `CP_OceanGreen_02` | `[150, 200, 280, 5.0]` | `[0.15, 0.30, 0.35, 1.0e-4]` | — | — | `[0.300, 0.443, 0.443, 0.0]` | `[1.0, 1.0, 0.8, 0.70]` |
| `CP_OceanGreen_03` | `[80, 280, 400, 7.0]` | `[0.15, 0.35, 0.30, 7.0e-5]` | — | `0.9` | `[0.092, 0.184, 0.184, 0.0]` | `[1.2, 1.2, 0.8, 0.50]` |
| `CP_RiverBlack` | `[200, 200, 200, 5.0]` | `[0.10, 0.10, 0.10, 1.0e-4]` | — | `0.7` | `[0.100, 0.100, 0.100, 0.07]` | `[0.3, 0.3, 0.3, 0.20]` |
| `CP_RiverBlue` | `[70, 180, 330, 2.5]` | `[0.10, 0.30, 0.40, 3.0e-4]` | `0.5` | — | `[0.100, 0.400, 0.400, 4e-4]` | `[0.8, 1.0, 1.0, 0.90]` |
| `CP_RiverClear` | `[140, 210, 250, 3.0]` | `[0.20, 0.30, 0.35, 3.0e-4]` | `0.5` | `3.0` | `[0.200, 0.220, 0.250, 0.04]` | `[1.0, 1.0, 1.0, 0.60]` |
| `CP_RiverGrey_01` | `[215, 200, 150, 1.8]` | `[0.80, 1.00, 1.10, 1.5e-4]` | — | — | `[0.358, 0.357, 0.304, 1.0]` | `[0.75, 0.75, 0.654, 0.80]` |
| `CP_RiverGrey_02` | `[220, 280, 250, 2.0]` | `[0.38, 0.33, 0.20, 2.0e-4]` | — | `4.0` | `[0.0, 0.0, 0.0, 0.407]` | — |
| `CP_RiverGrey_03` | `[200, 200, 140, 1.1]` | `[0.20, 0.20, 0.05, 6.0e-4]` | `0.25` | — | `[0.200, 0.198, 0.137, 0.02]` | `[0.95, 1.0, 0.85, 0.55]` |
| `CP_RiverRed` | `[200, 30, 30, 2.0]` | `[0.30, 0.20, 0.05, 5.0e-4]` | — | — | `[0.871, 0.117, 0.074, 0.0]` | `[1.1, 1.0, 0.7, 0.40]` |
| `CP_RiverYellow` | `[240, 200, 30, 8.0]` | `[0.384, 0.288, 0.077, 3.0e-4]` | — | — | `[0.512, 0.461, 0.145, 0.0]` | `[1.1, 1.0, 0.7, 0.60]` |
| `CP_ShoreBlue_01` | `[70, 170, 350, 12.0]` | `[0.10, 0.30, 0.45, 1.2e-4]` | `0.9` | `0.7` | `[0.140, 0.279, 0.405, 1.0]` | `[1.0, 1.1, 1.1, 0.70]` |
| `CP_ShoreBlue_02` | `[60, 100, 200, 7.0]` | `[0.15, 0.20, 0.30, 2.0e-4]` | `0.25` | `14.0` | `[0.250, 0.310, 0.340, 0.0]` | `[0.95, 1.12, 1.2, 0.65]` |
| `CP_ShoreBlue_03` | `[100, 160, 350, 9.0]` | `[0.30, 0.35, 0.35, 3.0e-4]` | `1.0` | `0.75` | `[0.300, 0.350, 0.350, 7e-4]` | `[1.0, 1.0, 0.9, 0.70]` |
| `CP_ShoreDirt_01` | `[290, 260, 140, 2.0]` | `[0.95, 0.80, 0.60, 2.0e-4]` | — | `0.5` | `[0.167, 0.106, 0.061, 3e-4]` | `[1.15, 1.0, 0.9, 0.60]` |
| `CP_ShoreDirt_02` | `[250, 280, 220, 1.0]` | `[0.80, 0.83, 0.83, 2.9e-4]` | `1.0` | `1.5` | `[0.188, 0.217, 0.188, 0.0]` | `[1.0, 1.0, 0.8, 0.35]` |
| `CP_ShoreDirt_03` | `[320, 350, 300, 2.0]` | `[1.30, 1.10, 0.60, 1.0e-4]` | `1.0` | — | `[0.318, 0.318, 0.166, 0.0]` | `[0.9, 1.0, 0.6, 0.50]` |
| `CP_ShoreGreen_01` | `[80, 500, 400, 8.0]` | `[0.07, 0.30, 0.65, 7.0e-5]` | `1.0` | `1.1` | `[0.300, 0.650, 0.650, 0.0]` | `[1.0, 1.0, 0.9, 0.70]` |
| `CP_ShoreGreen_02` | `[180, 500, 250, 6.0]` | `[0.40, 1.00, 0.70, 5.5e-5]` | `1.0` | `1.5` | `[0.374, 0.464, 0.263, 0.0]` | `[1.0, 1.1, 1.0, 0.80]` |
| `CP_ShoreGreen_03` | `[460, 600, 270, 2.5]` | `[0.201, 0.301, 0.500, 5.5e-4]` | `1.0` | — | `[0.461, 0.475, 0.291, 0.0]` | `[1.0, 1.05, 0.85, 0.60]` |
| `CP_ShoreGreen_04` | `[260, 340, 200, 6.0]` | `[0.40, 0.53, 0.50, 3.0e-4]` | `1.0` | `1.3` | `[0.461, 0.475, 0.291, 0.0]` | `[1.0, 1.05, 0.85, 0.80]` |
| `CP_ShoreGreen_05` | `[333, 270, 200, 16.0]` | `[0.70, 0.80, 0.40, 1.8e-4]` | `1.0` | `0.9` | `[0.461, 0.475, 0.291, 0.0]` | `[1.0, 0.9, 0.8, 0.80]` |
| `CP_ShoreGreen_06` | `[90, 400, 900, 13.0]` | `[0.07, 0.40, 0.65, 2.0e-4]` | `1.0` | `0.6` | `[0.300, 0.700, 1.000, 0.0]` | `[0.96, 1.0, 0.88, 1.20]` |

---

## 6. Environment StaticMeshes & Headless Mesh Extraction Results

### 6.1 UE 5.x Format Discovery (`ue5=1009` vs `ue5>=1010`)
- All `38` `StaticMesh` `.uasset`s in `FluidFlux` are **`ue5=1009`**, **non-Nanite** (`NaniteSettings.bEnabled = False` or omitted), and store LOD0 `FMeshDescription` inside **Oodle-compressed UE5 `UCB` (`0xb7756362`, method `3`) bulk blocks** appended after the PayloadToc trailer.
- Stock [ue_surface_mesh.py](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/scripts/ue_surface_mesh.py) (`L219-L220`) calls `payload(data, data[start+end:start+length])`, which assumes `ue5 >= 1010` per-export `ScriptSerializationEndOffset` (`end < length`). For `ue5=1009`, `export_range()` sets `(begin, end) = (0, length)` (`80 == 80`), making `data[start+end:start+length]` empty (`b""`) and causing `Unsupported: missing_bulk`.
- **Verified Fix:** Using `data[start+begin:start+length]` when `d.version < 1010` locates the 20-byte BLAKE3 hash inside the 80-byte `StaticMeshDescriptionBulkData` export, decompresses Oodle `UCB` via `foreplay-surface-codec`, and parses/validates **`38 / 38` StaticMeshes (`0` failures)**!

### 6.2 Cooked Environment Meshes (`port_mounts/port-archives/fluid-flux/scene/meshes/`)

`12` environment/prop meshes cooked into validated `FPUE5MSH` `.fpm` files (`validate_mesh` passed on `12/12`):

| ID | Asset | LODs | Tris | Verts | Sec | Material Slots / Shader Defaults | `.fpm` Size (B) | Bounds Min -> Max (UE cm) |
|---:|---|---:|---:|---:|---:|---|---:|---|
| `132` | `SM_GroundRevealRock001` | 4 | 13,536 | 40,608 | 1 | `MI_GroundRevealRock001a` (`M_Photoscan_Master`: `Tint=[1,0.8,0.75]`, `Desat=0.5`, `DetailNorm=1.5`, `Rough=0.6..1.0`) | 1,461,920 | `[-166.3, -118.7, -8.0]` -> `[168.2, 125.7, 57.0]` |
| `136` | `SM_GroundRevealRock002` | 4 | 10,589 | 31,767 | 1 | `MI_GroundRevealRock002` (`DetailNorm=1.0`, `MaxSpec=2.3`, `T_CliffRock_03_N`) | 1,143,644 | `[-88.8, -176.9, -20.6]` -> `[88.8, 176.9, 96.4]` |
| `140` | `SM_River_Rock_01` | 4 | 2,038 | 6,114 | 1 | `MI_River_Rock_01` (`UV=[2,2]`, `MaxSpec=0.2`, `MinSpec=0.01`) | 220,136 | `[-24.3, -29.3, -6.5]` -> `[24.5, 26.9, 32.4]` |
| `29` | `SM_Boat` | 1 | 904 | 2,712 | 5 | `6` slots (`M_Wood`, `M_Metal`, `M_Plastic`, `M_Plastic2`) | 97,712 | `[-256.5, -105.9, 4.5]` -> `[265.2, 105.9, 76.1]` |
| `102` | `SM_Palm` | 3 | 2,353 | 7,059 | 1 | `MI_PalmTree` (`M_PalmTree` `MSM_Subsurface`, `LeafAnimScale=0.7`, `WindOffsetRate=8192`) | 254,156 | `[-428.5, -348.9, -42.8]` -> `[361.1, 369.7, 1534.8]` |
| `101` | `SM_Leaf` | 1 | 31 | 93 | 1 | `MI_PalmLeaf` (`DiffuseColor=[1,0.7,0.6]`) | 3,380 | `[-122.9, -47.8, -47.7]` -> `[177.7, 46.4, 60.1]` |
| `40` | `SM_Crate` | 1 | 156 | 468 | 1 | `M_Crate` | 16,880 | `[-48.6, -49.5, -48.0]` -> `[49.8, 49.5, 50.3]` |
| `52` | `SM_Fish` | 1 | 304 | 912 | 1 | `M_Fish` | 32,864 | `[-48.6, -5.1, -13.0]` -> `[45.0, 5.1, 15.9]` |
| `60` | `SM_Ball` | 1 | 960 | 2,880 | 1 | `M_Ball` | 103,712 | `[-50, -50, -50]` -> `[50, 50, 50]` |
| `61` | `SM_Bottle` | 1 | 356 | 1,068 | 1 | `M_Bottle` | 38,480 | `[-4.9, -4.9, -16.3]` -> `[4.9, 4.9, 17.9]` |
| `115` | `SM_PlantBending` | 1 | 65 | 195 | 1 | `2` slots (`MI_PlantBending`) | 7,052 | `[-37.1, -37.3, 0.5]` -> `[50.7, 25.1, 100.5]` |
| `226` | `SM_River` | 1 | 3,698 | 11,094 | 1 | Riverbed static mesh | 399,416 | `[-4401.7, -2550.0, -1144.4]` -> `[5110.0, 2550.0, -377.5]` |

---

## 7. Gap Checklist: FluidFlux UE vs Foreplay (`fluid_flux_gpu` + `fluid_particles_gpu` + `hyper_land.wgsl`)

| Priority | Subsystem | FluidFlux UE Ground Truth | Current Foreplay State (`fluid_flux_gpu` / `fluid_particles_gpu` / `hyper_land.wgsl`) | Concrete Closing Action (Lane 35B) |
|---|---|---|---|---|
| **P0** | **FluidParticlesGpu Live Billboard Render Pass** | `NS_FluxFoam`, `NS_FluxSplashArea`, `NS_SimpleSplash`, `NS_Bubbles` render GPU-compacted sprites (`VelocityAligned` + `4×2` flipbook / soft particle fade) | `hyper_draw.rs` (`L1816`) steps `FluidParticlesGpu` (`8,192` particles + `indirect_args_buffer` + `alive_indices_buffer`), **but NEVER binds them to a draw pass** (`L2433` only spawns `22`-cap CPU tracers) | Add instanced indirect billboard render pipeline in `hyper_draw` reading `particle_buffer()`, `alive_indices_buffer()`, `indirect_args_buffer()` with `draw_indirect` + soft scene-depth fade + backlit mist scattering |
| **P0** | **True SWE Velocity & Dynamic Wet-Sand Coupling in `cs_flux_blit` / `hyper_land.wgsl`** | `VelocityDepthFoamMap` + `HeightWetMap` drive flow-advected foam UV warping, persistent drying wet sand (`WetmapDryingDelay=0.1..1.0`, `Speed=0.0005..0.1`), and world-anchored `256×256..1024×256` simulation | `hyper_land.rs` (`L18..21, L88..108`) uses a `64×64` (`16×16 m`) grid wrapped modulo `24 m`, initializes `terrain_height: 0.0`, and `cs_flux_blit` writes `(height_delta, slope_x, slope_z, foam)` — **`hyper_land.wgsl` (`L1263`) advects foam by `slope_xz` instead of true `(vel_x, vel_z)`, and ignores `wetness_mask`** | Expand `FluidFluxGpu` live grid (`256×256`), sample actual `Heightfield` + rock/pier `obstacle_mask`, pack `(vel_x, vel_z)` + `wetness_mask` into a second `Rgba16Float` or packed texture, and sample live `wetness_mask` in `land_fs` alongside analytic swash |
| **P0** | **Half-Submerged Waterline Meniscus, Depth Blur & Chromatic Aberration** | `M_FogVolumePostprocess` + `MF_FluidLine` + `MF_WaterlineCurve` (`CurveWidth=1.0`, `Offset=0.3`, `RefractScale=0.1`) + `MF_Aberration` (`0.012..0.016`) + `MF_Blur` (`Start=100..300`, `Falloff=400..900`) + `MF_WaterDrops` | `water.rs` implements CPU/standalone WGSL `UnderwaterMeniscusAndCaustics`, **but `hyper_land.wgsl` (`L530, L1085`) switches abruptly at `f.eye.y < level - 0.02`** with zero meniscus refraction line, zero aberration, zero depth blur, zero water droplets, and zero volumetric god-rays | Wire `UnderwaterMeniscusAndCaustics` (`eval_waterline_meniscus`, `apply_underwater_meniscus_post`) into `hyper_land` post-process + underwater pass with `AberrationDistance=0.012`, depth blur, and lens droplets |
| **P1** | **Steep-Drop Waterfall Clamp & Asymmetric Slope Wave Damping (`MF_DampWave`)** | `MF_ShallowIntegrateVelocity` (`OvershootingLimit=2..40`, `Blend=0.2..0.3`) + `MF_DampWave` (`Edge=0.15`, `Scale=-0.1`, `Scale2=0.1`) prevent cliff-edge numerical blowups and sawtooth oscillations | `fluid_flux_gpu.rs` (`cs_flux_pipes`) clamps raw pipe velocity to `max_velocity` (`12.0 m/s`) and applies CFL `K`, **without steep-drop neighbor velocity blending or asymmetric slope sign-reversal damping** | Add steep-drop `OvershootingLimit`/`OvershootingBlend` and `MF_DampWave` oscillatory velocity damping inside `cs_flux_pipes` / `cs_flux_height_velocity` |
| **P1** | **Chromatic Caustics Dispersion & Foam Caustic Shadowing** | `MF_CausticsSample` (`LightDirectionShift=0.008` 3-tap RGB dispersion, `ZBasedFalloffBlur=0.003`) + `MF_CausticsFoamShadow` (`ShadowFromFoamCover=1.0..1.5`, `Dark=0.2..0.3`) | `hyper_land.wgsl` (`L157..178, L1166..1175`) evaluates monochrome `caustics_dual()` with single-channel tint and **no chromatic RGB UV shift or attenuation beneath dense foam (`frothy`)** | Add 3-tap RGB `LightDirectionShift` dispersion and `exp(-frothy * ShadowFromFoamCover)` caustic occlusion in `hyper_land.wgsl` |
| **P1** | **Evaporation, Wetness Drying Delay & GPU Modifiers / River Splines** | `EvaporationHeight` (`0.001..0.02`), `WetmapDryingDelay` (`0.1..1.0 s`), `BP_FluxModifierForce` (whirlpool `MF_Swirl`), `BP_FluxModifierSource` (`Fill`), and `MultiDomainFluxBorder` | `water.rs` has CPU `FluxSourceEmitter`, `RiverSplineEmitter`, `MultiDomainFluxBorder`, **but `fluid_flux_gpu.rs` has no `EvaporationHeight`, no `WetmapDryingDelay` timer, no GPU whirlpool/fill/spline-river dispatch, and no GPU nested multi-domain relaxation** | Add `evaporation_height`, `wet_drying_delay`, and `GpuFluxImpulse` variants for whirlpool (`MF_Swirl`), `Fill` elevation clamp, and spline river tangent forcing in `fluid_flux_gpu.rs` |
| **P1** | **FluidParticlesGpu Flow/Depth/Ground Coupling & Secondary Ecosystems** | `NMS_FluxStateData` (`VelocityDecayDepth=50`), `NMS_FluxForce` (`Buoyancy=30..400`, `Drag=3..8`), `NMS_FluxGroundCollision` (`Friction=0.2`, `Restitution=0.17`), plus `NS_Bubbles`, `NS_FluxRain`, `NS_FluxPlantBending`, `NS_FluxFishes` | `fluid_particles_gpu.rs` collides only against scalar `water_level_y` (`L1174`) with curl noise; **no sampling of `FluidFluxGpu` cell depth/velocity, no terrain/rock SDF collision, and no rising bubbles / rain splashes / plant bending / fish boids** | Bind `FluidFluxGpu` cell buffer + `Heightfield` texture (read-only) in `cs_step_fluid_particles` so particles advect with SWE flow, bounce off cliffs, and support `RisingBubble` & `RainSplash` particle kinds |
| **P2** | **Plunging Tube Wave Profile LUT & Coastline Jump-Flood SDF** | `WP_DefaultWaveProfile` (`21`-frame forward/inverse LUT) + `BP_FluxCoastlineDomain` (`WorldCoastlineMap` via `BP_FluxJumpFloodComponent`) | `hyper_land.wgsl` (`shoaling_roller_eval`, `L677`) computes analytical cnoidal rollers from local `depth_at` gradients (no overhanging tube curl displacement or baked JFA distance/direction map) | Add optional Jump-Flood coastline SDF texture + 2D plunging-tube wave displacement LUT sampling for overhanging shorebreaks |
| **P2** | **Pontoon Buoyancy & GPU-to-CPU Async Audio/Swimming Readback** | `BP_FluxBuoyancyComponent` (`DA_BuoyancyBoat` 5-pontoon, `Crate`, `Ragdoll`), `BP_FluxSwimmingComponent`, `BP_FluxDataAudioComponent` (`10×10` grid over `60 m`) | CPU `BuoyancySolver` exists in `water.rs` (`boat_hull()`, `surfboard()`); `hyper_draw` uses fixed `WaterBodyInteraction` depth checks without live boat pontoon coupling or GPU-readback river audio slewing | Wire `BuoyancySolver` + async ring-buffered `FluidFluxGpu` readback to drive floating `SM_Boat`/`SM_Crate` props and spatialized river/waterfall audio |
