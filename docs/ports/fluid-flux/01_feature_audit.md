# FluidFlux (Fab Library) — Stage A Feature Audit & Stage C Clean-Room Architecture Mapping

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)
> **Source UE Pack (Read-Only):** `/Users/xmacbookm5/Library/Application Support/com.epicgames.eglv2/FabLibrary/Fluid Flux-196c70cd` (inspected in-place; **zero `.uasset`/`.umap` files copied** into Foreplay)
> **Extract Manifest:** [deep_uasset_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/fluid-flux/deep_uasset_scrape.json) (`615` deep-scraped assets, `0` parse errors)
> **Implementation Target:** [crates/foreplay-render/src/water.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/water.rs) (`MPL-2.0`) + [templates/fluid-flux-water/](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/fluid-flux-water/README.md)

---

## 1. Executive Summary & Disk Footprint

**FluidFlux** is a **100% Blueprint + Material/Custom-HLSL + Niagara SimStage GPU simulation pack** (`0` C++ `.cpp`/`.h` source files; `has_cpp: false`). It pairs a ping-pong 2D shallow-water heightfield/velocity solver (`BP_FluxSimulationDomain`) with a baked/dynamic coastline wave solver (`BP_FluxCoastlineDomain`), a 5-cluster Gerstner ocean wave baker (`BP_FluxOceanWave`), a local camera/actor-following interactive ripple solver (`BP_FluxSolverComponent`), Jump-Flood signed distance fields (`BP_FluxJumpFloodComponent`), volumetric + post-process underwater meniscus/caustics (`M_FogVolumePostprocess`), and multi-pontoon buoyancy + Niagara GPU readback (`BP_FluxBuoyancyComponent`, `BP_FluxDataComponent`).

### 1.1 Global Disk Footprint & Subsystem Inventory

- **Total Content Files on Disk:** **863 files** (**851 `.uasset`**, **12 `.umap`**, **421.95 MB**)
- **Deep-Scraped Manifest (`deep_uasset_scrape.json`):** **615 assets** (`0` parse errors; `195` heavy-prefix and `41` media-class files summarized at inventory level).
- **Primary Asset Classes (`615` scraped):** `MaterialFunction` (`250`), `Material` (`115`), `Blueprint` (`96`), `NiagaraScript` (`37`), `PDA_FluxSurfacePreset_C` (`29`), `NiagaraSystem` (`17`), `Texture2D` (`15`), `UserDefinedStruct` (`11`), `AnimSequence` (`11`), `UserDefinedEnum` (`10`), `EditorUtilityBlueprint` (`7`), `SoundCue` (`6`), `InputAction` (`5`), `NiagaraEmitter` (`4`), `MaterialParameterCollection` (`4`), `PDA_FluxSimulationState_C` (`3`), `PDA_FluxBuoyancyData_C` (`3`), `PDA_FluxWaveProfile_C` (`2`), `PDA_FluxCoastlineState_C` (`1`), `PDA_FluxSignedDistanceField_C` (`1`).

| Directory (`Content/FluidFlux/`) | Files | `.umap` | Size (MB) | Primary Role |
|---|---:|---:|---:|---|
| `Coastline` | 18 | 0 | 1.43 | `BP_FluxCoastlineDomain`, shoreline distance/direction maps, wave-profile sampling (`MF_CoastlineWater`, `MF_SampleWaveProfile`) |
| `Demo` | 230 | 11 | 291.60 | 10 demo/use-case levels (`FluxBeachMap`, `FluxCoastlineMap`, `FluxIslandMap`, `FluxOceanMap`, `FluxRiverDynamicMap`, `FluxRiverStaticMeshMap`, `FluxSectionMap`, `FluxWaterfallMap`, `UseCase_01_Buoyancy`, `UseCase_02_InverseTube`), `BP_BreakableDam`, `BP_FluxRotatorActor`, `BP_FluxBoatPawn`, `CausticsGenerator` |
| `Editor` | 30 | 0 | 3.84 | Editor utility widgets (`EUW_FluxSurfaceEditor`, `EUW_FluxBuoyancyEditor`), simulation state exporters (`BPU_ExportSimulationState`, `BPU_ExportCoastlineState`), 16-bit height/velocity save/load materials |
| `Environment` | 47 | 0 | 10.70 | Pontoon buoyancy (`BP_FluxBuoyancyComponent`, `BP_FluxBuoyancyVehiclePawn`, `PDA_FluxBuoyancyData`), `BP_FluxSwimmingComponent`, Niagara async GPU readback (`BP_FluxDataComponent`, `BP_FluxDataAudioComponent`), `BP_FluxNiagaraActor` |
| `Interaction` | 41 | 0 | 4.75 | Camera/actor-following interactive ripple solver (`BP_FluxInteractionCapture`, `BP_FluxSolverComponent`, `BP_FluxInteractionComponent`), splash effects (`NS_SimpleSplash`) |
| `Simulation` | 65 | 0 | 5.28 | Core ping-pong SWE domain (`BP_FluxSimulationDomain`, `M_ShallowIntegrateHeight*`, `M_ShallowIntegrateVelocity*`, `M_HeightWetUpdate`) and fluid modifiers (`BP_FluxModifierSourceComponent`, `BP_FluxModifierForceComponent`, `BP_FluxModifierWaveComponent`) |
| `Surface` | 318 | 0 | 92.60 | `BP_FluxSurface` renderer, LOD infinite grids (`BE_SurfaceMesh`), `BP_FluxGlassActor` / `BP_FluxGlassSplineActor`, 29 color presets (`CP_*`), underwater meniscus/aberration/blur/scattering post-process, caustics sampling, lighting/decals |
| `Tools` | 99 | 1 | 10.32 | Jump-Flood SDF generator (`BP_FluxJumpFloodComponent`, `NS_RasterizeSDF`), tiled heightmap capture (`BP_FluxHeightMapComponent`), scene brush painter (`BP_FluxWorldPainter`), procedural static mesh baker (`BP_FluxSurfaceMeshGenerator`), wave profile baker (`BP_FluxWaveProfileGenerator`) |
| `Waves` | 15 | 0 | 1.42 | `BP_FluxOceanWave`, 5-cluster Gerstner ocean functions (`MF_GerstnerOcean`, `MF_GerstnerCombined`), `M_TextureWaveGenerator` -> `VT_OceanWave` |

---

## 2. Stage A — Deep Subsystem Audit (Real FluidFlux Assets & Extracted Math)

### 2.1 Simulation Domains & Multi-Domain State Architecture (`Simulation/Blueprints/`, `Simulation/Materials/`, `Simulation/Functions/`)

FluidFlux's shallow-water solver runs inside **`BP_FluxSimulationDomain`** (`49` Blueprint functions) writing ping-pong render targets (`VelocityDepthFoamMap`, `HeightWetMap`, `GroundMap`) with fixed-timestep accumulation (`IterationsPerSecond`, `IterationsPerFrameMax`, `IterationsAccumulatedMax`) and optional baked static snapshots (**`PDA_FluxSimulationState`**).

- **Two-Pass SWE Integration (`M_ShallowIntegrateHeight*`, `M_ShallowIntegrateVelocity*`):**
  - **Velocity Pass (`MF_ShallowIntegrateVelocity` + `MF_DampWave` + `MF_FluxOutline` + `MF_FluxRemoveFluid`):** Updates 2D flow velocity from water-surface slope gradients (`AreaWorldSlope`, `SlopeScale`, `Gravity`, `Damping`, `Friction`, `AccelerationClamp`, `VelocityClamp`).
  - **Waterfall / Steep-Drop Overshooting Clamp (extracted HLSL in `MF_ShallowIntegrateVelocity`):** Detects steep neighbor drop-offs (`HC - HL > Limit && HC > HR`) and blends velocity toward `0.5 * (VC + VR)` via `OvershootingBlend` so waterfalls do not numerically explode on cliff edges.
  - **Asymmetric Slope Wave Damping (extracted HLSL in `MF_DampWave`):** Attenuates opposing velocities on steep slopes (`if (totalSlope < -edge) { if (uR < 0.0) uC *= scale; if (uL > 0.0) uC *= scale2; }`) and zeroes oscillatory sign-reversals (`u < 0 && vL > 0 && vR > 0`).
  - **Height & Foam Pass (`MF_ShallowIntegrateHeight` + `MF_FluxHeight` + `MF_FluxAdvectSimulation` + `MF_FluxAdvectFoam` + `MF_FluxFoam`):** Advects simulation height/foam along clean velocity, updates depth with `FluidTransportMax`, `EvaporationHeight`, and `HeightInNegativeAmount`, and writes shoreline wetness (`M_HeightWetUpdate` / `M_HeightWetClear`).
- **Multi-Domain Border Blending (`PDA_FluxSimulationState`, `BS_FluxRectBlend`, `MF_RectBlend`, `MF_FluidStateBlend`):**
  - `PDA_FluxSimulationState` stores `AreaLocation`, `AreaSize`, `EncodeHeightMax`, `EncodeVelocityMax`, `LevelOfDetail`, and `AreaBlend: BS_FluxRectBlend` (`AxisXNegative`, `AxisXPositive`, `AxisYNegative`, `AxisYPositive`) plus `ApplyLandscapeData` / `GetAreaBlendBorders`.
  - **Honest Audit Gap (No Physical Nested Domain Coupling):** Upstream `MF_FluidStateBlend` and `MF_RectBlend` only compute visual shader blending masks (`IsInState`, `SimulationWeight`) on `BP_FluxSurface`. Multiple overlapping `BP_FluxSimulationDomain` volumes do **not** interpolate live height/flux boundary conditions from a coarse outer grid into a fine inner grid or downsample fine wakes back out. Foreplay's **`MultiDomainFluxBorder`** closes this gap directly at the physics-grid level.

### 2.2 River / Waterfall Flux Sources, Sinks & Modifiers (`Simulation/Modifiers/`)

FluidFlux injects fluid mass, momentum, and waves via **`BP_FluxModifierContainerActor`** and **`BP_FluxModifierComponent`** subclasses (`ActiveTime`: `< 0` infinite, `0` single-frame, `> 0` timed duration; priority-sorted injection order where `> 1000` appends unsorted):

- **`BP_FluxModifierSourceComponent` & `BP_FluxModifierSourceActor`:** Renders `M_FluxModifierSource` (`MI_FluxModifierSourceCircle`, `MI_FluxModifierSourceRect`, `MI_FluxModifierSourceFill`) shaped by `BE_FluxShape` (`Rect`, `Circle`, `Fill`) and `BE_FluxMode` (`Adjust`) with `Hardness` edge falloff (`MF_FluxModifierShape`), `Intensity`, fluid quantity, and directional velocity (`MF_FluxModifierMode`). Used in `FluxRiverDynamicMap`, `FluxRiverStaticMeshMap`, and `FluxWaterfallMap` alongside `BP_BreakableDam` (`BreakDam` / `MulticastBreak`) and `BP_FluxRotatorActor` (waterwheel).
- **`BP_FluxModifierForceComponent` & `M_FluxModifierForce` / `M_FluxModifierWhirlpool`:** Drives radial suction/repulsion (`MF_FluxDonut`), Z-falloff (`MF_FluxFalloffZ`), velocity separation (`MF_FluxVelocitySeparation`), and vortex swirl (`MF_FluxForceWhirpool`, `MF_FluxSwirl` in `Coastline/Functions/MF_Swirl`: `theta = pow((radius - dist)/radius, power) * angle`).
- **`BP_FluxModifierWaveComponent` & `BP_FluxModifierWaveActor`:** Injects Gerstner-driven waves (`M_FluxModifierWave`) along rectangular domain borders (`SimulationAreaBlend: BS_FluxRectBlend`, `VelocityScale`, `WaveCalming`), as used in `FluxBeachMap`.
- **Honest Audit Gap (No River Spline Emitter):** Although FluidFlux ships a spline glass tunnel actor (`BP_FluxGlassSplineActor`), **there is zero spline-based river emitter** in `Simulation/Modifiers/` — rivers in `FluxRiverDynamicMap` are approximated by placing box/circle `BP_FluxModifierSourceActor` emitters at river headwaters and relying on terrain slope gravity. Foreplay adds both **`FluxSourceEmitter`** (sources, sinks, vessel fill, rectangular/circular/full modifiers) and **`RiverSplineEmitter`** (arbitrary multi-segment 3D spline channels with tangent momentum injection, headwater inflow, and optional tail drain).

### 2.3 Coastline Wave Generators & Gerstner Ocean (`Coastline/`, `Waves/`, `Tools/WaveProfile/`)

- **Coastline Domain (`BP_FluxCoastlineDomain` — `31` functions + `PDA_FluxCoastlineState`):**
  - Captures terrain heightmap (`BP_FluxHeightMapComponent`), applies editor paint overrides (`BP_FluxWorldPainter` + `BE_WorldBrushType`: `BP_FluxCoastErase`, `BP_FluxColorPainter`, `BP_FluxWaveScale`), runs Jump-Flood SDF (`BP_FluxJumpFloodComponent`), and combines them in `M_CombineCoastlineData` into `WorldCoastlineMap` encoding distance-to-shore and inward coast direction (`MF_CoastlineDataGet` / `MF_CoastlineSample`).
  - `MF_CoastlineWater` + `MF_CoastSlope` + `MF_CoastlineOffsets` (`T_SmoothNoise` distortion) + `MF_EdgeCorrection` bend and shoal breaking waves onto shore using `MF_SampleWaveProfile`.
- **2D Breaking Wave Profile (`Tools/WaveProfile/`):**
  - `BP_FluxWaveProfileGenerator` renders forward (`M_WaveProfileForward`) and inverse (`M_WaveProfileInverse`) 2D wave-breaking profile lookup textures (`PDA_FluxWaveProfile`: `WP_DefaultWaveProfile`, `WP_SimpleWaveProfile`) supporting plunging tube curls (`UseCase_02_InverseTube`).
- **Gerstner Ocean (`Waves/`):**
  - `BP_FluxOceanWave` (`29` functions) evaluates 5 directional Gerstner clusters (`MF_GerstnerOcean` -> `MF_GerstnerCombined` -> `MF_GerstnerWave` + `MF_WaveDetail`) and optionally bakes animated normal/height/foam frames (`M_TextureWaveGenerator`) into `VT_OceanWave` (`VolumeTexture`).

### 2.4 Obstacle SDF, Heightmap Capture & Dynamic Interaction (`Tools/DistanceField/`, `Tools/Heightmap/`, `Interaction/`, `Surface/Glass/`)

- **Heightmap & Phantom Obstacles (`BP_FluxHeightMapComponent`):**
  - Tiled orthographic capture (`TileSize`, `NumTiles`, `BE_FluxCaptureVisibilityMode`: `HideAllListed` / `ShowOnlyListed`, `BS_FluxCaptureVisibility`) records solid terrain and submerged geometry into `GroundMap`.
  - **`M_PhantomMesh` (`MF_FluxPhantom`):** Invisible proxy meshes (`VisibleInCaptureOnly`) that block/deflect water simulation without rendering in the main camera pass (used for dam walls and invisible river containment in `FluxWaterfallMap` and `FluxSectionMap`).
- **Jump-Flood Signed Distance Field (`BP_FluxJumpFloodComponent` + `M_JumpFloodInitialize` + `MF_JumpFlood`):**
  - Exact HLSL extracted from `M_JumpFloodInitialize`: locates sign-change pixels (`SC > 0` vs neighbors `< 0`) and computes sub-pixel boundary intersections via linear zero-crossing `interp(SC, SL) = SC / (SC - SL)`.
  - `MF_JumpFlood` runs 3×3 neighborhood jump-flood steps (`stepLength` halving each pass) preserving sign (`abs(bestSeed) * sdfSign`) to produce exact 2D obstacle/coast SDFs.
  - `NS_RasterizeSDF` / `NS_ShapeRasterizerSDF` + `BP_SDFVolumeDomain` + `M_RenderSDFSpline` generate 3D tiled SDF atlases (`PDA_FluxSignedDistanceField`, e.g., `SDF_Tunnel`) for glass cutouts and underwater volumes (`BP_FluxGlassActor`, `BP_FluxGlassBox`, `BP_FluxGlassSphere`, `BP_FluxGlassSplineActor`).
- **Dynamic Ripple Interaction (`BP_FluxInteractionCapture` + `BP_FluxSolverComponent` + `BP_FluxInteractionComponent`):**
  - Tracks actors overlapping the capture volume (e.g., character feet, crates, boats, `BP_Helicopter` via `MPC_Helicopter`), maintains a moving focus-snapped `Heightmap 0 / 1 / 2` wave-equation ping-pong solver (`M_InteractionSolverRipple`, `M_InteractionInputSphereRipple`), and reconstructs high-frequency normals + foam (`M_GenerateNormalMap`).
- **Honest Audit Gap (Dynamic Moving Solid Obstacles in Core SWE):** FluidFlux separates static `GroundMap` obstacles from the shallow-water domain (`Heightmap` is typically baked or updated slowly) and puts moving actors into a separate additive ripple solver (`BP_FluxSolverComponent`), so moving rigid bodies do not physically deflect shallow-water currents or block dam spillways dynamically. Foreplay's **`FluxObstacleMask`** unifies static/dynamic obstacle heights, solid wall masks, and rigid-body velocity deflection directly inside `ShallowWaterGrid::step`.

### 2.5 Foam, Flow-Map Advection & Surface Color Presets (`Surface/Materials/Functions/`, `Surface/Templates/Color/`)

- **Simulation & Detail Foam (`MF_FluxFoam`, `MF_FluidFoam`, `MF_FluidFoamShallow`, `MF_FluidFoamAdvect`):**
  - Generates foam from shallow depth (`FoamShallowDepth`, `FoamShallowGenerate`), wave crest convergence/divergence (`FoamWaveGenerate`, `MF_SimulationStateDivergence`), and shoreline interaction, fading exponentially (`FoamFadeSpeed`).
  - `MF_AdvectionData` + `MF_AdvectTexture2D` + `MF_AdvectUV3` implement dual-phase UV flow-map advection (`Color0`/`Color1`/`Color2`) using velocity vectors from `VelocityDepthFoamMap` to eliminate texture stretching.
- **29 Color & Absorption Presets (`PDA_FluxSurfacePreset` in `Surface/Templates/Color/`):**
  - Every preset defines `Absorption`, `Scattering`, `PhaseG`, `Clarity`, `Behind`, and `Overlay` across `CP_OceanBlue_01..07`, `CP_OceanGreen_02..03`, `CP_River{Black,Blue,Clear,Grey_01..03,Red,Yellow}`, `CP_ShoreBlue_01..03`, `CP_ShoreDirt_01..03`, and `CP_ShoreGreen_01..06`.

### 2.6 Caustics Generation & Projection (`Demo/Tools/CausticsGenerator/`, `Surface/Materials/Functions/Caustics/`)

- **Offline/Runtime Generator (`BP_FluxTextureGenerator`):** Renders animated wave-refraction patterns (`M_CausticsGenerator`, `M_CausticsProcessFrame`, `MF_CausticsArea`) into flipbooks/volume textures (`VT_CausticsAnimation_01`).
- **Chromatic Advected Projection (`MF_CausticsSample`, `MF_IntersectRayPlane`, `MF_CausticsInteraction`, `MF_CausticsFoamShadow`):**
  - `MF_IntersectRayPlane` intersects the sun-refracted ray (`RayPos`, `RayDir`) against the water plane (`PlaneP`, `PlaneN`) to project caustics onto submerged geometry.
  - `MF_CausticsSample` samples 3 advected UV offsets (`Color0`, `Color1`, `Color2`, `LightDirectionShift`) for RGB chromatic dispersion, applies flow advection (`AdvectionVelocity`, `AdvectionTurbulenceScale`), depth-based blur/falloff (`ZBasedFalloffBlur`, `ZBasedAnimationSpeed`), and attenuates caustics under surface foam (`MF_CausticsFoamShadow`: `ShadowFromFoamCover`, `ShadowFromFoamDepthFalloff`).

### 2.7 Underwater Meniscus, Volumetric Optics & Post-Process (`Surface/Underwater/`)

- **Camera Submersion Modes (`BE_UnderwaterVisibility`):** `AlwaysVisible`, `AlwaysInvisible`, `AutomaticDetection` (via `BP_FluxDataComponent` attached to camera), and `InsideContainer` (glass aquarium cutaways).
- **Waterline Meniscus (`M_FogVolumePostprocess` + `MF_CameraPlane` + `MF_FluidLine` + `MF_FluidLineDistortion` + `MF_WaterlineCurve` + `MF_WaterDrops`):**
  - `MF_CameraPlane` / `MF_NearCameraPosition` transforms near-plane screen pixels into world space (`ScreenPos -> ViewPos -> ScreenToWorld`) and compares each near-plane pixel's world Z against the sampled wave/simulation water height (`MF_SurfaceFlux_StateHeight`, `DistanceToWaterLine`).
  - `MF_WaterlineCurve` (`C_Waterline`, `CA_Waterline`) + `MF_FluidLine` + `MF_FluidLineDistortion` evaluate a smooth meniscus band across the air-water crossing (`WaterLineOffset`, `WaterlineCurveWidth`, `WaterlineRefractionScale`), adding dark total-internal-reflection rim tint (`Dark`) and upward/downward refractive screen UV bending (`RefractionOffset`), plus `MF_WaterDrops` wet camera-lens droplets.
- **Chromatic Aberration & Depth Blur (extracted HLSL):**
  - `MF_Aberration` performs a multi-step spectral sweep along distortion vector `Vector * Distance` with triangular RGB weights `saturate(1.0 - abs(3.0 * (i / Steps) - float3(0.0, 1.0, 2.0)))`.
  - `MF_Blur` executes a 4×4 bilinear-tap truncated Gaussian kernel (`sigma = 4.0`, `twoSigmaSq = 32.0`, `trunc = exp(-25.0 / 32.0)`) weighted by underwater depth (`BlurStartDistance`, `BlurFalloff`).
- **Volumetric Beer-Lambert + Schlick-HG Scattering (extracted HLSL in `MF_ContainerVolume` & `MF_FogScatteringVolume`):**
  - Computes Schlick's Henyey-Greenstein phase approximation:
    $$k = 1.55 g - 0.55 g^3, \quad P(\cos\theta) = \frac{1 - k^2}{4\pi (1 + k \cos\theta)^2}$$
  - Integrates single-scattering along `BehindWaterDeltaDepth`:
    $$T = e^{-(\sigma_s + \sigma_a) d}, \quad L_s = \frac{\sigma_s}{\max(\sigma_s + \sigma_a, 10^{-5})}(1 - T)\left(L_{\text{amb}} + \left(\frac{A_{\text{amb}}}{4\pi} + P(\cos\theta)\right) E_{\text{sun}}\right)$$
  - `MF_UnderwaterReflection` raymarches screen-space GBuffer depth for total internal reflection on the underside of the water surface.

### 2.8 Buoyancy, Swimming, Niagara Particles & Audio Readback (`Environment/`)

- **Multi-Pontoon Spherical-Cap Buoyancy (`BP_FluxBuoyancyComponent`, `PDA_FluxBuoyancyData`, `BS_FluxBuoyancyPontoon`):**
  - Each `BS_FluxBuoyancyPontoon` specifies `{ Socket, Offset, Radius, DensityWeight, DragWeight }`.
  - `GetSphereCapVolume` / `GetSphereUnderPlaneVolume` compute exact analytical submerged sphere-cap volume (`V = pi * h^2 * (3R - h) / 3`) and wetted cross-section push area (`GetSpherePushArea`), applying vertical Archimedes lift (`ForceZ`) and directional velocity drag (`DragAxes`).
  - Ships 3 presets: `DA_BuoyancyBoat`, `DA_BuoyancyCrate`, and `DA_BuoyancyRagdoll` (`10` skeletal bone sockets: `spine_02`, `neck_01`, `lowerarm_l/r`, `thigh_l/r`, `calf_l/r`).
  - **Explicit Upstream Note in `BP_FluxBuoyancyComponent`:** Author comment states: *"This code can be inefficient for more than few buoyant actors on the scene. It was implemented in blueprints only for presentation purposes. It should be moved to c++ or nativized."* Foreplay's native Rust `BuoyancySolver` eliminates this bottleneck completely.
- **Networked Water Vehicle (`BP_FluxBuoyancyVehiclePawn`):** Quantized steering + `BS_FluxPhysicsPacket` (`Location`, `Rotation`, `Time` with `Vector_NetQuantize`) and client-side time-offset interpolation.
- **Swimming, Async Readback & Audio (`BP_FluxSwimmingComponent`, `BP_FluxDataComponent`, `BP_FluxDataAudioComponent`):**
  - `BP_FluxDataComponent` replaces slow CPU line traces with Niagara GPU readback (`NS_FluxDataReadbackLoop` / `NS_FluxDataReadbackEvent`) returning `FluxFluidHeight`, `FluxSurfaceLocation`, and `FluxFluidVelocity`.
  - `BP_FluxDataAudioComponent` scans a spatial grid (`NS_FluxDataReadbackAudio`, `SearchGridDivisions`, `SearchGridWidth`) and smoothly slews spatialized river/ocean audio source location and volume (`AmbientVelocity`, `SourceLocationChange`, `SourceVolumeChange`) by velocity & proximity.
  - `BP_FluxNiagaraActor` drives water-coupled ecosystems: `NS_FluxFoam`, `NS_FluxSplashArea`, `NS_FluxPlantBending`, `NS_FluxRain`, `NS_FluxFishes`, `NS_Bubbles`, `NS_FluxDuckweed`, `NS_FluxDust`, `NS_FluxSimulationPlankton`.

---

## 3. Stage C — Legacy UE5 -> Foreplay Clean-Room Architecture Mapping & Wave 7 Upgrades

| FluidFlux UE5 Subsystem | Upstream Implementation / Limitation | Foreplay Clean-Room Target (`crates/foreplay-render/src/water.rs`, `MPL-2.0`) | Status |
|---|---|---|---|
| **3-Cascade / 5-Cluster Gerstner Waves** (`BP_FluxOceanWave`, `MF_GerstnerOcean`) | Blueprint material parameters + optional `VT_OceanWave` RT bake | `OceanWaveField` + `WaterCascadeConfig` + `eval_ocean_surface` in `UNIVERSAL_WATER_WGSL` (1:1 CPU/GPU analytical displacement, normal, Jacobian, orbital velocity) | **Shipped** |
| **Interactive Ripple Solver** (`BP_FluxSolverComponent`, `M_InteractionSolverRipple`) | Render-target ripple ping-pong decoupled from ocean waves | `WaterImpactField` (`6`-slot ring-buffered `WaterImpact`, 1:1 CPU/WGSL `eval_impact_field`) | **Shipped** |
| **Shallow-Water Solver** (`BP_FluxSimulationDomain`, `M_ShallowIntegrateHeight*`) | Render-target height/velocity; GPU-only (requires Niagara readback for CPU) | `ShallowWaterGrid` (CFL-clamped sub-stepping, staggered face fluxes, positivity-preserving dry-bed limiter, shoreline foam, exact mass conservation, direct CPU + buoyancy sampling) | **Shipped** |
| **Color Presets & Volumetric Optics** (`PDA_FluxSurfacePreset`, `MF_FogScatteringVolume`) | 29 color DataAssets + HLSL Beer-Lambert / Schlick-HG shader nodes | `JerlovWaterOptics` (`OceanicI`, `Coastal1C`, `Coastal3C`, `Coastal5C`, `from_turbidity`, Beer-Lambert RGB extinction, Petzold `g = 0.924` HG phase, Schlick Fresnel) | **Shipped** |
| **Pontoon Buoyancy** (`BP_FluxBuoyancyComponent`, `PDA_FluxBuoyancyData`) | Blueprint loop explicitly flagged as slow beyond a few actors | `BuoyancySolver` (`BuoyancyProbe`, `BuoyancyBodyState`, `surfboard()`, `boat_hull()`, coupled to `OceanWaveField` + `ShallowWaterGrid` + `WaterImpactField`) | **Shipped** |
| **Volume Sources, Sinks & Rivers** (`BP_FluxModifierSourceComponent`, missing spline river) | `Rect`/`Circle`/`Fill` modifiers only; **no river spline emitter** | **`FluxSourceEmitter`** (`Circle`, `Rect`, `Fill`, `SourceSink` / `MaintainElevation`, edge hardness, momentum injection, active timer) + **`RiverSplineEmitter`** (multi-point spline channel inflow, tangent momentum, bank falloff, tail drain) | **Wave 7 Added** |
| **Obstacle SDF & Rigid Deflection** (`BP_FluxJumpFloodComponent`, `M_PhantomMesh`, `GroundMap`) | Static `GroundMap` only; moving bodies cannot deflect SWE flow | **`FluxObstacleMask`** integrated directly inside `ShallowWaterGrid::step` (static/dynamic obstacle bed height, solid-wall no-penetration flux blocking, moving-body momentum deflection, perimeter splash foam) | **Wave 7 Added** |
| **Underwater Meniscus & Chromatic Caustics** (`M_FogVolumePostprocess`, `MF_FluidLine`, `MF_Aberration`, `MF_CausticsSample`) | Screen-space UE post-process graph + pre-baked flipbook textures | **`UnderwaterMeniscusAndCaustics`** (`evaluate_meniscus`, `evaluate_caustics`, `apply_underwater_post_rgb`, `GpuMeniscusCausticsUniforms`) + 1:1 WGSL helpers (`eval_waterline_meniscus`, `eval_chromatic_caustics`, `schlick_phase_hg`, `apply_underwater_meniscus_post`) in `UNIVERSAL_WATER_WGSL` | **Wave 7 Added** |
| **Nested Multi-Domain Handoff** (`PDA_FluxSimulationState`, `BS_FluxRectBlend`, `MF_FluidStateBlend`) | Visual shader border blend only (`MF_RectBlend`); **no live flux coupling** | **`MultiDomainFluxBorder`** (`edge_mask`, Hermite sponge relaxation `coarse_to_fine_relaxation`, two-way `fine_to_coarse_downsample`, C1 `sample_blended_surface`) | **Wave 7 Added** |

### Clean-Room & Licensing Compliance
- Zero `.uasset`, `.umap`, or proprietary textures/meshes from `Fluid Flux-196c70cd` are stored in the Foreplay repository.
- All runtime water simulation, optics, meniscus/caustic shaders, and buoyancy code in `crates/foreplay-render/src/water.rs` remain strictly **`MPL-2.0`**, Edition `2024`, zero-`unsafe`, and `wgpu`/naga validated.
