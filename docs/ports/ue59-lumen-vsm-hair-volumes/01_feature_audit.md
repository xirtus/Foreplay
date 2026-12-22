# UE 5.9 Lumen SurfaceCache, VSM, HairStrands, HeterogeneousVolumes, AVBOIT & VRS — Stage A Feature Audit & Stage C Clean-Room Architecture (`#009–#024`)

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Audited UE 5.9 Sources (Read-Only):**
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/Lumen/` (`LumenMeshCards.{h,cpp}`, `LumenSceneData.h`, `LumenSurfaceCache.cpp`, `LumenRadianceCache.{h,cpp}`, `LumenRadianceCacheInterpolation.h`, `LumenRadiosity.{h,cpp}`, `LumenReSTIRGather.{h,cpp}`, `LumenHeightfields.cpp`)
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/LumenPT/` (`LumenPT.cpp`, `LumenPTWorldCache.cpp`)
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/VirtualShadowMaps/` (`VirtualShadowMapArray.h`, `VirtualShadowMapClipmap.{h,cpp}`, `VirtualShadowMapCacheManager.{h,cpp}`, `VirtualShadowMapProjection.cpp`) & `Engine/Shaders/Shared/VirtualShadowMapDefinitions.h`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/HairStrands/` (`HairStrandsLUT.{h,cpp}`, `HairStrandsDeepShadow.{h,cpp}`) & `Engine/Shaders/Private/HairStrands/{HairBsdfSample.ush, HairStrandsDeepShadowCommon.ush}`, `Engine/Shaders/Private/{HairBsdf.ush, HairShadingCommon.ush}`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/HeterogeneousVolumes/` (`HeterogeneousVolumes.h`, `HeterogeneousVolumesLiveShadingPipeline.cpp`, `HeterogeneousVolumesSparseVoxelPipeline.cpp`) & `Engine/Shaders/Private/HeterogeneousVolumes/HeterogeneousVolumesRayMarchingUtils.ush`, `MaterialTemplate.ush`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/OIT/` (`AVBOIT.md`, `AVBOIT.{h,cpp}`, `AVBOITExtinctionPass.{h,cpp}`, `OIT.{h,cpp}`)
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/VariableRateShading/` (`ContrastAdaptiveImageGenerator.{h,cpp}`, `FoveatedImageGenerator.{h,cpp}`, `VariableRateShadingImageManager.cpp`) & `Engine/Shaders/Private/VariableRateShading/VRSShadingRateCalculate.usf`
> - Supporting `#021–#024` UE 5.9 modules: `Renderer/Private/MaterialCache/` (`MaterialCacheSceneExtension.cpp`, `MaterialCacheVirtualProducer.cpp`), `Renderer/Private/VT/` (`AdaptiveVirtualTexture.h`, `RuntimeVirtualTextureProducer.h`), `Plugins/GaussianSplat/` (`GaussianSplatRenderPipeline.cpp`, `GaussianSplatSceneViewExtensionModule.h`), `Plugins/Experimental/{NFORDenoise, OpenImageDenoise, OptiXDenoise}/`
> **Licensing Boundary (`AGENTS.md`):** Zero proprietary UE C++/HLSL copied into Foreplay. Clean-room **`MPL-2.0`** Rust + WGSL implementation in [lumen_vsm_hair_volumes.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/lumen_vsm_hair_volumes.rs), complementing [lumen_zero.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/lumen_zero.rs) and [wavefront_restir.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/wavefront_restir.rs).

---

## 1. Executive Summary & Roadmap Alignment (`#009–#024`)

This audit inspects UE 5.9's production lighting, shadow virtualization, hair fiber shading, volumetric fluid rendering, order-independent translucency, variable-rate shading, material/virtual-texture caching, splatting, and denoising subsystems (`Items #009–#024` in [03_300_gaps_and_moonshots_roadmap.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/03_300_gaps_and_moonshots_roadmap.md)) and maps `#009–#020` into a deterministic, zero-`unsafe` **`MPL-2.0`** Rust + WGSL runtime substrate in [lumen_vsm_hair_volumes.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/lumen_vsm_hair_volumes.rs), while documenting exact UE 5.9 interfaces and integration paths for `#021–#024`.

| Roadmap Item | UE 5.9 C++ / Shader Classes Audited | Clean-Room Foreplay Rust + WGSL Target | Verification Status |
|---|---|---|---|
| **`#009`** `Lumen` Surface-Cache `MeshCard` Atlas | `FLumenMeshCards`, `FLumenCard`, `FLumenCardGPUData`, `FLumenSurfaceMipMap`, `FLumenCardCopyPS` | `LumenCardAxis`, `LumenMeshCard`, `LumenSurfaceCacheAtlas` | Unit tested (bin-packing, OBB projection, `n^2` sampling) |
| **`#010`** `Lumen` Clipmap `RadianceCache` | `LumenRadianceCache::FRadianceCacheInputs`, `FRadianceCacheInterpolationParameters`, `UnitVectorToOctahedron` | `LumenClipmapRadianceCache`, `octahedral_encode`, `octahedral_decode` | Unit tested (4-cascade snapping, octahedral roundtrip, hysteresis) |
| **`#011`** `Lumen` `Radiosity` Multi-Bounce | `LumenRadiosity::FFrameTemporaries`, `CVarLumenRadiosityProbeSpacing`, `HemisphereProbeResolution` | `LumenSurfaceCacheAtlas::step_radiosity_bounce` | Unit tested (monotonic energy growth + geometric residual decay) |
| **`#012`** `Lumen` `ReSTIRGather` Pipeline | `FReSTIRParameters`, `FReservoirTextures`, `FTemporalResamplingCS`, `FSpatialResamplingCS` | Integrates with existing `LumenZeroGiEngine` + `RestirReservoir` | Audited & bridged (`lumen_zero.rs` + surface cache probes) |
| **`#013`** `Lumen` Heightfield & `LumenPT` Sync | `FLumenHeightfieldGPUData`, `Lumen::UseHeightfieldTracing`, `CVarLumenPTSupported` | Surface-cache reference bounce calibration & `gpu_pathtracer.rs` bridge | Audited & aligned |
| **`#014`** `VirtualShadowMaps` Clipmap Page Allocator | `FVirtualShadowMap` (`128x128` pages), `FVirtualShadowMapClipmap`, `FVirtualShadowMapProjectionShaderData` | `VsmPageState`, `VsmClipmapLevel`, `PhysicalShadowPagePool`, `VsmPageCacheManager` | Unit tested (8x8 receiver mask, bounded LRU pool) |
| **`#015`** `VirtualShadowMaps` Cache & Invalidation | `FVirtualShadowMapCacheEntry::UpdateClipmapLevel`, `FVirtualShadowMapArrayCacheManager`, `FVirtualShadowMapInstanceRange` | `scroll_clipmap_origin`, `invalidate_dynamic_caster_aabb` | Unit tested (toroidal scroll preservation, selective AABB dirtying) |
| **`#016`** `VirtualShadowMaps` SMRT Contact Shadows | `FVirtualShadowMapProjectionCS`, `FVirtualShadowMapPCSSParameters` | `evaluate_smrt_contact_shadow` + WGSL `vsm_lookup_clipmap_page` | Unit tested + WGSL validated |
| **`#017`** `HairStrands` Marschner & Deep Shadows | `FHairLUTCS`, `FHairStrandsShadowDepthInjectionVS/PS`, `HairShading`, `GetHairColorFromMelanin`, `SampleDOM_PCF`, `ComputeHairCount` | `MarschnerHairParams`, `MarschnerBsdfSample`, `evaluate_marschner_hair_bsdf`, `DeepHairTransmittanceSlice` | Unit tested (blonde vs dark melanin `TT` halo, `-2a`/`+a`/`+3a` lobes, 4-layer DOM) |
| **`#018`** `HeterogeneousVolumes` Raymarching | `FSparseVoxelUniformBufferParameters`, `FCopyTexture3D`, `RayMarchTransmittance`, `MaterialExpressionBlackBody` | `HeterogeneousVolumeGrid3D`, `blackbody_emission_rgb`, `henyey_greenstein_phase`, `raymarch_heterogeneous_volume` | Unit tested (Planckian blackbody, HG phase, Beer-Lambert `[0, 1]`) |
| **`#019`** `AVBOIT` Volumetric OIT | Drobot SIGGRAPH 2025 `AVBOIT.md`, `AVBOIT.{h,cpp}`, `AVBOITExtinctionPass` | `AvboitPixelAccumulator`, `splat_extinction_node`, `integrate_transmittance_lut`, `accumulate_transparent_fragment`, `resolve_composited_rgba` | Unit tested (order-independence across permutations, 4-node LUT) |
| **`#020`** `VariableRateShading` Image Generators | `FContrastAdaptiveImageGenerator`, `FCalculateShadingRateImageCS`, `FFoveatedImageGenerator`, `VRSShadingRateCalculate.usf` | `VrsTileRate`, `VrsConfig`, `VrsShadingRateImage`, `compute_vrs_shading_rate_image` | Unit tested (Sobel + 1px Nyquist edge preservation, `R4x4` sky/motion coarsening) |
| **`#021–#024`** MaterialCache, RVT, 3DGS, Denoisers | `FMaterialCacheSceneExtensionUpdater`, `FAdaptiveVirtualTexture`, `FGaussianSplatResolveDepthPS`, `FWeightedLSRDesc`, `FOpenImageDenoiseModule`, `FOptiXImage2D` | Stage A architectural audit + clean-room integration plan into `foreplay-render` | Audited on disk (follow-on wave target) |

---

## 2. Stage A — Deep UE 5.9 Subsystem Audit

### 2.1 `Lumen` Surface-Cache `MeshCards`, `RadianceCache`, `Radiosity`, `ReSTIRGather` & `LumenPT` (`#009–#013`)

1. **6-Axis `MeshCards` & Virtualized Surface-Cache Atlas (`LumenMeshCards.{h,cpp}`, `LumenSceneData.h`, `LumenSurfaceCache.cpp`):**
   - UE 5.9 represents every static/Nanite mesh's diffuse lighting surface as a `FLumenMeshCards` container holding `CardLookup[Lumen::NumAxisAlignedDirections]` (`NumAxisAlignedDirections = 6` for `+-X`, `+-Y`, `+-Z`).
   - Each `FLumenCard` stores local/world OBB axes (`LocalOBBAxisX/Y/Z`, `WorldOBBAxisX/Y/Z`), `LocalOBBExtent`, `AxisAlignedDirectionIndex`, and `SurfaceMipMaps[Lumen::NumResLevels]`.
   - `FLumenCardCopyPS` in `LumenSurfaceCache.cpp` packs captured `Depth`, `Albedo`, `Normal`, and `Emissive` layers into a shared 2D texture atlas (optionally BC5/BC6H/BC7 UAV-aliased).
   - **Audit Finding / Gap:** UE 5.9's surface cache is tightly coupled to RDG render-target indirection tables and `FDistanceFieldSceneData`, lacking a lightweight deterministic CPU/WGSL radiosity testbed for verifying energy conservation (`albedo < 1.0`) and headless lighting convergence.

2. **World-Space Clipmap `RadianceCache` & Octahedral Encoding (`LumenRadianceCache.{h,cpp}`, `LumenRadianceCacheInterpolation.h`, `OctahedralCommon.ush`):**
   - `LumenRadianceCache::FRadianceCacheInputs` parameterizes a stack of `MaxClipmaps = 6` camera-centered 3D probe grids (`RadianceProbeClipmapResolution`, `ClipmapWorldExtent`, `ClipmapDistributionBase`, `MinRadianceProbeResolution = 8`), indexing probes via `Texture3D<uint> RadianceProbeIndirectionTexture` and storing radiance in `RadianceCacheFinalRadianceAtlas`.
   - `OctahedralCommon.ush` implements Cigolle et al. (2014) `UnitVectorToOctahedron` / `OctahedronToUnitVector` plus `OctahedralMapWrapBorder` for seam-free bilinear probe sampling.
   - `FUpdateCacheForUsedProbesCS` and `FAllocateProbeTracesCS` amortize trace budgets across frames with temporal accumulation (`FRadianceCacheConfiguration::bAllowTemporalAccumulation`).

3. **Surface-Cache Multi-Bounce `Radiosity` (`LumenRadiosity.{h,cpp}`):**
   - `LumenRadiosity::FFrameTemporaries` places probes every `GLumenRadiosityProbeSpacing = 4` surface-cache texels (`GLumenRadiosityHemisphereProbeResolution = 4`), tracing hemispheres against the scene into `TraceRadianceAtlas`, projecting into per-channel SH atlases (`ProbeSHRedAtlas`, `ProbeSHGreenAtlas`, `ProbeSHBlueAtlas`), and temporally filtering (`GLumenRadiosityTemporalMaxFramesAccumulated = 4`) back onto the surface cache for unbounded diffuse bounces.

4. **Screen-Probe `ReSTIRGather`, `Heightfields` & `LumenPT` (`LumenReSTIRGather.{h,cpp}`, `LumenHeightfields.cpp`, `LumenPT.cpp`):**
   - `LumenReSTIRGather` pairs `FLumenInitialSampling` with `FTemporalResamplingCS` and `FSpatialResamplingCS` over `FReservoirTextures` (`ReservoirRayDirection`, `TraceRadiance`, `TraceHitDistance`, `Weights`) and `FUpsampleAndIntegrateCS`. Foreplay's existing [lumen_zero.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/lumen_zero.rs) and [wavefront_restir.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/wavefront_restir.rs) implement the 1/4-rate checkerboard `Cwbvh8` + `RestirReservoir` substrate; the new `LumenSurfaceCacheAtlas` + `LumenClipmapRadianceCache` directly upgrade mid/far indirect bounces.
   - `FLumenHeightfieldGPUData` (`LumenHeightfields.cpp`) binds Landscape bounds into mesh cards, while `LumenPT` (`LumenPT.cpp`, `CVarLumenPTSupported`, `CVarLumenPTMaxBounces = 2`) provides unbiased reference path-tracing (`LumenPTWorldCache`) calibrated against [gpu_pathtracer.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/gpu_pathtracer.rs).

---

### 2.2 `VirtualShadowMaps` (VSM) Clipmap Page Cache, Receiver Masks & Invalidation (`#014–#016`)

1. **16K Virtual Address Space & 8x8 Receiver Masks (`VirtualShadowMapDefinitions.h`, `VirtualShadowMapArray.h`):**
   - `FVirtualShadowMap` partitions each virtual shadow map into `VSM_LEVEL0_DIM_PAGES_XY = 128` x `128` virtual pages of `VSM_PAGE_SIZE = 128` x `128` texels (`VSM_VIRTUAL_MAX_RESOLUTION_XY = 16384`).
   - Crucially, UE 5.9 tracks sub-page receiver visibility via **`VSM_RECEIVER_MASK_SIZE = 8`** (8x8 = 64 bits per virtual page in `PageReceiverMasks`), so shadow casters overlapping unlit/unseen sub-blocks of a page can be culled cleanly.

2. **Toroidal Clipmap Panning & Per-Bounds Invalidation (`VirtualShadowMapClipmap.{h,cpp}`, `VirtualShadowMapCacheManager.{h,cpp}`):**
   - `FVirtualShadowMapClipmap` maintains camera-snapped orthographic cascade levels (`FirstLevel = 8`, `LastLevel = 18`, `FLevelData::CornerOffset`, `RelativeCornerOffset`).
   - `FVirtualShadowMapCacheEntry::UpdateClipmapLevel` computes `CurrentToPreviousPageOffset = PageSpaceLocation - Clipmap.PageSpaceLocation` and sets `VSM_NEXT_FLAG_KEEP_PAGE` so panning the camera **toroidally preserves stationary overlap pages** without re-rendering static world geometry.
   - `FVirtualShadowMapArrayCacheManager` tracks `FVirtualShadowMapPerLightCacheEntry` and `FVirtualShadowMapInstanceRange` (`PrimitiveInstancesToInvalidate`) to selectively invalidate strictly the virtual pages overlapping dynamic movers.
   - `FVirtualShadowMapProjectionCS` (`VirtualShadowMapProjection.cpp`) projects shadows with **SMRT** (Shadow Map Ray Tracing) contact rays and penumbra angle estimation (`SMRTRayCountDirectional`, `SMRTSamplesPerRayDirectional`).

---

### 2.3 `HairStrands` Marschner BSDF & 4-Layer Deep Opacity Maps (`#017`)

1. **Marschner / d'Eon Fiber Scattering (`HairBsdf.ush`, `HairBsdfSample.ush`, `HairShadingCommon.ush`, `HairStrandsLUT.cpp`):**
   - `HairShading` in `HairBsdf.ush` decomposes strand reflectance into 3 longitudinal/azimuthal lobes around cuticle tilt `Shift = 0.035` rad (`ior = 1.55`):
     - **`R`** (primary cuticle specular reflection, white/uncolored Fresnel `Hair_F`, shifted longitudinally toward root),
     - **`TT`** (transmitted forward-scatter backlight halo with Fresnel `(1 - F)^2`, strong peak around `cos(phi) = -1` via `exp(-3.65 * cos_phi - 3.98)`, and Beer-Lambert melanin volume absorption), and
     - **`TRT`** (internal reflection secondary glint with `(1 - F)^2 * F` and double internal absorption, shifted oppositely by cuticle tilt).
   - `GetHairColorFromMelanin` (`HairShadingCommon.ush:86`) converts `(Melanin, Redness)` into continuous spectral absorption `Sigma = Eumelanin * (0.506, 0.841, 1.653) + Pheomelanin * (0.343, 0.733, 1.924)` and Beer-Lambert fiber color via `HairAbsorptionToColor`.
   - `FHairLUTCS` (`HairStrandsLUT.cpp`) precomputes 3D `HairLUTType_DualScattering`, `HairLUTType_MeanEnergy`, and `HairLUTType_Coverage` tables (`64 x 64 x 16`).

2. **4-Layer Deep Opacity Shadow Map (`HairStrandsDeepShadow.cpp`, `HairStrandsDeepShadowCommon.ush`):**
   - UE 5.9 renders a `FrontDepthTexture` pass (`HairStrandsDeepShadowFrontDepth`) followed by `HairStrandsDeepShadowLayers` (`FHairStrandsShadowDepthInjectionVS/PS`) splatting optical strand counts into 4 cumulative depth slabs (`float4 DomValue` at `InLayerDepths[0..4]`).
   - `ComputeHairCount` (`HairStrandsDeepShadowCommon.ush:46`) piecewise-linearly interpolates cumulative strand count from `DistanceToFrontDepth = FrontDepth - LightSpaceZ` across the 4 depth thresholds for smooth self-shadow transmittance.

---

### 2.4 `HeterogeneousVolumes` Sparse Voxel Smoke, Fire & Blackbody (`#018`)

- `HeterogeneousVolumes.h`, `HeterogeneousVolumesLiveShadingPipeline.cpp`, and `HeterogeneousVolumesSparseVoxelPipeline.cpp` drive 3D voxel grids (`FSparseVoxelUniformBufferParameters`, `FCopyTexture3D`, `EShadowPipeline::VoxelGrid`, `AdaptiveVolumetricShadowMap`).
- `HeterogeneousVolumesRayMarchingUtils.ush` evaluates Beer-Lambert transmittance `RayMarchTransmittance`, single-scattering in-scatter with directional light self-shadowing (`ComputeHardSurfaceShadowFactor`), and phase function weighting (`1 / (4*PI)` isotropic or anisotropic Henyey-Greenstein).
- `MaterialExpressionBlackBody` (`MaterialTemplate.ush:2074`) computes Planckian locus CIE `(u, v) -> (x, y, z) -> XYZ -> LinearRGB * (0.0004 * Temp)^4` for physically plausible campfire, lava, and pyro explosion emission.

---

### 2.5 `AVBOIT` Adaptive Volumetric Blended OIT (`#019`)

- Audited directly from UE 5.9's internal architecture note `AVBOIT.md` and `AVBOIT.{h,cpp}`, `AVBOITExtinctionPass.{h,cpp}` (Michal Drobot, SIGGRAPH 2025):
  1. **Adaptive depth-warp LUT:** compacts occupied virtual slices (up to `r.AVBOIT.VirtualSlices = 2048`) into physical slices (`128`) along a logarithmic depth curve (`MakeDepthCurve`).
  2. **Extinction splat prepass:** splats `-ln(1 - alpha_i)` order-independently into froxels (`InterlockedAdd` without ROVs).
  3. **Prefix transmittance integration:** walks front-to-back to emit near-side prefix transmittance `T(z_i)`.
  4. **Zero-transmittance early-out:** writes opaque depth quads where `T <= 0.004`.
  5. **Translucent base pass (3 MRTs):** accumulates `C_i * w_i`, `alpha_i * w_i`, and `-ln(1 - alpha_i)` in arbitrary draw order.
  6. **Resolve:** composites `C = AccumColor * (1 - T) / max(AccumNorm, eps) + SceneColor * T` where `T = exp(-AccumExt)`.

---

### 2.6 `VariableRateShading` Contrast-Adaptive & Foveated Rate Generators (`#020`)

- `FContrastAdaptiveImageGenerator` (`ContrastAdaptiveImageGenerator.{h,cpp}`) dispatches `FCalculateShadingRateImageCS` (`/Engine/Private/VariableRateShading/VRSShadingRateCalculate.usf`):
  - Computes 3x3 Sobel X and Sobel Y luminance gradients over 2x2 quads (`EdgeThreshold = 0.2`, `ConservativeEdgeThreshold = 0.1`), forbidding `2x1` coarsening on high X-gradient vertical edges and forbidding `1x2` coarsening on high Y-gradient horizontal edges, then reducing across hardware tile groups (`8x8` or `16x16`) via `InterlockedOr`.
- `FFoveatedImageGenerator` (`FoveatedImageGenerator.{h,cpp}`) combines stereo/gaze center cutoffs with dynamic GPU-busy feedback (`DynamicVRSData`), supporting coarse rates down to `4x4`.
- **Audit Improvement:** Pure 3x3 central-difference Sobel (`l(x+1) - l(x-1)`) vanishes on 1-pixel Nyquist stripes (`0.9, 0.1, 0.9, ...`). Foreplay's `compute_vrs_shading_rate_image` augments Sobel X/Y with adjacent 1-pixel neighbor gradients and motion-vector speed so crisp 1px UI/checkerboards stay strictly `R1x1` while smooth motion-blurred sky/walls safely coarsen to `R2x2` / `R4x4`.

---

### 2.7 Follow-On Rendering Frontiers Audited (`#021–#024`)

- **`#021` `MaterialCache` (`Renderer/Private/MaterialCache/`):** `FMaterialCacheSceneExtensionUpdater` tracks primitive add/remove events via `FMaterialCacheTagProvider` and allocates per-primitive UV virtual texture pages (`MaterialCacheVirtualTextureAllocator.cpp`, `MaterialCacheVirtualProducer.cpp`) to cache expensive procedural/Substrate material evaluations across frames. *Foreplay Target:* integrate with Foreplay's `.fntc` neural material evaluator (`neural_microframe.rs`) via virtual page baking.
- **`#022` `RuntimeVirtualTexture` (`Renderer/Private/VT/`):** `FAdaptiveVirtualTexture` and `FRuntimeVirtualTextureProducer` / `FRuntimeVirtualTextureFinalizer` (`MeshPaintVirtualTextureSceneExtension`) stream terrain/decal splat composites into physical page pools (`TexturePagePool.cpp`, `TexturePageMap.cpp`). *Foreplay Target:* feed `weather_surface.rs` puddle/snow/tire-rut decals into an RVT page pool.
- **`#023` `GaussianSplat` (`Plugins/GaussianSplat/`):** `FGaussianSplatSceneViewExtensionModule` runs compute + raster depth/velocity passes (`FGaussianSplatResolveDepthPS`, `FHardwareRasterizeStochasticDepthPS`, `FRenderContext`) with optional Niagara particle splat clouds. *Foreplay Target:* unify with `flux_swarm.rs` / `velo_cluster.rs` into a 3DGS SH + 2D covariance splatter pass.
- **`#024` Real-Time Denoisers (`Plugins/Experimental/{NFORDenoise, OpenImageDenoise, OptiXDenoise}/`):** `NFORDenoise` provides GPU weighted least-squares temporal feature regression (`EWeightedLSRSolverType::{Full, Tiled}`, `FWeightedLSRDesc`); `OpenImageDenoise` (`FOpenImageDenoiseModule`) and `OptiXDenoise` (`FOptiXImage2D`, CUDA interop) provide host-native AI denoisers. *Foreplay Target:* plug into `gpu_pathtracer.rs` SVGF/denoising hook.

---

## 3. Stage C — Clean-Room Foreplay Architecture (`foreplay-render::lumen_vsm_hair_volumes`)

Implemented in **`MPL-2.0`** pure Rust + WGSL inside [crates/foreplay-render/src/lumen_vsm_hair_volumes.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/lumen_vsm_hair_volumes.rs):

| Clean-Room Symbol | Subsystem | Key Invariants & Design Guarantees |
|---|---|---|
| `LumenCardAxis`, `LumenMeshCard`, `LumenSurfaceCacheAtlas` | `#009`, `#011` | Shelf bin-packer (`[u0, v0, w, h]`), 3-dominant-axis `normal_axis^2` sampling, cosine-hemispherical `step_radiosity_bounce` with clamped `albedo <= 0.98` guaranteeing monotonic convergence and geometric residual decay. |
| `octahedral_encode`, `octahedral_decode`, `LumenClipmapRadianceCache` | `#010` | Exact `[0, 1]^2 <-> S^2` unit-vector bijection (`< 1e-4` error), 4 camera-centered world-snapped probe cascades (`2^c * base_cell_size_m`), temporal EMA hysteresis, and 3D trilinear + 2D bilinear probe lookup. |
| `VsmPageState`, `VsmClipmapLevel`, `PhysicalShadowPagePool`, `VsmPageCacheManager`, `evaluate_smrt_contact_shadow` | `#014–#016` | Sparse receiver footprint marking with `u64` 8x8 `receiver_mask`, bounded physical pool with deterministic LRU eviction, zero-copy toroidal `scroll_clipmap_origin`, and selective `invalidate_dynamic_caster_aabb` keeping untouched static pages `CachedClean`. |
| `MarschnerHairParams`, `MarschnerBsdfSample`, `evaluate_marschner_hair_bsdf`, `DeepHairTransmittanceSlice` | `#017` | Built-in `blonde_hipster_preset()`, `dark_raven_preset()`, `auburn_copper_preset()`; exact `R` (`-2 * alpha`), `TT` (`+alpha`, Beer-Lambert melanin halo), and `TRT` (`+3 * alpha`) lobes; 4-layer piecewise-linear Deep Opacity Map transmittance. |
| `HeterogeneousVolumeGrid3D`, `VolumeVoxel`, `VolumeRaymarchSample` | `#018` | Trilinear 3D brick sampling, CIE/Planckian `blackbody_emission_rgb`, `henyey_greenstein_phase`, and Beer-Lambert single-scattering raymarcher (`transmittance in [0.0, 1.0]`). |
| `AvboitPixelAccumulator` | `#019` | Order-independent 4-slice adaptive depth LUT + commutative Beer-Lambert extinction (`-ln(1 - alpha)`) + MRT accumulation & resolve matching UE 5.9 `AVBOIT`. |
| `VrsTileRate`, `VrsConfig`, `VrsShadingRateImage`, `compute_vrs_shading_rate_image` | `#020` | 8x8 tile classifier combining 3x3 Sobel X/Y, 1px Nyquist guard, and motion speed (`R1x1`, `R1x2`, `R2x1`, `R2x2`, `R4x4`). |
| `LUMEN_VSM_HAIR_VOLUMES_WGSL` | `#009–#020` GPU | Complete compute shader (`cs_lumen_vsm_hair_volumes`) verified through `wgpu` / `naga` validation on Apple Metal. |
