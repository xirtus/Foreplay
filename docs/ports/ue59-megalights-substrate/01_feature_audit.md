# UE 5.9 `MegaLights` & `Substrate` Composable BSDF — Stage A Audit & Stage C Clean-Room Architecture Report

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Source Artifacts Audited Read-Only on Disk (zero proprietary `.cpp`/`.h`/`.usf`/`.ush` code copied):**  
> - **UE 5.9 `MegaLights` C++ Renderer (`Engine/Source/Runtime/Renderer/Private/MegaLights/`):**  
>   - `MegaLights.h`, `MegaLightsInternal.h`, `MegaLights.cpp` (`FMegaLightsViewContext`, `FMegaLightsTileClassificationBuildListsCS`, `TileClassificationMark`)  
>   - `MegaLightsSampling.cpp` (`FGenerateLightSamplesCS`, `FVolumeGenerateLightSamplesCS`, `FClearLightSamplesCS`)  
>   - `MegaLightsLightPowerDelta.cpp` (`MegaLights::UseLightPowerDelta`, `FComputeLightPowerDeltaCS`, `FSceneRenderer::ComputeMegaLightsLightPowerDelta`)  
>   - `MegaLightsRayTracing.cpp` (`MegaLights::RayTraceLightSamples`, `CVarMegaLightsScreenTraces`, `CVarMegaLightsHardwareRayTracing`)  
>   - `MegaLightsResolve.cpp` (`FShadeLightSamplesCS`, `CVarMegaLightsMaxShadingWeight`, `CVarMegaLightsShadingConfidence`)  
>   - `MegaLightsDenoising.cpp` (`FClearTemporalAccumulationCS`, `FDenoiserTemporalCS`, `CVarMegaLightsSpatialDepthWeightScale`, `CVarMegaLightsSpatialKernelRadius`)  
>   - `MegaLightsVisualizeLightComplexity.cpp` (`MegaLights::ShouldShowLightSamplingCostHeatmap`, `FMegaLightsSortLightsForDisplayCS`)  
> - **UE 5.9 `MegaLights` Shaders (`Engine/Shaders/Private/MegaLights/`):**  
>   - `MegaLightsSampling.usf` (`GenerateLightSamplesCS`, `SampleLight`, `SampleLocalLight`), `MegaLightsSampling.ush` (`FLightSampler`, `FCandidateLightSample`, `AddLightSample`), `MegaLightsLightTargetPDF.ush` (`GetLocalLightTargetPDF`, `FLightTargetPDF`)  
>   - `MegaLightsLightPowerDelta.usf` (`ComputeLightPowerDeltaCS`, `RWLightPowerHistoryRatio`)  
>   - `MegaLightsRayTracing.usf` (`CompactLightSampleTracesCS`, `ScreenSpaceRayTraceLightSamplesCS`, `ShouldTraceScreen`)  
>   - `MegaLightsDenoiserTemporal.usf` (`DenoiserTemporalCS`, `GetNeighborhood`), `MegaLightsDenoiserSpatial.usf` (`DenoiserSpatialCS`, `GetHistoryConfidenceSpatialStdDev`)  
>   - `MegaLightsLightComplexity.usf` (`MegaLightsEstimateLightSamplingCostCS`, `GetLightSamplingCostEstimate`)  
> - **UE 5.9 `Substrate` C++ & Shared Headers (`Engine/Source/Runtime/Renderer/Private/Substrate/` & `Engine/Source/Runtime/Engine/`):**  
>   - `Substrate.h`, `Substrate.cpp` (`FSubstrateSceneData`, `FSubstrateViewData`, `Substrate::GetSubstrateMaxClosureCount`, `Substrate::AddSubstrateOpaqueRoughRefractionPasses`)  
>   - `SubstrateRoughRefraction.cpp` (`FOpaqueRoughRefractionPS`)  
>   - `Glint/GlintShadingLUTs.h`, `Glint/GlintShadingLUTs.cpp`, `Glint/real-time_geometric_glint.tps` (`FGlintShadingLUTsStateData`)  
>   - `SubstrateDefinitions.h` (`SUBSTRATE_MAX_CLOSURE_COUNT`, `SUBSTRATE_OPERATOR_*`, `SUBSTRATE_MATERIAL_TYPE_*`), `SubstrateMaterialShared.h` (`FSubstrateOperator`, `ESubstrateBsdfFeature`, `FSubstrateMaterialCompilationOutput`), `SubstrateTranslatorCommon.h` (`FSubstrateSimplificationStatus`, `FSubstrateCompilationContext`)  
> - **UE 5.9 `Substrate` Shaders (`Engine/Shaders/Private/`):**  
>   - `Substrate/Substrate.ush` (`FSubstrateTree`, `FSubstrateOperator`, `SubstrateGetThinFilmF0F90`), `Substrate/SubstrateTree.ush` (`UpdateSingleBSDFOperatorCoverageTransmittance`, `UpdateSingleOperatorCoverageTransmittance`, `UpdateAllBSDFWithBottomUpOperatorVisit_Vertical`), `ShadingCommon.ush` (`GetVerticalLayeringInfo`, `FVerticalLayeringInfo`)  
>   - `Substrate/SubstrateEvaluation.ush` (`SubstrateEvaluateBSDFCommon`, `Substrate_D_Glint`, `LuminanceWeight`, Charlie/LTC fuzz, dual-lobe clear coat/haziness), `Substrate/SubstrateExport.ush` (`PackSubstrateOut`), `Substrate/SubstrateSubsurface.ush` (`FSubstrateSubsurfaceHeader`, `SubstrateSubSurfaceHeaderSetNonProfile`), `Substrate/SubstrateRoughRefraction.usf` (`OpaqueRoughRefractionPS`)  
>   - `ThinFilmBSDF.ush` (`F_ThinFilm`, `F_ThinFilmRef`, `ThinFilmEvalSensitivity`, `ThinFilmFresnelDielectric`, `ThinFilmFresnelConductor`)  
>   - `Substrate/Glint/GlintThirdParty.ush` (`f_P`, `P22__glint_discrete_LOD`, `P22_M`, `non_axis_aligned_anisotropic_beckmann`)  
> **Stage C Runtime Implementation (`MPL-2.0`):** [megalights_substrate.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/megalights_substrate.rs)

---

## 1. Executive Summary

This report audits Unreal Engine 5.9's two flagship rendering advances—**`MegaLights`** (stochastic direct lighting over thousands of shadowed area/emissive/punctual lights in constant per-pixel ray budget) and **`Substrate`** (composable BSDF slab graphs with energy-conserving vertical transmittance, rough refraction, thin-film iridescence, and stochastic microfacet glints)—and defines Foreplay's clean-room, `MPL-2.0`, zero-`unsafe`, cache-friendly Rust + WGSL implementation in `foreplay-render::megalights_substrate` (**Items `#001–#008`**).

1. **MegaLights WRS Reservoir Importance Sampling (`#001`):** Evaluates unshadowed light contribution weights across `Point`, `Spot`, `RectArea`, and `EmissiveTriangle` sources with UE-exact `(1 - (d/r)^4)^2` range windowing and solid-angle clamping, driving streaming Weighted Reservoir Sampling (`MegaLightReservoir`) and ReSTIR-DI RIS resampling for unbiased `O(1)` per-pixel shadow ray dispatch.
2. **Temporal Light-Power Delta Tracker (`#002`):** Mirrors `FComputeLightPowerDeltaCS` / `MegaLightsLightPowerDelta.usf` while adding world-position displacement tracking (`LightPowerDeltaTracker`) so dynamic light flickering or movement selectively rescales or invalidates **only** reservoirs referencing the modified light—preserving global temporal shadow history across unaffected lights.
3. **Hybrid Screen-Trace + Ray-Trace Visibility & Variance-Guided Bilateral Denoiser (`#003`):** Mirrors `ScreenSpaceRayTraceLightSamplesCS` -> compacted hardware ray trace fallback (`resolve_hybrid_visibility`) paired with a depth-normal-albedo edge-stopping 3×3 bilateral spatial filter (`denoise_megalights_bilateral_3x3`) modulated by temporal luminance variance.
4. **Tile Light Complexity & Sampling Cost Heatmap (`#004`):** Mirrors `MegaLightsEstimateLightSamplingCostCS` and `ShouldShowLightSamplingCostHeatmap`, quantifying per-tile light evaluation cost, area-light weight, screen-trace early-out savings, and Substrate complexity tier into an HSV debug heatmap (`MegaLightsTileComplexity`).
5. **Substrate Composable Slab Graph & Energy-Conserving Layering (`#005`):** Implements 7 physical `SubstrateSlabKind` variants (`StandardDfgPbr`, `ClearCoatSlab`, `SheenFuzzSlab`, `DualLobeSkinSss`, `ThinFilmIridescence`, `RoughRefractionGlass`, `StochasticMicrofacetGlint`) composed via `HorizontalMix` and `VerticalLayer` operators where bottom layers strictly receive `(1 - F_top) * T_top` energy so `reflected + transmitted <= 1.0` holds for all view/light angles.
6. **Opaque Rough Refraction & Beer-Lambert Slab Absorption (`#006`):** Models refractive optical path lengthening via Snell's law, exponential Beer-Lambert spectral absorption across `thickness_cm`, and GGX lobe variance-to-pixel-footprint blur LOD (`compute_rough_refraction_blur_mip`) mirroring `FOpaqueRoughRefractionPS` / `SubstrateRoughRefraction.usf`.
7. **Stochastic Microfacet Glint NDF (`#007`):** Implements Chermain et al. (2021) multiscale EWA cell-hashed micro-flake slope distributions (`evaluate_stochastic_glint_ndf`) with smooth transition to macro Beckmann/GGX at far viewing distances, producing sparkle on car paint/snow/sand without sub-pixel moiré aliasing.
8. **Topological Simplifier & Packed GPU Header Compiler (`#008`):** Mirrors `FSubstrateSimplificationStatus` and `PackSubstrateOut` via `SubstrateMaterialGraph::compile_and_simplify(target_max_slabs)`, pruning zero-weight branches, parameter-blending adjacent `HorizontalMix` PBR slabs, enforcing mobile/WebGPU `target_max_slabs` budgets, and emitting packed `u32` GPU headers (`bytes_per_pixel` accounting + `GpuPackedSubstrateSlab`).

---

## 2. Stage A Deep Audit of UE 5.9 Source Systems

### 2.1 UE 5.9 `MegaLights` Stochastic Direct Lighting

#### `#001` Stochastic Reservoir Sampling & Unshadowed Target PDF (`MegaLightsSampling.cpp/.usf/.ush`, `MegaLightsLightTargetPDF.ush`)
- **UE 5.9 Architecture:**
  - `FGenerateLightSamplesCS` (`MegaLightsSampling.cpp` L61, `MegaLightsSampling.usf` L286) executes per downsampled tile (`DownsampledTileData`), reading the culled light grid cell (`ComputeLightGridCellIndex` / `FCulledLightsGridHeader`), evaluating `GetLocalLightTargetPDF` (`MegaLightsLightTargetPDF.ush` L23) for local and directional lights, and feeding `FLightSampler::AddLightSample` (`MegaLightsSampling.ush` L85).
  - `AddLightSample` implements streaming Weighted Reservoir Sampling (`WeightSum`, `Tau = WeightSum / (WeightSum + SampleWeight)`, `FCandidateLightSample`), selecting `NUM_SAMPLES_1D` rays per downsampled pixel (`1`, `2`, or `4`) and clamping directional light weight share (`DirectionalLightSampleRatio`) so bright sky/sun lights never starve local lights.
  - `FShadeLightSamplesCS` (`MegaLightsResolve.cpp` L96) resolves shaded lighting with sample weight `WeightSum / SelectedSample.Weight` (clamped by `CVarMegaLightsMaxShadingWeight` / `CVarMegaLightsMaxShadingWeightForHiddenLight` to suppress fireflies).
- **Clean-Room Foreplay Mapping:**
  - `MegaLightKind` (`Point`, `Spot`, `RectArea`, `EmissiveTriangle`) + `MegaLightSource` (`id`, `position`, `radiance_rgb`, `radius`, `kind`).
  - `evaluate_unshadowed_contribution_weight`: computes smooth `(1 - (d/r)^4)^2` range windowing, cosine horizon clamp `max(N·L, 0)`, smooth Hermite/quadratic spot cone falloff, and bounded solid-angle integration for `RectArea` and `EmissiveTriangle`, returning Rec.709 luminance weight.
  - `MegaLightReservoir` supports both full-cell streaming WRS (`update(light_id, weight, u01)` -> `finalize_unbiased_weight() = w_sum / selected_target_pdf`) and subsampled ReSTIR-DI RIS (`update_with_pdf(light_id, ris_weight, target_pdf, u01)` -> `finalize_ris_unbiased_weight() = (w_sum / selected_target_pdf) / m_count`) plus history-guided `merge_reservoir`.

#### `#002` Temporal Light-Power Delta Tracker (`MegaLightsLightPowerDelta.cpp/.usf`)
- **UE 5.9 Architecture:**
  - `FSceneRenderer::ComputeMegaLightsLightPowerDelta` (`MegaLightsLightPowerDelta.cpp` L87) dispatches `FComputeLightPowerDeltaCS` (`MegaLightsLightPowerDelta.usf` L32) before sample generation.
  - For each light, it computes `LightPower = ComputeLightPower(LightData) * View.PreExposure`, looks up `PrevLightPower = PrevLightPowerBuffer[PrevLocalLightIndex] * HistoryPreExposureCorrection`, and emits `RWLightPowerHistoryRatio[i] = PrevLightPower / max(LightPower, 0.01)`.
  - In `MegaLightsSampling.usf` L173, `PrevWeightEstimate = LightTargetPDF.Luminance * LightPowerHistoryRatio` prevents false shadow-history reuse when a hidden light suddenly brightens or turns on.
- **Clean-Room Foreplay Upgrade:**
  - `LightPowerDeltaTracker` tracks both per-light scalar luminance **and** world-space position + radius across frames (`BTreeMap<u32, LightHistorySnapshot>` for deterministic frame order).
  - Computes `power_history_ratio = prev_luma / curr_luma.max(1e-4)` AND per-light `temporal_confidence` in `[0.0, 1.0]` combining relative luminance jump decay and world-space displacement decay.
  - `apply_selective_history_to_reservoir` queries ONLY `reservoir.selected_light`, rescaling `w_sum` and scaling/invalidating `m_count` for reservoirs bound to moving/flickering lights while leaving all reservoirs bound to static lights at `1.0` confidence.

#### `#003` Hybrid Screen-Trace + Ray-Trace Visibility & Variance-Guided Bilateral Denoiser (`MegaLightsRayTracing.cpp/.usf`, `MegaLightsDenoising.cpp`, `MegaLightsDenoiserTemporal.usf/.usf`)
- **UE 5.9 Architecture:**
  - `MegaLights::RayTraceLightSamples` (`MegaLightsRayTracing.cpp` L236) runs a two-stage hybrid pipeline (`MegaLightsRayTracing.usf`):
    1. `CompactLightSampleTracesCS` (`CompactForScreenSpaceTraces`) compacts active rays for `ScreenSpaceRayTraceLightSamplesCS` (HZB hierarchical screen-space trace up to `CVarMegaLightsScreenTracesMaxIterations = 50`, `RelativeDepthThickness = 0.005`).
    2. Rays that miss or exit screen bounds are re-compacted and handed to world-space hardware/software ray tracing (`HardwareRayTracing` / VSM).
  - `FDenoiserTemporalCS` (`MegaLightsDenoising.cpp` L264, `MegaLightsDenoiserTemporal.usf` L181) accumulates YCoCg diffuse/specular moments `(M1, M2)` with 5×5 neighborhood clamping (`GetNeighborhood`) and outputs `HistoryConfidence` + `NumFramesAccumulated`.
  - `DenoiserSpatialCS` (`MegaLightsDenoiserSpatial.usf` L128) runs a bilateral spatial filter driven by temporal luminance standard deviation `sqrt(max(M2 - M1^2, 0))` and disocclusion boost (`DisocclusionFactor`), gating neighbor taps by plane-distance relative depth (`exp2(-DepthWeightScale * rel_depth^2)`), normal angle (`AngleBetweenNormals`), and luminance delta (`exp2(-LuminanceDelta / max(StdDev, 0.001))`).
- **Clean-Room Foreplay Mapping:**
  - `resolve_hybrid_visibility`: deterministic CPU/GPU-mirror state machine prioritizing early-out screen-space HZB hits (`VisibilityTraceTier::ScreenSpaceHzb`) before dispatching world-space CWBVH8/ray hits (`VisibilityTraceTier::HardwareRayTrace`).
  - `denoise_megalights_bilateral_3x3`: 3×3 bilateral filter combining spatial Gaussian, relative depth edge-stopping, normal cosine-power edge-stopping, albedo distance edge-stopping, and temporal-variance-guided luminance edge-stopping (smoothing flat noisy patches while preserving crisp geometry and material shadow boundaries).

#### `#004` Tile Light Complexity Heatmap (`MegaLightsVisualizeLightComplexity.cpp`, `MegaLightsLightComplexity.usf`)
- **UE 5.9 Architecture:**
  - `MegaLights::ShouldShowLightSamplingCostHeatmap` (`MegaLightsVisualizeLightComplexity.cpp` L123) and `MegaLightsEstimateLightSamplingCostCS` (`MegaLightsLightComplexity.usf` L1540) accumulate per-light evaluation costs weighted by material cost (`MaterialCostAdd`) and lighting channel overlap, normalizing against `CVarMegaLightsVisualizeLightComplexityMaxLightSamplingCost = 32.0` to map into `GetHSVDebugColor`.
- **Clean-Room Foreplay Mapping:**
  - `MegaLightsTileComplexity::evaluate` (`TileComplexityInput`) aggregates local culled lights, area-light surcharge, ray-trace vs screen-trace early-out counts, samples per pixel, and Substrate material tier (`0..=3`), outputting `normalized_cost` and an RGBA turbo/HSV heatmap color.

---

### 2.2 UE 5.9 `Substrate` Composable BSDF & Material Compiler

#### `#005` Composable BSDF Slab Graph & Energy-Conserving Layering (`Substrate.ush`, `SubstrateTree.ush`, `ShadingCommon.ush`, `SubstrateEvaluation.ush`)
- **UE 5.9 Architecture:**
  - `FSubstrateTree` (`Substrate.ush` L1285) composes up to `SUBSTRATE_MAX_CLOSURE_COUNT = 8` BSDF closures via operator nodes (`SUBSTRATE_OPERATOR_WEIGHT`, `SUBSTRATE_OPERATOR_VERTICAL`, `SUBSTRATE_OPERATOR_HORIZONTAL`, `SUBSTRATE_OPERATOR_ADD`, `SUBSTRATE_OPERATOR_SELECT`).
  - `GetVerticalLayeringInfo` (`ShadingCommon.ush` L224) computes uncorrelated coverage fractions (`TransmittanceTopAndBottom`, `TransmittanceOnlyBottom`, `TransmittanceOnlyTop`), while `UpdateAllBSDFWithBottomUpOperatorVisit_Vertical` (`SubstrateTree.ush` L391) attenuates underlying BSDF `LuminanceWeightV` by `(1 - TopCoverage) + TopCoverage * TopThroughputAlongV` and propagates refracted lobe variance upward (`SUBSTRATE_MATERIAL_ROUGHNESS_TRACKING`).
  - Inside `SubstrateEvaluateBSDFCommon` (`SubstrateEvaluation.ush` L482), `ComputeGGXSpecEnergyTerms` enforces `ComputeEnergyPreservation` (`1 - DirectionalAlbedo_Specular`) on diffuse and `ClothEnergyPreservation = 1 - ClothEnergyTerms.E` under fuzz/clearcoat so reflected + transmitted energy never exceeds unity.
- **Clean-Room Foreplay Mapping:**
  - `SubstrateSlabKind` implements all 7 required physical closures (`StandardDfgPbr`, `ClearCoatSlab`, `SheenFuzzSlab`, `DualLobeSkinSss`, `ThinFilmIridescence`, `RoughRefractionGlass`, `StochasticMicrofacetGlint`).
  - `SubstrateOperator` (`Slab`, `HorizontalMix`, `VerticalLayer`) evaluates `evaluate_bsdf(n, v, l) -> SubstrateBsdfEval { reflected_radiance_over_li, transmittance, energy_sum }` with strict per-channel energy conservation: bottom layer receives `(1 - F_top) * T_top` throughput so `energy_sum <= 1.0` identically across arbitrary layer depths.

#### `#006` Rough Refraction & Beer-Lambert Absorption (`SubstrateRoughRefraction.cpp/.usf`, `SubstrateExport.ush`)
- **UE 5.9 Architecture:**
  - `Substrate::AddSubstrateOpaqueRoughRefractionPasses` (`SubstrateRoughRefraction.cpp` L79) runs a separable two-pass Gaussian blur (`FOpaqueRoughRefractionPS`, horizontal + vertical 13-tap depth-gated kernel over `±3σ`) across `EOpaqueRoughRefraction` tiles.
  - `PackSubstrateOut` (`SubstrateExport.ush` L174) computes `StandardDeviationCmForThickness = sqrt(GetVarianceFromRoughness(TopRoughness)) * ThicknessCm`, which `OpaqueRoughRefractionPS` (`SubstrateRoughRefraction.usf` L59-64) converts into pixel-space standard deviation using `SceneDepthCm * GetTanHalfFieldOfView() * ViewSizeInv`.
- **Clean-Room Foreplay Mapping:**
  - `RoughRefractionGlass` models Snell-refracted slab path length, exponential Beer-Lambert spectral absorption `exp(-sigma * path_cm)`, and GGX directional Fresnel energy split, paired with `compute_rough_refraction_blur_mip` (`RoughRefractionViewContext`) converting `(roughness, thickness_cm, view_distance_cm, fov_y, viewport_height_px)` into exact pixel blur radius and mip level.

#### `#007` Stochastic Microfacet Glint NDF (`GlintShadingLUTs.h/.cpp`, `GlintThirdParty.ush`, `SubstrateEvaluation.ush`)
- **UE 5.9 Architecture:**
  - `FGlintShadingLUTsStateData` (`GlintShadingLUTs.h` L15) manages 1D multiscale marginal-distribution mip pyramids (`Dictionary_NLevels = 16`, `Dictionary_NDistributionsPerChannel = 64`, `Dictionary_Alpha = 0.5`).
  - `f_P` -> `P22__glint_discrete_LOD` -> `P22_M` (`GlintThirdParty.ush` L176-426) maps the half-vector slope `(-wh.x/wh.z, -wh.y/wh.z)` and pixel UV footprint ellipse (`dst0, dst1`, capped at `MaxAnisotropy = 4.0`) onto discrete pyramid LOD cells `(is, it)`, seeding per-cell pseudo-random flake orientations and EWA weights (`exp(-alpha * r2) - exp(-alpha)`), and falling back to `non_axis_aligned_anisotropic_beckmann` at coarse LODs.
  - `Substrate_D_Glint` (`SubstrateEvaluation.ush` L323) converts GGX roughness to Beckmann (`GGXToBeckmann`) and smoothly blends between `Glint_D` and `GGX_D` via `SubstrateTransitionGlintToGGX`.
- **Clean-Room Foreplay Mapping:**
  - `evaluate_stochastic_glint_ndf` implements analytical multiscale cell-hashed binomial/Gaussian micro-flake NDF evaluation with EWA footprint weighting and seamless asymptotic convergence to macro Beckmann/GGX as cells-per-pixel increases, avoiding LUT VRAM bloat while preventing sub-pixel moiré.

#### `#008` Topological Simplifier & Packed GPU Header Compiler (`SubstrateTranslatorCommon.h`, `SubstrateDefinitions.h`, `SubstrateMaterialShared.h`, `SubstrateExport.ush`)
- **UE 5.9 Architecture:**
  - `FSubstrateSimplificationStatus` (`SubstrateTranslatorCommon.h` L49) enforces platform closure and byte-per-pixel limits (`EffectiveMaxClosurePerPixel <= SUBSTRATE_MAX_CLOSURE_COUNT = 8`, `EffectiveMaxBytesPerPixel <= PlatformSettingsBytesPerPixel`), while `FSubstrateCompilationContext` records `RequestedBytePerPixel`, `SubstrateMaterialClosureCount`, and operator simplification order (`FOperatorToSimplify`).
  - `PackSubstrateOut` (`SubstrateExport.ush` L101) classifies pixels into `Simple`, `Single`, `Complex`, or `ComplexSpecial` (`SUBSTRATE_MATERIAL_TYPE_*`), packing compact headers and slab VGPR payloads.
- **Clean-Room Foreplay Mapping:**
  - `SubstrateMaterialGraph::compile_and_simplify(target_max_slabs)`:
    1. Prunes zero-weight `HorizontalMix` branches (`weight <= 1e-4` or `>= 1 - 1e-4`).
    2. Merges compatible adjacent `HorizontalMix` `StandardDfgPbr` slabs via linear parameter blending (`base_color`, `metallic`, `roughness`, `specular_f0`).
    3. Iteratively simplifies lowest-contribution / bottom-up layer pairs until `slabs.len() <= target_max_slabs`.
    4. Emits `CompiledSubstrateClosures` with exact `SubstrateMaterialTier`, `bytes_per_pixel`, bit-packed `gpu_header: u32`, and `Vec<GpuPackedSubstrateSlab>` ready for WGSL storage/uniform upload.

---

## 3. Stage C Clean-Room Architecture Mapping (`Items #001–#008`)

| ID | UE 5.9 Subsystem & Symbols | Foreplay Rust / WGSL Symbol (`foreplay-render::megalights_substrate`) | Key Guarantees |
|---|---|---|---|
| **#001** | `FLightSampler`, `AddLightSample`, `GetLocalLightTargetPDF` | `MegaLightKind`, `MegaLightSource`, `MegaLightReservoir`, `evaluate_unshadowed_contribution_weight`, `cs_megalights_wrs_sample` | Smooth `(1-(d/r)^4)^2` attenuation, solid-angle `RectArea` & `EmissiveTriangle` weighting, unbiased Monte Carlo WRS & RIS estimators. |
| **#002** | `FComputeLightPowerDeltaCS`, `ComputeLightPowerDeltaCS` | `LightPowerDeltaTracker`, `LightDeltaState`, `apply_selective_history_to_reservoir` | Per-light luminance + position delta tracking; selectively decays/invalidates only reservoirs referencing changed lights. |
| **#003** | `ScreenSpaceRayTraceLightSamplesCS`, `DenoiserTemporalCS`, `DenoiserSpatialCS` | `VisibilityTraceTier`, `HybridVisibilityResult`, `resolve_hybrid_visibility`, `DenoiserSample3x3`, `denoise_megalights_bilateral_3x3` | Early-out screen-trace shadow acceptance + hardware fallback; variance-guided 3×3 bilateral filter preserving depth/normal/albedo edges. |
| **#004** | `MegaLightsEstimateLightSamplingCostCS`, `ShouldShowLightSamplingCostHeatmap` | `MegaLightsTileComplexity` | Per-tile cost normalization (`max_sampling_cost = 32.0`) and HSV/turbo debug heatmap RGBA output. |
| **#005** | `FSubstrateTree`, `GetVerticalLayeringInfo`, `SubstrateEvaluateBSDFCommon` | `SubstrateSlabKind`, `SubstrateOperator`, `SubstrateMaterialGraph`, `SubstrateBsdfEval`, `eval_vertical_layer_energy_conserving` | 7 physical slab kinds + `HorizontalMix` & `VerticalLayer` with `(1 - F_top) * T_top` attenuation; `energy_sum <= 1.0` universally. |
| **#006** | `FOpaqueRoughRefractionPS`, `OpaqueRoughRefractionPS` | `SubstrateSlabKind::RoughRefractionGlass`, `RoughRefractionBlurResult`, `compute_rough_refraction_blur_mip` | Snell path lengthening, Beer-Lambert absorption, and pixel-space GGX variance mip blur LOD. |
| **#007** | `FGlintShadingLUTsStateData`, `f_P`, `P22_M`, `Substrate_D_Glint` | `SubstrateSlabKind::StochasticMicrofacetGlint`, `evaluate_stochastic_glint_ndf`, `eval_stochastic_glint_ndf` (WGSL) | Multiscale EWA discrete micro-flake cell distribution converging smoothly to macro GGX without moiré. |
| **#008** | `FSubstrateSimplificationStatus`, `PackSubstrateOut`, `SUBSTRATE_MATERIAL_TYPE_*` | `CompiledSubstrateClosures`, `SubstrateMaterialTier`, `GpuPackedSubstrateSlab`, `SubstrateMaterialGraph::compile_and_simplify` | Dead-branch pruning, adjacent `HorizontalMix` PBR merging, `target_max_slabs` budget enforcement, packed GPU header + `bytes_per_pixel`. |

---

## 4. Verification Contract

- **Strictly Owned Files:**
  - Audit report: [01_feature_audit.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/ue59-megalights-substrate/01_feature_audit.md)
  - Engine module (`MPL-2.0`): [megalights_substrate.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-render/src/megalights_substrate.rs)
- **Verification Gates (post-wiring in `crates/foreplay-render/src/lib.rs`):**
  - `cargo test -p foreplay-render megalights_substrate` (16 unit tests verifying WRS/RIS unbiased expectation, selective light-power invalidation, hybrid trace resolution, bilateral edge preservation, strict vertical BSDF energy conservation `<= 1.0 + 1e-4`, thin-film iridescence shift, Beer-Lambert rough refraction, glint NDF convergence, topological budget simplification, and live `wgpu`/Naga WGSL compilation)
  - `cargo clippy -p foreplay-render --all-targets -- -D warnings` (0 warnings, 0 `unsafe`, 0 `todo!()`)
