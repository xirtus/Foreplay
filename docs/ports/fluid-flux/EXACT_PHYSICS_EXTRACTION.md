# FluidFlux UE 5.9 — Exact HLSL, Blueprint Graph & Physics Tensor Extraction (Steps 1–3)

> **Purpose:** Complete, un-approximated FluidFlux UE 5.9 extraction package for Step 4 (1:1 Rust/WGSL parity in [fluid_flux_gpu.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/fluid_flux_gpu.rs) and [fluid_particles_gpu.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/fluid_particles_gpu.rs)).
> **Source UE Project (Read-Only):** `/Users/xmacbookm5/Documents/Unreal Projects/HyperGameDevSuiteCoreGDSC/Content/FluidFlux/` via macOS UE 5.9 harness `port_mounts/oracle-runs/ue59-fluidflux/FluidFluxOracle.uproject` (git-ignored).

---

## 1. Extracted Artifacts Index

| Step | Output Location (under `port_mounts/oracle-runs/ue59-fluidflux/exports/`) | Contents & Counts | Generator Script |
|---|---|---|---|
| **Step 1 — Compiled UE 5.9 Material HLSL** | `hlsl_dumped/` (`index.json`) & `hlsl_clean/*.hlsl` | **86** shader directories (`65` standalone `CalcPixelMaterialInputs` + `CustomExpression*` `.hlsl` kernels) dumped via `r.DumpShaderDebugInfo=1` + `r.DumpShaderDebugShortNames=0` | [ue59_extract_exact_physics.py](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/scripts/ue59_extract_exact_physics.py), [ue59_flush_missing_hlsl.py](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/scripts/ue59_flush_missing_hlsl.py) |
| **Step 2A — Raw `.t3d` Asset Graphs** | `t3d/{Blueprint,Material,MaterialFunction,NiagaraSystem,NiagaraEmitter,NiagaraScript}/` | **519 / 519** `.t3d` exports (`0` failures): `250` `MaterialFunction`, `115` `Material`, `96` `Blueprint`, `37` `NiagaraScript`, `17` `NiagaraSystem`, `4` `NiagaraEmitter` | [ue59_extract_exact_physics.py](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/scripts/ue59_extract_exact_physics.py) |
| **Step 2B — Decompiled Blueprint Logic** | `parsed_t3d/{BP_*.md,BP_*.json,index.json}` | **16 / 16** core FluidFlux Blueprints decompiled into readable exec-flow + data-flow pseudocode (`BP_FluxSimulationDomain`, `BP_FluxCoastlineDomain`, `BP_FluxOceanWave`, `BP_FluxSolverComponent`, `BP_FluxBuoyancyComponent`, `BP_FluxModifier*`, etc.) | [ue_parse_fluidflux_t3d.py](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/scripts/ue_parse_fluidflux_t3d.py) |
| **Step 3 — Raw Physics RenderTarget Tensors** | `tensors/{FluxWaterfallMap,FluxRiverDynamicMap,FluxBeachMap}/` + `tensors/manifest.json` | Live UE 5.9 MetalRHI checkpoints at `iterations = [0, 1, 10, 60, 120]`: `ground_height_map.exr` (`RTF_R32F`/`R16F`), `integrate_height_target.f32` (`RGBA` float32), `integrate_velocity_target.f32` (`RGBA` float32), `normal_height_ping.exr`, `normal_height_pong.exr` | [ue59_fluidflux_tensor_oracle.py](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/scripts/ue59_fluidflux_tensor_oracle.py) |

---

## 2. Key Findings for Step 4 (1:1 Rust/WGSL Translation)

### 2.1 Exact Blueprint Tick & Ping-Pong Architecture (`BP_FluxSimulationDomain`)
Decompiled from `parsed_t3d/BP_FluxSimulationDomain.md`:
1. **RenderTargets (`InitializeRenderTargets`):**
   - `IntegrateHeightTarget` (`RTF_RGBA16f` or `RTF_RGBA32f`)
   - `IntegrateVelocityTarget` (`RTF_RGBA16f` or `RTF_RGBA32f`)
   - `NormalHeightPing` & `NormalHeightPong` (`RTF_RG16f` or `RTF_RG32f`)
2. **Blueprint Parameter Scaling (`InitializeParameters`):**
   - `ScaleZ = (AreaWorldPixelSize * AreaWorldPixelSize) * AreaWorldSlope`
   - `OvershootingLimit = OvershootingEdge * AreaWorldPixelSize`
   - `SimulationPixelSize = CurrentState.GetResolutionInfo().PixelSizeResolution` (`(1/W, 1/H, W, H)`)
   - `DeltaTime = SimulationDeltaTime`
   - `MaxHeight = AreaWorldHeight`
3. **Substep Loop (`UpdateTime`):**
   - Runs `Iterations` substeps per frame via `DeltaTimeAccumulation(RealDeltaTime)` and updates active modifiers (`Modifiers.UpdateModififer(DeltaTime = Iterations / IterationsPerSecond, PixelSize = AreaWorldPixelSize)`).
   - Inside each substep:
     1. **Height + Modifier Canvas Pass:** `BeginDrawCanvasToRenderTarget(IntegrateHeightTarget)` draws `IntegrateHeightInstance` (`M_ShallowIntegrateHeight`, reading `IntegrateVelocityTarget`), then calls `Modifiers.RenderModifier(Canvas, self)` directly onto `IntegrateHeightTarget` (`M_FluxModifierSource`, `M_FluxModifierForce`, `M_FluxModifierWhirlpool`, `M_FluxModifierWave`), then `EndDrawCanvasToRenderTarget`.
     2. **Velocity Pass:** `DrawMaterialToRenderTarget(IntegrateVelocityTarget, IntegrateVelocityInstance)` (`M_ShallowIntegrateVelocity`, reading `IntegrateHeightTarget` + `GroundHeightMap`).
   - Once per frame after the substep loop:
     3. **Height/Wetmap Ping-Pong (`UpdateHeightWet` / `PingPongCombine`):** Toggles `PingPong`, sets `Previous` on `WaterNormalHeightInstance` (`M_HeightWetUpdate`), draws to the opposite `NormalHeightPing`/`NormalHeightPong`, then resets `DryingSpeed = 0.0` (only pulsed to `WetmapDryingSpeed` on the `WetmapDryingDelay` timer!).

### 2.2 Complete HLSL Kernels Captured (`exports/hlsl_clean/`)
Unlike earlier `MaterialExpressionCustom`-only scrapes, `hlsl_clean/` contains UE 5.9's **full flattened HLSL** (visual nodes + custom expressions):
- **`M_ShallowIntegrateVelocity.hlsl`:** Semi-Lagrangian / slope-gradient velocity update (`H - G`), `ScaleZ` acceleration clamp, `Friction` + `Damping`, `VelocityClamp`, `CustomExpression0` dry-cell zeroing, border clamping (`step`), and `CustomExpression1` steep-drop waterfall overshooting blend (`HC - HL > Limit && HC > HR`).
- **`M_ShallowIntegrateHeight.hlsl`:** Semi-Lagrangian velocity self-advection + neighbor inflow advection, `CustomExpression0` (`step(a, b)`), `FluidTransportMax` clamping, `EvaporationHeight` dry-bed cutoff, and advection + generation/decay of foam in `Opacity` (`A` channel).
- **`M_HeightWetUpdate.hlsl`:** 3×3 neighborhood water-surface averaging, `Thickness` / `FoamThickness` / `BorderBlend` shoreline meniscus height smoothing, `SurfaceSmoothing`, and hysteretic wet-sand persistence (`DryingSpeed`, `DryingOffset`, `NoWaterBlend`, `WetnessLimit`).
- **`M_FluxModifierSource.hlsl`, `M_FluxModifierForce.hlsl`, `M_FluxModifierWhirlpool.hlsl`, `M_FluxModifierWave.hlsl`:** Exact SDF shape masking (`Rect` / `Circle` / `Fill`), `Hardness`, `Intensity`, `VelocityFlux`, radial/swirl forcing, and 4-wave directional Gerstner border forcing.
- **`M_InteractionSolverRipple.hlsl`, `M_InteractionInputSphereRipple.hlsl`, `M_GenerateNormalMap.hlsl`:** 5-tap Laplacian ripple wave solver, sphere impulse masking, and height-to-normal reconstruction.
- **`M_CombineCoastlineData.hlsl`, `M_JumpFloodInitialize.hlsl`, `M_JumpFloodIteration.hlsl`, `M_JumpFloodResult.hlsl`, `M_TextureWaveGenerator.hlsl`, `M_FluxSurfaceOver.hlsl`, `M_FluxSurfaceUnder.hlsl`, `M_FogVolumePostprocess.hlsl`, `M_FogVolumeGlass.hlsl`, `M_FluxCausticsDecal.hlsl`.**

### 2.3 Numeric Tensor Oracle Summary (`exports/tensors/manifest.json`)
Verified non-zero `float32` evolution across all 3 canonical maps (`iter = 0, 1, 10, 60, 120`):
- **`FluxWaterfallMap`** (`1024×256`, `px=50 cm`): `integrate_height_target` (`RGBA` float32) evolves from `max=[0, 0, 0, 1]` at `iter=0` to `max=[2.534, 2.025, 5155.041, 1.0]` at `iter=120` (`ground_height_map.exr` `RTF_R32F`).
- **`FluxRiverDynamicMap`** (`512×256`, `px=20 cm`): evolves to `max=[0.436, 0.354, 732.042, 1.0]` at `iter=120` (`ground_height_map.exr` `RTF_R16F`).
- **`FluxBeachMap`** (`1024×256`, `px=20 cm`): evolves to `max=[1.742, 0.623, 728.869, 1.0]` at `iter=120` (`ground_height_map.exr` `RTF_R16F`).

---

## 3. Recommended Next Step (Step 4 — Other Agent)
1. Translate `M_ShallowIntegrateVelocity.hlsl`, `M_ShallowIntegrateHeight.hlsl`, `M_HeightWetUpdate.hlsl`, and `M_FluxModifier*.hlsl` into a faithful collocated WGSL mode in [fluid_flux_gpu.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/src/fluid_flux_gpu.rs), wiring `ScaleZ = px^2 * AreaWorldSlope` and `OvershootingLimit = OvershootingEdge * px` per `BP_FluxSimulationDomain.md`.
2. Add a `cargo test` parity harness in `foreplay-render` that loads `ground_height_map.exr` + `tensors/manifest.json` parameters, steps `wgpu` on Metal for `1, 10, 60, 120` iterations, and asserts cell-level numeric parity (`L2` / `L_inf`) against `integrate_height_target.f32`, `integrate_velocity_target.f32`, and `normal_height_*.exr`.
