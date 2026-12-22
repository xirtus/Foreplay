# 2026-12-16T22-07-00Z_fluidflux_ue59_exact_hlsl_t3d_tensor_oracle

- **Timestamp:** `2026-12-16T22:07:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `ue5-reverse-engineering-fluid-oracle`
- **Verifier:** `PASS` via `python3 scripts/ue_parse_fluidflux_t3d.py && python3 -c "import json; m=json.load(open('port_mounts/oracle-runs/ue59-fluidflux/exports/tensors/manifest.json')); assert len(m['maps'])==3 and all(len(r['checkpoints'])==5 for r in m['maps'])"` (repaired=True)

## Task
Execute Steps 1-3 of 1:1 FluidFlux UE 5.9 physics extraction: dump compiled translated HLSL for visual Material graphs, export and decompile Blueprint/Material/Niagara .t3d graphs, and capture raw float32/EXR RenderTarget tensors across FluxWaterfallMap, FluxRiverDynamicMap, and FluxBeachMap.

## Context
Repo: deluxeSoftware/fp-engine on Apple M5 macOS with /Users/Shared/Epic Games/UE_5.9 and port_mounts/oracle-runs/ue59-fluidflux/FluidFluxOracle.uproject.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Verified FluidFlux has 0 C++ files and UE5 removed Blueprint Nativization, so C++ packaging yields no extra logic. Probed UE 5.9 Python APIs and discovered -NullRHI skips RHI shader compilation while -RenderOffScreen with [ConsoleVariables] r.DumpShaderDebugInfo=1 emits full CalcPixelMaterialInputs HLSL inside TextureGraphMaterialShader.usf / PostProcessMaterialShaders.usf / BasePassPixelShader.usf.
**Action:**
```
Created scripts/ue59_extract_exact_physics.py and ran UnrealEditor-Cmd -RenderOffScreen with r.DumpShaderDebugInfo=1
```
**Observation:**
```
Exported 519/519 .t3d files (0 failures) and dumped 86 material shader directories (65 clean standalone .hlsl files including M_ShallowIntegrateVelocity, M_ShallowIntegrateHeight, M_HeightWetUpdate, M_FluxModifier*, M_InteractionSolverRipple).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Built a Blueprint K2Node exec-flow + data-flow .t3d decompiler to recover parameter-packing formulas and RenderTarget swap order hidden inside Blueprint bytecode.
**Action:**
```
Wrote and ran scripts/ue_parse_fluidflux_t3d.py across 16 core FluidFlux Blueprints
```
**Observation:**
```
Decompiled 16/16 Blueprints (BP_FluxSimulationDomain 50 graphs/459 lines, recovering ScaleZ = AreaWorldPixelSize^2 * AreaWorldSlope, OvershootingLimit = OvershootingEdge * AreaWorldPixelSize, and the exact UpdateTime canvas+RT loop).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Initial Slate callback tensor runner exited early in Editor/game mode because -ExecutePythonScript exits synchronously after script return unless run inline in Editor mode. Rewrote tensor oracle synchronously and added OpenEXR fallback when read_render_target_raw returned None on RTF_R32F/RTF_R16F GroundHeightMap and RTF_RG16F NormalHeightPing/Pong.
**Action:**
```
Wrote and ran synchronous scripts/ue59_fluidflux_tensor_oracle.py in UnrealEditor across FluxWaterfallMap, FluxRiverDynamicMap, and FluxBeachMap
```
**Observation:**
```
Captured GroundHeightMap (.exr) and checkpoints iter=[0, 1, 10, 60, 120] (.f32 + .exr) for all 3 maps into exports/tensors/manifest.json; documented handoff spec in docs/ports/fluid-flux/EXACT_PHYSICS_EXTRACTION.md.
```

## Verifier Notes
519/519 T3Ds, 86 dumped shader dirs (65 clean .hlsl), 16/16 decompiled BPs, and 3x5=15 raw tensor checkpoints verified.
