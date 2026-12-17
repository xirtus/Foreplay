# fp_engine_wave_r0_mac_ue59_oracle_and_hlsl_extract_20261216

- **Timestamp:** `2026-12-16T20:01:00Z`
- **Teacher:** `google/gemini-4-neon` (`cot_access=summary`, `effort=high`)
- **Domain:** `fluid-rendering-oracle-and-extraction`
- **Verifier:** `PASS` via `python3 scripts/check_gaps.py && cargo run --release -p foreplay-player --bin fluid_flux -- --capture ... && UnrealEditor-Cmd FluidFlux extraction` (repaired=True)

## Task
Stand up read-only Mac UE 5.9 FluidFlux Oracle, extract 100% FluidFlux textures/audio/MIs/verbatim HLSL, add --capture to bin/fluid_flux, visually inspect Foreplay's 4 baseline renders, and establish Honest Gap Ledger.

## Context
Apple M5 macOS with local /Users/Shared/Epic Games/UE_5.9 and fp-engine workspace.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Created read-only symlinked UE 5.9 oracle project at port_mounts/oracle-runs/ue59-fluidflux/ so original UE project is never modified. Built scripts/ue59_mac_fluidflux_extract.py; first run failed on AssetData.get_soft_object_path (repaired to to_soft_object_path); second run succeeded in 39s exporting 81/81 full-res 4K Texture2Ds (439MB), 12/12 SoundWave WAVs (39MB), and 73/73 MaterialInstanceConstants with 0 errors.
**Action:**
```
Ran UnrealEditor-Cmd -NullRHI -ExecutePythonScript=scripts/ue59_mac_fluidflux_extract.py
```
**Observation:**
```
LogPython: DONE: materials=115, mat_funcs=250, MIs=73, textures=81/81, audio=12/12, errors=0
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Added headless --capture <dir> to crates/foreplay-player/src/bin/fluid_flux.rs (fixed 5 wgpu 30 path/type errors), built release binary, rendered all 4 FluidFlux presets at 1280x720, and visually inspected every PNG directly. Confirmed severe visual defects: Rossignac-Borrel decimation mangles rocks into spiked clay blobs, zero PBR textures/shadows/AO, razor-sharp flat waterfall paper card, unchecked refraction ghost-halo bleed around rocks, blinding white mist wall on coastline, and plastic cyan river.
**Action:**
```
cargo run --release -p foreplay-player --bin fluid_flux -- --capture port_mounts/oracle-runs/ue59-fluidflux/captures && read_file on all 4 PNGs
```
**Observation:**
```
4 PNGs saved (3.61–12.42 ms/frame) and visually audited; every defect recorded in docs/GAPS.md and docs/gaps.json.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Attempted live MetalRHI UnrealEditor capture; discovered Xcode 27.3 is missing MetalToolchain component (requires xcodebuild -downloadComponent MetalToolchain). Meanwhile built fast O(N) scripts/ue_extract_verbatim_hlsl.py (replacing slow regex) to extract verbatim HLSL from MaterialExpressionCustom and NiagaraScript uassets.
**Action:**
```
Ran scripts/ue_extract_verbatim_hlsl.py against Content/FluidFlux
```
**Observation:**
```
Extracted 38 material files (66 verbatim HLSL blocks: MF_ShallowIntegrateVelocity, MF_DampWave, MF_Swirl, MF_LightScattering, MF_UnderwaterReflection, MF_Aberration, MF_Blur, etc.) and 29 Niagara files (117 verbatim GPU compute HLSL shaders).
```

## Verifier Notes
81/81 textures, 12/12 WAVs, 73/73 MIs, 183 verbatim HLSL blocks extracted; 4 Foreplay 1280x720 baselines captured & visually audited; Gap Ledger active.
