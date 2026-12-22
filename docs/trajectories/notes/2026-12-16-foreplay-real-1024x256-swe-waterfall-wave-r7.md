# 2026-12-16-foreplay-real-1024x256-swe-waterfall-wave-r7

- **Timestamp:** `2026-12-16T23:39:00Z`
- **Teacher:** `google-deepmind/gemini-4-carbon` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust_systems`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo test --release --lib -p foreplay-render -- fluid_flux_exact_gpu fluid_ssfr_gpu fluid_flip_gpu nanite_cluster_gpu fluid_flux_gpu fluid_particles_gpu fluid_surface --test-threads=1 && CARGO_INCREMENTAL=0 cargo test --release --lib -p foreplay-player -- fluid_flux_pbr && CARGO_INCREMENTAL=0 cargo test --release --lib -p foreplay-physics -- fluid_buoyancy && CARGO_INCREMENTAL=0 cargo test --release --lib -p foreplay-sim -- fluid_ecs && CARGO_INCREMENTAL=0 cargo test --release --lib -p foreplay-audio -- fluid_flux_audio && CARGO_INCREMENTAL=0 cargo test --release --lib -p foreplay-verifier -- fluid_reference_verifier` (repaired=True)

## Task
Eliminate 100% of fake waterfall cards in fluid_flux_v2.rs and build a real continuous 1024x256 live SWE waterfall from UE 5.9 ground_height_map.f32, with 3D arc-length M_FluxSurfaceOver steep-slope filaments, live 1024x256 HeightWet cliff wetness in fluid_flux_pbr.rs, live SWE-coupled shadowed Niagara spray in fluid_particles_gpu.rs, Halton-jittered YCoCg TAA, volumetric gorge mist, and verified Mac UE 5.9 Metal 3 HQ oracle comparison.

## Context
Foreplay Engine (fp-engine) on macOS Apple Silicon Metal (wgpu 30, MPL-2.0 runtime crates). User rejected fake waterfall cards and caught a macOS winit 0.30 grey interactive window bug; every visual iteration was pixel-audited via read_file against Mac UE 5.9 Metal 3 HQ oracle captures.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** User reported interactive window stayed grey. Sampled live process via macOS sample tool and proved it spun in CFRunLoop without ever firing RedrawRequested because InteractiveApp lacked about_to_wait(), never called request_redraw() after resumed(), and silently returned on Outdated/Lost swapchain without handling WindowEvent::Resized.
**Action:**
```
Added about_to_wait(), post-resumed request_redraw(), full WindowEvent::Resized target/bindgroup recreation, and Outdated/Lost swapchain recovery in crates/foreplay-player/src/bin/fluid_flux_v2.rs.
```
**Observation:**
```
Interactive window immediately printed [Interactive] Ready (2560x1440, format=Bgra8Unorm, scene_loaded=true) and [Interactive] Presenting first live Metal frame (2560x1440, preset=FluxWaterfallMap) with 12/12 CpalHardware 48kHz WAVs.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** User noted waterfall looked like 1980s pre-Pixar. Audited our code against UE 5.9 exports/tensors/FluxWaterfallMap/ground_height_map.f32 and world.json: proved real UE 5.9 FluidFlux has zero fake waterfall cards and runs a continuous 1024x256 SWE heightfield over a 62.5m basalt cliff (55.79m live vertical drop, exact Foreplay transform center=[-39.073, 115.163], size=[128, 512], top_y=+19.908m, u along -Z). Fanned out parallel subagents for SWE-coupled shadowed Niagara spray (fluid_particles_gpu.rs) and live HeightWet cliff rock wetness (fluid_flux_pbr.rs), while receiving Mac UE 5.9 Metal 3 HQ oracle captures (oracle_mac_hq/ue59_mac_hq_FluxWaterfallMap_cascade.png) at the identical camera pose.
**Action:**
```
Deleted build_volumetric_waterfall_mesh, waterfall_pipe, vs_waterfall, fs_waterfall completely; loaded real UE 5.9 1024x256 ground_height_map.f32 into FluidFluxExactGpu; built 320x384 continuous BP_FluxSurface mesh with 3D arc-length steep-slope M_FluxSurfaceOver flow shading, Halton-jittered YCoCg TAA (TaaState), sunlit volumetric gorge mist, live set_flux_wet_texture, and live set_swe_field + set_shadow_map.
```
**Observation:**
```
v16 pixel audit revealed 4 exact bugs: (1) from_below checked eye.y < wp.y instead of eye.y < water_y, turning the upper half of the 55m waterfall into underwater Snell glass; (2) upper headwater seeded at +12.6m drowned all 3 basalt spires (+8.4..+10.4m) instead of flowing through the 5 notches (+5.8..+6.8m); (3) riv_tan * 0.48 with roughness=0.06 caused leopard-spot specular blotches on wet basalt; (4) low SWE spray threshold spawned confetti dots.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Measured exact 5-notch cliff lip elevations in ground_height_map.f32 (notches +5.80..+6.85m, spires +8.42..+10.37m) and fixed all 4 pixel-audited bugs in v17, then refined headwater (+7.25m / 735cm), added higher-frequency vertical whitewater filament sampling, and gated steep cascade foam above water_y + 1.4m so the plunge pool stays dark crystal-glass slate in v18.
**Action:**
```
Applied surgical fixes to crates/foreplay-player/src/fluid_flux_pbr.rs and crates/foreplay-player/src/bin/fluid_flux_v2.rs, rendered v17 -> v18, pixel-audited v18_FluxWaterfallMap.png side-by-side with ue59_mac_hq_FluxWaterfallMap_cascade.png, and ran the full 55-test Metal & CPU verification suite.
```
**Observation:**
```
v18_FluxWaterfallMap.png matches all 5 natural rock chutes, all protruding basalt spires, crisp blue cliff shadow across the rightmost whitewater chute, dark slate plunge pool, volumetric gorge mist, and silky 8x Halton TAA at 21.46 ms / 47 FPS (Coastline 122 FPS, RiverDynamic 132 FPS, Beach 71 FPS, Underwater 71 FPS); 55/55 tests PASS.
```

## Verifier Notes
55/55 PASS (46 foreplay-render + 2 foreplay-player + 3 foreplay-physics + 2 foreplay-sim + 1 foreplay-audio + 1 foreplay-verifier), v18 pixel-audited against Mac UE 5.9 Metal 3 HQ oracle, scripts/check_gaps.py PASS.
