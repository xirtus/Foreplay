# 2026-12-17-foreplay-fluidflux-v21-dual-angle-waterfall-wave-r8

- **Timestamp:** `2026-12-17T08:46:00Z`
- **Teacher:** `google/gemini-frontier` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `graphics-fluid-simulation`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo test --release --lib -p foreplay-render -- fluid_flux_exact_gpu fluid_particles_gpu fluid_flip_gpu fluid_ssfr_gpu fluid_ripples_gpu fluid_surface ifft_ocean_gpu coastline_curl_gpu --test-threads=1 && cargo test --release --lib -p foreplay-player -- fluid_flux_pbr && cargo test --release --lib -p foreplay-physics -- fluid_buoyancy && cargo test --release --lib -p foreplay-sim -- fluid_ecs && cargo test --release --lib -p foreplay-audio -- fluid_flux_audio && cargo test --release --lib -p foreplay-verifier -- fluid_reference_verifier && python3 scripts/check_gaps.py` (repaired=True)

## Task
Close all 6 remaining visual defects on the zero-fake-card 1024x256 pure-Rust Metal FluidFlux waterfall (v18 -> v21) verified pixel-for-pixel on BOTH cascade and cliff_lip camera angles against the Mac UE 5.9 Metal 3 HQ oracle, and wire live per-frame FLIP+SSFR in --interactive.

## Context
repo=/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine; crates=foreplay-render,foreplay-player,foreplay-physics,foreplay-sim,foreplay-audio,foreplay-verifier; backend=wgpu 30 Apple Silicon Metal (MPL-2.0)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Audited v18_FluxWaterfallMap.png against ue59_mac_hq_FluxWaterfallMap_{cascade,cliff_lip}.png and isolated 6 defects: (1) uniform 320x384 grid stretching cliff triangles, (2) stretched vertical skirt walls on rock spires + missing M_FluxSurfaceOver.hlsl:413-444 temporal blue-noise dithered OpacityMask, (3) spiky star-dot sprite confetti from T_Splash_N alpha stamping in fluid_particles_gpu.rs, (4) missing live per-frame FLIP+SSFR in InteractiveApp, (5) overly dark rock crevices vs UE 5.9 Lumen GI in fluid_flux_pbr.rs, (6) no dual-angle cliff_lip capture. Fanned out Subagent A (fluid_particles_gpu.rs) and Subagent B (fluid_flux_pbr.rs) in parallel while coordinator upgraded fluid_flux_v2.rs.
**Action:**
```
Parallel edits: build_waterfall_adaptive_grid() (~0.18m cliff spacing), M_FluxSurfaceOver temporal blue-noise dithered OpacityMask, live interactive FLIP+SSFR, dual-angle cliff_lip capture; Subagent A replaced T_Splash_N starburst stamps with M_WaterSplash soft Gaussian clouds + 2.4x velocity-stretched falling plumes (8/8 PASS); Subagent B added 4-lobe Lumen hemisphere GI + lifted 0.24 cavity AO floor (3/3 PASS).
```
**Observation:**
```
v19 built after fixing closure mutable borrow on full_pbr_props (passed pbr: &mut FluidFluxFullPbrProps explicitly). Visual audit of v19 revealed star confetti and dark rocks were 100% solved, but exposed 4 new subtle issues: (a) 0.98m arc_push + +7.55m headwater ballooned over Spire #3 and puffed the cliff lip, (b) 3x3 neighbor fallback in sample_wet_swe extrapolated wet surf_y onto dry plunge-pool boulders creating white ramps, (c) double 3D fbm3_render on 2.2x-expanded particles added +18 ms GPU overdraw cost, (d) submerged upper-river rocks lacked caustics because fluid_flux_pbr.rs only checked y < -28.52m.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Repaired all 4 v19 findings for v20: disabled 3x3 dry-cell fallback on 1024x256 Waterfall and returned exact bilinear wet weight w_sum (eliminating boulder ramps), dialed arc_push to 0.18m and headwater to +7.32m (exposing all 4 basalt spires cleanly), replaced double 3D fbm3_render in fs_fluid_particle with hardware-filtered dual-scale T_WaveFoam lookup + 0.72+0.85*age_norm expansion, and added upper_river_d caustic depth in fluid_flux_pbr.rs for glowing golden upper-river stones.
**Action:**
```
Applied surgical edits to fluid_particles_gpu.rs, fluid_flux_pbr.rs, and fluid_flux_v2.rs, then captured and inspected v20_FluxWaterfallMap.png and v20_FluxWaterfallMap_cliff_lip.png.
```
**Observation:**
```
v20 slashed Waterfall GPU time by -13 ms (41.99 -> 29.16 ms) and Underwater by -17 ms (36.96 -> 19.57 ms). Visual audit showed all 5 chutes, all 4 dry spires, golden upper-river caustics, and glassy cerulean cliff lip matched UE 5.9 closely, leaving only 3 tiny polish items: (1) calm downstream lake still had faint mist dots because try_spawn_from_swe_field computed slope from underwater seabed g_c instead of water surface elevation (h - g), (2) adaptive water grid ended at z=+175m before far lake shore, (3) volumetric gorge mist (max 0.46) slightly veiled lower spire contrast.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Root-caused the calm-lake mist dots to seabed-gradient vs water-surface-gradient in try_spawn_from_swe_field: calm flat water over a steep submerged boulder has large seabed slope |grad(g)| but zero water surface slope |grad(h - g)| == 0. Switching to water surface slope (h - g) cleanly eliminates 100% of phantom lake mist while preserving cliff-lip & cascade spray. Extended adaptive grid downstream z to +290m, balanced gorge mist to max 0.24, and lifted sunlit foam crests.
**Action:**
```
Patched try_spawn_from_swe_field in fluid_particles_gpu.rs and grid/mist/foam tuning in fluid_flux_v2.rs, captured v21, pixel-audited all 6 PNGs, and ran full 36-test Metal & CPU suite + check_gaps.py.
```
**Observation:**
```
v21_FluxWaterfallMap.png and v21_FluxWaterfallMap_cliff_lip.png match ue59_mac_hq_FluxWaterfallMap_{cascade,cliff_lip}.png with zero fake cards, zero boulder ramps, zero star confetti, zero calm-lake mist dots, glowing golden upper-river caustics, and full lake coverage. Full 36/36 Metal GPU & CPU suite PASS with 0 failures and 0 Metal validation errors; scripts/check_gaps.py PASS.
```

## Verifier Notes
36/36 Metal & CPU tests passed after final v21 edits (26 foreplay-render + 3 foreplay-player::fluid_flux_pbr + 3 foreplay-physics + 2 foreplay-sim + 1 foreplay-audio + 1 foreplay-verifier) + 6/6 dual-angle v21 PNG captures visually audited against Mac UE 5.9 Metal 3 HQ oracle.
