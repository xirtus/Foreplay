# 2026-12-17T10-27-00Z_fp_engine_silky_waterfall_plumes

- **Timestamp:** `2026-12-17T10:27:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-metal-fluid`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo test --lib -p foreplay-render fluid_particles_gpu -- --test-threads=1` (repaired=True)

## Task
Upgrade crates/foreplay-render/src/fluid_particles_gpu.rs so waterfall plumes (WaterfallMist, PlungeSpray) and river rapids foam (SurfFoam/CrestSpray) render silky, continuous, luminous velocity-stretched curtains with zero stipple or hard billboard edges, matching FluidFlux 3.0 visual references win_waterfall_140s.png and win_waterfall_15s.png.

## Context
Repo: fp-engine, crate: foreplay-render, file: crates/foreplay-render/src/fluid_particles_gpu.rs (caller fluid_flux_v2.rs untouched)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect FluidFlux 3.0 reference screenshots, fluid_particles_gpu.rs shaders/emitters, and caller configuration in fluid_flux_v2.rs to diagnose why upper-lip waterfall particles look sparse and mid-zone particles look chunky or dotty.
**Action:**
```
read_file(win_waterfall_140s.png, win_waterfall_15s.png, crates/foreplay-render/src/fluid_particles_gpu.rs, crates/foreplay-player/src/bin/fluid_flux_v2.rs)
```
**Observation:**
```
Found three root causes: (1) fluid_flux_v2 passes high SWE thresholds (slope=1.55, speed=4.8) with 48 uniform probes, starving upper cliff lips (steepness > 0.25, speed > 1.8) and falling back to plunge-pool emitters; (2) WaterfallMist had a 0.26 circular floor plus 1.30x vertex bloat and ClampToEdge T_WaveFoam cellular breakup; (3) PlungeSpray stretched too slowly (smoothstep(1.6, 16.0)) with hollow Fresnel double-rails and cellular foam dots along streaks.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Refactor SWE chute spawning with 72 probes prioritizing steep chutes (steepness > 0.25 && speed > 1.8) over flat rapids fallback, tune WaterfallMist to smooth Gaussian * dual-octave FBM wisps with 1.65 m boulder depth fade and silver-white sunlit vs blue-slate shaded undersides, switch PlungeSpray/WaterfallStream to anisotropic longitudinal filament FBM with earlier velocity stretch, and soften SurfFoam radial/border fade.
**Action:**
```
edit_file(crates/foreplay-render/src/fluid_particles_gpu.rs) && CARGO_INCREMENTAL=0 cargo test --lib -p foreplay-render fluid_particles_gpu -- --test-threads=1 --nocapture
```
**Observation:**
```
All 11 tests including new live_metal_silky_waterfall_plumes_and_zero_stipple initially passed with Streak(2x23, aspect=11.50x), slightly above the 4.5x..10.5x streak aspect target.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Calibrate max_along to mix(4.6, 6.6) and perp_mult to mix(0.90, 0.37) so falling PlungeSpray streaks stay strictly inside 4.5x..10.5x screen-projected aspect while preserving >= 6.0x in Niagara 3-mode verification, then re-verify Metal tests, compiler warnings, and downstream fluid_flux_gpu/fluid_flux_v2 checks.
**Action:**
```
edit_file(crates/foreplay-render/src/fluid_particles_gpu.rs) && CARGO_INCREMENTAL=0 cargo test --lib -p foreplay-render fluid_particles_gpu -- --test-threads=1
```
**Observation:**
```
test result: ok. 11 passed; 0 failed (batched=0.3872 ms/step, per_frame=0.2411 ms/frame, Streak=2x20 10.00x aspect gaps=0, Drop=2x13 6.50x, SurfFoam corners=[0,0,0,0], SWE steep_chute=2048/2048); combined fluid_flux+particles Metal budget=0.3960 ms/frame; cargo check fluid_flux_v2 0 warnings.
```

## Verifier Notes
Zero warnings across foreplay-render and foreplay-player check; 11/11 Metal tests passed; sub-millisecond Metal GPU step (0.2411 ms/frame, 0.3872 ms/step batched).
