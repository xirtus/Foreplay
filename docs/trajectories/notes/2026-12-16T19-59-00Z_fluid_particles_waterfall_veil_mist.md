# 2026-12-16T19-59-00Z_fluid_particles_waterfall_veil_mist

- **Timestamp:** `2026-12-16T19:59:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-metal-fluid-particles`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-render -- fluid_particles_gpu fluid_flux_gpu --nocapture --test-threads=1` (repaired=True)

## Task
Wave 42 (Lane 42B): Replace waterfall white confetti dots and flat opaque mist bar in crates/foreplay-render/src/fluid_particles_gpu.rs with multi-droplet frothy spray veils and layered wispy volumetric mist.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-render, file: crates/foreplay-render/src/fluid_particles_gpu.rs (Metal wgpu 30)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read fluid_particles_gpu.rs and fluid_flux.rs Waterfall preset, and inspect rendered baseline screenshots to diagnose why confetti dots and flat mist bar occur.
**Action:**
```
read_file(crates/foreplay-render/src/fluid_particles_gpu.rs) + dump baseline fluid_flux_overlook.png
```
**Observation:**
```
Found three root causes: (1) p.kind_seed.z was overwritten every step, causing 60 Hz billboard/UV strobe; (2) PlungeSpray/WaterfallStream rendered single tiny 0.055m solid ovals at alpha ~0.90; (3) KIND_MIST net vertical acceleration was negative (-0.785 + 0.22 = -0.565 m/s^2) under fluid_flux.rs mist_updraft=0.22 with high drag=3.4 and out_alpha up to 0.48, trapping mist on water_level_y.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Keep p.kind_seed.z persistent across lifetime, stagger PlungePoolBoil radial/height/lifetime variance, add convective height-gated buoyancy (0.5..9.0m), lower mist alpha <=0.10 with 3-octave value FBM and basalt underbelly shading, and synthesize 5-6 sheared micro-droplet/filament lobes for WaterfallStream/PlungeSpray/WadeSplash.
**Action:**
```
edit_file(crates/foreplay-render/src/fluid_particles_gpu.rs) + add Metal HDR translucency & mist height-band assertions
```
**Observation:**
```
Initial HDR translucency test hit max_a=0.975 on 1024 stacked mist particles and 0.999 on 1024 spray sheet particles; visual check of after3 showed wide sx=0.28..0.48 lobes looked slightly puffball-like on isolated splashes and mist max_y drifted to 17.05m.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Tighten mist upper-cap velocity/curl damping above target_h (0.65..9.0m), calibrate mist puff alpha <=0.095, and refine spray veil lobes to crisp sheared aerated filaments (sx=0.16..0.34, sy=0.28..0.76, alpha <=0.44) before re-verifying all Metal tests and overlook renders.
**Action:**
```
edit_file(crates/foreplay-render/src/fluid_particles_gpu.rs) && CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo test -p foreplay-render -- fluid_particles_gpu fluid_flux_gpu --nocapture --test-threads=1
```
**Observation:**
```
All 14 Metal tests passed (0 warnings): mist bands 292/340/374, max_y=9.29m, mist HDR mean=0.145/max=0.394/mean_a=0.318/max_a=0.878, spray HDR mean=0.265/max=0.618/mean_a=0.489, 24576 Metal compute 0.158 ms/frame, combined budget 0.319 ms/frame; fluid_flux_overlook.png & fernbank_fluid_particles_hdr_indirect_draw_validates_on_metal also passed.
```

## Verifier Notes
Verified on live Apple Silicon Metal wgpu 30 plus visual inspection of fluid_flux_overlook.png and fluid_flux_front_gorge.png.
