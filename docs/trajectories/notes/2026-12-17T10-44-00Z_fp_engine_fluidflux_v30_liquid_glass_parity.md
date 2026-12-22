# 2026-12-17T10-44-00Z_fp_engine_fluidflux_v30_liquid_glass_parity

- **Timestamp:** `2026-12-17T10:44:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust_gpu_fluid_rendering`
- **Verifier:** `PASS` via `cargo_test_6_crates_and_motion_verify_v30` (repaired=False)

## Task
Close all visual and real-time motion gaps between Foreplay Engine pure-Rust FluidFlux v26 and Windows UE5 FluidFlux 3.0 video references across all 11 showcase maps via iterative REA forensics, Poseidon mipmapped IFFT ocean fusion, live GPU normal/caustics compute generators, 3-mode Niagara waterfall plumes, 2K triplanar rock PBR + articulated Manny mannequin, live GPU SWE-coupled buoyancy, and verified dt=0.50s motion.

## Context
Repo: /Users/xmacbookm5/Projects/deluxeSoftware/fp-engine (Rust wgpu Metal, MPL-2.0 runtime crates). Iterative v27->v28->v29->v30 build/capture/visual-audit loop against 16 Windows UE5 FluidFlux 3.0 1080p60 screenshots.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Diagnosed why v26 looked frozen, thick, and jello-like vs Windows FluidFlux 3.0: (1) MI_WaterfallOver sets StateFoamScale=0 with translucent sheets + fast velocity-stretched M_SplashDrop/M_WaterSplash plumes instead of 92% opaque white walls; (2) fs_water lacked per-pixel mipmapped IFFT normals, Cook-Torrance GGX-Smith + Toksvig AA, and curved cumulus clouds on Waterfall; (3) capture froze sim_t=2.4 and interactive ran slow 2-substep SWE with hardcoded sin() buoyancy.
**Action:**
```
Fanned out 5 pro subagents across ifft_ocean.rs (5-level GPU compute mipmaps), fluid_flux_exact_gpu.rs (FluxNormalMapGpu 8-tap Sobel + FluxCausticsGpu 2-pass Evan Wallace Jacobian), fluid_particles_gpu.rs (M_WaterSplash/M_SplashDrop/M_SplashFlipbook), and rewrote fluid_flux_v2.rs v27 liquid-glass shader + 150 Hz SWE accumulator.
```
**Observation:**
```
v27 compiled cleanly (fixed particles closure borrow + cavity_ao test) and rendered all 14 views at 45-156 FPS. Visual audit against win_waterfall_140s/110s/15s and win_tunnel_70s/130s/190s caught 7 concrete remaining gaps: screen-door discard stipple & cyan cliff triangles on waterfall chutes, pixelated nearest-neighbor ripple_nh_buf lookup, raw white-noise dither grain in AGX_POST_WGSL underwater god rays, blurry 1024px rock normals on giant scaled boulders, pale overcast cloud threshold, missing golden diagonal tunnel sunbeams, and missing wading Manny + live GPU SWE buoyancy.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Dispatched 3 parallel pro subagents on disjoint files for v28 while patching fluid_flux_v2.rs directly: (1) fluid_flux_pbr.rs + new fluid_flux_mannequin.rs restored 2048x2048 T_CliffRock_03_N.png, added 3-axis world-space triplanar basalt fractures + golden-olive moss/lichen + 1.80m articulated Manny in 4 poses; (2) fluid_particles_gpu.rs upgraded silky 10x velocity-stretched chutes & 1.65m depth-faded mist; (3) fluid_flux_exact_gpu.rs added 3x3 dry-isolated Gaussian normal smoothing + 5-tap curl-warped moire-free caustics; (4) fluid_flux_v2.rs deleted discard stipple, added 4-tap bilinear ripple lookup, 10-step golden tunnel sunbeams, 14-step noise-free underwater god rays, FluxAsyncQueryRing GPU SWE buoyancy, and --verify-motion dt=0.50s check.
**Action:**
```
Compiled v28 (0 warnings), ran --capture captures_v28 --verify-motion, and audited all 14 renders side-by-side vs Windows UE5 FluidFlux 3.0.
```
**Observation:**
```
v28 passed motion proof (Waterfall rms_delta=0.0360 / 14.5% active px, Ocean rms_delta=0.0840 / 49.3% active px) and transformed rocks/sky/underwater/beach, but visual audit exposed 4 remaining flaws: double-dispersed rainbow caustics on submerged rocks/fish in fluid_flux_pbr.rs, diagonal PlungeSpray pickup-sticks at waterfall plunge base, Manny framed slightly low on Waterfall plunge_pool and over river chute on RiverDynamic, and over-matte waterfall chute opacity.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Applied v29 fixes (desaturated albedo-modulated caustics in fluid_flux_pbr.rs, WaterfallMist billowing cushion at plunge base, airy feathered waterfall chute alpha, exact Windows 1:1 Manny poses/camera). Visual audit of ALL 14 v29 renders caught one subtle ordering bug: full_pbr_props.update_dynamic_instances(29/40) ran BEFORE upload_frame(), so upload_frame() overwrote GPU-buoyant boats/crates with raw UE5 drop heights on FluxOceanMap/FluxSectionMap, and InverseTube distant horizon caught excess ray_glow.
**Action:**
```
Moved update_dynamic_instances(29/40) strictly AFTER upload_frame(), preserved SM_Boat_01 +0.20m pivot-to-keel calibration, attenuated distant InverseTube ray_glow, built v30 (0 warnings), ran --capture captures_v30 --verify-motion, visually audited all 14 PNGs, and ran full 6-crate Metal/CPU test suite + check_gaps.py.
```
**Observation:**
```
All 14 v30 PNGs visually verified clean (zero floating crates, zero rainbow stripes, zero grain, zero stipple, lush billowing mist, clear turquoise caustics, wading Manny). Motion verify PASS (Waterfall rms_delta=0.0308 / 13.8%, Ocean rms_delta=0.0837 / 49.2%). Full 6-crate suite PASS: 883/883 tests (foreplay-render 343, foreplay-player 184, foreplay-physics 218, foreplay-sim 63, foreplay-audio 73, foreplay-verifier -- fluid 2), 0 failures, 0 warnings.
```
