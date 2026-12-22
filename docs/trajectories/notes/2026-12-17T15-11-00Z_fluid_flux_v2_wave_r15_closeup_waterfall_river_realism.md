# 2026-12-17T15-11-00Z_fluid_flux_v2_wave_r15_closeup_waterfall_river_realism

- **Timestamp:** `2026-12-17T15:11:00Z`
- **Teacher:** `google/antigravity-frontier` (`cot_access=summary`, `effort=high`)
- **Domain:** `rendering/fluid-simulation`
- **Verifier:** `PASS` via `cargo test -p foreplay-player --bin fluid_flux_v2` (repaired=False)

## Task
Wave R15 (v35) close-up waterfall and river realism fixes in crates/foreplay-player/src/bin/fluid_flux_v2.rs: (1) eliminate vertical UV-stretched paint streaks on cliff chutes using 3D biplanar arc-length coordinates and softened WF_* constants, (2) restore crystal-clear Poseidon river/pool transparency by lowering WF_STATE_FOAM_SCALE to 0.06 with impact-gated high-threshold foam shaping, (3) eliminate square NaN quad cutouts around pool boulders by restricting dry_discard above_pool_cliff > 0.35 and flattening pool-boulder vertices for smooth per-pixel depth-fade collars, and (4) enrich vaporizing WaterfallMist emitters across lip, mid-cliff ledges, and plunge pool.

## Context
Repo: deluxeSoftware/fp-engine; crate: foreplay-player (bin fluid_flux_v2); constraint: edit only crates/foreplay-player/src/bin/fluid_flux_v2.rs and keep Coastline, Beach, Ocean, and Island_tunnel untouched.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspected vs_water, fs_water, build_preset_emitters, and unit tests in fluid_flux_v2.rs along with FluidParticleEmitter/FluidParticleKind in fluid_particles_gpu.rs. Diagnosed four coupled root causes: 2D xz UVs + WF_STREAK_SLOPE=0.05 + WF_FOAM_NORMAL_SCALE=2.40 stretched foam into vertical paint grooves; WF_STATE_FOAM_SCALE=0.35 + un-gated wave fast foam + pool-wide wf_pool_aer hid river transparency; 5-tap dry_discard on all Waterfall cells + 3.875m adaptive downstream Z grid spacing punched square holes around pool boulders; and upper-lip emitters had 0% WaterfallMist while mid-cliff emitters clustered at one height.
**Action:**
```
read_file + rg diagnostics on fluid_flux_v2.rs and fluid_particles_gpu.rs + baseline cargo test -p foreplay-player --bin fluid_flux_v2
```
**Observation:**
```
Baseline passed 27/27 tests in 14.31s; noted waterfall_emitters_and_rock_ledges_parity enforces exactly 10 emitters (3 lip + 3 mid-cliff + 4 plunge-pool) and shaders_compile_and_contain_ue59_and_ac3_features validates WGSL on Metal.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Chose true biplanar value blending (top XZ sample blended into 3D arc-length +-Z and +-X steep chute samples via textureSampleGrad with uniform-CF dpdx/dpdy inside uniform if(wf)) rather than mixing flat XZ and steep fall_arc UVs directly, avoiding derivative compression across the lip and plunge-base transitions. Updated WF_FOAM_NORMAL_SCALE=1.0, WF_STREAK_SHADE=0.38, WF_STREAK_MIP_BIAS=0.15, WF_STATE_FOAM_SCALE=0.06, added high-threshold pool foam shaping pow(clamp((foam_cov - 0.32)/0.68, 0, 1), 1.85)*0.65, confined wf_pool_aer to wf_impact_zone, gated vs_water dry_discard via above_pool_cliff > 0.35 while leveling pool-boulder vertices with 0.12m true_thickness feathering, and reconfigured all 10 Preset::Waterfall emitters to seed WaterfallMist plumes across lip, 3 ledges, and plunge pool.
**Action:**
```
edit_file(crates/foreplay-player/src/bin/fluid_flux_v2.rs) && cargo test -p foreplay-player --bin fluid_flux_v2
```
**Observation:**
```
Compiled cleanly with 0 warnings and 0 errors; all 27 unit tests including WGSL/Metal shader validation and emitter parity assertions passed (27 passed; 0 failed in 9.93s).
```

## Verifier Notes
0 compiler warnings, 0 errors, 27/27 unit tests passed including Metal WGSL validation of SCENE_V2_WGSL.
