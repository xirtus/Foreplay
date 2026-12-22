# 2026-12-18T16-30-18Z_oxide_neptune_live_cascade

- **Timestamp:** `2026-12-18T16:30:18Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `rust-wgpu-gameplay-rendering`
- **Verifier:** `PASS` via `rustc --edition=2024 -L dependency=target/debug/deps --extern wgpu=target/debug/deps/libwgpu-5e0f8cd2ba5a6f2b.rlib --extern neptune=target/debug/deps/libneptune-a592da7352664fdb.rlib --extern pollster=target/debug/deps/libpollster-40b23459ab713296.rlib --extern bevy_math=target/debug/deps/libbevy_math-65dd133e05dc13f9.rlib --extern bytemuck=target/debug/deps/libbytemuck-6f9d9e476652e021.rlib /tmp/oxide-neptune-metal-debug/exact.rs -o /tmp/oxide-neptune-metal-debug/exact && /tmp/oxide-neptune-metal-debug/exact` (repaired=True)

## Task
Integrate live Neptune waterfall, playable water and depth-aware plume in the Oxide island while using owned procedural waterline rocks and existing collision.

## Context
fp-engine foreplay-player, Oxide MST island, Apple Metal, mounted MstProIsland landscape, Neptune public tag v0.3.0 revision 0d57c009.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Fit the visual flow to the existing west-bank grade rather than moving travel terrain or collision. Preserve a shallow apron at the basin contact and use a surveyed deeper point for swimming.
**Action:**
```
Sample landscape_mst_pro_island.f32 via the world.json bounds, fit ballistic chutes in waterfall.rs, and call Neptune FluidWaterfallStreaksGpu after the basin pass.
```
**Observation:**
```
Eight chutes terminate near elevation 0.68 m after 0.9775–1.4269 s. FALL_POOL (−35,0.6,52) is 1.773828 m deep. Mounted-contact headless Rust gate passed after crest alignment.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Replace the four profile meshes at the waterfall with the owned bank material and preserve original transforms and collision. Frame the result from over the active water.
**Action:**
```
Use shoreline::bank for one mesh 59 and three mesh 60 render instances in scene_art.rs. Use camera eye (−30,2.65,56) and focus (−60.5,4.25,47).
```
**Observation:**
```
Mounted scan footprints fit profile grids between 22×39 and 51×99. The v0.2 matched capture rendered on Metal; the wider shot includes the basin and player. Unreplaced background rocks remain visible.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Verify the Neptune particle and volume paths independently on Foreplay’s default Metal device.
**Action:**
```
Run /tmp/oxide-neptune-metal-debug/run against the v0.3.0 Neptune build.
```
**Observation:**
```
Device::create_pipeline_layout reported 10 storage-buffer bindings in COMPUTE with limit 8 for fluid_particles_pl.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Compute 768 small, deterministic visual packets from the existing plunge emitters and submit those records to Neptune’s volume passes. The renderer stays within the default device bindings.
**Action:**
```
Patch ImpactMist in crates/foreplay-player/src/oxide_mst_view/waterfall.rs, rustfmt, git diff --check, then compile and run /tmp/oxide-neptune-metal-debug/exact using the same v0.3.0 and wgpu rlibs.
```
**Observation:**
```
Metal native vapor construction, encode and HDR readback passed with 1,531 filled pixels at the default 8 COMPUTE storage bindings. The source-level mounted-contact gate and integrated visual capture are separate checks.
```

## Verifier Notes
The smoke harness extracted the revised ImpactMist implementation and scene camera matrices verbatim, exercised queue upload, Neptune composite, and GPU readback.
