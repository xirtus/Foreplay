# 2026-12-18T00-16-00Z_oxide_p0_gpu_cpu_opts

- **Timestamp:** `2026-12-18T00:16:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-wgpu-metal-optimization`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo check -p foreplay-player --bin foreplay-player && CARGO_INCREMENTAL=0 cargo test -p foreplay-player --bin foreplay-player flora / fernbank_grade / hyper_geometry / hyper_actor / hyper_land` (repaired=False)

## Task
Implement targeted Oxide P0 GPU/CPU optimizations in foreplay-player (hyper_flora scratch buffer, hyper_actor & hyper_geometry/sun shadow group-1/cutout skip, fernbank_grade bind-group cache, hyper_land.wgsl depth_at dedup) with 100% visual parity and test verification.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-player, wgpu 30.0.2 Metal, MPL-2.0

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Read target sections across hyper_flora.rs, hyper_actor.rs, hyper_geometry/sun.rs, fernbank_grade.rs, and hyper_land.wgsl, plus check wgpu-core-30.0.2 bind-group validation rules before skipping group-1 binds on shadow pipelines.
**Action:**
```
read_file on the 5 target modules and wgpu-core-30.0.2/src/command/bind.rs + validation.rs
```
**Observation:**
```
wgpu-core Binder::check_compatibility requires every Some(bgl) in PipelineLayout::bind_group_layouts to be bound on draw, whereas validation::check_stage checks only statically accessed entry-point bindings. Thus shadow pipelines skipping group-1 binds must use PipelineLayouts that omit group 1 (and group 2).
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Implement all 4 P0 optimizations: reusable scratch_plots Vec<Vec3> in Cover; shadow_layout without group 1 for HyperActor::caster and skipping set_bind_group(1) in draw_parts/Hart::draw; HyperSurface masked flag + Casters::caster_opaque (fragment: None, group-0-only layout) with contiguous opaque-span coalescing in draw_shadow; Mutex<Option<(TextureView, BindGroup)>> cache in FernbankGradePass; and single depth_at(p) evaluation in hyper_land.wgsl sea_fs.
**Action:**
```
edit_file across hyper_flora.rs, hyper_actor.rs, hyper_trail_ride.rs, hyper_geometry.rs, hyper_geometry/sun.rs, fernbank_grade.rs, hyper_land.wgsl
```
**Observation:**
```
CARGO_INCREMENTAL=0 cargo check -p foreplay-player --bin foreplay-player exited 0 with 0 errors and 0 new warnings.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Add real-GPU wgpu/Metal validation tests covering BindGroup cache reuse/swap in fernbank_grade, opaque vs cutout depth parity in hyper_geometry/tests.rs, and group-1-free shadow caster validation in hyper_actor.rs, then verify all module test suites.
**Action:**
```
edit_file to add unit tests and run CARGO_INCREMENTAL=0 cargo test -p foreplay-player --bin foreplay-player for flora, fernbank_grade, hyper_geometry, hyper_actor, and hyper_land
```
**Observation:**
```
Note: hyper_flora.rs is mounted as hyper_draw::flora, so flora filter runs its 6 non-ignored tests (all passed). fernbank_grade: 8 passed; hyper_geometry: 8 passed (4 ignored); hyper_actor: 8 passed (15 ignored); hyper_land: 4 passed (1 ignored). Zero validation errors.
```

## Verifier Notes
All checks and targeted GPU validation tests passed cleanly on Apple Silicon Metal after the final edit.
