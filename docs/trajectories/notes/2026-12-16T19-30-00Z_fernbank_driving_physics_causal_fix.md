# 2026-12-16T19-30-00Z_fernbank_driving_physics_causal_fix

- **Timestamp:** `2026-12-16T19:30:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust-foreplay-engine`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 cargo check -p foreplay-player --bin foreplay-player && CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 RUST_MIN_STACK=8388608 cargo test -p foreplay-player --bin foreplay-player -- fernbank_vehicles fernbank_gta_vi` (repaired=True)

## Task
Fix 4 Fernbank F8 driving bugs in foreplay-player: standing actor skating on car, reversed steering & steering lock, missing 4-wheel terrain slope & world obstacle collision, and missing Gaussian causal field tire wake & crash shockwave.

## Context
Repo: deluxeSoftware/fp-engine, crate: foreplay-player (fernbank_vehicles.rs, hyper_draw.rs, hyper_view.rs)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Diagnose coordinate convention mismatch between cooked .fpa vehicle meshes/look_at (+Z forward, +X left, -X right) and Basis3 (+X right), plus overly strong per-tick yaw damping causing sluggish cornering, missing terrain/collider wiring in hyper_view, and unconditional 3P actor draws in hyper_draw.
**Action:**
```
edit_file(fernbank_vehicles.rs, hyper_draw.rs): align Basis3 and vehicle_model_matrix to (+Z forward, -X right, +X left); add 4-wheel terrain height & slope pitch/roll + crest launch + resolve_external_obstacle_hit; add fernbank_driving_occupied actor-draw skip and FernbankCausalFieldPass.
```
**Observation:**
```
Added 4-wheel terrain probes, external obstacle impulse handler, actor draw hide guard, and 192-splat GPU causal field pass.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Wire 4-wheel terrain sampling, guarded Ground::blocked/building_blocked/static-prop collision probes, FluidFlux/VFX/causal splat emission, chase-camera terrain floor clamp, compass yaw mapping, and command movement masking into hyper_view.rs.
**Action:**
```
edit_file(hyper_view.rs) && cargo check -p foreplay-player --bin foreplay-player --tests
```
**Observation:**
```
Found 3 local errors: duplicate FernbankCausalFieldPass::clear, track.sample_ground tuple index for surface, and unused variable r2 warning (plus unrelated concurrent breakage in bin/fluid_flux.rs outside scope).
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Fix the 3 compile/warning issues and inspect CoastalBay off-road failure where is_road_or_track_corridor included coastal spawn clearings/water channels.
**Action:**
```
edit_file(hyper_draw.rs, hyper_view.rs) && restrict on_road_or_pad in step_fernbank_driving to zone_floor_height_at, raingame alleys, and actual paved road corridors
```
**Observation:**
```
cargo check -p foreplay-player --bin foreplay-player exited 0 with 0 errors and 0 warnings; cargo test passed 11/11 (9 fernbank_vehicles unit tests + 2 hyper_view integration tests).
```

## Verifier Notes
0 errors, 0 warnings on foreplay-player binary check; 11 passed, 0 failed in driving unit and integration tests.
