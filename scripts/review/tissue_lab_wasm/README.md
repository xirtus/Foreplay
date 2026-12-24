# Persona tissue lab WebAssembly bridge

`src/lib.rs` compiles the production Persona tissue kernels for the browser
jiggle lab (`docs/persona/tissue-jiggle-lab.html`). It includes the original
sources by path so there is one implementation, not a copy:

* `crates/foreplay-persona/src/secondary_motion/solver.rs` — spring tier
* `crates/foreplay-persona/src/secondary_motion/tetrahedral.rs` — tetrahedral
  tissue, including the implicit Neo-Hookean path via its sibling `elastic.rs`

## Build

```sh
cargo build --offline --target wasm32-unknown-unknown --release \
  --manifest-path scripts/review/tissue_lab_wasm/Cargo.toml \
  --target-dir /tmp/fp-tissue-lab-wasm-target
cp /tmp/fp-tissue-lab-wasm-target/wasm32-unknown-unknown/release/foreplay_review_tissue_lab.wasm \
  scripts/review/static/tissue-lab.wasm
```

Add the `wasm32-unknown-unknown` rustup target if needed. The crate has its own
`[workspace]` and `Cargo.lock` so it does not join the engine workspace build.

## ABI

The module exports `memory` and flat `extern "C"` functions. There is no
wasm-bindgen glue.

| Export | Purpose |
| --- | --- |
| `lab_reserve(bytes)` | resize the shared input arena; returns its offset |
| `lab_error_ptr()` / `lab_error_len()` | UTF-8 text of the last error |
| `spring_reset()`, `spring_step(region, x,y,z, dt, fx,fy,fz, dx,dy,dz, max)` | production spring tier |
| `spring_offset(region, axis)` | last offset in metres |
| `tet_load(npoints, ntets, npins, points, tets, pins)` | copy rest cage (f32 xyz, u32 tet indices, u32 pins) |
| `tet_create(substeps, iterations, shear, bulk, damping, density, maxdisp, elastic, edge_c, volume_c, contact_local_c)` | build `TetrahedralTissueState` |
| `tet_step(dt, anchor_y, anchor_z, plate_x, previous_plate_x, plate_active, sphere_x, sphere_y, sphere_z, sphere_radius, sphere_active)` | one 120 Hz tick; the optional sphere is the lab pinch finger; returns 0 initialized, 1 advanced, 2 inversion rollback, 3 displacement rollback, negative error |
| `tet_step_targets(dt, targets_ptr, plate_x, previous_plate_x, plate_active, sphere_x, sphere_y, sphere_z, sphere_radius, sphere_active)` | explicit per-point target array (`nx3` f32) for localized Tina bounce/sway; same contact closure as `tet_step` |
| `tet_positions_ptr()` | `points * 3` f32 positions |
| `tet_metrics_ptr()` | 8 f32: worst tet volume error, min tet volume ratio, max lag, inversion rollbacks, displacement rollbacks, whole-cage volume ratio, 0, 0 |

`tet_step` uses the same identity-frame driver as `scripts/persona_tissue_foreplay.rs`:
targets are `rest + (0, anchor_y, anchor_z)`, and the optional plate keeps
`x <= plate_x` (interpolated from `previous_plate_x` per substep, one micrometre
slop). With `sphere_active` the closure also keeps every point outside the
sphere — the point projection of the same capsule/sphere contact that the
production `BodyCapsule` collider (coincident endpoints) represents. The lab's
Pinch motion uses it. `tet_step_targets` takes the complete target array from
the caller instead of the shared anchor translation; the Tina bounce/sway
drivers use it for their localized, rim-to-centre weighted target offsets. The
browser creates one independent wasm instance per Tina region, so no
multi-state ABI was needed. The tetrahedral path was checked against the published benchmark in the
browser: 1,296 tets × 1×4 gives 0.647% p95 whole-cage drift, and 2×8 at the
matched dwell gives -0.64% with zero penetration and zero rollbacks.
