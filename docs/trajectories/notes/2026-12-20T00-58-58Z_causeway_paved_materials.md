# 2026-12-20T00-58-58Z_causeway_paved_materials

- **Timestamp:** `2026-12-20T00:58:58Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `foreplay-causeway-vehicle-support`
- **Verifier:** `PASS` via `cargo run --offline --locked -p foreplay-player --example causeway_paved_materials -- /tmp/causeway-paved-materials` (repaired=True)

## Task
Compare asphalt settlement, staggered cobble setts and concrete slab joints through Foreplay's native saved road path.

## Context
The combined Causeway pin e0cc0df8 carries the published material-relief kernel. Three matched synthetic geometry controls use one identical base terrain configuration.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Use the same slope, width, seed, renderer and camera so each fixture isolates the geometric effect of its material.
**Action:**
```
Created causeway_paved_materials.rs. A native scene reload installs each road collider, two traces check submesh heights and named points measure feature contrast. Wrote a control scope and reproduction guide.
```
**Observation:**
```
The fixture verifies matching logical collider ownership and rejects insufficient feature amplitude.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** The first combined-pin build reused default-feature IR metadata from before both the erosion and BMX updates.
**Action:**
```
cargo run --offline --locked -p foreplay-player --example causeway_paved_materials -- /tmp/causeway-paved-materials
```
**Observation:**
```
Foreplay terrain compile reported missing BmxTrailProfile, ProtectedCorridor and WeatheredHillside even though they were present in the IR sources.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Refresh the default-feature dependency fingerprint, then run the saved-scene experiment against the pinned source.
**Action:**
```
touch crates/foreplay-ir/src/lib.rs && cargo run --offline --locked -p foreplay-player --example causeway_paved_materials -- /tmp/causeway-paved-materials
```
**Observation:**
```
Matched native geometry probe. Flat control terrain, seed 0, identical road, camera, and lighting.
asphalt: witness contrast 31.000 mm; 1205 probes; max mesh/Rapier error 0.00016 mm; Metal/wgpu30-Unified; 3 draws
  upstream_flank: +0.000 mm from the control crown
  settlement: -31.000 mm from the control crown
  downstream_flank: +0.000 mm from the control crown
cobble: witness contrast 16.669 mm; 1206 probes; max mesh/Rapier error 0.00038 mm; Metal/wgpu30-Unified; 3 draws
  even_row_crown: +7.429 mm from the control crown
  even_row_bed: -9.472 mm from the control crown
  odd_row_crown: +7.334 mm from the control crown
  odd_row_bed: -9.335 mm from the control crown
concrete: witness contrast 25.989 mm; 1206 probes; max mesh/Rapier error 0.00015 mm; Metal/wgpu30-Unified; 3 draws
  first_panel_crown: +9.999 mm from the control crown
  first_joint: -15.990 mm from the control crown
  second_panel_crown: +9.998 mm from the control crown
  second_joint: -15.998 mm from the control crown
```

## Verifier Notes
All geometrical contrasts, collider identities and errors passed. Saved scene controls and matched Metal captures collected.
