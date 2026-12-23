# Vulva gate audit 17 — geometry fix 6df5c02a: shape-coordinate probes

**Registered candidate 63937166 + overhang gate definition fix: see `docs/people/vulva-gate-audit-18.md`.**

**Mode:** ENGINE R&D. **Branch:** `codex/genny-gate-audit-4` from
`codex/genny-master-merge` @ **6df5c02a** (flat-x recess, row-only z shift,
aperture ry 0.00037, re-derived canal axis; merged 48afe778).
Only `crates/foreplay-people/tests/vulva_mesh_measure.rs` + reports changed.
Geometry and `tests/people.rs` stay with the registration lane.

## What the re-baseline changed

- **Depth and midline rows now use the PCHIP shape coordinate**:
  `y = y_pubis + vulva_t_for_shape(-0.0108 + zmm/(h*1000)) * h` (the inverse
  map `vulva_t_for_shape`), exactly as `people.rs` does. Using the physical
  anchor row (`y_pubis - 0.0007 h`) was wrong: the PCHIP compresses y.
- **Canal axis** now reads `FEMALE_CANAL_APEX_OFFSET_Y/Z` (re-derived to
  +0.03246 / −0.005963 h) instead of the pass-12 literals 0.008 / −0.030.
- **Seam target** compares the built seam to the registered aperture constants:
  42 rim-seam verts, **10.47 × 1.23 mm** (6.3 × 0.74‰; 2×`VULVA_APERTURE_RY_H`
  0.00037 h). The cut sits between glans (−0.0007) and fourchette (−0.0034).
- Anus/perineum predicate uses the shared intro offset and the new grid bottom
  (`VULVA_GRID_BOTTOM_T` = −0.004328).

## Gates that now pass and were un-ignored

| gate | measured |
|---|---|
| `built_mesh_single_mound_depth_profile_matches_reference` | **6.67 / 4.45 / 1.80 / 8.30 mm** at shape z=0/+4/+8/−4 (ref 6.7/4.4/1.7/8.0 ±0.35); central-band imax 60 |
| `built_mesh_midline_is_1_5mm_forward_in_the_clit_window` | **0/7** shape-knot rows fail (worst gap **4.447 mm**); rows floor lowered 10→5 because the PCHIP window really has 7 rows, not 14 |
| `built_mesh_open_state_midline_depth_holds` | open: 0/7 rows fail, worst gap 4.163 mm |
| `built_mesh_throat_does_not_flare_in_height` | **1.079×** cut height as well as 1.079× width (was 2.961×) |
| `built_mesh_state_controls_open_a_real_aperture` | seam 10.47×1.23 → 19.910×2.338 mm; ratio **3.61×**; loops [560,42]→[560,82]; aperture_triangles 2; open midline 0/7 |
| `built_mesh_aperture_is_open_behind_the_slit` (new, replaces the axis-ray gate) | straight-back ray from seam centre: first layer hit **5.395 mm** (host-only 1.811 mm), aperture height 1.231 mm → not capped |

### The pass-12 "canal-axis ray" target is retired, not silently failed

After the re-derivation the canal axis is nearly +y (dy≈0.99), while the
registered aperture is a 1.23 mm-tall slit in the +z-facing surface. A ray
along the canal axis leaves the slit at the rim after ~0.6 mm *whether or not a
cap exists* — it measures slit aspect, not openness. The new active gate
casts a ray straight back from the seam centre and requires it to travel more
than 2×the aperture half-height (1.231 mm) before hitting the lining; it
travels 5.395 mm. A blinded scan (0°–16° off −z) also reaches 4.79–5.61 mm.
The topological hole (2 boundary loops, no cap) is unchanged.

## New true regression found at 6df5c02a: rim flush lost

`vulva_z_shift(t_row)` (needed to land glans/introitus/fourchette z targets)
is added to `lift` for **every column of a row**, including the grid rim.
The rim is no longer flush:

- 560 outer-rim verts vs host triangles: median 0.192 mm, **max 3.190 mm**
  (0.00192 h; before the fix max 0.195 mm).
- worst verts are grid x-edge rows j=17/18 (x=±0.03576 m, y≈0.84065):
  layer_z − host_z = **−2.65 mm** (the rim sinks 2.65 mm into the host skin).
- Cause: `lift = (f + 0.00008) * h + vulva_z_shift(t_row)` has no edge feather;
  the fix is to multiply the shift by the same feather `w` used by the field
  (w is 1 over the middle and 0 on the rim).
- Encoded as `pending_built_mesh_rim_is_flush_with_host_skin` (honest
  pending), reported to the geometry lane.

## Remaining pending gates at 6df5c02a (10)

| pending gate | measurement |
|---|---|
| `pending_built_mesh_rim_is_flush_with_host_skin` | median .192 mm / max 3.190 mm / worst −2.65 mm (see above) |
| `pending_built_layer_has_no_unreferenced_vertices` | **26** of 19,607 verts unreferenced (was 115) |
| `pending_built_layer_winding_is_consistent` | **54** inconsistent-winding edges (was 112) |
| `pending_built_layer_has_no_self_intersections` | **298** non-adjacent pairs (was 397) |
| `pending_collar_has_no_backfaces` | **74** collar/throat back-facing detail tris (was 60) |
| `pending_global_row_max_is_the_midline` | **6/7** shape-knot rows off-axis (was 22/22) |
| `pending_neutral_aperture_is_a_closed_slit` | seam **10.47 mm** wide (vr14 closed-slit ≤1.5 mm) |
| `pending_clitoral_hood_has_an_overhang_and_covers_the_glans` | 0.43 mm² double-hit (2 cells), 0.1 % back-facing; 42 detail vertices coincide in xy with the seam; no overhang |
| `pending_built_mesh_minora_ridge_is_measurable` | no resolvable labia-minora ridge curve (target 9.0–9.6‰) |
| `pending_external_anus_and_perineum_exist` | 0 layer verts in the anal disc, nearest 55.3 mm |

Other numbers: topology 19,607 appended verts (19,581 used), 38,560 tris,
boundary 602 = [560, 42], 0 non-manifold, χ 0; symmetry max 0.457 mm / mean
0.111 mm / 0 pairs >0.5 mm; Walk/Run area ratio 0.999–1.002, no normal-opposed
triangles; anus nearest 55.31 mm, layer bottom t −0.00433.

## Tests

```
cargo test -p foreplay-people --test vulva_mesh_measure
  → 11 passed; 0 failed; 10 ignored
cargo test -p foreplay-people --test vulva_mesh_measure -- --ignored
  → 0 passed; 10 failed (each with its measured number)
```

Remaining true failures = the 10 pending gates above; the only one that is a
new regression from this geometry fix is the rim flush (row-only z shift not
feathered at the rim).
