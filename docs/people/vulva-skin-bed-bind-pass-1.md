# Dense skin-bed bind pass 1 — continuous sacrum-weight frame

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-bed-bind` (base `1e83a736`).
Replaces the dense skin bed's per-triangle frame switching with a continuous
per-vertex sacrum-weight field and a rotation-blended frame. No pelvic layer,
height field, topology or rest-shape change.

## What changed

`skin_bed.rs`:

* `BedBind` now carries the rest-space **dish offset vector** (`offset_rest`,
  was a per-triangle-frame `local` projection) and the host triangle's rest
  frame.
* After the host skin weights are pinned to the pelvis, `Person` refreshes a
  continuous **sacrum weight per bed vertex** (`w_sacrum`): barycentric
  interpolation of the three host vertex sacrum weights. The pure-sacrum host
  vertices become the support of one least-squares rest→pose **sacrum
  rotation** (the same rigid role the pelvic layer's global affine map has).
* `place()` blends the posed host-triangle frame rotation toward that sacrum
  rotation by `w_sacrum` using quaternion **slerp** (rotations only, not an
  affine matrix blend) and scales the offset with
  `1 + w (s - 1)` so the sacrum region is exact-rigid (`s = 1`). `w == 1` is
  exactly the sacrum rotation, `w == 0` is the old host frame.
* Boundary vertices have a zero offset, so they still sit exactly on the posed
  body edge (seam gate unchanged); they ride `bary` only.
* A wrap `reflow` still re-evaluates the patch through the old per-triangle
  host frames first (unchanged rest shape), then re-expresses offsets in the
  moved rest space; at rest both rotations are identity so `place(rest)` is the
  identity again.
* `Person` calls `refresh_skin_bed_weights()` after pinning host weights
  (initial build, `set_pelvic_state`, `rebuild_pelvic`).

No change to `pelvic.rs`, the height field, rest positions, topology, anchors,
tint, the seam contract, the perineum bed, or any shape constants.

## Probe (new example `skin_bed_bind_probe`)

Before (`1e83a736`): bed `place()` vs the sacrum rigid affine at hip_flex45 —
all 3993 (vicky) / 3921 (mandy) vertices p95 39.98 / 46.35 mm, max 55.87 /
66.25 mm; interior sacrum-pure p95 0.000 mm, **max 2.77 / 6.89 mm** from
per-triangle frame switching at host edges. After: interior sacrum-pure p95
0.000 mm, max 1.30 mm (the remaining vertices are the `w < 1` blend rim); the
non-sacrum host margin still follows its blended skin frame. The sacrum affine
fit residual is 0 (host region is rigid).

## Pose gate (`pelvic_pose_coupling_gate`, both tests pass)

After: Vicky hip_flex45 rim p95 **0.0717 mm** max 0.2941 mm; walk0 p95
0.0716 mm; run0 p95 0.0716 mm; Mandy hip_flex45 p95 0.0719 mm max 0.0724 mm.
Every pose: stretch p95 1.0000 max 1.0000, area 1.0000..1.0000, inverted 0,
aperture span/area unchanged. (Limit: rim p95 < 0.6 mm, max < 1 mm.) Rest rim
p95 0.0716–0.0719 mm (the rest mesh-interpolation residual). The failed naive
1-ring affine-blend attempt's 1.1708 mm does not occur; rotation slerp keeps
the 9.8 mm rest dish un-tilted and `place(rest)` is the identity exactly.

## Gates (required set, after final change)

`cargo test --release -p foreplay-people --no-fail-fast` on the gate binaries:
* `vulva_mesh_measure` 22 pass / 0 fail
* `vulva_depth_composition_gate` 3 pass
* `people` 30 pass
* `pelvic_pose_coupling_gate` 2 pass
* `perineum_anus_gate` 8 pass
* `vulva_layer_occlusion_gate` 3 pass
* `skin_bed_seam_gate` 1 pass
* `crotch_front_resurface_gate` 2 + `crotch_resurface_gate` 2 = 4 pass
* (also `crotch_resurface_gate` / lib unit tests as above)

Honest note: one full `cargo test -p foreplay-people` run (before the final
reflow-legacy fix) stopped at `likeness::a_whole_person_is_read_off_a_model`
with a `Likeness::to_text` round-trip mismatch (duplicate `face =` line, order
diff) — an unrelated serialization path not touched here; the required vulva
gate binaries were re-run individually after the final edit and are all
green. Not re-run to completion after the timebox.

## Files

* `crates/foreplay-people/src/skin_bed.rs` — continuous sacrum weight field,
  quaternion blend, rotation-only dish offset, wrap-safe reflow.
* `crates/foreplay-people/src/person.rs` — refresh bed weights after pins.
* `crates/foreplay-people/examples/skin_bed_bind_probe.rs` — baseline/after probe.
* this doc.
