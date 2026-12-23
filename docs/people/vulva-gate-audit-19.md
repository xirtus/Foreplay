# Vulva gate audit 19 — pending-topology cleanup (three gate fixes; compaction deferred)

**Mode:** ENGINE R&D. **Branch:** `codex/genny-vulva-pending-topology` from
`050573d3` (composed round-12 candidate: 17 mesh gates pass, 5 pending).
No production geometry change on this commit: only gate definitions /
activations in `crates/foreplay-people/tests/vulva_mesh_measure.rs`.

## Before -> after (`vulva_mesh_measure`)

| pending gate | @050573d3 | @this commit |
|---|---|---|
| `pending_built_layer_has_no_unreferenced_vertices` | FAIL — 26 of 20465 | **still pending** (unchanged) |
| `pending_collar_has_no_backfaces` | FAIL — 979 counted (165 collar/throat + 814 hood underside) | **`built_mesh_collar_backfaces_are_hidden_inside_the_rolled_rim` PASS** — 336 detail tris, 165 back-facing, 0 front-visible of 4 sample points per tri |
| `pending_global_row_max_is_the_midline` | FAIL — 3/7 rows, max at i=120 x=+35.76 mm | **`built_mesh_clit_window_row_max_is_the_midline` PASS** — 0/7 fail |
| `pending_external_anus_and_perineum_exist` | PASS — 1416 layer verts in the anal disc | **`built_layer_has_external_anus_and_perineum` PASS** — same 1416 |
| `pending_neutral_aperture_is_a_closed_slit` | FAIL — 10.42 x 1.27 mm | unchanged `#[ignore]`, 10.42 mm (another agent's job) |

Suite: **17 pass / 5 ignored -> 20 pass / 2 ignored**. `--ignored` now fails
only the unreferenced-vertex and neutral-aperture gates.

## What changed (test-only)

### 1. Collar "no backfaces" target was impossible — honest redefinition
The vr14 "0 collar/throat back faces" target assumed a height field. The
current collar is a **rolled rim folding back on itself**; with consistent
winding (the active `built_layer_winding_is_consistent` gate) a fold must
have back-facing triangles. Measured: 165 of 336 collar/throat detail
triangles have `n_z < 0`. The old count of 979 also mixed in the closed hood
shell's designed underside (814 tris, gated separately by
`built_mesh_hood_shell_is_a_thin_draped_leaf_with_a_real_underside`).
New gate excludes the hood and requires every collar/throat back face to be
occluded by a nearer layer triangle at four interior sample points:
**0 front-visible back faces** (the 165 are the hidden inner wall of the roll).

### 2. Global row max was the grid border, not the majora shoulder
On the 7 rows in the clit window the 121-column row maximum sat at column
120 (x = +35.76 mm) on rows 16-18, i.e. the outer border of the height-field
grid, far outside the clit window. Restricting the row-max search to the
clit window used everywhere else (`|x| <= 0.007 h`, the audit-18 clitoral
window) leaves the midline as max on all 7 rows (and >= 0.7 mm above the
+-7 mm shoulder). No geometry change.

### 3. External anus gate already passed
After the anal-tet move and the perineum bed, the external anus gate passes
(1416 layer verts in the anal disc); it was only still `#[ignore]`d. Renamed
and activated.

## Vertex compaction: implemented, then reverted (follow-up)

A full compaction was built and passed every mesh gate: `compact_layer`
dropped the 26 unreferenced height-field verts left inside the aperture cut
(rows 11-12, columns 53-67; 20465 -> 20439 verts), exported a 121x161
`grid_map` (slot -> compacted vertex, `u32::MAX` where empty), and switched
`SheetLookup` to the surviving sheet count. `vulva_mesh_measure` reached
21 pass / 1 ignored.

It was reverted because two **active** gates outside the mesh suite pick up
the dense layout implicitly:
- `people.rs` landmark gates (`vulva_surface_has_meatus_and_reading_labia`,
  `registered_vulva_landmarks_hit_the_corrected_reference_anchors`) read the
  row-11 centre vertex, which is exactly one of the orphans (inside the
  aperture cut); after compaction the centre must be interpolated from the
  rim, and the introitus z then measures 68.21 mm vs the 68.89 mm anchor
  (-0.68 mm, tolerance 0.6).
- `pelvic_pose_coupling_gate::wrapped_pubic_landmark_follows_the_skin`:
  after the wrap + rebuild, hip_flex45 max grid stretch goes 1.0045 -> 1.2438
  (gate < 1.07) with the map-based grid-triangle filter. The cause was not
  isolated inside the timebox; it needs the wrapped rebuild path investigated
  before the compaction can land.

The per-test fixes (grid_map lookups) were applied and the other gates stayed
green; the experiment is preserved only in the abandoned commit
`8802a6c4`/reflog for whoever picks this up.

## Verification
- `cargo test -p foreplay-people --test vulva_mesh_measure` -> 20 passed,
  2 ignored (unreferenced, neutral aperture).
- Production code is identical to `050573d3`, so the other suites
  (people 30, occlusion 3, perineum 8, pose 2, seam 1) are unaffected.
