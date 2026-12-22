# REA study card — Remesh / Quad Remesh (T04)

**Status:** implemented (stage a + b), 2026-12-22. Code: `crates/foreplay-polyamour/src/remesh.rs`,
SOP `SopOp::Remesh { spec: RemeshSpec }`. Clean-room: public manual pages only, no Apprentice
captures, no SideFX code or assets.

## What Houdini's tools do (own words)

- **Remesh** ([manual](https://www.sidefx.com/docs/houdini/nodes/sop/remesh.html)) rebuilds a
  surface as near-equilateral triangles. It has a uniform mode and an adaptive mode (small
  triangles where the surface is detailed, large where it is flat) with min/max size, relative
  density and a gradation limit, honours hard edge/point groups and UV seams, and can output a
  per-triangle quality attribute.
- **Quad Remesh** ([manual](https://www.sidefx.com/docs/houdini/nodes/sop/quadremesh.html))
  produces an all-quad mesh with deliberate edge flow by building a smoothed direction field
  (aligned to curvature, boundaries, feature edges and optional guides), computing a global
  parameterisation and extracting the grid. Resolution is set by count, area or tolerance; it
  supports mirror symmetry, adaptive sizing and feature/boundary preservation.

## What we do (and why it is better for a real-time engine)

| Aspect | Foreplay |
|---|---|
| Algorithm | Incremental split / collapse / valence flip / tangential relax with projection onto a BVH of the input after every pass (published "isotropic remeshing" loop). |
| Adaptive | Per-vertex size from `L = sqrt(6·ε·r − 3·ε²)` (curvature radius `r`), clamped to `[0.25, 4]×target` and graded (`|ΔL| ≤ 0.5·distance`). `error_bound_m` turns it into a chordal-error-bounded mesher, reused by adaptive VDB conversion (T22). |
| Features | Dihedral > `feature_angle_deg`, boundaries, non-manifold edges and the `sharp_crease` / named hard-edge groups become constrained polylines; feature vertices slide only along them, corners never move. |
| Quads | 4-RoSy orientation field smoothed with feature lines as hard constraints, greedy deterministic field-aligned triangle pairing (shape + alignment score), quad-graph relaxation projected back to the input. Quad-dominant, not pure-quad. |
| Symmetry | Input clipped by the mirror plane, half remeshed with the cut as a boundary constraint, mirrored and welded — output is exactly symmetric. |
| Attributes | Point/vertex attrs by closest-point barycentric sampling with each attribute's interpolation rule; prim attrs and prim groups copied from the source primitive under each face centroid; point groups by dominant source point; edge groups by on-segment test; output feature lines exported as `remesh_feature` edge group; dropped content (polylines, packed, VDB, loose edges) listed in the receipt. |
| Determinism | Fixed hasher, sorted candidate lists, Jacobi updates, quantised positions (`target/4096`): bit-identical repeat is a test. |
| Receipt | `RemeshReport`: counts, quad fraction, mean edge, CV, fraction within `[0.5,1.5]×local target`, sampled Hausdorff both directions, feature edge counts, closed/manifold flags, min angle, unclaimed content. |

Real-time angle: single-threaded release build remeshes an 82k-triangle irregular sphere to 59k
triangles in **0.94 s**, quad-dominant (84 % quads) in **1.26 s** (4-core container; no SIMD or
threads yet). Every result carries a measurable receipt instead of an opaque "looks right".

## Acceptance tests (all in `remesh.rs`)

- `remesh_sphere_edge_length_histogram` — mean within 12 % of target, ≥97 % of edges in
  `[0.5,1.5]×target`, CV < 0.2, closed + manifold, Hausdorff < 0.01 both ways, min angle > 15°.
- `remesh_beveled_box_preserves_features` — chamfered box: every input corner kept exactly,
  feature dihedrals stay > 34°, total feature length equals the analytic value to 1e-3,
  Hausdorff < 1e-3.
- `remesh_is_bit_identical_on_repeat` (adaptive + quad-dominant).
- `remesh_adaptive_refines_curvature` — rim edges < 0.75× cap edges on an oblate ellipsoid.
- `remesh_quad_dominant_sphere` (> 75 % quads), `remesh_quad_dominant_box_aligns_to_features`.
- `remesh_symmetry_is_exact` — every vertex has a mirror partner on an asymmetric tessellation.
- `remesh_geo_transfers_attributes_and_groups`, `remesh_sop_node_cooks_in_dag`.
- `remesh_bench_50k` (ignored; release timing).

## Not done yet

Pure-quad extraction from a position field / global parameterisation; guide curves; UV-seam
"harden" mode; parallel passes and a GPU relax kernel; per-point size attributes.
