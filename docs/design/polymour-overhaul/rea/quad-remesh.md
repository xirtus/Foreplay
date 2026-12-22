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

Real-time angle (release, 4-core container, no GPU; wave 1 → wave 2 "realtime"):

| Case (82k-tri irregular sphere) | Wave 1 | Now |
|---|---|---|
| Full remesh → 59k triangles | 0.94 s | **0.60 s** |
| Full remesh, quad-dominant (84 % quads) | 1.24 s | **0.73 s** |
| `remesh_local` edit (patch 581 → 565 tris, 63 seam verts) | — (full 0.57 s) | **16 ms** (4 threads), 25 ms (1 thread) |

Wave 2 removed algorithmic waste (fixed-stack BVH with per-node slab bounds and per-triangle
plane pruning, hinted closest-point queries that keep the identical winner, speculative collapse
projections, allocation-free flips, deduplicated Hausdorff samples) and parallelised the
order-free passes with rayon (batched projection, Jacobi relax / orientation field, BVH build,
edge sort, measure). Output is **bit-identical** to the wave-1 single-thread result and
independent of the thread count (`remesh_is_thread_count_independent`). The greedy
collapse/flip passes stay sequential, so the full-remesh target of < 300 ms is **not met**.

`remesh_local(prev, input, region, spec)` re-meshes only the patch of the previous output
within 2·lmax of an edit region: seam vertices are pinned and seam edges never split, the
reference is cropped to the patch, and the result is stitched back. The receipt reports patch
Hausdorff, within-tolerance fraction and global closed/manifold. Every result carries a
measurable receipt instead of an opaque "looks right".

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
- `remesh_is_thread_count_independent` — 1-thread pool == default pool, bit for bit.
- `remesh_local_edit_stitches_seam_and_keeps_the_rest` — vertices outside the patch unchanged,
  closed + manifold after stitching, patch Hausdorff < 1.5 × full-recook Hausdorff.
- `remesh_bench_50k`, `remesh_local_bench` (ignored; release timing).

## Not done yet

Pure-quad extraction from a position field / global parameterisation; guide curves; UV-seam
"harden" mode; per-point size attributes; a parallel (graph-coloured) collapse/flip to reach
the < 300 ms full-remesh target; a GPU relax kernel; `remesh_local` for quad-dominant and
symmetric specs (these fall back to a full remesh today).
