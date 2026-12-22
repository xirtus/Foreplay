# REA study card — Convert VDB with adaptive meshing (T22)

**Status:** first cut implemented, 2026-12-22. Code:
`crates/foreplay-polyamour/src/vdb_mesh.rs`, SOP `SopOp::ConvertVdbAdaptive { policy }`. The
existing `SopOp::ConvertVdb` (fixed Surface Nets) is unchanged.

## What Houdini's tool does (own words)

[Convert VDB](https://www.sidefx.com/docs/houdini/nodes/sop/convertvdb.html), when turning a
volume into polygons, takes an iso value and an adaptivity amount (higher = fewer, larger
polygons), a separate adaptivity for regions inside a reference surface, an option to sharpen
edges and corners with an edge tolerance, reference-surface attribute transfer and seam groups,
and optional mask / adaptivity fields.

## What we do

`MeshingPolicy { iso, adaptivity, sharpen, feature_angle_deg }`:

1. Dual extraction over the sparse bricks. Smooth mode: mass point of edge crossings
   Newton-projected onto the trilinear zero level. `sharpen`: Hermite quadric (dual contouring)
   with a weak pull toward the mass point, clamped to the cell.
2. `adaptivity > 0` sets a **chordal error bound** `ε = adaptivity × voxel` and re-meshes the
   dual mesh with the curvature/tolerance sizing of the remesher (T04), preserving feature lines.
   Houdini's adaptivity is a unitless slider; ours is a declared bound
   (`MeshingReport.declared_error_bound_m`) that the tests check against the analytic surface.
3. Deterministic output, closed/manifold flags in the receipt.

Measured: 0.7 m sphere at 0.04 m voxels — dual mesh 11 424 triangles; adaptivity 0.25 gives 630
triangles, both within their declared bound against the analytic sphere. Sharpen recovers a box
corner to < 0.35 voxel (plain dual vertices sit ~0.5 voxel inside).

Wave 2 (realtime): the dual extraction uses the shared `SdfReader` and the parallel per-brick
`sign_change_cells`, and places vertices in parallel. Output is bit-identical (hash-checked,
smooth and sharpen). The 9k-vertex box-sphere test case (both modes) went from 0.28 s to 0.03 s,
and `convert_vdb` Surface Nets on 17k points from 0.27 s to ~0.03 s (release, 4 cores).

## Acceptance tests (`vdb_mesh.rs`)

`adaptive_sphere_fewer_triangles_within_bound`, `sharpen_recovers_box_edges`,
`adaptive_convert_is_deterministic`.

## Not done yet

Reference-surface attribute transfer and seam groups for the adaptive path, internal-region
adaptivity, mask fields, per-chunk seam-stable meshing for streamed bricks, sharper normals
(one-sided gradients) for sub-0.2-voxel corners, WGSL, and an incremental (dirty-brick)
re-extraction for the adaptive path.
