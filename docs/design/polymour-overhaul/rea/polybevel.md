# REA study card: PolyBevel (register T01)

**Reference (public manual, read 2026-12-22):** <https://www.sidefx.com/docs/houdini/nodes/sop/polybevel.html>
**Implementation:** `crates/foreplay-polyamour/src/sop_modeling.rs` (`poly_bevel`, `SopOp::PolyBevel`)
**Provenance:** clean-room. Only the public manual page was read, summarised below in our own words. No SideFX text, code, scene files or Apprentice output are in the repo.

## What the Houdini tool does (our summary)

It rounds off or flattens selected edges or corners. An empty selection means "all". Unshared, over-shared and inconsistently wound edges are left out. The cut-back distance can be scaled per point by an attribute. Near-coplanar edges can be skipped below an angle threshold. The fillet can be left open, flat or round, with a set number of rows and a bulge (convexity) control. Profiles can come from a ramp or a curve. Several overlap rules stop offsets from running into each other. Output groups mark corner fillet faces, edge fillet faces and the border of the fillet.

## What Polymour does differently (real-time angle)

- **Stable ids.** Faces that are cut back keep their primitive index, groups and attributes. Fillet strips and corner patches are appended. A `ModelingDelta` lists created, modified and removed points and primitives, plus every output element's parent. Downstream recooks and selections can follow ids instead of re-picking.
- **One shared corner construction.** Each affected corner is rebuilt from its closed manifold fan. Inner points come from the intersection of offset lines. Slide points sit on unbevelled edges. Profiles are shared by both strip ends and the corner patch. Two bevelled edges that meet between the same cut points share one fillet curve, so no zero-area patch is made. The result is watertight by construction (tested).
- **Attribute policy instead of special cases.** New points and vertices are weighted blends of their source elements. Integer and string labels copy an explicit dominant parent, so labels never become averages. Vertex `N` is recomputed only on primitives that were touched.
- **Local overlap clamp.** Every slide or inset is limited to `clamp_fraction` of the edge it travels along. The clamp is local and deterministic, with no global iteration, so cost stays O(selection).
- **Deterministic.** Only ordered maps and fixed fan order are used. Repeat cooks are bit-identical, including through the cached `SopDag`.

## Parameters implemented

Edge or point selection (group or all), distance, `distance_scale_attr`, shape `None` / `Chamfer` / `Round`, divisions, convexity (-1..1), `clamp_overlap` / `clamp_fraction`, `ignore_flat_angle_deg`, and output groups `bevel_corner` (prim), `bevel_edge` (prim) and `bevel_boundary` (edge).

## Acceptance tests (in `sop_modeling::tests`)

| Gate | Test |
|---|---|
| Rim chamfer volume = 1 − (4·d²/2 − 4·d³/3) within 1e-4 | `bevel_rim_chamfer_is_watertight_with_analytic_volume` |
| Zero boundary, non-manifold or flipped edges for chamfer/round × 1/2/4 rows | `bevel_all_edges_round_and_chamfer_divisions` |
| Top face keeps id, `top` group and material; labels equal the dominant parent's | same as row 1 |
| Corner bevel, pscale scaling, clamp keeps the result inside the bbox, flat edges skipped | `bevel_points_clamp_and_scale_attribute` |
| Shape `None` leaves an open fillet whose border is exactly `bevel_boundary` | `bevel_none_shape_leaves_tagged_open_fillet` |
| Fixture cube → bevel → extrude → subdivide, warm == cold and bit-identical | `fixture_…`, `sop_dag_chain_…` |

## Not yet done

- Edges touching open boundaries or non-manifold fans are skipped, not bevelled.
- Profile ramps or curves, and asymmetric per-side offsets.
- "Solid" sliding along ring edges (we use one slide point per edge).
- Corner patches with more than four sides are single n-gons, not a patch grid.
- UV seams are interpolated across strips (no seam-aware split yet).
