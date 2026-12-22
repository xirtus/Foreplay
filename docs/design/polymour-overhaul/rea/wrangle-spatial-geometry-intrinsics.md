# REA study card: WrangleVM spatial and geometry-building intrinsics (register T14)

**References (public manual pages, read 2026-12-22):**
<https://www.sidefx.com/docs/houdini/vex/functions/index.html> ·
<https://www.sidefx.com/docs/houdini/vex/functions/pcfind.html> ·
<https://www.sidefx.com/docs/houdini/vex/functions/xyzdist.html> ·
<https://www.sidefx.com/docs/houdini/vex/functions/addpoint.html>
**Implementation:** `crates/foreplay-polyamour/src/wrangle_vm.rs` (parser, lowering, `SpatialOp`, `GeoOpKind`, `CompiledWrangle::execute_with`, `writer_set`) and `crates/foreplay-polyamour/src/wrangle_geo.rs` (`PointGrid`, `SurfaceIndex`, `DenseField`, `apply_geo_cmds`, `compact_geo`). The manifest is in `sop_manifest.rs` (`AttrWrangle` arm).
**Provenance:** clean-room. Only the public manual pages were read and are summarised below in our own words. We do **not** implement VEX compatibility: the names and semantics are our own. No SideFX text, code or Apprentice output are in the repo.

## What the Houdini functions do (our summary)

- *Point-cloud find:* given a geometry, an optional group, a position attribute, a query position, a radius and a maximum count, it returns an array of point numbers. The closest comes first and distance increases after that. Distances can be returned too. The page does not say how equal distances are ordered.
- *Distance to surface:* returns the distance to the closest point on the geometry. It can optionally return the primitive number (`-1` if none was found) and parametric UVs for later attribute lookups. A maximum distance can bound the search. The page warns the result may be inexact for some transformed primitive kinds.
- *Add point:* creates a point at a position, or copies an existing point, on the node's own geometry. It returns a number, or `-1` on failure. The page says the returned number may not be the final point number, though it can still be used to set attributes on the new point.

## What Polymour does differently

- **Order is specified, not left open.** Neighbour arrays are sorted by squared distance and then by point id. The test checks exact ties (duplicate points, lattice centres). The order is the same for every chunking, run and history.
- **Bounded arrays with a compile-time capacity.** `int[] ids = near_ids(p, r, cap)` with `cap ≤ 32` reserves `cap + 1` SSA lanes (length plus slots, `-1` padding). A constant index out of range is a compile error. A dynamic index outside the range reads `-1`. Loops bounded by `len(ids)` are *predicated*: each unrolled iteration is merged with `Select(cond, new, old)`, so the program stays one straight-line SSA tape with no data-dependent control flow.
- **Handles instead of maybe-final numbers.** `add_point` and `add_prim` return a per-element handle, the constant `-(2 + op)`. Ops later in the same program resolve it. Real ids are assigned in element order and then op order, so new geometry gets the same ids however the cook is chunked.
- **Declared writer sets.** `CompiledWrangle::writer_set()` lists element-wise stores, `set_point_attr`/`set_prim_attr` targets on other domains, foreign reads (`point_attr`) and the topology ops used. The `AttrWrangle` manifest uses it for `writes`, `topology` (Adds/Removes), `emits_topo_delta` and a global halo when a spatial query is present. Programs with geometry ops are never fused into GPU regions.
- **Every cook gets a report and a delta.** `execute_with` returns a `WrangleReport`: points and prims added or removed, attribute writes, write conflicts (last write wins, counted), skipped `-1` ids, and a `TopoDelta` (removed, remapped and created elements, plus survivors modified in place).
- **Typed errors and budgets, never panics.** Errors cover array capacity, loop unroll, new points or prims, vertices per prim, removals and attribute writes (`WrangleBudget`); ids past the element count; handles of the wrong kind; unknown fields; storing an array in an attribute; and string literals used outside name arguments.
- **The pure subset stays CPU/WGSL-identical.** Queries are CPU-only `SpatialOp` nodes that mark the program non-pure. The element-wise programs, and their WGSL, did not change.

## Language added (our names)

`int[] a = …`, `a[i]`, `len(a)` · `near_ids(p, radius, cap)` · `knn_ids(p, k)` · `surf_dist / surf_prim / surf_uv / surf_fan / surf_pos (p[, max_dist])` · `field_sample("name", p)`, `field_grad("name", p[, h])` (host `DenseField` or a VDB attachment of the same name) · `point_attr / point_attr3 ("name", id)` · `add_point(p)`, `add_prim(a, b, c, …)`, `add_line(a, b, …)`, `set_point_attr / set_prim_attr ("name", id, v)`, `remove_point(id)` (also removes prims that use it), `remove_prim(id)`.

## Acceptance tests

| Gate | Test |
|---|---|
| `near_ids` / `knn_ids` / predicated `len` loop / `point_attr` vs brute force on 4,097 points (five chunks), duplicate-point tie order, re-run bit-identical | `wrangle_vm::tests::t14_conformance_arrays_neighbours_and_predicated_loops` |
| Grid queries equal brute force with stable ties (radius 0, small, large; k = 1, 5, 17) | `wrangle_geo::tests::grid_queries_match_brute_force_with_stable_ties` |
| Closest surface: distance, +X face prim, position, uv range, `max_dist` cut-off; field sample and gradient on a linear field; unknown field is a typed error | `t14_surface_and_field_queries` |
| 2,500-point add/line/set/remove: counts, element-order ids, compaction removes dependent lines, `TopoDelta` removed/created/modified, deterministic | `t14_geometry_building_is_ordered_and_reported` |
| Type, arity, capacity, unroll, runtime budget, invalid id, skipped `-1`, wrong-kind handle; constant loops unroll fully; a one-branch `if` write stays in its branch (an older lowering bug, fixed here) | `t14_typed_errors_and_budgets` |
| Manifest: writes on other domains, Removes/Adds topology, `emits_topo_delta`, halo | `t14_manifest_declares_writer_sets_and_topology` |
| Trilinear field exact on linear functions | `wrangle_geo::tests::dense_field_trilinear_is_exact_on_linear_functions` |

## Not yet done

- `surf_uv` is the barycentric `(u, v)` of the fan triangle (with `surf_fan`), not a bilinear quad parameterisation. There is no `prim_attr_at(prim, uv)` sampler yet.
- Queries read the frozen input. There is no second-input geometry and no group filter.
- `DenseField` sampling is pure and could run in WGSL (a storage buffer), but it is emitted as CPU-only for now.
- The SOP DAG cook uses the default budget and no fields. Host-supplied fields need a DAG context slot.
