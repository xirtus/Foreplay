# REA study card: topology bridge / fill (register T11)

**References (public manuals, read 2026-12-22):**
<https://www.sidefx.com/docs/houdini/nodes/sop/polybridge.html>, <https://www.sidefx.com/docs/houdini/nodes/sop/polyfill.html>
**Implementation:** `sop_modeling.rs`: `poly_bridge` / `SopOp::PolyBridge`, `poly_fill` / `SopOp::PolyFill`
**Provenance:** clean-room. Public manuals only, summarised in our own words.

## What the Houdini tools do (our summary)

- **Bridge.** Builds a band of polygons between two loops or two face sets. It can follow a guide curve. Loop points are paired with a shift or explicit pairs, and uneven counts are made up with triangles. Division rows can be spaced by curvature. Twist and thickness can be set by ramps. Output groups and optional deletion of the source faces are available.
- **Fill.** Patches holes as one polygon, triangles, a triangle or quad fan, greedy quads or a regular quad grid, with optional smoothing. Patch and edge-loop output groups are written.

## What Polymour does differently

- **Bridge pairs loops by best fit.** It searches every cyclic shift for the least squared distance, then adds a user `pair_shift`. Unequal loop sizes return a clear `SopError::Modeling` diagnostic (the register's gate) instead of silently making triangles.
- **Fill writes ids and tags.** Caps are appended primitives in group `fill_cap`. Caps with more than four sides are also tagged `fill_ngon`, so a later triangulate or quad-fill can target them. Cap winding is the opposite of the border, so the result is consistently oriented.
- Both reuse the shared builder: corner attributes come from the faces that own the border, ring points are blended, and output is deterministic.

## Acceptance tests

| Gate | Test |
|---|---|
| Ngon and fan fill close an open tube (watertight, positive volume, 2 n-gon caps tagged) | `fill_and_bridge_close_open_tubes` |
| Bridging the two rims with 3 rows: no border, consistent winding, 24 band quads | same |
| Mismatched loop sizes fail with a diagnostic | same, plus `sop_dag_chain_…` (error surfaces through the DAG) |

## Not yet done

LoopCut and Knife as SOPs (the direct-call `ops::loop_cut` / `knife_bisect` still exist), unequal-count bridging, curve-guided bridges, quad-grid fill and patch smoothing.
