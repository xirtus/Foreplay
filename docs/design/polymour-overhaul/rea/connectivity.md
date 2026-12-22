# Connectivity classes and UV islands (T18)

**Status:** `SopOp::Connectivity { class_attr, by: Points|Prims, use_uv_islands }`, implemented in
`crates/foreplay-polyamour/src/sop_topology_ops.rs` (2026-12-22, branch `polymour/contract`).
**Houdini reference (inspiration only):**
[Connectivity SOP](https://www.sidefx.com/docs/houdini/nodes/sop/connectivity.html).

## What the reference does (own words)
It writes an attribute on points or primitives that gives every connected piece its own
number, from 0 to the number of pieces minus 1. The attribute can be an integer or a prefixed
string, and include groups can restrict it. In primitive mode it can also treat primitives as
connected only where they share a texture coordinate, which splits pieces into UV islands.

## What we do differently / better for real time
- **Deterministic ids by contract.** Class ids are numbered by each piece's lowest element
  index. The union-find always keeps the smaller root, so the ids depend on neither adjacency
  order nor worker order. Downstream per-piece caches can therefore key on the class.
- **One linear pass.** We use union-find over shared points (or shared point plus `uv0`
  quantised to 1e-5) and never build a vertex-duplicated mesh.
- **A piece count is written as a detail attribute** (`<class_attr>_count`), so consumers can
  size buffers without scanning.
- **The manifest declares `Halo::Component`**, which marks this operator as the natural key
  for piece-local recook.

## Acceptance tests
- `connectivity_classes_are_deterministic_and_follow_topology`: three merged cubes give prim
  classes 0, 1 and 2 in input order, with point classes to match. Two cooks are identical, and
  element counts do not change (no duplication).
- `connectivity_splits_on_cut_edge_and_uv_seam`: two quads that share an edge form one piece.
  Cutting the shared edge gives two pieces. With `use_uv_islands`, a UV seam on the shared edge
  splits them into two islands. Unused points become their own classes, numbered after the
  mesh.

## Not done yet
There are no include groups and no string class output yet. A `Selection` that references a
class lives in `selectors.rs` and is a follow-up.
