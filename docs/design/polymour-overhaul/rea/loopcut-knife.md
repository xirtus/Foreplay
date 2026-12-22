# REA study card: LoopCut and Knife (rest of register T11)

**References (public manuals, read 2026-12-22):**
<https://www.sidefx.com/docs/houdini/nodes/sop/knife.html>,
<https://www.sidefx.com/docs/houdini/nodes/sop/polycut.html>,
<https://www.sidefx.com/docs/houdini/nodes/sop/edgecusp.html>
**Implementation:** `crates/foreplay-polyamour/src/sop_cut.rs` (`SopOp::LoopCut`, `SopOp::Knife`)
**Provenance:** clean-room. Only the public manual pages were read and are summarised below in
our own words. No SideFX text, code or assets are in the repo.

## What the Houdini tools do (our summary)

- **Knife** (now deprecated there in favour of a clip node) splits polygons along a plane
  placed in the viewer or by origin and offset. It can keep everything, with the two sides put
  into named groups, or delete one side. A primitive group limits its scope.
- **PolyCut** breaks *curves* where an attribute crosses a value or changes by more than a
  threshold, either removing the offending points or edges or splitting there.
- **Edge Cusp** makes selected edges hard by giving them their own points, then recomputes
  normals. The two end points of a cusp path are left shared, so the effect fades out.
- Edge-loop insertion is a viewport tool in Houdini; no public node page covers it.

## What Polymour does differently (real-time angle)

- **Graph operators with a topology delta.** Both kernels go through the shared modelling
  builder (`sop_modeling::Build`/`emit_topo`). Surviving faces keep their primitive ids, new
  pieces are appended, and every cook returns a `TopoDelta` with created points and prims and
  their parents, so selections and chart ids survive a recook.
- **Loop cut is a ring walk on quads.** It crosses each quad to the parallel opposite edge in
  both directions from a seed edge, and stops at a boundary, a non-quad or when the ring
  closes. Each ring edge carries an orientation, so the fraction means the same side
  everywhere. `cuts` inserts evenly spaced loops. **Quads stay quads.** When the ring ends at
  an n-gon (e.g. a cylinder cap), the new points are inserted into that n-gon, so there are no
  T-junctions and closed meshes stay watertight.
- **Knife shares crossing points per edge.** A closed mesh cut with both sides kept stays
  watertight. Groups: `knife_above`, `knife_below` (prims) and `knife_cut` (the new edges on
  the plane). A snap distance stops sliver cuts.
- **Attribute policy for free.** New points and vertices blend their parents by
  `AttrInterpRule`: UVs and colour lerp, labels copy their dominant parent. Vertex `N` is
  recomputed only on touched faces.

## Acceptance tests (`sop_cut::tests`)

| Gate | Test |
|---|---|
| Cube loop cut (1 and 3 loops): all quads, watertight, volume 1, linear colour exact on new points, loop at the fraction, `loopcut_edges` count, delta parents, no prim removed | `loop_cut_cube_keeps_quads_attributes_and_volume` |
| Open grid: ring stops at the boundary, all quads, no degenerate or flipped faces; cylinder rim ring ends in cap n-gons and stays watertight; vertical seed gives a closed ring; bad edge errors; bit-identical | `loop_cut_open_grid_and_cylinder_ngon_ends` |
| Knife cube both sides: watertight, volume kept, 5/5 side groups, 4 cut edges, delta; keep-above leaves a 4-edge boundary above the plane; tilted plane watertight and bit-identical | `knife_splits_cube_watertight_and_keeps_one_side` |

## Not yet done

- Concave polygons that cross the plane more than twice are clipped per side, not split into
  separate pieces.
- Edge-loop slide or "even" (constant-distance) mode; cuts are at edge fractions.
- Attribute-crossing curve cuts (PolyCut) and edge cusp are not implemented yet.
