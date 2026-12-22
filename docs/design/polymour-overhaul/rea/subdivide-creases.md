# REA study card: Subdivide with creases (register T17)

**Reference (public manual, read 2026-12-22):** <https://www.sidefx.com/docs/houdini/nodes/sop/subdivide.html>
**Implementation:** `sop_modeling.rs` (`subdivide`, `SopOp::Subdivide`)
**Provenance:** clean-room. Uses the published Catmull-Clark rules and the well-known semi-sharp crease idea. Nothing is taken from OpenSubdiv code or the SideFX manual text.

## What the Houdini tool does (our summary)

It refines polygons (Catmull-Clark by default, with OpenSubdiv Catmull-Clark, Loop and bilinear variants) for a number of passes. Crease weights pull edges toward the cage: 0 is smooth, and larger values stay sharp for more levels. Weights come from an override, vertex or primitive attributes, or a second input, and shared edges take the maximum. Boundary and face-varying interpolation options control how borders and UVs behave. A hole group removes faces.

## What Polymour does differently

- **Stable ids.** Source points keep their indices, moved to their new positions. Edge points, then face points, are appended. The first child of every polygon keeps the polygon's id, and the delta composes parents across levels.
- **Positions are blends.** Every new point is an explicit weighted blend of source points. Position and every point attribute (colour, labels via dominant parent) go through the same weights, so attributes can't drift from geometry.
- **Semi-sharp creases.** Crease input is an edge group with weight, or a vertex F32 attribute (`creaseweight`, the weight of the edge leaving each corner, with shared edges taking the max). Children get weight − 1, written back to the attribute, so multi-level sharpness is exact. Fractional weights blend the smooth and sharp rules. Vertices with two creases use the crease rule, and three or more become corners.
- **Boundaries.** `EdgeOnly` treats borders as infinitely sharp creases. `EdgeAndCorner` also pins two-edge border points. Face-varying data (UVs) is interpolated linearly per face, so seams never smear.

## Acceptance tests

| Gate | Test |
|---|---|
| Cube corner after one level = 5/18 (known Catmull-Clark value), watertight, 24 faces | `subdivide_cube_matches_catmull_clark_and_creases_sharpen` |
| Crease weight 0 < 0.5 < 1 < 2 gives strictly sharper corners | same |
| Infinite creases keep the cube volume exactly; open grid stays inside its bounds with corners pinned | same |
| Volume converges (differences shrink, level 3 vs 4 < 2 %) | same |
| Fixture chain and DAG cook bit-identical | fixture tests |

## Not yet done

Loop subdivision for triangles, limit-surface evaluation and display, hole groups, smooth face-varying (UV) interpolation, and adaptive or GPU evaluation.
