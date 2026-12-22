# REA study card: PolyExtrude (register T02)

**Reference (public manual, read 2026-12-22):** <https://www.sidefx.com/docs/houdini/nodes/sop/polyextrude.html>
**Implementation:** `crates/foreplay-polyamour/src/sop_modeling.rs` (`poly_extrude`, `SopOp::PolyExtrude`)
**Provenance:** clean-room. Public manual only, summarised in our own words.

## What the Houdini tool does (our summary)

It pushes faces (or edges) out along their normals. Touching elements can move together or one by one. It also has an inset of the front, twist about the extrusion spine and division rows. An optional transform adds move, rotate, scale and shear. A local frame can come from attributes, and ramps shape thickness and twist along the length. Front, back and side polygons can be switched on or off and are written to named groups, with boundary groups where front and back meet the sides.

## What Polymour does differently

- **Front faces keep their ids.** An extruded face is the same primitive, with the same id, groups and UVs, just moved. Only the side walls (and optional back copies) are new primitives. Downstream nodes and selections that refer to the face keep working.
- **One code path for individual and connected modes.** A region is a set of faces joined by union-find over shared edges. Individual mode makes every face its own region. Border half-edges of each region produce the walls, and inset is a per-border-point bisector offset.
- **Local frame.** With `point_normals = true`, each point follows its own averaged region normal. This puffs out closed regions without walls. Otherwise the region moves along its mean normal. Twist and scale act about the region centre and axis.
- **Watertight by construction**, with walls wound outward. Points that a region no longer uses are dropped and listed in the delta.
- **Attribute policy.** Walls copy the face's primitive attributes (material). Wall vertices blend from the face corners, and `uv0` gets per-wall unit coordinates stacked by division row.

## Parameters implemented

Prim group, `Individual` / `Connected` mode, distance, inset (`limit_inset`), `twist_deg`, `front_scale`, divisions, `point_normals`, `output_back`, and groups `extrude_front`, `extrude_side`, `extrude_back`.

## Acceptance tests

| Gate | Test |
|---|---|
| Cube top extruded 0.5 with 2 rows: volume 1.5, 8 walls, watertight, front keeps id 2, `top` and material | `extrude_top_face_volume_groups_and_ids` |
| Inset + twist + taper stays watertight and reaches the expected height | same |
| Connected vs individual wall counts; a whole closed region puffs out without walls | `extrude_individual_vs_connected_and_point_normals` |
| Stacks after a bevel and under subdivide; warm == cold | fixture tests |

## Not yet done

Edge (curve) extrusion, thickness and twist ramps, per-face attribute-driven frames, front transform shear, and edge boundary output groups.
