# T06 · UV Flatten: seam graph and persistent charts

**Code:** `crates/foreplay-polyamour/src/uv_seams.rs` (solver: pinned `foil-core`, unchanged) · **Register row:** T06 · **REA depth:** L2 planned; this slice uses public docs only

## What the Houdini tool does (our summary)

UV Flatten unwraps along seams that the user supplies. It does not create seams itself;
they come from an auto-seam step or an interactive cut tool. Pins hold single vertices at
fixed UV positions, and two pins in one island let the user rotate it. There are two
flattening methods, a fast spectral conformal one and a slower angle-based one with less
area distortion. Existing islands can be kept by seams, by layout or by boundary shape.
Distortion and overlap are shown as a viewport overlay, and interactive edits are applied
after packing until the user asks for a repack.
Source: [UV Flatten](https://www.sidefx.com/docs/houdini/nodes/sop/uvflatten.html) (read 2026-12-22).

## What we do differently for real time

- **Seams and pins live on stable ids.** A seam is an unordered pair of stable point ids
  (`StableEdgeId`), not an edge index, so it survives re-indexing. A seam whose edge no
  longer exists is reported in `stale_seams` and is not an error.
- **Chart ids persist.** Charts are connected faces across non-seam manifold edges. A
  recook matches each chart to the previous set by face overlap. A split keeps the id on
  the larger part, and `Split`, `Merged`, `Created` and `Removed` events are emitted, so
  material routing and bakes can follow charts.
- **Only touched charts are re-solved.** Each chart has a content digest covering its
  faces, point ids, position bits, internal seams, pins and solver options. If the digest
  is unchanged, the previous chart-space UVs are reused bit-for-bit. An edit outside a
  chart cannot move that chart (tested).
- **Chart space is metres.** foil's output for each chart is rescaled so its UV area
  equals its world area. Texel density is then decided only at layout (see T15).
- **Pins are rigid and keep density.** One pin translates the chart. Two or more pins use
  a least-squares rotation plus translation, with no scaling, and `pin_residual_m`
  reports any error.
- **Distortion per chart, as data:** angle distortion (ratio of the map's two singular
  values) at p50, p95 and max; area distortion against the chart mean; flipped faces;
  signed-area consistency; world and UV area.
- **foil cuts are visible.** foil solves each chart as a single locked face group. If foil
  still splits a chart, `solver_islands > 1` reports it.

## Acceptance tests (in-tree)

| gate (register) | test |
|---|---|
| two-chart cut, signed area consistent, near-conformal on flat input | `uv_seams_split_grid_into_two_persistent_charts` |
| chart ids survive; edit outside a chart keeps it bit-identical; local re-solve | `uv_seams_edit_outside_chart_keeps_id_and_bits` |
| split/merge reported; stale seams tolerated | `uv_seams_split_and_merge_report_events` |
| pinned chart stays put; ambiguous / unknown pins are typed errors | `uv_seams_pins_hold_and_disambiguate` |
| angle/area distortion p95 inside threshold on a developable surface; serde round trip | `uv_seams_reports_curved_distortion_and_roundtrips` |

## Open

- Pins hold the whole chart rigidly. Per-vertex pin constraints inside the solve would
  need foil to accept pins in its parameterisation, which it does not.
- Overlap inside a single chart is not checked separately. Charts that cross each other
  are prevented by layout, and foil's Diagnose can still be run on the final atlas.
- Wire the chart set into `GeoDetail` (vertex `uv0` and a primitive `uv_chart` attribute)
  and the editor UV tool, including a distortion overlay.
