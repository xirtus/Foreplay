# Study card: RBD material fracture asset (T05)

**Houdini reference (inspiration only):** [RBD Material Fracture SOP](https://www.sidefx.com/docs/houdini/nodes/sop/rbdmaterialfracture.html). Public manual only; no SideFX text, code, HDA internals or Apprentice output used.

## What the Houdini tool does (our summary)
One node fractures geometry according to a material type. Concrete-style cuts scatter cut points through a noisy volume and cut recursively, with chipping and noisy interior edges. Glass builds radial cracks from impact points plus rings. Wood follows grain lines along the long axis, then cross-cuts and splinters. Other modes use custom cutters or thin metal sheets. It also writes proxy collision geometry and glue constraints between pieces.

## What we do differently for real time
- `FractureSet` (`crates/foreplay-polyamour/src/fracture_asset.rs`) wraps the existing `VoronoiFracture` SOP kernel. It does not add a second fracture kernel. Material presets only shape the Voronoi sites: clustered concrete, grain-elongated wood cells, radial/concentric glass around an impact point in the pane plane.
- **Stable piece ids** from hash(asset id, site position quantised to 0.1 mm). Reordering or recooking the sites keeps the ids.
- **Mass ledger**: volume, centre of mass and inertia from density by the divergence theorem; `mass_ledger()` compares the pieces against the intact source (tests require <1 % error for all presets).
- Interior faces carry the interior material id and planar interior UVs. Each piece gets a **convex proxy**: a bounded support-point set for a hull builder, with the AABB kept.
- **Detail levels**: `far_baked()` is one mesh that keeps piece ids per primitive. `near_pieces()` gives each piece in centre-of-mass local space with its rest translation. The two levels match exactly at rest, so a far-to-near switch causes no jump in ids or positions.
- Adjacency (shared interior faces + area) feeds the T03 constraint graph directly; the graph breaks live in play.
- SOP: `SopOp::RbdMaterialFracture { recipe }` cooks the far level inside the DAG.

## Acceptance tests (in-tree)
`presets_conserve_mass_and_build_adjacency`, `wood_cells_are_elongated_along_grain`, `piece_ids_are_stable_under_site_reorder_and_recook`, `collider_proxies_cover_the_intact_source`, `far_and_near_levels_agree_on_ids_and_positions`, `glue_breaks_only_above_authored_impulse` (holds at 2×μv, breaks at tick 0 at 0.5×μv), `rbd_material_fracture_sop_cooks_and_matches_asset`.

## Open gates
Noise/chipping interior detail, recursive (multi-level) fracture, real convex hull (rapier) on the proxy points, render LOD hookup in foreplay-render, metal sheets.
