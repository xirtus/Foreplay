# Study card: Vellum-style constraint authoring (T08)

**Houdini reference (inspiration only):** [Vellum Constraints SOP](https://www.sidefx.com/docs/houdini/nodes/sop/vellumconstraints.html), [Vellum overview](https://www.sidefx.com/docs/houdini/vellum/index.html). Public manuals only; no SideFX text, code or Apprentice output used.

## What the Houdini tool does (our summary)
A position-based solver family (cloth, hair, grains, softbodies) driven by constraint geometry. A constraints node adds typed constraints: edge distance, bending across triangles, cloth and hair presets, pins to targets, attachment to other geometry, stitches/welds, pressure, tetrahedral types and shape matching. Stiffness is set in decades, damping ratio reduces jitter, optional plasticity changes rest shape, and constraints can break on stretch or bend thresholds.

## What we do differently for real time
- `VellumAuthoring` (`crates/foreplay-polyamour/src/vellum_authoring.rs`) is a **units-bearing** document: stiffness in N/m is converted to XPBD compliance (m/N); density is areal (kg/m²) for cloth and linear (kg/m) for hair. It provides material presets: cotton, denim, silk, leather, rubber, human hair and steel wire.
- Constraint kinds: stretch/shear, point-triple bend (vector form, first-order stiffness for flat rest shapes), hair twist proxy, pressure (closed volume), hard/soft pins, attachments to rigid `PieceId`s (from the T03/T05 graph), and breakable welds with tick-stamped events. Every constraint has a stable id.
- **Compiled, not reinvented.** `compile()` emits flat rows. `DistanceRow` mirrors `vellum_gpu::ClothDistanceConstraint`, hard pins set inverse mass to 0 (as with `VELLUM_FLAG_PINNED`), and `BendRow::as_distance_pair()` feeds the existing skip-edge bending row. `to_garment_panel()` drives the existing `foreplay_persona::garment_cloth::GarmentDrapeSolver`.
- `XpbdReference` is a deterministic CPU oracle for tests (fixed substeps and fixed order).

## Acceptance tests (in-tree)
`pinned_cloth_strip_stays_pinned_and_stable` (pins exact, strain < 5 %, no energy growth), `bend_stiffness_controls_droop`, `hair_strand_keeps_length_and_root`, `weld_breaks_deterministically_above_threshold`, `pressure_restores_volume`, `compiled_rows_and_garment_adapter_drive_existing_solver` (runs the persona XPBD solver).

## Open gates
Direct `VellumCpuSim`/GPU upload adapter (needs a foreplay-render dependency edge), seams between panels, grains, collisions, wind response, restart/checkpoint parity, seam opening ≤ 1 mm p95.
