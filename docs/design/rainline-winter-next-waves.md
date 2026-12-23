# Rainline winter research and implementation plan

The current winter fixture connects a procedural snowpack, closed fracture geometry, crown and rock snow, and tracked contacts to Rainline's running scene. Use its fixed cameras, 120 Hz inputs, initial mass, per-contact receipts, and cold reopen as the common acceptance fixture. The external match uses exported triangle geometry so it can isolate renderer differences. Independent solver comparisons require independently built Houdini or Unreal recipes with the same source snow, vehicle load, and motion.

## Remaining gaps

- Crown and rock accumulation is local. Branch flex is driven by the Flora rig and shedding can follow its motion. Snow weight, lower canopy accumulation, temperature-dependent bonds, and persistent source geometry identities all need separate tests.
- The vehicle and walking runs exercise one authored deep drift. Plausible behavior at 1 m requires comparisons across density, crust, clearance, and approach speed. A good result can be a controlled stall with wheel spin and persistent trenches.
- A welded voxel snowman demonstrates topology and materials. Rolling snow into a ball, supplying mass from the existing pack, welding user-built pieces, and melting them all need gameplay work.
- Whitewater, reflections, cold road support, and interactive edits need combined stress tests with larger snow fields and multiple contacts. Track road profile, liquid/snow mass, and simulation time separately.
- Keep near-ground photos and measured cross sections alongside DCC imagery. A high-budget offline render is a useful visual reference. Instrumented field data is the better test of loads, depth, and timing.

## Twelve experiments

| # | Experiment | Acceptance gate |
| --- | --- | --- |
| 1 | **Wind deposition through the full crown.** Cast deterministic snowfall samples against branch geometry, transport penetrated snow to the next branch, and redistribute steep caps downhill. | Upper, middle, and lower loaded area agrees with held-out annotated crown views within 15%, with mass closed across the canyon patch. |
| 2 | **Measure-before-shed branch mechanics.** Apply snow load to the Flora bend rig, accumulate bond fatigue with temperature and vibration, and repay the pad to the terrain on landing. | Match the observed resting deflection and shed threshold on three loaded branches. Reproduce detachment within two fixed ticks after cold reopen. |
| 3 | **Layered fracture with wind crust.** Carry cohesive links and compaction on sparse columns, promoting the active impact zone to a 3D signed density field as needed. | Match first crack position, flake aspect ratio, travel, and repose angle against an independent MPM fixture. Case budget below 2 ms p95 for meshing near contacts. |
| 4 | **Conservative tire plowing and stalls.** Sample load over multiple tread points, maintain a ledger across cut, packed, displaced, and airborne snow, model belly clearance, and feed the result back into pneumatic contact. | Match measured low-range speed/slip and stall onset over a depth/density sweep. Less than 2% material error through 100 passes in the edited lane. |
| 5 | **Shared footprints with articulated step-through.** Solve boot entry, toe-off, shin clearance, and pull-out from the same columns as tire ruts. Let the gait use an existing truck groove. | Boots penetrate the packed support by less than 15 mm. Toe-off powder reaches peak within 100 ms of phase. A second walker inherits the actual first walker’s depth change. |
| 6 | **Snowman built by play.** Roll and pack snow pulled from nearby columns, join three deformable volumes with persistent seams, and carry rock/twig attachments on stable keys. | Mass debt plus figure mass closes within 2%; a reopen preserves attachment positions and contour within one surface cell. |
| 7 | **Contact cloud with separate grain and volume regimes.** Convert ejected grains to an optically thin near-ground cloud after the LOD threshold and preserve grounded clumps independently. | Compare near/far cameras to high-speed snowy contact imagery. Stay under 1 ms GPU p95 for the powder budget and avoid a visible LOD transition on a continuous dolly. |
| 8 | **Grain optics measured under changing sun.** Fit transmission, forward scattering, roughness, and meltwater darkening to raw exposures of powder, crust and slush. | Predict held-out luminance profiles and highlight width at three angles without per-shot tuning, including side-by-side natural and studio-lit snow. |
| 9 | **Snow, ice and runoff as one seasonal ledger.** Track per-layer liquid retention, refreezing, dirty slush, drainage, and salt on protected road shoulders. | Released water on the outlet and retained liquid plus ice agree within 1%. Road support remains exact through thaw, freeze, and reopen. |
| 10 | **Snow editing inside Polymour.** Provide weather shadows, depth and crust brushes, warm-rock masks, and editable drift anchors with persistent IDs and a mass delta overlay. | Rebuild only affected tiles after a local edit. One coherent active revision feeds surface, plants, actors, and collision on reopen. |
| 11 | **Incremental sparse meshing.** Use a bounded brick work queue, shoreline/road exclusion, weld-aware seams, and optional compute extraction keyed by tile generation. | Sustain a measured 120 Hz input simulation and 60 fps render target on the declared machine in a two-actor benchmark. Capture p50/p95 time, GPU bytes, and remesh events. |
| 12 | **Independent winter comparison suite.** Publish fixture cameras, raw exposures, terrain cross-sections, fixed contact input and a per-case measurement script. Recreate the physical case in SideFX MPM and Unreal as separate scene implementations. | Blindly compare held-out images and motion with exact run metadata. Save initial-condition deltas, source applicability, and scores for contact, silhouette, shading, and performance. |

Run the next pass in three parallel lanes. Use 1–3 and 8 for geometry and materials, 4–7 and 9 for grounded actor contact, and 10–12 for authoring, budgets, and independent validation. Begin by agreeing on the benchmark and source data. Evaluate the broadest changes against the existing road and cold-reopen gates before replacing the bounded local implementations.

## References

- [SideFX Labs Snow Buildup 2.0](https://www.sidefx.com/docs/houdini/nodes/sop/labs--snow_buildup-2.0.html)
- [SideFX MPM snowplow](https://www.sidefx.com/tutorials/mpm-snowplow/)
- [SideFX spinning-tire MPM example](https://www.sidefx.com/docs/houdini/mpm/mpmconfigtire.html)
- [David Fearing, Computer Modelling of Fallen Snow](https://www.cs.ubc.ca/labs/imager/th/2000/Fearing2000/)
- [Liston and Elder, SnowModel](https://doi.org/10.1175/JHM548.1)
