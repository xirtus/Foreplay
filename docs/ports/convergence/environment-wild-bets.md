# Environment megawave wild bets

These experiments are proposals. Each should run on the [megawave fixtures](environment-megawave.md) against the simplest existing Foreplay path that can produce a comparable result. Each research group contributed at least twelve different approaches.

## Terrain, surfaces and authoring

| Experiment | Go/no-go |
| --- | --- |
| 1. Fit a watershed to sketched ridges, streams and outlets with the smallest feasible elevation change. | All requested outlets connect on three held-out terrains and protected support stays exact. |
| 2. Weather rock bases, verges, curbs and soil with one metric contact field. | Rain changes both sides of each contact and fixed close-ups show continuous transitions. Wheel support remains within the fixture tolerance. |
| 3. Compare limestone, sandstone and basalt interpretations of the same site. | Blinded reviewers distinguish all three on held-out seeds and the approved landmarks and outlets survive. |
| 4. Route distinguishable sediment from source deposits to downstream fans. | The storm ledger closes within 1% and sediment reaches the expected receivers in order. |
| 5. Carve local volumetric culverts, undercuts and sinkholes below a regular heightfield. | Water passes beneath the road, heightfield-to-mesh contact has no seam, and the result reloads deterministically. |
| 6. Shape sand with seasonal wind roses and local obstacle wakes. | Held-out windward and lee profiles improve over fixed-wind cooking, with sediment mass accounted for. |
| 7. Place windthrow, burrow and grazing marks from spatially anchored events. | Their shapes are distinguishable in geometry alone. Reverting one event leaves the rest of the terrain bit-identical. |
| 8. Simulate road settlement from staged cut, fill, deck and repair records. | Aged inlets still drain and a vehicle replay preserves steering and body clearance. |
| 9. Resolve a brush’s geometry and shading output from survey uncertainty and mesh spacing. | Surveyed support stays within its tolerance and near-ground detail survives regional-to-local patch handoff. |
| 10. Solve access, pads, retaining transitions and drainage as one grading operation. | Valid sites satisfy every hard bound. An infeasible site identifies its blocking constraints and leaves the previous revision intact. |
| 11. Give Foreplay, Three.js, Unreal, Blender and Houdini matching terrain, cameras and contact probes. | Matched exports stay within declared height, normal and support error, and emit comparable receipts. |
| 12. Trace any visible ridge, rut or wet patch back to its shaping rules and contributing inputs. | Reviewers locate and repair an injected drainage defect faster than with the node graph alone. |
| 13. Scrub a site’s geological history through deposit, uplift and erosion stages. | Checkpoints recook deterministically and expose the expected layer at each event boundary. |
| 14. Inspect grade and clearance by walking or driving the edited terrain. | An automated route flags every injected fitness fault and returns its originating feature. |
| 15. Use repeatable storms as an editing probe. | A terrain correction clears a reproduced flood complaint on replay with the same rain input. |
| 16. Fit a proposed landform to calibrated reference views under survey and drainage constraints. | Held-out silhouettes improve without increasing survey, grade or protection error. |

## Vegetation, ecology and mesh detail

| Experiment | Go/no-go |
| --- | --- |
| 1. Derive plant guilds from moisture, drainage, aspect and insolation. | Held-out cover transects improve over uniform scatter and protected corridors stay clear. |
| 2. Make one windthrow event create an uprooted trunk, pit, spoil and pioneer plants. | Material volumes reconcile and the event preserves protected support and outlets. |
| 3. Feed canopy shelter, throughfall and seasonal exposure into surface drying. | Open ground and understory dry at distinct rates with the same storm and conserved water. |
| 4. Choose flora meshes, splats and aggregates by measured image error. | p95 frame time and peak residency fall at matched silhouette, depth and lighting quality. |
| 5. Bake a wind-phased, relightable impostor from a hero tree. | Near/far silhouettes, shadows and motion remain coherent, with lower asset bytes than the all-mesh baseline. |
| 6. Use temporary rigid bodies only for difficult rock and debris placement. | Contact gaps and overlaps match an all-physics baseline with a faster cook. |
| 7. Derive a plant-density gradient from real tire paths, shoulders, ditches and maintenance zones. | No instances enter the support zone and density matches authored transects through the verge. |
| 8. Shape Arbor genomes to wind exposure, browsing and local competition. | Crown and trunk forms remain distinct by site, rooted, and reproducible from the same seed. |
| 9. Build habitat graphs linking shelter, food, perches, water and migration. | Cohorts reach intended resources and replay visits correctly through streaming changes. |
| 10. Reproject only the ecology affected by an accepted terrain revision. | Affected objects seat on new geometry, neighboring IDs stay stable, and undo restores the placement digest. |
| 11. Grow anchored ivy and hanging vines over actual cliff surfaces. | Root points survive remeshing and generated curves convert to editable geometry without excessive intersection. |
| 12. Let repaired streets, exposed joints, drainage and maintenance dictate urban plant succession. | Surveys distinguish intact pavement, cracks and wet verges while curb and drive clearances hold. |

## Water, sky and runtime integration

| Experiment | Go/no-go |
| --- | --- |
| 1. Drive bed, water, bank assets and placement exclusions from a single river spline. | All four follow a saved edit and the approved outlet survives. |
| 2. Stream nested Neptune catchments with conservative volume transfer. | A test flood crosses a coarse/fine boundary with less than 1% volume residual. |
| 3. Embed a camera-local interactive water patch in the spectral ocean. | A moving boat crosses the boundary with under 2 cm height difference and continuous wake phase. |
| 4. Turn wheel, hoof or rock impacts into visible sediment plumes. | Plumes advect and settle while injected, suspended and deposited mass reconcile. |
| 5. Keep a wetness history on receding shorelines. | The same replay shows plausible water, mud and dry transitions in appearance and grip. |
| 6. Anchor caustics to the world-space water surface shared by physics and rendering. | The same refracted light strike stays stable under a camera cut and solver handoff. |
| 7. Apply one cloud-shadow signal to terrain, trees and water. | Shadow transit agrees across all receivers at a measured GPU cost. |
| 8. Use the metric waterline for a partially submerged camera and breathing transition. | Transitions happen once per physical crossing and remain stable in rough water. |
| 9. Checkpoint local GPU FLIP with incremental preview bakes. | Resumed and uninterrupted probes agree within tolerance and only invalidated intervals recook. |
| 10. Route a single rain event from roofs and road gutters to the river. | The tagged water reaches the designated drain, the ledger closes within 1%, and bridge support stays fixed. |
| 11. Let mountain weather history shape flank-specific erosion, wetness and wind-driven deposits. | Reversing wind in a fixed valley flips the rain-shadow and sand-deposit response where expected. |
| 12. Travel continuously from ground level to orbital scale within one environmental model. | The apparent solar and lunar positions stay coherent and re-centered terrain and ocean remain seam-free. |
| 13. Generate water audio from measured local impacts and hydraulic jumps. | Sound aligns with events through LOD changes and stays within the voice budget. |
| 14. Let wheel ruts in wet sand affect support and refill during swash. | A drive replay matches visible and supported ruts and measures decreasing depth after a repeatable wave pulse. |

## Experiments to run first

1. **Rain as an authoring probe.** The existing Fernbank coastal route, Causeway outlets and rain ledger provide a repeatable baseline. Add a one-click test storm and visualize the receiving cells after a bounded sculpt. This gives all later terrain and water experiments a common measuring instrument.
2. **Traceable contact weathering.** Let a selected rock, verge or wet patch reveal its terrain revision, support triangle and moisture source. Use the same close-up to evaluate visual integration and contact correctness.
3. **Localized ecology recook.** Rebuild only placements affected by these exact terrain edits and preserve stable tree/rock IDs elsewhere. Measure cook work, re-seating and undo before adding whole-biome simulation.

Keep the orbital transition, inverse landform fit and geological history as high-risk prototypes with independent fixtures and publication gates.
