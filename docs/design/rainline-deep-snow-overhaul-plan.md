# Rainline deep snow, shedding, and voxel snow plan

Build one playable route through the Rainline timber terrace, from shallow powder to a measured one-meter drift. Walking, the RainGame 601, branches, rocks, and packed sculptures all move the same snow. The route and its fixed replays become the common benchmark for native Foreplay, Houdini, and Unreal.

## Starting point

Rainline already has a seasonal mass and density field, 12.5 mm contact tiles, snow tire ruts, journaled tire clumps, local tread shadows, and a breakable voxel ledge. The prior live 601 replay logged 264 stamps and 1.486 kg of clumps with zero measured transfer residual. A separate slab fixture settled 20.328 kg into three connected fragments. Existing tests cover those paths. The current tire fixture spans roughly 4.3–10.2 cm. A static audit found that the 601 can discard support samples above its wheel hubs, and walking retains 40% of sprint speed even at maximum penetration. Those are the first meter-depth problems to solve. [Tire and shadow evidence](rainline-cinematic-snow-and-dirt.md#native-601-proof) · [Slab and optics evidence](snow-realism-research.md#native-results-and-remaining-comparisons) · [Existing Rainline replays](../../crates/foreplay-player/src/bin/rainline/README.md)

## What it should feel and look like

| Moment | Expected result |
| --- | --- |
| Walk into deep snow | Shallow powder takes a crisp print and lifts a little dust. At knee depth the stride shortens, the boot lifts higher, and the shin shoves loose snow forward and out. At a meter the player wades and leaves a connected trench where the legs passed. A packed return path is easier. Thin crust can briefly hold the boot, then break into irregular plates. |
| Drive the 601 into deep snow | Loose snow rolls up ahead of the tires and underbody, packs into ruts, and builds uneven berms. Wet snow throws heavier clods. The stock 601 can bog, stall, or recover in its packed tracks. A plow-equipped or higher-clearance crossing is a separate measured configuration. |
| Watch a loaded cap | Snow follows the shape of a rock lip or branch fork. Exposed faces stay legible and gaps remain open. A branch can bend under its load, shed a coherent piece, and spring back while the fallen snow fractures and settles. |
| Make a snowman | Gather nearby snow, build from the bottom up, and shape it with pack and carve brushes. A cut through the neck can detach the head. The saved sculpture holds its shape across reload and changes during thaw. |

## Build waves

### Wave 0 · Common fixture and ownership

Integration authors the route on the existing timber terrace, tags protected road and river boundaries, and pins the seed, station IDs, cameras and input tapes. Start at 0.10 m, step through 0.45 m, and survey 0.95–1.05 m at the meter station. Use dry powder, thin crust over powder, and warm dense snow. Keep the existing shallow replay and summer route as regressions.

Give every kilogram one owner at any instant. Seasonal terrain columns hold the regional inventory. Fine contact tiles resolve shape and packing. A local volume or cap receives a committed debit from its source. Airborne packets and sculptures carry their own mass. Neptune owns accepted liquid. If a receiver refuses material, keep it with the sender or use a bounded coarse deposit. Derive render caches from committed state. Require ≤0.5% closed-event mass residual, with rain, evaporation and exported melt counted when enabled. Exercise older slots, max-size saves, rejected transfers, offscreen events, mid-flight quit and reload, and season changes.

### Wave 1 · Deep walking and the 601

The movement agent owns the normal walk and vehicle paths. Separate underlying support, powder surface, and load-supported penetration. Use leg sweeps and planted-foot loads for trench formation. Drive stride length, foot clearance, effort and camera height from the solved gait. Constrain sprinting and sliding where the player is wading. Put fine tread only on surfaces the boot actually reaches.

The 601 should use the underlying firm bed and pressure-bearing layers for suspension. Add compaction work, tire shear, and bumper/underbody resistance. Separate front and rear paths so the rear tires can benefit from the actual front ruts. Use the existing extended tire telemetry and granular stamp path. Meter-deep snow presents far more material than a small packet pool can carry. At an illustrative 1.55 m effective swept width, 1 m depth, 1 m/s, and 110 kg/m³, the upper-bound sweep encounters 170.5 kg/s. Route bulk mass to nearby terrain and berms, and use packets for visible fragments. A blocked receiver can contribute to bogging.

Run the real controls at 120 Hz for walking, rolling, braking, driven stationary spin, dense-snow bog, reverse recovery, and a second pass. Measure foot clearance and immersion, speed, wheel loads and slip, hull clearance, displaced and packed mass, and resistance work. Require grade-appropriate slowing and no sudden loss of support or vertical pop at a drift boundary. Under matched forcing, compare contact impulse and work at 60/120/240 Hz, targeting ≤5% variation and ≤2 mm residual tread variation on the shallow reference. [CRREL wheel and track mobility](https://erdc-library.erdc.dren.mil/bitstream/11681/9109/1/CRREL-90-9.pdf)

### Wave 2 · Breakup and shedding in live play

The debris agent extends the existing saved 128-packet tire pool and reuses ledge connectivity for larger coherent pieces. Boot, tire, cap, and ledge events share stable source IDs, source pose, mass, cohesion and impact history. Add real impact-triggered splitting with a bounded admission policy. Keep a coarser intact piece when the pool fills. Return settled mass through the terrain or Neptune handoff. The current tire pool can recycle material under capacity pressure. Add eventual receiver-accepted retirement and test partial acceptance.

Use branch strain, thaw and impact as localized release triggers. Verify a below-threshold control, a cap-to-air-to-ground event, a full-pool event, failed deposit, and save/reload mid-flight. The physics digest must match from different cameras and with dust rendering disabled. [Elastoplastic snow reference](https://www.disneyanimation.com/publications/a-material-point-method-for-snow-simulation/) · [SideFX MPM snowplow workflow](https://www.sidefx.com/tutorials/mpm-snowplow/)

### Wave 3 · Actual rock and branch caps

The cap agent cooks directional exposure, slope, curvature and connected snow regions from the existing RockForge and Flora receiver meshes. Build closed rock shells with tapered skirts and textured stone contact edges. Anchor branches to existing Flora branch IDs and wind bindings. Use thicker caps at forks and short tapered crests on thin branches. Replace the legacy snow lift and white mask only on cap-owned regions. Update dirty geometry and visible thickness when a cap sheds.

Capture fixed front, grazing and underside views of a rock shoulder and a branch fork, including a warm control. Use a deliberate 3 cm gap, a vertical face, a flat plate and an overhang as controls. Require the gap to remain open, the fixture wall to carry no detached shell, and ≤3 mm cap-to-branch alignment error through a slow wind cycle. Compare caps disabled, the previous shader treatment, and the new geometry in the same camera. [SideFX Snow Buildup 2.0](https://www.sidefx.com/docs/houdini/nodes/sop/labs--snow_buildup-2.0.html)

### Wave 4 · Voxel snowmen

The volumetric agent reuses the snow ledge’s surface-nets mesher and connectivity path. Start with a sparse grounded sculpture volume at about 7.5–8 cm pitch. Provide gather, pack and carve actions that transfer actual snow. Preserve fractional mass that does not fill a voxel. Use the same committed field to cook draw and collision geometry and find unsupported pieces. Protect road and waterfall routes from unwanted placement.

A read-only sizing probe gave 420 connected 75 mm cells at an illustrative 320 kg/m³, or 56.7 kg. A bounded 18 × 24 × 18 occupancy bitmap used 972 bytes before anchor, fractional mass and material metadata. That is a storage control rather than a fixed sculpture size. Replay gather, stack, carve, detach, reload and thaw through normal player controls. Verify zero debit on refused placement, exact mass accounting, matching collision after reload, and an identified meltwater receiver. Add Foreplay scene-command authoring after the state schema passes those tests.

### Wave 5 · Performance, Houdini, Unreal, and the review

The comparison agent publishes common terrain and cap receiver meshes, fixed cameras and lighting, materials, input replays and measurements. Record axis and unit conversions, content hashes, filtering, time step, output resolution and engine build. Separate comparisons by what they establish.

- **Rendering control.** Load the same solved geometry and camera in Foreplay, Houdini and Unreal. Record beauty, depth, normals and silhouette with matched exposure. Report each renderer’s settings and cost.
- **Behavior control.** Run a small Houdini Chunky Snow MPM wedge and Labs cap cook. For Unreal use a named, reproducible snow contact implementation. Report force, sink, moved mass, fracture timing, landing envelope and settling. A geometry-cache playback supplies rendering evidence. Record solver and bake costs separately from warm real-time frame times. [SideFX batch workflow](https://www.sidefx.com/docs/houdini/render/batch.html) · [Unreal Movie Render Queue](https://dev.epicgames.com/documentation/en-us/unreal-engine/using-command-line-rendering-with-move-render-queue-in-unreal-engine)

This Mac has Unreal Editor 5.9.0, changelist 61469031. The plan audit found no Houdini executable on the command path, in the standard application folder, or via the indexed search. The Houdini run needs access to a licensed installation or approved remote worker. Keep that fixture runnable and record the availability of each comparator in the review.

Use warm release tests on Apple M5 Metal at 1080p60. The first budgets are ≤0.4 ms incremental main-thread CPU p95, ≤1.2 ms incremental GPU p95 and ≤32 MiB snow-only residency. Track worker cook, upload, first-touch hitch, queue lag and capacity fallback separately. The earlier busy-host debug capture took 538 ms for a sampled geometry rebuild. Bounded dirty mesh work off the main thread, and an explicit fallback at the same physics digest, are release work. [Earlier native measurements](snow-realism-research.md#native-results-and-remaining-comparisons)

Put the native walk, 601 attempt/recovery, cap shedding, and saved sculpture in the HTML review with matching controls, receipt links and any available external captures. Include fixed and moving cameras. Attach the force and cross-section data, mass ledgers and known gaps. Claim quality or cost advantages only for measured, matched cases. [Project review](foreplay-road-tool-review.html#snow-realism)

## Agent review and exit gates

Start with the shared fixture and data contracts. Then fan out movement, live debris, cap geometry and the voxel tool, with comparison tooling prepared alongside them. Integration owns normal Rainline entry points, journal wiring, proof frames, and the final report. For each wave, a second agent reviews a different subsystem and converts failure modes into test cases. At minimum, cross-check duplicate mass, camera-dependent physics, saturated queues, stale save schemas, terrain intrusion, seam errors and long frame stalls. Fix the failures and rerun the gates. The final native replay starts from a cold save and crosses the drift, triggers shedding, packs a sculpture, quits, reopens and thaws the area.

## Twelve follow-on moonshots

After the first playable route, assign a movement and material agent to 1–3, a terrain and physics agent to 4–6, a rendering and ecology agent to 7–9, and a tooling and benchmarking agent to 10–12. Give each experiment a fixed control and a stop condition.

| # | Experiment | Test that earns another wave |
| ---: | --- | --- |
| 1 | **Adaptive leg choreography.** Predict footholds and high steps from local support and forward shin resistance. | Reduce foot sliding and missed plants versus depth-scaled gait at the same route pace. |
| 2 | **Driver-read stratigraphy.** Infer firm layers and preferred tracks from live suspension signals. | Fewer bogs on a held-out route and inferred support consistent with measured wheel loads. |
| 3 | **Ski grooming with a real material history.** Move snow and compact a track using a groomer or shovel. | Close the mass ledger and produce the expected difference in a blind ski glide and carve test. |
| 4 | **Weak-layer fracture propagation.** Use a bounded graph for delayed slab failure across connected crust. | Predict fracture onset and spread on a held-out slope inside an explicit error and CPU budget. |
| 5 | **Sintering sculptures.** Allow packed cells to gain bonds, carry arches and lose strength in a thaw. | Better measured break loads than binary connectivity, with an exact fracture and melt ledger. |
| 6 | **Reversible 3D and terrain deposits.** Reintegrate landed chunks into fine terrain and promote the same mass back to volume when it loses support. | Round-trip mass and center of mass across LOD and save/reopen without a silhouette jump. |
| 7 | **Individual canopy clocks.** Combine branch flex, species, shadow and temperature history for asynchronous unloading. | Distinct branch events in the same gust and matching source-to-ground mass. |
| 8 | **Layered snow optics.** Fit light transport for coarse ice lenses, powder and wet crust. | Improve held-out direct and backlit swatch error while preserving linear energy across LOD. |
| 9 | **Hear the snow state.** Drive crunch, creak and wet drag with real contact and fracture events. | Listeners distinguish powder, crust and slush in a blind test and transients line up with the replay. |
| 10 | **Inverse snow authoring.** Fit a compact MatSynth response card from calibrated depth, normal and appearance captures. | Beat a hand-tuned recipe at held-out cameras and temperatures without baking highlights into color. |
| 11 | **Cross-engine take compiler.** Export one Foreplay take to common units, geometry, camera, force and time inputs. | Two operators reproduce the same terrain profile and comparative measurements independently. |
| 12 | **Predictive simulation streaming.** Prioritize active tiles from likely travel, plow reach and impending branch unload. | Fewer late updates and lower warm p95 than distance-only activation at the same physics digest and memory. |
