# Rainline seasons, snowpack, and ice

Rainline uses the same terrain, Flora canopy, roads, and Neptune water across four seasons. A winter hillside should show shallow wind-scoured stone, irregular deep drifts, loaded branches, and an open river carrying broken ice. A player should feel the depth change under the next boot, see the imprint survive a reload, and encounter a different surface when it thaws.

The original footprint specimen is a fixed-width strip built to isolate contact behavior. The seasonal design draws from XTricky’s terrain-shaped snow placement, wind exposure, layered winter state, and separation of snow depth from load-bearing support. Each Foreplay system owns a distinct part of the resulting surface. [XTricky runtime study](xtricky-snow-system-study.md)

## Shared state and ownership

| Scope | Owner | Inputs and outputs |
| --- | --- | --- |
| Seasonal climate | [Rainline seasonal play](../../crates/foreplay-player/src/bin/rainline/seasonal_play.rs) | Four climate presets, manual selection, elapsed cycle time, terrain and canopy exposure, pack and water updates. |
| Bulk snow and surface contact | [Foreplay seasonal snowpack](../../crates/foreplay-physics/src/xtricky_snow/seasonal.rs) | Per-area powder, crust and liquid mass, density, temperature, compaction, support height, penetration, grip, drag, and spray. |
| Foot, slide, and wheel marks | [Rainline ContactTrail](../../crates/foreplay-player/src/bin/rainline/contact_trail.rs) and [player saves](../../crates/foreplay-player/src/bin/rainline/player_save.rs) | Stable world support IDs, sparse tread/cut/rim tiles, durable save state. |
| Liquid and structural ice | [Neptune drainage adapter](../../crates/foreplay-player/src/bin/rainline/contact_trail/drainage.rs) and [seasonal water](../../crates/foreplay-player/src/bin/rainline/seasonal_water.rs) | Accepted meltwater, standing-water phase inventory, load-bearing ice queries, open-creek floe geometry. |
| Rendering | [Seasonal atlas](../../crates/foreplay-player/src/bin/rainline/season_visual.rs) and [environment shader](../../crates/foreplay-player/src/bin/rainline/environment.wgsl) | Snow geometry and shading, MatSynth substrate, Flora leaf tint and retention, rock caps, and ice optics. |

Season controls select weather. Slope, concavity, wind exposure, canopy shelter, and proximity to water determine which parts of the existing terrain retain it. A season selection applies a calibrated target pack and advances the standing-water thermal front. The simulation evolves the selected state at its weather cadence. For a walkthrough, F7 steps through the four seasons, F8 enables the 85-second automatic cycle, and F9 switches directly between winter and summer. F5 saves the current state. A reusable authoring profile can expose the same controls with exposure overrides.

## Mass, volume, and contact

For a cell of area $A$ with powder and crust water-equivalent areal masses $m_p,m_c$ and bulk densities $\rho_p,\rho_c$, the snow top is

$$
h_{top}=h_{bed}+m_p/\rho_p+m_c/\rho_c.
$$

Compaction raises density and lowers the top without deleting mass. Drift transfers both mass and equivalent bulk volume to downwind cells. Melt and refreeze move inventory between solid and liquid phases. If $Q_{accepted}$ is the mass Neptune accepts, the combined seasonal step closes the ledger

$$
M_{after}-M_{before}=M_{snowfall}+M_{rain}-Q_{accepted}-M_{evaporated}.
$$

Rejected runoff stays in the pack. Exposed, warmed cells can dry through a separate evaporation term. Rainline converts accepted meltwater mass using water density at the Neptune boundary. Local wind transfer and phase changes cancel in the global mass balance. These are deterministic game simulation rules with authored climate time scales.

Contact pressure is $P=F/A_{contact}$. When snow deforms, penetration is bounded by layer thickness $d$ and approaches it as pressure increases, using $d\,(1-e^{-P/\sigma})$. The resistance $\sigma$ rises with compaction and falls as the pack wets. An intact crust can take the load up to its gameplay pressure threshold. At a point where it yields, the support query stays bounded by the bed. The same contact response gives a measurable sink, surface normal, drag, and spray strength for animation, locomotion, and vehicle grip.

World-space tread cut and rim in ContactTrail complement bulk compression. A resolved landing or slide updates the bulk and detail at their respective scales. The contact’s measured penetration sets the cut left after some snow slumps back. The existing tread shape and excavated-volume accounting distribute displaced snow into a rim. A boot sole can darken compacted snow, expose the bed under thin cover, or find slush where meltwater has collected. The physics inventory and contact tiles reopen together, and the view atlases are rebuilt from the restored state.

## Hillside, canopy, and the river

| Season | Composition target | Play target |
| --- | --- | --- |
| Spring | Mixed snow and soil, open margins, moist ground and emerging greens. | Thaw raises water inventory and exposes wet depressions. |
| Summer | Exposed mineral and organic materials, full canopy and liquid water. | Existing dry and wet substrate response. |
| Autumn | Varied warm deciduous tint, damp materials, and the first localized cold patches. | Changing grip and wetness are visible before the first sustained snow. |
| Winter | Snow follows terrain and casts shadows. Steep stone and windward faces break up the cover. Upward canopy faces and forks catch powder. | Boot penetration varies with local depth and pressure. Standing ice and open river channels have distinct behavior. |

Rainline samples the coarse pack into a 256 × 256 world atlas. Its four channels carry depth, compaction, liquid fraction, and coverage. The projected terrain and rock surface use the same displacement in color, depth, and shadow. Material breakup follows exposure and the snow edge. Snow material roughness and close grain respond to compaction and wetness. Existing Flora meshes supply the canopy and rest coordinates for stable seasonal leaf thinning.

The close contact atlas covers 4 m × 4 m in 256 × 256 samples, about 1.56 cm per sample. Its cut, rim, compaction, and wet-depth channels can change shading at that scale even where the base terrain vertex spacing is coarser. Local detail uses world coordinates, and the durable state stays in the underlying contact tiles.

Standing ice uses a bounded, temperature-driven growth front. During freezing its thickness increment follows the square-root dependence of a simplified Stefan approximation. The phase reservoir limits the result to available water-equivalent inventory. A shared ice interface supplies thickness, height, response, and supported-load capacity in game units. The renderer clips the standing surface to an ice contour. The flowing river retains a liquid channel and carries moving floes along its flow path. Structural support comes from the standing ice inventory. [Ice growth and support](../../crates/foreplay-player/src/bin/rainline/seasonal_water.rs)

## Research and implementation choices

- Cordonnier and colleagues use layered snow, exposure and wind forcing, along with timeline and brush authoring. This supports a small editable field model and repeatable weather scenes. Rainline can begin with one hillside before testing larger streaming landscapes. [Interactive Generation of Time-evolving, Snow-Covered Landscapes with Avalanches](https://onlinelibrary.wiley.com/doi/10.1111/cgf.13379)
- Andersson describes terrain material placement from terrain properties, including slope and altitude, with procedural fine-scale breakup. Rainline uses a pack-driven mask and material detail at different spatial scales. [Terrain Rendering in Frostbite Using Procedural Shader Splatting](https://media.contentapi.ea.com/content/dam/eacom/frostbite/files/chapter5-andersson-terrain-rendering-in-frostbite.pdf)
- Surricchio’s public GDC abstract describes modular snow displacement and the way artists work with its components. That motivates tuning bulk placement and contact displacement independently while keeping their shared evaluation path. [Reinventing the Wheel for Snow Rendering](https://www.gdcvault.com/play/1028917)
- Wang and Bowles treat sparkle as a high-frequency signal that needs filtering before sampling. A future snow glint must survive camera movement and disappear into roughness at distance. [A Robust and Flexible Real-Time Sparkle Effect](https://doi.org/10.2312/sre.20161209)
- Ski contact research models separate normal penetration and lateral shear. Ice friction experiments report effects from temperature, pressure, and speed. These results motivate different tangential responses for flat glide and edge engagement, with coefficients calibrated against gameplay trials. [Heinrich et al. on ski contact pressure](https://onlinelibrary.wiley.com/doi/10.1111/j.1600-0838.2009.00956.x) · [Liefferink et al. on ice friction](https://journals.aps.org/prx/abstract/10.1103/PhysRevX.11.011025)

## Experiments

### Phased landscape and catchment

Drive one dawn-to-thaw sequence with an authored cold front crossing Rainline. Use the exposure cook, Flora traits, and Neptune catchments to predict which ledges take snow first, which trails refreeze, and where meltwater runs across prior ruts. Compare the basic climate schedule with a multi-day forcing recipe at equal precipitation. Capture the same fixed views throughout, plot snow persistence and water levels, and verify both mass closure and repeatable event ordering.

Test a higher-cost variant with canopy interception and delayed unloading. Snow held on branches has its own finite local inventory. Wind, warming, and branch motion release it as a transfer. Use baked canopy exposure and bounded updates before considering a dynamic approximation. Compare crown cover, ground shadow depth, release events, and frame cost along the same route.

### Dense contact patch

Try a grid-snapped patch that replaces the corresponding coarse triangles with fine vertices on the same sampled support. Keep a shared transition seam and evaluate displacement in every pass. At 4 m patch width, compare 2 cm and 1 cm vertex spacing against the current per-pixel normal path, with the same boot height stamp and camera. Start with a single player-local patch. Expand the budget only if the moving camera shows more legible real relief.

Use a compact signed Gaussian pair for the first displaced-volume trial. Integrate a positive outer rim and a negative elongated cut over the sample cell area. Normalize their volumes against explicit compaction and ejected snow receipts before applying caps. Snow, wet sand, and mud can each choose different cut widths, shear falloff, and retained water while sharing spatial sampling. Grade close ups on tread legibility, rim continuity, and stable shadows. Record GPU time, resident bytes, and render-to-contact height error.

### Skiing and skating

Prototype ski contacts under tip, binding, and tail, with a per-ski load budget. Together the sample areas give float under equal rider load, while edge angle raises lateral resistance up to a shear limit. Carry slip work into packed tracks and a measured snow spray receipt. Compare straight glide, traverse, turn radius, and uphill edge catch on equal grades in powder, groomed snow, crust, and slush. Reuse the ground pack for all routes. Existing snowboard field integration is a starting point for contact events. [Foreplay causal ECS](../../crates/foreplay-sim/src/causal_ecs.rs)

Prototype a two-point blade support on standing ice with low longitudinal glide resistance and higher lateral resistance under edge load. Use the ice query for bearing and model wetness, temperature, and roughness as grip modifiers. Track glide decay and stopping distance at matched speeds. Drive shavings and blade scratches from slip work. Confirm the warm-transition route loses skating support while the open river remains liquid throughout.

## Foreplay authoring and rollout

An engine-facing tool can bake a seasonal domain from terrain, canopy cover, and tagged water bodies already placed by the map author. A scene climate profile should carry stable support IDs, an ordered preset cycle, a start time, wind fetch, and per-area shelter or runoff overrides. In the map tool, a scrubber and probes should reveal the resulting depth, liquid fraction, contact support, wind shadows, and dry-out routes. A portable preset makes the same procedure usable by a builder or an agent assembling another level.

1. Publish a Rainline walkthrough that fixes seeds, weather input, camera checkpoints, and load/slide events. This fixture is the comparison point for every subsequent variant.
2. Extract scene-facing authoring controls once the hillside and water contracts stabilize. Keep the cold review recipe small enough to run from the native harness.
3. Qualify the dense contact patch at walking and driving speeds. Ground snap, atlas moves, and transitions need to preserve visual depth under rapid changes of view.
4. Add a ski run and a standing-ice rink using the same season and contact setup. Search replays for discontinuous grip, rapid support toggling, and unbounded spray before adding richer weather interactions.

An additional exploration is a compact cache of measured transfer responses indexed by snow state, slope, load footprint, and slip direction. Fit the response offline and store Gaussian kernels with bounded coefficients and explicit deposition volume. Compare against direct evaluation on held-out contact traces. The engine retains interpretable state and can choose the faster method on each target after measuring error and cost.

## Acceptance checks

- Capture one fixed vista in all four seasons and three winter close-ups at a sheltered bank, bare rock nose, and moving river. Use unchanged camera and exposure to show where the terrain shape and materials produce accumulation.
- On one repeatable foot route, log pressure, pre-contact layer depth, sink, track cut and rim, and local grade. Reopen the save in a new process and resample the same positions. Repeat for slides and a 601 wheel pass, including a wet trail on thaw.
- Compare water/ice inventory through freeze/thaw and check accepted and rejected melt. Verify standing support at its contour and confirm the moving creek keeps flow with floes. Record snow mass residual, accepted water volume, and world-space support height.
- Record CPU simulation cost, atlas upload bytes, GPU pass times and frame-time percentiles with a fixed camera path. Report target hardware, snow extent, contact density, and whether a dense patch is active. Compare against the same Rainline route in summer.

## Native Rainline results

The Apple M5 Metal run captured the same ravine camera at 1440 × 900 in all four seasons. Winter snow averaged 12.2 cm across the atlas and peaked at 54.4 cm. In spring, 30 kg of meltwater entered Neptune’s inlet queue and the measured snow-mass residual was about 0.0012 g. The four receiver pools and standing bog held 11.39 m³ of water equivalent as ice in the winter preset. The deep bog bore the walker on a 28.7 cm sheet, while the creek supported no ice load and retained downhill-moving floes.

The timber terrace replay recorded five boot plants and nine slide stamps. At the sampled boot, the loaded penetration was about 9 cm and the retained mark cut about 2.5 cm. The highest displaced rim across the route was 2.4 cm. Reopening the normal player journal reproduced the sampled contact, bulk snow, ice support and player position. The fixed-camera before and after footprint images matched byte for byte. A synthetic maximum-density save used 8,344,760 of 8,388,608 bytes with both trail fields, four winter Neptune pools and the 85 × 110 pack.

The locked Rainline build and the focused snowpack, winter water, player journal, contact-trail and atlas tests passed. The native capture command produces the receipt, the before-and-after proof and the fixed-camera season frames in one run.

```sh
cargo run --offline --locked -p foreplay-player --bin rainline -- --capture-seasons /tmp/rainline-seasons-review
```

For the next visual experiment, the close prints still show facets at the terrace’s current vertex pitch. A finer local mesh can improve the silhouette while using the existing contact tiles. Ski and skate contact queries are ready for the upcoming ports. A playable ski run, an edge-controlled skate replay and a cross-device frame budget remain open.

[Native capture gallery](foreplay-road-tool-review.html#rainline-seasons) · [Measured receipt](foreplay-road-tool-evidence/rainline-seasons/receipt.json)

[Gaussian Causal Field overhaul](gaussian-causal-field-overhaul.md) · [Project review](gaussian-causal-field-report.html)
