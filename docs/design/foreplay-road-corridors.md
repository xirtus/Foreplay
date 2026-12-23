# Foreplay road corridors

Draw a centerline in the Foreplay editor, choose a forest-track preset and
get a drivable road fitted to the site. At Timber Camp, it should have two
worn wheel paths, varied ground between them, embedded stones and a ditch
that follows the bank to a believable outlet. As a tire moves onto the shoulder, it
should climb a measurable lip and take on the grip and sound of loose
gravel. Use the Threadline/BMX trail for the transition from tread to loam,
roots, stone, ferns and tree cover.

The proposed road cook publishes the graded ground, tire and foot support,
MatSynth charts, Flora placement, drainage, and route data together. Oxide
is the first consumer. Fernbank tests the same workflow at a river crossing
and on a different substrate. [Native tool review and playable fixture](foreplay-road-tool-review.html) ·
[Gaussian Causal Field overhaul](gaussian-causal-field-overhaul.md) ·
[First build and agent handoff](#first-build-and-agent-handoff)

## Reference images

![Target Timber Camp road with deep smooth wheel grooves, broken gravel ridges and a rough verge](foreplay-road-corridor-references/goal-beauty.png)

*Timber Camp acceptance target.* Keep the winding twin grooves smooth
enough to drive at a steady pace. Make the ridge and shoulder rougher,
with partial burial, broken edges and irregular size and spacing. The
outside of the cut should vary with terrain and drainage. Preserve a usable
turnout. A vehicle should settle into a groove, feel the ridge under one
wheel, and change contact sound and grip as it reaches the loose edge.

| Companion reference | How it informs the cook |
| --- | --- |
| [Normal-style view](foreplay-road-corridor-references/goal-normal-study.png) | Check that the inside and outside rut faces point in different directions and that coarse aggregate changes orientation across the ridge. Validate the final tangents against the cooked mesh. |
| [Depth-style view](foreplay-road-corridor-references/goal-depth-study.png) | Guide occlusion ordering and the separation of groove floor, ridge and existing slope. Derive metric heights from checked cross-sections and export actual depth from the built camera for comparison. |
| [Grayscale view](foreplay-road-corridor-references/goal-grayscale-study.png) | Judge whether the larger forms read under a neutral material, then render a clay pass and a grazing-light pass from the installed road. |
| [Region-color view](foreplay-road-corridor-references/goal-region-study.png) | Use yellow tread and red disturbed ground as editable annotation cues. Subdivide red into center ridges, loose shoulders, larger stone and drainage. Project approved annotations onto the cooked chart with hard exclusions around buildings, trees and water. |

### Earlier baselines and material studies

![Timber Camp road approaching the cabin, with mottled tread and grass at the edges](foreplay-road-corridor-references/oxide-timber-camp.png)

*Oxide baseline.* Retain the relationships to the cabin approach, bridge
and tree line. Give the wheel paths more distinct profiles and let the
shoulders read as shaped ground. Record the current wheel run and measured
cross-sections so we can compare ride and clearance as well as appearance.

![Normal-style study of a curved unpaved road with two grooves, ridged shoulders and angular stones](foreplay-road-corridor-references/neon-road-normal-study.png)

*Neon surface study.* The paired grooves, broken shoulders and coarse
stones are useful shape and placement cues. The foreshortening and horizon
identify a perspective view. The cooked road mesh and an independent
height reference will supply the UV frame and metric scale.

![Updated Timber Camp with more gravel and stones at the edge, viewed from the same approach](foreplay-road-corridor-references/oxide-gravel-baseline.png)

*Updated Oxide baseline.* There is more gravel and verge dressing. Keep 
this appearance pass as a control for testing how much of the change comes
from a physical surface that a vehicle or character can feel.

![Second Neon reference with an eroded track, a raised rocky cut on one side and irregular ground on the other](foreplay-road-corridor-references/neon-eroded-verge-study.png)

*Neon eroded verge study.* Use the lateral asymmetry, partially buried
stones and irregular transitions between grooves, ridges and worn ground.
Let local grade, substrate and drainage determine where those features
appear on the forest road.

## What Foreplay can reuse

| Existing path | Role in the road system |
| --- | --- |
| [Terrain road grading](../../crates/foreplay-terrain/src/roads.rs) and [roadside ecology](../../crates/foreplay-terrain/src/roadside.rs) | Reuse the profile, elevation fitting, cut/fill, shoulders, ditch zones, scatter and bridge/tunnel tags. Keep the CPU reference and GPU preview comparable. |
| [Timber Camp road](../../crates/foreplay-player/src/oxide_mst_view/mrsdaisy_road.rs) and [MatSynth maps](../../crates/foreplay-player/src/oxide_mst_view/threadline_art.rs) | The 177 m survey uses the shared logging-road profile for its worn wheel paths, raised bank and angled ditch. Its gravel bake uses metric road coordinates. WeatheredRock aggregate and Threadline grass and ferns follow the verge. The terrain mesh and wheel support share the same grade. |
| [Road climate fixture](../../crates/foreplay-player/src/oxide_mst_view/road_climate.rs) and [Gaussian Causal Field evidence](gaussian-causal-field-report.html) | Extend the existing exposed, host-owned pavement receiver model. It currently covers a 5 m radius near the garage and handles roof/stacked-support exclusions. Use the repeatable freeze–thaw and split-grip cases as the baseline. |
| [MatSynth, Continuum and Tessera roadmap](gaussian-causal-field-overhaul.md) | MatSynth supplies albedo, roughness, normals and bounded metric relief. Use Continuum for load-induced change where a surface can deform. Resolve road decks, cuts and large stones through Tessera geometry and use the same support IDs for field residency. |

Landscape splines offer a useful precedent for authoring width and falloff.
Houdini's terrain workflow supplies concrete examples of separate height,
slope, erosion and flow masks. Use those ideas to keep the verge steeper on
a cut side and softer on a fill side, and to carry eroded material into the
ditch bottom. [Unreal Landscape Splines](https://dev.epicgames.com/documentation/en-us/unreal-engine/landscape-splines-in-unreal-engine) · [SideFX masking](https://www.sidefx.com/docs/houdini/heightfields/masking.html) · [SideFX erosion](https://www.sidefx.com/docs/houdini/heightfields_cop/erosion.html)

## What the Gemini reference adds

The public tools named in the report give Foreplay useful precedents
for authoring roads. Foreplay's Timber Camp fixtures determine the surface
geometry, handling and drainage targets.

| Reference | Decision for Foreplay |
| --- | --- |
| [SeloSlav spline road system](https://github.com/SeloSlav/spline-based-procedural-dirt-road-system#readme) | Use endpoint and segment snapping, a visible pending road and undoable placement. Turn an intersected watercourse into a crossing candidate, then commit the selected ford, culvert or bridge with the scene edit. |
| [MRoadGen](https://github.com/MaartenNauta-Pathtrace/MRoadGen#readme) | Fit the road edges against terrain, fit embankments independently and drive scatter from authored attributes. Foreplay's cook publishes the shaped ground and the masks for MatSynth and Flora together. |
| [Unity Spline Road Utils](https://github.com/elrod/Unity-SplineRoadUtils#readme) | Give junctions explicit ownership. Allow width and resolution changes per reach and preserve the geometry of their approaches at the join. |
| [OpenUSD Road Network Plugins](https://github.com/animu-sphere/usd-roadnetwork-plugins#readme) | Keep roads, lanes, junctions and connectivity explicit in Foreplay IR and derive geometry from them. The public plugin illustrates an adapter for a later import/export wave. |
| [nvdomidi ProceduralGenerator](https://github.com/nvdomidi/ProceduralGenerator#readme) and [PolsCommits procedural-roads](https://github.com/PolsCommits/procedural-roads#readme) | Use the former's road network and parcel workflow as a later reference for settlement layout. Use the latter as a mesh generation comparison. |

### Compile one road in five passes

1. **Graph, stationing and frame.** Resolve endpoint and segment snaps into
   persistent road and junction IDs. Reuse Foreplay's existing arc-length,
   grade and banking primitives. Use a stable ground-referenced left/right
   frame for terrain shaping through near-straight sections. Use a
   rotation-minimizing frame for fully 3D sweeps where needed, such as
   deck and rail transitions. Apply explicit crossfall and bounded banking
   with a rate limit through the handoff. Preserve the Timber Camp fit and
   test an S-bend for frame continuity. A later speed-based banking preset
   can convert `curvature × design_speed² / gravity` to an angle and clamp
   it in the signed local frame. [Foreplay grade and banking](../../crates/foreplay-terrain/src/roads.rs) ·
   [Rotation-minimizing frames](https://www.microsoft.com/en-us/research/publication/computation-rotation-minimizing-frames/)
2. **Profile, earthwork and support.** Sweep the crown, tread floors,
   varied center, shoulder edges and ditch inverts in signed meters.
   Normalized controls can make a profile easier to edit. Resolve them
   to physical widths and tolerances before grading. Sample terrain outside
   each edge and fit independent cuts and fills. For a positive apron
   width, use `t = clamp((abs(offset) - side_edge) / apron_width, 0, 1)`
   and `weight = 1 - smoothstep(0, 1, t)`. Preserve the source terrain
   exactly outside the footprint. Stitch the apron and end caps into
   collision and rendering. A structure's decorative skirt can hide an
   exposed underside. The stitched grade provides tire and foot support.
3. **Junctions, crossings and drainage.** Model each incoming end as an
   oriented incident edge with an explicit support. For the first
   T-junction, trim inside the junction bounds, keep the sampled
   approach borders as triangulation constraints, and fillet where
   there is space. Fit patch height and drainage to the pinned edges.
   Query water depth and current, approach grade and structural clearance
   before suggesting a crossing. A water-plane overlap triggers a
   diagnostic. Keep crossing type and separate stacked support IDs in IR.
4. **Charts, materials and state.** Derive metric charts and typed fields
   for loose gravel, wear, clearance, litter and drainage exposure.
   Export packed display textures when useful. Keep support IDs and
   live wetness with their authoritative owners. Compare height-aware
   dirt-to-gravel blending with the existing crossfade at the same albedo
   and light. Preserve exact pure-material endpoints and convert imported
   tangent-normal conventions once. Benchmark optional fine-relief
   parallax against the current MatSynth depth path. Wheels and feet
   query the common support geometry.
5. **Roadside placement and publish.** Sweep continuous rails, walls or
   curbs along approved sections. Place signs, posts and stone as
   seeded discrete instances. Drop-off and curvature probes suggest
   placements, then fit and reject overlaps with the driveable envelope,
   nearby roads and protected objects. Flora reads the cooked clearance
   and habitat masks. Publish props, clearance and terrain against the
   same revision so an edit cannot leave an old strip of cleared forest.

Use the report's suggested dimensions as fixture candidates. Keep
Timber Camp's surveyed grade and measured profiles as the migration
baseline. Sample both tread floors, the changing center and both
shoulders when validating height, contact and drainage.

## Draw, preview and commit

1. **Draw or connect.** Draw in the viewport, snap to an existing road or
   import survey points. Use the packed forest-track preset first. Width,
   crown, crossfall, side-slope limits, shoulder and ditch defaults come
   with the preset. Gravel access, paved roads and bike trails use the
   same workflow with their own constraints and materials.
2. **Fit the site.** Sample the base terrain, local substrate, objects
   and catchment. Fit the longitudinal grade and camber within the preset
   limits. Calculate shoulders, cuts, fills and ditch inverts independently
   on each side. Blend height and slope into the undisturbed terrain and
   keep the crown and ditch functional through the bend.
   [Cross-section and drainage reference](https://www.fhwa.dot.gov/construction/pubs/ots15002.pdf#page=12)
3. **Review and adjust.** Show the cross-section at the cursor, cut and
   fill, runoff directions, and affected vegetation. Let the designer pin
   an approach grade, protect boulders and trees, override the verge or
   choose a culvert, bridge or ford. Locate blocked outlets, grade
   conflicts and impossible joins in the preview and offer local edits.
   Preserve the last accepted corridor when a fit fails.
4. **Commit one edit.** Store the spline, preset, constraints and overrides
   in Foreplay IR via an undoable `EditorCommand`. Use the same transaction
   from the editor and agent API. Cook from one terrain snapshot. Publish
   the revision together at a simulation tick once all affected products
   are ready. Discard a background result superseded by a newer edit.

## Current implementation

[RoadCorridorStyle](../../crates/foreplay-terrain/src/roads/corridor.rs) defines
the dirt trail, gravel road, cobblestone, weathered concrete and asphalt presets.
Each side can be a soft verge, raised bank, angled ditch or raised divider.
The Terrain Graph's Road Network node exposes those controls. The next
authoring step is a scene-level drawing and commit path that reuses
those controls. A styled spline
cooks its support height, cut and fill and roadside moisture mask together.
The existing roadside ecology generator consumes that field for vegetation and
talus scatter. Material coordinates come from closest-point projection on the
fitted spline, in metres along and across it.

The styled grade currently runs on the CPU, including in hybrid mode.
The terrain graph preview still uses its generic road palette. Oxide exercises
the MatSynth PBR path and rock and vegetation meshes with the gravel preset.
Timber Camp subdivides the one-metre terrain cells along the road into
12.5 cm cells. The finer grid resolves recessed wheel paths, broken gravel
windrows and runoff cuts. Rendering and collision interpolate the same
triangles. The mesh carries metre-space material coordinates along the existing
spline, with dirt in the wheel paths and embedded chip meshes scattered across
the windrows and the loose center.
Two octaves of seeded value noise vary the windrow width and height and break
up the gravel deposits. The same deposit field adds relief to the supporting
bank and biases chip placement. Each chip varies its fracture angles, aspect,
thickness and yaw, and is seated against the local bank normal. Larger-scale
support comes from the baked terrain. Individual chips provide visible relief.
The gravel A/B fixes the camera, light and supporting road profile. The
second frame uses a lightly warmed stone palette with MatSynth mineral grain,
normal and roughness detail. Chip sizes are graded across the cross-section,
with finer loose material between the wheel paths and occasional larger
fragments on the banks. Most chips are sunk farther into the surface, with
their buried edges darker than their exposed faces.
The following wear pass shifts the wheel paths across the survey and cuts
diagonally through the windrows. The right bank keeps a longer rise before
its drainage break. The left feathers into the forest floor. A low dirt ridge
between the treads disappears where the road was pressed flat.

The center review isolates three sections on the same camera. At 9.4 m the
hardpack sits close to the line between the two rut floors. At 11.2 m a short
crest leans into the right track. At 13.1 m the existing crossing-wear field
cuts an oblique saddle. A two-scale noise field controls small dirt-height
variation and pockets of embedded chips inside the ruts. It fades into the
packed tracks and across the saddle. The cross-sections sample the same
triangles used for wheel support. The review test exports 120 Hz wheel
heights, spring compression and loads with `OXIDE_ROAD_REVIEW_DIR`.

The 601 retains the hard-base response on the tread and in the garage climate
fixture. Its wheel contact seeds local loose-gravel response cells on the raised
shoulders, using the same corridor coordinates as the terrain cook. Bridges
and player-built decks retain their own support. Full corridor material-to-card
mapping, divider furniture and litter, culvert outlets, and live support edits
through Continuum remain open. Individual stones and plants are render meshes.
Banks, ruts and ditches are in the collision heightfield.
The current Oxide contact query maps the gravel-style carriageway to its
asphalt fallback. Capture the existing handling, preserve the garage
override and migrate the tread and shoulder to explicitly authored
material-to-card mappings from the shared cook.
[Oxide surface query](../../crates/foreplay-player/src/oxide_mst_view/mrsdaisy_road.rs#L375)

## Corridor coordinates, physical relief and streaming

Each sample carries chainage, signed offset in meters, support height and
normal, and region weights for tread, center, shoulder, ditch, cut and fill.
Keep persistent road, segment, junction and support IDs separate from
chainage and sample indices. An upstream spline edit can change chainage
while downstream rock anchors and painted masks stay attached to their
original segments. Give an at-grade junction one owning patch with
continuous geometry and routing. Keep stacked roads, decks and ground on
separate supports even if their plan-view footprints overlap.

Publish terrain and structural geometry, collision, metric charts,
habitat masks, water receivers and links, and navigation against the same
revision. Use the union of the old and new footprints plus seam neighbors
for terrain invalidation. Rebuild downstream drainage and route links
where dependencies change. Preserve bytes on untouched tiles. Remap
persisted wear and water by stable support and overlap, and account for
water leaving a deleted receiver. Undo and deletion remove stale scatter,
contacts and route links with the revision swap.

**Grade shapes the site.** Crown, ditch, cut banks and bridge transitions
belong in the supporting heightfield or structural mesh. Large rocks and
exposed roots use seeded instances with corresponding collision when they
affect feet or wheels. Terrain and collision share boundary samples at
tile seams. Steep faces and overhangs use explicit surface geometry.

**Signed Gaussian relief shapes the road.** Fit tapered anisotropic lobes
to approved signed height samples in the metric chart. Each lobe has a
center, longitudinal and lateral widths, an angle and an amplitude in
meters. Long negative lobes can cut wheel grooves. Short positive lobes
can raise a rut lip or a controlled washboard. Cap height, slope and
curvature by region and material. Project the support-scale band into the
shared supporting geometry, including the normals that tires and feet
sample. Derive MatSynth's fine depth and tangent normals from the residual
band, with distance filtering for grit and fine ridges. This assigns each
feature's height once.

```text
q² = (u / width_along)² + (v / width_across)²
relief_at_point = Σ amplitude × exp(−q² / 2) × taper(q)
physical support height = graded corridor profile
                        + support-scale band of relief_at_point
                        + committed wear displacement
```

Here `u` and `v` are offsets from each lobe center in its rotated local
frame. Make the taper and its first derivative vanish at the support edge.
Fit separately weighted height and slope errors so a good center depth
cannot hide an excessively sharp rut lip. Compare world-space support
normals computed from the fitted gradients with the cooked normals.
Resolve overlapping chart projections by support ID at hairpins, junctions
and decks.

Tessera can vary visual detail by camera. Use actor and swept-footprint
demand for physical pages, pin fine data when the parent permits
conflicting contact outcomes, and make activation deterministic in the
simulation. An unloaded page must have certified coverage or trigger a
defined fallback. Reuse the existing relief fitter and response pages for
these bindings. [MatSynth relief](../../crates/foreplay-render/src/rays_house/causal_matsynth/gaussian_relief.rs) ·
[Tessera causal pages](../../crates/foreplay-render/src/tessera/causal_pages.rs)

## Preserve rut and ridge geometry first

The flat-road baseline used the mounted Oxide island's **1 m × 1 m**
height grid for both the terrain mesh and ground queries. Its **45 mm**
gravel rut tapered to zero at 32 cm on each side. A meter-wide cell could
straddle the entire 64 cm feature and miss the groove. Render-to-collision
agreement proves that both see the same cooked surface. Profile fidelity
also requires comparing that surface with the authored target.

The current Oxide prototype replaces corridor cells with **eight
subdivisions per meter**. Rendering and ground queries consume the same
patch. The updated profile includes an 88 mm nominal gravel rut scaled
by local compaction, a raised lip, and separate Oxide windrow and erosion
terms. Promote this local patch to the common cooker after measuring
rotated profiles, lip shape, terrain seams and real wheel response.
[Logging cross-section](../../crates/foreplay-terrain/src/roads/corridor.rs) ·
[Oxide detail patch](../../crates/foreplay-player/src/oxide_mst_view/mrsdaisy_road/terrain_detail.rs) ·
[Oxide mesh and support check](../../crates/foreplay-player/src/oxide_mst_view/mrsdaisy_road.rs#L503)

| Sample pitch | Recovered rut-center depth | Worst cross-section height error |
| --- | --- | --- |
| 1 m | A 9.62 mm bump to a 63.44 mm rut, depending on alignment | 74.60 mm |
| 12.5 cm | 63.40–63.44 mm | 10.87 mm |
| 5 cm | 63.44 mm | 2.41 mm |
| 4 cm | 63.44 mm | 1.62 mm |

The Rust probe compiled the current logging-road cross-section and
sampled the positive-offset rut at station 0 on a level reference section.
At this station the target center is 63.44 mm deep. The probe sweeps 201
grid alignments per pitch and checks a 1 mm grid within 40 cm of the rut
center. It excludes the additional Oxide erosion and vehicle filtering.
At 12.5 cm the floor survives but the surrounding shape can still vary
by about 11 mm. Use adaptive refinement around the lip and start near 4 cm
there for the 2 mm fixture target. Measure the full bend in two dimensions
before selecting production sampling. Keep the full synthetic cross-section
projection distinct from the vehicle run.

1. **Generalize the local support patch.** Start
   with paired compacted grooves, a loose center, a few localized bumps or
   short washboard reaches, and an asymmetric shoulder. Use the surveyed
   grade as the zero surface. Express every signed height, width, length
   and falloff in meters. Anchor the Gaussian centers to stable segments
   and use deterministic variation driven by the zone and terrain. Leave
   neighboring island cells at their existing density.
2. **Preserve shape through the cook.** Place samples at rut floors,
   shoulders and known crests. Subdivide in both directions until
   reconstructed height and gradient follow the analytic surface within
   the profile tolerances. Check rotated, curved and steep sections.
   Refine when a feature crosses a triangle or tile border, use shared
   boundary samples and verify watertight ties. Bound steepness and
   curvature of each lobe and of their sum. Use the accepted height and
   derivative or the corresponding triangle for each physics query.
3. **Use the patch in both normal paths.** At the road, make the renderer
   and wheel or foot queries consume the same locally detailed product.
   Bind wheel queries to that support before evaluation of the broader
   terrain. Stitch the local patch into the terrain and remove overlapping
   coarse support inside its owned region. Provision it by actor demand.
   Fine texture depth can add smaller detail, with wheel filtering
   applied to the physically resolved band using the tire's real footprint.
4. **Prove what the driver feels.** Replay a walking traverse and a 601
   run with fixed input, load and tires. Include a slow diagonal across
   both ruts, steady travel in a tread and a one-wheel climb onto the
   shoulder at two speeds. Record per-wheel support height and normal,
   suspension travel, normal load, slip, chassis acceleration and grounding.
   Compare the coarse baseline, the dense patch with uniform material and
   the patch plus response cards. For the isolated profile, start with
   a 2 mm maximum height-error gate on held-out probes. Require the
   rut crossing to produce a repeatable suspension response above the
   uniform flat-patch control, with matching wheel contact timing on
   repeated runs. Keep the existing 1 mm mesh/support agreement test and
   access clearances. If it feels flat while the geometry passes, measure
   the patch integration and suspension filtering
   before changing the art or adding vehicle impulses.

## Sharp gravel, broken crests and slope-driven placement

![Oxide Timber Camp prototype with actual wheel grooves, smooth bank forms and pale faceted gravel chips](foreplay-road-corridor-references/oxide-faceted-gravel-baseline.png)

The latest team capture has clear wheel paths and support-scale shoulder
relief. The broad bank still reads as one smooth mound with some pale
triangular chips on top. In the target, broken rock faces, dark gaps and
partial burial define the surface of the mound. The worn tread is calmer.
Oxide already shares a seeded deposition field between bank displacement
and chip placement, and it rotates the chips onto the bank normal. Keep
that coupling. Give the deposit a physical budget, the mound defined
faces, and each exposed grain geometry that survives a change of light.
[Grayscale target](foreplay-road-corridor-references/goal-grayscale-study.png) ·
[Current Oxide displacement and chip shapes](../../crates/foreplay-player/src/oxide_mst_view/mrsdaisy_road/terrain_detail.rs) ·
[Current aggregate placement](../../crates/foreplay-player/src/oxide_mst_view/mrsdaisy_road.rs#L318)

### Give the windrow a crest, two faces and a toe

A windrow is a ridge of displaced aggregate. Give it a sparse set of
coherent deposits along the road, with an independent center, height,
length and inner and outer slope at each station. Make the cross-section
from two ramps with a narrow rounded crest, then blend the toes into
adjacent support. Use grade breaks, rill crossings, traffic concentration
and the position of the original bank to place the deposits and gaps.
Protect the turnout and ditch invert. Avoid putting a continuous berm of
identical height alongside both wheel paths.

For a triangular starting cross-section, `A` is loose fill area in m²
per meter of road, `H` is height in meters, and `θᵢ` and `θₒ` are the
inner and outer slope angles relative to the local supporting bed. Choose
angles by material and use a tapered longitudinal envelope. The equations
set the widths from the fill and angles before applying the crest bevel.

```text
H = sqrt(2 A / (cot θᵢ + cot θₒ))
wᵢ = H cot θᵢ
wₒ = H cot θₒ
height(d) = H × max(0, 1 + d/wᵢ) for d < 0
height(d) = H × max(0, 1 − d/wₒ) for d ≥ 0
```

For example, a test section with 0.10 m² of loose fill and face angles of
38° inside and 24° outside gives a 24 cm crest, with about 30 cm of run
toward the tread and 54 cm toward the verge. These are fixture inputs.
The site's material, drainage and clearance constraints set the actual
angles and volume.

For the bounded prototype, normalize the crest and toe blend so the
integrated cross-section retains the available volume, then recheck slope
limits. Track compaction separately from excavation. The volume lost as
grains pack closer together cannot all be placed on the shoulder. Deposited mass comes from
the displaced mobile fraction plus any explicit material addition. Use
the Gaussian field for the traffic footprint, deposit envelopes and
bounded wear. Carry the crest and ramp edges in the road mesh and contact
surface, with feature-aligned samples where needed. Preserve a distinct
normal across a hard exposed rock edge.

### Let the terrain decide where material goes

Read slope and downhill direction from a filtered copy of the underlying
road and bank before adding the small stones. Given the gradient `∇h` in
world horizontal coordinates, steepness is `atan(|∇h|)` and the downhill
vector points along `−∇h`. Use this separately from the direction of the
road, especially through a cambered bend. For each neighboring pair of
cells `i,j`, compute the excess height drop above the loose material's
rest slope.

```text
excess(i → j) = max(0, hᵢ − hⱼ − horizontal_distance(i,j) × tan(θ_rest))
```

Propose transfers proportional to excess. Limit all outgoing transfers
by the available mobile mass in the donor, subtract and add the same
mass, and commit the batch together in a fixed order. Convert mass back
to height using each cell's area and bulk density. Keep compacted tread,
anchored stones and fixed cuts out of the mobile layer. Keep boundary
exports explicit. This lets a steep exposed face lose loose material and
collect it at the toe or in a depression. Use runoff direction to orient
shallow rills and exchange fine sediment with explicit outlets. Use
material-dependent rest angles as game calibration parameters.
[Terrain erosion and talus precedent](https://www.classes.cs.uchicago.edu/archive/2014/winter/23700-1/project_4_and_5/MusgraveTerrain00.pdf#page=14)

Use the resulting deposits to drive coarse coverage, exposure and
embedding. Give the tread more embedded fines and fewer exposed large
grains, let the crest and toe vary with available material, and expose
larger locked fragments on cuts where the mobile fines have left. Let
Flora read stable substrate, moisture and disturbance from the same
layers so vegetation follows pockets where roots can take hold.

### Generate fracture faces and a graded mix of grains

1. **Use several shape families.** Reuse Oxide's chip generator as a
   baseline. For the next family, intersect a bounded set of fracture
   planes with an elongated or platy convex seed. Include chipped wedge
   and blocky shapes with broad irregular facets, truncated corners and
   selective small bevels. Instance a seeded library of these meshes.
   Keep broad faces flat and derive detail normals and mineral variation
   from those same faces. Compare shapes in clay under two grazing light
   directions.
2. **Place from size, slope and cover.** Choose grain size bins from
   authored aggregate gradation and assign number counts by representative
   grain mass when the bins are specified by mass. Coarse grains occupy
   stable, size-aware exclusion footprints. Smaller particles fill the
   gaps subject to each zone's coverage budget. Use a shared,
   cluster-modulated placement field with seeded spacing and neighbor
   checks across tile borders. Seat each rock using several terrain
   contacts, vary exposed height, and bias orientation from the measured
   local slope and selected rock family. Preserve some random rotation so
   the rocks do not all line up. Use the seed and stable support IDs to
   preserve placement after an unrelated road edit.
   [Gravel gradation](https://www.fhwa.dot.gov/construction/pubs/ots15002.pdf#page=69) ·
   [Poisson-disk sampling reference](https://www.cs.ubc.ca/~rbridson/docs/bridson-siggraph07-poissondisk.pdf)
3. **Represent each grain at the scale it matters.** Use embedded,
   silhouette-changing rock geometry and contact shapes where a foot or
   tire should meet a distinct obstacle. Bake the remaining grains into
   MatSynth's metric relief and roughness using the same shape and
   exposure distributions. Account for occupied grain volume once.
   Use high-frequency ridged noise or Voronoi edge distance to break
   microrelief within the deposit, with amplitude limited by grain size
   and falloff controlled by the deposit mask. Filter the fine band by
   projected size at distance. Bind coarse coverage, compaction and
   moisture to response cards to test the grip and noise of loose gravel
   against the quieter packed track.

### Vary the ground between the treads

In the grayscale reference, the center has patches of compacted dirt,
low accumulations of gravel, embedded stones and short saddles across the
wheel paths. Some crests lean toward one track and some sections are nearly
flush. Read the image as a shape reference and establish heights with
authored cross-sections. Oxide already moves the worn path, cuts across it,
and suppresses its positive center deposit and loose gravel where the
crossing is worn. Build on that relationship between traffic and relief.
[Grayscale reference](foreplay-road-corridor-references/goal-grayscale-study.png) ·
[Oxide profile](../../crates/foreplay-player/src/oxide_mst_view/mrsdaisy_road/terrain_detail.rs#L140)

- **Use a full two-dimensional height field for the center.** Between the
  local inner edges of the two treads, start from the crowned bed and
  compose short positive gravel crests and negative wear cuts, irregular
  hardpack patches and occasional embedded fragments. Let the crests
  terminate, move laterally and change face angle. Let crossings run
  diagonally from one tread to the other. Tie them into the actual rut
  floors and use a bounded taper to meet the treads. Keep the lane grade
  and support ownership continuous.
- **Couple each shape to its cause.** Use wheel-coverage and compaction
  fields to lower and smooth well-traveled patches. Use displaced gravel
  to feed small deposits beyond the worn path. Allow shallow runoff
  cuts only where the cooked slope and outlet support them. Use the same
  masks for MatSynth, buried aggregate and response cards so gravel,
  packed soil and wet pockets produce distinct contact. Resolve the
  larger features in collision. Keep grain-scale relief in the material.
- **Test the center on its own.** Hold the shoulders and lighting fixed.
  Walk and drive diagonally through a lowered saddle and across a short
  higher patch. Sample across the road at each of those stations and
  along the intervening center. Check signed relief relative to the
  local bed, continuous joins into both wheel paths, and consistent
  visible and physical geometry. Record wheel height, suspension travel,
  load and slip under identical inputs.

### Timber Camp comparison

Use a 10–20 m crop of the reference approach. Hold the camera, wheel-path
grade, turnout, albedo and lights fixed. Compare the current Oxide cook,
the revised center and shoulder profiles with uniform material, and the
new profiles with slope-conditioned gradation and fracture shapes.
Publish neutral material, reverse grazing
light and normal views alongside cross-sections and per-size coverage.
Compare the position and exposed height of coarse grains on both
shoulders, toe deposition, crest slope and the separation of tire paths.
Include one isolated center-only pass with the existing shoulders held fixed.
Drive the same diagonal crossing through both roads and record suspension
travel, load and slip. Repeat on a held-out bend with a different camber
and substrate before setting a default preset.

## Gemini image and UV study

The supplied studies include the desert reference, a normal-like view, a
grayscale pass, a false-color pass, a perspective chart overlay, a splat
viewer mockup, and a second normal-like view down a bend. The curve image
helps check that tread and shoulder detail follow chainage. The chart
overlay suggests useful divisions between paired treads, loose center,
coarse shoulders and the rocky bank. The normal-like views help judge the
directional grain of tread and angular facets. The grayscale and false-color
views are candidate annotation layers. The mockup's splat counter is part
of its image, with no accompanying point data or measured count.

**Export a metric layout for the Neon UV workflow.** Give Gemini the cooked
chart, cropped references and an orthographic projection of the exact bend.
Export scale, orientation, region masks, texel density and seam padding.
Ask for editable tire paths, loose gravel, exposed cuts, ditch, larger
stones and foliage masks. Keep distant scenery, plants and cast shadows
out of surface tiles. Use separately joined charts for steep bank faces.
Store source, chart revision, color space, channel roles, and approvals
with the material. Artists can supply the same inputs with a brush,
procedural templates or owned scans. [Gemini image editing](https://ai.google.dev/gemini-api/docs/image-generation)

**Bake the actual material from the chart.** Fit MatSynth color and grain to
approved albedo through the masked UV-print gate. Fit Gaussian relief to
surveyed or authored height sections and a calibration patch of known
dimensions. Calibrated multi-view captures can contribute additional depth.
Normal-to-height integration requires a known frame, scale and anchors.
Derive tangent normals from verified metric relief in the final basis.
Keep roughness linear and fit its response independently. Check reprojection,
height and gradient on held-out patches and relight at a new camera and
light direction. Then render the same surface with field-driven wetness
and compaction. [MatSynth UV import](../../crates/foreplay-render/src/rays_house/causal_matsynth/uv_print.rs) ·
[glTF material conventions](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#material-normaltexture)

## Water, Flora and contact

- **Water and wetness.** Route rainfall down the actual crown and ditch
  to a verified outlet, culvert, or intentional basin. Account for each
  transfer once against the shared catchment. Keep saturation, liquid
  film or pooling, snow and ice distinct in `WorldField`. The rut can stay
  wet after the crown dries because its depth, exposure and drainage differ.
  At the Fernbank ford, preserve the authored roadbed and query Neptune's
  shared depth and current for drag and submersion. At a bridge, keep the
  deck and underpass wetness isolated. Use the inlet watershed and garage
  climate tests as starting fixtures. Gate rainbow mist on displaced
  water, directional sunlight and viewing geometry through the existing
  spray controls. [Oxide watershed](../../crates/foreplay-player/src/oxide_mst_view/watershed.rs) ·
  [PR #4 ford handoff](https://github.com/xirtus/Foreplay/pull/4#issuecomment-7870995464)
- **Flora and aggregate.** Reuse seeded roadside scatter and turn the
  cooked disturbance, shade, slope, compaction and moisture into Flora
  habitat weights. Preserve protected roots and crowns outside the
  disturbance. Put weeds in stable cracks and shoulders, coarse gravel
  near the worn edge, leaf litter in sheltered pockets and wetland plants
  near damp banks. Seat stones and roots against cooked support and keep
  their anchors stable when a different reach changes.
  [Roadside ecology](../../crates/foreplay-terrain/src/roadside.rs) ·
  [Flora](../../crates/foreplay-flora/src/lib.rs)
- **Response cards and Continuum.** Assign each zone a calibrated card or
  blend and evaluate local grip over the solved contact footprint before
  integrating force. Conserve normal load and deposited slip work. Separate
  fine roughness and material grip from the contact height that moves the
  suspension. Compare center, Gaussian and dense contact sampling. On
  deformable materials, use bounded work to drive compaction, new ruts and
  moved sediment through Continuum. Commit geometry with matching
  collision, visual and water revisions. The host owns persistent state.
  Audio, particles, vehicles and characters read it. The route tangent can
  feed AI or optional steering assist with manual override through a
  separate controller. [Field state](../../crates/foreplay-core/src/causal_field.rs) ·
  [Continuum](../../crates/foreplay-render/src/continuum.rs)

## First build and agent handoff

### Run the tool

In the Studio 3D viewport or Worldcraft's **Splines & Paths** workspace,
activate **Road**. Frame the terrain, place points, choose the material
and left and right edges, and use **Preview** to inspect the tread and
shoulder profiles. **Commit** saves the road and a bound terrain tile
through the scene command bus. Reopen the saved scene in the native
Foreplay player to load the same terrain product as visible geometry
and a Rapier support mesh. For an explicit T, choose a through road, snap
the branch's last knot and inspect the pinned grade before committing.
The first version supports one roughly orthogonal at-grade T per shared
tile, or multiple independent corridors with disjoint ownership.

Agents use `cargo run -p foreplay-harness -- mcp-stdio`. In the
writable workspace, `tools/list` advertises
`foreplay/road_create`, `foreplay/road_update`, `foreplay/road_list`,
`foreplay/road_cook` and `foreplay/road_remove`. The same names work as
direct JSON-RPC methods. A road specification accepts `points_m` in
world XYZ and optional material, edge, width, shoulder, apron and seed
controls. Bind a base terrain tile using `width`, `height`,
`origin_xz_m`, `cell_size_m` and row-major `heights_m`.
Pass `junction` on branch creation with the through node ID,
`position_xz_m` and `pinned_height_m`. The branch inherits the through
road's terrain when its request leaves terrain unspecified. Use
`foreplay/road_cook` to inspect station samples or preview a draft
without changing the scene. Optional outputs include the shared mesh,
seated roadside anchors and an open-boundary rain equilibrium preview
on the actual cooked profile. `foreplay/export_fscn` exports the session
for the editor or player.

Use `foreplay/road_crossing_create` for a deck with explicit endpoints
and thickness, or for a ford bound to an existing bed. The cooker checks
approach grade, deck clearance and conflicts with graded support.
`foreplay/road_crossing_probe` returns the first deck or bed support
below each probe. Ford depth and current come from the scene's water
owner. End approach grading outside the ford so it preserves that bed.

Use `foreplay/road_evolve` to preview or commit a road-surface checkpoint.
It accepts fixed rainfall steps, solved slip-work samples and explicit
outlet anchors. An outlet can hand off to a named cell of an owned Neptune
grid, with both owners saved in one undoable transaction. Inspect the
rain mass, accepted transfer, queued remainder, and changed support
heights before committing. The native player restores the saved wetness,
rut geometry, support and Neptune cell depths. Current saved checkpoints
attach to one road per terrain tile. Through the harness, `reset: true`
with `commit: true` and no events clears the checkpoint as an undoable
edit before spline or base-terrain changes.

### Build contract

**First deliverable.** In the Foreplay editor, draw or import the Timber
Camp bend, drag a knot or adjust a shoulder, inspect the grade and
clearance preview, then commit and drive the result. Save and reopen the
scene with the same road, support surface and planted verge. Undo or delete
through the same command system. Publish a matched replay and the profile,
support and placement overlays in Project Review.

The coordinator records a named baseline from the active Oxide prototype
and publishes a small Foreplay-owned fixture with a typed boundary. Freeze
the authored points, optional junction links, signed station coordinates,
support shape and IDs, chart and mask fields, and versioned outputs for
that first fixture. Include the terrain input revision, dirty tiles and
typed validation failures. The editor and material agents can begin
against the fixture while the terrain integration is in flight.

| Parallel work package | Ownership and first proof |
| --- | --- |
| **Terrain and wheel support** | Own the common cook in [foreplay-terrain](../../crates/foreplay-terrain/src/roads.rs) and the [Oxide consumer](../../crates/foreplay-player/src/oxide_mst_view/mrsdaisy_road.rs). Bring the variable center and local detail patch into a deterministic CPU product. Show watertight seams, actual wheel support through the center saddle and rut lip, and the existing approach and turnout clearances. |
| **IR and editor** | Own the authored entity, undoable [EditorCommand](../../crates/foreplay-ir/src/lib.rs), and scene-level drawing, snapping and previews that reuse the [terrain graph controls](../../crates/foreplay-editor/src/worldcraft/terrain_graph_panel.rs). Prove draft cancel, one real scene commit, edit, failed or stale cook recovery, undo and save/reopen. |
| **MatSynth and roadside** | Own the metric-chart consumers in [MatSynth](../../crates/foreplay-render/src/rays_house/causal_matsynth.rs), [roadside placement](../../crates/foreplay-terrain/src/roadside.rs) and [Flora](../../crates/foreplay-flora/src/lib.rs). Prove seams, exact material-blend endpoints, different grain coverage in the center and shoulders, stable seeds and clearance overlaps. Produce a matched clay and finished capture. |
| **Coordinator and independent verification** | Own the shared fixture and final integration. Verify geometry and collision agreement, stable ownership, unchanged terrain outside the apron, restored state after undo and the controlled wheel trace. Extend the [terrain verifier](../../crates/foreplay-verifier/tests/terrain_convergence_verifier.rs) and reuse Oxide's playable checks. |

Bring connected water and wear into the next delivery on the same road.
Integrate one T-junction and one approved Fernbank crossing after the
Timber Camp edit-and-drive path. Use those fixtures to exercise stitching
and separate support ownership before expanding to automatic structures or
interchange formats.

## Build waves and acceptance

Choose a **60–100 m reach** of the filmed Timber Camp survey with a bend,
tread-to-shoulder transitions and a verified outlet. Record the current
Oxide run and shared analytic cooker as baselines. Use the fixture
tolerances as initial engine targets and refine them with the test data.

| Wave | Owners and exit evidence |
| --- | --- |
| **1. Physical Timber Camp patch** | Terrain and physics migrate the Oxide detail prototype to common local support and field bindings. Verify the metric rut at rotated alignments, preserve the existing centerline check, measure tile and terrain seams, and record dynamic contact through the groove, lip and center saddles. Compare the varied center, shaped shoulders and fractured aggregate to the team's baseline on the short crop. Require identical geometry digests for identical inputs. |
| **2. Draw the road** | IR and editor deliver the preview and undoable transaction. MatSynth and Flora can work in parallel once chart and support IDs are fixed. Check edit, undo, save and reload, deletion, a failed fit and terrain unchanged outside the footprint. Capture uniform-albedo grazing light, approved materials and Flora placement from matched walking, cockpit and chase cameras. |
| **3. Water and wear** | Field, physics and Neptune deliver one connected outlet and a bounded wear region. Compare dry, rainy, drying and freeze–thaw replays. Account for rain, transfer, storage, evaporation and export, targeting at most 1% unaccounted input for the instrumented rain pulse. Require the same accepted revisions and replay digest on host and clients, including a cold-cache run. |
| **4. Reuse in Fernbank** | Integrate the ford and a stacked bridge control from the same schema. Preserve the crossing height and Triton's shared water queries. Profile cook latency, p95 frame cost, and resident bytes at fixed settings on Apple Metal and a Steam Deck-class target before making fine relief a default. Keep Track H behavior intact. [PR #4 water follow-up](https://github.com/xirtus/Foreplay/pull/4#issuecomment-7871250801) |

The verifier owns reference surfaces and replay inputs. Publish
same-camera images, measured and reconstructed profiles, contact traces,
cut/fill and drainage overlays, and target-device budgets in Project
Review. [PR #4 corridor proposal](https://github.com/xirtus/Foreplay/pull/4#issuecomment-7870878162)

## Paved roads, highways and freeways

Extend the authored corridor with **lane sections** independent of the
material. A section has persistent lane IDs, width and crossfall profiles,
travel direction, and incoming and outgoing links. Store boundary roles
such as opposing traffic, same-direction lanes, shoulder, gore and median.
A game-world marking preset draws from those roles. The agent edits the
lane topology, then the harness can return both the driven lane graph and
the marking and roadside output from the same accepted corridor revision.
[ASAM lane and marking reference](https://publications.pages.asam.net/standards/ASAM_OpenDRIVE/ASAM_OpenDRIVE_Specification/v1.9.0/specification/11_lanes/11_09_lane_road_markings.html)

| Preset | Geometry and gameplay |
| --- | --- |
| **Two-lane rural paved** | One lane each way on a shared crown. Author passing versus no-passing sections, white shoulder lines, narrow shoulders, turnouts and culvert approaches. The U.S.-style game preset uses yellow to separate opposing flows. |
| **Town streets** | Start from the two-lane preset and add parking or turn lanes, curbs, crossings and stop lines. Put optional speed humps and raised tables on explicit authored stations with clearance for intersections and nearby structures. |
| **Divided highway** | Two carriageways with independent grade, banking and drainage. Use same-direction lane lines, a median or barrier, shoulders, and authored turn or merge pockets. Let each lane link define legal AI transitions. |
| **Freeway** | Add lane drop and merge sections, acceleration and deceleration lanes, exit gores, and separate ramp, bridge and at-grade support IDs. Carry dashed line phasing, signage, guardrails and lighting through tiles and ramps. Track the increased draw, collider and streaming budgets on a long test loop. |

The [Causeway diamond interchange](causeway-interchange.md) implements both
divided families with four directed ramps, an independent overpass and a
native Rainline driving fixture. Agents can inspect the cooked layout and
sample each crossing level through `foreplay/road_plan_interchange`.

Use the [FHWA pavement marking diagrams](https://mutcd.fhwa.dot.gov/pdfs/11th_Editionr1/part3r1.pdf#page=4)
and [same-direction striping examples](https://mutcd.fhwa.dot.gov/pdfs/11th_Editionr1/part3r1.pdf#page=10)
as visual references for this U.S.-style preset. Keep marking styles,
units and appearance configurable per game world.

- **Paint and road signs.** Cook lines and arrows in the road's named lane
  boundary coordinates, with dash phase anchored to the persistent reach.
  Sample the same surface that renders the road and use a decal bias or
  material mask so paint stays seated at different LODs. Add separate
  wear and wet response. Supply the semantic boundary permissions directly
  to agent routing and traffic.
- **Reflectors and rumble cues.** Use a seeded and station-aligned prop
  pass for raised pavement markers, posts and signs. Model marker return
  from the headlight and viewer directions with a retroreflective response
  so it appears strongest from the illuminated vehicle. Use fine repeating
  support relief plus acoustic/tire cues for rumble strips, with a
  distance-stable representation. These are distinct authoring options.
- **Speed humps and tables.** Cook their signed physical profile into the
  shared support, with bounded ramps and a matching surface marking.
  The editor previews wheel paths and the harness returns heights, slopes
  and a named support ID. At each fixture, verify the rise and fall in
  wheel travel with slow and faster repeatable approaches.

### First paved fixture on Fernbank

Use the existing Fernbank river-mouth bridge approach as the first paved
fixture. Start on the coastal bend, carry the road across one bridge abutment
and continue far enough to show the far approach. Add a short section of the
east switchback as a separate cut-and-fill control. The coastal reach already
has a repeatable drive and underwater clearance probes. SupraSurfer's Rosewater
loop and marina spur provide a working design reference. They fit center and
edge terrain samples, smooth grades, cook crown and swells into section arrays,
and build matching shoulder skirts. Oxide provides the exact shared triangle
sampler, measured shoulder variation, seam checks and per-wheel traces.
Use Rosewater for alignment and section design and Oxide's support convention
for the final surface. Refit against Fernbank's anchors and terrain, including
the river clearance. [Rosewater section builder](../../../../suprasurfer/src/drive/road.js)
· [Rosewater drive verification](../../../../suprasurfer/tools/drive-mechanics.mjs)

The Rosewater verifier at `0a07338` passed on the 863 m loop and 80 m spur.
It found zero ground pokes across the sampled pavement and kept the Jeep on
tarmac for all 75 seconds and 334 m of its driven segment. The donor's longitudinal
envelope mainly raises the road over terrain. Fernbank needs explicit cut and
fill where the route enters a rock slope. Use exact mesh triangles for wheel
queries, including seams through bank changes, and expose per-wheel wet grip
and roughness from the cooked contact and Neptune wetness fields. Rosewater's
metre-phased worn markings are a presentation reference. Its wet test uses a
global toggle, so the Fernbank fixture should prove local drainage with both
dry and wet wheel contacts in the same pass.

The current Fernbank coast mesh extrudes a fixed-width quad with equal edge
heights per station and adds a uniform 0.14 m lift. Ground underneath uses the
spine height minus 0.12 m through the paved width. This yields a nominal 0.26 m
offset between visible pavement and terrain support on an ordinary stretch.
The river bridge already has a dedicated deck query. Replace the at-grade
split on the first
fixture. Fit the existing horizontal and vertical survey through the bridge
pins, then cook one paved support per layer for draws, wheel contacts, road
paint and drainage. Preserve the bed and the bridge's separate deck authority.
[Native ribbon](../../crates/foreplay-player/src/bin/fernbank_island/arch_mesh.rs)
· [Native terrain grade](../../crates/foreplay-player/src/bin/fernbank_island/world_gen.rs)
· [Oxide common support convention](../../crates/foreplay-terrain/src/roads/support.rs)

| Scale | Details to cook | How to tell whether it works |
| --- | --- | --- |
| **Route** | Fit vertical crest and sag curves through endpoints and crossing pins. Transition from two-sided crown to a single banked section through the bend. Fit uphill cut and retaining walls separately from downhill fill, a tapered shoulder and rock placements. | Plot elevation, grade, curvature, crossfall and cut/fill by station. Drive the bend at two speeds and measure left/right wheel load and chassis clearance. |
| **Wheel and road edge** | Sample a rounded crown, shoulder breaks, a gutter, a shallow patch settlement, a restrained bridge joint and optional locally surveyed edge failures. Keep driveable geometry coherent across pavement, shoulder and abutment. | Export cross-sections at the crown, crown-to-bank transition, gutter inlet and both sides of the joint. Start the dry fixture with a 2% lane crossfall, about 7 cm of drop across a 3.5 m lane. Verify that cooked, visible and contact surfaces agree within 1 mm at the control probes. These are in-engine fixture targets. |
| **Material** | Use metre-scaled MatSynth albedo, normal, roughness and cavity for aggregate, tar repair, edge chips and scuffed paint. Use sparse finite Gaussian patches for measured settlement and localized wetting. Split fine grit into normal/roughness detail and reserve physical support for features that resolve at wheel scale. | Compare low grazing-light and uniform-albedo frames and sweep the camera across terrain LODs. Ground the paint and markers on the profile. Verify finer grain stays stable at speed and does not displace wheel contacts. |
| **Water and verge** | Use the same surface gradients for overland flow. Give the inland ditch and coastal gutter named downstream receivers. Seed chipped gravel, hardy grass and moss along clearances and moisture transitions. | Replay the same rain pulse twice. Verify flow directions match the cooked elevations, the water ledger closes and the deck drains without injecting water into the ford or raising its bed. |

Use distance along the road `s` and signed lateral distance `u`, in meters.
At each station combine the surveyed center height `z(s)`, a crown with a
rounded peak, and the bank grade `tan(bank(s)) * u`. Fade the crown to zero as
the turn reaches full bank. Evaluate patch settlement, joint lips and gutters
in the same coordinates, with explicit support widths and bounds on their
slopes. Keep the existing authored road's parabolic crown and bank evaluator
as a starting point. Solve the left and right shoulders independently from the
adjacent terrain profiles, then generate the mesh and the wheel-query triangles
from those same knots. [Authored profile sampler](../../crates/foreplay-terrain/src/roads/authored.rs)

Publish matched cockpit, chase and low roadside captures in dry daylight,
rain and headlight illumination. Include wetness, both tire traces, and
closure error on elevation and dash phase where the loop joins. Test a passing
zone and headlight response on the saved coastal fixture. Use a separate town
control for a marked speed hump with measurable rise and fall. Then add a
divided-road plus ramp fixture with one merge, one exit, and one stacked
crossing. Profile resident bytes, cook latency and frame time before expanding
to a large network.

### Combined sandbox project

The local Island Assembly project uses the `fpkit` sandbox template and its
`Game.fpproject` launcher. It starts with the existing native SupraSurfer
Island layout and Oxide character survival. Assemble existing rocks, foliage,
materials, props, vehicles and effects through shared engine systems. Use the
[Foreplay IR starter](../FOREPLAY_GAME_STARTER.md) conventions when exposing
the island scene for editor and MCP authoring. Use Fernbank's crossing and
waterfall captures, Oxide's rock and road evidence, and Rosewater's road
replay as regression fixtures.

| Source | Role and candidate version |
| --- | --- |
| **Native SupraSurfer Island** | Use the existing layout, marine route, coastal terrain, props and gameplay adapters from `foreplay-showcase`. Triton's `6afd225` checkout includes further hull and wake contact fixes, on the Neptune `v0.4.2` tag. Verify the island's selected rendering path and ship-compatible assets when binding it to the editable project. |
| **Oxide and the road tool** | Reuse the installed Oxide `d2a367d` state layer and the verified local Foreplay road corridor, rock and scatter work. The road tool, wheel proofs and native Fernbank edits are in the shared checkout, so record their actual diff or landed commit alongside the engine pin. |
| **Neptune** | The native Fernbank integration currently runs `v0.3.0` at `0d57c009`. The merged project line `08a302b` pins `v0.4.2` at `29948133`. The candidate `33c80a93` whitecap pass from PR #17 needs the combined route replay with crossings, splash, runoff and wetness before making it the project pin. |
| **MatSynth, Flora and Rays House** | The local environment work and the merged in-engine Flora/MatSynth line use different library pins, `c78940fd` and `daf0bd23`. Choose one ABI for the assembly and compare the existing cliff and shoulder recipes on it. Verify the selected GPU backend and the presented image. Fernbank's Rays House proving ground is a separate render path from its interactive island image. |

Keep the selected source commits, cook settings and asset hashes with the
project. The current starter resolves the main scene but needs live bindings
for the full island world, water, vehicle and renderer capabilities. Verify
which systems run through rendered frames and contact, flow and replay receipts.

Use one small island valley for the first assembled route. A paved bend leads
over a bridge around a Neptune-fed waterfall, a gravel spur leads to an
Alpine-style ford, and rain connects the road outlets to the water owner.
The finished route uses one cooked terrain per layer for ground contact, road
rendering, authored crossing queries and Flora placement. MatSynth appearance
and Causal Field tire response use the accepted surface revision. Validate
save/reload and replay in the stock player before bringing in more activities
or expanding the map.

### XVerse authoring and travel

Use XVerse's versioned world recipe as an authoring input for one arrival area.
Its scene data already names the seed, spawn, elevation stamps, forest rules,
asset IDs, placed models and portal destinations. Its architecture tooling can
reroll a district while retaining reviewed or pinned lots. Those patterns fit
an agent assembling a landing and coastal road approach from existing assets.
[XVerse world schema](../../../../j3games/xverse/src/model.js)
· [Scoped architecture edits](../../../../j3games/xverse/src/architecture/authoring.js)

The existing Contour Island recipe validates with 14 sites, 17 road routes,
two destinations, and zero embedded GLBs. Use it as a schema fixture. Then
adapt the placement recipe for SupraSurfer Island's existing `harbor` spawn,
dock, garage and short road approach. Resolve existing Foreplay asset keys
and write placements and arrival metadata through an undoable IR edit.
Reopen the saved scene and verify asset keys, transforms, road contact and
destination bindings. Refit the approach once and check that pinned lots stay
fixed. The XVerse GLB exporter remains available for approved static geometry.
Foreplay continues to own terrain, collision, Neptune water, Flora and Causal
Field. [Contour Island recipe](../../../../j3games/xverse/templates/contour-island/world.json)
· [GLB exporter](../../../../j3games/xverse/src/export-glb.js)

Use the XVerse station directory and return-trip model as a later optional
launcher layer for separately hosted experiences. Its listings and travel
tickets describe destinations. Inventory and session persistence stay owned
by the game until an explicit interoperable contract is implemented.
[XVerse world connections](../../../../j3games/xverse/docs/WORLD_CONNECTIONS.md)

The reviewed local XVerse tree is based on `1e31c5d`. Remote default HEAD
was `f04cbb3` when checked. The seven local model, settlement, terrain,
traversal and architecture suites passed 49 checks. The broader
browser-dependent fixtures require the missing local Three.js vendor build
before a full integration claim.

### Terrain realism benchmark

Use Epic's Electric Dreams close-range scene as a visual reference for how
large cliffs, a creek bed, art-directed rock assemblies and groundcover read
together. Its PCG workflow places authored assemblies using spatial rules and
preserves their internal hierarchy. Unreal Landscape divides terrain into
components for rendering, visibility and collision. Nanite supplies detail
streaming and can use material displacement. Study how these layers work
together, including their signal at walking distance, before choosing a
Foreplay build method. [Electric Dreams sample](https://dev.epicgames.com/documentation/en-us/unreal-engine/electric-dreams-environment-in-unreal-engine)
· [Electric Dreams PCG](https://dev.epicgames.com/documentation/en-us/unreal-engine/procedural-content-generation-in-electric-dreams)
· [Landscape components](https://dev.epicgames.com/documentation/en-us/unreal-engine/landscape-technical-guide-in-unreal-engine)
· [Nanite Landscape](https://dev.epicgames.com/documentation/en-us/unreal-engine/using-nanite-with-landscapes-in-unreal-engine)

Extend the XVerse-style recipe from asset placement to feature authoring.
An editor or MCP agent sketches a ridgeline, stream and outlet, cliff and
waterfall lip, road alignment, and stable building pads. Give each feature
an ID, elevation or slope constraints as appropriate, and an editable
footprint. Pin the bridge abutments, the surveyed ford bed and the approved
arrival lots. A reroll can change one slope unit or catchment with a preview
of affected areas and downstream outlets before anyone commits it.

| Scale | Assembly approach |
| --- | --- |
| **Watershed and silhouette** | Build continuous ridge and stream networks. Start from Foreplay's warped ridged mountain or stream-power uplift solver for the relevant scale. Route runoff towards the authored outlets, with intentional lakes and pools marked explicitly. Use stable divides, valleys and the coastal outline before adding surface grain. |
| **Rock face and road cut** | Warp band-limited noise along bedding and joints. Use the same hardness and fracture orientations for hydraulic erosion, ledges and talus, then seat existing outcrops by slope and deposition. Add Cliff27D skirts or existing 3D rock where a single heightfield cannot represent the silhouette. Grade the road with asymmetric cuts and fill. Weather the exposed slopes while preserving the authored crown. |
| **Ground, plants and water** | Derive surface masks from slope, exposure, concavity, drainage and available soil. MatSynth uses those for mineral color, roughness, cavity and millimetre-scale normals. Flora uses them to place the existing vegetation, scree and moss. Neptune owns live flow and depth. Causal Field Gaussians express bounded local changes such as wet seams, wheel wear and spray. Bake broad visibility and contact occlusion so existing materials still respond to local light and wetness. |

Foreplay already implements [mountain synthesis, erosion and post-road weathering](../../crates/foreplay-terrain/src/erosion.rs)
and [stratified cliff geometry](../../crates/foreplay-terrain/src/cliffs.rs).
The island work is to feed the same accepted cooked surface and masks to the
native render mesh, gameplay queries, roadside rules and Neptune outlets.
Publish actual collision for any added overhang inside a traversable area.
[Stream-power terrain synthesis](https://onlinelibrary.wiley.com/doi/abs/10.1111/cgf.12820)

Houdini provides a useful authoring reference for local masks, erosion stacks
and separate outputs for sediment, debris and flow. In Foreplay, the local
footprint says where to work, the pin mask protects reviewed surfaces, and the
outlet check evaluates downhill connectivity on the accepted heightfield.
Keep influence in its own layer so the editor can show which areas a recook is
allowed to change. Use the existing procedural strata, hydraulic transport
and vector tools inside that reach. [SideFX erosion stacks](https://www.sidefx.com/docs/houdini/heightfields/erosion.html)
· [SideFX feature masking](https://www.sidefx.com/docs/houdini/heightfields/masking.html)
· [SideFX terrain layers](https://www.sidefx.com/docs/houdini/heightfields/texturelayers.html)

`foreplay/terrain_preview` reads a source tile and feature recipe and returns
accepted displacement, added grade, named outlet evidence, sample probes and
ownership conflicts. `foreplay/terrain_commit` stores the recipe, immutable
source and baked tile in one undoable scene edit. It can accept a finite,
row-major residual in meters on the exact source grid, including a signed
height difference from an offline Houdini pass or a learned model. The same
constraints apply to each proposal. A saved standalone tile opens through
normal native scene loading and supplies one draw-and-support mesh. An
overlapping approved road tile must already agree with the accepted binding
or be explicitly refit as its own edit.

Test two different meanings of diffusion. **Numerical diffusion** can blend
between constrained features and smooth low-amplitude surface noise while
limiting flow across bedding boundaries and ridge crests. Start with
Foreplay's existing vector Poisson reshape for the deterministic edit control.
Use its wavelet upscaler as a separate comparison for fine relief.
**Learned terrain
diffusion** can propose an elevation residual for a selected unpinned
slope from a ridge, channel and geology sketch. Try it offline. Clamp the
proposal's displacement and slope, fall it to zero at the footprint boundary
and pinned features, then recompute drainage and reject anything that diverts
a protected outlet or introduces an unintended sink. Save the accepted
height data and cook settings so future builds can reopen the same surface.
[Foreplay vector reshape](../../crates/foreplay-terrain/src/vector.rs)
· [Foreplay wavelet upscaler](../../crates/foreplay-terrain/src/moonshots.rs)
· [Feature-constrained numerical diffusion](https://onlinelibrary.wiley.com/doi/10.1111/j.1467-8659.2010.01806.x)
· [Learned terrain authoring with feature sketches](https://onlinelibrary.wiley.com/doi/full/10.1111/cgf.14941)

Use one existing Island Assembly reach with a road bend, rock cut, visible
ridge, waterfall, and downstream bridge or ford. Compare the current scene,
constrained terrain with erosion, and that same cook plus a learned residual.
Reuse the existing environment assets and match viewpoint, exposure, weather
and resolution. Check silhouette and rock scale from walking and driving
cameras, cross-sections and repeat wheel traces, channel and outlet continuity,
one rain pulse and water balance, and locked terrain after a local recook.
Record p95 CPU and GPU frame time, peak residency, local edit-and-cook time,
and visible terrain seams. For the head-to-head, also render equivalent scene
inputs in Unreal on the same hardware and budget. Evaluate the workflow on a
matched edit and the result on a matched walk and drive. Report any wins per
metric alongside the measurements that still favor the reference.

#### Reproduce the Foreplay fixture

```sh
cargo run --offline --locked -p foreplay-player --bin fernbank_island -- \
  --terrain-benchmark /tmp/foreplay-terrain-benchmark
python3 scripts/verify_terrain_benchmark.py --paired-dir /tmp/foreplay-terrain-benchmark
cargo run --offline --locked -p foreplay-player --bin fernbank_island -- \
  --terrain-recipe /tmp/foreplay-terrain-benchmark/escarpment.fscn
```

The runner writes identical-camera escarpment and switchback roadside views,
crossing wheel loads, protected probes, a local Neptune mass ledger and the
actual downhill outlet witness. `terrain-request.json` contains a ready-to-use
request for both MCP tools. `escarpment.fscn` holds the accepted binding and can
also be loaded as one isolated collision-and-draw tile in the stock player.
The native island reads the saved relief over its analytic base and checks
its road, channel, bridge and ford control samples. The separately packaged
SupraSurfer Island showcase still needs a scene-host adapter for this binding.

The paired OBJ files and JSON metadata carry identical indexed sample
topology in Y-up meters. Use the grid origin and pitch to transfer an aligned
height delta back from another tool. On a Z-up centimeter import, apply and
record the axis and unit conversion once, then compare the same sample knots.
The paired native evidence measures a local closed-grid rain pulse, and its
outlet check measures a separate downhill path. Head-to-head Unreal or
Houdini runs, measured GPU percentiles and learned model quality remain
separate benchmarks. [Captured results](foreplay-road-tool-review.html#terrain-benchmark)

#### Timber Camp presentation target

Use mounted Oxide's Timber Camp and waterfall for the visual review. Its
forest, rock strata, imported anchors and shoreline already give the intended
material and landscape scale. Keep the smaller standalone Fernbank scene as
the repeatable terrain, bridge and ford mechanics fixture. Sample Oxide's
native ground into the authoring tile with the exact world origin and pitch,
and keep support on placed rocks, decks, props and buildings separately typed.
When applying accepted relief to the mounted level, rebuild the matching local
draw and contact geometry and rerun the fixed-camera and wheel checks before
publishing a visual comparison. [Oxide environment reference](../ports/fernbank/oxide-mst-environment-art.md)

```sh
cargo run --offline --locked -p foreplay-player --bin foreplay-player -- \
  --oxide-export-terrain /tmp/foreplay-oxide-terrain
```

Use the resulting meadow source as `RoadTerrain` input. The demonstrated
MCP run cropped an 81 × 81 window at XZ `(27.0, 118.5)` m without resampling.
It placed a small ridge with a protected pad on the existing ground and
reopened the accepted tile in the stock player. The mounted Oxide capture is
the presentation benchmark, and its active scene still uses the mounted terrain.
[Oxide captures and source proof](foreplay-road-tool-review.html#oxide-visual-target)

## Moonshots

| Experiment | Controlled comparison |
| --- | --- |
| **Traffic writes the next road.** Use wheel work and weather to create persistent ruts, washboard, sediment fans and regrowth. A rut can change where the next storm flows. | Compare with static and compaction-only roads under the same traffic and weather. Measure sediment accounting and held-out wheel traces before expanding past the test reach. |
| **Capture a road and edit its physical defects.** Fit relightable materials and signed Gaussian patches from calibrated views, then let artists edit a particular groove or slump. | Bench against procedural support at equal asset bytes and frame time using independent profiles, a held-out light and wheel data. |
| **Design by ride.** Let an author set a target ride with a firm tread, progressive shoulder and chosen amount of vertical feedback. Search cross-section and aggregate parameters inside grade and drainage constraints. | Compare a designer-tuned road against the fitted road with identical inputs and a held-out vehicle or tire, with steering assist off. Measure ride, grip transitions and driver recovery. |
| **Bake directional road lighting.** Store stable visibility around cuts, rocks and road relief with the cooked surface. Wetness, moving shadows and vehicle lamps can respond at runtime. | Compare a conventional bake and a ray-traced reference under held-out sun and lamp angles at matched GPU budgets. Check contact shadows after local edits and wet glints around banks and puddles. |
