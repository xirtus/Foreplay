# Persona regional secondary motion

Foreplay Player and Persona Studio's **Preview clip** use the same post-skin inertial follow-through for a Persona's breast and glute regions. Polyamour attaches joint pivots and sparse vertex weights to a copy of the source GLB. SuperPersona validates the profile and pins the resulting asset through the existing character document. Persona Studio's source and portable scene exchange can carry that same GLB into a Player scene.

## Author and play a profile

Identify the joint node, drawable node and primitive in the source glTF. Vertex indices refer to the original POSITION accessor. Fit the pivot in the joint's local directions, using metres. Use a falloff that reaches zero at the attachment boundary. Give seam duplicates the same weights across every primitive that shares the seam. A region can target several surfaces, including a fitted garment with an explicitly authored mask.

```json
{
  "version": 1,
  "regions": [{
    "id": "glute_left",
    "anchor_node": 15,
    "anchor_offset_m": [-0.10, 0.0, -0.06],
    "frequency_hz": [5.0, 4.0, 6.0],
    "damping_ratio": [0.5, 0.4, 0.6],
    "max_offset_m": 0.025,
    "targets": [{
      "node": 20,
      "primitive": 0,
      "weights": [
        {"vertex": 201, "weight": 1.0},
        {"vertex": 202, "weight": 0.45}
      ]
    }]
  }]
}
```

Replace the example indices and parameters with ones for the authored source. The four IDs are `breast_left`, `breast_right`, `glute_left`, and `glute_right`. Response settings use source glTF scene axes, with frequencies from 0.5 to 30 Hz and damping ratios from 0.05 to 4. Set a positive displacement limit up to 0.25 m. A vertex's combined weight across regions can be at most one.

```sh
cargo run -p foreplay-polyamour --bin persona-sculpt -- tissue-attach Source.glb Profile.json Cast/Hero.glb
cargo run -p foreplay-polyamour --bin persona-sculpt -- tissue-inspect Cast/Hero.glb
cargo run -p super-persona -- create-character Cast/Hero.persona.json Cast/Hero.glb persona "Hero with regional motion"
```

The attach command requires a new output path and preserves the GLB binary chunk. It stores the profile in the root `extras.foreplay_secondary_motion` field. Use a fresh character document when changing the profile so the source receipt pins the exact weights and rig together.

On the Persona node in the Foreplay scene, point `persona_document` at the document relative to the scene, pin `persona_document_revision = 0` for a new document and set `persona_clip` to a source animation name. Run the scene in Foreplay Player. A non-looping clip holds its final pose while the secondary motion settles. [Portable characters in Player](player-portable-characters.md)

```sh
cargo run -p foreplay-player --bin foreplay-player -- --scene Cast/Scene.fscn --headless --ticks 300
```

In Persona Studio, select the character, choose an **Animation clip** in **Persona Live**, and click **Preview clip**. The viewport uses the Player pose and deformation path, including a bound authored groom. Pause holds the sampled pose. Stop returns to the regular character view. Editing the selected controls or changing the clip ends the current review so a new preview starts from the new values. The review clock is local to Studio. Export keeps the scene's selected clip and applied controls.

## SuperPersona integration

SuperPersona owns publishing, source identity and revision history. Polymour binds authored masks to the source mesh. The shared Persona profile preflight checks that every anchor is a joint in the active scene and every weighted vertex belongs to an active triangle primitive. Polymour also checks the position and index streams during attachment. Player verifies the loaded draw bindings before playback. A failed publish leaves the original GLB and the character document path untouched.

Keep `foreplay_secondary_motion` as the portable profile for both tiers in Studio and Player. Pin the completed profile to the exact source and revalidate its bindings when publishing an edit. Retopology and rig replacement require a fresh binding because the profile references source joint and vertex indices.

Use matching Houdini Vellum and Otis captures to calibrate a close-up tier. Let Vellum supply the compression and contact traces and Otis supply the layered sliding comparison. Keep those captures as versioned test inputs for the Rust runtime, tied to the rig, topology and driver used to create them. Compare body and garment penetration, volume, settle time and total pose/deformation/upload cost against the existing spring path before shipping the close-up tier. [Foreplay discussion and first handoff](https://github.com/xirtus/Foreplay/pull/4#issuecomment-7896818063) · [First playback evidence](https://github.com/xirtus/Foreplay/pull/4#issuecomment-7897078862)

Try the settings interactively in the [Three.js jiggle lab](tissue-jiggle-lab.html): it runs the production spring and tetrahedral kernels in WebAssembly on the calibration block or the real MC Tina breast and glute cages, and exposes bounce, sway, squeeze, pinch, damping, material and cage level. It is a tuning experiment, separate from the recorded native replays.

## Runtime and calibration

Player advances the springs at 120 Hz after scene and physics transform updates. Each spring responds to the combined motion of its source joint and the actor's scene placement. Source joint transforms are sampled on the fixed clock. Scene placements are interpolated between host updates. Residual displacement and velocity follow the current rig axes during turns. Scene draws apply the masked displacement after skinning. A profiled character can respond to scene movement in its rest pose. Teleports, long tick gaps, and discontinuous clip loops reinitialize the affected motion.

Current garment masks move authored surfaces with the selected region. A version 2 profile can also supply a region-local tetrahedral cage, pinned points, barycentric surface bindings and joint-driven contact proxies. The scene property `persona_tissue_quality = "spring"` selects the spring path for a matched comparison. The default `"auto"` uses the authored cage in headless previews and accepts camera-driven quality in Player. Sliding layers and native mask painting remain open. [Optional Houdini reference plan](secondary-motion-research.md)

## Clothed MHR playback check

The Polyamour publish check added four regions to the MHR studio-shorts motion study. It preserved 9,485,424 bytes of binary data and every other GLB JSON field. SuperPersona reopened the resulting source at revision 0 and rejected an unsupported profile version before creating a document.

The native portable playback sampler compared the same 120 Hz simulation with and without the profile. Mesh positions were compared every fourth tick through four seconds.

| Clip | Peak displacement | Maximum changed vertices above 0.1 µm | Residual after settling |
| --- | ---: | ---: | ---: |
| Planted squat | 1.619 mm | 1,592 | <0.003 mm |
| Right reach | 0.223 mm | 280 | <0.003 mm |

The unoptimized pose-and-solver sampler measured 0.498 ms and 1.048 ms p95, respectively, under concurrent build load. The spring-only synthetic probe averaged 0.0047 ms per tick for 128 regions. The difference warrants profiling the pose sampling and transfer in a release build before setting a crowd budget. The cloth-clearance evidence in the original motion study applies to its baseline animation. [MHR motion study](mhr-motion-studies.md)

The controlled MHR start, stop, turn and landing comparison used the same source GLB and clip for a baseline and a four-region profile. With the profile enabled, the shared preview sampled a peak displacement of 13.48 mm and a landing response of 13.11 mm. It returned exactly to the baseline surface after settling. At the peak, paired Metal captures differed at 4,183 pixels with identical indices, UVs, vertex counts and placement. The native Editor fixture exercised the same preview on the pinned project and cleared its transient state on selection change. [Calibration motion driver](mhr-native-starter.md#secondary-motion-calibration-driver)

A second comparison replayed the driver CSV's root translations and rotations on the scene actor with the source clip disabled. Across 181 sampled frames, the response peaked at 6.48 mm during the start, 5.88 mm during the stop, 2.93 mm during the turn, and 12.48 mm around landing. Maximum displacement was 13.48 mm and the settled surface matched the baseline exactly. The Metal images differed at 4,275 pixels at peak displacement, with matching indices, UVs, vertex counts and actor placement. The Player regression also exercises a physics-driven translation on the same tick, 30/60/120 Hz host updates, rotated and nonuniformly scaled actors, and a teleport reset.

The same 181 native Player frames were checked against the original three-part training shorts. The shared glute weights preserved the 4.301 mm baseline clearance floor. A copy that applied the regions to the body alone dropped to 1.215 mm. The shared profile moved the shorts by up to 12.099 mm. All three passes had zero detected mesh crossings and zero garment samples inside the body at the sampled poses. This verifies the authored coupling on the recorded scene driver. Live cloth contact and the full posed garment motion set remain open. [Garment verification](../trajectories/notes/2026-12-21T01-02-40Z_persona_mhr_garment_clearance.md)

The regional normal update now accumulates every face incident to an affected normal in the source triangle order. The clothed fixture required updating 1,268 of 24,033 normals across its four affected draw primitives. The result matched the previous whole-mesh calculation bit for bit and preserved the authored normals elsewhere. The isolated debug CPU probe ran 240 comparisons. The optimized Player frame budget still needs a matched pose, deformation, GPU upload and render measurement.

The local cage study found repeated stock displacement rollbacks under a moving-plane indenter. An exploratory configuration passed three compression directions with zero p99 penetration, exact hard pins and p95 volume drift below 0.61%. Its straight-load shape error was 14.77 mm p95 against the analytical comparator. Use the same driver and cage for the pending licensed Houdini capture before choosing a production preset. [Cage calibration receipts](tissue-calibration-receipt.md)

## Author a close-up cage

Set the profile to version 2 and add `close_up` to each region that has a cage. Supply positively oriented `tetrahedra`, `rest_points_m` in the anchor joint's local metre frame, and `pinned_points` at the attachment. Each entry in `surfaces` maps a GLB node and primitive to source `vertex` selectors. Its `cage` data names the `tetrahedron` and the four convex barycentric `weights` in that tet's corner order. A bound vertex takes its falloff from the existing spring target. Unbound vertices in that region stay with the base skin.

Each contact names mobile `particles` and a `collider`. The anchor joint drives a collider by default. Specify a different `joint_node` for an independently moving garment. The `garment_plane` has `point_m`, `outward`, and `clearance_m` in that joint's local axes. The `body_capsule` has `start_m`, `end_m`, `radius_m`, and `clearance_m`. Store each shape under its collider name, for example `{"garment_plane":{"point_m":[0.15,0,0],"outward":[1,0,0],"clearance_m":0.001}}`. Keep kinematic garment surfaces outside the cage bindings so their own skin drives them.

The close-up diagnostic counts cage rollbacks, rejected updates, and margin violations separately from rendered-surface penetration. A rolled-back cage returns to its skinned targets, which can violate contact if the constraint set is incompatible. A rollback fails the benchmark gate. Version 2 supports the supplied kinematic shapes. Version 3 also supports reciprocal contact on a source-bound garment patch. [Contact experiments](secondary-motion-research.md) · [Jiggle roadmap](jiggle-moonshots.md)

## Run the matched Foreplay comparison

Houdini is optional. The runtime, asset tools, and matched fixture run locally with Rust and Python. Use the analytical pulse and the independent compression reference for first-party calibration. Add Vellum or Otis traces when a licensed host is available to compare against those specific solvers.

```sh
study_dir=$(mktemp -d)
python3 -B scripts/persona_tissue_reference.py fixture "$study_dir/fixture.json"
python3 -B scripts/persona_tissue_reference.py analytic "$study_dir/fixture.json" "$study_dir/analytic.json"
python3 -B scripts/cook_persona_tissue_benchmark.py "$study_dir/fixture.json" "$study_dir/cook"
cargo run --release -p foreplay-polyamour --bin persona-sculpt -- tissue-attach \
  "$study_dir/cook/matched-source.glb" "$study_dir/cook/close-up.json" "$study_dir/cook/matched-profiled.glb"
cargo run --release -p foreplay-player --bin persona_tissue_benchmark -- \
  "$study_dir/fixture.json" "$study_dir/cook/matched-profiled.glb" "$study_dir/native"
python3 -B scripts/persona_tissue_reference.py compare \
  "$study_dir/fixture.json" "$study_dir/native/tetrahedral.json" "$study_dir/tetrahedral-metrics.json" \
  --reference "$study_dir/analytic.json" --require-fixture-gates
python3 -B scripts/persona_tissue_reference.py compare \
  "$study_dir/fixture.json" "$study_dir/native/spring.json" "$study_dir/spring-metrics.json"
```

Both solver passes read the same GLB and driver. The benchmark times CPU pose and solve separately from skinning, cage transfer, and draw preparation. It excludes GPU rendering and upload. The generated cage has nine points and 12 tets. Use larger cages, several characters, and a production clothed rig for release budgets. [Matched Houdini capture and comparison](secondary-motion-capture.md)

### Matched playback result on Apple M5

The 481-frame matched fixture used nine cage points, 12 tetrahedra and a panel driven to 20% compression. Both passes used the same pinned GLB and full motion track. The optimized portable CPU probe linked against the existing workspace libraries.

| Measure | Spring | Close-up tetrahedral |
| --- | ---: | ---: |
| p99 garment penetration | 24.000 mm | 0.000 mm |
| Lateral bulge during compression | 0.000 mm | 24.270 mm |
| p95 whole-cage volume drift | <0.001% | 1.493% |
| Pin error | <0.001 mm | <0.001 mm |
| Pose and solve p95 per tick | 0.0030 ms | 0.0083 ms |
| CPU draw preparation p95 | 0.0091 ms | 0.0056 ms |

All close-up fixture gates passed. The tetrahedral pass recorded zero inversions, rollbacks, rejected ticks or unsatisfied-contact ticks. The authored panel followed its target within 0.0001 mm. Spring volume barely changed because the panel did not compress it. The tetrahedral cage retained contact throughout the dwell and settled to a maximum 0.0031 mm residual. Canonical constraint ordering removed a 20.5 mm p95 rim change that reversing the tetrahedron list had previously caused.

Equivalent actor motion in two rigid scene frames differed by 0.000180 mm p95, with zero errors or rollbacks. An angled-plane regression exercised multiple colliders with both projection orders. A separate dynamic garment patch prototype tested reciprocal coupling through compression and release. [Dynamic garment patch](secondary-motion-cloth-patch.md)

The independent NumPy FEM reference converged at all 481 prescribed plate positions. At 20% compression its middle material bulged 25.146 mm, close to the native width. The four rim landmarks still differed by 20.605 mm p95 during dwell. This is a comparison against static elastic equilibrium on a coarse fixture. Mesh convergence and dynamic material calibration remain necessary before using the values across body shapes and garments. [First-party FEM reference](tissue-fem-reference.md)

The passing contact configuration uses one substep per 120 Hz tick. In a separate stress probe, the same material and plate path at 240 substeps per second produced rollbacks during the dwell. Rate changes and adaptive substeps need their own material and stability checks before promotion.

### Shape-matched elastic material

Opt in with `elastic_material: {"shear_pa":1000.0,"bulk_pa":100000.0}` inside the cage config. The implicit solve uses the same finite-strain energy as the independent FEM reference. Keep the legacy XPBD settings for existing volume-focused profiles. The 12-tet native comparison at 120 Hz cut rim error from 20.605 mm to **1.202 mm p95** in the same 20% compression dwell. It recorded zero penetration and rollbacks, with 25.430 mm of lateral bulge. Whole-cage drift was 3.307% p95, consistent with the finite-bulk reference's 3.305% compression loss. This material clears the shape comparison and exceeds the legacy near-incompressible 3% budget. The independently run held-out 10% compression measured 0.568 mm aligned and 0.612 mm rotated rim error. [Independent FEM](tissue-fem-reference.md) · [Dense Foreplay CPU benchmark](tissue-dense-benchmark.md)

### Reciprocal garment patches

A version 3 region can add `garment` inside `close_up`. Its `particles` address source node, primitive and vertex. `triangles` reference garment particles using outward winding. `pinned` follows authored skin targets, and `transfer` maps exact material-seam duplicates back to the same particle. Each `probe` contains four cage indices and barycentric weights. When its active corners have fully weighted one-hot surface bindings, Player evaluates the probe on the animated skin plus the cage residual. A probe without those mappings stays on the cage. Coupled garment vertices have one solver owner in close-up playback.

The reciprocal solve interleaves skin and garment corrections each substep and rolls both states back together on an invalid cage step. The current patch implements stretch, skin following and normal contact. It tracks garment pin drift, active contacts and impulses. `persona_garment_benchmark` compares spring and auto on the same revision, and samples the drawn skin vertices against the drawn garment triangles. `--root-pulse` adds a matched 100 mm actor translation with a smooth start and stop.

```sh
cargo run --release -p foreplay-player --bin persona_garment_benchmark -- \
  "/path/to/Planted squat.fscn" 330 --root-pulse
```

### Real clothed MHR result

The [HTML project review](tissue-project-review.html) contains two native replay videos and the outfit stills.

The MHR studio shorts test uses one glute patch with 25 cage points, 31 tetrahedra, 103 cloth particles, 163 source garment triangles, 41 perimeter pins and 14 material-seam aliases. The native check measured projected signed gaps from rendered skin vertices to rendered garment triangles. These are sampled surface checks on a local patch.

| Pinned scene and input | Spring | Reciprocal |
| --- | ---: | ---: |
| Squat and 100 mm actor pulse, sampled penetration p99 | 4.963 mm | 0.000 mm |
| Squat and pulse, active contact ticks | 0 | 296 |
| Separate fitted squeeze and release, sampled p01 gap | 2.766 mm | 6.372 mm |
| Fitted squeeze, active contact ticks | 0 | 109 |

Both reciprocal runs preserved their garment pins and material-seam positions, recorded zero cage rollbacks, and released the contact impulses when the load stopped. The original cage-only probe spacing missed up to 2.162 mm p99 overlap in the drawn squat geometry. Sampling the animated skin at the probe bindings removed the sampled overlap in the same scene. A separate direct harness with actual garment faces held a 6.471 mm probe gap during compression. With reciprocal contact disabled, the same garment target path produced 0.115 mm of penetration.

Use `scripts/cook_persona_mhr_reciprocal_garment.py` with Blender and `--sample-pinned-skin` to author the pinned 55-probe patch on the studio-shorts export. Apply `scripts/cook_persona_mhr_garment_compression.py` to produce a new GLB and a 360-sample take that compresses the selected real garment surface. Attach the profile with `persona-sculpt tissue-attach`, create a SuperPersona document for the resulting source, and pin the take and document in the scene. [MHR motion study](mhr-motion-studies.md) · [Portable control takes](player-control-takes.md)

For media, pass `--capture-every 4` to `persona_garment_benchmark` and save its stdout as JSON. Run `python3 -B scripts/render_persona_garment_review.py RECEIPT.json OUTPUT_PREFIX --title "Clothed Persona replay"` with NumPy, Pillow and FFmpeg available. The output is a PNG still and an MP4 at the captured playback cadence. The replay renderer uses the benchmark's native draw geometry and signed gap samples.

For the interactive viewer, pass the same JSON with captured tissue triangles to `python3 -B scripts/pack_persona_review_capture.py RECEIPT.json REPLAY.json --title "Clothed Persona replay"`. The viewer uses recorded world-space coordinates for both layers. Hide the garment to inspect the tissue surface while retaining the original coupled solver state.

### Camera-driven quality

Player passes the resolved perspective camera and viewport to the portable scene for subsequent simulation ticks. The default promotes at 112 px of projected character diameter and retains at 88 px. Up to four actors and 32,000 estimated work units per tick enter the camera-driven close-up tier. A spring shadow provides the initial promotion frame while the cage warms up. Demotion stops cage work immediately and blends out the last cage offset over eight fixed ticks. Explicit cuts and actor teleports clear the stale cage state. The headless preview and pinned spring scenes keep their authored behavior.

The native Player test compared first promotion and reselection vertices to the pinned spring path, then exercised demotion, cuts and teleports. Rendered-pixel transition acceptance and real-scene performance remain separate. [Project review](tissue-project-review.html)

The fitted shorts and loose training wrap cover local normal contact. Sliding friction, collisions between layers, and rendered-pixel transitions have their own promotion tests. [Remaining roadmap](jiggle-moonshots.md#what-can-move-forward)
