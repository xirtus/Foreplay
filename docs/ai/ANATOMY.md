# Anatomy, muscle/tissue, and skin transfer

**Mode:** ENGINE R&D. Entry point: [Genny README](../genny/README.md).
This slice adds one procedural anatomy asset owner and one renderer compute
consumer. Do not add a second anatomy generator, tetra solver, or skin
sliding solver.

## Current ownership

| Quantity | Owner | Entry API |
|---|---|---|
| Authored anatomy, ABI v1 blob | `foreplay-anatomy` | `AnatomyDna` → `generate_anatomy()` → `AnatomyAsset` (`serialize`, `from_bytes`, `as_wgpu_bytes`, typed array accessors) |
| Authored → packed solver records | `foreplay-render::anatomy::asset_bridge` | `AnatomyBridge::from_asset(&asset)` |
| Hero deformation state (tissue cage) | `foreplay-render::anatomy::solver` | `AnatomySolver::new`, `write_bones`, `write_activation_targets`, `encode_frame`, `read_positions` |
| Crowd LOD state | same | `CrowdCapsuleSolver` using `AnatomyBridge::crowd_capsules` |
| High-resolution skin transfer | `foreplay-render::anatomy::skin` | precompute + WGSL modules + CPU oracle; **not yet in a live frame graph** |
| Houdini reference protocol | docs/scripts only | `docs/genny/visual-ground-truth-protocol.md`, `scripts/genny/houdini/` |

`AnatomyBridge::mesh` is the hero `AnatomyMesh`. Solver output is
`solver.output_positions_buffer()` (`V × vec4`, `xyz`, `w=1`); state lives in
`solver.vertices_buffer()`. The one-time bridge conversion is required because
the authored blob and solver records have different layouts; it is not a
per-frame copy. `AnatomyAsset::as_wgpu_bytes()` remains available for a
future single-upload path.

## Commands

```sh
cargo test -p foreplay-anatomy --offline
cargo test -p foreplay-render --lib anatomy:: --offline
cargo run -p foreplay-render --example genny_anatomy_probe --offline -- \
  --out docs/genny/receipts/genny_anatomy_probe.json
```

Expected current result on Apple M5 / Metal: 28 generator tests, 32 render
anatomy tests (naga + layouts + CPU math + bridge + skin oracles), and a
real GPU receipt with measured gate values. The latest numbers are in
[`docs/genny/README.md`](../genny/README.md#final-measured-receipt-apple-m5-metal).

## Integration traps (learned in this pass)

1. **Asset → solver inverse-rest is transposed, not bit-copied.** Asset
   `tet_inv_rest` is row-major affine `[A | -A·x0]`; solver/WGSL wants true
   column-major `Dm⁻¹`. The bridge does
   `solver_inv[c][r] = asset_row_{r+1}[c]` and its test compares against
   `math::rest_inverse_shape`. Do not "fix" the bridge to copy the rows.
2. **Canonical `Pin` indices are muscle-loft vertices, not tissue-cage
   vertices.** The bridge snaps source pins to the cage, deduplicates, adds
   coverage anchors per tissue cell, then adds soft skeletal tethers. All
   cage vertices have a pin after mapping: hard anchors weight 1.0, soft
   tethers 0.001. Removing the tethers without replacing the anchoring model
   makes the head cell sag by roughly 0.5 m in 2 s; the GPU probe caught this.
3. **The hero VBD domain is the tissue cage.** Muscle lofts/fibers are
   generated and used to seed tet fiber directions; there is not yet one
   closed tet mesh per muscle. Do not describe the 86 muscle groups as
   individually tet-simulated.
4. **Skin is implemented but not wired.** The module exposes
   `skin::SKIN_WGSL_MODULES`, types/precompute/reference helpers and SSS
   parameters. It has naga validation and CPU oracle tests, but no frame-graph
   dispatch, no GPU timing, and no material shader hookup yet.
5. **Houdini is a reference target, not an asset dependency.** No `.hip`,
   Houdini geometry or Apprentice captures are in the repo. Captures must
   remain outside the repo and follow the manual protocol. There is no
   visual-parity claim until a blind comparison is actually run.
6. **Timing labels matter.** `gpu_compute_*` comes from timestamp queries
   (invalid zero ticks are filtered and counted). `benchmark_upper_bound_*`
   and `crowd_upper_bound_*` are synchronous encode+submit+wait bounds; do
   not call them pure GPU time.

## Current verified defaults

Default `AnatomyDna`: 709,888-byte blob; 1,368 skin vertices; 222 bones;
86 muscle groups; 3,612 muscle vertices; 258 fibers; 599 tet vertices,
1,096 tets, 17 tissue groups; 17 fascia cells; 17 crowd capsules. The bridge
emits 17 material groups, 6 vertex colors, 599 pins (103 hard + 496 soft),
and 17 crowd capsules. Default GPU receipt: zero-gravity rest stable; after
2 s gravity max 48 mm with no vertex over 100 mm; upper-arm.L activation
shortens mean fiber stretch to 0.8587 with total volume ratio 0.999365.
Hero compute (60 timestamp samples): mean 0.477 ms, p95 1.299 ms. Crowd
64-instance synchronous bound: 0.0061 ms/character. See the JSON receipt for
exact provenance.

## Next work

1. User runs the Houdini Apprentice protocol and supplies the manifest +
   captures (Phase 1). Do not fabricate or vendor these.
2. Wire `skin` bind groups/dispatches and the fragment detail helper into the
   live render frame graph and unified material; add GPU tests/timings.
3. Build the side-by-side clay/metric candidate renderer, run the blind
   metrics, and only then make visual-parity claims.
4. If more muscle fidelity is needed, adopt the moonshot build-now items
   (M01 isochoric active strain, M13 deterministic reductions/digest,
   M18 harmonic weights/SDF, M09 SDF-layer slide, M10 tension-only fascia).
   The 21-bet ledger and go/no-go probes are in `docs/genny/moonshot/`.

## Native Genny squat scene

The native scene opens Claude's authored Genny V5 model by default. Place the
V5 showcase's neutral-pelvis rigged GLB and matching GSLY layers in
`port_mounts/genny-v5/body.glb` and `port_mounts/genny-v5/layers.bin`, or
pass `--bundle DIRECTORY`. The exported data crosses into Foreplay without
linking Genny's GPL factory to the engine. The default displays an actionable
asset error if its V5 assets are missing.

With the standalone Genny V5 showcase running locally, export both files
from the same build and preset. Use a Genny build that includes the distal
limb binding fix.

```sh
mkdir -p port_mounts/genny-v5
curl --fail --silent --show-error 'http://127.0.0.1:8765/api/model.glb?sex=male&pelvis=off&hair=on' \
  -o port_mounts/genny-v5/body.glb
curl --fail --silent --show-error 'http://127.0.0.1:8765/api/layers.bin?sex=male&pelvis=off' \
  -o port_mounts/genny-v5/layers.bin
```

```sh
scripts/fp-cargo.sh run --release --locked -p foreplay-player --example genny_squat
```

Hold Space to squat and release to stand. Press 1 for skin, 2 for cutaway,
or 3 for bones. The arrow keys orbit and R repeats the squat. F1 selects V5,
F2 Caveman, and F3 Character. You can also choose `--family
v5|caveman|character` at launch. V5 cutaways use the matching exported
V5 layers; the legacy cast options fit the BodyParts3D atlas (Database
Center for Life Science, CC BY 4.0).

The scene uses a procedural squat as its body-motion input. The player
actor takes squat depth as an effort input, advances the physiology, and
runs FaceInstinct on the resulting facial inputs. The tissue correction
comes from Genny's GPU solver. The scene's high-resolution skin transfer
currently stages the cage back to the CPU and times that cost separately.

Use the same native scene and camera for a paired replay.

```sh
target/release/examples/genny_squat --before --bundle /path/to/original-v5 --replay /tmp/genny-squat-before
target/release/examples/genny_squat --replay /tmp/genny-squat-after
```

Each replay writes images and a JSON receipt. The before run uses the
unadjusted protocol root. The after run anchors it to the two talus
landmarks and balances with controlled shin and trunk motion. The receipts
report horizontal ankle drift, vertical ankle error, sole clearance,
CPU update and submission time, and GPU solver and raster timestamps.
Add `--headless` to use the same draw path without a window. The receipt
records how many frames reached the native swapchain.

### V5 sit and stand

Use that same V5 export for a sit-and-stand replay on the 460 mm oak chair
from Polyamour's reading room. The chair uses its finite, flat seat top for
contact. Hold Space to sit and release to stand. Press 1 for skin and 2 for
cutaway.

```sh
target/release/examples/genny_squat --chair
target/release/examples/genny_squat --chair --before --replay /tmp/genny-chair-before
target/release/examples/genny_squat --chair --replay /tmp/genny-chair-after
```

The paired replays use identical authored motion, anatomy, camera, seat and
foot anchors. `--before` disables the seat response. The actual pose after
contact includes a small change in pelvis pitch and translation as the
support builds. The projected overlap drives the existing critically damped
motion spring, and the stance keeps both feet on their anchors. The contact pass compresses the posed
skin and muscles against the seat after the Genny tissue step, and applies a
local, damped sideways displacement. The receipt measures penetration by
clipping the posed triangles to the seat footprint. It also records projected
contact area near the top, lateral displacement and a fixed cross-section
width. The pelvis metrics are measured relative to the authored pose at
the same frame. The response is a one-way geometric approximation. The
spring, damping and lateral spread are showcase estimates. A full
rigid-body balance and garment contact require separate coupling.

Both views are saved at matching phases, with profile and oblique views of
the seated and standing poses. Add `--headless --record` for a 15 fps PNG
sequence of both views while continuing to simulate at 60 Hz. Use the
windowed replays without recording to measure presentation timing.

### V5 FaceWarp replay

This replay compares the same neutral V5 pose with local cheek, lower-lip and
mandible deformation disabled or enabled. Both runs use the same camera and
the same idle pose so independent expression and gaze animation stay out of
the landmark comparison.

```sh
target/release/examples/genny_squat --facewarp /path/to/local-profile.json --before --replay /tmp/genny-face-before
target/release/examples/genny_squat --facewarp /path/to/local-profile.json --replay /tmp/genny-face-after
```

Supply `eye_span_m`, `anchors` in cheek, lower-lip and chin order, and
`jaw_hinge` in the exported bundle's rest coordinates in metres. Include
`frames`, `peak_frame` and ordered `keys` beginning at frame zero. Each key
has a `frame` and `offset` with three `[x,y]` pairs in rest eye-span units,
with positive X toward the subject's left and positive Y upward. Include at
least nine frames after the final key for recovery. Keep track data local.

Cheek and lip tracks drive smoothly weighted skin displacement and the
chin track drives mandible motion. The lower lip limits lateral travel to
preserve the upper lip's attachment. Frame receipts report applied landmark
motion in millimetres on the skinned V5 mesh. The reference is a
head-stabilized image-plane track. It supplies no depth measurement, and
the damped return after the final key is procedural. Add `--headless --record`
to capture a 15 fps PNG sequence while advancing the replay at 60 Hz.

For an upper-face comparison, include an optional `upper` object with two
`eyes` centres in subject-left, subject-right order, a surface point at
`nose` and ordered `keys` starting at frame zero. Each upper key provides
`frame`, paired `closure` fractions, `nose_offset` in eye-span units,
`brow_draw` and `cheek_compression` in [0, 1]. The mirrored V5 wink drives
the independent eyelids, and the tear line and eyebrow groom follow the
local skin. The last two controls shape visible brow movement and
cheek indentation. They are animation controls. The receipt reports
model displacement in millimetres, including the procedural cheek inset.

For matched footage, the optional `camera` track contains ordered
`{frame, degrees: [yaw, pitch, roll]}` keys. The camera interpolates between
keys and holds the last key during recovery. A lower-face key may also
include `jaw_open_degrees` for additional aperture read from the reference.
Both inputs default to zero. Use the same camera track in both runs.
