# Spatial Instinct and Eris

The winter crossing is an opt-in engineering example. The default Apex bank
remains unchanged. Rehearsal trains Terra, Powder and Aqua locally. Keep the
weights and exported assets out of version control. See
[the training comparison](INSTINCT_COVERAGE.md) and [workload](INSTINCT_WINTER.md).

## Which system decides what

- [Perception](../../crates/foreplay-gameplay/src/spatial.rs) reads support from
  WorldQuery and material response from GCF-RCS. Gaussian quadrature around
  two feet and five points along the projected trajectory reads up to 63
  surface samples per forecast. A missing cell lowers confidence. The
  lookahead grows with horizontal speed. Hands query visible holds, hips
  query visible people and head clearance uses standing and crouched spans.
  Feed collision-filtered opportunities into Observer::assess to rank
  standing, sitting, vaulting, climbing, reaching or approaching warmth.
  These scores still require a reachable path and a confirmed contact.
- [Footing](../../crates/foreplay-eris/src/footing.rs) is level state keyed by
  Eris identity, support and world metre. Learn once per confirmed contact
  or fall. Never learn from a prediction or from the event log. Keep the
  same identity mapping when restoring a level. Call forget on permanent
  removal. Save the optional postcard sidecar with the matching Eris world.
  The 32-place limit per walker, two-day half-life, sensing radii and pace
  changes are tuning values.
- [Crossing](../../crates/foreplay-showcase/src/play/spatial.rs) lets Eris
  choose speed and correct heading toward visible tracks. Player input
  keeps its direction and speed request. The town's ordinary walkers also
  remember falls and consult surface grip along their authored routes.
  Their existing collision, mood and speed limits still apply.
- WorldQuery supplies actual water depth through Neptune. Powder receives
  some lookahead. Swimming requires immersion. The wading and stroke
  controllers set the moving targets. The three local advisers predict
  joint rotations. During water handoffs the solver rechecks contacts
  after filtering the pose corrections. The models do
  not predict the next navigation action or solve buoyancy.
- Each actor owns one route, its correction history and two sole loads. The bank can be shared.
  The winter example samples perception at 20 Hz, steps gait at 120 Hz and
  evaluates adviser poses at the 30 Hz export cadence. The sampler never
  advances WorldField. The standalone example uses a flat Neptune surface,
  a designed grade, a local ice response card and a seeded Highland backdrop.
  The implicit boot load and slide impulse are tuned approximations.
- The demo stores trail, sole loads, field differences and Eris recall.
  A field difference needs its exact baseline. These files are diagnostics
  and do not form a resumable whole-game save. Rendering does not feed state
  back into the simulation.

## Replay

Supply a local Three.js
0.160.0 package directory to the offline viewer builder. The resulting page
contains the library and its license. It makes no network requests.

```sh
bank="$(mktemp -d)"
FOREPLAY_ADVISER_DIR="$bank" cargo test --locked \
  --config 'profile.test.package.foreplay-motion.opt-level=2' \
  --config 'profile.test.package.foreplay-rehearsal.opt-level=2' \
  -p foreplay-rehearsal --lib train_adviser_bank -- --ignored --nocapture
cargo run --locked -p foreplay-showcase --features snowfield --example winter_crossing -- "$bank"
cargo run --locked -p foreplay-showcase --features snowfield --example winter_crossing -- "$bank" --without-follow
python3 scripts/winter_replay.py "$bank" /path/to/node_modules/three
```

The second crossing removes track guidance while leaving terrain and foot
deformation enabled. It writes a separate control report. The preview uses
Genny mesh data, eight facial controls, lightweight joint weights and
simplified clothing. It cannot establish native skin or cloth solver
performance. The two walkers share one cast mesh with different dyes.
Body motion is computed in Rust. Camera, lighting, snowflakes and surface
ripples in the viewer are presentation effects.

## Verification

```sh
cargo test --locked -p foreplay-gameplay --lib spatial::
cargo test --locked -p foreplay-eris --lib footing
cargo test --locked -p foreplay-showcase --features snowfield --lib play::spatial::
cargo test --locked -p foreplay-showcase --features snowfield --example winter_crossing
```


## Offline inspection

The three standalone tools embed [the shared stylesheet](../../scripts/sexos-glass.css).
Its panel, widget and selection states follow the editor’s SexOS Dark Glass
preset. Keyboard focus is visible. Reduced transparency follows the browser’s
media query. The exported HTML does not track live Silk settings.

```sh
cargo run --locked -p foreplay-terrain --example ecology_atlas -- terrain-atlas.html
cargo run --locked -p foreplay-motion --example snow_gait -- snow-gait.html
```

## Native GPU gallery

After training and exporting into the same `$bank` as above, use a new
output directory for every run.

```sh
cargo run --locked -p foreplay-player --bin foreplay-player -- \
  --winter-gallery "$bank" --gallery "$bank/native"
```

The player reads local JSON. It does not link the GPL showcase into the
default player. The exported joints and expressions drive CPU skinning.
The player uses the Fine Snowfield renderer with two sun shadow maps,
contact shadows, HDR and AgX. It samples the exported terrain and cover
onto a two-centimetre field, applies the recorded steps with `stamp_foot`,
and grows snow-laden firs at selected vegetation sites. Polyamour supplies
the cabin. Wet surfaces use a flat waterline with optical attenuation
and sky reflections. These captures visualize recorded movement. The
Snowfield impressions do not feed back into the recorded foot solver.
The gallery checks for a hardware adapter and nonuniform opaque GPU
readback. Seven poses are selected from measured movement, including a
skid, a duck and a partial water blend. The receipt records the rendered
frame, actor triangle count, fir count, adviser weights, expression, wind and contact data.
The gallery tests rendering of a recorded run. For simulation checks, run
the crossing and its control first. Timings from the separate native
benchmark describe its four interactive trials only.

[Material and lighting checks](GENERATED_SURFACE_HISTORY.md) cover the
Fernbank shader and the generated stone and bark paths. Keep all local
weights, captures, mount paths and gallery output outside version control.

### Native player suite

Build the player and the RockForge fixture together. Give the verifier the
profile directory from that build. Here the examples assume a local debug
build and a fresh output directory. Use `--public-only` in place of
`--mounts ...` to omit Fernbank and use the procedural trial style. Omit
`--present` on machines without a desktop. Omit `--winter` if the local
recording is unavailable.

```sh
cargo build --locked -p foreplay-player --bin foreplay-player --example rockforge_cave_walk
python3 scripts/verify_realism_gpu.py assets-local/native-gpu \
  --bin-dir "${CARGO_TARGET_DIR:-target}/debug" --mounts port_mounts \
  --frames 30 --winter "$bank" --present
```

The verifier returns a failure if any requested check fails. Review
`native.json` and the individual logs. Device type must identify integrated
or discrete hardware. PNG hashes document the local run and can vary by
GPU. Readback and hardware detection belong to the verification paths.

- The player self-test exercises physics, scripts, live-link collision
  replacement, hardware PBR and the shared world runtime.
- `rockforge_cave_walk` reopens a saved scene and checks support,
  runoff, collision traversal, foreground depth and bark material edits.
  The camera stays fixed while the tree is removed and restored. Exposure
  changes must exceed that control by more than 10 foreground pixels.
  The comparison accepts only channels that differ by over 4/255 from
  both the initial and repeated frames.
- `--terrain-gallery NEW_DIR` uses the atlas recipe for 12 hardware
  captures. It draws the heightfield normals, linear ground colors and
  mean roughness with a fixed camera per preset. Foliage instances,
  temporal antialiasing and fog are omitted to isolate ground changes.
  The weather samples are illustrative. See `terrain.json` for the
  simulated grass and erosion deltas and the rendered pixel counts.
- Trial verification replays five games. The four 1280 × 720 benchmarks
  discard six warmup frames each. Times include CPU preparation, two
  simulation steps and waiting for GPU completion. They exclude readback.
- The mounted run opens Fernbank, records the delivery walk and checks
  replay checkpoints. `paint_through_gpu_ms` measures individual gallery
  frames through completion before PNG readback. It includes cold frames
  and is unsuitable as a steady gameplay frame rate.
- `--present` opens a muted Adventure trial for 12 presented frames.

Review the local captures side by side with their receipt using
`python3 scripts/realism_gallery.py assets-local/native-gpu`. Open
`assets-local/native-gpu/review.html`. The builder checks every image
against the verifier's checksum and only includes captured groups.
An incomplete run stays visibly marked. Keep the whole directory local.
