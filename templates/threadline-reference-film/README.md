# Threadline reference film

Threadline is an original three-route forest descent built in Rust. The film clocks each route against authored terrain and camera cues so the mounted controller can later be compared to a fixed reference. The current capture presents the Forest PCG, trail geometry and cinematic rider pose through Foreplay's native player and wgpu.

| Route | Distance | Descent | Film time |
| --- | ---: | ---: | ---: |
| Alder Slot | 520 m | 61 m | 1:38 |
| Hemlock Chute | 640 m | 109 m | 2:06 |
| Rainslot Ravine | 780 m | 142 m | 2:34 |

The edited film is 6:18. Each route is also available as an uninterrupted first- or third-person take.

## Run the native capture

Use the local X-Tricky downhill V10 and Mixamo-rigged Andreas Graphene GLBs. The loader reads the source geometry and outfit texture in place. The mounted rider pass samples the imported UVs and full-resolution original albedo per pixel. For distribution, use the appropriate donor permissions and attribution. FFmpeg with H.264 support encodes the captured frames.

```sh
cargo test --locked -p foreplay-player --bin threadline_film
cargo build --locked --release -p foreplay-player --bin threadline_film
target/release/threadline_film verify

xtricky=/path/to/xtricky
target/release/threadline_film capture \
  --bike "$xtricky/public/assets/bicycles/santa_cruz_v10_downhill_mountain_bicycle.glb" \
  --rider "$xtricky/public/assets/characters/andreas-xirtus-graphene.glb" \
  --output /path/to/threadline.mp4
```

Add `--route alder|hemlock|ravine` for one descent. With a single route selected, `--from`, `--until` and `--still` use route-local seconds. The defaults mix both cameras through the edited shot schedule. Use `--view pov` or `--view chase` for a matched full-length take. For a still, use `--still SECONDS` and a `.png` output. To iterate faster, use `THREADLINE_PREVIEW=1` with `--width 1280 --height 720 --fps 30`. On macOS, add `--encoder videotoolbox` to use FFmpeg’s hardware H.264 encoder. Every capture writes a JSONL sidecar with sample time, route station, the active camera and wheel contact positions.

## Play the Rainslot section in Oxide

Rainslot's first playable covers stations 170–266 m, alongside seconds 32–62 of its reference take. Brake for the basalt pinch, pump across the diagonal root and carry the bike onto the damp deck. The rider sets the line with the controls. The survey supplies terrain and checkpoint coordinates.

```sh
cargo build --locked --release -p foreplay-player --bin mst_pro --bin threadline_film
xtricky=/path/to/xtricky
bike="$xtricky/public/assets/bicycles/santa_cruz_v10_downhill_mountain_bicycle.glb"
rider="$xtricky/public/assets/characters/andreas-xirtus-graphene.glb"
target/release/mst_pro --threadline --bike "$bike" --rider "$rider"
target/release/mst_pro --threadline --verify \
  --reference /path/to/threadline-reference-film.jsonl --output /tmp/rainslot-replay.json
target/release/threadline_film ride-stills --bike "$bike" --rider "$rider" \
  --output /tmp/rainslot-camera-pairs
```

Use W to pedal, A/D to steer, F for the front brake, S for the rear brake, Shift to pump, Space to hop, C to switch cameras, and R to restart. P pauses, H toggles the HUD, and Esc exits. Add `--oxide-save FILE` to save the Oxide world on exit. `--oxide-load FILE` restores its vitals, inventory and clock and starts the bike at the section entry.

The reproducible controller replay finished in 29.63 s through all three checkpoints without a solid impact. The verifier compares the recorded optics at both authored cues, checks both live camera paths at 15 Hz, and captures paired film and play frames at the three physical features. `--smoke` exercises actual window presentation and a camera switch.

## Authoring and reuse

- [Route stations, width, grade and terrain](../../crates/foreplay-player/src/bin/threadline_film/world.rs) drive a shared sampling surface for the cinematic contacts and the generated geometry. Solid queries include authored near-trail trunks and boulders.
- [Film cues and pace](../../crates/foreplay-player/src/bin/threadline_film/camera/timeline.rs) define the time-to-station function and paired views. [The camera](../../crates/foreplay-player/src/bin/threadline_film/camera.rs) adds action-lens roll and a tight chase boom.
- [Native capture](../../crates/foreplay-player/src/bin/threadline_film/capture.rs) writes deterministic frame timing, streams the wgpu output and keeps telemetry next to the film. A deterministic 48 kHz stereo bed uses Foreplay’s procedural atmosphere foley plus speed, wheel-contact and stream cues.
- [Rendering](../../crates/foreplay-player/src/bin/threadline_film/render.rs) uses Foreplay's native GPU device and cluster cullers, scan-based materials, directional shadows, wind and Gaussian mist. [Material sources](../coastal-materials/attribution.json) document the repository's CC0 scans.
- [Weathered rock](../../crates/foreplay-core/src/weathered_rock.rs) supplies welded, seeded rock faces with a bounded passage envelope and mineral and deposition masks. [The world-space stone material](../../crates/foreplay-player/src/bin/threadline_film/render/weathered_stone.wgsl) uses the masks with a tileable two-metre rock scan. The forest floor uses the existing forest-ground scan and the new 1.3 m mud and leaf-litter scan.
- [Mounted pose](../../crates/foreplay-player/src/bin/threadline_film/donors/pose.rs) puts Instinct's riding body (`foreplay_motion::riding`) on the rider's Mixamo skeleton: fists round the grips, balls of the feet on the pedals. [The rider](../../crates/foreplay-player/src/bin/threadline_film/rider.rs) pedals, coasts, looks and shifts his weight with `foreplay_motion::balance`; none of it feeds back into the bike's path. `threadline_film ride-frames` renders a ride from close by, frame by frame. The playable rider follows the physical hubs and rider inputs from the reusable [Foreplay two-wheel solver](../../crates/foreplay-physics/src/bmx.rs).
- [Oxide activity bridge](../../crates/foreplay-sim/src/oxide_ride.rs) publishes the bike pose at 120 Hz and advances Oxide's survival clock at 60 Hz. The same render path and terrain run in the Foreplay player and the Oxide activity.

The scene uses seeded terrain and foliage, full-detail resident cluster pages with frustum culling, and an animated creek and falls. Engine Hub #6 tracks the production Dryad/Arbor profile, streamed LODs, live Neptune water, and the shared ResponseCard projection. The first playable applies local contact materials to grip and sound.
