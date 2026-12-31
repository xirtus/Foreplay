# Native island startup

The sandbox launch settings in `Game.fpproject` still own the level, spawn,
plugin selection and initial graphics. [IslandStart](../../crates/foreplay-showcase/src/launch/startup.rs)
coordinates preparation for the window, script runner and embedded host.
The same terrain, motion, cloth, lighting and rendering systems produce
the first frame. The work that can overlap starts as soon as its inputs
are known. While a worker prepares the game, the desktop event loop handles
the adapter, input and presentation. The surface stays hidden until the
scene is ready. The timing probe includes this hidden interval. If the first
drawable needs a retry, the simulation clock, input and pose stay untouched
until the window can present.

On macOS a long cook with only a hidden window can put every worker
in App Nap. After 600 ms a separate native progress window shows the
current preparation stage and elapsed time. Its close button cancels
startup while the event loop keeps processing events. A user-initiated
activity allows normal system sleep. The status window and activity end
when the game window takes over or cancellation finishes. If Metal cannot
supply a drawable yet, the player waits between retries and wakes when
exposed. The progress window never counts as a frame.

Closing during terrain generation stops the landscape and waterfall
workers at checkpoints. Trail planning drains any batches already in
flight, then joins its workers. The cook discards unfinished terrain
before publication. Direct callers of `MapConfig::grow_on_while` supply
a thread-safe predicate and receive `Ok(None)` when it returns false.
The existing `grow_on` entry point still builds the complete map.

During district generation, queued houses and wall sections check the
same request before they start. Finished uploads, individual bakes and
marine or vegetation workers can take time to finish. The event loop
keeps responding while those workers join. Cancellation never writes an
empty substitute for an unfinished district.

1. Resolve the graphics and plugin choices. Start the selected player's
   full Genny fitting and the original material arrays while building land.
   An explicit project without `persona-people` skips the fitting.
2. Grow land on the full relief grid. Reuse the original shoreline and
   grove samples while repainting forest density against the edited soil.
   Let the waterfall settle against a snapshot of the authored ground
   while TerrainForge grows roads and trails. Bake houses in small batches
   and assemble them in lot order, including roof faces, lanterns and plants.
   Trace the same diffuse visibility rays four boxes or triangles at a
   time. Reduce the nearest distance once per leaf. The scalar path
   handles rays parallel to a bounding plane. Build the moving actors’
   sky samples from the full cave lighting field.
   Compile the pipelines and HUD for the real window view or offscreen
   target while assembling the scene. Submit the six material arrays on
   that queue as soon as the pipelines are ready. Their CPU staging
   storage can be released before the static meshes arrive. Restore or
   grow vegetation before extracting interactive flora.
3. Register the original prop colliders. Start gameplay and GPU upload
   together using the same terrain and instance revisions. Prepare rain
   and causal overlays once during upload in all three launch paths.
   Preserve mesh index order, the complete mip chains, and every instance
   and shadow range.
   Compute meshlet bounds before allocating primary vertex buffers so both
   copies need not compete for unified memory during the scan. Graphics
   settings still decide what is drawn. For large owned forward meshes on
   integrated Metal, stream each static vertex batch alongside its water
   reflection data. Even buried triangles remain in the forward draw. On
   that route, the ray-traced water log line includes the static vertex copy.
4. Release upload-only CPU copies after the renderer and colliders have
   consumed them. Drop the large static meshes before building the water
   acceleration structures. Gameplay retains the layout. Wait for the first
   fitted outfit before exposing the player. Cached NPC outfits can arrive
   while other actors wait for a new fitting. A change of clothes cancels
   delivery of the previous choice. Closing a window during the outfit
   handoff releases the queued fitting and skips starting the crowd.
   A cook or GPU upload already running can finish before shutdown.
   Only the game-owned upload is consumed. A caller building a renderer
   from a borrowed scene can still inspect or reuse that scene.

## Embedding an island

Project manifests and the `HostSession` entry point work as before. If
you assemble a world by hand, pass its `&Layout` as the first argument
to `IslandWorld::register_props`, `IslandWorld::register_flora`,
`world::solid_material_at`, `flora::take`, `hero::ground::built_roads`,
`IslandCave::get` and `IslandCave::around`. Keep the shared standing
flags returned by `register_flora` with that map's trees. Updating those
flags replaces the old process-wide `set_flora_standing` call. The
standard launch path handles this automatically.

## Cache ownership

The player uses the existing platform cache directory, or `FP_CACHE_DIR`
when set. These files are local, disposable and contain derived data.
Never ship the directory with a project or commit it. The original
procedural generators remain the source of truth.

* [Cooked data](../../crates/foreplay-showcase/src/cooked.rs) reads into the
  final typed allocation. It checks the recipe, element size, caller's byte
  budget and checksum. A missing or damaged entry triggers a rebuild.
  Writers publish complete files by rename. Keep the current and previous
  variant of each product so two different maps can share the cache.
  A write failure must leave the generated data usable in memory.
* [Build inputs](../../crates/foreplay-showcase/build.rs) cover the bundled
  materials and the district generators. Track new source and data inputs
  there as the recipes evolve. Unrelated game edits should preserve hits.
  Each bundled rock, ground and wall atlas has its own source and image
  key. Changing the shared mip filter expires all three. The filter decodes
  each possible input byte once, preserving linear-light accumulation,
  alpha and rounding. Private fitted or film material directories bypass
  the bundled atlas cache.
* [Relief](../../crates/foreplay-showcase/src/layout/fields.rs) caches
  analytic height, coast and grove inputs for the authored island only.
  Each map still runs its own placement and earthworks.
* [Collision data](../../crates/foreplay-showcase/src/play/world.rs),
  road queries and extracted interactive flora belong to the loaded map.
  Another host session can build a different map in the same process.
  A recent cave is shared only for the same terrain, plan and generator.
* [Marine meshes](../../crates/foreplay-showcase/src/sea_life.rs) include
  all reef levels of detail and the swimming films. The build fingerprints
  their sources so a warm lookup does no sample fish construction.
  The land animal worker publishes available bodies before cooking misses.
  Clothing fitted before the adaptive settling change is refitted once.
* [City geometry](../../crates/foreplay-showcase/src/scene/city.rs) also
  depends on the generated site. Keep prototype, instance, glass, detail
  and LOD data together for the same revision.
* [Train carriages](../../crates/foreplay-showcase/src/play/train/cache.rs)
  keep the original collision cells, roof and door frames with the distant
  model. A warm train restores six models for eight vehicles. It reads the
  finest step on approach and can rebuild that step if the file is damaged.
  Track bays use the actual track dimensions. The `[train] ready` message
  counts restored and newly built models when this background work finishes.
* The shared opaque mesh fingerprint covers positions, triangle order
  and material IDs. It is for placement, bounds and visibility only.
  A product that uses normals or colors needs its own shading inputs.
  Grass also depends on ground, water, masks and mowing. Reflection
  visibility depends on the actual drawn ground.
* The renderer can map primary static buffers directly on integrated
  Metal devices with the required feature. Other devices keep staging
  uploads. Do not change content, resolution or ray tracing to time startup.

Run `python3 scripts/verify_island_recipes.py` after changing a generator
or its inputs. The check runs the actual build script in a scratch copy,
changes one input at a time and verifies which products expire. Restoring
the input bytes must recover all original keys.

## Measure fresh processes

Use a release build. Choose a new output directory for each series. Generate
the project once and reuse it for both builds. Keep the baseline executable
before rebuilding the same checkout. Run one series at a time.

```sh
cargo build --locked --release -p foreplay-player -p foreplay-kit --features foreplay-player/gpl-showcase-genny --bin foreplay-player --bin fpkit
bin="${CARGO_TARGET_DIR:-target}/release"
mkdir -p assets-local
"$bin/fpkit" new "First Frame" --dir "assets-local/First Frame"
python3 scripts/benchmark_player_startup.py assets-local/before --player "$bin/foreplay-player" --project "assets-local/First Frame"
# Rebuild with the changes, then compare the same manifest and route.
python3 scripts/benchmark_player_startup.py assets-local/after --player "$bin/foreplay-player" --project "assets-local/First Frame" --baseline assets-local/before/receipt.json
# With a graphical desktop, time a real surface using a probe-enabled build.
python3 scripts/benchmark_player_startup.py assets-local/window --player "$bin/foreplay-player" --project "assets-local/First Frame" --window
```

A cold start has an empty Foreplay cache. Each warm start is a separate
process using that same directory. OS file caches and GPU driver caches
are left alone. The default is one cold and two warm processes. Use
`--warm 5` for a longer series. The script records the warm median,
individual runs, frame digests, geometry totals, enabled systems,
milestones and macOS process memory when available. On players with
cache tracing, it also verifies that warm launches reuse the static
products written on the cold launch and the fitted player outfit. Animals
that have not yet streamed in can arrive after the first frame.

On busy development machines, pass `--reference-player /path/to/old-player`
instead of `--baseline`. The runner alternates reference and candidate
processes with two isolated game caches, records system load where
available and checks the old geometry and graphics for each new run.
Run the same command in another empty output directory with
`--candidate-first` to balance which build gets the first cold start.
The `--window` form requires both players to have the same probe.

* The scripted endpoint measures process start through the first saved
  1600 × 900 frame, including readback and PNG encoding. Subsequent
  frames check the shipped movement script and do not affect that time.
* The window endpoint uses `FP_STARTUP_PROBE=1` with a new settings path.
  It opens the actual surface, skips cursor capture, presents the first
  frame, waits for GPU completion and exits. It measures through GPU
  completion and does not measure monitor scanout. Normal live play
  does not insert this wait.
* The two endpoints have different costs. Compare like with like. Check
  the original captures at the same camera and simulation time alongside
  the receipts. Check the wardrobe, contact, foliage, topology and
  reflections whenever changing the schedule. Dynamic details can vary
  slightly between fresh processes.
