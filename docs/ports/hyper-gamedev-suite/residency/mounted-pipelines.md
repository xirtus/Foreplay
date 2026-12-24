# Mounted graphics preparation

## Performance walk (#90)

Open the preparation walk or launch the player with `--hyper menu --precache`. This starts at the authored arrival for `LI_Precache` (5642) inside the Core showcase. [The controller route](../../../../crates/foreplay-player/src/hyper_play/navigation/precache.rs) visits the four existing information points in their reading order (26, 27, 25, 24), reads both pages at each station, then returns to walking. These are explanations of the loading process. The renderer performs its own preparation on entry. Reading a sign never creates pipelines.

The status display counts the actual selected pipelines in this group. Timings are shown only during interactive play. The guided walk uses ordinary input at 120 Hz. Its five disk checkpoints restore at ticks 237, 1,524, 2,451, 3,508 and 4,250. The 4,370-tick control test ends with digest `ab27bbed8cb90bc3`. The presentation adds its own holds.

## Device-local preparation (#91)

[The mounted pipeline bank](../../../../crates/foreplay-player/src/hyper_precache.rs) reuses the engine's `scene_residency::LoadingGate` and the showcase's `warmup::checked` validation scopes. A bank lives inside one renderer, with a fixed device, texture format, shader revision, sample count and vertex layouts. The check runs when the game chooses its graphics style and again if an available feature is enabled later. It never issues a GPU-wide wait or a synthetic draw to generate progress.

| Selected feature | Render pipelines | Work deferred until needed |
| --- | --- | --- |
| Golden foliage where trees or landscape exist | 2 for color and sun | Scatter, vertices, textures and instance buffers |
| Mounted outline gallery with its icon | 6 for two mesh masks, edge, two sprite masks and paper | Coverage target, uniform, sampler and bind groups. Resizing reuses pipeline handles |
| Mounted loading room portal | 3 for sky, solid and translucent surfaces | The room, the interactive preview avatar and room-specific buffers |

The checks cover handles that used to be created on first use. The renderer already builds its ordinary terrain, actor, lighting and geometry pipelines separately. The counter excludes those other families and all CPU asset preparation. Switching away from a style keeps its handles reusable until the renderer retires. The optional loading demonstration has its own presentation clock. Its animated progress never drives this bank.

The private source references are `HyperPSOLoadingSession.h` (Begin, Update), `HyperPSORenderWarmup.h` (Update) and `HyperPSOLoadingScreenSubsystem.cpp` (preparation checks around lines 516–531) under `Plugins/HyperPSOPrecaching/Source/HyperPSOPrecaching/Private`. These distinguish content selection, loading presentation, shader preparation and readiness for play. The local implementation synchronously creates selected wgpu render handles, checks failures and returns them for actual rendering. It does not implement Unreal's driver cache, reference graph scanner, compute pipeline preloader, quiet-frame detector, multiplayer ready barrier or RHI fence. Device validation alone cannot guarantee hitch-free first submission.

## Verification

Run from the root with the local archive and a GPU. Use the supplied private project as `FOREPLAY_HYPER_ROOT` if the local native motion bank is absent.

```sh
export FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite"
export FOREPLAY_HYPER_ROOT="$FOREPLAY_HYPER_ARCHIVE/motion/native"
cargo test --release --offline --locked --jobs 2 -p foreplay-player --lib -- precache_tour_restores_boards --include-ignored --nocapture
cargo test --release --offline --locked --jobs 2 -p foreplay-player --bin foreplay-player -- mounted_precache_ mounted_outliner_color_and_depth --include-ignored --nocapture --test-threads=1
```

The mounted test requests an invalid entry point on an independent bank, checks that it has one failure and zero ready handles, and exercises three real map selections. The outliner test compares the visible and occluded pixels, then changes resolution and checks both coverage dimensions and pipeline identity.

## Device observations

On the development Mac, the showcase displayed 11/11 in Golden and 9/9 in Project style. The standalone loading exhibit prepared three handles. The standalone replication exhibit needed none. All three reported zero failed and pending. The outliner test observed 10,126 changed overlay pixels and 2,537 visible front-edge pixels. A change from 960 × 540 to 640 × 360 replaced the coverage target and retained the same sprite pipeline.

On native builds a single scoped worker overlaps pipeline preparation with loading the rest of the renderer. It joins before entry. A thread-creation failure falls back to serial preparation. The web path uses the serial gate. A timed repeat on Metal measured 6.99 ms of work and 0.060 ms waiting for that worker on the showcase. Driver caches were uncontrolled. Earlier serial runs before adding the worker ranged from 418 to 495 ms, so these samples cannot establish a cold-start speedup.

Running `/usr/bin/time -l` on the release test binary with `--ignored mounted_precache_retains_device_handles --nocapture` reported 891,846,656 bytes maximum resident set for the **entire three-map test**. This includes scenes, textures, test buffers and the test runner. Metal exposed no allocator report. The test checks that the foliage geometry and outline coverage texture are still absent immediately after preparation. Per-pipeline driver memory has not been isolated.
