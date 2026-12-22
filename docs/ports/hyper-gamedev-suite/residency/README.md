# Instancing and pipeline readiness

A static scene can be built before the device exists. The renderer still has to create a pipeline for each compatible draw state. A shader module alone gives no guarantee that every pipeline is valid or ready at first use.

## Design references

The [existing feature audit](../01_feature_audit.md) identifies three relevant plugin interfaces. Paths below are relative to each plugin's `Source/<module>/Public` directory. The implementation uses original Rust and a generated grove. No vendor scene, shader, character, asset or implementation text is required at runtime.

| Public interface | Foreplay implementation |
| --- | --- |
| `UHyperInstanceOptimizerSettings` in `HyperInstanceOptimizerSettings.h` | Keep referenced or tagged objects independent, apply cell and group limits, inspect a proposed grouping without mutating objects. |
| `FHyperLoadingState` in `HyperLoadingTypes.h` | A host can show preparation progress, check for failures, and delay entry until required work is ready. |
| `FHyperPSOPreparationStatus`, `FHyperPSOPrecachingStatus` in `HyperPSOPrecachingTypes.h` | Keep preparation counts independent of the presentation, pause work, distinguish incomplete from failed requests. |

## Applying the plan

[scene_residency.rs](../../../../crates/foreplay-core/src/scene_residency.rs) accepts an existing `InstanceMap`, including `city_blocks::District.pages`. The input already partitions objects by tile, mesh, material, layer and LOD. A host callback chooses a pipeline key, local X reflection and handling mode per object.

1. Use a stable descriptor key that also accounts for sample count, target formats, pass, shader revision and blend/depth state. Mark externally referenced objects with protected tags or choose `Individual`. Route transparent objects to `Ordered` with an explicit draw priority. Rebuild if view-dependent priorities change.
2. Build the plan and inspect its ranges. Static groups split by winding, descriptor and capacity. A trailing group below the minimum falls back to individual draws. Bounds include overhang from rotated objects. Visibility tests operate on **whole draw bounds**, so intersecting groups can retain some off-screen instances.
3. Upload records at 64-byte stride. The first three attributes are affine rows in Float32x4 format. The last Uint32x4 carries packed color, both halves of the original ID and the reflection flag. The material chooses the color encoding. Use local coordinates in a unit cube centered at the origin.
4. Request each descriptor in a device-local `LoadingGate`. Repeated requests share the same resource. Promotion to required lasts until retirement. A zero budget pauses work. A positive budget caps the number of build attempts, with mandatory keys first. Each failure keeps its cause until explicitly retried or retired.
5. Enter after `progress().can_enter()` succeeds and ensure that optional work has a compatible fallback or may be omitted. Unknown keys and unready required work cannot resolve through fallback. Invalidate device resources when the device changes. The host is responsible for handling GPU validation errors and choosing a compatible fallback.

The work budget counts synchronous build attempts. It cannot bound the duration of one driver call. The adapter supplies no driver cache serialization, asynchronous asset loader, occlusion tree, loading UI or automatic renderer integration.

## Hardware evidence

[hyper_residency.rs](../../../../crates/foreplay-render/tests/hyper_residency.rs) renders 768 trees on distinct plots with back-face culling, two winding modes and two seasonal material variants. The reference uses independently generated CPU Mat4 transforms in source order and one draw per tree. The optimized path uses the packed rows, page grouping and protected objects. Both render to RGBA8 at 512 × 384. The [Metal receipt](gpu.json) shows the following outcomes.

| Measurement | Result |
| --- | ---: |
| Individual → planned draws | 768 → 72 |
| Occupied pixels / minimum per plot | 52,922 / 55 |
| Differing pixels with all pipelines ready | 0 |
| Differing pixels while using the base material for autumn | 26,470 |
| Differing pixels with reversed faces culled incorrectly | 26,490 |

An intentionally missing fragment entry point raises a real wgpu validation error. Entry stays blocked until an explicit retry creates a valid pipeline. Both required variants then draw while two optional requests are pending. The final pass has four ready resources and a subsequent preparation call performs zero builds. This verifies correctness for non-overlapping opaque geometry on one Metal adapter. The draw count does not measure frame time or prove the absence of runtime stalls.

Run the following from the workspace root. The hardware test requires a GPU and is opt-in. The printed JSON contains measurements for that adapter.

```sh
cargo test --release --locked --offline -j2 -p foreplay-core --lib scene_residency
cargo test --release --locked --offline -j2 -p foreplay-render --test hyper_residency -- --ignored --nocapture
```

## Live source coverage

[The source summary](evidence.json) links to the [archive receipt](../port-archive.json) by SHA-256. The reader verifies the private SQLite index and every selected file against its recorded digest and size. It only opens code under the three plugin source directories. The 202 files total 28,782 lines, including 89 headers. Header counts include all matching source trees.

The method probe strips comments and literals, finds qualified definitions lexically, balances nested braces and counts marker pairs in the same body. It skips implementation paths containing `Tests`, `Documentation` or `Editor`. This is a path filter, so the instance optimizer itself remains an editor plugin. Header-only logic, free functions, lambdas, unusual signatures and preprocessor-dependent paths can fall outside the probe. Marker pairs indicate co-occurrence and do not establish execution order or runtime coverage.

| Plugin | Files | Selected method bodies | Evidence in the same body |
| --- | ---: | ---: | --- |
| HyperInstanceOptimizer | 30 | 21 | Bounds with grouping limits in 1, transforms with instances in 1 |
| HyperLoadingScreen | 92 | 199 | Preparation with progress in 1, pause with transition in 4, time limit with progress in 2 |
| HyperPSOPrecaching | 80 | 183 | Render cache with progress in 10, compute with progress in 5, render cache with pause in 7 |

Examples include `FLimits::FLimits` in `HyperInstanceDescriptor.cpp`, `FAppliedPlan::Apply` in `HyperInstanceExecutor.cpp`, `UHyperLoadingScreenSubsystem::Tick` in `HyperLoadingScreenSubsystem.cpp`, and `FHyperPSOPrecachingModule::Tick` in `HyperPSOPrecaching.cpp`. The Rust tests exercise render pipelines only. No inference about actual compute readiness or streaming latency follows from these counts.

```sh
# Offline receipt checks and synthetic tests
python3 -B scripts/ue_hyper_residency.py
PYTHONPATH=scripts python3 -B docs/ports/hyper-gamedev-suite/residency/test_residency.py

# Optional read-only replay with matching installed project and local index
python3 -B scripts/ue_hyper_residency.py --root "$HYPER_ROOT"
```

The initial capture used `--root "$HYPER_ROOT" --write`. This creates the JSON once and refuses to overwrite existing evidence. Offline checks validate the recorded measurements and aggregates. Regenerating them requires the native GPU test and the digest-matched source tree, respectively.

## Driving and flying waterfronts

[The live player](../../../../crates/foreplay-player/src/showcase_district.rs) calls `CookedScene::build_with` on the authored district. The custom encoder writes the existing 32-byte yaw-only records directly. All static box finishes share the same vertex layout and material selector, so the camera and sun passes can each keep one contiguous draw per visible tile. Within a tile, a second bounds test trims invisible groups from both ends. The group bounds allow for snorm16 yaw quantization. No interior geometry is reordered.

The release regression rebuilds both courses from IR and checks every record byte against direct packing. For each course it probes five locations with a perspective camera, mirrored camera and orthographic sun projection. For every skipped record, the test independently transforms all eight quantized corners and requires at least one clip plane to exclude the entire box.

| Course | Identical records | Submissions kept across 15 views | Additional submissions trimmed from visible tiles |
| --- | ---: | ---: | ---: |
| Driving | 4,088 | 39,149 | 846 |
| Flying | 3,236 | 17,961 | 1,240 |

These are instance submissions under the tested matrices. They do not measure the time saved, and they do not test occlusion by other objects.

```sh
cargo test --release --locked --offline -j2 -p foreplay-player --bin foreplay-player showcase_district -- --nocapture
```

## Live pipeline preparation

[The showcase warmup](../../../../crates/foreplay-player/src/showcase_draw/warmup.rs) owns one gate per device and output format. It creates the same seven required world and model pipelines during renderer startup. It checks shader pipeline creation before accessing automatic layouts, then validates each camera bind group. A failure stops startup and names the failed stage with the ready count. A successful load passes the handles directly to the renderer. No extra draws, device-wide wait or per-frame gate lookups are required. Egui creates its own resources separately. Optional material fallback remains specific to the generated grove regression.

Set `FOREPLAY_TRACE_WARMUP=1` to print readiness counts to stderr during normal startup. The offscreen benchmark includes `worldPipelinesReady` in its JSON. Run the following opt-in native test to exercise the real initialization and gallery readback paths.

```sh
cargo test --release --locked --offline -j2 -p foreplay-player --bin foreplay-player showcase_draw::warmup -- --ignored --nocapture
```

On Metal the unsigned integer target failed at the district color pass with one pipeline ready. A new renderer using RGBA8Unorm reached seven ready in seven transitions. At Windward Circuit replay tick 430 with the mounted Caimán and the HUD hidden, 1280 × 720 RGBA8 frame hashes (FNV-1a 64) were `c7146f6459188694` in Golden, `b8245e731573a856` in Moan and `c7146f6459188694` after returning to Golden. The test compares frames within one run because driver and asset changes can affect pixel values. The test checks recovery across renderer creation and style switches. It does not assert that the driver has compiled every internal specialization before first draw.
