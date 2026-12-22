# C++ library adaptations for Foreplay

Start in the crate that already owns the data. Use stock C++ implementations as offline references, and measure Foreplay's Rust paths against the current engine baseline. Use original geometry, motion traces, and game scenes for fixtures.

## Implementation queue

| Priority and reference | Foreplay implementation slice | Acceptance gate |
| --- | --- | --- |
| **1. meshoptimizer** (MIT) | [Edge-adjacent meshlets](../../crates/foreplay-render/src/meshlet/cluster.rs) and [seam-locked parent patches](../../crates/foreplay-render/src/meshlet/lod.rs) are implemented. The references are [`meshopt_buildMeshletsFlex`](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/clusterizer.cpp), [`classifyVertices` and `pickEdgeCollapses`](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/src/simplifier.cpp), and [`lockBoundary` and `clodBuild`](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/demo/clusterlod.h). | Preserve oriented faces at the leaves, 64 vertices and 124 triangles per meshlet, and boundary edges at mixed resolutions. Check bake cost, vertex references, projected error, memory and culling. |
| **2. Jolt CharacterVirtual** (MIT) | [`CharacterBody3DController`](../../crates/foreplay-physics/src/character_controller.rs) adapts [`CharacterVirtual::WalkStairs`](https://github.com/jrouwe/JoltPhysics/blob/188b780ec42eeb4f70464864e7f16dee7ea98968/Jolt/Physics/Character/CharacterVirtual.cpp#L1469-L1606) using Rapier sweeps and the controller's existing collision filter. | Verify head clearance, support, height, tick distance, diagonal approaches and repeated blocked steps. Moving-platform velocity inheritance is separate work. |
| **3. Recast and Detour** (Zlib) | [`NavMesh3D`](../../crates/foreplay-core/src/navigation.rs) selects a corridor with centroid A* and pulls a path through its oriented portals. See [`dtNavMeshQuery::findStraightPath`](https://github.com/recastnavigation/recastnavigation/blob/9f4ce64458dfae86e1239c525ddc219c4e9e06f1/Detour/Source/DetourNavMeshQuery.cpp#L1703-L1900). | Check endpoints, containment, grade changes, invalid contacts and an independent shortest-path reference within a corridor. Tiled baking and [crowd steering](../../crates/foreplay-ai/src/crowd.rs) are separate from these queries. |
| **4. Manifold** (Apache-2.0) | Add a checked solid Boolean path in [Polyamour](../../crates/foreplay-polyamour/src/ops.rs), whose current operation classifies whole faces against bounding boxes. Validate closed oriented inputs, then intersect, split, classify, and stitch. Treat SDF extraction as its own geometry task. [Manifold Boolean contract](https://github.com/elalish/manifold/wiki/Manifold-Library), [intersection and assembly code](https://github.com/elalish/manifold/tree/3e074b8b96d1574025a6e89db82fd51e7dabbac0/src) | Two unit cubes offset by half a unit give union, intersection, and A-minus-B volumes of 1.5, 0.5, and 0.5. Check watertight topology and orientation, coplanar contact, nested shells, and invalid or self-intersecting input. |
| **5. Ozz Animation** (MIT) | Add a masked weighted TRS mixer in the [animation graph](../../crates/foreplay-core/src/anim_tree.rs) before local-to-global evaluation. Use identity pose deltas for missing weight under Foreplay's rest-pose convention. Measure the scalar implementation before batching equal skeletons into SoA. [`BlendingJob` rest pose and normalization](https://github.com/guillaumeblanc/ozz-animation/blob/744eb9d99f606eda849acb0b1204f7a3dc20bca1/src/animation/runtime/blending_job.cc#L259-L332) | Nonidentity rest, masked limbs, zero weights, and antipodal quaternion inputs. Compare pose error and update time as the number of animated characters grows. |
| **6. Niagara** (MIT) | Use actual triangle depth where [VisBuffer](../../crates/foreplay-render/src/visbuf_pipeline.rs) uses projected bounds. Compare Niagara's visibility passes with the existing meshlet/Hi-Z WGSL path and compact indirect draws using portable compute. [Draw and cluster culling and depth reduction](https://github.com/zeux/niagara/tree/4a6e611ffe68ecdead6ca86b665dd9cf0093b472/src/shaders) | No false occlusions against an unculled triangle-depth reference through camera cuts, odd-sized targets, and cutouts. Report actual hardware frame timing and visibility results. |
| **7. Steam Audio** (Apache-2.0) | Connect [CWBVH8 probes](../../crates/foreplay-render/src/cwbvh_batch_ray.rs) to the [existing mixer](../../crates/foreplay-audio/src/acoustic_raytrace.rs) through runtime-owned snapshots. Add a budgeted source-volume occlusion pass on the simulation side for smoother doorway transitions. Measure that before material-dependent reflection work. [Steam Audio overview](https://valvesoftware.github.io/steam-audio/), [license](https://github.com/ValveSoftware/steam-audio/blob/master/LICENSE.md) | Walk a listener past a doorway and verify partial occlusion, clear-line recovery, and stable output. Report rays per update and zero steady-state mixer allocations. |

The earlier order-preserving packing change uses one vertex lookup per corner and moves face-normal scratch space from the heap to the stack. An isolated Apple M5 comparison with `rustc -O` used 130,050 triangles from a 256 × 256 vertex grid. Median batch averages were 8.96 → 7.54 ms in grid order and 9.71 → 9.71 ms after a seeded triangle shuffle. Both fixtures produced identical meshlets and bounds before and after. This measures CPU packing time.

## Using the new paths

- [`build_meshlets`](../../crates/foreplay-render/src/meshlet.rs) can reorder whole triangles. Pair `pack_gpu_meshlets` with `pack_meshlet_indices` for indexed indirect draws. Use `build_meshlets_ordered` when face order or an existing index buffer is part of the contract. Cluster material batches separately if the draw must carry a single material. VisBuffer repacks into at most 64 triangles per draw for its six-bit primitive ID.
- Both package writers retain the [meshlet page layout](../../crates/foreplay-export/src/sexpkg_zero.rs). Expand the local indices through each meshlet's vertex table in page order. The stored vertex count gives the table size. Set the base vertex to zero when drawing the expanded indices. The [package regression test](../../crates/foreplay-verifier/tests/port_adaptations.rs) checks every draw range after mounting each image.
- `build_meshlet_dag` preserves open and split-index boundaries. For a material seam sharing vertex indices, mark both ends of each seam edge in the per-position boolean mask passed to `build_meshlet_dag_with_locks`. Each parent contracts interior edges onto existing vertices. This keeps UVs and all other attributes addressable through the original immutable vertex buffer. [Polyamour's QEM baker](../../crates/foreplay-polyamour/src/qem_impostor_baker.rs) can create new positions. It remains a separate asset path. Each accepted contraction passes a local topology and normal check. Rejected pairs remain available at their existing resolution. Iterate all roots or use `select_lod_cut`.
- The Rapier controller attempts steps while grounded, with positive finite `step_height` and no requested upward motion. It sweeps from the safe contact pose, clips lift to available headroom, spends the remaining planar displacement once, and tests for raised, walkable support. A rounded foot can probe the tread ahead of its center without moving the actor there. A blocked forward sweep falls back to sliding. One tick can complete at most one climb.
- `NavMesh3D::find_path` handles a single query. For many agents, call `let query = mesh.prepare();` once and reuse `query.find_path(start, goal)` until the next edit. Polygons must be planar and convex with complete shared edges. Point contacts, overlapping edge fragments and non-manifold seams do not create links. The funnel operates in XZ and emits interpolated height crossings at changes of grade. A* chooses the polygon corridor first, so path optimality is local to that corridor. Off-mesh queries retain the nearest-centroid fallback.

## Foreplay benchmarks

The [release benchmark](../../crates/foreplay-verifier/examples/port_bench.rs) prints one JSON object per case, with elapsed time in `median_ns` and the geometry, movement or path result. It uses generated fixtures and real engine calls. Run the benchmark and the independent regression tests from the Foreplay root.

```sh
cargo run --release --locked -p foreplay-verifier --example port_bench
cargo test --release --locked -p foreplay-verifier --test port_adaptations
```

The December 14, 2026 comparison used an Apple M5 and rustc 1.96.0 on macOS. The baseline is a snapshot of the working directory before the port, including the earlier packing optimization. The second checkout changed only the three subsystems, renderer exports and verifier fixtures. Both used the same lockfile. The only benchmark code omitted on the baseline was the new `prepare()` API.

Each operation warms up with increasing batch sizes until a batch takes at least 8 ms. The result is the median of 11 batch averages. Fixture construction and result checks are outside the measured loop. Timed calls include destruction of their return values. The regular example uses wall time. Concurrent builds on the same computer made wall time noisy, so the comparison also used a host profiler sampling process user and system CPU time at batch boundaries. CPU culling timings exclude GPU submission, rasterization and shading.

### Results

The following tables report median CPU time per operation. Each build ran 12 times, twice in every ordering of the two Foreplay checkouts and the C++ reference. Six additional launches per Foreplay checkout used the regular wall clock, alternating the order. The [measurements and source hashes](benchmarks/foreplay-ports-2026-12-14.json) include individual samples, wall times and result checks. Other builds were active, so small timing differences should be treated as noise.

| Operation | Prior Foreplay | New Foreplay | Time change |
| --- | ---: | ---: | ---: |
| Cluster 7,938 faces in grid order | 458.03 µs | 823.35 µs | +80% |
| Cluster 7,938 shuffled faces | 552.23 µs | 878.86 µs | +59% |
| Cluster 130,050 shuffled faces | 9.55 ms | 23.35 ms | +144% |
| Build VisBuffer draws for 7,938 shuffled faces | 663.05 µs | 1.02 ms | +53% |
| Cull 7,938 faces in grid order | 869 ns | 408 ns | -53% |
| Cull 7,938 shuffled faces | 1.90 µs | 425 ns | -78% |
| Cull 130,050 shuffled faces | 31.31 µs | 6.16 µs | -80% |
| Bake hierarchy with a split seam | 1.55 ms | 4.37 ms | +183% |
| Select near cut | 2.28 µs | 580 ns | -75% |
| Select mixed cut | 1.18 µs | 322 ns | -73% |
| Select far cut | 50 ns | 126 ns | +152% |
| Flat walk, one tick | 1.08 µs | 986 ns | -9% |
| 0.30 m curb, one tick | 5.83 µs | 2.12 µs | -64% |
| Curb under a low ceiling, one tick | 20.65 µs | 4.82 µs | -77% |
| 0.50 m obstacle, one tick | 7.82 µs | 4.52 µs | -42% |
| Curb approach at 60 Hz, 20 ticks | 34.98 µs | 45.18 µs | +29% |

#### Geometry and visibility

The large shuffled mesh fell from 6,192 to 1,359 meshlets and from 390,009 to 86,972 vertex references. The camera test submitted 15,386 of 130,050 triangles, down from all 130,050. CPU culling ran 5.1× faster in this view. The separate VisBuffer pack went from 377 to 167 draws.

For that large mesh, clustering added 13.80 ms at import and saved 25.15 µs per CPU cull. At those rates, about 550 culls recover the extra build time, ignoring any GPU savings. Reuse baked clusters for static geometry. For short-lived geometry, measure `build_meshlets_ordered` against expected reuse.

| Cut | Prior triangles | New triangles | Prior area | New area | Prior mismatched edges | New mismatched edges | New estimated error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Near | 7,938 | 7,938 | 100.00% | 100.00% | 0 | 0 | 0.000 px |
| Mid | 2,739 | 4,142 | 34.50% | 100.00% | 5,447 | 0 | 1.831 px |
| Far | 22 | 1,810 | 0.28% | 100.00% | 444 | 0 | 0.024 px |

The earlier far cut picked a single cluster of 22 triangles. The new far cut visits 34 roots and covers the entire surface. That extra work explains the higher selection time. Near and mixed cuts run faster. The mixed view includes 13 leaves and 37 parents.

#### Temporary and retained memory

A separate counting allocator measured live requested heap bytes during construction, excluding input buffers, stack and allocator overhead. For the large shuffled mesh, peak heap rose from 4.54 MB to 9.89 MB while retained output fell from 4.54 MB to 1.02 MB. For the hierarchy, peak heap rose from 452 KB to 609 KB, retained output fell from 452 KB to 136 KB, and allocation and reallocation calls fell from 1,153 to 496. Adjacency storage is temporary.

#### Stair motion

On the curb, a request for 0.60 m produced 0.576 m of travel and 0.416 m of lift before the change. It now produces 0.600 m and 0.300 m. Under the low ceiling, travel dropped from 1.049 m to 0.249 m and the character stayed at ground level. Both builds blocked the tall obstacle. The 20-tick approach costs more, but the capsule now travels 0.972 m, reaches the tread and stays grounded. Previously it stalled after 0.250 m and lost support.

#### Navigation

Preparation is paid once per immutable mesh. Prepared times exclude that cost.

| Corridor | Prior query | New one-shot | Prepare | Prepared query | Waypoints | Length in meters |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 straight | 198 ns | 173 ns | 184 ns | 133 ns | 4 → 2 | 2.13 → 1.97 |
| 32 straight | 10.53 µs | 4.43 µs | 2.69 µs | 1.77 µs | 34 → 2 | 32.13 → 31.81 |
| 32 with a turn | 10.38 µs | 4.33 µs | 2.71 µs | 1.68 µs | 34 → 3 | 32.13 → 30.85 |
| 256 straight | 487.56 µs | 34.13 µs | 25.04 µs | 11.28 µs | 258 → 2 | 256.13 → 255.80 |

### Geometry fixtures

The 64 × 64 and 256 × 256 grids contain 7,938 and 130,050 triangles. The shuffled cases reorder whole faces with seed 27. The leaf check compares the complete multiset of oriented triangles, including duplicates. A 60° square camera looks straight down from one quarter of the grid width above its center. Each rejected triangle must lie entirely outside a frustum plane. The submitted triangle count is an upper bound on raster work.

The hierarchy fixture splits the middle column into separate vertex IDs. It checks the signed XZ area and the exact oriented boundary at camera heights of 3, 2,048 and 1,000,000, with a two-pixel threshold and 1,080-pixel viewport. The middle view selects a mix of leaves and parents in both versions. The error number is the hierarchy's projected displacement estimate. The area and edge checks measure geometry independently. Local checks reject changes in topology, normal reversals and folds in any coordinate projection with consistent input winding. The simplifier does not test for global self-intersection.

A separate stress run covered 360 uneven grids at five distances. All 1,800 cuts preserved every oriented boundary and had no projected reversals. An earlier implementation passed the boundary check while folding 16 triangles. The 29 × 29 case is now a [regression test](../../crates/foreplay-render/src/meshlet/topology_tests.rs).

### Offline C++ reference

The [pinned meshoptimizer tree](https://github.com/zeux/meshoptimizer/tree/67a14bf4845963b35b67f857234ab3baf62260d9) was compiled separately with Apple clang 21, C++17 and `-O3 -DNDEBUG`. Both implementations read the same Rust-generated positions and faces. The C++ leaf run used `meshopt_buildMeshlets` with 64 vertices, 124 triangles, zero cone weight and `meshopt_computeMeshletBounds`. Both passed an oriented-face comparison.

The [`clodBuild` demo](https://github.com/zeux/meshoptimizer/blob/67a14bf4845963b35b67f857234ab3baf62260d9/demo/clusterlod.h) used the same limits and a precomputed border and seam lock mask. Cluster bounds were enabled, and permissive and sloppy simplification were disabled. Its target group size is 16. It repartitions each reduced group across multiple meshlets. Foreplay merges at most two patches into one meshlet, discovers open edges during the bake and keeps children when a merge fails. The two approaches produce different hierarchies and store different outputs.

| Work | Foreplay | C++ reference | Foreplay output | C++ output |
| --- | ---: | ---: | --- | --- |
| 7,938 shuffled faces | 878.86 µs | 2.76 ms | 84 meshlets, 5,347 vertex references | 83 meshlets, 5,279 vertex references |
| 130,050 shuffled faces | 23.35 ms | 53.75 ms | 1,359 meshlets, 86,972 vertex references | 1,349 meshlets, 86,312 vertex references |
| Split-seam hierarchy | 4.37 ms | 9.62 ms | 34 roots, 1,810 far triangles | 7 terminal meshlets, 378 far triangles |

The C++ hierarchy achieved the smaller far cut. Both terminal cuts retained the full oriented boundary and projected area on this fixture. These numbers describe the tested configurations only.

### Movement and navigation fixtures

Each walk starts from the same snapped capsule. The timed code clones the controller, sets a speed of 3 m/s and calls `move_and_slide`. The one-tick cases request 0.60 m in 0.20 s. The repeated approach requests 1 m over 20 ticks at 60 Hz. Collider setup and the initial snap are excluded. Independent tests use gravity and a flight of three risers at 30, 60 and 120 Hz.

Navigation cases use prebuilt strips of unit quads. One-shot queries include edge indexing. Prepared queries reuse a borrowed index and measure setup separately. The verifier compares both travel directions with a visibility-graph reference in corridors of varying width and winding. Generation, vertex welding and tile baking are outside the query timings.

For a separate differential check, 100,000 generated trapezoid corridors with 2–19 faces were traversed in both directions. All 200,000 routes stayed inside the chosen corridor and matched the visibility-graph optimum. Their lengths also matched the [stock Detour funnel](https://github.com/recastnavigation/recastnavigation/blob/9f4ce64458dfae86e1239c525ddc219c4e9e06f1/Detour/Source/DetourNavMeshQuery.cpp#L1703-L1900) within `1e-4` world units. Foreplay returned fewer waypoints on 32,366 routes and more on none. That comparison supplied Detour with the same polygon sequence to isolate funnel behavior.

## Lessons from game rewrites

- **OpenGOAL and OpenMW.** Study streaming lifetimes and content precedence. Exercise cancellation, stale job completion, and deterministic layer ordering through the [existing sector streamer](../../crates/foreplay-core/src/sector_loader.rs). [OpenGOAL](https://github.com/open-goal/jak-project), [OpenMW](https://github.com/OpenMW/openmw)
- **OpenRCT2 and DevilutionX.** Use original simulation fixtures to investigate fixed ticks, state hashes, and reporting the first divergent entity in [replays](../../crates/foreplay-net/src/lib.rs). [OpenRCT2](https://github.com/OpenRCT2/OpenRCT2), [DevilutionX](https://github.com/diasurgical/devilutionX)
- **Quake III Arena and dhewm3.** Compare area visibility and prediction/reconciliation behavior with original maps and independent replay traces. Review code provenance before translating any particular implementation. [Quake III Arena](https://github.com/id-Software/Quake-III-Arena), [dhewm3](https://github.com/dhewm/dhewm3)
- **N64Recomp and XenonRecomp.** Compare generated-call dispatch and relocation manifest boundaries with the [PortHost HAL](../../crates/foreplay-porthost/src/static_recomp_hal.rs). Use synthetic images and manifests for automated fixtures. [N64Recomp](https://github.com/N64Recomp/N64Recomp), [XenonRecomp](https://github.com/hedge-dev/XenonRecomp)

## Additional library to evaluate

**KTX-Software and Basis Universal.** The [range streamer](../../crates/foreplay-export/src/range_streamer.rs) already groups KTX2 content. Use the upstream tools to produce conformance fixtures for a small Rust mip-level reader and platform-format selection path. Compare first-visible mip latency and peak upload memory. Keep the encoder as an offline reference while evaluating the runtime load path. [KTX-Software](https://github.com/KhronosGroup/KTX-Software), [Basis Universal](https://github.com/BinomialLLC/basis_universal)

## Parallel work

Three GPT-6.3 Astra agents implemented the geometry, controller and navigation changes in separate runtime modules. Independent fixtures live in [`foreplay-verifier`](../../crates/foreplay-verifier/tests/port_adaptations.rs). The [renderer topology tests](../../crates/foreplay-render/src/meshlet/topology_tests.rs) also exercise mixed cuts, material locks, split indices, invalid patches, a closed torus and GPU draw offsets. The changes add no runtime or build dependencies.

Record the reviewed revision, symbols, and applicable notices for each translated slice. Keep GPL-only references out of the MPL runtime dependency graph. Keep the CPU reference runnable on the host for geometry and navigation comparisons. Promote optional GPU work after measuring transfer and synchronization costs on the target backend.
