# What SideFX and Epic publish about modelling and pipelines, compared with Polymour

**Read:** 2026-12-22. **Code checked:** `crates/foreplay-polyamour` and `crates/foreplay-core` at commit `e046b52`.
**Provenance:** public pages only, in our own words. No SideFX or Epic code, assets or scene files were copied, and no login-walled page was opened.

**How the pages were read.** Pages were opened through a fetch tool that returns an extract of each page, often from a copy a few days or weeks old. So "read" below means "the page was opened and its extract was read", not a line-by-line reading. Points a page did not cover are marked. Talks are videos, so only their description pages were read.

**What is new here.** The study cards in `../rea/` cover single tools (bevel, remesh, UV, VDB and so on). This file covers the machinery around the tools: cooking, looping, attribute carry, jobs, asset interfaces, host integration, and the papers underneath. It also reports bugs found while checking our code.

**Verdicts:** *have* = we do this at least as well. *worse* = we have a weaker version. *missing* = not in our code.

## 1. Findings from running our own code

A scratch program outside the repo linked the two crates (release build, 4 cores) and called the public API. The numbers are single runs, good for order of magnitude only.

| Probe | Result | Cause |
|---|---|---|
| Custom attributes through `Merge` | Point attribute kept. **Primitive attribute, vertex attribute and primitive group lost.** | `sop_dag.rs::eval_merge` copies only named columns (material, smooth, fracture id, `uv0`, `N`) outside the point domain |
| Custom attributes through `BooleanCsg` | **All of them lost**, point attributes and groups too | The `BooleanCsg` arm of `eval_sop_op` converts to `PolyMesh` and back |
| Boolean with only input 1 wired | Reports **input 1** missing; it is input 0 that is missing | `SopDag::upstream_inputs` sorts by port, then drops the port number, so later wires slide down |
| Two chained `Transform` nodes, scale 4e-7 then 2.5e6 | Point that should return to x = 1 lands on **x = 0** | `detect_fusible_chain` prints the numbers into wrangle text with six decimals (`{:.6}`) |
| Second cook, nothing changed, 199,808 triangles | **224 ms for a cache hit** (cold cook: 253 ms) | `collect_cook_hashes` serialises each external input to JSON to hash it, on every cook |
| 50 slider values on one node | **53 cache entries, none dropped** | `SopCache` is commented as LRU but is a plain map with no limit |
| Sphere to SDF, 0.05 voxel, 960 / 3,968 / 16,128 triangles | **0.9 s / 4.0 s / 19.5 s** | `vdb_from_polygons` loops over nearby triangles by brute force, then tests every triangle again for inside/outside, on one thread |
| Same sphere with one end open | **2.57 %** of tested voxels have the wrong sign (closed sphere: 0 %) | `point_inside_mesh_parity` counts hits along a single ray |
| Job graph with 8 items, one fails | After the error the node lists **0 items**; the retry runs **all 8 again** | `foreplay-core/src/tops.rs::cook_all` returns at the first error, before it stores the node's item list |

## 2. SideFX manual: concept pages

### 2.1 Compiled blocks and loops

- [Compiled blocks](https://www.sidefx.com/docs/houdini/model/compile) (manual page)
- [Looping in geometry networks](https://www.sidefx.com/docs/houdini/model/looping.html) (manual page)
- [Compiled SOPs masterclass](https://www.sidefx.com/tutorials/houdini-16-masterclass-compiled-sops/) (description only; video by Jeff Lait not watched)

**How it works.** A chain of supported nodes is treated as one node. The main payoff is running a "for each piece" loop across CPU cores. It also avoids a geometry copy per node, and keeps OpenCL data on the GPU between nodes.

**Rules it needs.** Each node must be of a supported kind, and a badge marks those that are not. Extra geometry is declared as a "spare input" and cooked before the block starts, so threads read it without a lock. Undeclared outside geometry still works, but behind a lock.

**Failure cases.** Wires that cross a block boundary, references to nodes inside the block, and stop conditions are rejected. A display flag inside the block turns compiling off for that view. The page itself warns that the block is often not worth it and says to profile first.

**Loops.** There are two shapes: feedback (each pass feeds the next) and piecewise (each piece alone, then merged). A metadata node gives the iteration number, the count and the piece value. "Single pass" shows one iteration on its own, which is a large part of why artists can debug loops. Merging regroups points and primitives by piece, so the original order can change.

**Polymour: missing (loops), worse (compiling).**
- `SopOp` has no loop, piece or switch operator. `Connectivity` numbers the pieces, but no operator consumes them one at a time.
- `sop_manifest.rs::is_piece_local` and `Halo` already say which operators could run per piece. `sop_dag.rs` never reads them.
- `SopDag::eval_node_inner` cooks one node at a time. Fusing covers wrangles plus transforms without rotation (`detect_fusible_chain`).
- We should do better than Houdini here: decide automatically from the manifest, and say in the cook report why a region did not run in parallel. Users should not have to wire begin and end nodes for speed.

### 2.2 Attributes

- [Geometry attributes](https://www.sidefx.com/docs/houdini/model/attributes.html) (manual page)

**Lesson.** Data lives on vertices, points, primitives or the whole geometry. If one name exists on several levels, the finer level wins: vertex, then point, then primitive, then detail. Computed facts such as bounds and point count are read through the same syntax as stored data. Precision is a choice. Dictionary attributes carry structured metadata. Artists like it because any tool can hand any data to any later tool. The extract did not cover interpolation rules or default values.

**Polymour: have (storage), worse (carry-through).**
- `geo_detail.rs` has the four domains, constant pages, string interning, and `AttrInterpRule` per attribute. A declared interpolation rule per attribute is stronger than anything this page describes.
- The promise breaks at `Merge` and `BooleanCsg` (section 1). This is the most damaging gap found, because every custom mask, piece name and group is lost without a warning.
- There is no dictionary type in `AttrType`.

### 2.3 Volumes

- [Volumes](https://www.sidefx.com/docs/houdini/model/volumes.html) (manual page)

**Lesson.** Dense volumes are a box of voxels. VDBs store only what differs from a background value and need no box. Fog holds density; a signed distance field holds distance to a surface with inside and outside marked by the sign. Merge keeps volumes separate, while a different tool mixes their values. The page lists its own traps: naming a volume in a group field needs the `@name=` form, and point tools see a whole volume as one point.

**Polymour: worse.** `GpuSparseSdfTree` is sparse 8³ bricks with quantised distances and a cached reader (`SdfReader`), and it meshes well. But:
- It only stores distance fields. There is no fog, vector or attribute volume.
- `vdb_from_polygons` allocates every brick inside the mesh's bounding box, so a hollow or L-shaped object is not sparse.

### 2.4 Digital assets

- [Asset interface](https://www.sidefx.com/docs/houdini/assets/asset_ui.html) (manual page)
- [Versions and namespaces](https://www.sidefx.com/docs/houdini/assets/namespaces.html) (manual page)
- [Asset guidelines, Tech Challenge 2021](https://media.sidefx.com/uploads/contests/techchallenge2021/hda_guidelines.pdf) (PDF)

**Lesson.**
- **Promotion is drag and drop.** Any inner parameter can be exposed. Dragging a whole node exposes all its parameters. A viewport handle can be exposed and bound to parameters.
- **Two versions coexist.** The name can carry an owner and a version. Old scenes keep the old version, new nodes get the newest. Make a new version only when a change would alter existing scenes.
- **Guidelines.** Name parameters by what they do for the artist, not by the inner node. Label inputs and outputs. Add an icon, help and a small example scene. Use an explicit output node, so a display flag left in the wrong place cannot break the asset.

**Polymour: have (schema), worse (reach).**
- `fhda_interface.rs` has typed ports, hard and soft ranges, conditions, presets, migrations and generated help. That is stricter than Houdini's string conditions.
- `sop_dag.rs::apply_param_to_sop_node` can set only 15 hand-written fields on seven of the 38 operator kinds. Bevel width, extrude distance, remesh size, sweep scale and every newer tool cannot be exposed except by a wrangle.
- Nothing outside the crate uses `FhdaInterface` yet. The editor (`mandala_graph.rs`) still uses the older `FhdaParamDef` knobs.
- There are no viewport handles in the interface, and no way to keep two versions of one asset side by side.
- `FhdaAsset` cooks the DAG's display node, which is the exact trap the guidelines warn about.

### 2.5 PDG and TOPs

- [Introduction](https://www.sidefx.com/docs/houdini/tops/intro.html), [network interface](https://www.sidefx.com/docs/houdini/tops/ui.html), [cache modes](https://www.sidefx.com/docs/houdini/tops/pdg/cacheMode.html) (manual pages)
- [Forum thread on stale files](https://www.sidefx.com/forum/topic/74541/) (user answer, not confirmed as SideFX staff)

**Lesson.** Work splits into items that carry attributes, like points do. Items known up front give honest progress estimates, so prefer them; items found while running are the safe fallback. Partition nodes gather items back together. Every item is a coloured dot you can click, and red means failed. A "blocked" state means the scheduler waits for failed items to be dealt with.

**Weak spot to beat.** Cache modes are about files existing. The thread says a cached file is trusted if its path exists, with no check of its content. We can beat that because we hash content.

**Polymour: have (hashing), worse (failure, real work).**
- `foreplay-core/src/tops.rs` has wedges, partitions, dynamic items, content hashes, bounded workers and checkpoints.
- After a failure the finished siblings are thrown away and nothing is marked `Failed`, although that state exists in `WorkItemState`.
- There is no retry, timeout or cancel. Items are split into fixed chunks, so one slow item holds up its chunk.
- Without a custom handler, `SopCook` and `CopBake` only produce a digest (`execute_work_item`), not geometry. The only user outside the module is `foreplay-atlas/src/diegetic_mcp_director.rs`.

### 2.6 Copernicus

- [Introduction](https://www.sidefx.com/docs/houdini/copernicus/intro.html) (manual page; it did not explain signatures, border rules or coordinate spaces)

**Lesson.** Wires are typed as geometry, layer, VDB, attribute or cable, and coloured by type. A layer also has a kind: ID, mono, UV, RGB, RGBA. The network holds defaults for resolution, precision and border, so most nodes need no setup. A cable bundles many layers in one wire.

**Polymour: worse.** `cage_bake.rs` returns typed linear maps and never filters ids, which matches the layer idea. But a bake is a library call outside the graph, so an artist cannot wire "mesh to maps to material". The study card lists this as open too.

### 2.7 Characters: KineFX, APEX and muscles

- [APEX graph basics](https://www.sidefx.com/docs/houdini/character/kinefx/apexgraphbasics.html), [Autorig Builder](https://www.sidefx.com/docs/houdini/character/kinefx/autorigbuilder.html), [character index](https://www.sidefx.com/docs/houdini/character/index.html) (manual pages)
- [Muscles and tissue index](https://www.sidefx.com/docs/houdini/muscles/index.html) (**index only**; the setup pages were not opened)

**Lesson.**
- A rig is a graph stored as geometry. Building it does not run it. That lets rigs be assembled from parts by ordinary geometry tools.
- The builder shows an editable guide next to a live test rig. You drop spine, arm, leg, hand and foot parts on the guide. Parts build in listed order.
- Rules are stated: unique joint names, consistent left and right naming, unit scale, facing +Z.
- The hand part drops fingers the skeleton lacks. IK controls for fingers and toes are optional.
- A preview skin weight lets you test a rig before real skinning exists.

**Polymour: worse.** `kinefx.rs` stores a skeleton as geometry, mirrors it and computes heat weights. `kinefx_retarget.rs::BipedRole` stops at hand and toe, so **no finger is ever mapped**. There is no component builder. (Anatomy itself lives in `foreplay-anatomy`, which this study did not assess.)

### 2.8 Houdini Engine for Unreal

- [Attributes and groups](https://www.sidefx.com/docs/houdini/unreal/attributes.html), [details panel](https://www.sidefx.com/docs/houdini/unreal/detailspanel.html), [inputs](https://www.sidefx.com/docs/houdini/unreal/inputs.html) (manual pages)

**Lesson.**
- **Names are the contract.** Group names create collision, LODs and sockets. An attribute prefix can set any Unreal property. No extra export dialog is needed.
- **Recook triggers are separate switches:** parameter, input and transform changes, plus "an upstream asset cooked".
- **Proxy first.** A cook shows a fast proxy mesh. The full static mesh is built after a quiet period, on save or on play.
- **Baking is a deliberate step** with a folder rule, and "replace the previous bake" as a choice.
- **Friendly default.** The input's own name sets its type the first time: "curve" gives a curve, "landscape" gives a world input.

**Polymour: worse.** `semantic_tags.rs::compile_polyamour_game_bundle` and `selectors.rs::auto_tag_level_geometry` are our version of the naming contract, but tags do not go through `Merge` (section 1). The editor cooks in the calling thread: `polyamour_model.rs` line 186 even makes a new empty `SopCache` for each cook, so it never gets a hit. No proxy, delay or cancel exists.

### 2.9 Third-party components

- [Licence index](https://www.sidefx.com/docs/houdini/licenses/index.html) (first 100,000 characters read; the end of the list was not)

The index names OpenVDB, NanoVDB, OpenSubdiv, libigl, part of Geogram, MikkTSpace, Eigen, Spectra, Bullet, oneTBB and tinybvh. **Lesson:** Houdini stands on published, openly licensed geometry work, so the same foundations are open to us. The index does not say which tool uses which library, and it names no quad-remeshing library that we saw.

## 3. Release notes and product pages

Read: [H22 modelling](https://www.sidefx.com/docs/houdini/news/22/model.html), [H22 Copernicus](https://www.sidefx.com/docs/houdini/news/22/copernicus.html), [H22 APEX and KineFX](https://www.sidefx.com/docs/houdini/news/22/kinefx.html), [H21 modelling](https://www.sidefx.com/docs/houdini/news/21/model.html), [H21 Copernicus](https://www.sidefx.com/docs/houdini/news/21/copernicus.html), [H21 terrain and modelling product page](https://www.sidefx.com/products/whats-new-in-h21/terrain-modeling/), [retopology product page](https://www.sidefx.com/products/houdini/modeling/retopology/), [Quad Remesh guiding example](https://www.sidefx.com/docs/houdini/examples/nodes/sop/quadremesh/QuadRemeshGuidingExample.html) (short description).

These pages list features. They give almost no algorithms, defaults or timings, and product claims are marketing.

| What changed | Why it matters | Polymour today |
|---|---|---|
| Quad Remesh gains a rectangular layout mode, control over smoothing the guiding field, and a minimum quad count per connected part (22) | Small parts such as eyelids, nails and buttons no longer vanish at low budgets | **Worse.** `remesh.rs::RemeshSpec` has one global edge length, with no quad target and no floor per part |
| Edge flow guided from UV borders (example) | One set of seams serves UVs and flow | **Worse.** `hard_edge_group` fixes edges as creases; there are no soft guides |
| Remesh gains a boundary deviation limit (22); PolyReduce gains a normal deviation limit (21) | Error limits an artist can name, not a blind percentage | **Have** for remesh (`error_bound_m`, Hausdorff report). **Worse** for `PolyReduceAttr`, driven by `target_ratio` |
| UV Relax untangles flipped UVs (22); UV Flatten from Points grows islands from picked points (21) | Fixes UVs without starting over | **Missing** as operators. `uv_seams.rs` counts flips and does not repair them |
| Unsubdivide recovers a cage from a dense mesh (21) | Turns scans and imports back into editable cages | **Missing** |
| Bridge and Extrude make UVs on their sides (21) | New faces are textured at once | **Worse.** Not found as an option on `PolyExtrude`; ring points are blended |
| Mask input on Peak, Inflate, Flatten and others (21) | One idea works in every tool | **Worse.** Some tools take groups; there is no common mask field in `SopOp` |
| Scatter takes both a density attribute and a texture (22) | Smooth fall-off | **Worse.** `eval_scatter` uses `min_viability` as an on/off cut. Its spacing check compares with every earlier point, and it can return fewer points than asked without saying so |
| Texture nodes that sample across UV seams (22) | Seamless procedural textures | **Missing** in `cage_bake.rs`; seams are padded, not joined |
| Caches can be dropped during or after a cook (22, beta) | Memory limits belong in the product | **Missing** (`SopCache`) |
| Rigs evaluated in parallel by default (22) | Safe parallel defaults | **Missing** in `SopDag` |
| Hand and foot parts with optional IK fingers and toes; eye, spine and twist updates (22) | Faster full-body rigs | **Missing** (section 2.7) |
| Topo Transfer fits a known topology onto a new shape and copes with eyeballs, gums and teeth (product page) | One good body or head topology is reused for every scan | **Not in this crate.** `foreplay-persona/src/custom_mesh_conform.rs` may cover part of it; not assessed |

## 4. Papers and open source under the tools

Which papers SideFX uses is stated only where noted.

### 4.1 Fast winding numbers
- [Barill, Dickson, Schmidt, Levin and Jacobson, SIGGRAPH 2018](https://www.dgp.toronto.edu/projects/fast-winding-numbers/fast-winding-numbers-for-soups-and-clouds-siggraph-2018-barill-et-al.pdf) (paper PDF; Neil Dickson is listed at Side Effects Software)
- [SideFX WindingNumber repository](https://github.com/sideeffects/WindingNumber) (readme; MIT)

**Method.** Instead of counting ray hits, add up how much of the view from a point each triangle covers. Near 1 is inside, near 0 is outside, and holes give a smooth in-between value. A tree replaces far-away triangles with a short expansion, so a query costs about log(n). The paper's accuracy setting is 2 for triangles, and it saw little gain past second order. It reports about 0.04 % of voxels misclassified on average over a large set of real models.

**Limit.** Triangles must be consistently oriented.

**Polymour: missing.** We count one ray (section 1: 19.5 s for 16k triangles, 2.57 % wrong on an open sphere). `pathtracer.rs::SahBvh::closest_point` already exists, so the distance half needs no new structure.

### 4.2 Heat method for geodesic distance
- [Crane, Weischedel and Wardetzky project page](https://www.cs.cmu.edu/~kmcrane/Projects/HeatMethod/) (project page, not the paper)

**Method.** Let heat spread briefly from the source, turn its gradient into unit directions, then solve for the distance that fits them. Both steps are sparse linear systems factored once, so moving the source is cheap. Poor triangles hurt accuracy; an intrinsic Laplacian helps. The page says Houdini has it built in.

**Polymour: missing.** `find_shortest_path` walks mesh edges, so its distance depends on the triangulation. `surface_walk.rs` traces straight lines and gives no distance field. Smooth distance would serve masks, UV growth, skin weights and soft selections.

### 4.3 Field-aligned quads
- [Instant Field-Aligned Meshes, Jakob et al. 2015](https://mitsuba-renderer.org/~wenzel/papers/instant-meshes-sga15.pdf) (paper PDF)
- [QuadriFlow project page, Huang et al.](https://stanford.edu/~jingweih/papers/quadriflow/) (project page, not the paper)

SideFX names neither as the basis of Quad Remesh on the pages opened. They are here as the published state of the art.

**Method.** First smooth a four-way direction at each vertex. Then smooth a **position lattice** aligned to it, and read the quads off that lattice. Working from coarse to fine avoids bad local minima. Comparing directions in 3D space makes them snap to creases without a threshold. One subdivision step turns the result into pure quads. The authors' main stated limit is too many irregular points. QuadriFlow adds global flow constraints and reports about four times fewer.

**Polymour: worse.** `remesh.rs::orientation_field` smooths directions at one level only. There is no position lattice: `pair_into_quads` makes triangles first and greedily pairs them, so edge loops cannot stay continuous. `RemeshReport` has a quad fraction but no count of irregular vertices, so we cannot see the problem.

### 4.4 OpenVDB
- [OpenVDB introduction slides, 2013](https://artifacts.aswf.io/io/aswf/openvdb/openvdb_introduction_2013/1.0.0/openvdb_introduction_2013-1.0.0.pdf) (slides)
- The 2013 journal paper redirected to a general page and **was not read**.

**Lesson.** A shallow, wide tree. Large constant regions are stored as one tile high in the tree. A cached accessor makes neighbouring reads cheap, one per thread. Lay out the topology first, then fill values in parallel.

**Polymour: have / worse.** `SdfReader` is the cached accessor, and `sdf_morph.rs` runs in parallel. Interior tiles are missing, so solid interiors cost full bricks. `vdb_from_polygons` ignores "topology first, then fill in parallel" even though it already builds its brick list first.

### 4.5 SideFX Labs
- [Repository readme](https://github.com/sideeffects/SideFXLabs) and [LICENSE.md](https://github.com/sideeffects/SideFXLabs/blob/Development/LICENSE.md)

**Lesson.** Labs is a public staging area: tools ship outside the main release so artists can try them early. The licence allows redistribution and use, with or without changes, if the notice is kept, and bars using the SideFX name to promote derived products without permission. We still copy nothing.

**Polymour: missing.** Our operators have no "experimental" mark. `SopOpManifest` is the natural home for one.

## 5. Talks (description pages only, no video watched)

Read: [HIVE SIGGRAPH 2017](https://www.sidefx.com/community/houdini-hive-presentations/), [GDC 2018](https://www.sidefx.com/community/gdc-2018-presentations/), [Houdini 20 HIVE](https://www.sidefx.com/houdini-hive/houdini-20-hive/).

- Anastasia Opara's two talks argue that many simple layered rules look more believable than one clever rule. **For us:** ship small tools that stack well, which again needs attributes to survive every step.
- "Make More Assets" (Rob Stauffer) and the photogrammetry talk (Luiz Kruel) show what studios use batch jobs for: many variants from one asset, and scan to game mesh without hand work. **For us:** `tops.rs` needs a real geometry handler before it can do either.
- The Houdini 20 rigging session (Esther Trilsch) centres on reusable rig parts and a packed character folder. **For us:** `kinefx.rs::emit_packed_character_folder` covers the folder; the parts are missing.

These lessons come from short blurbs, so treat them as pointers, not evidence.

## 6. How Unreal makes similar tools simple

### 6.1 PCG
- [Overview](https://dev.epicgames.com/documentation/unreal-engine/procedural-content-generation-overview-for-unreal-engine?lang=en-US), [generation modes](https://dev.epicgames.com/documentation/unreal-engine/using-pcg-generation-modes-in-unreal-engine), [GPU processing](https://dev.epicgames.com/documentation/en-us/unreal-engine/using-pcg-with-gpu-processing-in-unreal-engine)

**Why it feels easy.**
- Every point always has transform, bounds, density, colour, steepness and seed, so nodes work together with no setup.
- One key each for debug view, inspect and enable. Any step can be seen in the level.
- `@Last` means "the attribute the last node wrote", which removes most typing of names.
- A saved graph instance is like a material instance: same graph, changed knobs.

**How it stays responsive.** Work is time-sliced: 16.667 ms per frame at runtime, 50 ms in the editor. Large grids run once and feed smaller ones. Cleanup distance is larger than spawn distance, so content does not flicker at the edge. Near and in-view cells go first.

**GPU honesty.** Arrows on nodes show uploads and readbacks. Output sizes must be declared. The page says the GPU only pays off with enough points. Identical seeds make instances disappear, a trap worth a check.

**Polymour: worse.** `NodeInfo` and `CookTrace` give better facts than PCG's panel, but we have no time slice, no per-node view in the level, no transfer marks and no asset instance with overrides as a saved object. `Scatter` writes `N`, `pscale` and `orient`, but no seed, density or bounds.

### 6.2 Geometry Script
- [Users guide](https://dev.epicgames.com/documentation/en-us/unreal-engine/geometry-scripting-users-guide-in-unreal-engine)

**Lesson.** One mesh type and one calling pattern: mesh in, options struct, same mesh out. Rebuild runs on a dedicated event rather than at every construction, so dragging stays smooth. Meshes come from a pool. Stated limits: scripts run on the game thread, and dynamic meshes lack Nanite and LODs.

**Polymour: have (consistency), worse (reuse).** Operators share one signature through `SopOp`. Every edit clones the geometry (`eval_node_inner`); columns are not reused in place.

### 6.3 Modeling Mode
- [Overview](https://dev.epicgames.com/documentation/unreal-engine/modeling-mode-in-unreal-engine), [PolyGroups](https://dev.epicgames.com/documentation/unreal-engine/understanding-polygroups-in-unreal-engine), [working with meshes](https://dev.epicgames.com/documentation/unreal-engine/working-with-meshes-in-unreal-engine), [landing page](https://dev.epicgames.com/documentation/unreal-engine/modeling-and-geometry-scripting-in-unreal-engine?lang=en-US)

**Lesson.**
- **Preview, then Accept or Cancel.** While a tool is open, undo is per step. After Accept it is one step.
- **PolyGroups** let people edit a triangle mesh as large faces. They can be generated from angles, UV islands, hard edges or found quads, painted, and kept in several layers. UV, material and subdivision tools all read them.
- **Stated trap:** single-triangle groups make edge loops slant.
- **Output choice** (asset, level mesh or volume) is one setting with a sensible default.

**Polymour: worse.** `selectors.rs` and `semantic_tags.rs` are close to PolyGroups, but there is no automatic grouping from UV islands or found quads and no group layers. We found no preview/accept session in the crate. `scene_cow.rs` checkpoints could carry one.

## 7. Ranked changes

Ranked by harm today, then by what they unlock. "Now" values are from section 1.

| # | Change | Where | Test that must pass |
|---|---|---|---|
| 1 | **Stop losing data.** `Merge` and `BooleanCsg` carry every attribute and group in every domain, using the interpolation rules. Boolean faces also get a group per source input and one for the cut edge. | `sop_dag.rs::eval_merge`; `BooleanCsg` arm; `ops.rs::boolean_csg` | Custom point, vertex and primitive attributes and a group on both inputs: 100 % present and correct on uncut faces, linear field error < 1e-4 on cut faces. Run for every op against its manifest. **Now:** 1 of 4 kept (merge), 0 of 4 (boolean) |
| 2 | **Bind inputs by port and stop rounding.** Keep port numbers in evaluation. Build fused chains from values, not decimal text. | `SopDag::upstream_inputs`, `eval_node_inner`, `detect_fusible_chain` | Every op with only input 1 wired names port 0. 1,000 random transform chains, fused vs unfused, agree within 1e-6 relative. **Now:** wrong port named; 4e-7 scale becomes 0 |
| 3 | **SDF conversion with a BVH and winding numbers.** Closest point through `SahBvh`, sign by fast winding number, bricks filled in parallel, solid interiors as tiles. | `sparse_sdf.rs::vdb_from_polygons` | 16k-triangle sphere at 0.05: < 0.5 s on 4 cores (now 19.5 s). Open sphere: < 0.1 % wrong sign (now 2.57 %). Same bits on 1 and 4 threads |
| 4 | **Cheap, bounded cache.** Fingerprint geometry once per `Arc` or by binary column hash. Give the cache a byte limit with least-recently-used eviction. Share one cache in the editor. | `collect_cook_hashes`, `SopCache`, `foreplay-editor/src/tabs/polyamour_model.rs` | Warm cook at 200k triangles < 1 ms (now 224 ms). 1,000 slider values stay under the set limit, with results equal to a cold cook |
| 5 | **A piecewise loop operator.** `ForEachPiece` over a class attribute runs pieces in parallel, caches each piece, restores input order, offers single-pass view, and reports why a region stayed serial. | New `SopOp`; use `sop_manifest.rs::is_piece_local` | 64 pieces: ≥ 3× faster on 4 cores, bit-identical to serial. Editing one piece recooks exactly 1 of 64 |
| 6 | **Expose any parameter.** Replace the hand-written match with typed field paths from the operator's own data. Cook from an explicit output node. | `apply_param_to_sop_node`, `FhdaInterface::check_bindings` | A generated test sets every numeric, bool and vector field of every `SopOp`: 100 % reachable. Wrong type or path is rejected before cooking. Moving the display flag does not change the asset's output |
| 7 | **Preview first, finish later.** Cook off the UI thread with cancel and a time slice. Show a cheap proxy, then the full result after a pause, save or play. Accept/Cancel as one undo step. | `SopDag` cook entry; editor tabs `polyamour_model.rs`, `mandala_graph.rs` | Dragging a slider on a 2 s graph: UI frame p95 < 16.7 ms, first proxy < 100 ms, no stale result ever shown, final hash equals a direct cook |
| 8 | **Real automatic UVs in the graph.** Seam proposal, flatten, untangle and layout as operators. Rename today's per-face grid, which stretches every face to fill a cell and shares no edges. | `sop_dag.rs::eval_auto_uv`; `uv_seams.rs`, `uv_layout.rs` | On cube, cylinder, rock and body meshes: 0 flipped faces, 0 overlaps, p95 angle distortion < 1.5, texel density within 5 %, islands < 5 % of face count (now one per face) |
| 9 | **True quad flow.** Add a coarse-to-fine position lattice, quad target count, a floor per connected part, soft guides, and an irregular-vertex count in the report. | `remesh.rs::orientation_field`, `pair_into_quads`, `RemeshSpec`, `RemeshReport` | On a sphere, chamfered box and body: ≥ 95 % quads, irregular vertices cut by ≥ 50 % against today's output, face count within 10 % of target, no part dropped |
| 10 | **Jobs that survive failure.** Keep finished siblings, mark the failed item with its message, add retry, cancel and timeout, use a shared queue, and add a built-in handler that really cooks a `SopDag`. | `foreplay-core/src/tops.rs::cook_all`, `execute_work_item` | 8 items with 1 failure: 7 stay cooked, retry runs exactly 1 (now 8). One slow item in 64 does not delay the other 63 |
| 11 | **Smooth surface distance.** A heat-method operator with cached factorisation, multiple sources and a boundary option. | New `SopOp` beside `sop_topology_ops.rs` | Sphere at 10k points: mean error < 1 % of the longest distance. Two triangulations of one shape agree within 1 %. Second source query ≥ 10× faster than the first |
| 12 | **Hands and feet in the rig layer.** Finger and toe chains in retargeting, then drop-on limb, hand and foot parts that skip joints the skeleton lacks. | `kinefx_retarget.rs::BipedRole`, `infer_role`; `kinefx.rs` | Five-finger to four-finger hand: every shared finger mapped, the missing one named, fingertip direction error < 2° at rest. All current retarget tests still pass |

**Order.** 1, 2 and 4 are small and fix wrong or slow results that every tool sits on. 3 is self-contained. 5 needs 1. 7 needs 4. 8 and 9 give artists the most visible gain after that.

**Keep as our edge.** Typed asset conditions and migrations, declared attribute rules, measured error reports, content-hashed jobs and bit-identical results are all stronger than what the pages above describe. The gaps are mostly in the joins between tools.

## 8. Not covered

- **Page limit reached.** The shared page-fetch budget ran out. Not opened: UV Auto Seam, Houdini Engine "Parameters" and "Assets", and the OpenVDB documentation index.
- **Found but not opened:** Copernicus "Spaces", the Boolean node page, H21 KineFX notes, and the PCG guide for tech artists.
- **Indexes only:** muscles and tissue, and the character landing page.
- **No video was watched.** The original papers for the heat method, QuadriFlow and VDB were not read.
- **No benchmark against Houdini or Unreal was run.** Every target in section 7 is our proposal, not a competitor's measured number.
