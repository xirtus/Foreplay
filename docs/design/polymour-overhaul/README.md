# Polymour and Foreplay procedural overhaul

Use the same procedural recipe from first sculpt to a running Foreplay scene. Polymour authors the recipe and local overrides. Foreplay evaluates the parts a game needs, builds the required products in the background, and publishes a complete revision at a frame and simulation boundary. Flora, Neptune, Causeway, RockForge, MatSynth, Rays House, Continuum, and Tessera should exchange typed products through this path.

The first release target is a **live Rainline reach edit**. Move an authored rock or roadside control in Polymour while Foreplay runs the creek scene. The rock and road surfaces update, Neptune routes flow around the edit, and only plants in the affected area reconsider growth. The player's body and the water simulation continue through the swap. Save, undo, and replay the edit through ordinary editor, player, and harness entry points.

| Research track | Evidence and implementation backlog |
| --- | --- |
| Geometry, Sculta, standalone Polymour, authoring | [Geometry research](geometry-research.md) |
| Flora, Neptune, Causeway, RockForge | [World systems research](world-research.md) |
| MatSynth, Rays House, rigs, Continuum, Tessera | [Rendering and simulation research](render-research.md) |
| SideFX procedural tools we don't have yet (sortable gap register + REA plan) | [HTML portfolio](sidefx-procedural-tools-portfolio.html) · [Markdown](sidefx-procedural-tools-portfolio.md) · [JSON](sidefx-procedural-tools-portfolio.json) |

This plan builds on the [previous procedural studio RFC](../POLYAMOUR_HOUDINI_SUPERIOR_PLAN.md) and the [existing convergence track](../../ports/convergence/README.md). The research notes use the working checkout for the current implementation inventory.

The [verification status](verification-status.md) records the running Rainline and RockForge cave fixtures and the gates still open across the roadmap.

The [Houdini workflow backlog](houdini-workflow-backlog.md) tracks each SideFX bet from reference through implementation and proof. It also links the per-system realism experiments and the current build order.

## What makes the integration valuable

Houdini provides several useful patterns for this design. SOP nodes model with typed attributes, compiled blocks keep suitable work parallel or GPU-resident, and TOPs schedule independent work items. Houdini Engine for Unreal supports interactive editor cooking, Session Sync, and a shared-memory session option. Include that transport in the authoring benchmark when supported. Epic separately supports native PCG generation at runtime, including grid-local scheduling. Compare Foreplay with both workflows where appropriate. [SideFX network types](https://www.sidefx.com/docs/houdini/nodes/manager/index.html), [compiled blocks](https://www.sidefx.com/docs/houdini/model/compile.html), [PDG tutorial](https://www.sidefx.com/docs/houdini/tops/tutorial_pdgfxworkflow.html), [Houdini Engine sessions](https://www.sidefx.com/docs/houdini/unreal/session.html), [Houdini Engine packaging](https://www.sidefx.com/docs/houdini/unreal/packaging.html), [Unreal runtime PCG](https://dev.epicgames.com/documentation/unreal-engine/runtime-hierarchical-generation).

Foreplay can make procedural edits cheaper by bounding invalidation, sharing geometry already resident in memory, and preparing render and simulation products from the same cook. “Live” includes cheap presentation edits at display cadence, world changes at an agreed simulation tick, and heavy authoring jobs that finish asynchronously. Measure the latency of each path. The current editor targets up to 120 Hz for Arbor packets, while the player receiver handles mesh deltas and snapshots. The shipped route must measure a rendered response before it claims a 120 Hz preview. [Editor sender](../../../crates/foreplay-editor/src/tabs/polyamour_model.rs), [player receiver](../../../crates/foreplay-player/src/runtime.rs).

## Runtime contract

```mermaid
flowchart TD
    A[Polymour and Foreplay authoring] --> E[EditorCommand against foreplay-ir]
    E --> D[Versioned recipe and stable override layers]
    D --> K[Incremental cook using existing SOP and domain graphs]
    F[Committed scene field snapshot] --> K
    K --> V[Tessera geometry and Rays House bindings]
    K --> P[Physics, rails and navigation]
    K --> H[Neptune, Flora and Continuum inputs]
    K --> M[MatSynth material and optional UV bake products]
    V --> C[Revision validation and atomic publish]
    P --> C
    H --> C
    M --> C
    C --> R[Player tick and render frame boundary]
    R --> F
```

1. **Authoritative inputs.** Keep asset instance IDs, graph operator versions, seed, authored inputs, and local overrides in versioned, diffable IR. Extend existing `.fhda`, `SopDag`, `GeoDetail`, terrain graphs and PCG nodes. Editor workflows commit through `EditorCommand`. Runtime-triggered edits enter as explicit simulation commands. Saved scenes retain recipe versions and dependencies required to replay them. Generated buffers can be discarded and recooked.
2. **Identity.** Assign stable IDs independent of array positions. Derive Flora IDs from plant, parent, stable rule and child slot. Give Causeway spans and RockForge features durable authoring IDs. Separate identity from content fingerprints. Keep sparse displacement, mask, tag, pin and suppress operations as ordered artist layers. Remap through explicit provenance and show unresolved overrides for review. A surface projection fallback may preview an ambiguous match. Require an explicit commit to use that match on gameplay geometry.
3. **Dependencies and execution.** Read immutable, versioned geometry and field snapshots. Declare attribute and tile reads and writes, a dirty region and a neighborhood radius. Start with correct upstream and context keys, then profile dependency tracing, early cutoff when output is identical, page-level edits, and GPU fusion for bounded kernels. Pure stateless nodes can run in workers. Stateful simulations retain their own clocks and receive revised boundaries or obstacles at a tick. Use TOPs for offline variations, scans, texture and light bakes. [Build Systems à la Carte](https://simon.peytonjones.org/assets/pdfs/build-systems-original.pdf), [SideFX introduction to TOPs](https://www.sidefx.com/docs/houdini/tops/intro.html).
4. **Products.** An update names its asset generation, base and candidate revisions, old and new dirty bounds, affected field cells, required products, and approximate cost. A product can be a render prototype or meshlet page, collider or rail, material tiles and probes, or a world-field contribution. Attribute domains and units travel with the product. Wrap existing `CompiledPolyamourGameBundle`, Neptune obstacle/runoff adapters and renderer bindings at their current ownership boundaries before adding further product types.
5. **Publication.** Stage required products, validate IDs and budgets, and complete uploads or fences before activating the new revision. Pin simulation and rendering to one committed revision for each tick/frame. Replay commands in a fixed order. Coalesce replaceable preview updates and retain structured conflicts for stale base revisions. If a job fails, exceeds budget or is superseded, retain the current committed state and let the editor surface the reason. Optional-quality upgrades become independently compatible updates of the same revision.
6. **State handoff.** Match colliders and rails by stable ID, build replacement shapes before removing active ones, and capture body handle, transform, velocities, sleep and material properties. Define how mass and inertia changes affect linear and angular momentum as well as how invalidated contacts recover. Stage a deterministic water and road handoff that audits displaced water, inflow, outflow and source ownership. Use the previous committed field snapshot for feedback from lighting, water, and vegetation, with a defined update cadence and hysteresis to avoid feedback oscillation.
7. **Transport.** Use an in-process immutable handle in the Foreplay editor and the same semantic revision contract through the cross-process Polymour bridge. Keep PLNK v1 compatibility for applicable existing operations. Negotiate new product support and bound queued bytes. Add a SexOS adapter behind `foreplay-platform` when the native provider can demonstrate shared allocations, capability lifetime and revocation, and GPU completion ordering. Report copied bytes and fallback reasons per transport. [Existing SexOS capability code](../../../crates/foreplay-render/src/sexos_gpu.rs).

### Runtime tiers

| Path | Examples | Scheduling |
| --- | --- | --- |
| Display-rate presentation | Brush preview, branch pose, rig controls, shader parameters | Latest accepted update, bounded uploads, and reuse of existing mesh and collision data |
| Fixed-tick world edits | Road spans, generated rocks, pruned branches, water obstacle changes | Prepare asynchronous work, publish complete products during the tick, preserve deterministic state |
| Offline or background jobs | Large VDB and hydro growth runs, UV repacking, bake rays, parameter fitting, film-oriented simulations | Cancellable TOPs jobs, versioned artifacts, progressive previews and package budgets |

Feedback from Gaussian response cards, BVH queries and appearance can be useful to Flora. Start with typed local queries for shadow, wind, wetness and blocked space. Validate a coarse-field shadow estimate against explicit rays and measure its error before replacing those rays. Use stable branches, a capped context-sensitive grammar plus the existing space-colonization path, and sampled support and stress proxies to gate pruning or climbing. Keep bakes and optional differentiable fitting off the game tick. Use FeelSpec for rail curvature, clearance, navigation and silhouette constraints, with offline finite differences or existing autodiff where the operator supports it.

## Capability coverage

Treat Houdini workflow coverage as a versioned backlog. A row earns completion when an artist can build its reference task with native assets, reopen it, and run an automated acceptance fixture for the intended target.

| Workflow | Foreplay and Polymour work | Acceptance fixture |
| --- | --- | --- |
| SOP modeling and HDA | Grow typed attributes, selections, robust Boolean and remesh tools, curves, scatter, prototypes and parameterized assets around `SopDag` and `GeoDetail` | Parameterize a rock arch and roadside barrier, recook locally, preserve masked sculpt and tags, reopen and reproduce the same result |
| Sculta scripting and MCP | Adopt script-to-preview, documented named operators, transactions, scene inspection, export and quality reports. Start with example scenes and independent native operators. Evaluate a separately distributed optional GPL tool integration in the editor after license and packaging review. | Execute the same owned mesh recipe by studio UI and MCP. Preview, inspect geometry and material outputs, then undo one accepted edit |
| Terrain, vegetation and hydrology | Connect Causeway deck and ditch fields, RockForge support and talus, Flora L-system and seed placement, and Neptune height, flow and water obstacles | Live Rainline reach edit with a ledger and preserved body state |
| VEX and VOP | Extend Wrangle typed channels, validation, geometry attribute access, field sampling, SIMD and bounded WGSL compilation. Add explicit domain and reduction rules. | Compare scalar and GPU field results on the same fixture within a recorded error budget |
| COPs, UV and baking | MatSynth typed material graph, UV/chart operators, packing, seam guttering, matched bake for Rays House atlases and probes | Bake one owned basalt asset with stable UV2 and rebuild only tiles touched by an edit |
| KineFX, APEX and CHOPs | Extend rig-as-geometry, typed constraints, clip and channel mixing, capture, retargeting, cloth handoff and bake outputs | Retarget a biped clip, animate a branch chain, preserve names and weights across recook and package replay |
| DOPs and Vellum | Build Continuum solver graph front ends for rigid fracture, XPBD constraints, cloth, hair, grains, particles, FLIP and MPM with explicit authority and substeps | Swing a cloth strip past water and moving collision, validate stable constraints, state and cost per tier |
| VDB, Pyro and oceans | Add sparse volume operators, VDB interchange, sparse gas, fire and smoke, and ocean, whitewater and mist handoff | Run small smoke and waterfall cases at fixed budgets and compare offline and real-time results |
| LOPs, USD, Karma and ROPs | Add authored composition and variants, material and animation interchange, cameras and lighting, Rays House reference output, and exports through existing packagers | Reopen a scene variant and render matched camera, material and lighting outputs through two independent routes |
| TOPs and large-scale generation | Extend existing TOPs with partitioned work, cancellation, content-addressed cache, resume, variant reports and farm adapters when needed | Interrupt and restart a seed/LOD/bake sweep and reuse valid outputs |
| Virtual geometry and streaming | Connect representatives, meshlets, cutout foliage, distance proxies and incremental BVH work to the real Tessera render path | Traverse the same corridor across devices with a bounded residency cap, stable silhouettes and camera-cut recovery |
| Crowds, audio and pipeline interoperability | Layer instanced agents and motion states over existing animation and PCG. Carry traffic, vegetation and water cues into existing audio/AI interfaces. Add documented import/export fixtures for selected external formats. | Replay a small crowd and ambient scene through the editor, packaged player and interchange importer |

Treat proprietary workflows as reference behavior. Keep Foreplay runtime dependencies within the MPL boundary. Sculta is GPL-3.0-or-later in its repository manifest, so native runtime work uses independent implementations. Preserve source revision, reuse disposition and notices per reference. The planned graph, brushes and controls use the existing Polymour interface. [Sculta source repository](https://github.com/wrong-nebula/sculta), [Foreplay engine licensing rules](../../../AGENTS.md).

### Sculta shipped artifact observation

Inspected `sculta-mcp` from the official v0.4.7 macOS arm64 tarball. The release tag points at `72f85d57e766fcaab7cf7d23e638c77cd653566a`. The tarball SHA-256 was `5dad2c36edd2341759995ee164d1462e0f54d67aeedbf73d1cc2a4467e7ae554`, matching GitHub release metadata. The extracted Mach-O SHA-256 was `ea1f4388ce4169af6d2c507c1335a1aeabcb3ee5e8721ed508de04b85c79a18b`. REA with Hopper returned evidence `ev_d7aaae21b1df4ce9b4d4b56d31ba28f9de2f2bcb9221e1afa4e58b6e2bffa0e8`. The static search found six typed strings, including the remesh failure at `0x1002802d8`, a decimate ratio diagnostic at `0x10028dff6`, and spec topics including deformation, curves, UV and remesh at `0x100290392`. String coverage depends on the provider's typed objects. This supports operator and diagnostic discovery. Operator behavior, quality and runtime latency require separate fixture runs. Houdini coverage in this plan comes from public documentation and references. [Sculta v0.4.7 release](https://github.com/wrong-nebula/sculta/releases/tag/v0.4.7), [release source manifest](https://github.com/wrong-nebula/sculta/blob/72f85d57e766fcaab7cf7d23e638c77cd653566a/Cargo.toml).

## Execution sequence

| Wave | Owner area and dependencies | Exit gate |
| --- | --- | --- |
| 0. Reliable recooking | SOP cache and verifier. Capture existing test and scene baselines and fix warm-cache dependencies. | Channel, time, geometry, and locked snapshot edits produce correct output. A repeated identical request reuses the result. |
| 1. Live publish | IR, Polymour and player. Depends on 0. Implement one in-process cook/publish path and a standalone transport adapter. Give authored surfaces stable IDs and keep preview and committed state explicit. | From the normal editor or standalone bridge, edit generated geometry with a running player. Verify renderer and collider revisions, undo/redo, reconnect, rejected edit, and superseded cook. |
| 2A. Live Rainline reach | Flora, Neptune, Causeway and RockForge. Can build adapters in parallel with 1 and needs the live publish path to close. | Edit a rock or ditch during the replay. Validate flow ledger, protected road support, unaffected IDs, correct plant regeneration, and full-cook equivalence. |
| 2B. Lighting and rigging | MatSynth, Rays House and Persona. Can build the basalt bake and rig fixtures in parallel with 2A. | A packaged player reads matching baked atlas/probe revisions and a live rig pose reaches the renderer. A CPU/ray oracle verifies the selected surface and light samples. |
| 2C. Modeling and compact runtime products | Polymour, Continuum and Tessera. Parallel ownership across operator, solver, and renderer adapters. | Sculta-inspired mesh recipe round-trips, a bounded cloth/particle case survives an edit, and a partial rebuild reuses render and BVH products outside its bounds. |
| 3. Platform and comparison | Platform, render and verifier. Start instrumentation early, close with 2A–C. | Same replay and quality gates on constrained hardware, a reviewed portable fallback, and a measured SexOS zero-copy path when a native target is available. |
| 4. Expand coverage | Operator and pipeline owners. Depends on 1 for live features. | Each capability table row gets a runnable task, profile, support scope and provenance record. Prioritize gaps the Rainline scene and real authoring workflows expose. |

Schedule wave 1 before merging features that bypass the publication contract. Parallel work can proceed behind adapters using fixtures. Merge per crate after its tests, then run the same cross-domain replay for every adapter. The independent research agents covered geometry, world systems and rendering. Future implementation fan-out can follow wave ownership with separate branches because the current tree already contains concurrent work.

The first wave 0 fix is in `SopDag`. Cook keys now include external geometry, locked snapshots and the wrangle context. The evaluator computes each upstream key once per cook, and the report carries the key the cache used. The regression fixtures exercise warm edits to interior points, point attributes, wrangle channels, and time. `cargo test --offline --locked -p foreplay-polyamour --lib` passed all 100 tests. External and locked snapshots are serialized for their keys, and all wrangles currently depend on the entire context. Measure that cost before live integration, then replace the coarse dependencies with geometry page revisions and declared channel reads. [SOP cook implementation and tests](../../../crates/foreplay-polyamour/src/sop_dag.rs).

## Verification and competitive targets

Use the [Causeway paired replay](../foreplay-road-tool-evidence/terrain-benchmark/verification.json) and the [RockForge design and evidence](../rockforge-build-plan.md) as starting fixtures. Build a deterministic Rainline trace with authored initial conditions, local edit, undo, topology change, a rejected edit and a sustained driving or walking replay. Record recipe and product revisions, hashes, dirty IDs, queue latency, CPU cook time, GPU intervals, upload bytes, GPU allocations, resident peaks, and water/collision receipts. Report CPU, GPU and total frame times separately. Include cold, warm and storm-of-edits cases.

| Metric | Proposed first gate |
| --- | --- |
| Portable constrained target | 1280 × 800 at 60 fps on Steam Deck class hardware, p95 frame time at most 16.67 ms and p99 at most 25 ms in the fixed replay after prewarm. Record resolution scale and settings. |
| 120 Hz presentation target | 120 Hz on a supported display with measured p95 frame time at most 8.33 ms and edit-to-visible p95 at most 16.67 ms for the fixed visual-only trace. |
| Local edits | Track p50/p95/p99 time-to-preview and time-to-complete-publish, cache hits, touched and total nodes/tiles, changed pages and bytes. Aim for p95 publication within 100 ms for the one-reach fixture after warmup, with no foreground job over its assigned frame budget. |
| Determinism and locality | Match full recook outputs within per-product tolerances. Match authored IDs and same-backend replay digests, and report cross-backend numerical tolerances. Verify unchanged footprints and protected road support. |
| Physics and flow | Validate body continuity, contact recovery, road support, sediment/water bounds and volume ledger. For the initial bounded water fixture, keep unexplained volume residual within its existing 1e−7 m³ budget. |
| Lighting and geometry quality | Match camera, exposure and lighting. Measure pre-tonemap error against a ray reference, UV bleed/padding, normal and silhouette error, and temporal instability. Match those gates on every timed configuration. |
| Resource use | Capture CPU resident peak, GPU resident peak, cumulative upload/copy bandwidth and disk package bytes. Attribute savings to each stage with feature ablation. Adopt a device budget once the baseline and gates have been reproduced. |

Compare three baselines where applicable: a full Foreplay recook, the pinned Houdini Engine for Unreal authoring workflow, and a pinned native Unreal PCG runtime setup. Use common owned assets, camera and input traces, quality settings, resolution, warmup, power configuration, and hardware. Run at least five repetitions per configuration. Save raw traces, build and driver IDs and missing capabilities. Epic provides profiling and runtime generation tools suitable for these comparisons. Report improvement ratios per operation, including avoided work. A 1,000× improvement is a testable target for narrowly defined local work such as tiles avoided on a large scene. Whole-replay frame time, memory and quality require their own measurements. [Unreal profiling guide](https://dev.epicgames.com/documentation/unreal-engine/introduction-to-performance-profiling-and-configuration-in-unreal-engine), [Unreal runtime biome example](https://dev.epicgames.com/documentation/en-us/unreal-engine/procedural-content-generation-pcg-biome-core-and-sample-plugins-reference-guide-in-unreal-engine).

Keep the first release reviewable as an owned Foreplay scene with a command-driven replay, saved frame captures, and short receipts for each budget. The broader Houdini workflow backlog remains open until its fixtures pass.
