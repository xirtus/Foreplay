# SideFX procedural tools portfolio — gap register and clean-room REA plan

**Status:** research report, 2026-12-22. **Primary deliverable:** [sortable HTML register](sidefx-procedural-tools-portfolio.html) · [JSON data](sidefx-procedural-tools-portfolio.json) · [agent handoff](../../genny/agents/06-sidefx-tools-report.md).

This report replaces the previous prose version of the SideFX portfolio. It is an ENGINE R&D proposal, not an implementation. It targets tools **we do not have, need, and can improve with Houdini REA** (black-box research), beyond the Genny anatomy/Otis work. The HTML is the authoritative 32-row register; this Markdown holds the summary, taxonomy, licence boundary, architecture thesis, roadmap and unknowns.

All SideFX documentation links below were checked for HTTP 200 on 2026-12-22. Reference build: Houdini 22.0.540 (Apprentice session documented in [docs/genny/05-houdini-live-session.md](../../genny/05-houdini-live-session.md)).

## 1. Executive summary

The procedural stack is no longer empty: typed four-domain geometry, a cached 16-operator SOP DAG, WrangleVM, sparse SDF/VDB, a 15-operator terrain graph, PolyCop, TOPs with checkpoints, and a live Rainline publish path all exist. The honest gaps are elsewhere:

- **Modelling vocabulary is thin.** PolyBevel and PolyExtrude exist only as direct functions or width-only modifiers; remesh, connectivity, path search, general sweep/loft and topology bridge/fill do not exist as graph operators. Fix the operator contract (ports, domains, read/write, halo, TopoDelta, cache key, CPU/GPU parity) while adding them.
- **Simulation has solvers but no authored contract.** There is no constraint graph, no fracture asset with stable pieces and break events, and no particle/pyro recipe. That is where Foreplay can beat an export pipeline: author it, cook it, play it live.
- **UV stops at a capable but narrow foil adapter** (single-tile packing, diagnostic chart ids, local stretch). Seam editing with persistent chart ids, paged UDIM and density receipts are missing.
- **A recipe is not yet a tool.** `.fhda` validation and parameter bindings exist; typed ports, parameter metadata, presets, docs and migrations do not.
- **Debugging is not a product.** `GeoDetail::inspect_spreadsheet` and a cook report exist, but per-node timing, writer provenance and visualizers are not exposed together.

### Top 8 (P0; need ≥85)

| rank | tool | need | family | why first |
|---|---|---:|---|---|
| 1 | [PolyBevel 3.0](sidefx-procedural-tools-portfolio.html#tool-T01) | 95 | Modeling | Every hard-surface workflow hits bevel. The existing modifier is width-only; this has the best payoff-to-risk ratio. |
| 2 | [PolyExtrude](sidefx-procedural-tools-portfolio.html#tool-T02) | 92 | Modeling | Turns an API call into an authorable operator; unlocks walls, insets, panels and repeated assemblies. |
| 3 | [RBD constraint network (glue / hinge / break)](sidefx-procedural-tools-portfolio.html#tool-T03) | 90 | Simulation | Foreplay's real differentiator is a game that simulates authored breakage; no authored constraint contract exists today. |
| 4 | [Quad Remesh](sidefx-procedural-tools-portfolio.html#tool-T04) | 88 | Modeling | No usable remesh path exists; every downstream LOD, UV and collision workflow depends on it. |
| 5 | [RBD Material Fracture asset](sidefx-procedural-tools-portfolio.html#tool-T05) | 87 | Simulation | Converts existing fracture kernels into a game-ready, ID-stable, mass-checked destruction asset. |
| 6 | [UV Flatten (seam graph + pinned charts)](sidefx-procedural-tools-portfolio.html#tool-T06) | 86 | UV & texturing | Unwrap exists through foil; the missing seam graph and persistent charts block iterative UV work. |
| 7 | [HDA-style typed recipe interface (parameters, ports, presets)](sidefx-procedural-tools-portfolio.html#tool-T07) | 86 | Pipeline & assets | The recipes already validate; without a typed interface they are not reusable tools. |
| 8 | [Vellum constraint authoring (cloth, hair, grains, wires)](sidefx-procedural-tools-portfolio.html#tool-T08) | 85 | Simulation | Cloth/groom solvers are present but the artist's constraint authoring layer is missing. |

**Highest-impact moonshots (high risk, later):** ML deformer / simulation→surrogate compiler; compiled GPU-resident cook regions; sparse Pyro/combustion; Gaussian-splat primitives; bounded MPM granular patch; production RBD fracture. These are bets, not near-term commitments — each has a kill gate in the register's effort/risk columns and the roadmap below.

## 2. Family taxonomy (what Houdini has and what it is good for)

| Family | What it is good for | Official entry points |
|---|---|---|
| **SOP modeling and attributes** | Point/vertex/primitive/detail attributes, selection groups, procedural edit operators and a cached DAG. The core authoring grammar. | [Geometry attributes](https://www.sidefx.com/docs/houdini/model/attributes.html) · [PolyExtrude](https://www.sidefx.com/docs/houdini/nodes/sop/polyextrude.html) · [PolyBevel](https://www.sidefx.com/docs/houdini/nodes/sop/polybevel.html) · [Subdivide](https://www.sidefx.com/docs/houdini/nodes/sop/subdivide.html) |
| **VEX, VOP, compiled blocks** | Expression language run over geometry, visual VOP networks, and compile regions that keep pure work parallel or GPU-resident. | [VEX](https://www.sidefx.com/docs/houdini/vex/) · [Attribute Wrangle](https://www.sidefx.com/docs/houdini/nodes/sop/attribwrangle.html) · [Compiled blocks](https://www.sidefx.com/docs/houdini/model/compile.html) |
| **Curves, sweep, loft, UV** | Profiles along curves, morphs between same-topology forms, seam flattening, packing and UDIM charts. | [Sweep](https://www.sidefx.com/docs/houdini/nodes/sop/sweep.html) · [UV Flatten](https://www.sidefx.com/docs/houdini/nodes/sop/uvflatten.html) · [UV Layout](https://www.sidefx.com/docs/houdini/nodes/sop/uvlayout.html) |
| **Volumes and VDB** | Sparse level sets and fields for hard unions, offsets, smoothing, advection, remeshing and simulation state. | [Volumes](https://www.sidefx.com/docs/houdini/model/volumes.html) · [VDB from Polygons](https://www.sidefx.com/docs/houdini/nodes/sop/vdbfrompolygons.html) · [VDB Reshape SDF](https://www.sidefx.com/docs/houdini/nodes/sop/vdbreshapesdf.html) |
| **HeightFields and biomes** | 2.5D terrain fields with erosion, masks, scattering and biome assignment; shared by terrain, scatter and tools. | [HeightFields](https://www.sidefx.com/docs/houdini/heightfields/) · [HeightField Erode](https://www.sidefx.com/docs/houdini/nodes/sop/heightfield_erode.html) · [Mask by Feature](https://www.sidefx.com/docs/houdini/nodes/sop/heightfield_maskbyfeature.html) · [Labs Biome Region Assign](https://www.sidefx.com/docs/houdini/nodes/sop/labs--biome_region_assign-1.2.html) |
| **USD / Solaris / Karma** | Layered scene composition, variants, payloads, instancing and render outputs; also Houdini's interchange spine. | [USD basics](https://www.sidefx.com/docs/houdini/solaris/usd.html) · [Component Builder](https://www.sidefx.com/docs/houdini/solaris/component_builder.html) · [Point instancing](https://www.sidefx.com/docs/houdini/solaris/support/point_instancing.html) · [AOVs](https://www.sidefx.com/docs/houdini/solaris/support/aovs.html) |
| **HDA and Houdini Engine** | Digital assets with typed parameters and ports; sessions, Session Sync and packaging into host editors. | [Digital assets](https://www.sidefx.com/docs/houdini/assets/intro.html) · [Sessions](https://www.sidefx.com/docs/houdini/unreal/session.html) · [Packaging](https://www.sidefx.com/docs/houdini/unreal/packaging.html) |
| **PDG / TOPs** | Dependency graphs of work items for wedges, caches, partitions, farm jobs and restartable asset sweeps. | [TOPs intro](https://www.sidefx.com/docs/houdini/tops/intro.html) · [Wedge](https://www.sidefx.com/docs/houdini/nodes/top/wedge.html) |
| **RBD, fracture and constraints** | Rigid-body dynamics with material-aware fracture, glue/hinge/break constraint networks and destruction assets. | [RBD Material Fracture](https://www.sidefx.com/docs/houdini/nodes/sop/rbdmaterialfracture.html) · [RBD Solver](https://www.sidefx.com/docs/houdini/nodes/dop/rbdsolver.html) |
| **Vellum** | Unified constraint authoring for cloth, hair, grains and wires with pins, attachments and solver settings separated. | [Vellum](https://www.sidefx.com/docs/houdini/vellum/index.html) · [Vellum Constraints](https://www.sidefx.com/docs/houdini/nodes/sop/vellumconstraints.html) |
| **FLIP, oceans and whitewater** | Liquid simulation, spectra-driven ocean and separate foam/spray/bubble views. | [Oceans](https://www.sidefx.com/docs/houdini/fluid/oceans.html) · [Whitewater](https://www.sidefx.com/docs/houdini/fluid/whitewater.html) · [Narrow-band FLIP](https://www.sidefx.com/docs/houdini/fluid/sopnarrowband.html) |
| **POPs and sparse Pyro** | Particle emission/lifecycle/advection and sparse gas/flame state with active regions. | [POP Solver](https://www.sidefx.com/docs/houdini/nodes/dop/popsolver.html) · [POP Advect by Volumes](https://www.sidefx.com/docs/houdini/nodes/dop/popadvectbyvolumes.html) · [Pyro Solver (Sparse)](https://www.sidefx.com/docs/houdini/nodes/dop/pyrosolver_sparse.html) |
| **MPM and granular** | Continuum material state for snow, soil, sand with yield and cohesion profiles. | [MPM Solver](https://www.sidefx.com/docs/houdini/nodes/sop/mpmsolver.html) · [MPM vs other solvers](https://www.sidefx.com/docs/houdini/mpm/mpmvsothers.html) |
| **Crowds and ragdoll** | Agents on terrain with foot planting, state adaptation and animation/ragdoll transitions. | [Crowd foot planting](https://www.sidefx.com/docs/houdini/crowds/footplanting.html) · [Agent Terrain Adaptation](https://www.sidefx.com/docs/houdini/nodes/sop/agentterrainadaptation.html) |
| **KineFX, APEX, CHOPs, grooming** | Rigs as geometry, components, retargeting, correctives, multi-rate channels and guide-based hair/fur. | [KineFX](https://www.sidefx.com/docs/houdini/character/kinefx/overview.html) · [Biped Retarget](https://www.sidefx.com/docs/houdini/nodes/sop/kinefx--biped_retarget.html) · [CHOPs](https://www.sidefx.com/docs/houdini/nodes/chop/index.html) · [Guide Deform](https://www.sidefx.com/docs/houdini/nodes/sop/guidedeform.html) |
| **Copernicus, baking, ML** | Layered image graphs, texture baking, and trainable deformer/solver surrogates. | [Copernicus](https://www.sidefx.com/docs/houdini/copernicus/intro.html) · [Bake Geometry Textures](https://www.sidefx.com/docs/houdini/nodes/cop/bakegeometrytextures.html) · [Karma texture baker](https://www.sidefx.com/docs/houdini/solaris/support/karma_texture_baker.html) · [ML Deformer](https://www.sidefx.com/docs/houdini/ml/train_solutions/mldeformer.html) |
| **Labs and ecosystem** | SideFX Labs is official, open-source (BSD-style, no endorsement) and includes Maps Baker, Fast Remesh, Biome, Road Generator. MOPs (Henry Foster) is a third-party LGPL tool; MOPs Plus is commercial. Treat community tools as workflow references only unless separately cleared. | [SideFX Labs](https://www.sidefx.com/docs/houdini/labs/) · [Labs LICENSE](https://github.com/sideeffects/SideFXLabs/blob/Development/LICENSE.md) · [MOPs](https://www.motionoperators.com/info/mops/) |
| **Authoring UX** | Geometry spreadsheet, node info, performance monitor, visualizers: the loop that makes procedural data debuggable. | [Geometry spreadsheet](https://www.sidefx.com/docs/houdini/ref/panes/geosheet.html) · [Node Info](https://www.sidefx.com/docs/houdini/network/info.html) · [Performance Monitor](https://www.sidefx.com/docs/houdini/ref/panes/perfmon.html) · [Visualizers](https://www.sidefx.com/docs/houdini/basics/visualizers.html) |
| **Houdini 22 additions** | Gaussian splat creation/animation/relighting, Quad Remesh improvements, Walk on Surface, Curve Animate, GPU Pyro in Copernicus; terrain and oceans moved into Copernicus. | [What's new H22](https://www.sidefx.com/products/whats-new-in-h22/) · [Gaussian Splats](https://www.sidefx.com/products/whats-new-in-h22/gaussian-splats/) · [World Building](https://www.sidefx.com/products/whats-new-in-h22/world-building/) · [VFX](https://www.sidefx.com/products/whats-new-in-h22/vfx/) |

## 3. Baseline / gap summary

Full per-tool columns (status, need, REA depth, what to REA, native reinvention, owner, gate, effort/risk, licence, delta vs existing bets) are in the [HTML register](sidefx-procedural-tools-portfolio.html) and [JSON](sidefx-procedural-tools-portfolio.json). Counts: 32 rows; 8 P0 (need ≥85), 13 P1 (70–84), 10 P2 (50–69), 1 P3. **Missing** means no native path; **partial** means pieces exist but the workflow is not usable end to end.

What is already owned (do not re-bet): typed GeoDetail attributes; SopDag + cook cache; WrangleVM; sparse SDF; boolean CSG; scatter/copy; RockForge + VoronoiFracture; 9 modifiers; foil UV unwrap/pack; 15-operator TerrainGraph; PolyCop; TopScheduler checkpoints; `.fhda` parameter validation; KineFX basics; Persona rig/blendshape/groom; Vellum/Continuum cloth; crowd + ragdoll; Neptune water; lightmapper/probes/UV Print; Geometry Spreadsheet; PLNK live publish. The HTML lists these with owner paths.

Existing docs this report builds on (use them, don't duplicate): [overhaul README](README.md), [geometry](geometry-research.md), [render](render-research.md), [world](world-research.md), [workflow backlog](houdini-workflow-backlog.md), [verification status](verification-status.md), the [original 12 bets](../../sidefx-foreplay-moonshots.md), the [Gemini review](../../sidefx-foreplay-gemini-review.md), the four [`moonshots-*.md`](moonshots-authoring.md) files, [Genny README](../../genny/README.md) and [the 22.0.540 live session](../../genny/05-houdini-live-session.md).

## 4. The 32-tool register (compact generated view)

The HTML has the full text for each column. This table is the compact index; owner paths, probes and full gates live in the HTML/JSON.

| rank | tool | family | status | need | REA depth | effort/risk | native reinvention (short) |
|---:|---|---|---|---:|---|---|---|
| 1 | [PolyBevel 3.0](sidefx-procedural-tools-portfolio.html#tool-T01) | Modeling | partial | 95 | L2 cook | M / medium | Promote bevel to SopOp::PolyBevel over a shared edge/vertex Selection. Add clamp-overlap, profile and round/chamfer modes to the existing bevel_edges kernel; every result carries a TopoDelta and an attribute-policy table. CPU f32 first. |
| 2 | [PolyExtrude](sidefx-procedural-tools-portfolio.html#tool-T02) | Modeling | partial | 92 | L2 cook | M / medium | SopOp::PolyExtrude over a face Selection: per-face distance/inset, taper, twist, output side/cap groups and attribute policy. Reuse extrude_faces/inset_faces and expose them as graph nodes instead of direct calls. |
| 3 | [RBD constraint network (glue / hinge / break)](sidefx-procedural-tools-portfolio.html#tool-T03) | Simulation | missing | 90 | L3 time-series | XL / high | A ConstraintGraph document keyed by stable element IDs: glue/hinge/slide/pin/friction, break threshold and collision layer. Compile per existing solver; emit deterministic ConstraintEvents. Do not unify solvers. |
| 4 | [Quad Remesh](sidefx-procedural-tools-portfolio.html#tool-T04) | Modeling | missing | 88 | L2 cook | XL / high | First adaptive SDF-to-Surface-Nets remesh, then a quad-dominant field-aligned remesh. RemeshSpec { target_edge_m, adaptive, feature_angle_deg, symmetry }; quantise output for deterministic topology; transfer attributes and groups. |
| 5 | [RBD Material Fracture asset](sidefx-procedural-tools-portfolio.html#tool-T05) | Simulation | partial | 87 | L3 time-series | XL / high | FractureSet: piece/shard IDs, interior material, convex collider proxy, mass/inertia, threshold. Pre-fracture authoring; runtime near-shard simulation plus far baked representation. Reuse the existing Voronoi/chaos-fracture kernels but add the asset contract and transition. |
| 6 | [UV Flatten (seam graph + pinned charts)](sidefx-procedural-tools-portfolio.html#tool-T06) | UV & texturing | partial | 86 | L2 cook | M / medium | Make seams and pins first-class UvChart data tied to stable edge IDs; keep foil-core for the solve but add persistent chart IDs, provenance and local recook. Expose distortion per chart and make it visible. |
| 7 | [HDA-style typed recipe interface (parameters, ports, presets)](sidefx-procedural-tools-portfolio.html#tool-T07) | Pipeline & assets | partial | 86 | L1 metadata | M / low | Extend .fhda with FhdaInterface: typed input/output ports, ParamSpec (label, unit, range, enum, help, group, visible-when), presets, version and migration. Generate editor UI, validation and docs from that one schema. |
| 8 | [Vellum constraint authoring (cloth, hair, grains, wires)](sidefx-procedural-tools-portfolio.html#tool-T08) | Simulation | partial | 85 | L3 time-series | XL / high | Author constraints and material presets as units-bearing ConstraintGraph data compiled to existing cloth/Continuum solvers. Add panels/seams, attachment pins and breakable constraints; keep solver specialisation; reuse vellum_gpu, the cloth path and persona groom links. |
| 9 | [Copernicus bake geometry textures (cage / normal / AO / ID)](sidefx-procedural-tools-portfolio.html#tool-T09) | Baking & lookdev | partial | 84 | L2 cook | L / medium | BakeSpec { source, target, cage, ray_margin, maps, denoise } over existing BVH/lightmapper infrastructure. Emit typed linear maps, per-texel coverage/first-hit diagnostics and chart IDs; no new image graph needed initially. |
| 10 | [Sweep + Loft + Resample](sidefx-procedural-tools-portfolio.html#tool-T10) | Modeling | partial | 83 | L2 cook | M / medium | SectionLoom: arc-length resampling, rotation-minimising frames, multi-profile loft, caps, UV layout and attribute interpolation, generalising the Flora organ sampler instead of cloning a node. |
| 11 | [Topology cut / bridge / fill / loop](sidefx-procedural-tools-portfolio.html#tool-T11) | Modeling | partial | 82 | L2 cook | M / medium | SopOp::LoopCut/Knife/BridgeLoops/FillHoles driven by Selection; every result returns TopoDelta; cap n-gons allowed but tagged for optional triangulation; preserve winding and interpolate attributes by policy. |
| 12 | [VDB Reshape / SDF morphology (offset, dilate, erode, smooth)](sidefx-procedural-tools-portfolio.html#tool-T12) | Volumes | missing | 82 | L2 cook | L / medium | Add SdfOp::{Offset,Smooth,Reshape,Resample} to GpuSparseSdfTree (quantised i8 narrow band): widen the band, dirty bricks with a halo, use tile-local kernels; CPU then WGSL. Every op declares its error envelope. |
| 13 | [Node Info, CookTrace and attribute visualizers](sidefx-procedural-tools-portfolio.html#tool-T13) | Authoring UX | partial | 82 | L2 cook | L / low | Emit CookTrace events { node, input hash, wall time, bytes, cache hit, GPU interval } from the existing SopDag; add a node-info overlay, an attribute-writer index from TopoDelta/op manifests, and a small typed visualizer system. |
| 14 | [VEX spatial and geometry-building intrinsics](sidefx-procedural-tools-portfolio.html#tool-T14) | Attributes & VEX | partial | 81 | L2 cook | L / medium | Extend WrangleVM: bounded array values, deterministic spatial index, field sampling, geometry-build ops and writer sets (addpoint, setpointattrib). Keep pure functions CPU/WGSL-identical; budgets and typed errors. |
| 15 | [UV Layout / UDIM / texel density](sidefx-procedural-tools-portfolio.html#tool-T15) | UV & texturing | partial | 80 | L2 cook | M / medium | UvPackSpec { resolution, margin_px, target_density, tile_grid, charts } with explicit page IDs, mip-safe gutters and per-chart density receipts. Keep foil-core as solver; extend its 1024-grid single-tile limits with our paging rules. |
| 16 | [Biped Retarget (KineFX)](sidefx-procedural-tools-portfolio.html#tool-T16) | Animation & rigging | missing | 78 | L3 time-series | L / medium | RetargetSpec { joint map, rest-pose groups, IK chains, reach, root policy } plus full-body IK correction after normalized root-relative mapping. Stable joint IDs; bake the clip; name the broken group if mapping is incomplete. |
| 17 | [Subdivide with creases and boundaries](sidefx-procedural-tools-portfolio.html#tool-T17) | Modeling | partial | 77 | L2 cook | M / medium | SopOp::Subdivide over the existing Catmull-Clark/simple PolyModifier, adding crease weights, boundary interpolation, per-edge rules and group outputs; subdivision-aware attribute interpolation; optional limit-surface display. |
| 18 | [Connectivity classes and UV islands](sidefx-procedural-tools-portfolio.html#tool-T18) | Attributes & VEX | missing | 76 | L2 cook | S / low | SopOp::Connectivity { class_attr, use_uv_islands } writes deterministic class keys from stable element IDs; cached union-find adjacency; Selection can reference a class; feeds per-piece cooking. |
| 19 | [POP emission and particle lifecycle](sidefx-procedural-tools-portfolio.html#tool-T19) | Simulation | partial | 74 | L3 time-series | L / medium | ParticleRecipe (sources, birth, life, forces, field advection, collision, death, events) compiled to GPU particle storage; stable (source, birth tick, slot) IDs; sparse pages; deterministic per-source RNG streams. |
| 20 | [Joint rotate and pose-space correctives](sidefx-procedural-tools-portfolio.html#tool-T20) | Animation & rigging | missing | 72 | L3 time-series | M / medium | CorrectiveSpec { drivers, angle ranges, residual targets, falloff } evaluated after skinning in a fixed order; compact per-bind-pose deltas; apply after LBS and before final normals; inspectable weights. |
| 21 | [Find Shortest Path](sidefx-procedural-tools-portfolio.html#tool-T21) | Attributes & VEX | missing | 70 | L2 cook | S / low | SopOp::FindShortestPath on the existing adjacency with edge-length or cost attribute; deterministic tie-breaking; returns a curve with stable element references and optional per-segment attribute sampling. |
| 22 | [Convert VDB with adaptive meshing](sidefx-procedural-tools-portfolio.html#tool-T22) | Volumes | partial | 68 | L2 cook | L / medium | MeshingPolicy { iso, adaptive, error_bound, sharpen, feature_angle } on convert: dual-contouring/Hermite or adaptive Surface Nets; attribute transfer; per-chunk deterministic topology; claim an error bound. |
| 23 | [Blend Shapes / Sequence Blend](sidefx-procedural-tools-portfolio.html#tool-T23) | Modeling | partial | 66 | L2 cook | S / low | SopOp::BlendShapes using stable point correspondence/point IDs with a weight attribute, plus SequenceBlend; validate correspondence; normals recomputed by rule; share with Persona's blendshape evaluator. |
| 24 | [Compiled cook regions (compiled blocks)](sidefx-procedural-tools-portfolio.html#tool-T24) | Pipeline & assets | partial | 65 | L2 cook | L / high | CompiledRegion in SopDag: an acyclic pure-op subset with declared per-element/partition scope, shader/pipeline cache and CPU fallback; reuse WrangleVM::to_wgsl. Explicit read/write/halo contracts. |
| 25 | [USD layer composition, payloads and variants](sidefx-procedural-tools-portfolio.html#tool-T25) | Interchange | missing | 64 | L2 cook | L / medium | Native versioned component/variant selection already planned in #9; add a narrow read/write adapter for a supported USD subset (units, transforms, materials, instancing, variants) that reports unsupported opinions. USD stays optional import/export, not a runtime dependency. |
| 26 | [Sparse Pyro / combustion fields](sidefx-procedural-tools-portfolio.html#tool-T26) | Simulation | missing | 62 | L3 time-series | XL / high | Bounded sparse gas solver: four-field state plus active mask; sources; advection/diffusion, buoyancy/combustion; optional authoring job; GPU compute where the fixture passes; cache checkpoints. |
| 27 | [ML Deformer (train from simulation, infer corrections)](sidefx-procedural-tools-portfolio.html#tool-T27) | Animation & rigging | missing | 60 | L3 time-series | XL / high | SurrogateSpec { drivers, outputs, error envelope, out-of-distribution detector, fallback }. Offline fit (GPL tool) uses PCA/linear basis or a small MLP; the MPL runtime infers corrections and falls back to the solver. Not a wind cartridge. |
| 28 | [Walk on Surface](sidefx-procedural-tools-portfolio.html#tool-T28) | Modeling | missing | 58 | L2 cook | M / medium | SurfaceWalker on GeoDetail triangles: project to surface, project direction to the tangent, geodesic step, re-anchor; emits curve plus frame attributes; vector-field input; deterministic seed. |
| 29 | [Gaussian Splat SOPs (H22)](sidefx-procedural-tools-portfolio.html#tool-T29) | Splats | missing | 57 | L2 cook | L / high | GaussianSet as a procedural geometry domain alongside mesh/field: attributes (centre, scale, rotation, opacity, SH), ops (filter/clip/LOD/convert-to-SDF-or-mesh), stable splat IDs and provenance. Reuse existing Gaussian render/runtime paths. |
| 30 | [MPM / granular material patch](sidefx-procedural-tools-portfolio.html#tool-T30) | Simulation | missing | 55 | L3 time-series | XL / high | Bounded MLS-MPM patch (affine particle-in-cell) on existing sparse/grid infrastructure, with material parameters (E, nu, friction, cohesion), a material-state envelope and deterministic ordering. Use only for wet soil/snow where tests demand; not a universal solver. |
| 31 | [Curve Animate](sidefx-procedural-tools-portfolio.html#tool-T31) | Animation & rigging | missing | 52 | L3 time-series | M / medium | Time-indexed curve deltas with resampled correspondence (arc length plus shape matching); interpolation and collision-free blend diagnostics; feeds SectionLoom and strand outputs. |
| 32 | [Houdini Engine Session Sync / shared-memory transport](sidefx-procedural-tools-portfolio.html#tool-T32) | Pipeline & assets | partial | 48 | L4 session | L / medium | Keep the existing semantic revision contract; add a standalone/provider session adapter only after the platform shows shared allocation, lifetime and fence ordering. No Houdini Engine SDK or licence dependency in runtime. |

Per-row contents that do not fit in the compact index:

### 01 · PolyBevel 3.0

- **Houdini doc:** [PolyBevel 3.0](https://www.sidefx.com/docs/houdini/nodes/sop/polybevel.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 95 · P0 · Now · REA depth **L2 cook**
- **Current state:** partial · New. No existing bet delivers production bevel; the supporting plan calls for operator breadth but gives no gate.
- **What to REA (black-box):** Cook a labelled cube, cylinder rim and open boundary with 0/1/2/4 segments; vary chamfer vs round, angle threshold, overlap clamp and harden normals. Record new edge/face counts, vertex positions, boundary topology, UV and material inheritance.
- **Native Rust reinvention:** Promote bevel to SopOp::PolyBevel over a shared edge/vertex Selection. Add clamp-overlap, profile and round/chamfer modes to the existing bevel_edges kernel; every result carries a TopoDelta and an attribute-policy table. CPU f32 first.
- **Owner path:** foreplay-polyamour: ops.rs, sop_dag.rs, geo_detail.rs; editor Model dock
- **Gate (proposed):** Chamfer and round areas match analytic values inside the declared tolerance; zero new non-manifold edges; 1/2-segment corners stay closed; UV seams and material IDs follow the policy; warm==cold digest; undo round-trips.
- **Effort / risk:** M / medium
- **Licence boundary:** Public docs + black-box Apprentice output only. Original Rust kernel; no HDA/OTL or Houdini network copied.
- **Delta vs existing bets/docs:** New. No existing bet delivers production bevel; the supporting plan calls for operator breadth but gives no gate.

### 02 · PolyExtrude

- **Houdini doc:** [PolyExtrude](https://www.sidefx.com/docs/houdini/nodes/sop/polyextrude.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 92 · P0 · Now · REA depth **L2 cook**
- **Current state:** partial · Extends direct-call ops into the SOP contract; no earlier bet.
- **What to REA (black-box):** Extrude one or many faces with distance and inset, per-face and pivot modes; twist and taper side walls; inspect cap winding, side/cap groups, and whether UV/material attributes follow caps vs side walls.
- **Native Rust reinvention:** SopOp::PolyExtrude over a face Selection: per-face distance/inset, taper, twist, output side/cap groups and attribute policy. Reuse extrude_faces/inset_faces and expose them as graph nodes instead of direct calls.
- **Owner path:** foreplay-polyamour: ops.rs, sop_dag.rs; editor Model dock
- **Gate (proposed):** Analytic box/grid extrusion volume and area; caps closed and outward-facing; selected region kept as a group; UV seams/material per policy; two extrusions stack; warm==cold.
- **Effort / risk:** M / medium
- **Licence boundary:** Public docs + black-box Apprentice output; original code; no HDA/OTL.
- **Delta vs existing bets/docs:** Extends direct-call ops into the SOP contract; no earlier bet.

### 03 · RBD constraint network (glue / hinge / break)

- **Houdini doc:** [RBD Solver](https://www.sidefx.com/docs/houdini/nodes/dop/rbdsolver.html) (accessed 2026-12-22)
- **Status / need / tier:** missing · 90 · P0 · Now · REA depth **L3 time-series**
- **Current state:** missing · New authoring contract. Gemini #5 (defer one global solver) does not cover it; original #5 only fits wind from Vellum motion.
- **What to REA (black-box):** Black-box a 3-body chain with glue/hinge/cone-twist constraints and break thresholds; drop and spin it. Record break order and step, parameters, collision filtering, impulses and cache/restart behaviour.
- **Native Rust reinvention:** A ConstraintGraph document keyed by stable element IDs: glue/hinge/slide/pin/friction, break threshold and collision layer. Compile per existing solver; emit deterministic ConstraintEvents. Do not unify solvers.
- **Owner path:** foreplay-physics (constraint compile); foreplay-core (schema); foreplay-polyamour (authoring); editor
- **Gate (proposed):** Three-body break at the same tick in three reruns; conservation ledger inside stated tolerance; the forbidden collision-layer pair is actually filtered; checkpoint replay; graph CPU reference vs GPU within tolerance.
- **Effort / risk:** XL / high
- **Licence boundary:** Public docs + black-box Apprentice only; original constraint schema/compiler; no HDA/OTL or solver code.
- **Delta vs existing bets/docs:** New authoring contract. Gemini #5 (defer one global solver) does not cover it; original #5 only fits wind from Vellum motion.

### 04 · Quad Remesh

- **Houdini doc:** [Quad Remesh](https://www.sidefx.com/docs/houdini/nodes/sop/quadremesh.html) (accessed 2026-12-22)
- **Status / need / tier:** missing · 88 · P0 · Now · REA depth **L2 cook**
- **Current state:** missing · New. Earlier bets assume topology exists; only ico-sphere subdivision is present.
- **What to REA (black-box):** Remesh a labelled closed high-poly object and an open sheet; vary target density, hard-edge/feature angle, symmetry and quad dominance. Record quad fraction, valence histogram, counts, boundaries, feature preservation and attribute transfer.
- **Native Rust reinvention:** First adaptive SDF-to-Surface-Nets remesh, then a quad-dominant field-aligned remesh. RemeshSpec { target_edge_m, adaptive, feature_angle_deg, symmetry }; quantise output for deterministic topology; transfer attributes and groups.
- **Owner path:** foreplay-polyamour: sparse_sdf.rs, sop_dag.rs (proposed remesh module); editor
- **Gate (proposed):** Closed in gives closed out; no self-intersection on labelled fixtures; feature-edge dihedral preserved at the declared tolerance; average edge error vs target; quad fraction on the organic fixture; unclaimed attribute regions reported.
- **Effort / risk:** XL / high
- **Licence boundary:** Public docs + black-box Apprentice; original mesher; no HDA/OTL. Existing open-source meshers stay separately licensed.
- **Delta vs existing bets/docs:** New. Earlier bets assume topology exists; only ico-sphere subdivision is present.

### 05 · RBD Material Fracture asset

- **Houdini doc:** [RBD Material Fracture](https://www.sidefx.com/docs/houdini/nodes/sop/rbdmaterialfracture.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 87 · P0 · Now · REA depth **L3 time-series**
- **Current state:** partial · New asset and transition bet; extends existing VoronoiFracture and chaos fracture rather than re-betting them.
- **What to REA (black-box):** Fracture a layered column and a pane with materials/thickness; record shard count, interior cap material, convexity, mass/inertia summary and the break response of an impact. Watch cache and restart.
- **Native Rust reinvention:** FractureSet: piece/shard IDs, interior material, convex collider proxy, mass/inertia, threshold. Pre-fracture authoring; runtime near-shard simulation plus far baked representation. Reuse the existing Voronoi/chaos-fracture kernels but add the asset contract and transition.
- **Owner path:** foreplay-polyamour: sop_dag.rs (VoronoiFracture), rock_authoring.rs; foreplay-physics chaos_fracture; foreplay-render LOD
- **Gate (proposed):** Mass/inertia ledger; intact collision equals the intact source; break at the authored impulse; shards stable at fixed tick; render and collider agree on piece IDs; far/near switch has no ID or position jump.
- **Effort / risk:** XL / high
- **Licence boundary:** Public docs + black-box Apprentice; original asset contract; no HDA/OTL/solver code.
- **Delta vs existing bets/docs:** New asset and transition bet; extends existing VoronoiFracture and chaos fracture rather than re-betting them.

### 06 · UV Flatten (seam graph + pinned charts)

- **Houdini doc:** [UV Flatten](https://www.sidefx.com/docs/houdini/nodes/sop/uvflatten.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 86 · P0 · Now · REA depth **L2 cook**
- **Current state:** partial · New authoring item. #7 routes charts to material but never builds flattening/pinning; the foil adapter already unwraps as a first slice.
- **What to REA (black-box):** Cut a two-chart hard-surface mesh on pinned seams, unwrap, re-pin a loop and vary seam cuts. Record UV orientation, overlap, angle/area distortion summaries, chart segmentation and persistence of chart ids across a small topology edit.
- **Native Rust reinvention:** Make seams and pins first-class UvChart data tied to stable edge IDs; keep foil-core for the solve but add persistent chart IDs, provenance and local recook. Expose distortion per chart and make it visible.
- **Owner path:** foreplay-polyamour: uv_atlas.rs, geo_detail.rs; editor UV tool
- **Gate (proposed):** No flipped or overlapping charts; signed area consistent; pinned chart stays put; chart ids survive or report a split; angle-distortion p95 inside the declared threshold; source faces and seams round-trip.
- **Effort / risk:** M / medium
- **Licence boundary:** Existing foil-core pin stays as-is; behaviour from public docs; original wrapper/chart layer; no HDA/OTL.
- **Delta vs existing bets/docs:** New authoring item. #7 routes charts to material but never builds flattening/pinning; the foil adapter already unwraps as a first slice.

### 07 · HDA-style typed recipe interface (parameters, ports, presets)

- **Houdini doc:** [Digital assets](https://www.sidefx.com/docs/houdini/assets/intro.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 86 · P0 · Now · REA depth **L1 metadata**
- **Current state:** partial · Goes beyond the existing .fhda bindings and validation; the TOP archive-migration proposal only covers older packages.
- **What to REA (black-box):** Promote a small graph's parameters: typed range/unit/enum/help/groups, two presets, a rename/migration, exposed ports; inspect validation and how the interface is displayed. Use public type-property/parameter docs and the Apprentice parameter UI.
- **Native Rust reinvention:** Extend .fhda with FhdaInterface: typed input/output ports, ParamSpec (label, unit, range, enum, help, group, visible-when), presets, version and migration. Generate editor UI, validation and docs from that one schema.
- **Owner path:** foreplay-polyamour: sop_dag.rs; foreplay-editor; foreplay-harness
- **Gate (proposed):** Three shipped assets expressed with no bespoke UI code; UI and harness produce the same digest for the same values; out-of-range/enum inputs rejected before cooking; old parameter version migrates; unknown params give a named diagnostic.
- **Effort / risk:** M / low
- **Licence boundary:** Public docs; original schema and UI generation; no HDA/OTL import or distribution.
- **Delta vs existing bets/docs:** Goes beyond the existing .fhda bindings and validation; the TOP archive-migration proposal only covers older packages.

### 08 · Vellum constraint authoring (cloth, hair, grains, wires)

- **Houdini doc:** [Vellum Constraints](https://www.sidefx.com/docs/houdini/nodes/sop/vellumconstraints.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 85 · P0 · Now · REA depth **L3 time-series**
- **Current state:** partial · Extends #5 (fit wind modes from Vellum motion) to the missing authoring layer. No global solver unification.
- **What to REA (black-box):** Black-box a pinned cloth strip, stitched panels, a wire and a small grain pile under gravity/wind; record stretch/bend/pin behaviour, seam opening, collisions, parameter ranges and timings.
- **Native Rust reinvention:** Author constraints and material presets as units-bearing ConstraintGraph data compiled to existing cloth/Continuum solvers. Add panels/seams, attachment pins and breakable constraints; keep solver specialisation; reuse vellum_gpu, the cloth path and persona groom links.
- **Owner path:** foreplay-render: vellum_gpu.rs, continuum.rs; foreplay-physics; foreplay-core constraint schema
- **Gate (proposed):** Pinned strip stays pinned; seam opening <=1 mm p95 in the declared pose; gravity drape time/distance within tolerance of reference; no energy growth; wind response; restart; penetration inside tolerance in the fixed case.
- **Effort / risk:** XL / high
- **Licence boundary:** Public docs + black-box Apprentice; original authoring layer; no HDA/OTL/solver code.
- **Delta vs existing bets/docs:** Extends #5 (fit wind modes from Vellum motion) to the missing authoring layer. No global solver unification.

### 09 · Copernicus bake geometry textures (cage / normal / AO / ID)

- **Houdini doc:** [Bake Geometry Textures](https://www.sidefx.com/docs/houdini/nodes/cop/bakegeometrytextures.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 84 · P1 · Next · REA depth **L2 cook**
- **Current state:** partial · Builds on render-research R2 and MatSynth bake proposals; no cage/normal/AO/ID bake product exists today.
- **What to REA (black-box):** Bake a high-poly slab to a low-poly chart with a cage; vary ray range, cage offset and UV padding. Record tangent-normal space, AO/height/curvature/material-ID outputs, miss counts, seams and gutters.
- **Native Rust reinvention:** BakeSpec { source, target, cage, ray_margin, maps, denoise } over existing BVH/lightmapper infrastructure. Emit typed linear maps, per-texel coverage/first-hit diagnostics and chart IDs; no new image graph needed initially.
- **Owner path:** foreplay-render: lightmapper_bake, rays_house, causal_matsynth; foreplay-polyamour: live_bakers; editor bake UI
- **Gate (proposed):** Coverage above threshold with hit/miss classified; tangent-frame handedness consistent; normal round-trip on a known plane; material-ID pixels exact; padding valid through a mip chain; cage misses name their texels; re-bake reuses chart IDs.
- **Effort / risk:** L / medium
- **Licence boundary:** Public docs; original baking code; OpenVDB or USD only as optional Apache-2.0/attribution-aware references.
- **Delta vs existing bets/docs:** Builds on render-research R2 and MatSynth bake proposals; no cage/normal/AO/ID bake product exists today.

### 10 · Sweep + Loft + Resample

- **Houdini doc:** [Sweep](https://www.sidefx.com/docs/houdini/nodes/sop/sweep.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 83 · P1 · Next · REA depth **L2 cook**
- **Current state:** partial · Generalises #3's Flora organ profiles to all modeling; no prior general SOP sweep bet.
- **What to REA (black-box):** Sweep 2D sections along a 3D curve with scale/twist; loft three profiles; resample by length. Record cross-section frames, closed-section closure, UVs, caps and attributes.
- **Native Rust reinvention:** SectionLoom: arc-length resampling, rotation-minimising frames, multi-profile loft, caps, UV layout and attribute interpolation, generalising the Flora organ sampler instead of cloning a node.
- **Owner path:** foreplay-polyamour: arbor_geometry.rs (source sampler), new geometry module; foreplay-flora
- **Gate (proposed):** Straight sweep matches analytic tube area/volume; no unintended twist over a 3/4 turn; closed profiles close with no seam; resampled segment lengths uniform; attributes follow stations; warm==cold.
- **Effort / risk:** M / medium
- **Licence boundary:** Public docs; original curve/section code; no HDA/OTL.
- **Delta vs existing bets/docs:** Generalises #3's Flora organ profiles to all modeling; no prior general SOP sweep bet.

### 11 · Topology cut / bridge / fill / loop

- **Houdini doc:** [PolyBridge](https://www.sidefx.com/docs/houdini/nodes/sop/polybridge.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 82 · P1 · Next · REA depth **L2 cook**
- **Current state:** partial · New graph operators over existing direct calls; no prior bet covers these edits.
- **What to REA (black-box):** Loop-cut a cylinder at a fraction, bridge two boundary loops, fill a hole and knife a face. Record new edge loops, winding, boundary-closure state, UV seams, groups and normals.
- **Native Rust reinvention:** SopOp::LoopCut/Knife/BridgeLoops/FillHoles driven by Selection; every result returns TopoDelta; cap n-gons allowed but tagged for optional triangulation; preserve winding and interpolate attributes by policy.
- **Owner path:** foreplay-polyamour: ops.rs, sop_dag.rs, geo_detail.rs
- **Gate (proposed):** Labels classify all new elements; no zero-area or inverted faces; bridge matches loop count or fails with a diagnostic; fill closes boundaries; existing loop_cut/knife regressions stay green; undo persists.
- **Effort / risk:** M / medium
- **Licence boundary:** Public docs; original operators; no HDA/OTL.
- **Delta vs existing bets/docs:** New graph operators over existing direct calls; no prior bet covers these edits.

### 12 · VDB Reshape / SDF morphology (offset, dilate, erode, smooth)

- **Houdini doc:** [VDB Reshape SDF](https://www.sidefx.com/docs/houdini/nodes/sop/vdbreshapesdf.html) (accessed 2026-12-22)
- **Status / need / tier:** missing · 82 · P1 · Next · REA depth **L2 cook**
- **Current state:** missing · #6 (sparse cliff edits) uses VDB but never adds the filter/morphology family; new.
- **What to REA (black-box):** Offset, dilate/erode, smooth and reshape an analytic sphere/capsule SDF. Record signed-distance error, band width, brick occupancy, seams and conversion to mesh.
- **Native Rust reinvention:** Add SdfOp::{Offset,Smooth,Reshape,Resample} to GpuSparseSdfTree (quantised i8 narrow band): widen the band, dirty bricks with a halo, use tile-local kernels; CPU then WGSL. Every op declares its error envelope.
- **Owner path:** foreplay-polyamour: sparse_sdf.rs; foreplay-render for WGSL
- **Gate (proposed):** Sphere offset thickness inside the declared voxel error; volume change tracks offset; no seam cracks; unaffected bricks keep identity; conversions match a fresh build after a local edit; warm==cold.
- **Effort / risk:** L / medium
- **Licence boundary:** Public docs + black-box; original kernels; no OpenVDB/Houdini code copied (OpenVDB is Apache-2.0 if separately adopted).
- **Delta vs existing bets/docs:** #6 (sparse cliff edits) uses VDB but never adds the filter/morphology family; new.

### 13 · Node Info, CookTrace and attribute visualizers

- **Houdini doc:** [Node Info](https://www.sidefx.com/docs/houdini/network/info.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 82 · P1 · Next · REA depth **L2 cook**
- **Current state:** partial · Moonshot #1 traced a face; this is the missing everyday diagnostic product. The spreadsheet itself exists — do not rebuild it.
- **What to REA (black-box):** On a small graph with one heavy node, inspect per-node cook time, cache hits, sizes and attribute writer; compare attribute tables with viewport visualizers. Use public Performance Monitor, Node Info and Geometry Spreadsheet behaviour.
- **Native Rust reinvention:** Emit CookTrace events { node, input hash, wall time, bytes, cache hit, GPU interval } from the existing SopDag; add a node-info overlay, an attribute-writer index from TopoDelta/op manifests, and a small typed visualizer system.
- **Owner path:** foreplay-polyamour: sop_dag.rs; foreplay-editor: spreadsheet.rs, viewport_3d.rs; foreplay-harness
- **Gate (proposed):** Node times reconcile with the host timer; profiler off adds no cost; >=95% of displayed attributes report a writer; before/after attribute diff; visualizers render without changing geometry; trace replays.
- **Effort / risk:** L / low
- **Licence boundary:** Public docs; original trace/UI; no HDA/OTL.
- **Delta vs existing bets/docs:** Moonshot #1 traced a face; this is the missing everyday diagnostic product. The spreadsheet itself exists — do not rebuild it.

### 14 · VEX spatial and geometry-building intrinsics

- **Houdini doc:** [VEX](https://www.sidefx.com/docs/houdini/vex/) (accessed 2026-12-22)
- **Status / need / tier:** partial · 81 · P1 · Next · REA depth **L2 cook**
- **Current state:** partial · Gemini #3 optimises the existing pure subset; this adds missing semantics (arrays, field sample, topology creation).
- **What to REA (black-box):** In a wrangle, call nearpoints returning an array, xyzdist, sample a volume, add/remove points and prims, set attributes. Record arrays, deterministic ordering, error paths and budget behaviour; compare public VEX function semantics.
- **Native Rust reinvention:** Extend WrangleVM: bounded array values, deterministic spatial index, field sampling, geometry-build ops and writer sets (addpoint, setpointattrib). Keep pure functions CPU/WGSL-identical; budgets and typed errors.
- **Owner path:** foreplay-polyamour: wrangle_vm.rs, geo_detail.rs
- **Gate (proposed):** Conformance table for the new intrinsics; sorted neighbour order stable across worker counts; add/remove changes the element map and is reported by TopoDelta; budget overflow is an error not a panic; pure subset matches WGSL.
- **Effort / risk:** L / medium
- **Licence boundary:** Public VEX function semantics as a spec; original VM; no VEX implementation code copied.
- **Delta vs existing bets/docs:** Gemini #3 optimises the existing pure subset; this adds missing semantics (arrays, field sample, topology creation).

### 15 · UV Layout / UDIM / texel density

- **Houdini doc:** [UV Layout](https://www.sidefx.com/docs/houdini/nodes/sop/uvlayout.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 80 · P1 · Next · REA depth **L2 cook**
- **Current state:** partial · Extends the existing foil adapter's documented limits (single-tile chart, per-chart density, no trim-repack); not a new unwrap.
- **What to REA (black-box):** Pack four charts with padding; request a texel density that needs two UDIM tiles; record pages, gutters, coverage, density spread and the failure message when a chart cannot fit.
- **Native Rust reinvention:** UvPackSpec { resolution, margin_px, target_density, tile_grid, charts } with explicit page IDs, mip-safe gutters and per-chart density receipts. Keep foil-core as solver; extend its 1024-grid single-tile limits with our paging rules.
- **Owner path:** foreplay-polyamour: uv_atlas.rs; foreplay-render: lightmapper_bake (UV2 consumer)
- **Gate (proposed):** No overlaps; coverage above threshold; requested density honoured per chart or type-errored; gutters valid through the mip range; multi-page assignments stable; UV2 stays valid; receipts count the same as before.
- **Effort / risk:** M / medium
- **Licence boundary:** Existing foil-core pin; original paging layer; public docs; no HDA/OTL.
- **Delta vs existing bets/docs:** Extends the existing foil adapter's documented limits (single-tile chart, per-chart density, no trim-repack); not a new unwrap.

### 16 · Biped Retarget (KineFX)

- **Houdini doc:** [Biped Retarget](https://www.sidefx.com/docs/houdini/nodes/sop/kinefx--biped_retarget.html) (accessed 2026-12-22)
- **Status / need / tier:** missing · 78 · P1 · Next · REA depth **L3 time-series**
- **Current state:** missing · Extends #4 (socket components) to motion transfer; no previous retarget bet.
- **What to REA (black-box):** Retarget a walk between two skeletons of different proportions using groups/T-pose inputs; record joint-angle outputs, foot-contact error and clipping; compare with simple rotation copy.
- **Native Rust reinvention:** RetargetSpec { joint map, rest-pose groups, IK chains, reach, root policy } plus full-body IK correction after normalized root-relative mapping. Stable joint IDs; bake the clip; name the broken group if mapping is incomplete.
- **Owner path:** foreplay-core: skeleton_modifiers.rs; foreplay-persona: rig_eval.rs; foreplay-polyamour: kinefx.rs
- **Gate (proposed):** Foot contact p95 <=2 cm on the owned clip; no joint-limit violation; retarget -> bake -> reopen digest; determinism; missing joint map names the group.
- **Effort / risk:** L / medium
- **Licence boundary:** Public docs; original retarget solver; no HDA/OTL.
- **Delta vs existing bets/docs:** Extends #4 (socket components) to motion transfer; no previous retarget bet.

### 17 · Subdivide with creases and boundaries

- **Houdini doc:** [Subdivide](https://www.sidefx.com/docs/houdini/nodes/sop/subdivide.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 77 · P1 · Next · REA depth **L2 cook**
- **Current state:** partial · Exposes a modifier as a SOP and adds the missing crease/boundary rules; no bet covers it.
- **What to REA (black-box):** Subdivide a cube and a bordered patch at levels 1-3 with crease edges/vertices and boundary modes; record corner positions, boundary shape and limit behaviour.
- **Native Rust reinvention:** SopOp::Subdivide over the existing Catmull-Clark/simple PolyModifier, adding crease weights, boundary interpolation, per-edge rules and group outputs; subdivision-aware attribute interpolation; optional limit-surface display.
- **Owner path:** foreplay-polyamour: modifiers.rs, ops.rs, sop_dag.rs; editor
- **Gate (proposed):** Cube Catmull-Clark positions match known values; crease weight increases sharpness monotonically; boundaries remain bounded; UV seams stay; volume converges; 4 fixtures; warm==cold.
- **Effort / risk:** M / medium
- **Licence boundary:** Public docs; original subdivision code; no HDA/OTL.
- **Delta vs existing bets/docs:** Exposes a modifier as a SOP and adds the missing crease/boundary rules; no bet covers it.

### 18 · Connectivity classes and UV islands

- **Houdini doc:** [Connectivity](https://www.sidefx.com/docs/houdini/nodes/sop/connectivity.html) (accessed 2026-12-22)
- **Status / need / tier:** missing · 76 · P1 · Next · REA depth **L2 cook**
- **Current state:** missing · New; no existing operator or bet covers connected components.
- **What to REA (black-box):** Classify connected components and UV islands on a split-asset mesh; delete an edge and observe classes. Record class attribute type/range, counts and how the class is used by groups.
- **Native Rust reinvention:** SopOp::Connectivity { class_attr, use_uv_islands } writes deterministic class keys from stable element IDs; cached union-find adjacency; Selection can reference a class; feeds per-piece cooking.
- **Owner path:** foreplay-polyamour: sop_dag.rs, geo_detail.rs, selectors.rs
- **Gate (proposed):** Components match the labelled six-piece fixture; class order deterministic; after a deleted edge counts update; no vertex duplication; class survives a warm cook; per-piece cook uses it unchanged.
- **Effort / risk:** S / low
- **Licence boundary:** Public docs; original union-find/operator; no HDA/OTL.
- **Delta vs existing bets/docs:** New; no existing operator or bet covers connected components.

### 19 · POP emission and particle lifecycle

- **Houdini doc:** [POP Solver](https://www.sidefx.com/docs/houdini/nodes/dop/popsolver.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 74 · P1 · Next · REA depth **L3 time-series**
- **Current state:** partial · Adds the missing authored lifecycle to existing VFX particles; not in the 12 bets.
- **What to REA (black-box):** Emit from points and a volume with birth/life ranges, advect through a velocity field and kill on collision; record counts by age, paths, seed reproducibility and event counts.
- **Native Rust reinvention:** ParticleRecipe (sources, birth, life, forces, field advection, collision, death, events) compiled to GPU particle storage; stable (source, birth tick, slot) IDs; sparse pages; deterministic per-source RNG streams.
- **Owner path:** foreplay-render: continuum_vfx.rs; foreplay-core for the recipe schema
- **Gate (proposed):** Birth/death counts exact; identical on replay and across worker order; mass ledger; emitter edit invalidates only affected pages/IDs; checkpoint restart; fixed-case budget.
- **Effort / risk:** L / medium
- **Licence boundary:** Public docs; original recipe/IDs; no HDA/OTL.
- **Delta vs existing bets/docs:** Adds the missing authored lifecycle to existing VFX particles; not in the 12 bets.

### 20 · Joint rotate and pose-space correctives

- **Houdini doc:** [Joint Rotate Corrective](https://www.sidefx.com/docs/houdini/character/kinefx/rig_components/jointrotatecorrective.html) (accessed 2026-12-22)
- **Status / need / tier:** missing · 72 · P1 · Next · REA depth **L3 time-series**
- **Current state:** missing · Original #4 is socket/rig components; no corrective-shape bet.
- **What to REA (black-box):** Rotate an elbow/knee through 0-90 degrees; record the volume collapse and corrective target. Vary driver joint and blend radius; observe when it applies relative to skinning.
- **Native Rust reinvention:** CorrectiveSpec { drivers, angle ranges, residual targets, falloff } evaluated after skinning in a fixed order; compact per-bind-pose deltas; apply after LBS and before final normals; inspectable weights.
- **Owner path:** foreplay-persona: rig_eval.rs; foreplay-polyamour: kinefx.rs; foreplay-render skin
- **Gate (proposed):** Improves elbow-collapse volume vs LBS on held-out angles; no seam gaps at the joint; declared delta storage; correctives survive LOD; deterministic; fallback when drivers are missing.
- **Effort / risk:** M / medium
- **Licence boundary:** Public docs; original corrective basis; no HDA/OTL.
- **Delta vs existing bets/docs:** Original #4 is socket/rig components; no corrective-shape bet.

### 21 · Find Shortest Path

- **Houdini doc:** [Find Shortest Path](https://www.sidefx.com/docs/houdini/nodes/sop/findshortestpath.html) (accessed 2026-12-22)
- **Status / need / tier:** missing · 70 · P1 · Next · REA depth **L2 cook**
- **Current state:** missing · New; not in earlier bets.
- **What to REA (black-box):** Find a path between two points across a grid with an obstacle and an optional edge cost; record path order, length, tie handling and unreachable handling.
- **Native Rust reinvention:** SopOp::FindShortestPath on the existing adjacency with edge-length or cost attribute; deterministic tie-breaking; returns a curve with stable element references and optional per-segment attribute sampling.
- **Owner path:** foreplay-polyamour: sop_dag.rs, selectors.rs
- **Gate (proposed):** Grid-path length equals analytic value; obstacle avoided; unreachable returns a typed result; two cost metrics differ correctly; path starts/ends at requested elements; round-trip; worker-order independent.
- **Effort / risk:** S / low
- **Licence boundary:** Public docs; original path solver; no HDA/OTL.
- **Delta vs existing bets/docs:** New; not in earlier bets.

### 22 · Convert VDB with adaptive meshing

- **Houdini doc:** [Convert VDB](https://www.sidefx.com/docs/houdini/nodes/sop/convertvdb.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 68 · P2 · Later · REA depth **L2 cook**
- **Current state:** partial · Hardens the existing fixed Surface Nets path; #6 never addresses meshing quality.
- **What to REA (black-box):** Convert a sphere and a sharp box SDF at three resolutions; vary adaptivity/iso/sharpen options; record triangle count, Hausdorff/volume error, sharp edges, manifoldness and seams.
- **Native Rust reinvention:** MeshingPolicy { iso, adaptive, error_bound, sharpen, feature_angle } on convert: dual-contouring/Hermite or adaptive Surface Nets; attribute transfer; per-chunk deterministic topology; claim an error bound.
- **Owner path:** foreplay-polyamour: sparse_sdf.rs (convert_vdb); foreplay-render WGSL
- **Gate (proposed):** Volume/area error inside the declared budget; box edge dihedral recovered; adaptive mesh meets the error bound with fewer triangles than fixed on the smooth fixture; manifold; seams closed; warm==cold.
- **Effort / risk:** L / medium
- **Licence boundary:** Public docs; original mesher; no HDA/OTL.
- **Delta vs existing bets/docs:** Hardens the existing fixed Surface Nets path; #6 never addresses meshing quality.

### 23 · Blend Shapes / Sequence Blend

- **Houdini doc:** [Blend Shapes 2.0](https://www.sidefx.com/docs/houdini/nodes/sop/blendshapes.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 66 · P2 · Later · REA depth **L2 cook**
- **Current state:** partial · Persona has blendshapes; a general mesh SOP blend is missing — new.
- **What to REA (black-box):** Blend two same-topology shapes by point attribute/delta weights and sequence-blend three; record positions, normals, UV and the error for wrong topology.
- **Native Rust reinvention:** SopOp::BlendShapes using stable point correspondence/point IDs with a weight attribute, plus SequenceBlend; validate correspondence; normals recomputed by rule; share with Persona's blendshape evaluator.
- **Owner path:** foreplay-polyamour: sop_dag.rs; foreplay-persona: rig_eval.rs
- **Gate (proposed):** Weight 0/0.5/1 exact on positions; topology mismatch errors explicitly; normals follow; sequence endpoints equal inputs; blend-array memory reported; warm digest.
- **Effort / risk:** S / low
- **Licence boundary:** Public docs; original blend op; no HDA/OTL.
- **Delta vs existing bets/docs:** Persona has blendshapes; a general mesh SOP blend is missing — new.

### 24 · Compiled cook regions (compiled blocks)

- **Houdini doc:** [Compiled blocks](https://www.sidefx.com/docs/houdini/model/compile.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 65 · P2 · Later · REA depth **L2 cook**
- **Current state:** partial · Gemini #3 covers algebraic rewrites; #2 covers partition recook; GPU-resident compilation is new.
- **What to REA (black-box):** Mark a chain of pure point wrangles plus transforms; cook with edits at three scopes; observe whether the chain is compiled/resident, what is recooked, wall/GPU time. Use public compiled-block info and the performance monitor.
- **Native Rust reinvention:** CompiledRegion in SopDag: an acyclic pure-op subset with declared per-element/partition scope, shader/pipeline cache and CPU fallback; reuse WrangleVM::to_wgsl. Explicit read/write/halo contracts.
- **Owner path:** foreplay-polyamour: sop_dag.rs, wrangle_vm.rs
- **Gate (proposed):** Same output as unfused within tolerance; no wrong-cache hit; an edit touches only its declared partitions; measured speedup on the real chain (report, do not promise); fallback works when shader compile fails.
- **Effort / risk:** L / high
- **Licence boundary:** Public docs; original compile/caching; no HDA/OTL.
- **Delta vs existing bets/docs:** Gemini #3 covers algebraic rewrites; #2 covers partition recook; GPU-resident compilation is new.

### 25 · USD layer composition, payloads and variants

- **Houdini doc:** [USD basics (Solaris)](https://www.sidefx.com/docs/houdini/solaris/usd.html) (accessed 2026-12-22)
- **Status / need / tier:** missing · 64 · P2 · Later · REA depth **L2 cook**
- **Current state:** missing · #9 already owns instancing/variants; this adds the concrete composition probe and adapter boundary.
- **What to REA (black-box):** Open a tiny authored stage with reference/payload/variant and two layers; record how opinions resolve, units, instancing and flattening. Use public USD basics and a self-authored stage only.
- **Native Rust reinvention:** Native versioned component/variant selection already planned in #9; add a narrow read/write adapter for a supported USD subset (units, transforms, materials, instancing, variants) that reports unsupported opinions. USD stays optional import/export, not a runtime dependency.
- **Owner path:** foreplay-export: USD adapter; foreplay-ir; foreplay-polyamour: io.rs
- **Gate (proposed):** Round-trip the subset with every unsupported field reported; 10k-instance six-prototype fixture (already #9); variant selection and layer ordering; meter-space bounds; stable ids.
- **Effort / risk:** L / medium
- **Licence boundary:** OpenUSD's Apache-2.0-based licence and NOTICE apply if adopted; authoring adapter only; no USD runtime requirement; public docs for behaviour.
- **Delta vs existing bets/docs:** #9 already owns instancing/variants; this adds the concrete composition probe and adapter boundary.

### 26 · Sparse Pyro / combustion fields

- **Houdini doc:** [Pyro Solver (Sparse)](https://www.sidefx.com/docs/houdini/nodes/dop/pyrosolver_sparse.html) (accessed 2026-12-22)
- **Status / need / tier:** missing · 62 · P2 · Later · REA depth **L3 time-series**
- **Current state:** missing · No prior bet; the roadmap only mentions Pyro as future coverage.
- **What to REA (black-box):** Smoke/fire box source; record density, temperature, velocity, active mask, buoyancy, turbulence, timings and restart. Use public sparse-solver parameter docs; no asset inspection.
- **Native Rust reinvention:** Bounded sparse gas solver: four-field state plus active mask; sources; advection/diffusion, buoyancy/combustion; optional authoring job; GPU compute where the fixture passes; cache checkpoints.
- **Owner path:** foreplay-render: continuum/fluid modules; foreplay-core jobs; proposed gas module
- **Gate (proposed):** Plume vs reference inside an error ledger; divergence near zero; mass/energy ledger; active-cell fraction; identical restart; runtime budget; smaller case matches a reference.
- **Effort / risk:** XL / high
- **Licence boundary:** Public docs; original solver; no HDA/OTL/solver code; H22 GPU Pyro is reference only.
- **Delta vs existing bets/docs:** No prior bet; the roadmap only mentions Pyro as future coverage.

### 27 · ML Deformer (train from simulation, infer corrections)

- **Houdini doc:** [ML Deformer case study (H20.5)](https://www.sidefx.com/docs/houdini/ml/train_solutions/mldeformer.html) (accessed 2026-12-22)
- **Status / need / tier:** missing · 60 · P2 · Later · REA depth **L3 time-series**
- **Current state:** missing · Gemini #7 is learned FX; this is a general simulation-to-deformer compiler.
- **What to REA (black-box):** Train a deformer from a generated pose set with the Apprentice ML workflow (public docs), apply to held-out poses; record inference residual, bounds and required input drivers. Stay at docs/black-box level.
- **Native Rust reinvention:** SurrogateSpec { drivers, outputs, error envelope, out-of-distribution detector, fallback }. Offline fit (GPL tool) uses PCA/linear basis or a small MLP; the MPL runtime infers corrections and falls back to the solver. Not a wind cartridge.
- **Owner path:** foreplay-export (fit); foreplay-persona: rig_eval; foreplay-render
- **Gate (proposed):** Held-out pose error vs high-fidelity sim; beats an LBS baseline; inference below solver cost; out-of-domain pose caught and falls back; deterministic artifact; size and training-data digest recorded.
- **Effort / risk:** XL / high
- **Licence boundary:** Public docs only; original training/inference; training data ours; offline fit in GPL-side tools; MPL runtime has no GPL dep.
- **Delta vs existing bets/docs:** Gemini #7 is learned FX; this is a general simulation-to-deformer compiler.

### 28 · Walk on Surface

- **Houdini doc:** [Walk on Surface (Houdini 22)](https://www.sidefx.com/products/whats-new-in-h22/) (accessed 2026-12-22)
- **Status / need / tier:** missing · 58 · P2 · Later · REA depth **L2 cook**
- **Current state:** missing · New; Gemini #9 covers grammar growth, not general surface walking.
- **What to REA (black-box):** Walk a curve over a hill/saddle from seeds with direction and vector-field modes; record step length, surface gap, termination at boundary, samples/frames.
- **Native Rust reinvention:** SurfaceWalker on GeoDetail triangles: project to surface, project direction to the tangent, geodesic step, re-anchor; emits curve plus frame attributes; vector-field input; deterministic seed.
- **Owner path:** foreplay-polyamour: new geometry query module; foreplay-terrain for HF input
- **Gate (proposed):** Stays within the distance tolerance of the surface; step lengths within tolerance; terminates at boundary; saddle path stable; two fields give different labelled outputs; no loop; restart.
- **Effort / risk:** M / medium
- **Licence boundary:** Public H22 notes; original code; no HDA/OTL.
- **Delta vs existing bets/docs:** New; Gemini #9 covers grammar growth, not general surface walking.

### 29 · Gaussian Splat SOPs (H22)

- **Houdini doc:** [Houdini 22 Gaussian Splats](https://www.sidefx.com/products/whats-new-in-h22/gaussian-splats/) (accessed 2026-12-22)
- **Status / need / tier:** missing · 57 · P2 · Later · REA depth **L2 cook**
- **Current state:** missing · Gemini #2 covers hybrid SDF/mesh/splats as output choice; this is the H22 authoring surface.
- **What to REA (black-box):** Import a self-authored small splat set; clip by region and scalar field; instance; combine with mesh; record count, bounds, visual before/after and memory. Use H22 public GSplat docs.
- **Native Rust reinvention:** GaussianSet as a procedural geometry domain alongside mesh/field: attributes (centre, scale, rotation, opacity, SH), ops (filter/clip/LOD/convert-to-SDF-or-mesh), stable splat IDs and provenance. Reuse existing Gaussian render/runtime paths.
- **Owner path:** foreplay-polyamour geometry; foreplay-render gaussian_causal_splats; foreplay-flora splat paths
- **Gate (proposed):** Clipping touches only declared splats; count/opacity/coverage budget; stable IDs; generated collider/silhouette check; LOD switch; memory and frame time recorded; no regression to mesh path.
- **Effort / risk:** L / high
- **Licence boundary:** Public H22 notes; original ops; no HDA/OTL or shipped splat assets.
- **Delta vs existing bets/docs:** Gemini #2 covers hybrid SDF/mesh/splats as output choice; this is the H22 authoring surface.

### 30 · MPM / granular material patch

- **Houdini doc:** [MPM Solver](https://www.sidefx.com/docs/houdini/nodes/sop/mpmsolver.html) (accessed 2026-12-22)
- **Status / need / tier:** missing · 55 · P2 · Later · REA depth **L3 time-series**
- **Current state:** missing · Gemini #5 deferred a single unified solver; this is a bounded local experiment, not that.
- **What to REA (black-box):** A granular column and a snow patch under gravity; record yield, angle of repose, mass, volume; optionally water coupling. Use public MLS-MPM parameter descriptions only.
- **Native Rust reinvention:** Bounded MLS-MPM patch (affine particle-in-cell) on existing sparse/grid infrastructure, with material parameters (E, nu, friction, cohesion), a material-state envelope and deterministic ordering. Use only for wet soil/snow where tests demand; not a universal solver.
- **Owner path:** foreplay-physics / foreplay-render continuum; foreplay-core schema
- **Gate (proposed):** Mass loss <=1% in the fixed case; angle of repose within tolerances; water-coupling ledger; fixed-tick digest; budget; comparison with a high-resolution reference.
- **Effort / risk:** XL / high
- **Licence boundary:** Public docs + papers; original kernel; no HDA/OTL/solver code.
- **Delta vs existing bets/docs:** Gemini #5 deferred a single unified solver; this is a bounded local experiment, not that.

### 31 · Curve Animate

- **Houdini doc:** [Houdini 22 Curve Animate](https://www.sidefx.com/products/whats-new-in-h22/) (accessed 2026-12-22)
- **Status / need / tier:** missing · 52 · P2 · Later · REA depth **L3 time-series**
- **Current state:** missing · H22 feature; not covered by any bet.
- **What to REA (black-box):** Animate curve point positions, tangents and topology counts across 3 frames; record interpolation quality, correspondence, and whether self-intersection is avoided.
- **Native Rust reinvention:** Time-indexed curve deltas with resampled correspondence (arc length plus shape matching); interpolation and collision-free blend diagnostics; feeds SectionLoom and strand outputs.
- **Owner path:** foreplay-polyamour curves / arbor_geometry; foreplay-editor timeline
- **Gate (proposed):** Frame samples interpolate exactly at keyed times; no correspondence jumps; surfaces built from animated sections stay closed; no self-intersection on the owned test; data round-trips.
- **Effort / risk:** M / medium
- **Licence boundary:** Public H22 notes; original code; no HDA/OTL.
- **Delta vs existing bets/docs:** H22 feature; not covered by any bet.

### 32 · Houdini Engine Session Sync / shared-memory transport

- **Houdini doc:** [Houdini Engine sessions](https://www.sidefx.com/docs/houdini/unreal/session.html) (accessed 2026-12-22)
- **Status / need / tier:** partial · 48 · P3 · Watch · REA depth **L4 session**
- **Current state:** partial · Existing PLNK live link and Rainline publish cover the semantic core; session transport is unverified.
- **What to REA (black-box):** Open an Apprentice session and an asset; change a parameter, inspect session sync/undo/dirty state, latency and data transfer. Use only public session docs and our own asset.
- **Native Rust reinvention:** Keep the existing semantic revision contract; add a standalone/provider session adapter only after the platform shows shared allocation, lifetime and fence ordering. No Houdini Engine SDK or licence dependency in runtime.
- **Owner path:** foreplay-polyamour: live_link.rs; foreplay-platform; foreplay-player runtime
- **Gate (proposed):** Edit -> publish -> visible across processes; reconnect; stale/superseded edit rejected; bytes copied and fallback reported; no mixed revisions; session close cleans resources.
- **Effort / risk:** L / medium
- **Licence boundary:** Public docs + black-box session observation; no Houdini Engine SDK; Apprentice assets never enter the runtime; no HDA/OTL.
- **Delta vs existing bets/docs:** Existing PLNK live link and Rainline publish cover the semantic core; session transport is unverified.

## 5. Prioritised roadmap, dependencies and kill-after gates

| Wave | Tools | Depends on | Kill-after gate |
|---|---|---|---|
| **Now (P0)** | PolyBevel, PolyExtrude, RBD constraint network, Quad Remesh, RBD Material Fracture asset, UV Flatten (seam graph), HDA-style typed recipe interface, Vellum constraints | Operator contract (ports/domains/read-write/halo/TopoDelta/cache keys) for the modelling ops; a stable element-id layer for constraints, charts and fracture pieces | If two P0 fixtures cannot pass their attribute-policy/locality gates after implementation starts, stop adding operators and fix the contract. If repeated RBD break tests are not deterministic at the same tick, do not integrate into gameplay. |
| **Next (P1)** | Copernicus cage bake, Sweep/Loft, topology cut/bridge/fill, VDB reshape, Node Info/CookTrace, VEX intrinsics, UV Layout/UDIM, Biped Retarget, Subdivide creases, Connectivity, POP lifecycle, joint correctives, Find Shortest Path | P0 contract, UV chart IDs, stable rig joints, sparse field ops | Drop an item to P2 if its first probe shows the behaviour is already served by an existing path or needs a whole new solver. Retarget: kill if foot-contact p95 cannot get near 2 cm after two iterations. UV layout: kill custom paging if foil's next version supplies tile support. |
| **Later (P2)** | Convert-VDB adaptive meshing, Blend Shapes, compiled cook regions, USD composition, sparse Pyro, ML deformer, Walk on Surface, Gaussian Splat SOPs, MPM, Curve Animate | P0/P1 as noted; compiled regions need the operator read/write contract; Pyro/MPM need a bounded fixture and a stop budget | Compiled regions: kill if the measured gain on the real chain is negligible after shader-cache amortisation. Pyro/MPM: kill if the fixed fixture cannot close its ledger within the declared budget. ML: kill if a linear/PCA baseline meets the same error. |
| **Don't build yet (P3 / parked)** | Houdini Engine Session Sync adapter, any .hip/.hda importer, full USD runtime, Karma/Arnold parity, a unified global multi-physics solver, a Houdini-compatible VEX implementation, full CHOP/DAW, generic CRDT co-authoring, app-wide ML before baselines | — | Do not start until the platform demonstrates shared allocation/fence ordering (session) or a specific consumer demands USD beyond the #9 subset. Do not touch Genny anatomy. |

**Enabler (not counted as a bet):** an operator contract/manifest — every SOP declares its ports, element domains, topology effect, reads/writes, halo, cache-key inputs, attribute interpolation policy, CPU/GPU parity and cost. Without it, new modelling ops and 'piece-local recook' remain ad hoc.

## 6. Licence and provenance notes

- **Houdini Apprentice**: non-commercial; cannot share a pipeline with commercial Houdini; Apprentice-created digital assets cannot be used with Houdini Engine or Engine Indie; own scene format (.hipnc); 1080p render limit; watermark except .picnc; no third-party renderers. [Apprentice FAQ](https://www.sidefx.com/faq/apprentice/). Use it for observation only; do not commit captures or `.hipnc` files.
- **Houdini Engine** is licensed separately and is not a runtime dependency. We compare against its session model; we do not install its SDK.
- **No importing** .hip/.hipnc/.hda/.otl or any proprietary network. No code extraction, no decompiling, no reading shipped HDA internals via hython. Public manuals, public parameter UI and black-box outputs are the only REA inputs (protocol in HTML).
- **SideFX Labs** is official and open-source (hundreds of HDAs); [LICENSE](https://github.com/sideeffects/SideFXLabs/blob/Development/LICENSE.md) is BSD-style with a no-endorsement clause. Reuse requires notice and per-asset review. **MOPs** is third-party (Henry Foster), LGPL-3.0 core with a paid Plus add-on — not SideFX. Community tools are workflow references only unless separately cleared.
- **Formats**: OpenUSD is Apache-2.0-based with a trademark variation; OpenVDB is Apache-2.0; Alembic is BSD-3-Clause; MaterialX is Apache-2.0; xatlas is MIT; MikkTSpace carries its zlib-style notice. Optional adapters only; check LICENSE/NOTICE and pin versions.
- **Runtime / authoring split**: runtime crates stay MPL-2.0. Editor/export/harness/atlas/verifier are GPL-3.0-only. Never add GPL dependencies to MPL runtime crates. Offline fitting (ML) and migration tools live on the GPL side; the runtime consumes validated outputs. The existing `foil-core` pin and other third-party notices must be preserved.
- `.fhda` is our own format, not an HDA derivative. No Houdini assets or code are copied into it.

## 7. What would make us better than UE + Blender + Houdini combined

The testable thesis is **one typed revisioned recipe graph, many products, one clock**: authoring (Polymour/editor/MCP) and runtime consume the same validated recipe; stable element/chart/piece/constraint IDs survive recooks; operators declare read/write sets, partitions, halos and cache keys; one committed revision derives render mesh, collider, navigation, water/smoke fields and audio; publication is atomic at a tick/frame boundary while gameplay continues; CPU authority and GPU kernels share a stated numeric contract. Then measure: edit→visible latency, pages/nodes not recooked, bytes not shipped, state preserved, render/collider/water agreement, deterministic replay. Be honest that Houdini has more operators/solver maturity, Blender has the modelling/UV/rig user base, and Unreal has runtime/console/content depth. We only win where a shared live procedural asset contract is the thing the user needs; a 1,000× local-edit claim on one fixture is not a whole-frame claim.

## 8. Unknowns and next probes

- No new benchmark was run; all gates and scores are proposals. Prior receipts remain the baseline.
- hython at 22.0.540 was called for a node-catalog metadata read on 2026-12-22 and returned `No licenses could be found`. Retry when the Apprentice licence is live; record only public node/parameter metadata.
- Houdini behaviour statments come from public manuals/what's-new pages and the documented 22.0.540 session; not re-run for every node. Some docs pages are for an older build.
- Effort/risk are relative estimates, not quotes. Current-file inventory is a source read, not a build/test run.
- Licences can change and notices are composite. Re-check Labs, OpenUSD, OpenVDB and community tools before adoption.
- Next probes: labelled cube → PolyBevel → PolyExtrude → Subdivide; 3-body RBD glue/hinge break ×3; retarget one walk clip; cage-bake a two-chart slab; pin/stretch/bend cloth strip; emit/advect/kill a particle batch.

---
Generated from the same data as the HTML/JSON on 2026-12-22. Houdini is a trademark of Side Effects Software; this is independent research, not endorsed by SideFX.
