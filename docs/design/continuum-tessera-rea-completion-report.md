# Continuum and Tessera — REA completion and Nanite/Niagara supersession report

**Date:** 2026-12-21  
**Mode:** ENGINE R&D / Track X convergence, not Track H parity  
**Audited checkout:** `1ef2b16ea236` (`Snapshot: Super Persona work through 2026-12-21`)  
**UE reference on this machine:** UE 5.9.0, changelist 61469031, branch `++UE5+Release-5.9`  
**Canonical spelling:** the repository module is **Tessera** (`crates/foreplay-render/src/tessera.rs`); “tessara” does not occur in the tree. This report uses Tessera.

> **Verdict.** The REA port is **not complete**, and neither tool can yet claim to supersede Nanite or Niagara on performance or visual richness. This is not because the codebase lacks algorithms: it contains unusually substantial solver and codec work. It is because **the product path is missing** — no authored schema, no validated editor/harness write path, no cook artifact, no real player consumer for Tessera, no persistent GPU render loop for Continuum, and no auditable REA coverage ledger. The current system-level verifier is red. Finish the connections, authority and evidence before adding more parallel modules.

This report is deliberately fail-closed: a capability counts as present only when a real runtime caller reaches it and a corresponding receipt exists. Source inspection, unit tests and parameter arithmetic are listed separately from rendered or measured results.

---

## 1. What the code actually does now

### 1.1 Evidence base

- Read the current sources and call sites listed throughout this report, plus the installed UE 5.9 source only as a feature inventory. No Epic code or asset is copied.
- Re-ran the focused library tests and the Megawave verifier on this checkout:

| Command | Result |
|---|---|
| `cargo test -p foreplay-render --lib -- tessera continuum --nocapture` | **19 passed, 0 failed, 614 filtered**, 14.03 s. Includes the Continuum VFX GPU/CPU parity case on Metal. |
| `cargo test -p foreplay-verifier --lib -- megawave_all_nine_suites_pass_100_percent --nocapture` | **FAILED, exit 101**, 103.40 s. `DgfBlockPool exceeded 3.5 B/tri: 5.000 B/tri`; `.fntc-v2 gate failed: ssim=0.9873, ratio=11.26x`; failure named `megawave_tessera_fntcv2_ttbtf_bobbin`. |

The failing `DgfBlockPool` fixture is an ordinary 8×8 regular grid, [built and checked at `megawave_suites.rs:1310-1355`](../../crates/foreplay-verifier/src/megawave_suites.rs#L1310-L1355) and asserted by the nine-suite test at [line 2425](../../crates/foreplay-verifier/src/megawave_suites.rs#L2425-L2437). The passing unit test uses a hand-shaped snake strip; the verifier grid is laid out in ordinary row order and produces 5.0 B/tri. This is direct evidence that the `≤3.5 B/tri` statement is input-class-dependent, not a bound. The `.fntc-v2` threshold is outside Tessera proper but shares the failing suite and must be resolved (or separated) before the suite can be used as a closure gate.

These runs do not alter source files. The worktree already contained unrelated edits; the audited engine sources were at `1ef2b16ea236`.

### 1.2 The two actual execution chains

**Tessera — encoding and planning, not drawing:**

```text
TriangulatedMesh / synthetic 6×6 grid
   -> chunk to ≤64 vertices and ≤64 triangles
   -> DgfBlockPool::push_meshlet + PackedClusterPool::push_cluster   (both CPU Vecs)
   -> no GPU buffer, bind group, pipeline or draw in tessera.rs
   -> execute_frame_plan() calls CPU cull, CPU VSM cull, CPU skinning, CPU workgraph
   -> TesseraFramePlan counters -> telemetry only
```

- The editor chunks the active Polyamour mesh and calls `register_cluster`, but ignores its `Result`; the render pass it opens has an **empty closure**. The `hardware_draw_vertices/indices` it reports are the pre-existing uncompressed mesh arrays, not Tessera draw submission. See [polyamour_model.rs:3071-3193](../../crates/foreplay-editor/src/tabs/polyamour_model.rs#L3071-L3193).
- The player creates one hand-built 6×6 terrain grid and one fabricated VeloCluster descriptor; its `TesseraFramePlan` is stored and never consumed by a renderer. See [megawave_runtime.rs:266-328](../../crates/foreplay-player/src/megawave_runtime.rs#L266-L328) and [929-957](../../crates/foreplay-player/src/megawave_runtime.rs#L929-L957).
- `TesseraClusterPipeline::execute_frame_plan` takes no `Device` or `Queue`; its `elapsed_ms` is CPU planning wall time. [tessera.rs:1771-1858](../../crates/foreplay-render/src/tessera.rs#L1771-L1858)
- There is a **real** GPU compressed-visibility path in the adjacent `nanite_compressed_visbuf.rs`: it computes software-rasterized 64-bit visibility and a deferred fixed-function procedural PBR resolve. It reads RGBA, depth, payload and routing back to CPU buffers and is exercised by tests; it is not wired to the player or to the Tessera encoder. [nanite_compressed_visbuf.rs:1947-2010](../../crates/foreplay-render/src/nanite_compressed_visbuf.rs#L1947-L2010). Calling that path “Tessera drawing” would be inaccurate.

**Continuum — several kernels and a CPU-authoritative loop, not a Niagara-class system:**

```text
hard-coded Rust config / test seed / caller Vec
   -> ContinuumWorld::step
      -> step_gpu(tier 0): recreate pipelines & buffers, step LBM/gas/particles,
         copy every output back with map_and_wait
      -> step_vpfm: only if someone manually seeded vpfm_particles
      -> tier 2 cloth: only if a caller manually replaced the default CPU solver
   -> ContinuumWorldReceipt counters
   -> no draw / renderer consumer for ContinuumStepOutput
```

- `ContinuumWorld::new` sets `flip_gpu: None` and `tier2: new_cpu()`. `advance_tiers` steps Tier 0, VPFM, then optional installed cloth; it does not step FLIP, Vellum, the Houdini upgrade pipelines, ML upres or NPS. [continuum.rs:1968-1982](../../crates/foreplay-render/src/continuum.rs#L1968-L1982), [2011-2063](../../crates/foreplay-render/src/continuum.rs#L2011-L2063), [1504](../../crates/foreplay-render/src/continuum.rs#L1504), [1976](../../crates/foreplay-render/src/continuum.rs#L1976).
- The Tier 0 GPU dispatcher copies particles, alive indices and indirect arguments back and waits every call. Shader and pipeline creation occur inside the per-call dispatcher. It is useful as a parity oracle, not as the 60 Hz persistent simulation path. [continuum_vfx.rs:937-952](../../crates/foreplay-render/src/continuum_vfx.rs#L937-L952), [824-850](../../crates/foreplay-render/src/continuum_vfx.rs#L824-L850).
- `ContinuumStepOutput` has `indirect_args` but no render path binds it. The live first-party VFX are separate systems: `FluidParticlesGpu` in Fernbank and the Oxide CPU pool, not Continuum. `MegawaveWorldRuntime` is reached by the player self-test and a test; `sync_megawave_runtime` is marked dead. [megawave_runtime.rs:805-813](../../crates/foreplay-player/src/megawave_runtime.rs#L805-L813), [hyper_draw.rs:3622-3646](../../crates/foreplay-player/src/hyper_draw.rs#L3622-L3646).

### 1.3 What is genuinely valuable and should be kept

The report is not an argument to restart. These are real assets to build from:

- **Tessera:** `DgfBlock128` exact 128 B layout and CPU codec (`tessera.rs:81-118, 283-525`); attribute-bearing `PackedClusterPool` profiles at 4/8/12/16 B per vertex (`nanite_cluster_codec.rs:52-69, 122-181`); 32-bit reverse-Z visibility pixels; software rasterizer with 256× subpixel top-left rules (`nanite_sw_raster.rs`); 2-pass Hi-Z and DAG-cut logic; cluster streaming slot/LRU logic; `GpuSparseSdfTree`; PBR and OMM research; coherent design intent for nested dielectrics.
- **Continuum:** 48 B compact particle stride and compact indirect arguments; a working 512-particle one-step GPU/CPU parity test; divergence-free curl noise; VPFM 96 B flow maps; `<32 KiB` ML volume upres; NPS surface sharpening; 3-tier LBM wind and 3D gas; FLIP, Vellum, Houdini fluid upgrades, neural cloth (all substantial but currently outside the unified step); `WorldField` snapshot handoff.
- **Existing live renderers** (`FluidParticlesGpu`, Oxide billboards) are the conversion targets once a single Continuum-owned path is chosen; do not create a third particle stack to compete with them.

None of these alone closes a Nanite/Niagara capacity; their value is as parts of an integrated path.

---

## 2. Gap ledger

Status vocabulary: **Missing** = no implementation; **Standalone** = code/tests exist but no production consumer; **CPU-only / test-only** = the path named does not perform live GPU work in a product; **Unproven** = wiring exists but no valid hardware/visual/measurement receipt. No Tessera or Continuum row below reaches **wired and proven**.

### 2.1 Tessera — against Nanite-class virtual geometry

| ID | Missing capacity | Current observed state | Required closure gate |
|---|---|---|---|
| **T-01 P0** | One live Tessera draw path: encode → DAG → cull → raster → visibility resolve → present | `execute_frame_plan` is CPU; editor render closure is empty; player plan is telemetry only. [tessera.rs:1771-1858](../../crates/foreplay-render/src/tessera.rs#L1771-L1858), [polyamour_model.rs:3171-3193](../../crates/foreplay-editor/src/tabs/polyamour_model.rs#L3171-L3193) | A real mesh is submitted to the main view through GPU indirect tessera dispatch; no CPU geometry readback in steady state; visible pixels; zero GPU validation errors; before/after frame receipt |
| **T-02 P0** | Persistent GPU resources and capability adapters | `tessera.rs` creates no buffers/pipelines (only WGSL strings). Default capability probe is CPU fallback (`device_type: Cpu`). [wgpu_backend.rs:387-394](../../crates/foreplay-render/src/wgpu_backend.rs#L387-L394) | Persistent pipeline/bind-group/buffer lifetime; capability-selected HW/SW path; explicit unsupported fallback; no compile per frame |
| **T-03 P0** | General codec with attributes and bounded worst case | DGF holds only positions + strip topology; 64 verts/64 tris, 11-11-10 deltas; 5 B/tri on the 8×8 verifier grid; one-triangle worst case is 128 B/tri. Attribute-bearing packed codec is separate. [tessera.rs:81-118](../../crates/foreplay-render/src/tessera.rs#L81-L118), [nanite_cluster_codec.rs:52-69](../../crates/foreplay-render/src/nanite_cluster_codec.rs#L52-L69) | 1,000-mesh corpus: 100% encode success; no silent drops; p99 bytes/tri and quantized error reported from *combined* DGF + packed streams; automatic exponent/split/fallback; seam-locked attribute transfer |
| **T-04 P0** | Real cluster DAG for arbitrary source meshes | `ClusterDagBuilder` exists but is not called by the live flow; current QEM is position-only and can weld UV seams; VeloCluster coarse levels are counts/formulas, not generated coarse meshes. [nanite_cluster_gpu.rs:45-64](../../crates/foreplay-render/src/nanite_cluster_gpu.rs#L45-L64) | Build DAG from real assets with UV/material/normal constraints; 0 cracks across 5 LODs; pixel SSE threshold holds; persistent cluster IDs; no seam/tangent popping |
| **T-05 P0** | Actual streaming, residency, disk cook and eviction | `ResidentClusterPool::service_page_faults` sorts faults and changes resident-slot integers; no page bytes, disk source, GPU allocation or upload. `used_vram_bytes` is slot count × page size. [nanite_virtual_stream.rs:725-790](../../crates/foreplay-render/src/nanite_virtual_stream.rs#L725-L790) | Cooked page format; GPU page request → I/O → upload → evict loop; 20 GiB virtual set inside 256 MiB resident cap; no steady-state readback/hole; p99 miss-to-visible ≤2 frames |
| **T-06 P0** | Correct and deterministic raster for arbitrary triangles | DGF shader drops triangles when any vertex has `w ≤ 1e-4`, skips any triangle whose screen box exceeds 64 px, and uses `atomicMax` depth followed by an untied payload store. [tessera.rs:790-838](../../crates/foreplay-render/src/tessera.rs#L790-L838) | Near-plane clipping or hardware routing for large/near triangles; no dropped triangles; HW/SW edge agreement; stable depth/payload tie key; reusable visibility targets |
| **T-07 P0** | General material / shading path | The runnable compressed path has a fixed procedural shader with 7 material IDs and no textures, normal maps, decals, translucency or arbitrary material graph. [nanite_compressed_visbuf.rs:73-86](../../crates/foreplay-render/src/nanite_compressed_visbuf.rs#L73-L86) | Bind cooked material data to visibility payload; multiple sections/materials; texture/normal/roughness/emissive; UV derivatives; reference-image parity; no CPU readback needed |
| **T-08 P1** | GPU skinning, morph, WPO and dynamic bounds | Standalone skinned fast path exists; Tessera only calls the CPU mirror with empty binds. No live deformed geometry. | GPU deform only visible clusters; conservative animated bounds; zero false culls over 300-frame clips; ≤0.5 mm reference error at LOD0 |
| **T-09 P1** | Virtual shadows and multi-view | VSM dirty-cull classifier exists but Tessera calls CPU version with empty inputs; no shadow raster. [megawave_runtime.rs:936-943](../../crates/foreplay-player/src/megawave_runtime.rs#L936-L943) | Actual shadow pass consumes the DAG; dirty pages update only affected clusters; VSM visible in captures; no shadow-only regressions |
| **T-10 P1** | Ray tracing over the virtual geometry | No Tessera RT consumer; a separate `nanite_bvh_tile`/CWBVH family exists. | Reuse compact cluster DAG for rays without duplicate uncompressed mesh; hit/normal parity; bounded memory; measured ray cost |
| **T-11 P1** | Nanite feature breadth | One synthetic static patch only. No wired skeletal, foliage, voxel, landscape, spline, geometry collection, assembly or translated material path. | Each family has a real fixture and a ledger row; at minimum: skinned hero, alpha foliage, terrain/spline, nested assembly, destruction fragment; compare with the UE Nanite overview in Appendix C |
| **T-12 P1** | Translucent / nested dielectric resolve | 8-deep CPU stack and an un-dispatched WGSL string; no hit-layer producer; every frame reports air. [tessera.rs:847-1183](../../crates/foreplay-render/src/tessera.rs#L847-L1183) | Producer of ordered hit layers, bin/sort or OIT, real glass/water scene vs path-traced reference; stack no longer claimed as a working Nanite feature |
| **T-13 P1** | Foliage/opacity generality | Workgraph evaluation is CPU; opacity is a 64-bit binary mask used only by the isolated raster path. | Texture-driven masked opacity, multi-layer alpha/OMM, alpha-edge ≤1 px at reference; foliage cost measured |
| **T-14 P1** | GPU assembly/instancing hierarchy | Core `expand_nanite_assemblies` expands deterministically to CPU draw buckets; Tessera has no part hierarchy or shared-page assembly instance. | GPU part-transform hierarchy; one shared prototype page set; 10k repeated parts save ≥5× unique geometry bytes; moving a part recooks nothing |
| **T-15 P1** | Live edits and incremental recook | Editor discards and rebuilds the whole pipeline when mesh fingerprint changes. [polyamour_model.rs:3071-3139](../../crates/foreplay-editor/src/tabs/polyamour_model.rs#L3071-L3139) | Stable cluster/page IDs; dirty-region recook only; 50 brush edits median ≤16 ms; untouched page hashes identical |
| **T-16 P1** | Honest, measured telemetry | Plan fields are lifetime pool totals, slot counts, Vec lengths and CPU wall time; “hardware draw” counts are original mesh array lengths; “uncompressed bytes” is a literal zero. [tessera.rs:213-226](../../crates/foreplay-render/src/tessera.rs#L213-L226), [1675-1690](../../crates/foreplay-render/src/tessera.rs#L1675-L1690) | Instrumented API draw counts, GPU timestamps, allocator residency, upload/readback bytes and per-pass costs; no constant-valued metric presented as a measurement |
| **T-17 P1** | Determinism across GPU vendors/repeats | Equal-depth payload store is atomic-order-dependent; no cross-device hash test. [tessera.rs:833-835](../../crates/foreplay-render/src/tessera.rs#L833-L835) | Stable ID tiebreak or compare-exchange; 1,000 repeats × 2 backends yield identical depth/payload/ID hashes, or document constrained nondeterminism |
| **T-18 P2** | Programmable raster, tessellation, displacement, curves/voxels and debug views | Only fragments or prose; no live programmable vertex/pixel path, virtual displacement tessellator or visualization pass. | Ship as explicit later rows; do not count design notes as coverage; each has scene + pixel + cost gate |

### 2.2 Continuum — against Niagara-class VFX authoring, simulation and rendering

| ID | Missing capacity | Current observed state | Required closure gate |
|---|---|---|---|
| **C-01 P0** | Authored system/emitter/module effect asset | No Continuum type in `foreplay-ir`/editor/harness; `ContinuumEmitterConfig` has no serde. Effects are Rust structs. [continuum_vfx.rs:155-183](../../crates/foreplay-render/src/continuum_vfx.rs#L155-L183) | Versioned recipe in `foreplay-ir`; round-trip five effects (rain, splash, ember, waterfall, pollen); editing data changes pixels without Rust recompile |
| **C-02 P0** | One persistent, live Continuum runtime and renderer | Unified world is reached by self-test/test only; every integrated GPU step rebuilds pipelines and reads back with `map_and_wait`; no renderer consumes Continuum output. [continuum_vfx.rs:937-952](../../crates/foreplay-render/src/continuum_vfx.rs#L937-L952) | One production scene path; 100k particles 60 Hz; p95 GPU sim cost <2 ms; zero map/readback per frame; zero per-frame pipeline/buffer creation; visible pixels; no fallback counted as pass |
| **C-03 P0** | Typed particle payload and per-system state | Current particle is 48 B pos/age + vel/life + rgb/size. No rotation, sub-UV, color-over-life, IDs, mass, custom attributes, per-emitter parameters. [continuum_vfx.rs:47-53](../../crates/foreplay-render/src/continuum_vfx.rs#L47-L53) | Typed SoA/graph payload; custom user attributes; per-system/per-emitter instance; offsets stable across frames; measured bytes per particle incl. alive list and render data |
| **C-04 P0** | Real module/stage runtime and expression compiler | `VectorVmProgram` is a 15-op straight-line interpreter with 12 attrs/16 regs, no branches or loops; no caller outside its file. [gpu_particles_advanced.rs:2849-2910](../../crates/foreplay-render/src/gpu_particles_advanced.rs#L2849-L2910) | Spawn/update module stacks with branching/loops; compile once to WGSL/compute; system, emitter, particle namespaces; 20 canonical effects with golden reference output |
| **C-05 P0** | Emitter lifecycle, rates, shapes, seeds, bursts, looping | Only one-shot CPU splash burst and manually pushed particles; config has 13 global parameters; no rate/lifetime distribution or emitter lifecycle. [continuum_vfx.rs:671-733](../../crates/foreplay-render/src/continuum_vfx.rs#L671-L733) | Seeded spawn over time, burst, loop, lifetime/colour/size curves, shapes; deterministic replay; emitter enable/drain reset semantics |
| **C-06 P0** | Data interfaces | Zero Continuum data interfaces. Fluid sample is copied in once; wind/gas values are computed but not read by particles; WorldField sample only mutates unused viscosity settings. [continuum_vfx.rs:209-216](../../crates/foreplay-render/src/continuum_vfx.rs#L209-L216), [2550-2578](../../crates/foreplay-render/src/continuum_vfx.rs#L2550-L2578) | At least 8 useful DI families (curve, texture/flipbook, camera, collision, neighbour, spline, skeletal, audio/field); 32+ DI reads per particle stay inside budget |
| **C-07 P0** | Events, sub-emitters and deterministic ordering | No event stream or game payload; simple sphere/floor/water collisions; advanced path loops every collider per particle (O(N·M)); subemit only from fixed ring. [gpu_particles_advanced.rs:2086-2100](../../crates/foreplay-render/src/gpu_particles_advanced.rs#L2086-L2100) | GPU event ring with particle-ID deterministic sort; spawn-on-event; event count exact across 100 runs; 100k particles × 10k colliders under 4 ms with spatial structure |
| **C-08 P0** | Renderer coverage | No Continuum draw path. Existing billboard path is untextured/unlit; no live mesh, light, volume or decal renderer; ribbon/tube partial; no soft particles for Continuum; no sorting. | Sprite (texture, subuv, soft, lit, sorted), ribbon, mesh, light, volume renderers all consume one sim buffer; golden image per renderer; real camera near/far depth fade |
| **C-09 P1** | Transparency sorting/OIT and flow-friendly compositing | No depth sort; only FluidParticlesGpu has soft fade with hard-coded 0.15–2500 depth range; no OIT. | Weighted blended OIT or stable sorted path; 200k soft particles vs sorted reference ≤1 LSB; no alpha-order artifacts |
| **C-10 P1** | GPU simulation cache, scrub and replay | `NiagaraSimCacheRing` is a CPU cloned-frame Vec with FNV digest, no caller; no GPU capture or compressed snapshot. [gpu_particles_advanced.rs:3711-3815](../../crates/foreplay-render/src/gpu_particles_advanced.rs#L3711-L3815) | GPU capture ring; 300-frame scrub bit-identical; <10% overhead; on-disk round-trip; compressed sparse cache ≥8× smaller |
| **C-11 P0** | Tier 1 matters are not stepped | FLIP GPU is `None`; Vellum/Houdini pipelines/ML upres/NPS have constructors and tests but are not advanced by `ContinuumWorld`. No MPM implementation exists despite the module comment. [continuum.rs:1454-1524](../../crates/foreplay-render/src/continuum.rs#L1454-L1524) | One calling path actually advances each enabled solver; dam-break/flip volume error, Vellum/cloth contact, gas coupling, MPM if claimed; all within frame budget |
| **C-12 P1** | Tier 2 cloth is not installed by default | `ContinuumWorld::new` always installs `new_cpu()` (solver `None`); the integration test manually replaces it; `step_coupled_gpu` only runs if someone installs a solver. [continuum.rs:1976](../../crates/foreplay-render/src/continuum.rs#L1976), [1851-1878](../../crates/foreplay-render/src/continuum.rs#L1851-L1878) | One API to attach a real cloth/cage, visible GPU cloth in a player scene, no-penetration and deterministic stress tests |
| **C-13 P1** | Gas/volume presentation | `NiagaraGasGrid3D` exists at fixed 16³ default, has no volume renderer, no extinction/in-scatter image; continuity requires manual coupling. [continuum_vfx.rs:2265-2500](../../crates/foreplay-render/src/continuum_vfx.rs#L2265-L2500) | Sparse/dynamic domain; GPU volume render; reference image; 128³ case meets budget; gas sim not merely sampleable |
| **C-14 P1** | Scalability, budgets, culling and LOD | No quality/budget/culling controls for Continuum; Chronos visibility is CPU-only; meshlet particle LOD is unwired. | Per-system budgets; culling/compaction; distance/time LOD; fixed-hardware frame time curves with capacity limits reported |
| **C-15 P1** | Determinism and rollback contract | Alive index order uses atomicAdd; test only compares set/count, says index order may vary. [continuum_vfx.rs:466-467](../../crates/foreplay-render/src/continuum_vfx.rs#L466-L467), [1216](../../crates/foreplay-render/src/continuum_vfx.rs#L1216) | Seed + fixed tick; canonical sort/hashes; same result across 100 runs and two GPUs; CPU reference parity over hundreds of steps; rollback checkpoint |
| **C-16 P1** | WorldField/game coupling is authored, not effective | `sample_world_field` mutates only unused viscosity settings; `apply_feedback_to_world_field` has no callers; wind is not read by particles. [continuum.rs:1531-1643](../../crates/foreplay-render/src/continuum.rs#L1531-L1643) | Named world fields applied to force/collision/material; one closed mass/moisture ledger; contact events visible to gameplay; no hidden second WorldField authority |
| **C-17 P2** | Stateless GPU evaluator | `ChronosEmitter64` evaluation is a CPU loop pushing into a Vec; no shader evaluator/draw. [gen2_moonshots.rs:840-903](../../crates/foreplay-render/src/gen2_moonshots.rs#L840-L903), [1200-1310](../../crates/foreplay-render/src/gen2_moonshots.rs#L1200-L1310) | Evaluate 1M virtual particles in vertex/compute shader at fixed time; analytic collisions pass; zero per-particle buffers; fall back to stateful path when coupling requires history |
| **C-18 P1** | Honest performance telemetry | No Continuum timing assertion; 4.8 MB and 2,000,000× values are struct arithmetic against assumed UE sizes, not running VRAM or quality measurements. [continuum_vfx.rs:5-27](../../crates/foreplay-render/src/continuum_vfx.rs#L5-L27) | Measured GPU timestamps, resident bytes (incl. alive list, staging, render targets), upload/readback, cold/warm percentiles; delete or relabel parameter-only claims |
| **C-19 P1** | Migration from live old VFX | Live FluidParticlesGpu and Oxide particle paths are not Continuum; the unified renderer's particle path is used only by tests. | Pick one Continuum-owned renderer path; migrate one live effect; retire duplicate only after pixel/cost parity |

### 2.3 Product, authority and tooling gaps (both systems)

| ID | Gap | Evidence | Closure |
|---|---|---|---|
| **P-01 P0** | No typed, versioned authoring schema in `foreplay-ir`; no validation, stable asset ID, format version, migration or capability metadata | No Continuum/Tessera symbols in `foreplay-ir`, harness, export or templates (source search). Existing node catalog has `GPUParticles3D`, `VellumFluid3D`, `BSplineCloth3D` but no native runtime consumer. | Add data-only `ContinuumRecipe` / `TesseraGeometryRecipe` (serde, `FORMAT_VERSION`, source revision, seed, units, budget, owner, fallback) with validation; bind via `NodeClassSpec` and `EditorCommand`; no GPU structs in IR |
| **P-02 P0** | Editor/harness has no authoring tool, only telemetry | Tessera editor encodes mesh and shows a status line; no Continuum UI. `tools/list` has no Continuum/Tessera preview/commit/cook/status. | Inspector + add-catalog + `EditorCommand` round-trip; `foreplay/continuum_*`, `foreplay/tessera_*`, `foreplay/asset_status` RPCs mirroring existing preview→commit model |
| **P-03 P0** | No cook/artifact format/cache/version/invalidation/last-good revision | No compiler output, manifest, cache key or invalidate path for either system. | Immutable artifact with format version, source digest, compiler version, settings hash, payload hash, units; content-addressed cache; old revision retained on failure; source/compiler change invalidates |
| **P-04 P0** | No single runtime consumer / authoritative owner | Megawave runs only in self-test/test; `sync_megawave_runtime` dead; live VFX path is FluidParticlesGpu; Tessera has no draw path. | Name owners: recipes/authoring = IR; transient particles = Continuum; derived cluster geometry = Tessera; field state remains WorldField/seasonal pack. One live consumer per system; no alternate source of truth |
| **P-05 P0** | Test/CI gate is not enforced and can pass vacuously | Only `.github/workflows/release.yml`; no test or GPU CI job. Several GPU tests return early without a device; verifier leaves `invariants_held` true when adapter is absent. Current Megawave suite fails. | Required-checks gate with explicit statuses (`pass/fail/skipped-unavailable`), hardware identity, required skip policy, CI on at least one GPU runner; fail closed on absent adapter |
| **P-06 P1** | Conflicting legacy node/export paths | “Niagara Particle Burst” add-catalog writes unvalidated props on `GPUParticles3D`; Three.js export emits a random 300-point cloud. WorldForge “Houdini FLIP Fluids” writes `HoudiniFluidVolume3D` with no reader. | Migrate or delete these entries; no second editor-owned representation; export declares a real supported fallback (not random data); record migration receipt |
| **P-07 P1** | Duplicate/frozen solver families with no retirement gate | flux_swarm, fluid_particles_gpu, vellum/flip, nanite_* and VeloCluster overlap in places; active public paths without callers remain advertised. | Freeze new development in duplicates now; delete after pixel/step/parity/cost parity on the same fixture and no production call site remains |
| **P-08 P1** | No scorecard rows for these systems | `foreplay-verifier::scorecard` has five unrelated metrics; no Tessera/Continuum row. | One row per claim: scene/asset hash, baseline version, host tier, metric + CI, verdict PASS/FAIL/NOT_MEASURED, raw receipt hash |

---

## 3. REA coverage: what has actually been audited

### 3.1 The evidence is prose, not an auditable REA record

The in-scope Nanite/Niagara documents contain **no `ev_…` or `unk_…` IDs, no exported REA Evidence bundle, and no machine-readable claim ledger**. They are Stage-A source-reading notes and design RFCs. Typical coverage:

- The Niagara audit names about 12 UE files/assets, mainly `NiagaraFluids.ush`, six grid `.uasset` modules, `NiagaraDataInterfaceGrid3DCollection`, `NiagaraSimCachingPlugin.h`, `NiagaraNaniteRendererProperties.h` and `VectorVM.h`. It does not cover the general Niagara execution VM, stage graph, most data interfaces, events, renderers or sim-cache internals.
- The main Nanite audit covers **PCG Nanite assembly interop** only: `NaniteAssemblyData`, `Nanite::AddAssemblyParts`, the 65,535 transform limit and the nesting restriction. It stops before Nanite rendering, streaming, visual resolve or ray tracing.
- Other Nanite/Houdini/Three.js documents are design proposals or competitor-specific studies, not UE feature coverage. The 1080p “proof” note contains a placeholder driver field and no durable receipt.
- No document pins a UE changelist, source file hashes, per-symbol source ranges, hardware, or an explicit unknown list for this port.

This is useful research. It is **not** proof that the REA port is complete. The existence of a cited symbol or a passing unit test is not a coverage claim.

### 3.2 Source surface that has to be dispositioned

| Boundary | Scale (checked on this machine) | What is clearly missing from the written record |
|---|---:|---|
| UE 5.9 Nanite shaders, `Shaders/Private/Nanite` | 61 `.ush/.usf`, ~29,520 lines | hierarchy traversal/culling, HW/SW raster, material resolve, streaming, feedback, ray tracing, VSM, skinning/deformation, tessellation, translucency |
| UE 5.9 Nanite renderer, `Source/Runtime/Renderer/Private/Nanite` | 40 C++/H, ~31,031 lines | core `NaniteCullRaster`, `NaniteVisibility`, `NaniteShading`, `NaniteMaterials`, `NaniteStreamOut`, `NaniteRayTracing` etc. |
| UE `Plugins/FX/Niagara` | 4,140 files: 1,772 H, 788 CPP, 1,157 UASSET, 103 USH/35 USF; ~647k source/shader lines | system/emitter stages, simulation-stage graph, most data interfaces, events, renderers, scalability, data channels, GPU dispatch; asset-graph coverage |
| UE `NiagaraFluids` | 551 files, 530 `.uasset`, ~544 MB | only a handful of modules cited; no asset-level coverage list |
| `NiagaraSimCaching` / `NiagaraNanite` | 53 / 63 files | caching capture/replay internals; Nanite mesh-particle interop boundary |
| UE source version | 5.9.0, CL 61469031 | no pinned changelist or hash inventory in existing Nanite/Niagara reports |

File counts measure surface, not semantics. They also prove the opposite of “closed”: the current narrative covers only a narrow slice.

### 3.3 Required REA closure ledger

Create one machine-readable ledger (suggested `docs/ports/convergence/rea/continuum-tessera-ledger.json` plus a `source_manifest.json`) with one row per feature family and at least these fields:

`entry_id · feature_family · UE source {version+CL, path, symbol, line range, file SHA-256, kind cpp/shader/asset, asset hash} · claim · authority {observed|derived|inferred} · evidence_ids[] · contradicting_evidence_ids[] · target {commit, crate, Rust symbol, test names, target file hash} · coverage {included,total,excluded+reason} · unknowns [{unk_id, question, status, required_authority, next probe}] · gates {runtime, perf, visual} · owner · state · revalidate_on`.

Closure rules:

1. Every file in the declared boundary has a disposition: implemented, explicitly out-of-scope with approval, or unknown. Publish counts. No silent omissions.
2. A `verified` row needs direct observed evidence for each claim, a passing runtime gate on the named hardware/path, and no open high-severity unknown. Inference never closes a row.
3. CPU-mirror tests close a mathematical invariant only. GPU behavioural parity requires actual GPU execution; UE parity needs a pinned UE capture or a disclosed derivation.
4. “Superseded” must name the replacement row and its evidence. A source/build/target-code change reopens affected rows.
5. “Complete” requires the ledger summary plus a fail-closed verifier gate. A new `foreplay-verifier` check should fail on missing evidence IDs, unresolved required unknowns, unowned rows, or a required gate skipped because no adapter was present.
6. Keep a clean-room boundary: no UE code or assets. Cite names, paths, line ranges, equations and measurements; implement original MPL-2.0 code.

The ledger must not be generated from prose after the fact. Populate it first for the families in §2 and §3; only then can a claim be marked closed.

### 3.4 Claims to correct now

Until the receipts exist, treat these as **targets or implementation notes**, not results:

- “Tessera is an accepted UE5 Nanite replacement wired into the live frame” — no live Tessera draw path exists.
- “≤3.5 B/tri / 0 B uncompressed VRAM / >10× triangle reduction” — best-case synthetic codec result and a const-zero metric, excluding the attribute-bearing store and every render target; the current verifier grid fails at 5 B/tri.
- “Tessera WorkGraph / 8-deep nested dielectric tile resolve” — a CPU helper and an undispatched WGSL string.
- “Continuum consolidates Niagara, Vellum, MPM and OTiS; Tier 0–2 unified” — FLIP/Vellum/Houdini/ML-upres/NPS are not stepped by `ContinuumWorld::new` defaults; no MPM implementation exists; VPFM is only stepped if seeded.
- “100,000 live particles in 4.8 MB” and “2,000,000× smaller” — struct-size arithmetic against assumed UE bytes, not measured running memory or quality.
- “Closed gaps / surpassed Three.js PR #35191 / City Sample at 18.7× lower VRAM” — arithmetic estimates, stale code references, or unpaired measurements, not matched captures. See the existing honest caveat in [render-research.md:39-41,58](polymour-overhaul/render-research.md#L39-L41).
- The UE feature reference itself says practical Nanite limits depend on instances, triangles, material complexity, output resolution and hardware; comparisons must match those conditions. See [Epic’s Nanite overview](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-virtualized-geometry-in-unreal-engine) and [Niagara overview](https://dev.epicgames.com/documentation/en-us/unreal-engine/overview-of-niagara-effects-for-unreal-engine).

---

## 4. The completion programme

Do not add another parallel simulator. The critical path is:

```text
fix red gate + ledger
   -> real Tessera draw slice + real persistent Continuum slice
   -> minimal IR recipe / validation / EditorCommand / cook
   -> attribute-aware DAG + streaming + hybrid raster + material resolve
      and module/VM + data interfaces + events + renderer set
   -> matched benchmark + visual-quality campaign
   -> migrate live effects, delete duplicates, close ledger
```

### Wave 0 — Stop, freeze, make evidence truthful (P0, blocking)

1. **Fix the current red gate.** Do not loosen the 3.5 B/tri threshold silently. Either make the codec meet it for ordinary grid topology with a real bound, or report the measured p99 for the input class. Fix or isolate the unrelated `.fntc-v2` ratio failure so Tessera's gate is clear and the suite is not left red.
2. **Freeze the present state.** Add a dated status block to the Tessera/Continuum docs and affected roadmap docs: no claim of live path, complete parity or supersession until the relevant ledger rows pass. Planning notes are not evidence.
3. **Create the source manifest and claim ledger.** Pin UE 5.9.0 CL 61469031 and Foreplay HEAD; hash Nanite/Niagara source files; disposition every file in the scope contract; one row per claim and family; explicit unknowns.
4. **Install fail-closed verification.** Extend the verifier receipt beyond `{name, cases, invariants}` with required checks, skip reasons, adapter/device type, GPU timestamp, hashes and timing. Missing adapter must never yield a green pass for a GPU claim. Add the ledger gate to CI.
5. **Baseline the benchmark before optimizing.** Record one existing live scene and one simple legacy control on this 16 GB Apple Silicon Mac. Measure CPU/GPU percentiles, resident memory, draw calls, bytes uploaded/read, fallback state. Add GPU CI for test-level gates; a release-only workflow is not a quality gate.
6. **Name ownership and freeze duplicate work.** Recipes/authoring are IR-owned; transient particles/render state are Continuum-owned; derived cluster geometry is Tessera-owned; world material state remains WorldField/seasonal snowpack. Freeze new feature growth in overlapping particle and nanite-era modules until they are either the chosen implementation or retired.

**Exit gate:** ledger covers all declared families with no unowned rows; CI fails when required hardware is skipped; current red suite is either fixed or explicitly fails for a known, tracked reason; no doc states unsupported superiority.

### Wave 1 — One real vertical slice per system (P0)

**Tessera.** Choose the **attribute-bearing packed cluster path** as the first live path because it already carries position/normal/UV and has clusters up to 128 triangles. Use the existing GPU SW raster/compressed-visibility path as the renderer base. Do not start with DGF; it lacks attributes and is not yet a general codec. First deliverable: upload one real authored mesh, build its DAG, GPU cull, raster, resolve, shade and present it into the main view with a legacy control.

Closure gates: real mesh (start with 1M+ triangles, then a hero asset class); actual API draw/dispatch counts; zero GPU validation errors; no steady-state CPU geometry readback; depth/ID/payload agreement against a reference; visible frame captured; p95 total frame no worse than the current path; both macOS/Metal and at least one non-Apple backend either pass or report an explicit unsupported fallback. Do not count test-only renders, count fields or editor metadata as the gate.

**Continuum.** Choose one existing persistent-GPU particle implementation and make it the Continuum-owned runtime — `AdvancedParticlesGpuRunner` has persistent buffers and an indirect draw path without mandatory readback; `FluidParticlesGpu` is a working reference for textured/soft shading. Do not create another particle stack. First deliverable: one authored effect (e.g. waterfall splash or snow spindrift) is stepped by the chosen persistent path and rendered to the actual view.

Closure gates: 100k live particles at 60 Hz on the target; no per-frame shader/pipeline/buffer creation; no `map_and_wait` in steady state; GPU sim p95 <2 ms; correct alive compaction/indirect draw; one-step and multi-step CPU/GPU parity; visible pixels and a before/after capture; one game event or WorldField input visibly changes the result.

**Both:** add only the minimal typed recipe in `foreplay-ir`, validation and one `EditorCommand`/harness path needed by the slice. Persist it, reopen it, cook it and load it. No second representation.

**Exit gate:** both slices have a receipt with the hardware, build, scene hash, frame and path. If either cannot produce a visible pixel without a CPU readback, stop adding features to that system and fix the path first.

### Wave 2 — Finish Tessera core coverage

Build on the Wave-1 path; do not return to codec-only work as a substitute for rendering.

1. **Geometry/data:** attribute-aware cluster DAG (UV/material/seam/tangent locks), automatic DGF exponent and fallback, combined p99 bytes/tri, malformed-input/problem corpus tests, seam/crack tests across blocks.
2. **Visibility and raster:** near-plane/large-triangle correct routing, stable depth/ID ties, hybrid hardware path, per-tile compaction, cached visibility buffers and GPU timestamps.
3. **Streaming:** cooked page format, GPU feedback → upload/eviction, prefetch/hysteresis, persistent IDs; test under a moving camera with a small resident budget.
4. **Shading:** bind material textures/normal maps and the real scene material contract, multiple sections, UV derivatives; replace the fixed 7-material path where required.
5. **Breadth:** GPU skin/morph/WPO, virtual shadow updates, reusing the DAG for rays, assemblies/instancing; then foliage/OMM, terrain/spline, displacement/tessellation, translucent/nested dielectrics.
6. **Production behavior:** incremental edit/recook, stable IDs, fallback mesh, capability tiers, debug visualizers and honest counters.

**Exit gate:** each row T-03…T-18 either passes its listed gate or is explicitly deferred with owner/date/unknown. A real scene matrix (static rock/architecture, 1M+-tri hero, skinned hero, alpha foliage, assembly, transparent stack, large-world flythrough) is captured and measured.

### Wave 3 — Finish Continuum core coverage

1. **Authoring and execution:** typed recipes plus system→emitter→module stacks, system/emitter/particle stages, parameters/namespaces, inheritance, dynamic inputs, micro expressions; compile once, run on persistent GPU buffers.
2. **Simulation:** spawn/update modules, seeded continuous and burst emission, lifecycle, collisions, spatial queries, GPU events/subemitters, at least 8 high-value data interfaces; fixed-tick deterministic state.
3. **Renderers:** sprite, ribbon, mesh, light and volume; soft particles, sorting/OIT, real camera depth; one renderer contract over one sim buffer.
4. **Caches and scale:** GPU sim cache and scrub, quality/culling/budget tiers, large-count profiling, stateless GPU evaluator for uncoupled effects.
5. **Matter integration:** FLIP/Vellum/neural cloth/Houdini upgrade/ML upres/NPS and gas must be stepped through one world path; MLS-MPM is a new capability, not an existing one; show closed conservation ledgers and contact/feedback.
6. **Authoring surface:** Inspector, preview, commit, cook, status, undo, templates; delete the fake/legacy authoring paths after migration.

**Exit gate:** each row C-01…C-19 passes or is explicitly deferred; five canonical effects run from a versioned asset, including a 100k/1M particle scene and an event-driven effect; sim cache and determinism receipts exist.

### Wave 4 — Prove supersession (after Waves 1–3, not before)

Matched comparison programme:

- **Scenes/assets:** same source assets imported into both engines; static scans/architecture at 5M/50M/500M triangles, 100k alpha foliage instances, skinned/morph hero, assembly/instancing, layered/translucent stack, large-world route; VFX at 100k/1M particles, 100+ emitters and event bursts, 64³/128³ gas, cloth 64×64, cold and warm runs. Include the known weak spots for Nanite/Niagara (overdraw, many instances, stacked geometry, translucent/cutout limits).
- **Hardware:** the local 16 GB Apple Silicon Mac (T0); Steam Deck-class Vulkan (T1); a discrete PC D3D12 class device (T2) for UE-licensed baselines. Record chip/GPU, driver/OS, power/thermal state, resolution, settings, seed, build.
- **Protocol:** fixed 1920×1080 and one 1440p scale check, VSync off, 5 independent runs × 1,000 frames after ≥60 s warmup, cold-start pass, alternating A/B, report p50/p95/p99/1% low, GPU timestamps, CPU main/submit, actual resident VRAM and RAM, content bytes, streamed bytes, page faults/residency, stalls, crashes, determinism, cold cook and load time. Keep raw per-frame JSONL, traces, manifests and images; compute CIs.
- **Baselines:** UE 5.9.0 CL 61469031 with Nanite/Niagara on/off controls where a licensed run is possible. Without that baseline, label open comparators as comparators and do **not** claim UE supersession.
- **Quality:** fixed linear-light reference captures from the same camera/time; SSIM, FLIP, LPIPS; silhouette edge error; temporal flicker; blind A/B if used. Provisional pass: SSIM ≥0.985 and mean FLIP ≤0.10 vs reference, geometry screen-space error ≤1 px, no temporal popping beyond the reference; calibrate on a pilot and record the calibration.
- **Supersession gates (provisional):** at statistically indistinguishable quality, ≥20% lower p95 GPU frame time, ≥20% lower peak resident memory and ≥20% smaller content bytes than the matched UE reference; no p95/p99 regression on any shipped tier. For the local 16 GB Mac 1080p scene, existing project targets are GPU p95 ≤14 ms and displayed p99 ≤22 ms; streaming has no >33 ms stall and zero steady-state page misses in a warm loop. These are **targets**, not results.
- **VFX capacity:** prove ≥2× particle/emitter/grid capacity at equal passed quality and frame budget where possible; verify events, cache hitches and volume output.
- **Scorecard rule:** a row is PASS only when required checks executed on real hardware, no skip/CPU fallback occurred, baseline/settings/scene hash matched, CIs exclude the threshold and the raw receipt is stored. Otherwise it is FAIL or NOT_MEASURED. “Complete/supersedes/faster than” requires all required rows PASS.

### Wave 5 — Productize and retire

- Land the versioned `ContinuumRecipe` and `TesseraGeometryRecipe` as data-only IR with validation, `NodeClassSpec`, inspector and `EditorCommand` integration; add harness preview/commit/cook/status tools; preserve the existing preview→commit transaction semantics and undo.
- Cook artifacts with immutable manifests, content-addressed IDs, compiler/settings/source hashes, cancellation, stale revision rejection and last-good fallback. The runtime loads only validated artifacts. Never compile recipes in the player.
- Migrate or delete competing node classes and fake export paths (`GPUParticles3D`, “Niagara Particle Burst”, `HoudiniFluidVolume3D`, `VellumFluid3D`, `BSplineCloth3D`) only after the new path passes the same scene, pixel, cost and rollback gates. Record each source-node → asset-ID migration.
- Retire overlapping solver modules only after no production callers remain and the chosen path passes the same receipt. Do not keep a second reader “just in case.”
- Add the `docs/ai` ownership guide, starter links, one runnable template each and a capability matrix per backend (including explicit WebGPU fallback: portable indexed mesh for Tessera, declared particle fallback for Continuum).

### Programme-level definition of done

- [ ] Every declared Nanite/Niagara feature family has a ledger disposition, evidence IDs and unknown status; no claim without a receipt.
- [ ] One live Tessera path produces pixels from a real authoring source in the actual player; one Continuum path produces live VFX pixels without per-frame readback.
- [ ] All P0/P1 rows above pass their gates or have an explicit, owned, dated deferral; no “unified/complete” claim if a tier is not stepped.
- [ ] Recipes, validation, editor/harness commands, cook artifacts, cache/invalidation and undo/rollback work end to end.
- [ ] The current verifier is green with non-vacuous GPU tests required in CI, and a fail-closed scorecard contains these systems.
- [ ] The matched benchmark programme meets the pre-registered quality, performance, memory, bytes and portability gates; docs are corrected to say target vs result.
- [ ] Legacy overlapping paths are migrated and retired; no duplicate source of truth remains.

---

## 5. Immediate actions (next iteration)

1. **Fix or isolate** the red `megawave_tessera_fntcv2_ttbtf_bobbin` case; record 5.0 B/tri on the 8×8 grid as the current truth. Do not raise the threshold until a replacement threshold is justified by a corpus.
2. **Write the claim ledger and source manifest** from the 61 Nanite shader files, 40 Nanite renderer files and the declared Niagara families; add `unknown` rows for everything not read. This is a day-scale, blocking task, not paperwork.
3. **Add the fail-closed gate** for hardware skip and ledger completeness; add a GPU CI job.
4. **Build the Tessera static GPU slice**: packed cluster codec → real DAG upload → GPU cull → GPU raster/visibility → resolve/shade → main view. Do not start with DGF.
5. **Build the Continuum persistent slice** around one existing runner, with zero per-frame readback and an actual drawn effect.
6. **Land the minimal recipes + commands + one cook path** for those slices, then expand coverage only after both receipts exist.
7. **Correct the overclaims** in the current docs and replace them with links to the ledger/receipts.
8. **Institutionalize the benchmark** (hardware tier, scene hash, raw JSONL, CIs, scorecard) before spending time on optimizations; most current ratios are not measurements.
9. **Freeze new duplicate solvers** and schedule retirement of the overlapping particle and Nanite-era modules after parity tests.

---

## Appendix A — Current test and coverage facts worth preserving

- `tessera.rs` has 6 unit tests (DGF codec, seam, Naga, dielectric CPU stack, pipeline orchestration, VeloCluster selection) plus 3 causal-page planner tests. All use tiny synthetic inputs; pipeline test uses default CPU capabilities. [tessera.rs:1922-2213](../../crates/foreplay-render/src/tessera.rs#L1922-L2213)
- `continuum.rs` has 5 tests; `continuum_vfx.rs` has 5. The GPU parity case is one step on 512 particles; no timing, multi-step drift, pixel or real-scene test. [continuum.rs:2100-2388](../../crates/foreplay-render/src/continuum.rs#L2100-L2388), [continuum_vfx.rs:971-1444](../../crates/foreplay-render/src/continuum_vfx.rs#L971-L1444)
- The verifier uses an 8×8 synthetic grid and Naga validation; it does not assert a live renderer or a hardware GPU receipt for Tessera. [megawave_suites.rs:1336-1514](../../crates/foreplay-verifier/src/megawave_suites.rs#L1336-L1514)
- The only CI workflow builds release packages; it does not run tests. [.github/workflows/release.yml](../../.github/workflows/release.yml)
- `ContinuumWorldReceipt.used_gpu` is true when a device exists and a dispatch returns; it is not a hardware/adapter identity or a hardware-timestamp measurement. [continuum.rs:2055-2061](../../crates/foreplay-render/src/continuum.rs#L2055-L2061)

## Appendix B — Alternative approaches and probe portfolio

These are candidates, not results. They were screened against the current code so existing work (VPFM, ML upres, Hi-Z, SW/HW routing, LBM, FLIP/Vellum, skinned LBS, SDF tree) is not re-proposed as new. Use a ≤1-day spike where noted; record the gate outcome and a go/no-go before committing to implementation. Thresholds are proposals and must be calibrated and pre-registered.

### B.1 Tessera / virtual geometry

| # | Approach and limitation attacked | Rust/WGSL location | Probe and go/no-go |
|---|---|---|---|
| T1 | **Attribute-constrained DAG builder** — LOD ignores UV/seam/tangent/material error and can weld UV seams | offline CPU Rust: `AdaptiveDagBuilder`, `ClusterDagBuilder`; emits existing `GpuVirtualCluster` | 3 assets at 1 px SSE: silhouette IoU ≥0.99 at equal tris with ≥15% fewer clusters or ≥20% lower error; UV drift <1e-4; 0 cracks |
| T2 | **Entropy-coded meshlet topology** — fixed local 16-bit indices | CPU encode, WGSL decode; `nanite_cluster_codec` index path | 1M-tri corpus: ≤1.25 B/tri (2.4×) and decode ≤+10% ns/tri |
| T3 | **Shared-exponent per-axis position widths** — 11-11-10 loses precision on large extents | offline encode + WGSL bitstream decode | Terrain/facade: same 0.1 mm max error at ≤5.5 B/vert, or ≥4× lower error at same bytes; 0 cross-LOD cracks |
| T4 | **Hardware cluster ray tracing (CLAS)** — raster DAG has no cheap RT shadows/GI and would refit a full BLAS | native OptiX 9 / DXR2 / Vulkan cluster acceleration; keep SW raster fallback | 1M tris: one CLAS build ≤2 ms, ray throughput ≥0.9× normal BLAS, 100% CPU-BVH hit parity |
| T5 | **Work-graph / device-generated megakernel** — multi-pass cull→raster→classify→shade submit costs | D3D12 Work Graphs / Vulkan device-generated commands; atomic work queue fallback | 3-node graph vs pass chain at 1080p: ≥15% lower GPU time, ≥2 fewer barriers, deterministic tie-break; else no-port |
| T6 | **Native mesh-shader cluster path** — compute-SW raster ALU cost for large clusters | Metal mesh shaders / `VK_EXT_mesh_shader`; existing hierarchy and SW path unchanged | 64-tri clusters at 256× subpixel: ≥1.3× raster throughput, 0 cracks vs SW; otherwise keep SW |
| T7 | **GPU virtual displacement/tessellation** — microdetail would need enormous geometry or textures | cluster-aware adaptive tessellation + edge stitching in WGSL | Terrain 1M tris with displacement vs 10× pre-tessellated ref: SSIM ≥0.97 at 1080p, 0 cracks over 10 frames, ≤0.8× ref cost |
| T8 | **Animation-aware deformation envelopes** — skinning ignores per-pose bounds | precompute per-cluster pose envelopes; tighten via WGSL | 10k-tri character, 300 frames: envelope ≤2× true worst case, 0 false culls, ≥20% fewer selected clusters |
| T9 | **Backface normal-cone culling** — frustum/Hi-Z still submit backfacing clusters | add cone to cluster record, test in cull WGSL | Foliage/interior: ≥10% fewer selected clusters with 0 pixel difference |
| T10 | **Tile-local visibility compaction** — 8 B/px depth+payload | `nanite_compressed_visbuf` 8×8 tile classifier + WGSL resolve | 1080p synthetic: resolve traffic −35% at ≤5% ALU; ID round-trip exact |
| T11 | **Content-addressed cluster dedup** — kitbash repeats clusters | hash-consed DAG over `PackedClusterPool`/`GpuPackedInstance` | 50-building kitbash: ≥30% fewer cluster bytes, ≥10% fewer drawn clusters at same SSE, 0 broken refs |
| T12 | **Hardware opacity micromaps** — software alpha tests cost ray time | hardware OMM / DXR opacity micromap, keep `SoftwareOmm64` fallback | One tree atlas: ≥1.3× shadow-ray throughput, alpha state equals SW OMM, memory ≤current |
| T13 | **Predictive residency + LOD hysteresis** — page faults stall frames | camera-velocity/SSE-derivative prefetch in `ResidentClusterPool` | 20 GiB virtual set, 128 MiB pool, 60s fly: p95 frame −20%, faults −50%, fallback ≤1 frame |
| T14 | **GPU page decompression** — disk/PCIe bytes | independent-block Zstd/GDeflate; async dispatch | 2 GB corpus, 128 KiB blocks: ≥1.8× size cut, decode ≥8 GB/s or ≤0.1 ms/page hidden; frame time ≤+0.1 ms |
| T15 | **Hierarchical 3DGS far LOD** — distant geometry/foliage cost | swap far cluster leaves for `CanopyGaussianSplat48`/splat hierarchy | At 100 m, equal SSIM/FLIP to triangles at 1080p; ≤50% cost of triangle leaves; 1M splats sort+raster ≤2 ms |
| T16 | **Neural geometry-image far-leaf codec** — lowest LOD content bytes | offline encode, small WGSL decode; keep explicit near geometry | One asset, 5 levels: ≥5× smaller than current lowest LOD at ≤1 px equivalent error; decode ≤0.3 ms/tile |

### B.2 Continuum / VFX, fluids and deformables

| # | Approach and limitation attacked | Rust/WGSL location | Probe and go/no-go |
|---|---|---|---|
| C1 | **MLS-MPM granular tier for snow/sand/mud** — FLIP + Drucker-Prager is fluid-first; no MPM exists | WGSL particle-grid APIC/MLS-MPM, new tier on `ContinuumMatterSolver` | 100k particles, 600 steps: no NaN/blow-up, mass drift <0.1%, ≤1.0× FLIP cost, plastic pile angle within 5° |
| C2 | **AVBD cloth/rigid stacks** — XPBD compliance drift and no implicit block solve | GPU graph-colored block descent, tier-2 alternative | Cloth pile + 100 boxes: 1.5× fewer iterations for equal penetration, 50k verts ≤16.6 ms, no tunneling |
| C3 | **Quadratic B-spline FEM cloth** — coarse cloth locks | reduced-integration quadratic elements in compute; CPU precompute | Equal DOF cantilever drape: ≥30% lower bending error, ≤1.3× cost, no hourglass mode |
| C4 | **Differentiable flow-map adjoint** — no gradient-based tuning/control | existing VPFM forward + reverse-mode adjoint/checkpoints | 10 parameters vs finite difference: relative gradient error <1e-3, adjoint ≤3× forward cost |
| C5 | **Learned pressure-solver warm start** — multigrid RB-SOR iterations dominate FLIP | tiny WGSL MLP initial guess + 2–4 RB-SOR iterations | Same divergence residual with ≥2× fewer iterations; ≥40 dB PSNR vs converged baseline; no per-frame drift |
| C6 | **Neural-flow-map far-field surrogate** — simulation LOD by distance/importance | WGSL small coordinate-MLP over far tiles; live sim near | 2D slice, 300 steps: ≥5× speedup at PSNR ≥30 dB, ≤1 frame latency, no visible drift |
| C7 | **GPU-resident particle event ring** — documented Niagara limitation: GPU events not supported | atomic event append + particle-ID sort, next-frame handlers | 1M particles, 0.1% events: drain ≤0.1 ms, replay digest equal, ≤1% steady-state overhead |
| C8 | **Deterministic GPU accumulation/ordering** — atomics and float order break replay | integer ordered reductions, canonical key sort before gathers; fixed-point flow map | 1,000 steps same hash across two runs, second GPU/CPU; ≤1.2× cost |
| C9 | **GPU radix sort for neighbours and transparency** — Morton counting sort only | 4-pass 8-bit LSD/radix WGSL key-value sort | 1M 32-bit keys: ≤0.5 ms RTX-class, ≤1 ms M3 Max |
| C10 | **Dynamic sparse voxel topology / voxel-sequential smoke** — fixed dense gas grid | NanoVDB-style active leaves on existing gas/SurfaceField bricks | Expanding smoke domain: active voxels ≤10% dense at equal image, sim ≤0.7× dense cost, memory ≤0.2× |
| C11 | **Weighted-blended OIT for particles** — billboards require sorting | accumulation + resolve WGSL passes on Continuum sprite path | 200k soft particles at 1080p vs sorted ref: ≤1 LSB error, ≥1.5× faster than full sort |
| C12 | **GPU surface-net extraction for collisions/shadows** — SSFR/SurfaceField are render-only | active-brick narrow-band dual contouring + indirect draw | 256³ SDF: mesh ≤1.5 ms, watertight, shadow silhouette within 1 px of raymarch |
| C13 | **Two-way rigid–fluid coupling** — no unified momentum exchange; cloth rigid coupling exists only | per-contact impulse/drag/buoyancy into FLIP boundary | Floating cube rest depth within 1% analytic buoyancy, momentum conservation ≤0.1%, ≤10% cost |
| C14 | **Particle-laden flow maps for dust/sediment** — VPFM handles incompressible flow only | reuse VPFM flow maps for tracer particles | 1M dust tracers: ≥10× longer coherent streaks than curl-noise baseline, vorticity correlation ≥0.9, ≤1.5× cost |
| C15 | **Compiled VFX dataflow graph + WGSL specialization** — per-subsystem interpreters/passes | compile spawn/force/collision/event graph once, persistent dispatch | 5-stage graph: ≥20% lower dispatch+CPU time, bit-identical output, compile <100 ms |
| C16 | **Analytic sub-frame motion via closed-form emitters** — motion blur needs history/substeps | evaluate `ChronosEmitter64` at t+k·shutter/N in WGSL | 1M particles, 4 subframes × 8 samples: ≤0.25 ms extra/frame, SSIM ≥0.99 vs 8× brute-force ref, 0 history memory |
| C17 | **Compressed sparse VFX cache** — smoke caches are dense and re-simulated | sparse 4D time×3D block compression + random-access decode | 300-frame cache: ≥8× smaller than dense 16-bit, decode ≤0.5 ms/frame, PSNR ≥40 dB |
| C18 | **Stateless GPU evaluator / vertex-shader particles** — stateful buffer cost for ambient effects | pure hash evaluator for visible vertices; keep stateful path for coupling | 1M visible at 60 Hz at fixed t; analytic collision tolerance; no per-particle buffer; no-go if bidirectional coupling required |
| C19 | **AOT effect compiler and bindless data-interface batching** — specialization and descriptor overhead | compile graph to specialized WGSL, cache pipelines; texture arrays/descriptor indexing | compile ≤200 ms/effect, zero runtime pipeline creation; 32+ DI reads stay within 2 ms at 100k; otherwise chunk by backend limits |

**Earlier probes recommended first (≤1 day each):** attribute-constrained DAG (T1), GPU event ring (C7), virtual displacement tessellation (T7), MLS-MPM (C1), deterministic ordering (C8), hardware CLAS (T4). Cheap first checks: cone culling (T9), entropy index codec (T2), radix sort (C9), analytic sub-frame motion (C16).

## Appendix C — Primary external references used for the capability comparison

- Epic, [Nanite Virtualized Geometry in Unreal Engine 5.9](https://dev.epicgames.com/documentation/en-us/unreal-engine/nanite-virtualized-geometry-in-unreal-engine) — hierarchical clusters, software/hardware raster, streaming, materials, skeletal/landscape/foliage/splines/displacement/tessellation features and documented limitations.
- Epic, [Niagara Overview](https://dev.epicgames.com/documentation/en-us/unreal-engine/overview-of-niagara-effects-for-unreal-engine) and [Niagara Key Concepts](https://dev.epicgames.com/documentation/en-us/unreal-engine/key-concepts-in-niagara-effects-for-unreal-engine) — systems, emitters, modules, stages, namespaces, events, data interfaces and inheritance.
- [Unreal Engine 5.9 release notes](https://dev.epicgames.com/documentation/en-us/unreal-engine/unreal-engine-5-9-release-notes) — Nanite culling changes; a moving target for the source manifest.
- Research candidates in Appendix B: [VPFM (arXiv:2505.21946)](https://arxiv.org/abs/2505.21946), [meshoptimizer](https://meshoptimizer.org/), [D3D12 Work Graphs](https://microsoft.github.io/DirectX-Specs/d3d/WorkGraphs), [Vulkan device-generated commands](https://vulkan.lunarg.com/doc/view/1.4.341.1/windows/chunked_spec/chap35.html), [NVIDIA CLAS/RTX Mega Geometry](https://developer.nvidia.com/blog/fast-ray-tracing-of-dynamic-scenes-using-nvidia-optix-9-and-nvidia-rtx-mega-geometry/), [MLS-MPM](https://dl.acm.org/doi/10.1145/3197517.3201293), [Weighted Blended OIT](https://jcgt.org/published/0002/02/09/), [GPUOpen parallel sort](https://gpuopen.com/fidelityfx-parallel-sort/), [ZibraVDB](https://dl.acm.org/doi/10.1145/3641520.3665311). These are claims or implementation references, not results measured for Foreplay.
