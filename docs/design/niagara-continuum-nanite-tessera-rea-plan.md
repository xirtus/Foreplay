# Niagara, Continuum, Nanite and Tessera: REA plan

**Status:** ENGINE R&D planning document · 2026-12-21. This plans a read-only REA/source-audit pass for a follow-up agent. It does not start a renderer rewrite. The visual target it serves is in [Rain, snow, powder and standing in snow](rain-snow-powder-realism.md). The completed result is [the source and live-path audit](niagara-continuum-nanite-tessera-rea-audit.md).

## The finding that frames the whole investigation

The engine already contains unusually large implementations of the four names:

- **Continuum:** `foreplay-render::{continuum, continuum_vfx}` plus FLIP, Vellum, neural cloth, VPM, ML volume upres and others.
- **Tessera:** `foreplay-render::tessera` plus the `nanite_*` family, a DGF-128 block codec, compressed visibility buffer, cluster streaming, VSM/SDF culling and editor encoding.
- **Niagara and Nanite:** installed UE 5.9 source is available in `/Users/Shared/Epic Games/UE_5.9/Engine` at version 5.9.0, CL 61469031 (`Build/Build.version`).

The sizes are real; the live coverage is not. The current authoritative source has these concrete limits:

1. **Continuum's unified world does not advance most of Tier 1.** `ContinuumWorld::new` sets `flip_gpu: None` and installs `ContinuumDeformSolver::new_cpu()` (no GPU cloth solver). `advance_tiers` calls Tier 0 `step_gpu`, Tier 1 `step_vpfm` and then calls Tier 2 only if a GPU solver is installed. FLIP, Vellum, the Houdini fluid pipelines, the ML upres, NPS and the rest of the matter tier have constructors/tests but are not stepped by that unified path. [Continuum construction](../../crates/foreplay-render/src/continuum.rs#L1968-L1982) · [Continuum advance](../../crates/foreplay-render/src/continuum.rs#L2011-L2063) · [Tier 1 construction](../../crates/foreplay-render/src/continuum.rs#L1477-L1522)
2. **Tessera's frame plan is a CPU plan, not a live GPU draw.** `TesseraClusterPipeline::execute_frame_plan` calls `cull_nanite_two_pass_cpu`, `skin_nanite_clusters_cpu` and `evaluate_workgraph_cpu`, then returns counts and receipts. It does not create or consume GPU indirect draw arguments in the frame. Its `DgfBlock128`/visibility shaders have separate GPU validation, but that is not the same thing as a player drawing its snow-covered rock. [Frame plan](../../crates/foreplay-render/src/tessera.rs#L1771-L1860)
3. **Most of this is driven only by verification and editor telemetry.** `MegawaveWorldRuntime` (which combines Continuum, Tessera, the sparse SDF and the causal field) is constructed by the `foreplay-player` self-check and by tests. `sync_megawave_runtime` is marked `#[allow(dead_code)]` in `hyper_draw.rs` and has no live caller. The Model dock encodes a mesh into Tessera and reports DGF metadata; that is not a proof that the viewport is drawing through the DGF/visibility path. Rainline does not call Continuum or Tessera for snow. [Megawave entry](../../crates/foreplay-player/src/megawave_runtime.rs#L127-L178) · [Player self-check](../../crates/foreplay-player/src/main.rs#L613-L638) · [Dead draw sync](../../crates/foreplay-player/src/hyper_draw.rs#L3622-L3644) · [Editor encoding](../../crates/foreplay-editor/src/tabs/polyamour_model.rs#L3033-L3195)
4. **The existing rendering research already says this more cautiously.** It calls Continuum a scheduling/integration foundation and says Tessera codec/frame-plan metrics cover a narrower scope than complete draw and resource costs. [Rendering research](polymour-overhaul/render-research.md) · [Verification status](polymour-overhaul/verification-status.md)

Consequences for the work:

- A better snowflake or snow shader can improve the picture immediately, but it cannot make a dormant tier stack come alive.
- **Nanite-class geometry is not the main missing snow ingredient.** Snow crystals are tiny translucent sprites/instances; Nanite-style geometry helps the snow-covered receiver meshes, not the flakes.
- Do not start another Continuum/Tessera module before deciding which existing ones are live, which are duplicates, and which should be retired. More code is not the bottleneck.
- "Even with Continuum and Tessera" is currently not a controlled comparison: those systems are not in the live snow path. The audit must establish a true before/after with a draw call or physical state receipt, not just the presence of a type or a test.

## What this plan is and is not

**Is:** a source-first audit of the installed UE 5.9 Niagara/NiagaraFluids/Nanite systems and of our Continuum/Tessera implementations; a feature/reachability matrix; a decision on keep, narrow, wire or retire; a concrete first end-to-end snow path; and a list of evidence required before claiming "Nanite-class" or "Niagara-class".

**Is not:** copying Unreal's proprietary code or assets; building a Niagara graph editor; reimplementing Nanite for its own sake; or treating a frame-plan/metric test as a rendered result. The installed UE source is a behavioural reference only. Write original MPL-2.0 code and keep Epic assets out of the repository. The UE source and the existing audit report are read-only.

### REA routing

The installed UE source is present, so direct source reading is the primary method for its C++/HLSL. Do not decompile a source tree that is already available. Use REA specifically when the answer depends on a shipped/cooked artifact or runtime behaviour that source alone cannot establish:

- `.uasset` Niagara systems, material graphs, baked shader caches, packaged plugins or the editor/runtime process;
- an external shipped sample where the C++ branch is compiled out or the content graph is the real authority;
- passive or controlled runtime capture of a specific Niagara renderer/SimCache path.

For our Rust modules, normal source reading, call-graph search and tests are the correct tools; "REA" on our own complete source does not mean opening Hopper. Evidence for those findings is a path, symbol, caller and deterministic test. For any UE binary/asset route, record the REA Evidence IDs, artifact digest, engine build/CL and the limits of the capture. Never call a source inference a runtime observation.

Existing audits to reuse rather than repeat:

- [UE 5.9 ChaosFlesh, vehicles, NiagaraFluids gas, Voronoi/Blast audit](../ports/ue59-chaos-flesh-vehicles-niagara-blast/01_feature_audit.md) — covers the 3D gas-grid path in `NiagaraGasGrid3D`; it does **not** cover all Niagara stages/renderers or Nanite.
- [Nanite/Houdini architecture](../ports/nanite-houdini-architecture/01_houdini_study.md), [nanite SW raster report](../ports/nanite-sw-raster-and-threejs-35191/01_architecture_report.md), and [PCG Biome/Nanite Assemblies/Water audit](../ports/ue59-pcg-biome-nanite-water/01_feature_audit.md) — useful adjacent evidence, but each has its own scope.

## Audit matrix: exact scope and questions

### A. UE 5.9 Niagara

**Source to read**

- `Engine/Plugins/FX/Niagara/Source/Niagara/{Public,Private,Classes}` — system, emitter, scripts, GPU compute dispatch, data channels, sim cache, scalability, renderers.
- `Engine/Plugins/FX/Niagara/Shaders/Private` — GPU particle, sprite, mesh, ribbon, volume and depth/collision shaders.
- `Engine/Plugins/FX/NiagaraFluids` — grid flows and `NiagaraFluids.ush`.
- `Engine/Plugins/FX/NiagaraSimCaching`, `Engine/Plugins/FX/NiagaraNanite` — caching and the mesh/nanite renderer boundary.
- `Engine/Plugins/FX/Niagara/Source/Niagara/Public/NiagaraDataChannel*.h`, `NiagaraGpuComputeDispatch*.cpp`, `NiagaraSimCache*.cpp`, `NiagaraSpriteRendererProperties.*`, `NiagaraMeshRendererProperties.*`, `NiagaraRibbonRendererProperties.*`, `NiagaraVolumeRendererProperties.*`, `NiagaraScalabilitySettings.h`.

**Questions**

1. What is the actual execution order of emitter spawn/update, particle spawn/update, events and renderer submission for CPU and GPU emitters? What is persistent across frames and how are particle IDs, seeds, lifetimes and free-list compaction handled?
2. How does the system compile a graph into VectorVM/HLSL or compute kernels, and which pieces are accessible to an engine author versus editor-only? What is the minimum useful runtime representation for our needs?
3. What do Sprite, Mesh, Ribbon, Light and Volume renderers each consume, how do they sort, batch, depth-blend, apply SubUV/alignment and handle bounds? Which of these behaviours are actually causing the "modern" look in the EasySnow reference versus content quality?
4. How do GPU collision paths (depth buffer, scene distance field, ray tracing, async trace) differ in coverage, latency and failure mode? How do data-channel/occlusion/grid data interfaces feed them?
5. How do Niagara scalability, significance, pre-cull, distance culling and sim cache act together? What is the real per-particle byte cost for each emitter path?
6. NiagaraFluids: which grid modules correspond to the existing `NiagaraGasGrid3D`, and what is still missing? NiagaraNanite: can it carry skinned or moving particles, and where would it be justified for snow clumps?
7. What exact behaviour is worth reproducing in our engine, what is UE-editor content infrastructure we should not reproduce, and what is merely branding/product?

**Deliverable:** a capability matrix with each row tied to a source symbol/file and a disposition: `reuse concept`, `already present`, `not relevant to snow`, `candidate port`, `unknown`.

### B. UE 5.9 Nanite

**Source to read**

- `Engine/Source/Runtime/Renderer/Private/Nanite/{Nanite.cpp, NaniteCullRaster.cpp, NaniteVisibility.cpp, NaniteStreamOut.cpp, NaniteShading.cpp, NaniteFeedback.cpp, NaniteDrawList.cpp, NaniteTranslucency.cpp, NaniteMaterials.cpp, NaniteRayTracing.cpp}`.
- `Engine/Shaders/Private/Nanite/*.usf` and `.ush` — hierarchy traversal, rasterizer, instance culling, visibility, decode, stream-out, shading.
- `Engine/Source/Developer/NaniteBuilder`, `Engine/Source/Developer/NaniteUtilities`, and `Engine/Plugins/FX/NiagaraNanite` where renderer boundaries matter.
- `Engine/Plugins/Experimental/NaniteDisplacedMesh` for displacement — relevant to snow-covered receivers, not snow crystals.

**Questions**

1. What are the hierarchy, cluster, group-part, instance culling, software/hardware raster split, visibility-buffer and material-resolution stages? Which stages use compute and which are fixed-function? Where are the CPU decisions and where are the GPU indirect draws?
2. How are geometric error, screen-size thresholds, LOD decisions, persistent IDs, streaming/residency and eviction handled? How do those rules relate to shadow views, velocity and multiple view families? What is the feedback loop?
3. Which material features are compatible: opaque, masked, translucent, WPO, displacement, skinned/deformed geometry, two-sided, decals? What are the explicit exclusions and hidden costs (e.g. translucency, particle-scale geometry)?
4. How does Nanite bound GPU memory, stream misses and draw amplification? Which counters would be needed to prove that our Tessera path is comparable, not just that its compressed bytes are small?
5. Which Nanite ideas are useful for **snow-covered rocks/terrain/rails**, and which are irrelevant to the visible snow problem? Do not turn this into a generic Nanite clone exercise.

**Deliverable:** a stage-by-stage UE Nanite diagram/table, a list of properties our implementation lacks or duplicates, and a keep/narrow/retire recommendation for each of our `nanite_*` modules.

### C. Continuum (our code)

**Source and consumers to read**

- [continuum.rs](../../crates/foreplay-render/src/continuum.rs) — `ContinuumStatelessPass`, `ContinuumMatterSolver`, `ContinuumDeformSolver`, `ContinuumWorld`, `advance_tiers`.
- [continuum_vfx.rs](../../crates/foreplay-render/src/continuum_vfx.rs) — `ContinuumVfxWorld`, `GpuContinuumParticle`, indirect args, curl noise, drag, SDF/ground/fluid collisions, gas grid.
- `continuum.rs`-linked `fluid_flip_gpu`, `fluid_houdini_upgrade`, `vellum_gpu`, `neural_cloth_gpu`, `flux_swarm`, `fluid_particles_gpu`, `gen2_moonshots`, and any frozen/deprecated duplicate particle paths.
- Consumers: [megawave_runtime.rs](../../crates/foreplay-player/src/megawave_runtime.rs), [arbor_showcase.rs](../../crates/foreplay-player/src/arbor_showcase.rs), [oxide_vfx](../../crates/foreplay-player/src/oxide_mst/vfx.rs), [verifier suites](../../crates/foreplay-verifier/src/megawave_suites.rs), and the player self-check.

**Questions**

1. Produce a call graph for every solver tier and every GPU pipeline. Which are actually stepped by `ContinuumWorld::step`/`step_from_snapshot`, which by a player-facing event, and which only by tests/examples?
2. Which public types are one system with adapters, and which are separate duplicate implementations? What is the single authoritative owner for particle state, velocity, mass, collision and render publication? Identify the duplicate or retired paths.
3. `ContinuumVfxWorld` already has curl noise, drag, an analytic sphere SDF, ground/water collision and GPU indirect args. What can it contribute directly to a snow powder/spindrift event—without adding a new solver—and what is missing (general scene SDF, cached mass, persistent particle IDs, per-particle size/habit, etc.)?
4. What is the CPU/GPU parity contract? Where are readbacks, staging copies, CPU mirrors, and test-only paths? What does `used_gpu` actually prove? What are the per-event and per-frame budgets?
5. Which of the "Niagara-superior" claims in `docs/design/POLYAMOUR_HOUDINI_SUPERIOR_PLAN.md` are supported by live receipts? Mark unsupported or test-only claims.
6. Which parts are needed for the first useful snow path (ambient flakes, local powder/spindrift, footprints/caps/chunks) and which should stay frozen? A `keep / wire / narrow / retire / defer` line per tier.

**Deliverable:** a call-graph table with `step → GPU pipeline → buffer → consumer → test`, a precise source-of-truth list, and a de-duplication/no-dead-code proposal.

### D. Tessera (our code)

**Source and consumers to read**

- [tessera.rs](../../crates/foreplay-render/src/tessera.rs), [causal_pages.rs](../../crates/foreplay-render/src/tessera/causal_pages.rs).
- The nanite family: [nanite_cluster_codec.rs](../../crates/foreplay-render/src/nanite_cluster_codec.rs), [nanite_compressed_visbuf.rs](../../crates/foreplay-render/src/nanite_compressed_visbuf.rs), [nanite_sw_raster.rs](../../crates/foreplay-render/src/nanite_sw_raster.rs), [nanite_virtual_stream.rs](../../crates/foreplay-render/src/nanite_virtual_stream.rs), [nanite_vsm_sparse_sdf.rs](../../crates/foreplay-render/src/nanite_vsm_sparse_sdf.rs), [nanite_cluster_gpu.rs](../../crates/foreplay-render/src/nanite_cluster_gpu.rs), [nanite_bvh_tile.rs](../../crates/foreplay-render/src/nanite_bvh_tile.rs), [nanite_frame_graph.rs](../../crates/foreplay-render/src/nanite_frame_graph.rs), [nanite_skinned_fastpath.rs](../../crates/foreplay-render/src/nanite_skinned_fastpath.rs).
- Consumers: [megawave_runtime.rs](../../crates/foreplay-player/src/megawave_runtime.rs), [editor model dock](../../crates/foreplay-editor/src/tabs/polyamour_model.rs), [hyper_draw.rs](../../crates/foreplay-player/src/hyper_draw.rs), verifier suites.

**Questions**

1. List the actual draw path today. Which pixels are produced by Tessera/DGF clusters, by a legacy raster path, or not drawn at all? A data struct being populated is not a rendered triangle.
2. What is the actual cluster lifecycle: encode, register, parent/hierarchy, index/residency page, cull, indirect args, raster, material resolve, shadow, feedback? Which steps have GPU code, which are CPU stand-ins, and which are absent?
3. What does `DgfBlock128` save in real resident VRAM versus `PackedClusterPool`/uncompressed baselines? Include G-buffer/visibility targets, material payloads, acceleration structures, CPU copies, staging and shadow views. Do not count only the codec bytes.
4. What do the frame-plan receipts (`dgf_bytes_per_triangle`, `virtual_cull`, `workgraph`, `elapsed_ms`) measure? Compare each to an actual frame cost or draw-call count.
5. Where is the single "Tessera" owner? How much of `nanite_cluster_gpu`, `nanite_compressed_visbuf`, `nanite_sw_raster`, `arbor_nanite_gpu`, `tessera.rs` is duplicate or dead? Decide what to keep and what to delete after equivalently tested.
6. What would it take to render one snow-covered boulder/terrain patch through the Tessera GPU path in a real player capture? What is the smallest vertical slice and what should be frozen until that proves itself?
7. Does Tessera have a reason for existence distinct from Nanite? Its claimed differences (DGF-128, nested dielectrics, causal pages/streaming, Arbor/flora synthesis) need a snow-relevant or broader proven win. If not, narrow it to static virtual geometry and delete the overlap.

**Deliverable:** an end-to-end pipeline table (CPU/GPU/absent per step), a VRAM cost model with measured counts, and a `finish one GPU path / narrow / retire` decision.

## The target snow path (so the audit has a goal)

The audit is not a museum tour. It must answer whether each subsystem helps this path:

```text
SharedWorldWeather / scene weather snapshot          authoritative forcing
        │
        ├─ AtmosphereState → ambient precipitation renderer
        │       snow: tiny procedural flake LOD + soft far layer + near shell
        │       rain: physical size/velocity + exposure streak + optional lens-drop near field
        │
        ├─ Seasonal/shared snow pack + contact trail   authoritative depth, density, compaction
        │       terrain/contact mesh → lighting / Tessera only if it actually draws
        │       powder/crust/chunk events → Continuum or PBD only when active
        │
        └─ Surface weather materials / caps            rock, props, trees, terrain
                directional accumulation, shadow-gated glints, wetness, melt
```

Rules:

- **Weather forcing** is not re-owned by a new controller: `SharedWorldWeather` in `foreplay-core` is declared as the authoritative weather state; `AtmosphereState` is its render projection. Rainline's local season/rain state is a scene input to reconcile later, not a fourth global weather owner.
- **Snow depth and mass** stay with the existing seasonal/shared pack. Snowfall visuals cannot add mass. Any spindrift, footprint or clump debit has one owner and a closed ledger.
- **Ambient precipitation is not a physics solver.** Its first pass should be stateless or cheaply stateful in the renderer; compute physics is earned only for a bounded near layer where it changes the image.
- **Continuum** is the candidate for local active particles/powder, not a parallel weather state or a second snow-depth field.
- **Tessera** is a geometry-rendering candidate for receiver meshes, not for snowflakes and not for collision mass. A branch must be drawn through the actual render graph to earn "used".
- **Nanite/Niagara** are reference systems. We borrow measured mechanisms and quality gates; we do not import their content, editor UI or trademarks.

## The supplied EasySnow-style system prompt, reduced to what is already owned

The user-supplied prompt (a weather controller, terrain material blending, prop surface weather attributes, and skeletal-socket trails) is a useful feature checklist but not a safe architecture for this repo. It describes a second system beside the existing one. Adapt it as follows:

| Prompt item | Disposition here | Existing owner |
|---|---|---|
| Global WeatherController + serializable presets | Do not add a third controller. Consume the existing shared weather state; add typed render presets only if they are derived. | `foreplay-core::SharedWorldWeather`, `foreplay-render::AtmosphereState` |
| Terrain snow accumulation in material | Use the existing mass-conserving snowpack and contact renderer; do not make a shader the depth authority. | `foreplay-physics::xtricky_snow::SnowpackField`, Rainline seasonal/shared snow |
| Prop snow/dust/wetness material pass | Use the established seasonal/environment material and cap geometry; add only missing per-instance controls. | Rainline `environment.wgsl`, snow caps; `MatSynth`/WorldField where applicable |
| Skeletal socket snow trails | Existing body/boot/contact work is the starting point. Attach to real sockets, but do not duplicate the contact trail writer. | Rainline `deep_snow`, `contact_trail`, `walk::BootRig` |
| Falling snow / weather visuals | This is the real missing piece in the current build. Build one shared precipitation pass from the research report. | `foreplay-render::atmosphere` schema, not yet a live pass |
| EasySnow-style hybrid 3D-to-sprite flake LOD | Useful target. Use near **aggregate/graupel** clumps and soft/hero particles; use procedural crystal silhouettes for plates/dendrites. Do not make every flake a 3D clump. | New precipitation pass + existing meshlet/instancing path if it earns its cost |
| Curl noise, drag, camera wrap | Already present in both `ContinuumEmitterConfig` and the stateless precipitation volume. Reuse them; do not add another curl implementation. | `continuum_vfx.rs`, `atmosphere.rs` |
| Directional accumulation and glints | Existing winter shader/caps already use directional cover and shadow/normal-gated glints. Add no second mask in the particle pass. | `snow_caps.rs`, `environment.wgsl` |

## Execution plan for the follow-up REA agent

### Phase 0 — Inventory and freeze the question (about half a day)

1. Record the exact UE source version (`5.9.0`, CL 61469031) and a SHA-256 inventory of the files/classes cited. Do not copy them into the repo.
2. Produce a source index for each system with key symbols and the public APIs that could actually be called by a player.
3. Mark every claim with an evidence type: source-observed, test receipt, native capture, inferred, or unknown. Avoid adjectives such as "superior", "class" and "live" without one of those receipts.
4. Read [the existing rendering research](polymour-overhaul/render-research.md), the prior NiagaraFluids audit and the snow report before reading new files. Note overlap; do not redo it.

### Phase 1 — UE Niagara and NiagaraFluids reference read (one agent day)

Read only the paths listed in section A first. Answer its seven questions. Produce one small diagram of the CPU/GPU simulation and renderer path, one renderer capability table, and one "what the current snow pass lacks" list. If a cooked `.uasset` is needed, use REA; record the asset digest/evidence ID and what is missing from the source branch.

### Phase 2 — UE Nanite reference read (one agent day)

Read the renderer and shader entry points in section B. Produce the stage table and the compatibility/exclusion table. Do not attempt a port in this phase. Answer whether Nanite is even a useful comparison for snow geometry and which receiver-based snow problem it helps.

### Phase 3 — Continuum/Tessera source and live-path audit (one agent day)

Read section C/D and build:

- a caller-reachability table for every public solver/pipeline/consumer;
- one call graph of the unified Continuum tier path (not the list in module docs);
- one call graph of the Tessera cluster path and all GPU draw/resolve stages;
- a duplicate/dead-code list with concrete candidates for retirement;
- a small measured report from existing test commands. Do not add new runtime code in the audit.

Suggested first queries (then follow the call sites, not `rg` counts alone):

```sh
rg -n 'ContinuumWorld|ContinuumVfxWorld|ContinuumMatterSolver' crates --glob '*.rs'
rg -n 'TesseraClusterPipeline|execute_frame_plan|ResidentClusterPool' crates --glob '*.rs'
rg -n 'MegawaveWorldRuntime|sync_megawave_runtime' crates --glob '*.rs'
rg -n 'TesseraClusterPipeline' crates/foreplay-player/src/hyper_draw.rs
```

The expected result: the audit will confirm what is in the live path and what is only a test/editor/plan. It must not assume that a public type or a `#[test]` means the player uses it.

### Phase 4 — Decision record and first vertical slice (half a day)

Write an ADR-style decision in the audit document:

- For each system: **wire**, **narrow**, **freeze**, or **retire**, with the evidence and the cost of delay.
- Choose one first snow vertical slice that includes precipitation rendering, material response and contact; do not ship only a particle demo.
- Choose one geometry slice through Tessera only if it draws in the player; otherwise leave Tessera out of the snow path and say so.
- Choose one local powder/chunk path through Continuum only if its live step and ledger are proven; otherwise keep the bounded existing clump pool.

### Phase 5 — Later implementation (separate commit)

Follow the selected first slice. The likely order is:

1. **Ambient precipitation and filter** — the shared renderer from [the snow report](rain-snow-powder-realism.md): snowflake LOD, proper flake shapes, depth-tested rain, shared wind snapshot, scoreboard.
2. **Snow material and contact** — make the existing snowpack/caps/contact path visibly express fresh powder, packed snow, crust and wet snow; fix the load/time compaction gaps.
3. **One local physics event** — a boot or tire puff/spindrift with Continuum (or a PBD chunk pool) driven by stress-rate and a closed mass ledger. Only after the audit says which solver is live.
4. **One Tessera receiver draw** — a snow-covered boulder, rail or terrain patch drawn through the actual GPU DGF/visibility path with a comparable legacy control; report real frame costs and residency.
5. **Nanite/Niagara-class claims** only after a matched measurement on the Apple M5 target and, where available, the independent reference capture.

## Evidence gates for the REA report

| Gate | Pass condition |
|---|---|
| **Claim discipline** | Every "live", "cost", "compressed", "parity" or "superior" statement names a caller path or a test/capture receipt and its residual unknowns. No percentage without its denominator. |
| **Source inventory** | UE version/CL, source file paths/digests and the exact classes/methods read are recorded. No Epic code or assets were copied. |
| **Live-path proof** | For each claimed system, either a player/scene call path that reaches the GPU/physics step, or an explicit "not live" finding. A compiled WGSL module or a passing unit test is not a draw receipt. |
| **Tessera draw test** | At least one real snow-receiver mesh is drawn via Tessera's GPU path in a native frame, or the report states that it is not yet drawable. Compare a legacy path with the same camera, light and mesh. |
| **Continuum step test** | Every Tier 0/1/2 step used by the proposed snow event is named with its invocation site. No "unified" claim if a tier is CPU-only or never stepped. |
| **Cost** | Report warm p50/p95/p99 GPU and CPU, peak resident bytes, draw calls, upload bytes, readbacks and fallback path. Include at least one saturated test. Use the existing snow targets: ≤1.2 ms incremental GPU p95, ≤0.4 ms CPU p95, ≤32 MiB snow-only residency before adding a domain. |
| **Mass** | A snow effect that deposits/removes material has one owner and ≤0.5% closed-event residual, cold-reopen equality and a visible variant identical when rendered from a second view. |
| **Stop condition** | If the audit shows no call path and no direct snow use, stop and mark the subsystem frozen; do not build another module to rescue the name. |

## What to write back

A single audit + decision report is enough:

`docs/design/niagara-continuum-tessera-rea-audit.md`

It should contain:

1. the executive decision and the live-path gap;
2. per-system inventory and call graphs (Niagara, NiagaraFluids, Nanite, Continuum, Tessera);
3. capability/exclusion tables tied to source or REA Evidence IDs;
4. a duplicate/retirement list;
5. the selected snow vertical slice and what remains frozen;
6. the measured gates and any existing receipts reused;
7. remaining unknowns.

Optional raw artifacts go under `docs/design/evidence/niagara-continuum-tessera-rea/` (source inventory JSON, test logs, native capture receipts). No new runtime code in this audit pass. If the audit answer is simply "most of these systems are not live", that is a successful result: it redirects the next engineering day to the snow pass that changes pixels.
