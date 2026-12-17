# Showcase District — Gemini-suggested technology options: rewards and verdicts

**Status (2026-12-15):** Evaluation register for the [showcase gap roadmap](file:///Users/xmacbookm5/Projects/rustgames/showcase_gap_roadmap.md)
options, updated after the second review. **Adopted now:** `egui_snarl`
(pin **0.12.0** for our egui 0.36 stack) for graph-editor UI and `firewheel`
(**0.15.0** graph core, not `bevy_seedling`) for audio-graph execution.
Everything else remains a time-boxed spike, study-only, skipped, or deferred.
Revisit when a spike, benchmark, or renderer-strategy decision changes the
inputs.

**Study principle:** we study every available resource, keep the best ideas,
and implement our own better math in Rust/WGSL where that wins. Study is not
adoption: verify licenses and record attribution before lifting any code, and
never copy third-party assets. "Borrow ideas" is the expected outcome for
almost all of these, especially the moonshot targets.

## Verdict vocabulary

- **Adopt now** — accepted after version/license verification; integrate
  behind the existing gates and keep our core contracts (`EditorCommand`/IR,
  deterministic replay, etc.).
- **Time-boxed spike** — worth proving or disproving on a specific gap; adopt
  only if it passes the stated gate and the [AGENTS.md](../../../AGENTS.md)
  rules (licensing, schema-first, `EditorCommand`/IR, verifier gates).
- **Study / borrow ideas** — do not add as a dependency now; extract what it
  teaches us into our own implementation.
- **Skip** — not worth adopting for the current architecture/goals; keep the
  reasons on record.
- **Deferred / not now** — still tracked, not on the current critical path.
- **All-in-Bevy only** — valuable if the whole engine moved to Bevy's
  renderer/app stack; not a drop-in for our custom `wgpu`/multi-frontend
  engine.

## Option register

| Option | Reward we would gain | Existing counterpart / gap | Verdict and what to study |
| :--- | :--- | :--- | :--- |
| **`avian`** (physics) | ECS-native physics with colliders, collision layers, mesh collider generation, hooks, contact queries, debug rendering and configurable scheduling | `rapier2d/3d 0.36.1` with `enhanced-determinism`, live hotswap, character movement, vehicles, ragdoll and verifier gates. No missing physics capability on the critical path | **Skip.** Keep Rapier. Beating RAGE's locomotion is the PD-torque active-ragdoll + motion-matching layer on top, not a rigidbody-solver swap. Study its control/query ideas only |
| **`landmass`** (navigation) | NavMesh construction and agent navigation for Bevy, height meshes, off-mesh links; avoids inventing a navmesh baker/authoring UX from zero | `foreplay-core::navigation` (NavMesh, A*/grid, Detour-style funnel corridors) and traffic lanes; we lack editor bake/off-mesh authoring | **Quick spike only if it saves weeks** on height-mesh/off-mesh-link authoring. Otherwise put an editor baking UI directly on `foreplay-core::navigation`. Keep our runtime pathfinding |
| **`bevy_hanabi`** (VFX) | Mature GPU-compute particle system: bursts, lifetime curves, feature-rich effect authoring, WebAssembly support | Our GPU particle path plus `NiagaraGasGrid3D`, `ChronosEmitter64`, `VortonFluidField`; continuum/unified solver is the moonshot | **Study and borrow ideas for our superior system; do not adopt.** Study its **Expression Graph → WGSL compiler** in particular. The Niagara-superior play is compiling a visual node graph (authored in `egui_snarl`) into one fused WGSL compute shader driving GPU particles and the XPBD/MPM continuum in one unified memory buffer. Also study its GPU buffer layout, burst/trigger semantics and WASM approach |
| **Bevy Meshlets** (geometry) | Build-time meshlet preprocessing and automatic LODs for huge static geometry; maintained upstream | Our hierarchical meshlet LOD DAG, QEM seams, two-pass Hi-Z, 64-bit VisBuffer, 3DGS, destructible meshlet, SDF/gen-2 direction | **Skip as dependency; study and benchmark.** Study **jms55's meshlet implementation** for memory layout and GPU-driven culling: suballocated mega-buffers for vertex/meshlet/bounding-sphere data, 8-byte `(instance_id, meshlet_id)` cluster addressing, and 4-meshlet groups for LOD simplification. See assessment below |
| **Solari** (GI/raytracing) | Real-time path-traced renderer, major quality/feature improvements and macOS/Metal support; production maintenance by Bevy | Our Radiance Cascades/voxel GI, GPU path tracer + SVGF, Lumen-style cache, MegaLights, VSM, gen-2 GI work, custom `wgpu 30` | **Skip as dependency; study and benchmark.** See assessment below. Strong short-term candidate for photoreal GI in a Bevy renderer; study path tracing, denoising, reservoir/direct-light and upscaling techniques |
| **`bevy_seedling`** (audio integration) | Bevy ECS audio graph integration and audio I/O initialization; sound/entity ergonomics | Our `AudioServer` on `cpal`/`symphonia`, timeline, effects | **Skip in favor of `firewheel`**, which is designed to run outside Bevy. Keep its graph/I/O model as reference only |
| **`firewheel`** (audio graph/DSP) | Audio graph and DSP node runtime; explicitly designed to run outside Bevy, `no_std`-compatible, real-time-safe graph execution (verify source claims), hot-unplug handling | Custom DSP effects and physical-modal synthesis (`ModalResonatorBank`, `WaveguideStringVoice`, `physical_metasound`, `imuse`, `harmonix_gameplay_volumes`) | **Adopt the graph core now** (`firewheel 0.15.0`, MIT OR Apache-2.0; `firewheel-core` depends on `bevy_platform ^0.20.0`, matching our Bevy 0.20.1). Do **not** adopt `bevy_seedling`. Wrap our `ModalResonatorBank`/`WaveguideStringVoice` as custom nodes; keep our `cpal`/`symphonia` hardware/timeline/3D stack and disable default features that pull `firewheel-cpal`/`symphonium`/`sampler_node` |
| **`bevy_ui`** (UI) | Bevy's native UI and widget ecosystem | `egui` editor, Godot `Control` layout solver, `foreplay-ir`, Three.js/Godot dual-engine authoring | **Skip.** Our Control layout + IR export to Godot/Three.js is a major architectural asset; Bevy UI would fight it |
| **`bevy_lunex`** (UI layout) | Retained layout engine writing Bevy transforms; 2D and 3D UI support without Taffy | `foreplay-core::ui_layout` (`Control`) and `egui` editor | **Skip completely.** Borrow layout/3D-UI ideas for the WYSIWYG designer only, not the dependency |
| **`bevy_replicon`** (replication) | Server-to-client ECS replication with change lists and remote entity handling | `foreplay-net`: deterministic codecs, `iris_quantized`, `repgraph_netprediction`, relay/lockstep | **Evaluate jointly with `lightyear`; likely skip.** Only worth adopting if the ECS replication model fits and it does not replace our deterministic replay; study visibility/change semantics |
| **`lightyear`** (netcode) | Modular Bevy server-client netcode with WebTransport/WASM, deterministic replication compatible with lockstep and prediction/rollback, client-side prediction | Custom `foreplay-net`; gaps are real transport, prediction, late-join and shard authority handoff | **Strict time-boxed spike** for transport + prediction under `foreplay-net`. If it is too coupled to Bevy's App, stop and study its input-buffer rollback and WebTransport/QUIC framing for our own `#223`/`#226` gaps. Keep our deterministic replay gates |
| **`egui_snarl`** (node graph editor) | Turnkey node-graph canvas inside egui: bezier wires, zoom/pan, multi-connect, box-select, serialization; pure egui, stores typed graph data, routes connections through `SnarlViewer` callbacks | Nothing yet; node-graph editors for materials/VFX/audio/PCG are planned (320-gap `#216`, lane S8) | **Adopt now**, but pin **0.12.0** for our egui 0.36 stack (MIT OR Apache-2.0; rust 1.92). `egui_snarl 0.13.0` requires `egui ^0.37`, so using it means a coordinated egui/eframe/egui-wgpu/egui_dock upgrade. Route every create/move/connect/delete callback into `EditorCommand` / `foreplay-ir` |

## Adopted now — compatibility check (2026-12-15)

Verified from crates.io metadata ([egui-snarl](https://crates.io/crates/egui-snarl/0.12.0),
[firewheel](https://crates.io/crates/firewheel/0.15.0)):

- **`egui_snarl 0.12.0`** — MIT OR Apache-2.0, rust-version 1.92, edition
  2024, depends on `egui ^0.36`, `ahash`, `egui-scale 0.6.1`, `slab`,
  `smallvec`. This matches our workspace (`egui 0.36`, Rust 1.95, edition
  2024). **`0.13.0` requires `egui ^0.37`**; do not add 0.13 unless we
  deliberately upgrade `egui`/`eframe`/`egui-wgpu`/`egui_dock` together. All
  node/wire mutations must go through `SnarlViewer` callbacks into
  `EditorCommand`.
- **`firewheel 0.15.0`** — MIT OR Apache-2.0, edition 2024. `firewheel-core
  0.15.0` depends on `bevy_platform ^0.20.0` (matches our Bevy 0.20.1), with
  optional `bevy_ecs`/`bevy_reflect` and optional `glam` versions. Default
  features pull `cpal`, `symphonium`, `sampler_node`, and `tracing`; use
  `default-features = false` and select only the graph/nodes needed so our
  `cpal`/`symphonia` hardware + timeline stack stays the I/O path. Verify the
  source-level real-time-safety/no_std/hot-unplug claims before relying on
  them.

## Deferred and architectural suggestions

| Suggestion | Reward | Why deferred / not adopted now | What would change the verdict |
| :--- | :--- | :--- | :--- |
| **Reflect-first plugin contract** (dynamic inspector from arbitrary `bevy_reflect` components) | Third-party components get editor UI for free; faster plugin ecosystem | Conflicts with AGENTS.md: all frontends read/write `foreplay-ir`, editor mutations never bypass `EditorCommand`. As written it creates a second source of truth that undo, `.fscn` and other frontends do not track | Reflect metadata is registered as an IR schema and edits still happen through `EditorCommand` |
| **Parallel new crates** (`foreplay_geo`, `foreplay_continuum`, `foreplay_gi`, `foreplay_acoustics`, `foreplay_locomotion`, `foreplay_interiors`, `foreplay_cognition`, underscore-style bridges) | Clean boundaries, independent parallel ownership, clear crate-level gates | Duplicates existing kebab-case crates and splits the source of truth; the only accepted new runtime crate is headless `foreplay-sim` (PLAN §13). Most of these are modules inside existing crates today | A module becomes large and independently gated enough to justify extraction with its own license/API queue |
| **Roadmap re-sequencing** (PIE/physics/nav first, then render, then simulation) | Faster greenfield feature order without port dependencies | Conflicts with Hyper port baseline → Voyager port → unified sandbox; would put moonshots ahead of parity and destabilize Track H/F | Hyper/Voyager baseline closes, or a lane is proven isolated from track gates |
| **Reusing Fernbank for the urban showcase** | Existing recognizable project and asset base for the new showcase | Fernbank is the GPL Hyper-derived game with its own asset remaster and brand; cross-credit is forbidden. The showcase is a new map/template | A deliberate strategy change that redefines Track F/Fernbank |
| **Showcase F/X track and RAGE-style pillars** | Visual spectacle and engine superiority (continuum, SDF, modal audio, active ragdoll, traffic, interiors, cognition, shard handoff) | Deferred post-baseline backlog; see [Convergence backlog](../convergence/README.md#backlog--deferred-post-baseline) and the [Showcase District plan](README.md) | Post-baseline, or an isolated lane that does not touch Track H/F gates |

## Deferred F/X and moonshot study list

These are moonshots, not dependency decisions. We study the best available
resources and build something better than the source rather than settling for
the first library.

- **Unified continuum/VFX (Niagara-superior):** study `bevy_hanabi`'s
  **Expression Graph → WGSL compiler** (not just its feature list) and the
  existing `NiagaraGasGrid3D`/`XpbdClothMesh`/`ChaosFleshTetMesh` work. The
  target is a visual node graph (authored in our adopted `egui_snarl`) compiled
  into one fused WGSL compute shader that drives GPU particles and the
  XPBD/MPM continuum in one unified memory buffer; extend our own continuum
  route.
- **SDF micro-geometry/micro-destruction (Nanite-superior):** study **jms55's
  meshlet implementation** (suballocated mega-buffers for vertex/meshlet/
  bounding-sphere data, 8-byte `(instance_id, meshlet_id)` cluster pairs,
  meshlet graphs partitioned into 4-meshlet LOD groups) alongside our SDF
  caves, `boolean_csg`, meshlet/VisBuffer/3DGS line and gen-2 HoloPrism.
  Owning the wgpu visibility buffer lets meshlet clusters cover rigid
  macro-geometry while analytical/SDF raymarching covers destructible/organic
  micro-detail in the **same visibility pass** — something Nanite still
  struggles to unify cleanly. Keep destruction and deformation in the design
  from day one.
- **Hybrid GI (Lumen-superior):** study Solari's path tracing/denoising while
  testing our Radiance Cascades + hybrid path-traced/specular augment on equal
  scenes and hardware.
- **Physical-modal acoustics (MetaSounds-superior):** host our
  `ModalResonatorBank` and `WaveguideStringVoice` as custom `firewheel` nodes
  (the adopted graph core), then spend custom effort on `physical_metasound`
  coupling to collision impulse, contact area and material data.
- **Physics-first locomotion:** study `euphoria_ragdoll`, `PoseSearchDatabase`,
  `locomotion_crafter` and `avian`'s control/query ideas for our Rapier-based
  motion-matching + PD-torque active ragdoll and SDF contact IK.
- **Traffic/crowds, deterministic interiors, episodic cognition, shard
  handoff, multi-instance PIE, WYSIWYG UI, node-graph editors:** keep them in
  the backlog; map each to existing modules and the
  [320-gap roadmap](../03_300_gaps_and_moonshots_roadmap.md).
- **Temporal simulation, NPC routines/lifespans, biome/animal ecology, memetic
  culture and physical evidence:** the [Living World & NPC AI plan](../living-world/README.md)
  (PLAN §14) synthesises these ideas with gates and milestones.
- **Convergence research references** (`web-ocean`, `poseidon`, `SimpleHydrology`,
  `Eanpa-Sky`, terrain-erosion-3-ways, procedural-weather reference): inspiration
  only; verify each license before importing code and attribute when used.

## Collision, demolition and vehicle crush targets

The showcase needs **good collisions and demolitions**: buildings that fall
apart, and cars that crush like GTA 6 with doors, hoods, windows and other
pieces that detach and fall apart. This is a first-class physics/render/audio
pillar, not a particle effect.

- **Existing base:** `foreplay-physics::destruction_cloth_crush`
  (`StrainDestructionGraph`, `CoachworkCrushRig` with elastic yield/plastic
  dent/latch detachment, `XpbdClothMesh`, `PendulumWebTether`),
  `chaos_fracture`, `chaos_flesh_vehicles_fluids`, `euphoria_ragdoll`,
  `vehicle`; `foreplay-render::destructible_meshlet`;
  `foreplay-polyamour::{boolean_csg, mesh_slicer}`; `foreplay-core::sdf_caves`.
- **Vehicle crush:** progressive body deformation with permanent plastic set;
  doors, hoods, trunks, bumpers and windows as breakable sub-assemblies with
  hinges/latches; glass shatter into shards; wheel/suspension damage;
  collision against buildings, other vehicles, debris and the player; detached
  parts become simulated rigid bodies and remain coherent in replay/netcode.
- **Buildings:** structural support graph with load paths and strain
  thresholds; partial/progressive collapse when supports fail; broken
  walls/floors/roofs; mass-conserving debris islands; collision/nav/occlusion
  updates as geometry changes.
- **Collision quality:** convex decomposition and compound shapes, CCD,
  debris-vs-world contacts, friction/materials, deterministic broadphase and
  stable stacking; no tunnelling or exploding stacks; thousands of shards
  within budget.
- **Rendering/audio:** destructible meshlets/SDF fracture with HLOD/impostors
  and streaming; impact audio synthesized from impulse/contact/material
  (modal synthesis, S8).
- **Gates:** deterministic crash/collapse replays, mass/energy budgets within
  tolerance, collision correctness/softlock checks, frame-time and content-byte
  budgets, and late-join/persistence of destruction state.

## Assessment: Bevy Meshlets and Solari vs. our direction

Honest comparison — no decision is made here, but the default assumptions
should be explicit.

- **Bevy Meshlets:** a competent, maintained virtual-geometry baseline:
  build-time meshlet preprocessing, automatic LODs, huge static geometry. Our
  direction (hierarchical LOD DAG, seam-locked QEM, two-pass Hi-Z, 64-bit
  VisBuffer, 3DGS, destructible meshlets, SDF/gen-2 micro-geometry) is aimed
  higher, especially for dynamic destruction and procedural content. **I do
  not think Bevy Meshlets is the better bet for surpassing Unreal/RAGE** —
  it is a safer baseline for plain static geometry, not a dynamic-destruction
  system. Study jms55's memory layout specifically: suballocated mega-buffers
  for vertex/meshlet/bounding-sphere data, 8-byte `(instance_id, meshlet_id)`
  cluster addressing, and 4-meshlet LOD groups; then run meshlet clusters for
  rigid macro-geometry and analytical/SDF raymarching for destructible micro-
  detail in the same visibility pass. Caveat: our ambition is ahead of our
  proven maturity in places; the
  [320-gap audit](../03_300_gaps_and_moonshots_roadmap.md) flags some
  next-gen modules as CPU reference scaffolds. We must benchmark our live
  pipeline, not trust module names, and borrow Meshlet preprocessing/LOD
  ideas where they are cleaner.
- **Solari:** a genuine, strong contender for photoreal GI/reflections. As a
  production-grade, maintained real-time path-traced renderer with Metal
  support, it is **arguably the better short-term shot at visual fidelity and
  lower R&D risk** than our homegrown path tracer. But it is tied to Bevy's
  renderer/app stack (not a drop-in for our `wgpu 30` pipeline), is
  hardware-raytracing-oriented/photoreal-first, and does not by itself serve
  our north star of beating Unreal on lower-grade hardware with a procedural,
  multi-frontend engine. **For our specific efficiency-on-lower-hardware +
  custom-engine goal, our Radiance Cascades/hybrid + gen-2 direction remains
  the right bet, but it must prove itself.** Do not let it become an
  open-ended bet: run a head-to-head benchmark on the wet-night street scene
  (quality, frame time, VRAM, determinism) and be willing to adopt Solari
  techniques or a high-end backend — or make a deliberate Bevy-renderer
  strategy decision — if our pipeline misses the gates.

## Decision queue and pass criteria

| Candidate | Decision | Action / question | Gate or fallback |
| :--- | :--- | :--- | :--- |
| **`egui_snarl`** | **Adopt 0.12.0 now** | Integrate the graph canvas (first editor: material or VFX); `SnarlViewer` callbacks emit `EditorCommand`/IR; serialize the typed graph | Version/license checked; graph edits round-trip through `.fscn`; if 0.13 features become required, plan the egui 0.37 stack upgrade deliberately instead of mixing |
| **`firewheel`** | **Adopt 0.15.0 graph core now** (skip `bevy_seedling`) | Use `default-features = false`; wrap `ModalResonatorBank`/`WaveguideStringVoice` as custom nodes; keep our `cpal`/`symphonia` hardware, timeline and 3D stack | One modal/waveguide voice works as a node; no timeline/3D/hardware test regressions; source-verify real-time safety, no_std and hot-unplug before relying on them |
| **`lightyear`** (+ `bevy_replicon` reference) | **Strict time-boxed spike** | Can transport + prediction/rollback sit under `foreplay-net` without breaking deterministic replay? | Two-process WebTransport/UDP room on `bevy_ecs 0.20.1`; late-join and prediction tests pass; replay gates green. If coupled to Bevy App, stop and study input-buffer rollback + WebTransport/QUIC framing for `#223`/`#226` |
| **`landmass`** | **Quick spike only if it saves weeks** | Navmesh height-mesh/off-mesh authoring on an S1 procedural block | Usable bake/off-mesh links, acceptable coupling/license, no runtime nav regression; otherwise editor bake UI on `foreplay-core::navigation` |
| **`avian`** | **Skip** | Keep Rapier; build PD-torque active ragdoll + motion matching on top | Revisit only if Rapier blocks a required capability or the engine goes Bevy-first |
| **`bevy_ui` / `bevy_lunex`** | **Skip completely** | Keep Control layout + IR/Godot/Three.js export; borrow layout/3D-UI ideas only | Revisit only under a deliberate multi-frontend change |
| **`bevy_hanabi`** | **Study-only** | Expression Graph → WGSL compiler; fused particle/continuum compute; authoring model | Do not add a dependency; feed our continuum system |
| **Bevy Meshlets / Solari** | **Study/benchmark-only** | jms55 meshlet memory layout/cluster addressing/LOD groups; Solari path tracing/denoising/upscaling; unified visibility pass with SDF micro-detail | Benchmark on the showcase scene; do not switch renderer without a deliberate strategy decision |
| **Deferred F/X / RAGE pillars** | **Deferred post-baseline** | Continuum, SDF micro-destruction, modal acoustics, active ragdoll, traffic, interiors, cognition, shard handoff | Land via isolated post-baseline lanes; see the [Showcase District plan](README.md) |

All integration work and spikes are time-boxed, land behind existing gates,
and must leave Track H/F gates green.
