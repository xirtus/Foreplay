# Showcase District — procedural urban showcase plan

**Status (2026-12-15):** Planning brief, not started, not a committed phase.
It translates the [showcase gap roadmap](file:///Users/xmacbookm5/Projects/rustgames/showcase_gap_roadmap.md)
into a new map/template for Foreplay. It is **not Fernbank**, is not Track H
evidence, and does not reorder the current Hyper → Voyager → unified-sandbox
sequence. Foundation work that does not touch Track H gates may start in
parallel.

## Purpose and visual north star

A dense, atmospheric 4-block twilight urban/suburban district: a 24-hour neon
diner, a run-down motel, a busy multi-lane intersection and rain-slicked
alleys. It is the visual and technical showcase for the combined Hyper (third
person) + Voyager (first person) sandbox and the moonshot engine work.

Target impressions:

- a photoreal wet-night street: neon reflections on wet asphalt, rain streaks
  and puddles, headlights, fog/volumetric atmosphere, readable silhouettes and
  strong lighting contrast;
- a living district: procedural buildings and interiors, dense props/foliage,
  traffic through the intersection with jams and reroutes, pedestrians;
- physical spectacle: SDF micro-destruction, cloth/objects/debris, cars that
  crush and deform (doors, hoods, windows and panels detaching), buildings that
  fall apart structurally, glass that breaks, reactive modal audio;
- a playable loop: walk from street into the diner with no load, brawl/shootout,
  foot chase across the district, and co-op takeover of a shard.

The four roadmap scenarios (Rush Hour in the Rain, The Diner Altercation, The
Alleyway Foot Chase, Seamless Co-op Takeover) are the acceptance stories. Build
the shortest path to a convincing slice first — one wet, neon-lit block with one
enterable procedural interior — then grow to the full district.

NPC routines, memories, ecology, time skips and evolving biomes are the
separate [Living World & NPC AI plan](../living-world/README.md); the district
is a first consumer once that post-baseline pillar and the Hyper/Voyager ports
are ready.

## Rules for every workstream

- Keep the `MPL-2.0` runtime / `GPL-3.0-only` tooling boundary from
  [AGENTS.md](../../../AGENTS.md). No GPL-only dependencies in runtime crates.
- All editor mutations go through `EditorCommand` / `foreplay-ir`; no second
  source of truth. No Reflect-only editor path.
- Reuse and upgrade existing modules before adding a crate or dependency. The
  showcase roadmap names `avian`, `landmass`, `bevy_hanabi`,
  `bevy_seedling`/`firewheel`, `bevy_replicon`/`lightyear`,
  `bevy_ui`/`lunex` and Bevy Meshlets/Solari; treat them as ideas, not mandates.
  A new dependency needs a measured spike and license check.
- Deterministic seeds and fixed-point/integer generation where cross-platform
  parity matters. Schema-first; add tests and a receipt with every lane.
- **Study every resource; use better math.** We study all available options
  (including deferred ones and the Gemini-suggested libraries), keep the best
  ideas, and implement our own better math in Rust/WGSL where that wins. Study
  is not adoption: verify licenses and attribution before borrowing code.
  The full reward/verdict register is in the
  [technology evaluation](technology-evaluation.md).
- **Adopted for integration (2026-12-15):** `egui_snarl 0.12.0` for node-graph
  editors (do **not** use 0.13 yet — it requires egui 0.37 while our workspace
  pins egui 0.36) and `firewheel 0.15.0` graph core for audio-node execution
  (not `bevy_seedling`); wrap our physical-modal voices as firewheel nodes.
  Details and version checks: [technology evaluation](technology-evaluation.md#adopted-now--compatibility-check-2026-12-15).
- Do not change Track H source-faithful behavior, Fernbank asset identity, or
  existing parity evidence. Player-facing showcase surfaces use only
  Foreplay/showcase identity; no Unreal/Hyper names or third-party assets.
- Measure: frame time, VRAM/RAM, content bytes, streaming/startup, visual
  quality (SSIM/FLIP where relevant), determinism and replay. The efficiency
  north star in [Convergence](../convergence/README.md) still applies.

## Reuse map (build on these)

| Area | Existing foundation | Main new work |
| :--- | :--- | :--- |
| PCG / city grammar | `foreplay-core::{wfc_world, facade_grammar, pcg, pcg_graph, pcg_biome_assemblies, city_blocks, city_facade, city_lanes, city_rebuild, city_rules, city_stream, sector_loader, scene_residency}`; `templates/{dystopia-noir, lantern-crossing, electric-dreams-pcg}` | one seed tree, influence fields, exterior↔interior grammar, socket kits |
| Lighting / GI / post | `foreplay-render::{gpu_gi_compute, gpu_pathtracer, lumen_zero, lumen_vsm_hair_volumes, megalights_substrate, gen2_moonshots, cine_postprocess}` | hybrid GI showcase, neon/headlight/contact-light quality, measured gate |
| Atmosphere / weather / wet | `foreplay-render::{noir_atmosphere, weather_surface, water, celestial}` | unified `AtmosphereState`, rain, puddles/wetness, fog, spray |
| Geometry / streaming | `foreplay-render::{meshlet, visbuf_pipeline, gpu_visbuf_3dgs_sr, velo_cluster, destructible_meshlet}`; `foreplay-polyamour::{boolean_csg, mesh_slicer}`; `foreplay-core::sdf_caves` | SDF micro-detail/destruction beyond SDF caves, hybrid meshlet/SDF path |
| Traffic / crowds | `foreplay-core::{mass_city, city_lanes}`; `foreplay-physics::vehicle`; `foreplay-ai::{crowd, flow_lane, htn, utility}`; `lantern-crossing` fixture | 3-tier GPU macro↔micro traffic/pedestrian sim |
| Interiors / destruction / collisions | `foreplay-core::wfc_world`; `foreplay-physics::{destruction_cloth_crush, chaos_fracture, chaos_flesh_vehicles_fluids, euphoria_ragdoll, vehicle}`; `foreplay-render::destructible_meshlet`; `foreplay-polyamour::{boolean_csg, mesh_slicer}` | procedural interiors + sparse diff persistence; SDF chips; building collapse; GTA-6-class vehicle crush with detachable doors/hoods/windows/panels; robust debris collision |
| Audio | `foreplay-audio::{physical_metasound, procedural_synth, spatial3d, acoustic_raytrace, effects, hardware_io}` | collision-impulse coupling for modal impact/scrape/ricochet |
| Locomotion / physics-first animation | `foreplay-core::{ik_motion, locomotion_crafter, controlrig_deformer}`; `foreplay-physics::{euphoria_ragdoll, character_controller, parkour_climb, traversal}`; `foreplay-fps` | motion matching + PD-torque active ragdoll + SDF contact IK |
| Net / persistence | `foreplay-net::{iris_quantized, repgraph_netprediction, relay}` | spatial shard authority handoff, late-join diff sync |
| Player / editor / export / verification | `foreplay-player` hydration; `foreplay-editor`; `foreplay-harness`; `foreplay-export`; `foreplay-verifier` | template hydration, multi-instance PIE, showcase gates and receipts |

## Procedural World & Interiors pillar

This is the content strategy that makes the district visually rich while small.
Extend the Phase 5 PCG work in [Convergence](../convergence/README.md#phase-5--futuristic-pcg--gpu-instancing);
do not turn it into a separate parallel engine.

1. **One deterministic seed tree** — `world → district → block → lot → building
   → floor → room → prop`. Every generated object is addressable by its seed
   path and rule-set version. Regenerate from the path; persist only player
   changes (sparse diff log) and versioned seeds/rules for saves and
   multiplayer.
2. **Macro → micro dependency order** — terrain/climate/biome → rivers and
   erosion → roads/rail/utilities → lots → building envelopes → interiors →
   props/foliage. Each layer reads the previous one so everything fits.
3. **Global influence fields + local solvers** — height/slope/water, land-use
   density, road access, climate, sound/visibility zones drive placement and
   blending continuously (biome weights, transition pieces, material masks),
   with WFC/grammar/space syntax for local assembly. No hard biome walls.
4. **Socket-based modular kits** — shared grid, semantic sockets (door, window,
   roof, pipe, vault/grapple edge), shared UV/trim/material conventions and
   tags. Hero assets stay authored; everything around them is generated from a
   curated vocabulary.
5. **Gameplay derived at generation time** — collision, NavMesh/links,
   doors/portals, lighting probes, occlusion/audio material tags, cover,
   climb/vault points and detail objects come from the same grammar. No
   separate hand-fixing pass.
6. **Validation** — connectivity/reachability, no overlaps, no softlocks,
   deterministic rebuild tests, cross-platform integer output. Verifier gates
   travel with the generator.
7. **Runtime discipline** — async generation off the main thread, cell/chunk
   streaming, cook stable variants where generation is costly, GPU culling /
   instancing / VisBuffer / HLOD, and a strict generation-time budget.
8. **Quality control** — authored palettes and style constraints, rejection
   sampling/quality scoring for composition, hand-picked landmark seeds.
   Random is not the goal; coherent variety is.
9. **Content-bytes accounting** — report generated-content rules/kits/seed
   sizes against baked-instance equivalents. This is the main proof of the
   pillar.

## Collision, demolition and vehicle crush

Good collisions and demolition are a first-class showcase target: buildings
that fall apart and cars that crush with doors, hoods, windows, bumpers and
panels detaching and falling apart. Detailed targets and existing modules are
in the [technology evaluation](technology-evaluation.md#collision-demolition-and-vehicle-crush-targets);
the short version:

- structural support/strain graphs for progressive building collapse, with
  mass-conserving debris islands and collision/nav/occlusion updates;
- progressive vehicle body deformation (plastic set), breakable
  hinges/latches for doors/hoods/trunks/windows, glass shards, suspension
  damage, and detached parts simulated as rigid bodies;
- deterministic, tunnelling-free collision for thousands of shards, with
  destruction state persisting and replicating.

## Parallel fan-out lanes

Owners follow [AGENTS.md](../../../AGENTS.md): Carbon for runtime/semantic
invariants and verification; Hydrogen for editor/tooling flows. Each lane is
independently landable and must leave the workspace green.

| Lane | Scope | Primary crates | First deliverable / gate |
| :--- | :--- | :--- | :--- |
| **S1 — Procedural seed & city grammar** | Seed tree, influence fields, macro→micro layout, city blocks/lots/buildings, biome/road blending; extend `city_*`, `wfc_world`, `facade_grammar`, `pcg_biome_assemblies` | `foreplay-core` | Headless generated district fixture; deterministic rebuild test; content-bytes report |
| **S2 — Procedural interiors & persistence** | Room/floor grammar from building envelope, sockets, props, doors/portals/nav; sparse diff log; streaming | `foreplay-core`, `foreplay-player`, `foreplay-net`, `foreplay-export` | Enter/leave/re-enter preserves destruction; late-join diff sync test |
| **S3 — Wet-night atmosphere & postcard** | Unified `AtmosphereState`, rain, puddles/wetness, fog, neon/headlight look, post | `foreplay-render` | Rendered dusk-rain street fixture; visual A/B receipt + frame-time budget |
| **S4 — GI & lighting showcase** | Radiance Cascades/hybrid GI, glossy wet reflections, dynamic neon/headlights, contact lighting; study Solari's path tracing/denoising for the head-to-head benchmark | `foreplay-render` | Ghost-free moving-light test; SSIM/FLIP receipt; perf gate; documented comparison vs Solari on the same scene |
| **S5 — Geometry, demolition & streaming** | SDF micro-geometry/destruction, hybrid meshlet/SDF (meshlet macro geometry + analytical/SDF micro-detail in one visibility pass), VisBuffer/3DGS/HLOD/impostors, streaming; **building collapse + vehicle crush** with detachable doors/hoods/windows/panels, glass shards and debris collision; extend destruction/physics modules. Study jms55's meshlet memory layout, 8-byte cluster addressing and 4-meshlet LOD groups | `foreplay-render`, `foreplay-physics`, `foreplay-polyamour`, `foreplay-core`, `foreplay-export` | Deterministic crash/collapse replays with mass/energy budgets; mid-density district renders at target frame time; measured bytes vs baked |
| **S6 — Traffic & crowd 3-tier sim** | GPU macro traffic/pedestrian flows, promotion/demotion to full physics/AI near player, jam propagation, water spray hooks | `foreplay-core`, `foreplay-physics`, `foreplay-ai`, `foreplay-render` | Lantern Crossing-style headless replay at higher scale; deterministic throughput/jam test |
| **S7 — Physics-first locomotion** | Motion matching + PD-torque active ragdoll, SDF contact IK (rails/fences), stumble/momentum, vaults | `foreplay-physics`, `foreplay-core`, `foreplay-fps` | Chase route replay: hand/foot contact, stable ragdoll; determinism + feel receipt |
| **S8 — Modal audio, VFX continuum & graph editors** | Host modal/waveguide voices as custom **firewheel 0.15.0** nodes; collision-impulse/contact-driven modal synthesis; unified XPBD/MPM continuum particle/fluid extension; **egui_snarl 0.12.0** node editors (material/VFX/audio/PCG); compile a node graph (Expression-Graph → WGSL idea from `bevy_hanabi`) into one fused compute shader driving particles + continuum | `foreplay-audio`, `foreplay-render`, `foreplay-editor`, `foreplay-harness` | Physically varying impact/ricochet/shatter demo; firewheel nodes with no timeline/3D regressions; graph edits through `EditorCommand`/IR; perf/zero-alloc gate |
| **S9 — Showcase assembly & gates** | First wet-neon block + enterable diner, scenario scripts, hydration, multi-instance PIE, export and verifier receipts | `foreplay-player`, `foreplay-editor`, `foreplay-export`, `foreplay-verifier` | Headless replay of first slice; rendered receipt; content/frame budget; no Track H/F regressions |

Suggested order: S1 and S3 start first (content strategy and the look), with
S6/S7/S8/S5 as parallel module work; S2 needs S1's seed contract; S9 assembles
as soon as a block and interior exist. The full four-scenario, co-op demo waits
for the Voyager port and the post-baseline Convergence phases.

## Open decisions

- Final name of the map/template (keep "Showcase District" as working title).
- Target hardware tiers and concrete frame-time / memory / content-byte numbers
  for the first slice.
- Which procedural kit pieces are authored first (doors, windows, walls, roofs,
  interior shells, street furniture, neon signs).
- Whether the first look uses the existing `dystopia-noir` noir atmosphere or a
  new dusk-rain grade, and where visual baselines live.
- When the display F/X track moves from backlog into committed phases.
- Whether our GI/meshlet pipeline beats Bevy Meshlets/Solari on the same
  showcase scene (benchmark gate); if not, whether to adopt their techniques,
  a high-end backend, or a Bevy renderer strategy.
- Whether to stay on egui 0.36 + `egui_snarl 0.12.0` or deliberately upgrade
  the egui stack (0.37 + `egui_snarl 0.13`) later.
- Whether the time-boxed `lightyear` and `landmass` spikes pass their gates;
  see the [technology evaluation](technology-evaluation.md#decision-queue-and-pass-criteria).
