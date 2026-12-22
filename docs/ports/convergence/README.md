# Foreplay Convergence — pure-Rust futuristic alternative (Track X)

**Standalone Fluid Engine — Neptune (`MPL-2.0`):** Our unified pure-Rust real-time GPU water, waterfall, and ocean simulation engine lives in its own standalone repository at [github.com/xirtus/neptune](https://github.com/xirtus/neptune) (`neptune` crate on `wgpu 30`, zero engine lock-in: 2.5D SWE + caustics/normal/inverse masks, 3-cascade IFFT ocean, narrow-band 3D APIC/FLIP, anisotropic SSFR, live GPU cliff-lip extraction, detached poured-glass 3D lens waterfalls + 262k stateless streaks, 65k Weber/entrained-air particles, curl-swirled elemental vapor, and rigid-body buoyancy).

**Status (2026-12-15):** Direction and roadmap only; no implementation started.
Per the current plan, the full Convergence track begins after the
source-faithful Hyper port (Track H) reaches its baseline. Fernbank (Track F)
is the first consumer of the selected Foreplay-advantage components that
Convergence prepares (water, weather, rivers, heroic flight).
After the Hyper baseline the current direction ports Voyager (VPS/FPS) as well,
then merges it with Hyper into one unified first-/third-person open-world
sandbox (Phase 4 below).

The [game starter guide](../../FOREPLAY_GAME_STARTER.md) covers the editable
Foreplay templates, the gameplay and rendering systems available in the
checkout, and the integration gates for a single native sandbox.

## North star

One **unified AAA experience** on Foreplay's pure-Rust engine — one player, one
world, seamless modes — that delivers **more realism on meaningfully
lower-grade hardware than Unreal Engine can practically permit**, measured by
lower frame times, lower VRAM/RAM, smaller content, faster startup/streaming
and lower authoring cost, while keeping deterministic simulation and one
clean, composable architecture.

Every Convergence phase must move at least one of these metrics without
regressing the others. None of these claims are made until measured.
Proposed success gates (calibrate against concrete hardware tiers and the
cheapest comparable Unreal reference configuration):

- frame time at fixed scenes/settings on a low tier (Steam Deck-class /
  integrated-GPU baseline) and a mid tier (RTX 3070-class);
- peak VRAM/RAM and content bytes per scene;
- startup and streaming latency;
- visual/perceptual quality (SSIM/FLIP) at equal or better realism;
- deterministic tick/rollback behavior and authoring/procedural coverage.

This is the overall objective of Track X; the detailed phases below are the
route.

## Relationship to the other tracks

| Track | Purpose | Assets | Evidence |
| :--- | :--- | :--- | :--- |
| **H — Hyper port** | Source-faithful parity with the supplied Hyper GameDev Suite | Original Hyper content, unchanged | `docs/ports/hyper-gamedev-suite/`, `parity.json`, oracle runs |
| **F — Fernbank GPL project** | GPL game: Hyper-derived gameplay, own remade assets, selected Foreplay advantages | Fernbank-owned remakes (one at a time) | `docs/ports/fernbank/` |
| **X — Convergence** | The long-term pure-Rust, future-first composition of the best parts of every framework, rewritten and reorganized | Original/procedural Fernbank-compatible content | This plan and per-phase tests |

Rules:

- **H stays source-faithful.** Convergence or Fernbank work must never change
  Track H outputs, source assets or parity evidence.
- **F and X may deliberately diverge from Hyper** where a Foreplay subsystem
  is better (water, weather, rivers, flight, modes, AI, PCG). Keep those as
  documented Foreplay additions, not parity claims.
- **F is the first consumer.** Fernbank takes Convergence components as they
  land; Track X is broader than Fernbank and does not wait for every asset to
  be remade.

## Principles

- Anchor the roadmap on a **clean ECS data-oriented core** in Foreplay. Extract
  the decoupled Hyper primitives (inventory, crafting, building snap sockets,
  stat modifiers) into pure Rust traits, then replace Hyper's weakest
  subsystems with lightweight, GPU-compute-first implementations before
  layering dual-perspective gameplay modes and Athena AI.
- **Schema-first, behavior-driven extraction (all tracks).** Hyper is a
  design specification and data-schema source, not a code template.
  "Source-faithful" (Track H) means observable behavior, data and asset
  parity — not a 1:1 Blueprint-to-Rust translation. Write/update
  [HYPER_SPEC.md](../hyper-gamedev-suite/HYPER_SPEC.md) first, then implement
  idiomatic ECS/Rust: typed schemas → immutable handles, fine-grained
  components, typed events once per tick, composition, bitflags/interned
  ids, dirty-flag change detection, deterministic input commands. Skip
  heavy Unreal bloat and always ask "what is the better way to do this?".
  Build headless `foreplay-sim` first; wire rendering/water/modes/AI around
  the same ECS world. See
  [schema-first-porting.md](../hyper-gamedev-suite/schema-first-porting.md).
  Study ultra-lean WebGPU/Three.js shaders for exact, self-contained math
  in WGSL/GLSL with minimal asset weight and better frame times; Track F/X
  may replace a Hyper system with a better design, recorded as a deliberate
  divergence.
- **Reuse before rewriting.** Several techniques in this roadmap already
  exist in Foreplay; upgrade/integrate them instead of duplicating:
  - `foreplay-render::water` — multi-cascade JONSWAP/Gerstner ocean,
    `WaterImpactField`, FluidFlux-class `ShallowWaterGrid`, `BuoyancySolver`,
    `RiverSplineEmitter`, `MultiDomainFluxBorder`, `UnderwaterMeniscusAndCaustics`,
    `UNIVERSAL_WATER_WGSL`.
  - `foreplay-render::weather_surface` (surface wetness/snow/deformation) and
    `foreplay-core::surface_water` (static drainage bake).
  - `foreplay-core::pcg_biome_assemblies::{PcgWaterRiverSampler, ProceduralRiverGenerator}`
    (river sampling, waterfall/rapids, terrain carving).
  - `foreplay-fps::{PerspectiveMode, PerspectiveRig}`, `foreplay-core::camera_rig`,
    `foreplay-physics::aerial_armor::AerialFlightController` (heroic flight).
  - `foreplay-core::{wfc_world, facade_grammar, pcg, pcg_biome_assemblies, city_*}`.
  - `foreplay-ai` (blackboard, perception, memory, utility, HTN/GOAP, crowd,
    flock, companions, encounters).
- **License hygiene.** Validate every external reference's license before
  importing code; prefer reimplementing the math in WGSL/Rust with
  attribution. Keep GPL-only dependencies out of the MPL runtime crates per
  [AGENTS.md](../../../AGENTS.md). No third-party project binary assets.
- **Gates travel with the work.** Every phase below needs deterministic tests,
  recorded measurements and a visual/perf receipt; do not accept a rewrite
  that loses existing behavior silently.
- **Efficiency is a feature.** Frame time, VRAM/RAM, content bytes,
  startup/streaming latency and authoring cost are first-class gates alongside
  visual realism. GPU-compute-first and procedural choices must win those
  measurements, not just reduce source lines.

## Research references (supplied direction, 2026-12-15)

These are inspiration references, not dependencies; verify availability,
license and the claimed numbers before using anything from them.

| Reference | Technique to adapt |
| :--- | :--- |
| [noniv/web-ocean](https://github.com/noniv/web-ocean) (claimed 61 KB) | Radix-2/Stockham IFFT cascades in workgroup memory, 17-level CDLOD quadtree, Jacobian foam |
| [owenyuwono/poseidon](https://github.com/owenyuwono/poseidon) | Ocean reference alongside FluidFlux-derived local water |
| [SkyeShark/Eanpa-Sky](https://github.com/SkyeShark/Eanpa-Sky) | Hillaire atmosphere LUTs, Perlin-Worley raymarched clouds with panorama caching |
| [teddybuild/three-js-ocean-dweller](https://github.com/teddybuild/three-js-ocean-dweller) | Volumetric sky/weather and ocean scene composition reference |
| [weigert/SimpleHydrology](https://github.com/weigert/SimpleHydrology) | Stream-power river networks carved before terrain detail |
| [dandrino/terrain-erosion-3-ways](https://github.com/dandrino/terrain-erosion-3-ways) | Terrain erosion references |
| [CK42BB/procedural-weather-threejs](https://github.com/CK42BB/procedural-weather-threejs) | 100K rain/snow/dust particles in under 5 draw calls, zero CPU per-frame loops via vertex-shader `mod()` wrapping |

## Roadmap phases

Per current direction, these begin after the Hyper port baseline is complete.
Each phase must leave the Hyper track and prior phases green.

### Phase 1 — Freeze Hyper Core & Strip Bloat (Track X/F only)

- Finish writing the [HYPER_SPEC.md](../hyper-gamedev-suite/HYPER_SPEC.md)
  sheets for the systems being extracted (inputs, transitions, edge cases,
  schemas) before writing their Rust.
- Finish extracting Hyper's decoupled ECS primitives (inventory, crafting,
  building snap sockets, stat modifiers) into pure Rust traits in the headless
  `foreplay-sim` crate (initial gate: 10,000 simulated ticks/second).
- Explicitly drop Hyper's water, weather and demo controllers from Track X/F;
  they remain in Track H for parity.
- Lock the clean ECS data-oriented core and trait boundaries before parallel
  phases start.

### Phase 2 — Fernbank World & Hydrology Stack

- Replace Hyper's water in Fernbank with the FluxFluid-derived solver for
  local fluid interactions.
- Pair it with a wgpu **6-cascade IFFT ocean + CDLOD grid** for open water;
  upgrade the existing 3-cascade Gerstner `foreplay-render::water` rather than
  duplicating it, keeping CPU/GPU parity and buoyancy sampling.
- Add the river generator: a spline/drainage-basin network (stream-power
  erosion, `SimpleHydrology`-inspired) that carves terrain heightmaps and
  outputs flow-velocity maps for shader UV scrolling and buoyancy; build on
  `ProceduralRiverGenerator` and `PcgWaterRiverSampler`.
- Expose one fluid surface query across ocean, river and local FluxFluid (see
  Architectural upgrades).

### Phase 3 — GPU-Driven Atmosphere & Weather

- Build a unified `AtmosphereState` resource driving:
  - Hillaire sky LUTs,
  - Perlin-Worley volumetric clouds with reprojected panorama caching (target
    120+ FPS),
  - stateless vertex-shader rain/snow/dust particles (`mod()` wrapping, no
    CPU per-frame loop),
  - screen-space/PBR surface wetness and puddles.
- Extend/replace `foreplay-render::weather_surface`; weather is currently the
  least realistic visual part of the Fernbank look. One interpolated weather
  state should drive sky color, cloud coverage, wind, precipitation density,
  and material roughness/porosity shifts.

### Phase 4 — Unified Controller Modes (Hyper 3P, Voyager FPS, Heroic Flight)

- One `PlayerEntity` state machine; camera rig, input bindings, and IK
  solvers hot-swap cleanly between:
  - third-person Hyper survival,
  - first-person Voyager FPS (true body awareness + weapon sway),
  - Heroic Flight (aerodynamic lift/drag + cloud-layer traversal).
- Reuse `foreplay-fps::{PerspectiveMode, PerspectiveRig}`,
  `foreplay-physics::aerial_armor::AerialFlightController` and
  `foreplay-core::camera_rig`; new work is mode orchestration, input/camera/IK
  hot-swap and mode-agnostic gameplay actions.
- Defer the sports/swimming/combat motion sets until the base state graph is
  locked (see deferred phase).

### Phase 5 — Futuristic PCG & GPU Instancing

- **Procedural World & Interiors pillar.** Make the environment
  procedural-first with an authored vocabulary, not random content:
  - one deterministic seed tree (`world → district → block → lot → building →
    floor → room → prop`), addressable by seed path and rule-set version;
  - macro→micro dependency order: terrain/climate/biome → rivers/erosion →
    roads/rail/utilities → lots → building envelopes → interiors → props;
  - continuous global influence fields (height/slope/water, land-use density,
    road access, climate, sound/visibility zones) for placement and biome
    blending, with WFC/grammar/space syntax for local assembly;
  - socket-based modular kits on a shared grid (door/window/roof/pipe/vault
    sockets, shared UV/trim/material conventions, tags); hero assets and
    landmark seeds stay authored;
  - gameplay data derived from the same grammar: collision, NavMesh/links,
    doors/portals, lighting probes, occlusion/audio material tags, cover and
    parkour points;
  - deterministic, validated generation (reachability/no overlaps/no
    softlocks, cross-platform integer output) with async generation, cell
    streaming, stable-variant cooking and GPU culling/instancing/VisBuffer/HLOD;
  - sparse diff-log persistence for player changes with versioned seeds/rules
    for saves and multiplayer;
  - quality control (palettes/style constraints, rejection sampling/quality
    scoring, landmark seeds) and content-bytes accounting against baked
    equivalents.
- Deterministic seed-based PCG for as much environment as possible: buildings,
  trees, plants, props and interiors.
- Wave-function-collapse/grammar building shells, L-system/space-colonization
  trees with wind vertex displacement, and GPU compute culling
  (`multi_draw_indirect`) for dense foliage.
- Extend `wfc_world`, `facade_grammar`, `pcg_biome_assemblies` and the city
  modules; prioritize procedural techniques that are cheaper, faster and
  better than static content. The [Showcase District plan](../showcase-district/README.md#procedural-world--interiors-pillar)
  is the first stress test of the pillar.

### Phase 6 — Athena AI Overhaul

- Port Athena AI's underlying perception, memory and utility/GOAP planner
  schemas into parallel ECS systems (see
  [the Athena audit](../athena-and-plugins/01_feature_audit.md)).
- Upgrade with spatial influence maps, dynamic weather/visibility occlusion,
  and async batch evaluation; use `foreplay-ai`'s existing perception,
  blackboard, utility, GOAP/HTN, crowd and encounter modules as the base.
- Make AI react to the Phase 3 atmosphere (weather, visibility, time of day).
- The broader living-world work — temporal simulation/time skips,
  routines/affordances, lifespans/demography, biome ecology, memetics and
  evidence — is the [Living World & NPC AI plan](../living-world/README.md)
  (PLAN §14). It is post-baseline; isolated headless prototypes are allowed
  earlier if they do not touch Track H/F gates.

### Deferred — Motion library merge

- There are many sourced motions for sports, swimming and combat. After the
  first Fernbank phase is built, merge the useful sets into the animation
  layer and retarget/blend them across the unified controller modes.

### Deferred — Skate3 integration (skate locomotion and animation)

- Integrate a skate3-class skating mode into the unified sandbox after the
  Hyper/Voyager base graph is stable (or in parallel where isolated), turning
  the existing skate physics/spec base into first-class locomotion, animation,
  tricks and feel. Build on `foreplay-physics::skate`/`SkateHybridMode`,
  `templates/skate-sandbox`, `foreplay-core::{locomotion_crafter, ik_motion,
  controlrig_deformer}`, `foreplay-fps` controller modes, `foreplay-net`
  replay/rollback and the existing 1,000-frame Skate oracle gauntlet.
- **Licence/study path (2026-12-15):** the SK8-ENGINE devs have confirmed
  through the user that we may use/study the Skate3 Rust rewrite
  (`SK8-ENGINE/skate-3-rust-engine`, GPL-3.0-only; see
  [the Rust ports audit](../rust-ports-and-decomps/01_feature_audit.md)). The
  remaining constraint is **no EA/Skate trademarks, assets or other
  copyrighted game content** — do not use them anywhere. Keep the written
  confirmation with our licence/attribution notes when available. We may use
  GPL code in Fernbank's GPL-3.0-only layer; direct reuse in MPL-2.0 engine
  crates is permitted by that confirmation with copyright/licence notices and
  attribution. The Fernbank app/file boundary is still the open question in the
  [Fernbank plan](../fernbank/README.md#open-questions-to-settle-beforewhile-implementing).
  `skate3clone` (unlicensed) stays spec-only.
- **Engineering intent — the code is a lesson, not the destination.** The goal
  is to understand how Skate3's skating worked and design an **entirely new,
  better, lighter and leaner** general-purpose skate system in MPL-2.0 for
  Foreplay (extending `foreplay-physics::skate`/`SkateHybridMode` and
  `templates/skate-sandbox`). Do not aim to vendor the rewrite; reuse it only
  where it genuinely helps, and otherwise derive our own math/architecture.
- **Study targets:** 120 Hz fixed-step/input cadence, board/body/feet
  decoupling, grip/slip/lean/turn response, flick-it and trick timing,
  grind/manual/revert/acid-drop/spine-transfer/wallride, ramps/transitions/air,
  landing/impact/bail/ragdoll, animation/IK foot planting, collision shapes,
  speed/tuning data and replay/netcode. Extract the behavioural rules, then
  look for simpler, better, data-oriented ECS/GPU-friendly implementations.
- Gates: 120 Hz deterministic replay/rollback, Skate oracle gauntlet,
  animation/locomotion quality receipts, and no regressions in Track H/F or
  the converged modes.

### Deferred — Vendor-neutral late-stage frame warp / reprojection (research)

- Inspired by the study-only `chasmlol/reflex2-warp-lab`
  ([study register](../rust-ports-and-decomps/04_external_rust_game_rewrites.md)):
  NVIDIA Reflex 2 Frame Warp is a D3D12/Windows/NVIDIA runtime with an
  unresolved licence — no NVIDIA binaries or dependency. The research goal is
  an original, vendor-agnostic `wgpu` late-stage depth-aware reprojection +
  disocclusion inpainting pass before present, working on Metal/Vulkan/WebGPU
  across NVIDIA, AMD and Apple Silicon.
- Not a commitment. Measure against baseline: input-to-photon latency at low
  render rates, visual artifacts (disocclusion, ghosting, HUD/text, particles,
  temporal GI), UI/VR constraints, determinism/replay, and interaction with
  upscaling/frame generation. Legal/patent review before any implementation;
  per-platform opt-out and fallback to the unwarped frame. Gemini's reported
  latency numbers are claims to verify, not gates already met.

### Deferred — Battlefront 2 integration (classic large-battle feel)

- Later, after Voyager provides most of what we need: study
  [`sprucey149/openbf`](https://github.com/sprucey149/openbf) (MIT, Rust/wgpu;
  combines Battlefront 2004/2005 from the user's own copies) and adapt its
  **classic feelings** — Instant Action, Galactic Conquest, class roles,
  infantry/vehicles (tanks/speeders/walkers/flyers), space assault,
  splitscreen/LAN — in an original Foreplay/stylised-cartoonish adaptation.
  Homage to feel, not an IP copy: no Star Wars/Battlefront names, assets, logos
  or likenesses; MIT code reuse is allowed with notices/attribution.
- Take specific patterns: F9-style deterministic playtest snapshots for
  `foreplay-harness`; optional extension/mod pipeline (`extensions.ron` etc.
  are Gemini-reported — verify in the repo); multi-vehicle/space loop for
  Convergence Phase 4; offline asset bake/cross-source dedup for
  `foreplay-export`/`FpckArchive`. Do not replace Voyager or vendor openbf's
  engine wholesale.
- Map onto existing `foreplay-abilities`, `foreplay-ai`, `foreplay-physics`
  vehicles/mover, `foreplay-fps`, `foreplay-net`, `foreplay-audio` and the
  Convergence modes.
- Order: after Voyager is largely done; it is not a prerequisite for the
  Hyper or Voyager ports, and leaves Track H/F untouched.

## Backlog — deferred (post-baseline)

Recorded from the [showcase gap roadmap](file:///Users/xmacbookm5/Projects/rustgames/showcase_gap_roadmap.md)
(2026-12-15). These are **not committed phases** and do not reorder the
current Hyper → Voyager → unified sandbox sequence. Track H stays
source-faithful; Fernbank keeps its own identity and asset plan.

### Showcase district map (new template)

- Turn the roadmap's 4-block twilight district (neon diner, motel, multi-lane
  intersection, rain-slicked alleys) and its four scenarios (Rush Hour in the
  Rain, The Diner Altercation, The Alleyway Foot Chase, Seamless Co-op
  Takeover) into a **new map/template**, not Fernbank. The ready-to-work
  [Showcase District plan](../showcase-district/README.md) carries the reuse
  map, PCG pillar, parallel fan-out lanes (S1–S9) and gates.
- Use it as the combined Hyper 3P + Voyager FPS proving ground once both ports
  exist, and as the showcase for the moonshot systems below.
- Build on existing slices/modules where possible: the `dystopia-noir` and
  `lantern-crossing` showcase fixtures, `foreplay-core::navigation`, the traffic
  modules, `wfc_world`/`facade_grammar`, and the 320-gap roadmap entries.

### Living World & NPC AI (post-baseline)

- A separate [Living World & NPC AI plan](../living-world/README.md) (PLAN §14)
  covers the four-tier temporal simulation, hydration boundary, NPC
  routines/utility AI, smart objects, lifespans/demography, biome/trophic
  ecology, chronotypes/seasonal animals, memetic culture/gossip, physical
  evidence and optional dialogue-only LLM use.
- It starts as a post-baseline pillar; isolated headless prototypes
  (`foreplay-sim` clock/benchmark, IR schemas) may start earlier if they leave
  Track H/F gates untouched.

### Showcase F/X and moonshot pillars (deferred)

- **Continuum/VFX:** unified GPU XPBD/MPM extension plus a live particle/DSP DAG
  editor — a leaner, superior Niagara alternative; extend
  `XpbdClothMesh`, `ChaosFleshTetMesh`, `NiagaraGasGrid3D` and the existing
  particle path rather than adding a parallel crate.
- **Geometry:** SDF micro-geometry/micro-destruction with hybrid meshlet/SDF
  rendering — a leaner, superior Nanite alternative; extend SDF caves/CSG,
  meshlet/VisBuffer/3DGS and the gen-2 moonshot line.
- **Lighting:** Radiance Cascades are already implemented; treat upstream
  Solari/raytracing as an optional hybrid specular/contact augment, not a
  replacement. Target a leaner Lumen alternative.
- **Acoustics:** physical-modal synthesis coupled to collision impulse/contact —
  a leaner MetaSounds alternative; extend `foreplay-audio::physical_metasound`.
- **RAGE-surpassing pillars:** physics-first locomotion with motion-matching
  active ragdoll and SDF contact IK; 3-tier GPU macro-to-micro traffic;
  deterministic WFC interiors with sparse diff log; episodic NPC memory and
  spatial gossip; spatial shard authority handoff; multi-instance PIE;
  WYSIWYG UI designer; visual node-graph editor. Map each to existing modules
  and the 320-gap roadmap.
- **Dependency note:** the showcase roadmap names `avian`, `landmass`,
  `bevy_hanabi`, `bevy_seedling`/`firewheel`, `bevy_replicon`/`lightyear`,
  `bevy_ui`/`lunex`, and Bevy Meshlets/Solari. Our workspace intentionally uses
  only `bevy_ecs`/`bevy_reflect`/`bevy_math` plus custom wgpu/rapier/audio/net/egui
  stacks. Borrow the ideas into existing modules; adopt a dependency or new
  crate only after a measured spike and the
  [AGENTS.md](../../../AGENTS.md) licensing/schema-first/gate rules allow it.
  The complete reward/verdict register (including deferred options and the
  Bevy Meshlets/Solari assessment) is in the
  [technology evaluation](../showcase-district/technology-evaluation.md).
  Two options are now adopted for integration after version checks:
  `egui_snarl 0.12.0` (0.13 requires egui 0.37; our workspace pins 0.36) and
  `firewheel 0.15.0` graph core (not `bevy_seedling`), wrapping our
  physical-modal voices as nodes.

### External Rust game rewrites (study leads)

- The [external Rust game rewrites register](../rust-ports-and-decomps/04_external_rust_game_rewrites.md)
  records five study leads: `nv-rs` (GPL-3.0-only, Fallout: New Vegas RPG/legacy
  compatibility lessons), `faith-runner` (MIT, Mirror's Edge-style first-person
  parkour/body movement, best direct-reuse candidate),
  `iw4L` (Apache-2.0, upstream `vladtrc/iw4L` + fork, CoD/MW2-era FPS
  mission/weapon/netcode/asset-translation lessons),
  `openbf` (MIT, Battlefront 2004/2005 classic-feel and playtest/extension/
  asset-bake patterns) and `reflex2-warp-lab` (other/NOASSERTION, NVIDIA
  Reflex 2 Frame Warp latency study, vendor-specific D3D12/Windows — notes
  only, feeding the vendor-neutral late-warp research item above).
- Study classic feelings and techniques; build our own equivalents. No game
  assets or trademarks; GPL code only in Fernbank's GPL layer or with
  permission; no vendor/Windows-only dependency in the cross-platform engine.

## Architectural upgrades ("better ways")

1. **Unified fluid query interface.** Instead of separate ocean, river and
   FluxFluid physics hooks, expose one trait:

   ```text
   SampleFluidSurface(vec3) -> { height, normal, flow_velocity, foam_density }
   ```

   Boats, swimming states and buoyancy work identically across ocean waves,
   procedural rivers and FluxFluid pools.
2. **Stateless weather & wetness.** One interpolated weather state machine
   drives sky color, cloud coverage, wind vectors, precipitation density and
   PBR roughness/porosity shifts, with zero CPU particle updates.
3. **Mode-agnostic gameplay actions.** Decouple intent (`Action::PrimaryFire`,
   `Action::Interact`, `Action::Dash`) from perspective (`CameraMode::Hyper3P`,
   `CameraMode::VoyagerFPS`, `CameraMode::HeroicFlight`) so inventory,
   building and combat systems never care which mode the player is in.

## Proposed module boundaries (not committed yet)

| Area | Candidate home |
| :--- | :--- |
| Headless Hyper simulation (ECS state, events, schemas) | new `foreplay-sim` (MPL-2.0, `bevy_ecs`, zero rendering) |
| Extracted spec sheets | `docs/ports/hyper-gamedev-suite/HYPER_SPEC.md` |
| IFFT ocean, CDLOD, unified fluid query | `foreplay-render::water` (+ CPU sampling shared with `foreplay-physics` buoyancy) |
| Atmosphere, clouds, precipitation, wetness | new `foreplay-render::atmosphere`; extend `weather_surface` |
| River hydrology / terrain carving | `foreplay-core::pcg_biome_assemblies` / a new hydrology module |
| Player mode state machine / actions | `foreplay-core` or `foreplay-fps` (mode-agnostic actions exposed to `foreplay-player`) |
| Heroic flight | `foreplay-physics::aerial_armor::AerialFlightController` + camera rig |
| PCG buildings/trees/foliage | `foreplay-core` PCG modules + `foreplay-render` GPU culling/instancing |
| Athena AI | `foreplay-ai` |
| Integration / Fernbank | `foreplay-player` |
| Gates | `foreplay-verifier` |

Align owners with [AGENTS.md](../../../AGENTS.md); lock shared trait
boundaries before parallel phases run.

## Verification

- Every phase records deterministic tests, performance numbers and
  visual/perceptual comparisons where relevant.
- Track H checks (workspace tests, mounted walks, source-reader galleries,
  oracle comparisons) stay separate and must not regress.
- Fernbank asset items stay in the [Fernbank asset register](../fernbank/assets.md);
  Convergence system work is tracked by the phase checkboxes in PLAN.md §13.
- Add new items to PLAN.md when a phase is split or reordered.
