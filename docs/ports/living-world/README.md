# Living World & NPC AI — temporal simulation, ecology and memetic culture

**Status (2026-12-15):** Planning only; no implementation started. This is a
post-baseline pillar alongside/after [Convergence](../convergence/README.md).
Isolated headless prototypes may start earlier if they do not touch Track H/F
gates. Track H stays source-faithful and Fernbank keeps its own asset/brand
plan.

This plan synthesises the useful parts of the Gemini and Grok proposals and
maps them onto Foreplay's crates. Their competitor/patent specifics are study
leads, not verified facts.

## Why

NPCs, animals, settlements and biomes should feel alive at every time scale:
the street in front of the player at 60 Hz, a day/night routine, a four-month
season, a ten-year district, and a century of generations. The player should
be able to jump four months, ten years or a hundred years and return to a
world whose buildings, forests, populations, relationships and culture have
plausibly evolved — without two conflicting simulation truths.

This is also a content-size win: cohorts, seeds, rules, scalar fields and
sparse diff logs can carry centuries of history with far fewer baked assets.

## Architecture — four simulation tiers, one truth

| Tier | Scope | What runs | Where |
| :--- | :--- | :--- | :--- |
| **0 — Macro & analytical** | Whole world, millions of people worth of history | Discrete-event simulation (DES), demographic cohorts, economy flows, biome scalar fields, ecological succession, culture diffusion. No individual entities or render data | `foreplay-sim` (new, headless) |
| **1 — Meso graph** | Regions around the player | Coarse town/road/biome-zone graph; abstract travel, trade, migration, faction clashes; populations move between nodes | `foreplay-sim` + `foreplay-core` |
| **2 — Micro cognitive** | ~100–500 m around the player | Hydrated ECS agents: utility AI, needs, circadian/seasonal clocks, social goals, smart-object affordances, memories, memes | `foreplay-ai` + `foreplay-core` |
| **3 — Kinesthetic** | ~100 m and close interaction | Fine navigation, steering, locomotion, animation blending, physics/ragdoll, blackboard-driven motion blocks | `foreplay-core`, `foreplay-physics`, `foreplay-render` |

Rules:

- **Spatial tiers reuse `foreplay-core::world_director` and
  `SignificanceBudgetScheduler`.** Temporal cadences are an orthogonal
  dimension; do not build a second spatial LOD system.
- **Mixed cadence, not three global gears.** Physics/steering run at 60 Hz in
  the player bubble; schedules/crimes/relations at minutes/days; ecology at
  days/seasons; demographics/economy/buildings at months/years. Each subsystem
  declares its cadence and promotion/demotion contract.
- **Single source of truth.** Authoring schemas live in `foreplay-ir` (edited
  only through `EditorCommand`); authoritative state lives in the headless
  `foreplay-sim` world. The 3D world is a hydrated viewport into it. Do not
  create a parallel ECS/database or a second schema.
- **Hydration boundary.** Stable IDs and an explicit contract for promoting a
  Tier-0/1 record to a full ECS agent and demoting the mutated agent (items,
  injuries, memories, renovations) back to the database. No two truths, no
  silent resets.
- **Cohorts + tracked actors, not millions of full individuals.** Packs,
  cohorts, distributions and seeds carry the macro population. Keep a bounded
  set of persistent/tracked NPCs, dynasties and event actors with full records.
- **Determinism.** Long-horizon/authoritative state uses fixed-point/integer
  arithmetic where cross-platform parity matters; deterministic RNG streams
  keyed by `(world_seed, subsystem, entity_id, tick, event_id)`; versioned
  seeds and rule sets. No LLM in authoritative state.
- **No two-track contamination.** Living-world work is Track X/F only unless a
  Hyper spec explicitly requires it; never change Track H source assets or
  parity evidence.

## Identity budget and heredity

Never allocate per-person genetic structs for the whole population. Identity
is tiered and follows the same promotion/demotion contract as simulation LOD;
hard caps are enforced in every gear, not only during time skips.

| Identity tier | Who gets it | Per-person storage | Notes |
| :--- | :--- | :--- | :--- |
| **0 — Cohort distributions** | Unvisited background population | 0 bytes/person (aggregate distributions only) | Age brackets, phenotype/trait frequencies and culture/language weights per district/cohort. Cost is per cohort, not per person. |
| **1 — Seed-only identity** | Tracked/materialized NPCs | 8-byte `u64` seed | Appearance, voice, height and baseline traits derive deterministically from `(world_seed, cohort_id, npc_seed)`. Bound the number of Tier-1 records; this is not an allocation for billions of people. |
| **2 — Bit-packed DNA/genome** | Promoted/notable NPCs (explicit cap) | 32–64 bytes (opt-in) | Dominant/recessive or quantized trait fields for inheritance; versioned bit layout; e.g. 50,000 records ≈ 3.2 MB at 64 B each. Post-birth changes (scars, aging, prosthetics) live in the sparse diff log. |

Arithmetic check: 8 bytes × 8,000,000,000 people is 64 GB, not 8 MB. Tier 1
applies only to a bounded tracked/materialized set (1M tracked records would
be 8 MB); Tier 0 carries the billions as distributions.

`IdentityFidelity` in `foreplay-ir`:

- `SeedOnly` — default for action/shooter/standard open-world projects; no
  per-person genetic structs.
- `PromotedLineages { max_dna_records }` — default for living-world projects;
  Tier 2 only for promoted NPCs (player interaction, named family tree,
  tracked narrative role).
- `FullPopulation` — explicit opt-in for specialised breeding/dynasty
  projects, gated by a measured memory budget.

The setting is part of the immutable simulation ruleset/save header, not a
per-tick toggle; changing it mid-world requires an explicit migration or a
new world. Enforce the caps at runtime.

**Heredity rules:**

- Hashing two parent seeds into a child seed gives deterministic unique
  identity, not family resemblance by itself. Resemblance requires either
  carrying parent lineage references/phenotype data into the child's
  derivation or a compact inherited trait/genome record. A raw `u64` seed per
  person omits parent edges and gene data; budget those explicitly rather
  than claiming zero-cost heredity.
- For Tier 1 families, keep compact parent references/seeds or a small
  inherited phenotype vector in a bounded lineage index; for untracked
  populations, cohort-level trait continuity is enough.
- Tier 2 genome layout is versioned, quantised, deterministic and tested for
  plausible parent→child inheritance. If a project does not need Mendelian
  genetics, a trait-seed model is cheaper; do not over-engineer "DNA".
- Derivation functions (appearance/voice/traits from seed) are versioned;
  changing them changes identities, so version or freeze them per world/save.

**Eviction, demotion and archival:**

- Prune/fold back only dead NPCs with no living descendants and no active
  player/episodic-memory/evidence references; use a deterministic priority
  rule and stable IDs, never wall-clock or "did the player watch" criteria,
  so skip vs continuous simulation agrees.
- Keep compressed historical summaries and event/evidence records for notable
  people and events even when their full identity record is pruned, so old
  crimes/ruins remain investigable; use tombstones to avoid identity
  resurrection conflicts.
- Snapshot/load must restore identity tier/caps deterministically; test
  budgets, eviction determinism, heredity sanity and skip equivalence.

## Data model (`foreplay-ir` schemas)

All of these are authored/inspected through IR/`EditorCommand` and shared by
editor, harness, runtime and future frontends:

- **AgentRecord** — identity tier + seed, optional capped genome,
  parent/lineage references, tracked-vs-cohort flag, traits, needs, health,
  birth year, life events, faction/relations, memory/meme references.
- **Routine/TriggerGraph** — utility considerations/curves, wait/reconsider
  intervals, interruptions, triggers (time, weather, event, affordance), and
  fallback priorities. Authored in the editor with the adopted
  `egui_snarl 0.12.0`.
- **Affordance/SmartObject** — capability tags such as
  `SatisfyHunger(herbivore)`, `Warmth`, `Socialize`, `Work`, `Hide`, with
  conditions and reservation/ownership.
- **MemeToken / MemeRegistry** — `behavior_id`, context tag, observed reward,
  transmission weight, fitness, decay/mutation, bounded per-agent storage.
- **EpisodicMemory / Relationship / Faction / Rumor** — compact events with
  location, time, participants, emotional valence; gossip/reputation links.
- **SpeciesRecord** — chronotype (diurnal/nocturnal/crepuscular/cathemeral),
  seasonal modes (hibernation/migration/mating/winter coat/forage), diet,
  carrying capacity, life stages, herd/predation traits.
- **BiomeField / SeasonState** — continuous scalar fields (temperature,
  moisture, soil fertility, plant biomass, canopy age, water table, snowpack,
  urbanization) + sparse events.
- **Building/InteriorState** — generated seed, age stage, damage/renovation
  rules, sparse diff log (player changes, decay, abandonment, WFC
  renovation/rebuild).
- **MacroEvent / DES schedule** — scheduled population, weather/season,
  economic, building and cultural events.
- **Life stage metadata** — juvenile/adult/elder for agents/animals;
  pristine/weathered/ruined for props/buildings; visual layers, animation
  sets, material/weathering parameters.

## Systems to build

### 1. Headless clock, temporal LOD and time skip

- Deterministic clock/scheduler in `foreplay-sim` with mixed cadences, DES
  event queue, snapshots and sparse diffs; CLI/headless test harness.
- Defined benchmark workload for the 10,000-tick/s target (agent count, grid
  size, events) — the number is a target, not an existing fact.
- Background/batched time skip with explicit budgets; never stall the frame.
  If work cannot finish, aggregate/approximate explicitly — never silently
  drop updates.
- **Skip-vs-continuous equivalence gate:** e.g. 10 years advanced analytically
  matches 10 years stepped daily for aggregate invariants within a defined
  tolerance (exact where required).
- Time-jump UI/scrubber later in `foreplay-editor`; snapshots may use existing
  `simd_multiverse_cow`/`MultiverseCow` ideas for what-if timelines.

### 2. Utility AI, routines and blended behaviour (`foreplay-ai`)

- Extend existing utility AI/HTN/GOAP (`utility`, `htn`, `goap`) with response
  curves and considerations; **event-driven/dirty-flag rescoring** with
  deterministic reconsider intervals, not full rescoring every tick.
- Blend routines and orthogonal channels (locomotion, upper-body/task,
  social/vocal, external urgency) with deterministic reaction/hesitation
  delays; define arbitration/masks so it does not become combinatorial state
  machines or jittery behaviour.
- Smart-object/affordance queries via `statetree_smartobjects` and the IR
  registry; routines adapt when affordances vanish (bush dies, shop burns).
- Circadian/seasonal clocks (`Chronotype`, seasonal modifier curves) on the
  same utility evaluator for humans and animals.
- Decision traces/explainability ("why did this NPC do X?") for editor,
  debugging and verification.

### 3. NPC lifespans, demography and lineages

- Tier 0 cohort/demographic models: age, births, marriages, deaths, career
  and skill shifts, migration; life-event rolls for tracked agents.
- Store archetype/DNA seed, birth year, health, traits and life-event tags;
  hydrate plausible architecture; keep individual records bounded to tracked
  NPCs/dynasties/event actors.
- Age stages drive visual/animation variation (skeletal/morph targets,
  animation sets, posture/gait, clothing/accessories, material layers) — not
  duplicated meshes per decade.
- Old injuries, age, profession, fatigue and memories feed the locomotion and
  decision blackboards (link to `locomotion_crafter`, `PoseSearchDatabase`,
  `euphoria_ragdoll`).
- Physical evidence/clue spawner: crimes, accidents and events leave compact
  persistent evidence so a 20-year-old murder or ruin can be investigated.

### 4. Biomes, ecology and animals

- Coarse biome/trophic grid over the world (suitable-cell/sparse
  representation, SIMD/GPU where it pays): climate, soil, plant biomass,
  prey/predator density, water; fed from and feeding back to terrain, rivers,
  weather and procedural foliage.
- Ecological succession and disturbance (growth, decay, fire, overgrowth,
  urbanization, erosion) driven by continuous scalar fields and events, read
  by procedural foliage and shader/weathering layers.
- Species behaviours: chronotypes, seasonal modes, foraging, herding/flocking
  (`flock`, `flow_lane`, `crowd`), predation, territory, migration corridors,
  reproduction/aging/death.
- Robust models, not toy closed-form Lotka-Volterra: calibrated
  stock-flow/constraint dynamics, hysteresis, seed banks, carrying capacity
  and protected minima; gate against discretization-driven extinction.
- Couple ecology to the human economy (overhunting → predator pressure →
  prices/decisions) and to biome/foliage regeneration.

### 5. Memetics, memory, gossip and culture

- Per-agent bounded `MemeToken` memory: observation/imitation of successful
  behaviour (player, rival, animal), personality-weighted adoption, mutation,
  decay and forgetting; authored action vocabulary remains the base.
- Macro culture diffusion during skips over faction/town/social graphs
  (SIR/SIS-like or replicator dynamics), calibrated and deterministic; slang,
  fashion, recipes, combat tactics, hunting techniques, rumors.
- Episodic memory ring + semantic retrieval and spatial gossip/reputation:
  extend 320-gap `#274` and `#278` on `foreplay-ai`; explainability of why an
  NPC holds a memory/meme.
- Guardrails: cap memory/registry sizes, avoid degenerate all-copy exploits,
  keep memes as bias/selection over authored actions — never executable code.

### 6. Narrative/dialogue decoupling

- All authoritative decisions, state and history are deterministic Rust on
  every platform.
- Optional local/remote LLM/SLM is async and strictly for dialogue/journal
  flavour with deterministic fallback; it must never write game state. An
  "epoch reflection" may only propose logged, versioned utility weights that
  pass validation, never run inside a skip.

### 7. Persistence and networking

- Versioned seeds/rule sets + sparse diff logs; save migration/load tests.
- Late-join reconciliation and macro-state authority/shard handoff using
  `foreplay-net` (`iris_quantized`, `repgraph_netprediction`, `relay`) and
  `foreplay-player` hydration.
- Stable IDs across tiers and jobs so evidence, relationships and lineages
  survive promotion/demotion and shard moves.

### 8. Editor, harness and verification

- Routine/behaviour graph editor on adopted `egui_snarl 0.12.0` (0.13 needs
  egui 0.37; workspace pins 0.36); all edits through `EditorCommand`.
- Time scrubber/epoch timeline (realtime, 4 months, 10 years, 100 years),
  cohort/biome/event inspectors, NPC decision traces.
- `foreplay-verifier` gates in `foreplay-verifier`; MCP tools via
  `foreplay-harness` for headless time skips and queries.

## Module map (reuse before new code)

| Capability | Existing foundation | New work |
| :--- | :--- | :--- |
| Headless simulation | New `foreplay-sim` (planned: MPL-2.0, `bevy_ecs 0.20.1`, zero rendering); reuse primitives from `foreplay-rpg`/`foreplay-abilities`/`foreplay-core` | Clock/DES, mixed cadence, cohorts, snapshots, sparse diff, hydration contract, benchmark |
| Spatial LOD / streaming / snapshots | `foreplay-core::{world_director, scene_residency, sector_loader, simd_multiverse_cow, ue59_world_cameras_mass::SignificanceBudgetScheduler}` | Temporal LOD coordination, promotion/demotion, macro snapshots |
| Procedural world / biomes / buildings | `foreplay-core::{biome_patch, pcg_biome_assemblies, pcg, wfc_world, city_blocks, city_rules, city_rebuild, city_stream}`; `foreplay-render::{weather_surface, water}` | Biome scalar/trophic fields, succession, age/decay, sparse diff logs, renovation rules |
| Agent decision making | `foreplay-ai::{blackboard, perception, eyes, utility, htn, goap, crowd, flock, flow_lane, companion, encounter_director, statetree_smartobjects, multiverse_mcts, nne_learning_agents}` and diurnal `NpcSchedule` | Memes/culture, lifecycles, smart-object registry, decision traces, event-driven considerations |
| Locomotion / animation / physics | `foreplay-core::{locomotion_crafter, ik_motion, controlrig_deformer, motion_warping, sparse_motion, anim_tree}`; `foreplay-physics::{euphoria_ragdoll, character_controller, parkour_climb, traversal}` | Blackboard motion selection driven by life/age/injury/fatigue, orthogonal action channels |
| Schemas / authoring / tools | `foreplay-ir`; `foreplay-editor` (egui; `egui_snarl 0.12.0` adopted); `foreplay-harness` | Living-world schemas, behavior graph editor, time scrubber, inspectors, MCP queries |
| Science/content data | `foreplay-assets` (mannequins, ACL/motion data, retargeter, VFS) | Age/stage metadata, species/biome data, assets cleaning |
| Persistence / net | `foreplay-net::{iris_quantized, repgraph_netprediction, relay}`; `foreplay-player` hydration; `foreplay-export` | Seed/diff save format, late join, shard authority, versioned migration |
| Verification | `foreplay-verifier` | Determinism/skip-equivalence/conservation/perf/softlock suites |

## Gates

- **Determinism:** same seeds/rules produce identical state on supported
  architectures, across saves/loads and all time tiers; fixed-point/integer
  for authoritative long-horizon state.
- **Cross-scale equivalence:** macro skip vs continuous higher-cadence
  simulation matches within defined tolerances; aggregate invariants exact;
  hydration reconstructs consistent micro state.
- **Conservation and stability:** population, biomass, money/items and
  memories stay bounded/conserved; calibrated ecology does not collapse or
  explode from discretization; no NaN/inf; no softlocked eras.
- **Performance:** defined 10k-tick/s headless benchmark; bounded macro-skip
  time budget; no main-thread stalls; scaling limits documented.
- **Identity budget:** no per-person genetic allocation for background
  cohorts; Tier-1/Tier-2 caps enforced in every gear; deterministic,
  skip-independent eviction/archival; lineage/heredity sanity tests; config
  serialized with the ruleset version.
- **Persistence/network:** save version migration, late-join sync, shard
  handoff, stable IDs, no two truths.
- **Explainability:** every NPC decision/meme/event answerable with
  provenance; editor + harness can inspect it.
- **Track/licence/legal:** Track H/F gates untouched; clean-room/patent and
  license review; no third-party code/assets copied; no LLM in authoritative
  state.

## Milestones

- **M0 — Headless foundation (semantic):** `foreplay-sim` deterministic clock
  + IR schemas + `IdentityFidelity` with cohort/seed identity + one biome
  scalar/cohort model + defined benchmark; 10k-tick/s gate on the defined
  workload.
- **M1 — Hydration boundary and identity budget:** promotion/demotion
  contract, three-tier identity budget with hard caps, deterministic
  eviction/demotion/archival, sparse diffs, skip-vs-continuous equivalence
  test, headless CLI.
- **M2 — Micro brain:** utility/routine/smart-object evaluation, blended
  channels, lifecycle/age hooks, wildlife + townsfolk in one chunk.
- **M3 — Macro world:** DES cohorts/economy/biome succession, building aging,
  four-month/ten-year/century skips with conservation gates.
- **M4 — Culture & evidence:** memes/gossip/reputation/diffusion, lineage and
  heredity index for tracked families, physical evidence and old-event
  investigation demo.
- **M5 — Showcase integration:** editor time scrubber and graph editor,
  persistence/networked world, optional dialogue layer, showcase/Fernbank
  consumers after baseline.

## Study leads and corrections

Study (clean-room, no code/asset copying; verify licenses and patents):
RAGE/GTA-era NPC navigation/locomotion/patent outcomes, inZOI's adaptive
life-sim, Dwarf Fortress/RimWorld historical generation, Shadows of Doubt
deterministic citizens/forensics, Rain World food webs, S.T.A.L.K.E.R.
A-Life, the [Fab routine pack](https://www.fab.com/listings/bfaa16e9-e569-4a5b-9b61-deba6f395ea1?lang=en),
and "Saga ex Machina" analytical simulation. Treat competitor/patent claims
and model sizes as unverified leads.

Corrections retained from review:

- Do **not** create a parallel ECS/database; zero rendering imports does not
  mean zero `bevy_ecs`.
- Do **not** store millions of full individual agents; use cohorts + seeds +
  bounded tracked actors.
- Do **not** use naive Lotka-Volterra/SIR as production ecology/culture
  models; use calibrated robust models with hysteresis and guards.
- Do **not** promise "100 years in seconds" for full fidelity; only coarse
  aggregates have that budget.
- Do **not** put an LLM in the core loop or state; optional flavour only.
- Do **not** assume the competitor/patent specifics are true; verify first.

## Open questions

- Exact Tier-0/1/2/3 definitions and cadence values per subsystem.
- Which persistent NPCs/dynasties/event actors are tracked, and how many.
- Which biome/trophic model classes we accept after calibration tests.
- Time-scrubber UX and how playback/rollback of history is presented.
- How living-world data is exposed in Fernbank's GPL project and the new
  Showcase District map without cross-crediting Hyper parity.
