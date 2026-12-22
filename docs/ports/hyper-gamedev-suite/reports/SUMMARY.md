# Schema-first Hyper research — synthesis brief

**Date:** 2026-12-15. **Inputs:** 14 domain reports (all 93 parity rows) plus
one review of the already-ported code; ~2,600 lines of research. Every
moonshot below is speculative and unmeasured; none is an existing feature or
an achieved claim.

## Headline

The port is an **evidence-rich behavioral harness with a strong deterministic
spine**, not yet a schema-first ECS simulation:

- All **93 parity rows are `partial`**; **0 equivalent**; **0 Windows oracle
packs** captured; `HYPER_SPEC.md` empty; **no `foreplay-sim` crate** yet.
- The reviewer scores the current code: data-oriented ECS **0/4**, dirty-flag
change detection **0/4**, spec-first coverage **0/4**, schema separation
**1/4**, typed events **1/4**, typed ids/tags **1/4**, composition **1/4**,
duplication/coupling **1/4**; determinism/testability **3/4** and schema
validation **2/4** are the strengths to keep.
- Concrete shape: `PlayState` (61 fields) and `Campaign` (65 fields) as god
objects; 45 `impl PlayState` blocks; no `bevy_ecs` in the Hyper runtime path;
`IrScene` string-keyed property bags and `BP_*` class-string dispatch; 130
JSON parse sites with 16 schema checks; gameplay and wgpu rendering live in
the same player crate. Adding one state field requires coordinated edits in
the live state, replay, snapshot and digest (the `OnRep`/reflection-mirror
problem in Rust form).
- Keep: SHA-verified source extraction and privacy discipline, strict bounded
parsing, 120 Hz `Command` replay, 873-checkpoint walks, atomic
clone/restore transactions, and reuse of generic `foreplay-rpg`/
`foreplay-core` primitives.

## Cross-cutting findings

1. **Several "verified" rows are not actually verified.** The reports found
   mismatched evidence: D3 rows 13/14/16 cite Wayfarer paint, guard practice
   and field-tool attachment tests instead of combat/defense/weapon
   attachments; D5 rows 30/32 cite a dialogue test and recipe guidance
   instead of the authored narrative/guide systems; D13 rows 89/91 cite a
   quest test / a renamed test; D14 row 93 cites an unrelated workbench test;
   D1 HyperFPS has no Rust rig port. Fix the evidence mapping before treating
   the scorecard as a migration baseline.
2. **Hyper has schemas without authored data in many places.** Empty/low-data
   branches: class/ability catalogs (0 class rows, empty ability tables),
   companion and routine tables (0 rows), farm/fish/tree content (0 rows /
   absent tables), perks (empty), guild (abstract declarations only), weather
   transitions not populated, region only two textures, power one enum,
   mesh-swap receiver abstract. Several current Foreplay demos in these areas
   (Wayfarer farming/fishing/escort, class/ability demos) are original work,
   not source parity. These are specification/authoring decisions, not simple
   ports.
3. **Timing/rate contracts conflict and must be settled first.** Source
   configs/Blueprints use 60 Hz in places, extraction notes 100 Hz
   float-authored data, while the port/replays run at 120 Hz; several
   sub-systems convert 100→120 Hz ad hoc. Other extraction discrepancies:
   10 vs 8 non-persistent attributes, 10 vs 14 weather states, 37 vs 50
   attachment tags, 281 vs 290 widget assets, 117 vs 116 resident records,
   source 8 Hz perception vs the port's 14-tick (~8.6 Hz) cadence.
4. **Capabilities are duplicated across crates instead of reused.** Four
   persistence layers (Hyper private JSON v3, `foreplay-core::checkpoint`,
   `foreplay-platform::save_slot`, `foreplay-rpg::SaveLedger`); multiple
   movement sources (`expedition`/`mover2`/`traversal`/`parkour_climb` vs
   `foreplay-fps::TacticalLocomotion`); the Hyper survival model duplicates
   `foreplay-abilities`; `foreplay-ai` (17.7k lines, 70 tests) is unused by
   Hyper; `InteractionArbitrator`, `LockpickMinigame`, `mesh_actor_swap`,
   `cubic_lanes`, water/river/flight modules already exist. Consolidate on
   existing primitives and keep one live source of truth.
5. **The Windows oracle is still the only source for some runtime truth**:
   shared-quest reward ownership/reconnect, timer cadence, threat/alertness
   rules, Save plugin semantics, restocking/decay ordering and others.

## Domain quick hits

| Domain | Most important discovery |
| :--- | :--- |
| D1 Locomotion | 60/120 Hz contract issue; HyperFPS has a rich typed motion schema but no Rust rig port; mount is abstract (Wayfarer steed is original); two live movement stacks. |
| D2 Abilities | Ability/class source is empty; attribute data is real but narrower than the audit (8 attrs); leveling has 29 tracks/98 intervals/4 XP pickups; general ActorHealth missing; `foreplay-abilities` not wired into Hyper. |
| D3 Combat | False-positive verification; defense only two example targets; 87 equipment rows/15 slots/10 ammo; empty perks; attachment counts conflict; cookers deliberately exclude weapon/ammo/damage/reload data. |
| D4 Inventory | 243 items, 116 recipes, 15 vendor lists/482 prices, 8 loot lists; all 6 rarity tiers are `None`; Sprinkler missing; weight 250, slot caps, fuel times and vendor rounding verified; no asset-handle type. |
| D5 Quests/Narrative | 8 quests/22 stages/30 objectives; 18 dialogues/759 pages/43 choices; orchestrator/visual-novel/databank are abstract or one example; shared journal is a 4,096-byte JSON image; two string `GameplayTag` types. |
| D6 AI | Real coverage is local resident steering + demo pads only; perception lacks threat/alertness/last-known tiers; affiliation is own-group demo only; companion/routine tables empty; `foreplay-ai` unused; no EQS marker data. |
| D7 Interaction | Farm/fish/tree source content absent; building has 46 fields/32 rows but only 13 fields extracted; no placed lock actor; lockpick is one sealed-chest prompt; existing interaction/lockpick primitives unused. |
| D8 World | Calendar/ephemeris in source vs simplified orbit; 14 weather profiles but transitions missing; no minimap/compass/fog-of-war; region is two textures; only two village variants streamed. |
| D9 UI/Audio | 233 widget trees/2,036 nodes of 281 assets (audit says 290); no UMG runtime; prompts non-stacking; 15 options vs 68 `GameSettings` tags; 7 surfaces × 3 events (not 13×14); one BGM loop; loading has 5 examples vs 6 C++ modes. |
| D10 Save | Full transactional HGS2 plugin in source vs Hyper's private JSON v3; four persistence layers duplicated; respawn covers only arena pads; respawn-actor only 3 pickups; no save extractor yet. |
| D11 Multiplayer | Provider is an abstract Win64 layer; Rust implements only local sessions/browser (14 families typed unavailable); guild abstract only; source has 11 game modes ×112 settings (not 6); replication is presentation-event fan-out, not state replication. |
| D12 Events/Core | 2,207 tag names, 17 redirects (15 resolve), 2,542 resolved with implicit parents, 84 `Event Triggers.*` tags; no general event bus (fixture-specific relay + quest router); 11 mode defaults ×112 settings; version 5.0 vs online 1.0.0.0; 10,445 GUIDs. |
| D13 Performance | Strong substrate exists (object pool, residency planner, precache, GPU district receipt: 768→72 draws, 0 differing pixels, 6.99 ms/0.06 ms wait vs 418–495 ms serial); gaps are full instance policies/migration, PSO pipeline/AOT, streaming-budget scheduler, async loader. |
| D14 AI tooling | The plugin does NOT implement MCP tools: it starts Epic's MCP server, writes 5 client configs and serializes selection (16 items/8 pins/16k preview); a 2,947-line migration unit is unwired; Foreplay harness has 6 read-only tools; no live editor selection. |

## What every domain converges on

- **Specify, then build:** typed schemas in `foreplay-ir`/`templates/hyper-schema`
  → immutable handles; fine-grained ECS components in a render-free
  `foreplay-sim` (`bevy_ecs` 0.20.1); typed once-per-tick events; composition;
  interned ids/bitflags; dirty flags; deterministic commands. Skip Unreal OOP,
  `Tick` polling, Event Dispatchers, string tags and `OnRep` mirrors.
- **First sheets:** Inventory, Crafting, Building snap sockets, Stat modifiers,
  Survival vitals, plus interaction/container hydration and save/replay.
- **Headless equivalence harness before migration:** reproduce the current
  checkpoint digests without wgpu, measure ticks/s/startup/load/memory, target
  10,000 simulated ticks/s for the sim core.
- **Migration order:** Inventory → Crafting/Economy → Survival →
  Interaction/Quests → Campaign/host boundary; one system at a time, preserve
  Track H gates, delete the old path after equivalence.
- **Moonshots worth keeping on the radar (all speculative):** compiled
  zero-parse schema content (bit-packed/static tables); analytical/event-time
  timers and timer wheels; GPU/SoA/SIMD batched queries, perception, physics
  and crowds; learned/compressed motion operators replacing huge pose DBs;
  procedural content and chunked streaming; delta/rollback ledgers instead of
  state mirrors; schema-compiled authoring/proof-carrying validation.

## Report index

See [README.md](README.md) for the 15 report links. The independent reviewer
report is [ported-review.md](ported-review.md); its bottom line is the bridge
from this research to the next implementation wave.
