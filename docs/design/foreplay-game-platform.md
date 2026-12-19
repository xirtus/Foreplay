# Foreplay's Rust programming model and default sandbox

Create a game and land in a playable original world with a proven mix of
traversal, driving, water, combat, town life, weather, and rendering. The
project starts with the recipe and editable content that produced the world.
A designer can adjust the result. An agent can trace every exposed mechanic
from the game to its Rust owner, settings, dependencies, and playback check.

## The role of Rust

Verse gives UEFN authors a way to define gameplay rules, devices, and NPC
behaviors. Foreplay should give authors a comparable programming surface
through Rust, typed project data, and tools. Use Cargo and ordinary Rust
types for executable gameplay. Build a small, consistent vocabulary of
entities, capabilities, events, queries, and state migrations over the
existing engine. Add specialized syntax only when recurring authoring
problems show where Rust or declarative data is insufficient.
[Epic's Verse programming documentation](https://dev.epicgames.com/documentation/en-us/fortnite/programming-with-verse-in-unreal-editor-for-fortnite)

The authoring model has four parts.

| Part | What authors write | Example |
| --- | --- | --- |
| Mechanic | ECS state, typed commands and rules, deterministic checks where applicable | Getting soaked reduces traction and changes the sound of footsteps |
| Provider | An implementation of a versioned capability, with declared resource and timing needs | Neptune supplies surface height, current, and wave samples |
| Profile and scene | Foreplay IR content, stable object IDs, typed settings and provider bindings | A harbor binds its water bodies, buoyancy settings and reflection policy |
| Inspector and tools | Schema-driven fields, traces, charts, commands, and receipts | Select an ocean, preview another provider, then run the same harbor crossing |

A simulator consumes gameplay commands at declared tick phases and publishes
typed events. An authored rule can schedule work over time through the
existing systems and resources. It owns its persisted fields and records which
events or resources it consumes. Scene bindings, profiles and editor changes
flow through Foreplay IR and `EditorCommand`. The editor, agents and modders
use the same contracts and diagnostics.

## How to organize a game

```text
my-game/
  Game.fpproject         # current scaffold manifest, read by the existing runner
  plugins/              # catalog cards for game-owned systems
  src/
    main.rs             # entry point, launch flags
    game.rs             # compose project-selected providers and scheduled rules
    systems/            # rules and data owned by this game, one module per concern
      deliveries.rs
      coastal_travel/
        mod.rs          # registration and public commands/events
        settings.rs     # parameter types when the module needs them
        tests.rs        # behavior with real or headless providers
  scenes/               # authored Foreplay IR scenes
  profiles/             # typed locomotion, world generation, and rendering data
  assets/               # game-owned content and source provenance
  play-scripts/         # repeatable input, camera, telemetry and acceptance routes
```

This is the target layout. The existing sandbox runner provides most systems
through shared engine crates. Add game directories when they have content.
Registration belongs in the composition module. A provider can import its
contract and shared primitives. Game rules import the contracts they need.
They may combine water, locomotion, sound and quests in one interaction.
An implementation-specific detail becomes an explicitly versioned option or
extension when a real consumer depends on it.

Use module boundaries inside a crate first. Split an implementation into
its own crate when a second provider, an independent release or a heavy
dependency gives the split a concrete job. Check Cargo dependency edges when
crates form the boundary. Keep the scope of a provider test as small as the
behavior it proves.

### Compose the sandbox from named gameplay systems

| System | Existing code or catalog ID | Responsibility in the shared game |
| --- | --- | --- |
| Oxide | `oxide-mst` | Survival vitals and, on the native Oxide route, authoritative equipment, inventory, crafting, building and persistence. The sandbox currently uses the vitals adapter. |
| Foreplay RPG | `rpg-core`, `rpg-town` | Dialogue, quests, progression and NPC activities. Bind item rewards and equipment access to the selected inventory authority. |
| Voyager Combat | Proposed name for the reusable shooting package. `voyager-weapons` is its existing weapons and ballistics entry, and Voyager FPS is the standalone shooter. | Weapon firing, aim, ballistics, recoil and reload through the shared avatar and equipment interfaces. The game's health owner applies hit events. |
| Skate V2 | `skate` | Board contacts, tricks, grinds, balance and bail. Submit movement mode changes to the shared avatar. |

Develop each with a small proving ground and keep the combined gameplay
rules in the game. A skate-shooter preset can decide when a rider can aim,
why a quest grants a weapon, and how the camera transitions. Its acceptance
route should pick up a board, grind, dismount, switch between first and
third person, fire and reload, then save and reopen. Verify continuity of
avatar ID, equipment, ammo, hit and damage events, and quest state. Use one
authority per field so composing Oxide, Foreplay RPG, and Voyager never
duplicates inventory or health.

## What can swap at which boundary

| Change | Expected workflow | Acceptance |
| --- | --- | --- |
| Data or profile | Preview and apply a typed data edit | Same system version, valid values and assets, replay shows the intended change |
| Leaf solver or behavior | Bind a compatible provider at session start | Fixed input checks, state migration where needed, and same scene IDs |
| Render feature or shader | Rebuild the affected pipelines and choose a supported device path | Frame graph inputs, GPU capture, resource limits, fallback receipt, unchanged authoritative simulation |
| Engine spine | Upgrade a coordinated set of versions, including connected systems | End-to-end timing, physics and animation behavior, save migration, and multiplayer replay checks |

This is where Gemini's nuance matters. The narrow water query is already
swappable in the headless Rust pilot. A full water stack also shares terrain,
simulation timing, wakes, audio, and renderer resources. Animation plus
physics, rollback and network replication, GPU residency, and ECS scheduling
need joint tests and coordinated upgrades. Let the contract expose timing,
ownership, performance budget, and legal fallback. When version 2 is required,
keep a bounded compatibility window, pin old projects to working providers,
and preserve tuning keys a migration cannot yet map. See the
[provider design and water pilot](foreplay-project-capabilities.md).

## What the build maps

The sandbox build now derives and embeds a machine-readable map of the
declared plugin IDs, catalog entry points, source paths, dependencies, and
launch settings. `--system-map` reads it from the compiled game. Custom
systems can contribute project-local `.fplugin` cards. Cargo rebuilds the
map when declarations change. An unknown declared ID or a collision between
game and engine cards blocks the map build.

Extend that map as the shared runtime resolver lands. Give each mechanic
a stable ID and a source owner. Map scene and profile bindings, provider and
contract versions, save and replay schema versions, mod extension points,
inputs, commands, events, and runnable checks. Use exact provider revisions
from build resolution. Add a separate receipt for the effective providers
and fallback on a particular run and attach named behavior test results.
Exports should include the public map and the resolved provider lock,
generated from the same plan as the executable. Keep source navigation
paths relative and omit private authoring details from public packages.

On an upgrade, compare the previous and new maps and report which mechanics
are carried, replaced, retired by choice, or still need migration. CI rejects
a required mechanic with no compatible binding or receipt. A human or agent
can inspect the diff, visit the source, and run the named check before
changing the default for new games.

## Mod support

Give modders three supported levels of access.

1. Add authored content or change a published profile through declared
   Foreplay IR extension points. Validate stable asset references and field
   constraints before activation.
2. Add gameplay rules through a versioned portable API where the target can
   run them. A sandboxed component and typed host imports are candidates.
   Scope each mod's data and commands to the permissions declared by the game.
3. Add advanced native Rust or GPU providers through the linked build path.
   Consume the same contract checks, pin the source dependency and run the
   game-level replay before distributing a new runner.

Use stable mod IDs, dependency ranges and deliberate ordering or conflict
rules. Store the exact active mod set with saves, replays and multiplayer
sessions. Opening an old save should identify the missing or incompatible
mod and offer the corresponding migration or existing pinned version.

## The default sandbox

Start from procedural Fernbank Island and make an original coastal region
with a cohesive art direction. A first playable route should go from a
town street to a drivable road, down to a harbor, onto and through the water,
and back into a populated district. Make that route enjoyable on launch and
use it to test transitions among systems. Target the density, lighting,
motion, and environmental coherence expected of a premium open world.

The shared sandbox preset should eventually pin a seed and a versioned
world recipe, a validated provider set, authored starting areas, input
defaults, budgets, and named graphics profiles. Allow users to save their
preferred combination as a personal preset. Resolve and preview their choices
on the current target. Record the effective plan in the new project. Keep
simulation and progression independent of quality settings.

Generate terrain and drainage first, then roads and access, districts and
parcels, buildings and interiors, vegetation and materials, and finally
traffic and encounter anchors. Give persistent objects stable identities
independent of generation order. Rebuild affected regions when inputs
change. Keep designer overrides and hand-built landmarks as explicit inputs
to the cook. Use deterministic seeds and versioned inputs for reproducible
worlds and deterministic gameplay receipts where required.

## Delivery gates

| Order | Deliverable | Evidence |
| --- | --- | --- |
| Build foundation | Explicit default sandbox roster, generated project/system map, game-owned cards | Scaffold outside the repo, build, inspect the binary's map, edit a declaration and rebuild |
| One real swap | Complete player and Studio startup binding for water, then one locomotion profile | Same checked-in scene and input route with both providers, stable scene IDs, save round trip, and visual agreement with gameplay water |
| Premium starting world | Bring the sandbox route to a cohesive visual and gameplay baseline | Cold and warm launch from an external project with local asset mounts absent. Capture fixed cameras, motion and transitions, CPU/GPU frame times, memory and streaming on named hardware. |
| Reproducible world recipe | Pin and share the seed, settings, procedural passes and authored overrides | Recook produces the same persistent IDs. A localized edit preserves distant content and opens in Studio |
| Mods and upgrades | Publish stable extension APIs, editor inspection, package and migration workflow | Add one content mod and one code mod, upgrade a provider from an older build, verify save compatibility and roll back |

The current game scaffold and headless water pilot cover pieces of the first
two gates. Studio's project picker, effective runtime receipt, and the
premium world acceptance pass are still to be integrated.

See the [modular execution research plan](foreplay-platform-research.md) for
the independent agent's proposals, the comparison with Gemini's moonshots,
and the first experiment's rejection criteria.
