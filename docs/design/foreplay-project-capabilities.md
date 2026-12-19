# Upgrade Foreplay games and swap engine systems

The target workflow is to open an existing game, select another implementation
of water or ray tracing, preview the affected scene and mechanics, and apply
the change. A new game based on an older one should carry an inventory of what
worked there, with an explicit decision for every mechanic it drops.
See the [game platform plan](foreplay-game-platform.md) for the Rust authoring
model, mod extension points, build-time system map, and default world.

## Where projects diverge today

- The merged `fpkit` catalog records plugin IDs, source locations, dependencies
  and examples. The sandbox writes `Game.fpproject`, and the showcase launch
  path interprets selected IDs mainly as activity gates. Water and rendering
  are wired in the showcase. `fpkit new` selects from the current template and
  tag set, which can differ from the original project's saved list.
  [Catalog and template](https://github.com/xirtus/Foreplay/pull/5)
- On the Studio development checkout, `ProjectSettingsIr` in
  `foreplay-ir/src/project.rs` reads `project.foreplay`. The native player's
  `main_scene_path` keeps the scene path and discards the project settings,
  including the renderer choice. The exporter creates separate package
  settings. A catalog entry can survive while each entry point activates a
  different set of systems.
- The current project comparison has a concrete, limited job. It compares
  explicit `Game.fpproject` declarations across revisions, including IDs
  missing from today's catalog. `--deny-removed` catches omissions in CI. The
  same ID can still change behavior, and game-local mechanics may have no ID.

## One project plan, two pieces of versioned data

| Data | Owns |
| --- | --- |
| Project IR in `project.foreplay` | Stable project and content IDs, main scene, input actions, requested capabilities and explicit provider choices, project-owned settings and references |
| Resolved lockfile | Exact engine and provider source revisions, capability API and data schema versions, dependency graph, and approved per-target alternatives |

Define the project types in the MPL IR layer and put resolution in a shared
MPL runtime layer. Extend the existing `.fplugin` metadata with the capability
IDs, supported contract versions, dependencies, and provider facts it needs.
Keep `fpkit` as the GPL catalog, scaffolding and CLI surface over those types.
Studio, the native player, the harness and export consume the same resolved
plan. Studio and MCP use `EditorCommand` for associated scene mutations.

Import `Game.fpproject` through a compatibility reader. Preserve explicit
plugin selections, launch settings and referenced content. When a legacy
manifest leaves the selection implicit, inventory the active systems from its
pinned runner. Require review of unresolved settings, unknown IDs, and any
selection lost during import. After migration all clients read the canonical
project IR. Existing projects should open at their pinned defaults before
being offered changes.

### Authoring

The following illustrates a proposed addition to the existing TOML project
file. Provider IDs are illustrative. Rust mechanics and visual graphs bind to
typed contracts from the same capability IDs.

```toml
[capabilities."water.simulation"]
provider = "neptune"
contract = 1

[capabilities."render.ray_tracing"]
provider = "rays-house-wgpu"
contract = 1
fallback = ["rays-house-compute"]
```

Use linked Rust implementations registered at startup first. If both
implementations are in the runner, changing a provider can restart the play
session without a compile. Adding new Rust code requires rebuilding the runner.
Keep script hot reload on the current script interface. Evaluate runtime
replacement of GPU or ECS systems once the project-open swap works.

### Organize new Rust code around systems

| Where it lives | What belongs there |
| --- | --- |
| Game entry point | Read project settings, register game-owned providers, and start the shared runner |
| One Rust module per game-specific mechanic | Public contract or existing contract implementation, typed settings and state, ECS registration, and small private implementation files as needed |
| A reusable engine crate or package | Provider implementations that serve multiple games, with a catalog entry, a contract version, a runnable example, and migration tests |
| Project IR assets and settings | Scene bindings, locomotion and other tuning profiles, shader and material references, and provider choices |

Keep mechanics independently runnable with fixtures. For example, locomotion
consumes input and world queries, advances reusable avatar state, and emits
events for animation and audio. A locomotion profile is a versioned data asset
that the same provider can interpret. A water solver provides authoritative
samples. A water material provider renders those samples. A shader swap
compiles against the renderer's declared resource bindings and GPU features.
Expose prepare, initialize and teardown at the composition boundary and make
the owner of every saved or replicated field explicit. Introduce new plugin
contracts where a real consumer needs interchangeability.

### How this maps to Gemini's proposal

| Proposal | Foreplay implementation |
| --- | --- |
| Contract, provider, game and editor layers | Keep this dependency direction. Put the first water contract beside `WorldQuery` and `WaterSample` in `foreplay-gameplay`. Use separate provider modules and move providers to their own packages where dependency isolation or independent release cadence calls for it. The runner is the composition layer that can import both. |
| Mechanics Atlas | Keep stable mechanic IDs with an owner, behavior checks and observed receipts. Extend the existing `fpkit project diff` for these alongside the plugin inventory. Record the result for each named behavior. |
| Dormant overrides | Keep provider-specific tuning under its provider ID and schema version in project data. Run explicit migrations when swapping and preserve unmapped values. Switching back should recover the original tuning. |
| Shared parameter schema and headless checks | Derive editor controls and validation from typed parameter definitions. Add a provider-independent gameplay check before adding a new shared schema or test crate. |
| Prelinked swaps, WGSL reload and downloadable providers | Use a new play session for stateful swaps first. Reload compatible WGSL with pipeline validation. Rebuild and test new native code against pinned sources. Consider a sandboxed component interface for suitable portable logic. |
| HTML Lenses and agent commands | Publish schema and throttled telemetry. Route typed changes through `EditorCommand` and the existing harness/MCP entry point. Keep transport separate from runtime behavior. |
| Import rules | Verify Cargo dependency edges from the package graph when providers split into crates. Targeted syntax checks can enforce boundaries inside shared crates. |

Keep buoyancy integration in the physics or avatar mechanic. The water
provider supplies optional bounded samples with surface height, normal,
flow and breaking-crest strength. That lets swimming, boats and surf use
the same data while retaining their existing input and physics models.
The active simulation provider is pinned per session. Ray tracing and
materials have their own interfaces and device-dependent fallback policy.

### Studio system inspector

Selecting an ocean in a scene opens its system bindings. The inspector shows
the authored water body, its simulation provider, and its material and lighting
choices as separate controls. Selecting an avatar shows its locomotion
provider and a profile picker. A changed profile can preview acceleration,
jump timing and swim transitions on the same input trace before committing.
Selecting a material shows its shader inputs and required render features.

Use the same typed schema to generate inspector controls and machine-readable
tools for agents. Have agents produce explanatory views from project IR,
system traces and test receipts. A swim transition can be a timeline, water
height and board contact can be plotted together, and a material can be
shown in a side-by-side capture. Use a typed project change or `EditorCommand`
for every button that edits the game. Preserve named units and sampled
inputs when a chart links to a setting or a Rust source location.

A project can browse compatible catalog entries from the selected capability.
For an external provider, show source, revision, license, contract version,
required GPU features and whether the runner must be rebuilt. Installation
adds a reviewed, pinned dependency to the staged plan. Scene selection alone
never installs or executes package code. If a candidate supplies only a
render implementation, offer it in the render control. List an unavailable
provider with the reason and the required migration or adapter.

## Carry mechanics forward

Give each reusable mechanic an ID, typed inputs/events, state and save schema,
and a replay or headless check. Store authored levels, assets, tuning and
visual graphs with their game. Move proven reusable code into a package or
publish it with that game when licensing or specialization requires it. Keep
the original runnable project and its pins as the acceptance baseline.

When deriving a new project, start from that baseline's resolved inventory
and compare it with the target template before generating files. Include
game-local mechanics, input bindings, scene and resource dependencies,
custom overrides, save compatibility, and available replay evidence. Report
each item as carried, upgraded, intentionally retired, or requiring a
migration. For legacy code, use the catalog scanner and actual launch paths
to find dependencies and record anything that needs manual review. Require
an explicit decision for every dropped mechanic. Generate the agent's guide
from the resolved inventory and include exact source pins and test entry
points so a later agent can reproduce the handoff.

## Swap a provider

1. Resolve the proposed change against the full dependency graph and target
   features. Reject version conflicts, cycles, missing required capabilities,
   and providers without a needed data migration. Show affected scenes,
   settings, saves, and replay checks.
2. Open a staged session from the same content and a copy of the saved state.
   Run versioned migrations and warm up the provider. Compare behavior with
   recorded assertions. For visual changes, compare the same scripted route,
   adapter, resolution and settings, and show the active backend and any
   fallback. Follow the game feature lifecycle in `foreplay-core` for gameplay
   hooks and the `ExperienceSwitch::commit` staging pattern, which prepares
   the incoming session before retiring the current one.
3. Publish the project and resolved lock as one recoverable revision. Retain
   the previous project revision and save generation. Activate only after
   initialization and verification succeed. Recover the previous complete
   revision if a crash interrupts publication.

Replicated gameplay providers are host-pinned. Share the simulation plan and
state schema with replays and multiplayer handshakes. Use explicit,
reported alternatives for presentation capabilities when allowed by a
target profile. On a visual-only change, assert the same authoritative
simulation digest. On a simulation change, test deterministic repeats of
each provider and gameplay transitions across the migration.

## Water pilot

The headless Rust pilot composes the existing `SeaState` swell and Neptune's
`OceanCascade6` through `WaterProvider` and `WaterWorld`. The avatar consumes
the existing `WorldQuery` interface. The public-API test checks the same
headless route with both providers, including deterministic repeated traces,
swimming, a dry shore, clearance below the terrain, and an authored pool.

```sh
cargo test --locked -p foreplay-gameplay --features neptune --test water_providers
```

Use the checked-in coastal scene as a portable fixture, then exercise one
existing gameplay route. In the Studio checkout the headless player currently
constructs `OceanWaveField` inside `HydratedGameSession`. On the branch with
the merged `NeptuneWater` adapter, `WorldQuery::water` and `water_at` already
feed the avatar, surf and vehicle rigs. The adapter prefers existing
level-authored water and keeps dry space under the terrain. Start from these
seams and preserve the authored precedence and volume semantics explicitly.
[Neptune gameplay adapter](https://github.com/xirtus/Foreplay/pull/9)

- Bind the legacy sampler and a bounded Neptune sampler at project startup.
  Use water body IDs, Y-up metres, fixed simulation ticks, optional wet
  coverage, surface height, normal and flow. Keep render-only spray,
  reflections and shading downstream of the authoritative sample.
- Change one project selection and rerun the same coastal scene. Capture the
  effective provider, dry and wet probes, shoreline crossings, swim and dive
  transitions, buoyancy and recovery on return to land. Check an enclosed dry
  space and a game with a custom water body. Prove repeated runs and rollback.
- Wire the same plan through Studio preview and a clean exported runner.
  The native visual pass must consume the selected water state before
  calling the swap complete. Repeat from an already-authored project to
  prove no gameplay source edits or scene rewrites are needed for a
  compatible provider switch.

## Ray tracing pilot

Use the Rays House `RayBackend` and `GpuSceneContract` integration in the
rendering checkout. The unified pipeline has its own resident GPU path, so
wire the project-selected backend into the live frame path. Verify both the
compute backend and hardware ray-query backend on matching inputs, plus the
explicit fallback on an adapter lacking hardware ray query. Record effective
backend, fallback reason and frame timings. Require the same simulation
digest for each rendering choice.
