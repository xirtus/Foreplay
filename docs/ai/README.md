# Foreplay AI field guide

**Read this before writing game or engine code.** [`AGENTS.md`](../../AGENTS.md)
is the repository-wide rulebook and still wins. This directory is the practical
map from a game feature to the code that already owns it.

Last audited against the working tree on **2026-12-21** (HEAD `91bbef3` plus
uncommitted work); fpkit section, lookup rows and pins updated 2026-12-22 after
the island trunk merge (that line is `master` since 2026-12-22; open engine PRs against `master`). Source and `Cargo.lock` win when this guide is stale; record
the mismatch and fix this guide instead of guessing.

## Read before coding

1. Declare the mode: **GAME** (ordinary game work) or **ENGINE R&D** (changing
   an engine capability). If nobody says otherwise, use GAME.
2. Find the relevant guide in the lookup table and open the source paths it
   names. Do not plan from a design report, a trajectory, or a neighbouring
   checkout.
3. Name the one existing authority for the state you need: `foreplay-ir` for
   scenes, `WorldQuery` for world facts, `WorldField` for surface state, Oxide
   for survival state, Sisko for projectile hit results, and so on.
4. Make the smallest change at the existing seam. If no seam exists, stop in
   GAME mode and switch to ENGINE R&D; do not start a second simulation.
5. Run the guide's verification command. Report what ran, its result, and
   anything you could not verify. A plan or a passing unrelated test is not a
   receipt.

## Mode contract

| Mode | Allowed writes | Required before calling it done |
| --- | --- | --- |
| **GAME** | Game project files, scenes, assets, tuning, project-local bindings. | Existing systems reused; scene edits through `foreplay-ir`/`EditorCommand`; the project's pinned build and a relevant playtest/replay checked. |
| **ENGINE R&D** | `crates/`, engine docs and manifests, pins, tests. | A targeted test or deterministic receipt, updated public contract and `docs/ai` guide, and no silent semantic change to an existing system. |

Game Mode must not edit `crates/` or upgrade engine/system pins. If a missing
engine capability blocks the game, write down the exact gap and switch modes.
Engine R&D must leave an agent-readable entry point for the changed system;
otherwise the next agent will rebuild it.

## Hard rules

- **One owner per quantity.** Water depth belongs to the water system, slope
  support and runoff to Causeway, survival/inventory/ammo to Oxide, projectile
  hit outcomes to Sisko, durable surface state to `WorldField`. Do not mirror
  one of these in a new map and call both authoritative.
- **No second fixed-step loop.** Use `foreplay-gameplay`'s 120 Hz avatar and
  vehicle steps, Oxide's fixed tick, `WorldField::step`, and the owning
  system's schedule. Never advance the same actor or field from both a render
  frame and a physics tick.
- **No placeholder stand-ins for solved systems.** Do not ship a box or capsule
  as a character, vehicle, rock, tree or waterfall when the project already
  has a real asset path or TerrainForge/RockForge/Flora/Neptune system. A
  deliberately labelled prototype is allowed only when the missing production
  dependency and replacement task are recorded.
- **Use real assets, legally.** Meshy rosters are first-class when Persona
  coverage is insufficient, but they still need a local file, a provenance and
  licence record, and a check that their rig, animation, materials, bounds and
  scale are usable. Never put provider credentials in the repository.
- **Do not invent APIs, paths or receipts.** Read current source; a document
  ending in “plan”, a verifier note, or an unmerged worktree is not proof that
  an API is available in this checkout.
- **Do not cross the licence or track boundary.** MPL-2.0 runtime crates must
  not depend on GPL tooling (`foreplay-editor`, `foreplay-harness`,
  `foreplay-export`, `foreplay-verifier`, `foreplay-showcase`). Hyper parity
  (Track H) and Fernbank (Track F) evidence never closes each other's work.
  Never edit a mounted source archive in place.

## Start a new game: `fpkit new`

```sh
cargo run -p foreplay-kit --bin fpkit -- new "My Game"   # games/my-game, everything tagged sandbox switched on
cargo run -p foreplay-kit --bin fpkit -- plugins         # every engine system, by category
cargo run -p foreplay-kit --bin fpkit -- show genny      # one system: code, entry types, docs, example
```

Every engine system has a card in `plugins/<id>.fplugin`; the full catalog is
[`docs/PLUGINS.md`](../PLUGINS.md) and the how-to is
[`docs/MAKING_A_GAME.md`](../MAKING_A_GAME.md). The generated game gets an
`AGENTS.md` that lists each system it has (code, entry types, docs, example,
controls) and every system it can still switch on. Our tools by name:
Neptune (`neptune`, `neptune-water`), Oxide (`oxide-mst`), Sisko (`sisko`),
Genny (`genny`), Persona (`persona`, `persona-cloth`), Flora (`flora`),
RockForge (`rockforge`), TerrainForge (`terrain`), Iguazu (`iguazu`, formerly Continuum),
Tessera (`tessera`), MapSynth (`matsynth`), Skate v2 (`skate`), Voyager
(`first-person`, `voyager-weapons`).

## System lookup

| The task is about… | Read | Authority / likely seam |
| --- | --- | --- |
| Player movement, jumping, swimming, flight, sliding | [LOCOMOTION.md](LOCOMOTION.md) | `foreplay-gameplay::{Avatar, AvatarInput, WorldQuery}` at 120 Hz |
| Characters, rigs, hair/garments, Meshy intake | [CHARACTERS.md](CHARACTERS.md) | Persona for parametrized characters; GLB intake for Meshy rosters; existing player rig binding |
| Procedural internal anatomy, muscle/tissue VBD, skin transfer | [ANATOMY.md](ANATOMY.md) | `foreplay-anatomy` canonical SoA blob; `foreplay-render::anatomy::{asset_bridge,solver,skin}` |
| Ocean, rivers, pools, buoyancy, water queries | [WATER_NEPTUNE.md](WATER_NEPTUNE.md) | Neptune for water behaviour/rendering; `WorldQuery::water`/`water_at` for gameplay |
| People and animals that live by themselves, injuries, hunts | [ERIS.md](ERIS.md) | `foreplay-eris` (`living::World`); bodies through `World::embody` |
| Waterfall authoring and contacts | [WATERFALLS.md](WATERFALLS.md) | Authored river/bed/spillway plus Neptune waterfall and plunge couplings |
| Shooting, projectiles, hit feedback | [COMBAT_SISKO.md](COMBAT_SISKO.md) | Sisko for projectile/hit results; Foreplay owns input/camera/animation; Oxide owns gear/ammo |
| Survival, inventory, building, saves, co-op | [OXIDE.md](OXIDE.md) | `oxide-mst` fixed-tick authoritative world; native player adapter |
| Cars, trucks, driving feel, road surface | [DRIVING.md](DRIVING.md) | `foreplay-gameplay::vehicle`; Causeway for road support/runoff; Kotor only once wired |
| Wetness, grip, mud, snow, footprints, shared surface response | [GAUSSIAN_CAUSAL_FIELD.md](GAUSSIAN_CAUSAL_FIELD.md) | `foreplay-core::causal_field::WorldField` + `ResponsePalette`; render splats are projections |
| Weather, snowfall, contact trails, ice | [SNOW_WEATHER.md](SNOW_WEATHER.md) | The scene's existing pack/schedule/contact owner; [`foreplay-snow`](../../crates/foreplay-snow/README.md) for snow that is dug, packed, thrown or built with |
| Particles and effects (embers, sparks, smoke, ribbons) | `fpkit show iguazu` | `IguazuRecipe` JSON on an `IguazuEffect3D` node; `foreplay_player::iguazu::IguazuParticleProducer` (the older `Continuum*` names still work) |
| Film-density meshes, virtual geometry | `fpkit show tessera` | `foreplay_render::tessera`, `nanite_compressed_visbuf`; opt-in, see the trap below |
| Terrain, erosion, rivers, roads. **Every new map starts from `MapConfig`** | `fpkit show terrain` | `foreplay-terrain` (`landform::MapConfig::new(MapPlace::Highland).grow()`, `TerrainGraph`, `HeightField`, `route_road_anisotropic`) |
| Rocks, cliffs, caves | `fpkit show rockforge` | `RockRecipe` -> `foreplay_core::rock_forge::cook_rock_recipe`; `foreplay_terrain::rockforge` on terrain |
| Trees, forests, ground cover | `fpkit show flora` | `foreplay-flora` (`Forest`, `FloraRenderer`) |
| Natural materials (bark, rock, soil) | `fpkit show matsynth` | MapSynth presets fitted to CC0 scans, baked at any resolution |
| Fernbank or Rainline scenes and their variations | [FERNBANK_RAINLINE.md](FERNBANK_RAINLINE.md) | Reference executables and design records, not drop-in libraries |

The new headless contract example is
[`crates/foreplay-physics/examples/agent_starter.rs`](../../crates/foreplay-physics/examples/agent_starter.rs).
It compiles the `Avatar` + `WorldQuery` + `WorldField` + `SnowpackField`
handoff without a GPU:

```sh
cargo run --locked -p foreplay-physics --example agent_starter
```

It is a small checked contract, not a rendered game or a generator.

## What is actually pinned here

Do not copy a pin from a guide, a sibling checkout or a branch without checking
[`Cargo.lock`](../../Cargo.lock).

| System | Declared pin | Locked revision | Status in this checkout |
| --- | --- | --- | --- |
| Neptune | Workspace `rev = 3fa867bb` (v0.4.0) in [Cargo.toml](../../Cargo.toml), used by foreplay-render, foreplay-gameplay and foreplay-showcase; `neptune v0.3.0` + feature `vapor` in [foreplay-player](../../crates/foreplay-player/Cargo.toml) | see `Cargo.lock` (two entries) | Two pins until foreplay-player moves to the workspace one. A newer local Neptune checkout is **not** a dependency. |
| Oxide MST | `oxide-mst v0.1.0` in [foreplay-player](../../crates/foreplay-player/Cargo.toml) | `d2a367d8fb910e78f68eb4c4631d47ad7859f365` | Used by `--oxide` / `--mst` and the `oxide_mst` adapter modules. |
| Causeway | `rev = c80c625…` in [foreplay-terrain](../../crates/foreplay-terrain/Cargo.toml) | `c80c625058bd0dc9a9bfb993293d008b5255885e` | Used for road/trail support and runoff. |
| Sisko | — | — | `foreplay-swell` enables `sisko-core v0.1.0` through its optional `surfer` feature. See [Sisko](COMBAT_SISKO.md) for adapter status. |
| Kotor Drive | — | — | Not in this Cargo graph. Treat it as a transfer-case/replay boundary, not an installed physics engine. |

Full-game creation goes through
[`foreplay_kit::scaffold::new_game`](../../crates/foreplay-kit/src/scaffold.rs).
Studio, `fpkit new` and `foreplay-harness template new` use the same
[`sandbox` manifest](../../templates/sandbox/template.fptemplate).
Its graphics, level and spawn become `Game.fpproject` launch settings.
Keep new defaults aligned with `foreplay_showcase::launch` and
`GraphicsSettings`. The launcher applies available saved settings during live play.
Use the explicit `coastal-sandbox` or `combat-arena` harness templates to create
a standalone FSCN scene with `project.foreplay`. Verify new game templates with
`cargo test --locked -p foreplay-kit` and the [native player](../FOREPLAY_GAME_STARTER.md).

See [native island startup](ISLAND_STARTUP.md) for cache inputs, GPU uploads and
fresh-process benchmarks.

## Known traps in the current tree

- The root README's “19 crates” and test counts predate the 30-member workspace.
- The older [Fernbank overview](../ports/fernbank/README.md) is a strategy record;
  verify the current `fernbank_island` binary and its flags before using an old
  command. There are separate Track H, Fernbank and Convergence histories.
- There is no single reusable animation controller/runtime yet. The audit in
  [oxide-rig-locomotion-audit.md](../design/oxide-rig-locomotion-audit.md)
  documents which player paths are private and which bindings are only
  procedural or GLB-specific.
- There are multiple water, snow and weather implementations in flight. A
  search result is not an ownership decision: use the table above and the
  subsystem guide's “use this” section.
- **Iguazu (in code still often `Continuum`) and Tessera are large code/test surfaces, not automatically live
  player paths.** The default `ContinuumWorld` steps Tier 0 and VPFM but not
  FLIP, Vellum, Houdini fluid or the GPU cloth tier; `TesseraClusterPipeline`'s
  frame plan is CPU culling/skinning/workgraph evaluation. The combined
  `MegawaveWorldRuntime` is currently a self-check/test route. Read the
  [Niagara/Continuum/Nanite/Tessera audit](../design/niagara-continuum-nanite-tessera-rea-audit.md)
  before claiming those systems affect the picture. The audit found Continuum's
  Tier 0 GPU path reads back about 7.12 MiB per step, Tessera is CPU-only and
  `fluid_flux_v2` is the one live GPU-consumed Nanite-family path.
- Design reports and HTML receipts often include proposed work next to
  completed work. The subsystem guides distinguish implemented APIs from ideas.

## Contributing to this guide

When you add, rename, pin or promote a system, update its guide and the lookup
table in the same change. Every guide opens with a short snippet taken from the
current codebase. If that snippet no longer compiles or the pin table no longer
matches `Cargo.lock`, the guide is wrong — fix it before adding more prose.

```sh
python3 scripts/verify_ai_harness.py
```
