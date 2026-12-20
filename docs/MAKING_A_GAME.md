# Making a game with Foreplay

Foreplay games start from a playable template. The default sandbox uses a curated list of engine systems on procedural Fernbank Island. A game can use that setup as its base or choose its own systems and settings.

## 1. Make the game

In Studio, open **Project Manager → New Project**, choose a Rust template and
select systems. The picker shows each published revision and how the starter
uses it. Leave the folder blank to create the game under the checkout's
`games/` directory.

The CLI runs the same generator from anywhere in the engine checkout:

```sh
cargo run -p foreplay-kit --bin fpkit -- new "My Game"            # -> games/my-game
cargo run -p foreplay-kit --bin fpkit -- new "My Game" --dir ~/Projects/my-game
cd games/my-game
cargo run --release                                                 # play
```

You land on Fernbank Island with parkour, swimming, surfing, wingsuit and parachute, jetpack, Skate v2, vehicles, tactical combat, first-person perspective (V), town life, Neptune water, and the island renderer. `--spawn harbor|surf_beach|lookout|falls|lake|car|skydive` starts elsewhere.

The game folder gets:

| File | What it is |
|---|---|
| `Game.fpproject` | Name, launch settings, selected plugin IDs, the engine checkout revision, and immutable Git source pins. |
| `Game.system-map.json` | The resolved inventory, source revisions and entry points for the game. |
| `AGENTS.md` / `CLAUDE.md` | Written by fpkit for this game: every plugin it has, where the code is, the entry types, example code and controls. Agents read this first. |
| `src/main.rs` | Calls `foreplay_showcase::launch::run_project`. Your game code grows from here. |
| `src/systems.rs` | Imports the selected Rust libraries. Keep game-owned bindings and tuning separate from upstream systems. |
| `build.rs` | Reads the project and its plugin cards during Cargo build and embeds the declared system map. |
| `plugins/` | Catalog cards for reusable systems owned by this game. |
| `play-scripts/smoke.json` | Headless run with screenshots: `cargo run --release -- --play-script play-scripts/smoke.json --capture captures`. |
| `.cargo/config.toml` | Builds into the engine's `target/` so the engine compiles once for all games. |

## 2. Plugins

Every engine system is described by one `plugins/<id>.fplugin` file (like an Unreal `.uplugin`): name, category, status, code paths, entry types, example code, controls, dependencies and tags. The full catalog is `docs/PLUGINS.md`.

```sh
cargo run -p foreplay-kit --bin fpkit -- plugins                 # list, by category
cargo run -p foreplay-kit --bin fpkit -- plugins --tag sandbox   # discover sandbox candidates
cargo run -p foreplay-kit --bin fpkit -- show jetpack            # one plugin in full
cargo run -p foreplay-kit --bin fpkit -- templates
```

Status says where the code is: `shipping` and `experimental` are in the workspace, `mac-only` is live work on the Mac not committed yet (Persona, cloth, terrain), `external` is its own repo (Neptune, Oxide).

### Compare projects before carrying them forward

Compare the explicit plugin lists from the previous and new game.

```sh
cargo run --locked -p foreplay-kit --bin fpkit -- project diff \
  /path/to/old/Game.fpproject /path/to/new/Game.fpproject --deny-removed
```

Use `--json` for the sorted `added`, `removed`, and `retained` lists.
`--deny-removed` exits with an error when a plugin ID drops out. The report is
based on the saved declarations, including IDs that have left the current
catalog. Projects that rely on implicit runtime defaults need an explicit
inventory before comparison. Game-specific code, scenes, assets, and behavior
need their own migration evidence. See the
[project capability design](design/foreplay-project-capabilities.md).

## 3. The catalog keeps up with the engine

```sh
cargo run -p foreplay-kit --bin fpkit -- scan            # check
cargo run -p foreplay-kit --bin fpkit -- scan --write    # and regenerate docs/PLUGINS.md + plugins/catalog.json
```

The scan checks that every plugin's files and entry types still exist, flags candidates for promotion, and lists large modules and crates without catalog coverage. Templates can select by tag. An explicit template edit promotes a catalog entry into the default sandbox lineup.

When you add, move or rename a system: add or fix its `.fplugin`, then `fpkit scan --write`. CI runs `fpkit scan --strict`. Claim big changes and post what landed on the engine hub, issue #6.

## 4. Templates

`templates/<id>/template.fptemplate` selects plugins, the start level and spawn, and launcher settings such as resolution, render scale, and frame budget. The `files/` folder is copied with `{{name}}`, `{{crate}}`, `{{engine}}`, `{{level}}`, and `{{spawn}}` filled in. Files ending in `.fptmpl` lose that suffix.

The playable templates are `sandbox` and [Sisko Combat](design/sisko-combat.md).
`fpkit templates` lists their selections and the data-only presets.

Add familiar systems when creating a game. `--with` accepts comma-separated
IDs and may be repeated. Use `--without` to override a template's selections.

```sh
cargo run --locked -p foreplay-kit --bin fpkit -- new "Harbor Game" \
  --template sandbox --with flora,neptune,sisko,oxide,causeway,kotor-drive,rockforge
```

The default sandbox uses Flora for broadleaves, Scots pines, and land ferns,
Causeway for paved roads and bridge decks with matching wheel and foot
contact surfaces, and Kotor Drive
for axle torque and transfer-case shifts. The default truck is the authored
Chevrolet K10. Its named wheels, beams, shocks, springs and shafts move with
the suspension. Run with `--spawn crawl`, enter the K10 with **F**, and press
**Ctrl** while stopped with the throttle released to change between 4H and 4L.
The sandbox integrates the K10 geometry and spring forces into its vehicle
simulation. [Vehicle provenance](../crates/foreplay-showcase/assets/k10/README.md)

RockForge generates the default island boulders from its standalone Rust
crate. Use `--without rockforge` to compare the older boulder forms.
Terrain-bound cave authoring is available in the RockForge Foreplay integration.

From a generated sandbox, export the loaded asset report and live island map
without opening a window.

```sh
cargo run -- --asset-receipt loaded-assets.json --export-map island.png
```

The report records the startup vehicle, player body, instanced asset families,
road provider, and active overrides. The map's JSON sidecar records routes and
landmarks in world coordinates. Pass the same options with `--play-script`
to keep them with a playtest.

The starter also includes the Neptune water, Sisko combat and Oxide survival
integrations. The map keeps the runner's bundled Git pins even when their
project selections are cleared. Gaussian fields and Xverse remain catalog
choices.

### Inspect what the game built

Run `cargo run --release -- --system-map` in a newly generated sandbox project.
The game prints the build-time project name, launcher settings and declared
plugin cards, including source paths, dependencies and entry points. Give a
game-owned system a card at `plugins/<id>.fplugin` and declare that ID in
`Game.fpproject`. The build checks the selected Git packages against
`Cargo.lock` before embedding the map. Commit the game's `Cargo.lock` after
the first build and use `cargo build --locked` on subsequent builds. Rebuild
against the engine revision recorded in the map, using the path in the
game's Cargo manifest. Keep any local engine edits in a commit so they can
be recovered elsewhere.

To change a Git library, update the dependency revision in `Cargo.toml` and
its `system_sources` entry in `Game.fpproject` together. Update the generated
Rust import if the package changes, then build and commit the new lockfile.
Starter integrations must also agree with the engine's dependency pins. Run
`fpkit project map /path/to/Game.fpproject --write` to refresh the checked-in map.
`fpkit project diff` reports changed source pins for retained systems.
See the
[game platform plan](design/foreplay-game-platform.md).

## 5. What is not there yet

- Levels: the runtime hosts Fernbank Island only (`foreplay_showcase::launch::LEVELS`). Next step is splitting the island out of `IslandGame` so a template can bring its own level through `WorldQuery` + `Scene`.
- Plugin switches act on player actions (the buttons of wingsuit, jetpack, surf, skate, cars, combat, town life, first person). Render and world plugins are always on in the island.
- Persona humans and cloth are catalog candidates. The default sandbox list changes when those candidates are selected and tested with the starter.

## Water and survival in your own levels

- **Neptune water anywhere:** wrap your level's `WorldQuery` and every rig (swim, dive, wade, surf, boats, cars fording) gets Neptune's water. Water the level already has wins.
  ```rust
  use foreplay_gameplay::neptune_water::{NeptuneWater, OceanCascade6, UnifiedFluidWorld};
  let sea = UnifiedFluidWorld::new(OceanCascade6::calm_coastal(0.0)); // add_river / add_flux_basin too
  let world = NeptuneWater::new(&my_level, &sea);
  ```
  Needs `foreplay-gameplay` feature `neptune`; the engine pins `xirtus/neptune` by tag in the root `Cargo.toml`.
- **Oxide survival vitals:** step the hero through `foreplay_gameplay::oxide_body::OxideBody` (feature `oxide`) instead of `Avatar::step_120hz`. Oxide's `PlayerVitals` then own stamina, health, food, water, energy and status effects. The sandbox does this already (`play/survival.rs`, plugin `oxide-mst`; crouch in water to drink). Leave `oxide-mst` out of `Game.fpproject` to switch it off.

## Shipping on SexOS (and other hosts that own the window)

SexOS programs build for `x86_64-sex-std` (`target_os = "hermit"`). There the engine leaves out winit, gilrs and cpal, and the game runs inside the host program through `foreplay_showcase::play::host::HostSession`:

- `HostSession::new(&args)` takes the binary's flags plus `--project Game.fpproject`.
- Each frame: feed keys and mouse (`s.input().key(Key::W, down)`, `button`, `mouse_motion`), call `s.frame(dt)` for an RGBA8 image, blit it, then `s.audio(&mut buf)` for stereo f32 sound at `s.sample_rate()`.
- Same 120 Hz clock, input map, plugin gate and dynamic resolution as the desktop window.
- Vulkan on SexOS needs the SexOS workspace's wgpu patch (Mesa NVK linked into the program, no loader); the SexOS program and that patch live in the SexOS repo (megawave 6 lane P13).
- GPU smoke test: `cargo test -p foreplay-showcase --release host_session -- --ignored`.
