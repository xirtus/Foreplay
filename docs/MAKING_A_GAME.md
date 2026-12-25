# Making a game with Foreplay

Foreplay is our Rust engine. A new game never starts from an empty `main.rs`: it starts from a **template** that already has every system we built switched on, tuned and playable, and you cut it down from there. This is the same idea as an Unreal project template plus plugins, in plain Rust files.

## 1. Make the game

From anywhere in the engine checkout:

```sh
cargo run -p foreplay-kit --bin fpkit -- new "My Game"            # -> games/my-game
cargo run -p foreplay-kit --bin fpkit -- new "My Game" --dir ~/Projects/my-game
cd games/my-game
cargo run --release                                                 # play
```

You land on a bike trail on Trail Island (Fernbank Island with its open country grown by TerrainForge: rough dirt roads, bike trails, animal trails, ledges to climb, and an old mine that goes through a hill) with the whole sandbox: parkour, swimming, surfing, wingsuit and parachute, jetpack, Skate v2, cars that crush and lose panels, guns and blade with enemies, Voyager first person (V), town life with quests, Neptune water, the island renderer. `--spawn trail|plaza|harbor|surf_beach|lookout|falls|lake|cave|mine|car|skydive` starts elsewhere, and `--level fernbank-island` gives the older smooth island.

The game folder gets:

| File | What it is |
|---|---|
| `Game.fpproject` | Like a `.uproject`: name, start level, spawn, window, and the list of engine **plugins** the game has. Remove an id to switch that activity off. |
| `AGENTS.md` / `CLAUDE.md` | Written by fpkit for this game: every plugin it has, where the code is, the entry types, example code and controls. Agents read this first. |
| `src/main.rs` | Calls `foreplay_showcase::launch::run_project`. Your game code grows from here. |
| `play-scripts/smoke.json` | Headless run with screenshots: `cargo run --release -- --play-script play-scripts/smoke.json --capture captures`. |
| `.cargo/config.toml` | Builds into the engine's `target/` so the engine compiles once for all games. |

## 2. The land

Every map starts from TerrainForge land, never from a flat plane or bare noise:

```rust
use foreplay_terrain::landform::{MapConfig, MapPlace};

let map = MapConfig { seed: 7, size_m: 800.0, ..MapConfig::new(MapPlace::Highland) }.grow()?;
let y = map.height(400.0, 250.0);
```

`MapPlace` is `Highland`, `Canyon`, `Badlands` or `Alpine`. A map with its own shape passes it to `MapConfig::grow_on(&height_field)`; `crates/foreplay-showcase/src/wild.rs` does that for an island with a town. `map.land.paths` holds the trails and ledges, `map.land.routes` the dirt roads, `map.ground` the colours and plant cover. `routes` adds roads with pins of your own, `paths.obstacles` keeps trails away from buildings and trees, `paths.places` leads trails to a spot, `paths.sea_m` keeps them out of the water. In the editor, the terrain panel starts with the same land and **New Map** makes another. More: `docs/design/terrainforge.md`.

To put things on the land, open **Florist** (a tab in the editor, or `cargo run --release -p foreplay-florist --features app`): pick any tree, rock, house, road, coral or animal, paint it, and change it with sliders. A game grows the saved file with `foreplay_florist::world::Grower`. More: `docs/design/florist.md`.

## 3. Plugins

Every engine system is described by one `plugins/<id>.fplugin` file (like an Unreal `.uplugin`): name, category, status, code paths, entry types, example code, controls, dependencies and tags. The full catalog is `docs/PLUGINS.md`.

```sh
cargo run -p foreplay-kit --bin fpkit -- plugins                 # list, by category
cargo run -p foreplay-kit --bin fpkit -- plugins --tag sandbox   # what the sandbox template uses
cargo run -p foreplay-kit --bin fpkit -- show jetpack            # one plugin in full
cargo run -p foreplay-kit --bin fpkit -- templates
```

Status says where the code is: `shipping` and `experimental` are in the workspace, `mac-only` is live work on the Mac not committed yet (Persona, cloth, terrain), `external` is its own repo (Neptune, Oxide).

## 4. The catalog keeps up with the engine

```sh
cargo run -p foreplay-kit --bin fpkit -- scan            # check
cargo run -p foreplay-kit --bin fpkit -- scan --write    # and regenerate docs/PLUGINS.md + plugins/catalog.json
```

The scan checks that every plugin's files and entry types still exist (a rename shows up as an error), says when `mac-only` work has landed and can be promoted, and lists every big module or new crate that no plugin covers yet. Templates choose plugins by **tag** (`"tag:sandbox"`), so a new plugin tagged `sandbox` is in every game made after it, without editing the template.

When you add, move or rename a system: add or fix its `.fplugin`, then `fpkit scan --write`. CI runs `fpkit scan --strict`. Claim big changes and post what landed on the engine hub, issue #6.

## 5. Templates

`templates/<id>/template.fptemplate` picks plugins (`"skate"`, `"tag:sandbox"`, `"category:water"`, `"!jetpack"` to drop one), the start level and spawn, and a `files/` folder that is copied with `{{name}}`, `{{crate}}`, `{{engine}}`, `{{level}}`, `{{spawn}}` filled in (`.fptmpl` files lose that suffix).

Today there is one full template, `sandbox`. The older folders under `templates/` (skate-sandbox, voyager-fps, hyper-rpg, neptune-aaa-starter...) are data presets without a `template.fptemplate`; `fpkit templates` lists them.

## 6. What is not there yet

- Levels: the runtime hosts Fernbank Island and Trail Island, which share one coast, town and harbour (`foreplay_showcase::launch::LEVELS`). Next step is splitting the island out of `IslandGame` so a template can bring its own level through `WorldQuery` + `Scene`.
- Plugin switches act on player actions (the buttons of wingsuit, jetpack, surf, skate, cars, combat, town life, first person). Render and world plugins are always on in the island.
- Persona humans and cloth are `mac-only` until Gemini's tree is committed; the sandbox picks them up automatically once their code is in the checkout.
- The editor has no "New project from template" dialog yet; `fpkit new` is the way in.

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
