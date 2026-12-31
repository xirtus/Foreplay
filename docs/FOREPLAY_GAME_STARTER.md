# Start a Rust game with Foreplay

> New agent? Start with the [AI field guide](ai/README.md): it lists the owning
> system for each game feature, the current pins, and the gameplay vs engine
> R&D contract. This page covers the runnable starters.

## Make a playable game

Choose one command from the engine checkout. Each creates the same sandbox
in a fresh directory. Studio also offers **New Game** in its project manager.

```sh
cargo run --locked -p foreplay-kit --bin fpkit -- new "My Game" --dir "/absolute/path/My Game"
cargo run --locked -p foreplay-harness -- template new "/absolute/path/My Game"
cargo run --locked -p foreplay-editor -- --gui --new-game "/absolute/path/My Game" "My Game"
```

The game starts at the trail on Trail Island. TerrainForge shapes the land,
Tessera fills the forest floor and Neptune renders water. The launch settings
enable fine shadows, woodland lighting and corner shading. The player fits
the Genny character before the opening frame. See the generated
`Game.fpproject` for the launch settings and plugin list. Existing games keep
their explicit settings. See [Making a game](MAKING_A_GAME.md) for customization.

Open the manifest in Studio and use **Run**, or launch the same data from
the engine checkout with the GPL showcase feature enabled. The native player
reads the saved launch settings without compiling the game's own Rust code.

```sh
cargo run --locked -p foreplay-editor -- --gui "/absolute/path/My Game/Game.fpproject"
cargo run --locked --release -p foreplay-player --features gpl-showcase-genny -- --project "/absolute/path/My Game"
```

To run your own Rust changes, use `cargo run --release` inside the generated
game. Allow Cargo to prune the seeded engine lockfile on its first run.

The first run builds terrain, architecture, lighting and caves. Keep the
player cache for subsequent starts. On Macs with up to 16 GiB of unified
memory, a static mesh with at least ten million triangles and no cached
visibility clusters uses the forward renderer at full mesh resolution.
An existing cluster cache or explicit `--visbuf` takes precedence.

## Create an editable scene starter

Explicitly choose `coastal-sandbox` for Coastal Temple Island or
`combat-arena` for an encounter with editable FeelSpec settings. Both write
`main.fscn`, `project.foreplay`, a quick start and a scene-specific `AGENTS.md`.

```sh
cargo run --locked -p foreplay-harness -- template list
cargo run --locked -p foreplay-harness -- template new /absolute/path/MyScene coastal-sandbox
cargo run --locked -p foreplay-editor -- --gui /absolute/path/MyScene/project.foreplay
cargo run --locked -p foreplay-player -- --run-fscn-headless /absolute/path/MyScene/project.foreplay 240
```

## Check a clean start on hardware

Use a fresh output directory. This compares the three generated games, reopens
them in headless Studio, simulates both editable scenes and captures the opening
frame and shipped play script for each game on a hardware GPU.

```sh
cargo build --release --locked -p foreplay-kit -p foreplay-harness -p foreplay-editor -p foreplay-player --features foreplay-player/gpl-showcase-genny --bin fpkit --bin foreplay-harness --bin foreplay-editor --bin foreplay-player
python3 scripts/verify_game_starters.py assets-local/starter-review --bin-dir "${CARGO_TARGET_DIR:-target}/release"
```

For [cold and warm startup checks](ai/ISLAND_STARTUP.md), keep the project and
its graphics settings fixed across builds. The native player caches derived
geometry, vegetation and material data locally and regenerates stale entries.
The game needs no cache files in its project directory.

## Choose the gameplay code to reuse

| Capability | Current Foreplay entry point | Path to the combined starter |
| --- | --- | --- |
| Third-person survival, combat and co-op | `cargo run --locked -p foreplay-player -- --oxide --island`. The dedicated `--oxide-host ADDR --oxide-save FILE` and `--oxide-join ADDR --oxide-traveler FILE` routes run the native **Oxide MST** rewrite. [Two-client smoke and setup](ports/fernbank/oxide-mst-coverage.md) | Expose commands and snapshots from the mounted island player to the shared avatar and project-configured world. Keep `oxide-mst` authoritative for owned equipment, inventory, saves, fishing, crafting, and construction. |
| First-person and tactical third-person combat | **Sisko Combat** is the GPL starter name. Fernbank's F7 arena uses the tactical combat rig and can change perspective. The studied-template viewer is a separate research entry point. | Use the same character, inventory, and damage events when changing cameras. Reuse weapon pose, aim, and traversal logic through typed commands. Use project-owned or redistributable art for game packages. |
| Walking, jump transitions, parkour and animation | `foreplay-core` has `motion_library`, `locomotion_crafter`, `ik_motion`, and `mounted_motion`. `foreplay-fps` has `unified_controller`, `unified_sandbox`, and `fp_parkour`. Native Oxide and Fernbank currently exercise their player-specific bindings. | Make a single input map drive mode transitions, preserve momentum and animation phase, then adapt the shared controller at the live player entry point. |
| Swimming, diving, wingsuit and jetpack | Fernbank uses `foreplay_physics::expedition::Expedition` for swimming, diving and finite-fuel jetpack movement. `WingsuitAerialController` and `AerialFlightController` cover different flight behaviours. Fernbank's F6 waterfall lookout has a wingsuit launch. | Use the same water-surface query for visuals and movement. Arbitrate buoyancy, land, glide and thrust through the avatar state machine. Keep jetpack fuel in saved and replicated state. |
| Skateboarding | Native **Skate V2** is `foreplay_physics::skate_v2::SkateRigV2`. Fernbank's F10 skate plaza uses its live skate session. Claude's SupraSurfer Island also runs Skate V2 through a world-query adapter. The original `--showcase skate` trial gives a separate playable check. [Skating tuning](../templates/skate-sandbox/README.md) | Carry the same avatar and world collision across mount, pushes, grinds, bails, and dismount. Ship original rigs and spots. |
| Driving and drifting | `foreplay-gameplay::vehicle::Vehicle` provides the 120 Hz rig used by the shared island and Kotor line. `step_120hz_causal` gives the rig two-way surface feedback. [Engine hub handoff](https://github.com/xirtus/Foreplay/issues/6#issuecomment-7852649229) | Prove drift recovery, road feedback, replays, and co-op vehicle ownership on the Oxide route. [Driving and gameplay plan](design/foreplay-2027-driving-and-gameplay.md) |
| Open-world activity and scene composition | Claude's Fernbank/SupraSurfer Island is a playable reference. Its MPL `foreplay-gameplay` crate provides `Avatar`, `AvatarMode` and `WorldQuery`; the GPL showcase implements the island and its own adapters. [Island design](ports/fernbank/island-template-plan.md) | The shared gameplay contracts are on `master`. Leave GPL showcase dependencies in the project layer. Reuse the core traits before creating further controller copies. |

The current Studio project picker builds scene tabs. It does not persist its
path and renderer choices or activate systems. Native Rust hot reload and
GDExtension address script loading and compatibility. A project capability
resolver needs to connect the template, Studio, player, and packager.

## Foreplay rendering systems

| Visual job | Foreplay modules | Showcase measure |
| --- | --- | --- |
| Dense geometry and culling | **GPU Meshlets** in `foreplay-render::meshlet`, with `nanite_cluster_gpu`, `nanite_virtual_stream`, and `nanite_frame_graph` for cluster, streaming, and frame-graph experiments. | Show screen-space error, stable silhouette detail, indirect draws, overdraw and peak resident bytes. Verify the selected path is active in the scene. |
| Effects | **Iguazu** (formerly Continuum; `continuum_vfx`), `gpu_particles_advanced`, `fluid_particles_gpu`, and `volumetric_fog`. | Place distinct ember, dust, mist and spray emitters with depth interaction and bounded budgets. Compare in motion as well as in stills. |
| Water | **Neptune**, with Poseidon-derived spectral IFFT and FluidFlux-style shallow water, river, and waterfall work. Oxide currently uses its bounded Neptune basin optics. | Test clear depth gradients and stable reflections at the shore. Verify whitewater and vapor originate at real contacts. A waterfall needs an authored bed, spillway, and operating water domain. |
| Lighting and materials | **Lumen Zero**, `pbr_gi`, `screen_space_gi`, atmosphere, and the engine's BVH/path-tracing tools. | Compare exposure, contact shadows, stable light and material response with and without each pass. Separate features actually active in Oxide from those demonstrated elsewhere. |
| Terrain and dressing | Start every map from `foreplay_terrain::landform::MapConfig` (dirt roads, bike trails, ledges). `foreplay-terrain` also for erosion and hydrology, `foreplay_core::sdf_caves` for volumes and surface extraction, and PCG assembly and foliage passes. | Derive materials and scatter from slope, bedrock, moisture and deposits. Use authored travel clearance to constrain terrain and decoration. |

## Build order for a shareable AAA sandbox

1. **Template and plugin workflow.** Build on the shared project settings.
   Persist one versioned plan with a scene, selected capabilities, compatible
   dependencies, input settings, renderer profile, and asset references. Studio,
   harness and native player should load the same plan. Verify create, close,
   reopen, run and export from a clean directory. Coordinate this schema with
   Claude before adding another registry.
2. **One avatar and one simulation.** Bind the existing avatar/world-query,
   perspective, water, jetpack, wingsuit and skate primitives around one
   character and one inventory. Drive land → swim/dive → return to shore →
   glide → finite-fuel jetpack → skate/grind → first-person aim → third-person
   return through normal inputs. Verify momentum, camera collision, stance,
   animation, input ownership, item state, and fuel at each transition.
3. **Co-op and export.** Add host-authoritative movement and capability
   transitions. Verify world ownership and reconnect with two clients,
   including under latency. Use real per-platform runner builds for packaged
   projects. The default desktop exporter currently emits stub launcher bytes
   for some targets. Launch the finished pack without the original project's
   mounted archive or a developer's home-directory paths.
4. **Cave shot.** Match the supplied camera at **1792 × 1008** before comparing
   detail. Develop rock in three scales. Use metre-scale SDF beds, chiseled
   decimetre edges that affect silhouettes, and normal/roughness relief for
   finer grit. Grade and cluster foreground pebbles against the walkable
   collider. Put faceted mineral clusters beside the route and check that
   their cyan fill touches nearby rock. Author a daylight opening, leaf
   occlusion, vines, and a locally bounded shaft with physical depth. Capture
   the settled view, grazing light, and a moving close-up.
   The initial dressing pass has 3,199 pebbles, 51 faceted crystals, three
   local lights and 90,490 added render triangles. The current Metal shot is
   1792 × 1008 and uses the wider gameplay camera. The foreground still needs
   larger visible relief and the tunnel needs an authored daylight opening.
5. **Cabin, forest, and water shots.** Match the other supplied views at the
   same pixel dimensions and exposure. Carry the dock's board ends, dark
   joints, weathered roughness, and structural proportions into the cabin.
   Preserve crown volume and canopy coverage across LODs. Carry bank rocks
   below the waterline, with clear nearshore depth and motion-driven foam.
   Claude's latest falls are a useful design reference for visible sheet
   breakup, rock contacts, and plunge vapor. Verify the actual shoreline and
   waterfall paths of the chosen project.
6. **Budget and content audit.** Record source resolution, physical texel
   scale, material variation, visual and collision triangles, LOD changes,
   GPU pass times, resident memory, streaming, and geometry or alpha overdraw.
   The mounted mountain rock, cliff, mossy rock, and small-rock maps sampled
   from the MST archive are 1024 × 1024. Oxide currently caps imported texture
   uploads at 512, and the new cave scree maps are 512 × 512. Measure effective
   texels per metre. Trial a 1024 hero-material tier with stable mips and a
   measured residency budget before increasing every texture.
   Compare p50 and p95 CPU/GPU time on the same route, machine, resolution,
   settings, and exposure. Capture a second platform and check the installed
   game uses only project-owned or redistributable assets.

Keep the [Convergence roadmap](ports/convergence/README.md), the
[Oxide release matrix](ports/fernbank/oxide-mst-coverage.md), and the
[environment review criteria](ports/fernbank/oxide-mst-environment-art.md)
current as each live gate passes.

## Coordinate a change across games

Use the engine hub for plugin ownership, consumer revisions, and verification
from a playable project. Keep water implementation claims on the water issue.
When preparing a capability for the full sandbox, add its `plugins/<id>.fplugin`
(tag `sandbox`) and run `fpkit scan --write`.
[Engine hub](https://github.com/xirtus/Foreplay/issues/6) ·
[Water coordination](https://github.com/xirtus/Foreplay/issues/3) ·
[Plugin catalog](PLUGINS.md)
