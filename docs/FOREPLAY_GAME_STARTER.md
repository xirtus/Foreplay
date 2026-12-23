# Start a Rust game with Foreplay

> New agent? Start with the [AI field guide](ai/README.md): it lists the owning
> system for each game feature, the current pins, and the gameplay vs engine
> R&D contract. This page covers the runnable starters.

Use Foreplay Studio, the native Foreplay player, and the existing engine
systems when the project's engine is open. Keep a project's scene and
tuning in Foreplay IR. The runnable starters and gameplay references below
give a new project a tested starting point and show where integration is
still required for the all-in-one Fernbank sandbox.

## Make a playable game (start here)

```sh
cargo run -p foreplay-kit --bin fpkit -- new "My Game"
cd games/my-game && cargo run --release
```

This gives a game on Trail Island (Fernbank Island with TerrainForge land) with every system tagged `sandbox`
switched on (movement, swimming, surf, wingsuit, jetpack, skate, cars, combat,
first person, town life, Neptune water, Oxide survival, Flora, Genny, Iguazu,
RockForge, terrain) and an `AGENTS.md` that lists them. See
[MAKING_A_GAME.md](MAKING_A_GAME.md) and [PLUGINS.md](PLUGINS.md).

## Create an editable scene starter

For an editor-first scene rather than a whole game, from the Foreplay checkout, use an unused directory with an existing parent.

```sh
cargo run --locked -p foreplay-harness -- template list
cargo run --locked -p foreplay-harness -- template show sandbox
cargo run --locked -p foreplay-harness -- template new /absolute/path/MyGame
cargo run --locked -p foreplay-editor -- --gui /absolute/path/MyGame/project.foreplay
cargo run --locked -p foreplay-player -- --run-fscn-headless /absolute/path/MyGame/project.foreplay 240
```

The default `sandbox` starter copies the Coastal Temple Island scene. The
headless player exercises a camera following an authored walking route, water,
sky, and audio probes. The `combat-arena` starter copies an editable encounter
and its `FeelSpec` settings. The generator writes `main.fscn`,
`project.foreplay`, a quick start, and a narrow `AGENTS.md` for the new game.
Studio and the player open the project file and resolve the same main scene.
You can also open the scene directly while working on a single level.
Both starters opened from an external directory in Studio headless mode and
produced the same 240-tick player receipts as opening their scene files directly.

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
