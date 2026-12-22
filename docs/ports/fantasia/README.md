# Fantasia native Foreplay port

Fantasia’s full release target is a native, playable fantasy campaign built around climbing and walking on trees, flying through the canopy, grinding vines, entering living settlements, and adventuring with Aster. Use the browser version as the visual and behavior reference. Match the recognizable Boughward forms, scale, cast, and route feel before pursuing realism or changing its art direction. [Port assessment](../../design/fantasia-foreplay-port-assessment.md) · [Architecture report](../../design/fantasia-procedural-architecture-report.md)

## Production gates

| Wave | Native deliverable | Exit evidence |
| --- | --- | --- |
| 1 · Boughward pilot | Two inhabited trees with furnished houses, walkable boughs, fairy flight, a windway, curved vine grind, and a second-house landing. One route objective, saveable achievement and the first wrist astrolabe. | Interactive run, fixed-input replay through every transition, actual rendered captures, window presentation and relief from missed landings. Separate render, topology and locomotion checks. |
| 2 · Boughward parity and tools | Match the source’s megatrunk profiles, layered needle sprays, deep curving boughs, wood-hugging vines, stepped decks and roundhouse shapes. Author redwoods, roots and vines with live branch/rail/support bindings, moved anchors, a roof and room plan, and foliage clearances in saved IR. | Capture the same Boughward approaches in both games and verify height, trunk taper and branching envelopes, route and vine curvature, home silhouette and windows, Tinkerbell’s poses, and leaf cover. Edit a branch, grind and house entrance, undo and redo, reopen in Studio, and retain valid attachments in the game. |
| 3 · A complete Elderwood chapter | Add Aster on the ground and in flight, mount handoffs, the full wrist astrolabe and atlas, quest dialogue and encounters, progression, recoverable camps, canopy fauna and weather, soundtrack, accessibility and controller rebinding. Use Oxide’s action and ownership patterns with Fantasia-specific fairytale combat. | Complete the chapter from a fresh profile with a controller or keyboard. Validate reload into a safe anchor, retries, animation handoffs, enemy readability, battle pacing, party state, input and audio. |
| 4 · Remaining world and campaign | Inventory the original quest graph, cast, settlements, regions, caves, ecology, movement, tools and narrative outcomes. Build the root-to-crown Elderwood and adjoining campaign spaces in matching release groups. Recreate or clear remaining art and sound. Add scenery, lighting, water, aerial FX, endgame and replay value with Foreplay systems. | All base-campaign quests, regions and optional gameplay pass their completion paths. A first-time playthrough reaches credits and retains earned state. Planned source expansions have their own annotated status. |
| 5 · Release | Target macOS and then validate Windows, Linux and Steam Deck. Keep the browser build as a live comparison. Reduce load and render cost, improve visual and animation quality, and package a standalone distributable with required asset notices and no local paths. | Two independent feature-matrix audits, regression fixes and reruns. Manual and replay acceptance on representative hardware. Matched-route frame time, tail latency, RAM, VRAM, load time and visual capture comparisons across browser and native. |

The [feature matrix](FEATURE_MATRIX.md) tracks live, partial and queued work. A source mechanic, headless engine component, or proposal earns native coverage when the player can reach and use it through the game’s entry point. Improvements to Rainline, Flora, or Oxide-compatible seams should receive their own focused regressions and their own live consumer evidence where available.

## Shared systems

- **One native game state.** Push input, save and quest commands through the fixed-tick game. Share terrain, support and wind queries across fairy, mount, objects and foliage. Keep render interpolation and camera comfort independent of authoritative state. Adapt shared Foreplay movement and Oxide combat incrementally at stable boundaries, with Fantasia’s own speeds and animation profiles.
- **One plant and architectural plan.** Save growth recipes, attachment coordinates and authored room programs in Foreplay IR. A posed branch supplies render and support queries. One curved vine provides the visible plant, grab surface, rail and departure frame. A house plan makes the openings, colliders, trim, furniture and lights. Keep usable sections resident during occupied transitions.
- **Visual and cost upgrades with a live receipt.** After visual parity, use Rainline’s bark, wind, water and weather work where they fit. Make the real scene prove new lighting, contact, foliage, geometry LOD and audio. Run a repeatable first-person route and identical fixed cameras before claiming native performance or art gains.
- **Content and identity.** Follow the original game’s own materials, art and intake records. Research borrowed behavior and note exact provenance. Use original or cleared meshes, cast, animation, sound, textures and UI in the shipped game. Keep original preview and performance captures distinct from native evidence.

## Pilot invocation

```sh
cargo run --locked -p foreplay-player --bin fantasia
cargo run --locked -p foreplay-player --bin fantasia -- --assets /path/to/fantasia/public/assets
cargo run --locked -p foreplay-player --bin fantasia -- --verify
cargo run --locked -p foreplay-player --bin fantasia -- --capture /tmp/fantasia-captures
cargo run --locked -p foreplay-player --bin fantasia -- --compare-bark /tmp/fantasia-bark
cargo run --locked -p foreplay-player --bin fantasia -- --bark-scan --capture /tmp/fantasia-scan-captures
```

The editable project profile is [Fantasia Boughward](../../../templates/fantasia-boughward/project.foreplay). The pilot reads scene lighting, camera, inputs and constrained route dimensions. `--project` selects another Foreplay scene profile. Per-branch and room authoring controls in Studio are part of Wave 2.

`--assets` mounts a local copy of Fantasia’s source assets. The runner can discover the sibling development checkout on this machine. Third-person view uses the original authored fairy asset when available. The runner starts in first person when the asset is unavailable. `V` changes the view when a fairy has loaded. The preview reads the supplied asset locally. Track distribution rights separately from local play. [Source intake](../../../../../j3games/fantasia/docs/source-intake.json)

## Boughward visual parity

The two-house route is the gameplay fixture. The standalone game’s default Boughward is much larger. Sampling the source plan at seed 0 produced eight inhabited trunks, forty primary streets and 79 houses. Its arrival bough is about 126 m long, swings about 11 m off the chord between its ends, has a radius around 3.8–4.5 m and reaches the player at roughly 704 m altitude. Huts sit on side forks with about 11 m decks. The silhouettes in the reference explain why the first straight pilot looked different even with flight and grinding working. [Live visual oracle and concept targets](VISUAL_ORACLE.md) · [Source layout and reproducible measurements](PARITY_RECEIPTS.md)

| Reference shot | Match before claiming parity |
| --- | --- |
| Arrival on bark | Thick sinuous main branch, legible trunk continuation above and below, large tilted interlocking forks and nearby needle sprays. The route curves through deep green occlusion and opens into glimpses across several heights. |
| Neighboring docks | Small window-lit huts on round, branch-backed decks. Bowed wall bays, broad overhangs, scalloped courses, climbing foliage and pink flowers distinguish the inhabited parts from the trunks. |
| Vine and branch passage | Narrow ivy follows the actual wood surface, with paired edge vines, intermediate wrapping strands, sag and approach cues. Keep the safe rideable radius physically distinct from its foliage, but visually coherent with all strands. |
| Flight and landing | Observe continuous fairy silhouette, wingbeat poses, banking, braking and the final head clearance against the authored fairy and the source house thresholds. Capture three-quarter and reverse angles as well as the forward route. |

## Review routine

After integration, ask the traversal reviewer to break the route with off-center grabs, aborted flights, under-branch transfers and interrupted input. Ask the environment reviewer to look for impossible furniture paths, invisible blockers, missing ground under the landing, render gaps and weak silhouettes. Ask the feature reviewer to walk the full source matrix, exercise saved and new journeys, and identify inaccessible or unimplemented menus. Close reproducible issues in their owning module. Tag remaining features with a release wave and acceptance check. Re-run the route, tests, native smoke and capture after the last repair. A pilot pass is recorded at pilot scope. The full-game gate also requires a campaign playthrough, the completed feature matrix and the measured comparison.
