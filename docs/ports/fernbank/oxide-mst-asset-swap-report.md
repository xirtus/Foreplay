# Oxide MST cave and cabin asset swap

**2026-12-18 · Pre-production report**

The playable slice in `--oxide` / `--mst` covers **Starter Cavern and the Timber Camp & Farms cabin clearing, including the visible shore and woods**. Ship the first pass with an original stratified rock kit, a dressed SupraSurfer character, a readable timber crafting cabin, temperate woodland, and Neptune water. Judge the pass in motion from the player camera as well as in stills. The cave menu and standalone cave views in the supplied sheets show how to light and dress the shared rock kit. The older Hyper framework gallery and Fernbank Island map are outside the remake.

## What the captures show

| View | Detail to carry into the original Oxide art | First-pass check |
| --- | --- | --- |
| **Playable Starter Cavern** | Deeply layered walls, large shelves with real overhangs, slate-gray faces, and small warm pools of torchlight. Dark gaps do much of the work. The bright pile on the floor reads as one flat patch from the player camera. | Preserve a clear walkable route and a readable torch-lit destination. Break up the floor with distinct scree, damp stone, and dry gravel. Verify the close wall, ceiling and walk-out in motion. |
| **Cave reference views** | Broad ledges frame cooler foliage and shallow blue water. Warm grazing light picks out broken edges and individual stones. Grass and ferns are clustered around openings and damp pockets. | At eye height, rock has a broken silhouette, joints cast shadows, and damp faces catch restrained highlights. The pool edge shows its floor through the water. |
| **Timber Camp shoreline and woods** | The reference gets its depth from spaced trunks, pale distant crowns, layered rock banks, and water in the foreground. The current shoreline glints so uniformly that the bottom and depth change are hard to read. | Use overlapping canopy layers and a readable path from shore to camp. Transition from visible gravel in the shallows to darker deeper water. Keep glints localized and banks connected to terrain. |
| **Timber crafting cabin** | The homestead reads as a working shelter because the roof, lit doorway, external bench, fire, and plots each have a distinct silhouette. The character provides scale. | Use an original timber kit with a deep eave, legible doorway, plank edges, and sheltered work surfaces. Locate the bench, storage, and fire by sight from the approach. |

The two in-scope image sheets show Gemini's native Foreplay builds. They use extracted scene assets, Foreplay's renderer, and an earlier actor presentation that renders the figure with a pale fallback material. The woodland and cabin frames come from the separate `mst_pro` harness. Use these captures to compare iterations of the Rust build. An independent Unreal capture is required for claims about matching Hyper's original lighting, characters, materials, and behavior. The playable landing points in `--oxide` are Starter Cavern near `(26.74, 18.71, 308.95)` and Timber Camp near `(27.5, 12.6, 102)`. [Prior Oxide captures](/Users/xmacbookm5/.gemini/antigravity/brain/8f67787d-e3c5-4b7d-b1f8-5fa455e212c2/scratch) · [MST harness captures](/Users/xmacbookm5/.gemini/antigravity/brain/8470a2b2-955d-4212-b6ad-98a3381f1010/captures_mst_pro) · [Oracle evidence register](../hyper-gamedev-suite/oracle-evidence.md)

## Build order

1. **Freeze the two gameplay areas and inventory their asset dependencies.** Capture camera transforms, field of view, time of day, input replay, and frame timings in the live launcher. Walk the route and enumerate everything loaded by the two areas, including off-camera props that can become visible, craftable or harvest states, rig and clip dependencies, material overrides, icons, audio and effects. Seed the list from `world.json`, `mesh-index.json`, `materials.json`, terrain layers, and the motion manifest. The full archive has 2,749 placements and 208 distinct placed mesh IDs across three maps. Those are discovery counts. Measure the slice's own dependency closure, with a replacement, an explicitly licensed reuse, or a retired decorative slot for every row. Log the replacement's path, hash, author/source, terms, cooker and receipt alongside the Fernbank register. [Asset register](assets.md)

2. **Replace the rock silhouette and material together.** Start with one hero wall section, one fractured ledge and three boulder forms, then generate seeded size and fracture variants plus a small rubble set. Build an original broad cave envelope around Oxide's walkable floor, entrances, headroom and sight lines. Reuse Surface Nets for the continuous wall/roof shell and the Fernbank boulder generator as a starting primitive. Bias the form with oblique bedding planes, undercut strata and large fractures. Reserve mesh relief for edges, ledges and near-camera contact. Share one world-scale triplanar rock material with macro color variation, a compact tiled normal/roughness set baked from original procedural detail, and masks for damp crevices, dry faces and sparse moss. Match the material under warm fire and cool daylight before scattering variants. Widen the variety of silhouettes before adding shader octaves. Instance repeaters, cook and cache the meshes and LODs, and enable optional close-range relief only if profiling leaves room. [Surface Nets](../../../crates/foreplay-core/src/sdf_caves.rs) · [Fernbank boulder and foliage generators](../../../crates/foreplay-player/src/bin/fernbank_island/pcg_flora.rs)

3. **Prove Neptune at the bank and in the cave pool.** Carry the wgpu integration from `mst_pro` at `4ad919e` into the supported Oxide player path. That harness already snapshots opaque HDR color and depth and has separate outdoor and cave water paths. The live `--oxide` path still stages water quads. Use a bounded, depth-aware Neptune surface for inland water and the cave pool, with small capillary ripples, absorption by depth and subtle caustics on visible rock. Add the IFFT ocean only where a capture actually sees open water. Use a bank mask, local wind and shoreline geometry to keep reflections, whitewater and wetness specific to the water body. Check depth occlusion around rocks, inside bends and at low camera angles, and verify simultaneous cave and outdoor loads. Keep existing swimming, shore entry and fishing decisions tied to authoritative water levels and regions. [MST renderer](../../../../fp-engine-waterfall/crates/foreplay-player/src/bin/mst_pro.rs) · [Neptune integration](../../../../fp-engine-waterfall/crates/foreplay-render/src/neptune_plugin.rs)

4. **Dress the camp with realistic trees and a small timber kit.** Use the botanical generator for a mature pine, a younger pine and a mixed broadleaf hero tree, with seeded variation in crown shape and trunk lean. Use Fernbank's scatter, wind and shadow work as reusable implementation. Concentrate bark relief and leaf/needle clusters around the cabin approach and waterline. Build depth with mid-distance crowns and distant impostors, and use dappled shadows, restrained translucency, ferns and grass at the forest edge. Keep rooflines, doors, workstations and traversal clear with exclusion masks. For the cabin, make interchangeable wall, roof, support, step and door pieces, with a separate small prop set for the bench, fire, crates, farm and harvest nodes. Use the same wood and hardware across the kit. Keep interactable IDs, anchors, snap sockets, collision envelopes and resource states through each mesh replacement. [Botanical generator](../../../crates/foreplay-core/src/pcg_botanical_tree.rs) · [Fernbank cook and assets](assets.md)

5. **Put the dressed character into the first playable build.** Try SupraSurfer's `Casual Woman Rigged.glb` as the hero and `Athletic Man Rigged.glb` for a second participant, subject to provenance confirmation. Both inspected GLBs have one 24-joint skin and one embedded animation. Use the existing Fernbank cooker and Wayfarer rigs as integration references, and validate the chosen body in Oxide's skinned actor path. Cook a minimal original locomotion and interaction set covering idle, walk, run, turning, tool grip, gather and workbench use. Check the third-person camera, foot contact, hands, equipped items and remote pose on a second client. The island prop loader can locate the rigs and albedo, but the gameplay avatar needs the skinned rig, clips, materials and sockets. Use an already-cleared Fernbank rig for the first playable if the selected SupraSurfer donor is awaiting clearance. [Island asset candidates](../../../crates/foreplay-player/src/bin/fernbank_island/assets.rs) · [Fernbank rig cooker](../../../crates/foreplay-assets/src/fernbank_player_rig.rs)

## Keep the swap reversible

Put the replacements in an Oxide demo content profile and record stable mappings by logical slot. Switch one family at a time and log every source fallback during development. Give the strict build a direct launch into the playable slice so it can resolve its complete dependency list from the new pack with the reference archive unavailable. Include terrain inputs, collision, foliage masks, prefab data, animation, sound and effects in that check. Treat any remaining source asset in the slice as an open entry. Verify reuse terms per asset, including the character and its clips, textures and accessories. The standalone Oxide simulation currently declares MPL-2.0. The intended GPL demo and its distributable asset pack need their own explicit boundaries and notices. [Oxide manifest](../../../../oxide/Cargo.toml) · [Fernbank asset policy](README.md)

The live Oxide collider currently uses triangle data from the same mesh cache as rendering. Give the original visual assets separate authored collision proxies and compare ground height, clearance and interaction queries before switching the pack. Preserve stable spawn and save IDs, navigation clearance, snap transforms, and authoritative simulation state. Capture side-by-side replay deltas after each family lands. [Oxide archive and collision code](../../../crates/foreplay-player/src/oxide_mst_view.rs)

Test the renderer and multiplayer state on the path that will ship. The live `--oxide` view currently owns a local `OxideSim`. The sibling `mst_pro` harness exercises an in-process `MstServer` and four `MstClient` instances. Reuse that scenario for the state baseline and run the host/client smoke on the release path before claiming multiplayer acceptance. The art work can proceed against the existing scene contracts while that wiring is verified. [Live view](../../../crates/foreplay-player/src/oxide_mst_view.rs) · [Multiplayer harness](../../../../fp-engine-waterfall/crates/foreplay-player/src/bin/mst_pro.rs)

## First-pass acceptance

| Gate | Evidence |
| --- | --- |
| **Cave** | Fixed shots of the entrance, shoulder-height wall/ceiling and pool edge, plus a continuous walk to the torch-lit area. Check continuous rock at junctions, stable shadows and depth, and dry-to-wet material detail. |
| **Cabin and bank** | Matched wide forest shot, doorway/workbench shot, shore at low camera height, and a third-person walk from the shore to the bench. Check legible tree spacing, a readable cabin, a visible shallow bottom, and foliage stability in motion. |
| **Multiplayer** | Run a host and second client through spawn, cavern traversal, shore entry, gathering and cabin crafting. Compare inventory deltas, interaction/socket placement, water transitions, and save/reload digest with the baseline under the same seed and input sequence. |
| **Performance** | Capture p50/p95 CPU and GPU frame time, peak resident texture/mesh memory, draw batches and load time at fixed 1080p on the same machine. Target 60 fps with p95 at or below 16.7 ms, and report the baseline and after numbers even if the target slips. Check a lower preset for stable silhouettes and water occlusion. |
| **Pack** | All reachable slice asset rows have provenance and a cook receipt. A strict run issues zero reference-archive opens, zero missing-asset messages and zero GPU validation errors. |

Use `cargo test -p foreplay-player --bin foreplay-player oxide_mst` as the existing archive and Metal smoke gate. Extend the live launcher capture to cover the shots and strict pack check above. Use the standalone `mst_pro --capture-dir` harness to reproduce the water and material references while porting them.

For this report, the mounted inventory and reference links were checked. The standalone Oxide baseline passed `cargo test --offline --release -p oxide-mst four_player_full_survival_lifecycle_save_reload_and_delta_parity` with one test passing. The visual, pack and live host/client acceptance gates are for the implementation.

## Run the LAN slice

Build the player, start a loopback host, and open each traveler from a separate terminal.

```sh
cargo build -p foreplay-player --bin foreplay-player
target/debug/foreplay-player --oxide-host 127.0.0.1:48312
target/debug/foreplay-player --oxide-join 127.0.0.1:48312 --oxide-name Ranger
target/debug/foreplay-player --oxide-join 127.0.0.1:48312 --oxide-name Forester
```

The LAN host owns Oxide inventory, vitals, gathering, workbench queues,
supplies and crop plots. The clients use their local controllers for movement
and receive other travelers' poses over the Foreplay UDP transport. Capture
both sides of the same jump without opening windows by setting
`OXIDE_MST_CAPTURE_DIR` and running the `oxide_mst_lan_two_clients` test in
the player binary. The live fishing interface and synchronized creature combat
remain separate acceptance items.
