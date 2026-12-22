# Local Hyper geometry, materials, widgets and audio

The [technical surface survey](surface-method.md) and this optional game mount serve different purposes. The survey retains technical metadata. The game mount reads an assembled local copy of the project and writes private render data under the ignored `port_mounts/port-archives/hyper-gamedev-suite/scene` directory. Keep this directory local. Public receipts contain counts and digests. The shipped Rust runtime has no dependency on an Unreal installation, editor, marketplace downloader, or the offline converter.

## Rebuild

Use the original assembled project directory as `HYPER_PROJECT`. The reference SQLite index, matching surface index, mounted world and survival data must already exist. Build the separate Rust utility with its own lockfile. Its direct Kraken dependency is MIT-licensed `oozextract` 0.5.7. The Cargo cache needs the versions pinned in that lockfile for offline builds.

```sh
export CARGO_TARGET_DIR="${TMPDIR:-/tmp}/foreplay-hyper-ooz"
cargo build --manifest-path scripts/ue_surface_codec/Cargo.toml --offline --locked --release -j2
codec="$CARGO_TARGET_DIR/release/foreplay-surface-codec"
python3 -B scripts/ue_surface_mesh.py --root "$HYPER_PROJECT" --codec "$codec"
python3 -B scripts/ue_surface_spline.py --write
python3 -B scripts/ue_surface_widgets.py --root "$HYPER_PROJECT" --codec "$codec"
python3 -B scripts/ue_surface_audio.py --root "$HYPER_PROJECT" --codec "$codec"
python3 -B scripts/ue_hyper_steps.py --root "$HYPER_PROJECT" --codec "$codec"
```

Add `--resume` to the mesh command to reuse SHA-matched mesh outputs from the same indexed source. It always rebuilds materials. Omit that flag after changing the converter. The base command compares against the public receipt. Use `--write-receipt` only to deliberately refresh that receipt. Repeat the spline command after changing the scene or base meshes. The widget command refreshes the widget receipt after checking all mounted image digests.

For a check with the private outputs present and no project reads, run the following from Foreplay.

```sh
cargo test --manifest-path scripts/ue_surface_codec/Cargo.toml --offline --locked --release -j2
python3 -B scripts/ue_surface_mesh_tests.py
python3 -B scripts/ue_surface_mesh.py
python3 -B scripts/ue_surface_spline.py
python3 -B scripts/ue_surface_widgets.py
python3 -B scripts/ue_surface_audio.py
python3 -B scripts/ue_hyper_steps.py
```

The hardware test is `hyper_geometry::tests::mounted_mesh_gpu`. The egui layout test is `hyper_widgets::tests::mounted_egui_navigation`. Both need their mounts and are opt-in with `--include-ignored`. The geometry test checks real pixel readback of a textured project mesh, a material override, camera and model motion, repeated frames, and a synthetic 16,384-placement scene where hiding and restoring one visible instance must change and exactly restore the output.

## What reaches the player

- [Geometry receipt](surface-mount.json). 384 eligible static meshes, 8,623,777 triangles and 1,073 draw sections from editor LOD0 source descriptions. All 384 have a UV channel. Private files preserve local centimeters, build scale, source normals, first UVs and polygon-group material bindings. Each model matrix supplies the conversion to world meters and the axis change. The renderer batches by mesh and override vector, uses the inverse-transpose normal transform and tests world bounds against six wgpu clip planes before compacting visible transforms. This handles mirrored and flat geometry and keeps the controller's original placement indices stable. The cube, plane, sphere, cylinder and cone are analytic 100 cm replacements for engine primitives.
- [Spline receipt](surface-spline.json). 1,127 components from 11 source meshes, 169,434 triangles. Cubic Hermite center, derivative and transverse frames drive deformation. UVs and section topology survive. Bounds come from actual deformed vertices. Distinct map components can share a source with different parameters. The current records all specify two endpoint positions and tangents. Degenerate frames and out-of-range custom boundaries are rejected. There are 1,516 bounds entries including the five basic shapes.
- **Surface preview.** 1,061 of 1,075 declared slots resolve locally. The others fall back to a neutral material unless the instance overrides that slot. Of 657 materials, 341 have a color multiplier, 181 a color texture, 198 a normal map, 204 a roughness value and 156 a metallic value. Categories overlap. The 170 unique texture thumbnails have a maximum dimension of 512. The preview combines explicit parameters, parent overrides and named textures upstream of base color or normal, with reconstructed tangent frames, alpha testing, directional lighting and distance haze. Arbitrary shader graphs, transparent compositing, authored light baking, virtual texture streaming and cooked LOD selection remain outside this preview.
- [Widget receipt](surface-widgets.json). The designer tree reader visits each local root once in panel slot order. It found 233 local trees and 2,036 reachable nodes. Another 38 packages have no local designer root. Three restricted subtrees were filtered. Of the 211 mounted images, 19 supply menu and slot artwork, nine supply attribute icons and 183 are additional unique item icons. Forty-four requested icon IDs were unavailable in the eligible texture set. Missing icons retain their textual labels. The launch title, button order, actions, brush IDs and settings categories come from the mounted controller and widget records. The menu uses the authored home stack and horizontal play cards. Credits use the mounted text with rich-text markup removed. The gameplay presentation maps live resources, inventory, crafting, trading and quests into an egui adaptation. It does not interpret arbitrary UMG, animation or Blueprint code. Hit tests use the same logical rectangles as the last paint. The five settings panels expose gameplay, video, audio, input and camera controls. The input panel includes fifteen live keyboard bindings. Stacked gauges use the labels, icons and linear colors from `WBP_PlayerStats_Stacked`. Its Energy component displays stamina and its Fatigue component displays rest.
- **World signs.** The active showcase contains 147 of the 149 mounted sign records. The player lays out glyphs with egui and transforms quads through the actor, component and sublevel chains. Scene depth hides lettering behind opaque surfaces. Font shapes use the local player font. The `hyper_signs` tests cover synthetic occlusion and the mounted scene.
- [Audio receipt](surface-audio.json). The base audio bank contains 18 signed 16-bit WAVs with 4,063,995 frames. Five cues link directly to their imported waves. Fourteen files require split-byte prediction reversal. The converter validates channel counts, sample rates and declared duration against each source. The signal check `hyper_audio::tests::mounted_sound` plays five seconds of the 81.4-second menu loop and a contact through the 48 kHz virtual driver. The authored introduction is nearly silent for the first 2.1 seconds. The player resamples at the output device rate, smooths the three gain controls and limits polyphony to twelve simultaneous effects plus music. Hover, confirmation, successful inventory increases, chest opening and grounded travel trigger local effects. Six walk, three jump and three landing variations come from the concrete set. Selection by travel distance and movement mode is an adaptation. The additional surface bank is specific to the footsteps exhibit. General SoundCue graph execution is outside this implementation.

## Surface walk and sound

Start at `LI_Footsteps` (1689) in Core or select **Footsteps** from the walks. The [walk](../../../crates/foreplay-player/src/hyper_play/navigation/footsteps.rs) compares wet and dry grass and crosses rock, snow, wood, shallow water, sand, cloth and a water panel in 4,157 simulation ticks. Four checkpoints verify contact selection after reload. Outside the exhibit the ordinary movement bank remains active.

* [The reader](../../../scripts/ue_hyper_steps.py) follows `AC_CH_Footsteps` to 21 SoundCues, seven surfaces times three event types. Walking and running share a bank. Sand uses four step variants. The private `scene/audio/steps` directory holds 24 signed PCM WAVs with 459,615 frames plus an index, 1,541,675 bytes in all. The offline check matches each WAV hash to the index and rechecks cue references. Running with the original project and codec independently verifies each decoded file.
* [The player](../../../crates/foreplay-player/src/hyper_play/footsteps.rs) queries the transformed bounds of 18 demo floor panels and three water panels. A separate shallow-water trigger selects water. The wet trigger layers the splash cue at the inherited 0.15 multiplier. Cloth has a mapped physical material but no assigned component wave, so it uses the ordinary movement bank. Foot position and deterministic variation stand in for animated sockets and the sound graph's random choices. Prints, particles and general material queries on arbitrary meshes remain outside this pass.
* [Live playback](../../../crates/foreplay-player/src/hyper_audio.rs) and movie export share the simulation step and mixer. The [offline PCM check](../../../crates/foreplay-player/src/hyper_steps.rs) exercises each wave, wet layering, mute and the recorded walk in memory. With the private mount available, run `cargo test --release --offline --locked --jobs 2 -p foreplay-player --bin foreplay-player mounted_footstep -- --ignored --nocapture`. No speaker output is required.

## Source boundaries

The package reader verifies each loaded source against the reference file digest and selects bulk data by its owning content ID. The utility checks the compressed-buffer header CRC, block counts, lengths, decoder output size and BLAKE3 digest. Tile-local delta prediction resets separately on each row segment. The codec runs outside the player. The independent Rust mount reader also rejects out-of-range indices, invalid section coverage, nonfinite vertex attributes and invalid image sizes. The offline checks cover all indexed meshes, images and saved bounds. The runtime checks structural validity and trusts the user's local mount for content.

The format references are `FCompressedBuffer` in `Core/Private/Compression/CompressedBuffer.cpp`, `FMeshDescription::Serialize` in `MeshDescription/Private/MeshDescription.cpp`, `FImageCoreDelta::AddSplitStridedViewsForDelta` and `DoTransform` in `ImageCore/Private/ImageCoreDelta.cpp`, and `ComputeRatioAlongSpline` and `CalcSliceTransformAtSplineOffset` in `Engine/Private/SplineMeshSceneProxyDesc.cpp`. Menu bindings follow `PC_MainMenu_GDS-C` and its `AC_PC_MainMenu_SaveSystem` instance overrides. The main designer references are `WBP_MainMenu_Main`, `WBP_MainMenu_home`, `WBP_Play_Buttons`, `WBP_Image_Button_Master`, `WBP_Attribute_Canvas`, `WBP_InventorySlot` and `WBP_CraftingWithInventory_Panel`. Audio format references are `USoundWave::FEditorAudioBulkData::GetPayload` in `Engine/Private/SoundWave.cpp` and `uewav_decode16` in `uewav.c`. No upstream bodies or assets are embedded in the tracked implementation.
