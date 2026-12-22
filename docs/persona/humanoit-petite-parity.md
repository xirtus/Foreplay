# Petite 01 Humanoit and Persona comparison

The supplied `Petite-01.glb` matches the Humanoit **Petite 01** built-in `asian` recipe in its `asianFitted` reference pose. All 56,742 split body and face positions and every body index match exactly. The UVs also match after the exporter packs the two horizontal source tiles into one atlas. The dated user export is the original display asset. The editable study is a newly saved upstream recipe with the installed **Shadow Blonde · Layered Waves** groom and the two stock Sand garments.

The comparison uses three matched 640 × 640 perspective cameras at the front, right profile and three-quarter angles. In each application, the cameras use the same 35° field of view, center and 3.20 m distance. The study captures rest and the same measured local 12° head rotation. The renderer lighting and material implementations differ.

The separate native pose GLB appends one head rotation track and keeps all 59,742,592 bytes of the original binary buffer as a byte-identical prefix. The clip returns to rest at two seconds. The joint transforms, cloth bind matrices, weights, UVs, image buffers and material records stay in their original GLB slots. All three 342-joint skins use the same joint order and inverse binds. The Player reopened revision 0 with those three skins and the clip, then completed 180 ticks. The matched Player capture measures 0.000637 mm maximum error at rest, 0.12941 mm error in the head-turn effect and less than 0.000045 mm return drift.

## Coverage

| Surface | Verified handoff and presentation |
| --- | --- |
| Left and right eyes | Separate cornea and iris meshes with color maps. Each retains all 1,536 triangles and follows the original head attachment during the turn. |
| Brows and lashes | Independently named geometry follows the head. Player now retains all 14,976 brow triangles and all 8,640 lash triangles. The cutout baseline retained 8,294 brow triangles. |
| Teeth and gums | Named internal mesh follows the original head attachment. |
| Shadow Blonde | The Humanoit recipe preserves the installed 20,000-strand editable source attachment. The original GLB contains 29,999-vertex hair cards that follow the head. The cutout baseline retained 18,580 hair triangles. Player now blends all 30,794 and reads the source direction map and 0.482 anisotropy strength for direct raster lighting. |
| Sand crop top and Sand track shorts | Both recipe items reopen in Humanoit. The GLB has six top sections and five shorts sections, with shared 342-joint skin and original material records. Player retains every garment triangle and all garment vertices stay fixed under the isolated head turn. |

Persona published and verified the original GLB and the recreated Humanoit archive together, then saved a byte-identical archive back to Humanoit format. The archive retains the 6,100,180-byte groom attachment and the two garment recipes. The upstream editor evaluates them in the live view. The portable model presents the exported cards and committed garment meshes. The captures verify an isolated head pose. Cloth refitting, independent eyelid/gaze controls and native evaluation of the editable groom are separate work.

## Edit imported outfit colors

Open the fitted GLB in Studio and expand **Outfit materials**. Choose the garment and its **Region**, then use the **Base color** swatch or type a six-digit sRGB hex color. **Reset color** restores the tone from the open source. **Save GLB copy** creates a separate fitted asset that can reopen in Studio or serve as the source of a pinned Persona document. A reopened copy uses its own saved color as the starting value.

Studio discovers these layers from Humanoit's authored garment snapshot IDs on the GLB scene nodes. Petite's crop top has six regions and the track shorts have five. Studio displays individually bound material slots and skips ambiguous or shared entries. Each edit changes the chosen region's glTF base-color RGB factor while retaining its alpha, texture maps, adjacent trim, fit, and skinning. The Humanoit `wardrobe.json` and its physical fit controls remain independent of this edit on the exported asset.

The native Studio test dyed the crop-top jersey through the hex field and saved it through **Save GLB copy**. The GLB has 59,742,592 identical binary bytes. Reset restored the original pixels, and reopening the copy restored the edited pixels exactly. Native Player reopened the portable scene with all three skins. In both materials, all 668,518 drawn vertices matched across 18 parts. The Metal captures showed the color change in the jersey in front and profile. [Wardrobe verification](../trajectories/notes/2026-12-21T02-27-11Z_persona_petite_outfit_base_color.md)

```sh
FOREPLAY_PETITE_WARDROBE_FIXTURE="$original_glb" \
  cargo test --offline --locked -p foreplay-editor --lib wardrobe -- --nocapture
```

## Source alpha in Player

The unified raster path draws glTF `BLEND` materials back to front in linear HDR using the source base color, vertex alpha and textures. The cards test against opaque scene depth and leave it intact. The same pass runs for blocking capture and for the GPU-resident viewport, with shared scene lights and the original triangle order within each draw. The paired GLB files retain their input hashes.

The native Persona sandbox uses the same source-alpha path for its hardware viewport. A fixture test against the original local Petite GLB kept all 30,794 hair and 14,976 brow triangles, and the signed macOS Character Preview launched into that source. The software fallback retains its triangle cutout approximation.

In the fixed profile crop from `(312, 47)` to `(365, 212)`, 6,603 pixels differ from the flat background by more than five 8-bit RGB levels, up from 6,372 in the cutout baseline. The new GPU-resident and blocking profile images match pixel for pixel. Below the hair crop, only 21 pixels differ from the cutout frame, with at most two channel levels of drift. All 18 UV arrays, both eyes and all eleven garment sections passed their geometry checks. The fitted body positions differ from the earlier probe by at most 0.000477 mm across the tested poses. The Metal alpha verifier also checks depth occlusion, back-to-front ordering and the 25% red / 50% blue result of two overlapping half-alpha cards. Rays House and anisotropic strand scattering are outside this raster comparison.

## Directional hair highlights in Player

The imported blended raster material now uses the glTF anisotropy rotation, linear RG direction and B strength, with the source texture wrapping and base-level filters. Direct lights use an anisotropic GGX specular lobe. The current packed Player vertex lacks an authored tangent slot, so the shader derives its frame from the primary UVs and the normal. All 30,794 cards have a nondegenerate UV triangle. Against the stored source tangent, the area-weighted median direction error is 4.76°, the 90th percentile is 15.06°, and handedness agrees over 99.63% of the card area. This applies to direct lighting for blended materials on primary UVs. Anisotropic environment reflections, additional UV sets, texture transforms and authored tangent interpolation are separate work. [Khronos glTF anisotropy extension](https://raw.githubusercontent.com/KhronosGroup/glTF/main/extensions/2.0/Khronos/KHR_materials_anisotropy/README.md)

The Metal comparison reopened the unmodified source and a strength-zero control with identical binary GLB chunks. The live profile changes 3,625 pixels in the hair region by up to 12 levels per RGB channel. Every pixel below row 220 remains identical in the live comparison. The source's blocking profile differs from its live profile in nine pixels across the frame, by up to eight levels. The rest, head-turn and return geometry dumps are byte-identical between both materials. Both original GLBs retain their earlier hashes. The result restores a subtle highlight shift under this lighting, and the matched Humanoit and Persona images still show different overall lighting and material responses.

## Local hairstyle availability

The pinned Humanoit catalog lists one Companion hairstyle package, **Shadow Blonde · Layered Waves**. The upstream library also lists hairstyles saved in the browser and imported from a chosen workspace. Bob Straight and Short Casual appear in the user screenshot. The inspected Persona and Humanoit folders have no separately exported copies of those two styles. The Petite face study and Tripo hair study reuse Shadow Blonde. [Pinned package catalog](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/services/content-catalog.mjs#L48-L57) · [Upstream hair-library implementation](https://github.com/azakhary/humanoit/blob/29ef3b4d429ff6211194d36fe369158e784d0e1c/src/hair-studio/library.js#L175-L201)

Two distinct styles already have openable local projects. The Offline MHR Wizard Study uses the original Sculpted Scalp Crop with 691 vertices, 1,266 triangles and 117 shape targets bound to its MHR head. The MC Tina authored groom study opens as a Persona Studio source and carries 68,005 bound MessyWavy curves, with 20,000 displayed in the existing review. Each stays with its fitted character.

## Reproduce locally

Use an installed Humanoit checkout with its existing authorized Companion package root. This comparison used Humanoit commit `29ef3b4d429ff6211194d36fe369158e784d0e1c`. The browser capture script drives an isolated Playwright QA profile with no persistent user sign-in state.

```sh
node scripts/sample-persona-petite.mjs "$humanoit_install" "$sample_dir"
uv run --offline --with numpy python scripts/bake-persona-petite-pose.py \
  "$original_glb" "$sample_dir" "$new_pose_glb"
node scripts/capture-persona-petite-humanoit.mjs \
  "$humanoit_install" "$qa_editor_url" "$chromium" "$original_glb" "$new_pose_glb" \
  "$pose_receipt" "$capture_dir"
```

Publish the recreated Humanoit recipe with the original portable GLB through `persona-humanoit publish`. Use a separate `Character.persona.json` for the posed GLB, with `persona_clip = "Petite Humanoit head turn"` and `persona_clip_loop = false`. The native capture uses the real portable Player draw path, the physical placement in the bake receipt and the same cameras as the Humanoit capture. The source GLB, recreated local archive, materials and renders are local evidence excluded from release assets.

```sh
cargo test --offline --locked -p foreplay-render --lib unified_source_alpha --jobs 2
```
