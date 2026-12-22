# Halloween MetaHuman verification

Halloween is a second independently authored MetaHuman fixture alongside MC Tina. The local Creator asset is `/Game/Characters/Halloween.Halloween`. Its original export contains `head.dna` and `body.dna`, both DNA 2.5. Persona reads eight head and four body LOD definitions and publishes six visible LOD0 meshes. The original export and editable Unreal asset passed their SHA-256 recheck after verification.

| Check | Halloween result |
| --- | --- |
| Neutral positions | All 63,327 visible LOD0 vertex positions matched the independent OpenRigLogic GLB byte for byte. |
| Facial deformation | At full control weight, the maximum per-vertex error against a joint-only OpenRigLogic solve was 0.000834 mm for bilateral blink, 0.000833 mm for left gaze, and 0.000962 mm for jaw open. The source rig also emits blendshape and animated-map outputs, which the comparison excludes. |
| Studio pose | The native source viewer rendered neutral front and profile, full blink, left gaze at 0.7, and jaw at 0.65. Blink and gaze changed 3,542 and 2,011 front-image pixels, respectively, by more than two RGB levels. The viewer derives its crop from the posed geometry. These captures verify visible response in Studio. |
| Neck bind and pose | Blender found 27 shared head and body joints. The largest paired neck gap was 0.001000 mm at rest and 0.000651 mm in the neck clip. The clip moved 30,294 head vertices by more than 1 mm and returned the mesh to rest. MC Tina's authored export also had 27 shared joints and a maximum posed neck gap of 0.001324 mm in the same Blender run. |
| Player | Editor exported a published revision containing jaw weight 0.65 and the neck clip. After moving the folder, Player reopened revision 0, accepted one control, two skins and two clips, and ran 72 ticks. The moved copy kept the source GLB byte for byte. A fixed-camera Metal render changed 31,501 depth pixels at 0.6 seconds and returned to the exact starting depth at 1.2 seconds. |
| Skin and authored eye textures | UE 5.9 exported four original 4096×4096 source maps from the actual Creator asset. Studio rendered the original head and body base-color PNGs through the normal GLB source viewer. The original PNG bytes, geometry, UVs, skin weights, joints and morphs passed byte comparison. The normal maps are retained for a tangent-space render check. The original DNA-only folder has no material manifest. The official Creator preview materials also produced two 2048×2048 Iris007 eye color PNGs. Persona Studio rendered all four authored colors together at neutral, full blink and left gaze at 0.7. The four embedded PNGs and the original geometry, rig and animation data passed byte comparison. |
| Groom | UE reported missing authored selections for `WI_Hair_S_LowPonytail`, `WI_Eyebrows_L_Shaded` and `WI_Eyelashes_L_SlightCurl`. The local Fab archive contains only the editable character UAsset. The selected groom assets and their bindings are needed for a source comparison. |
| Wardrobe | The captured Creator collection has no selected outfit, top or bottom. MHC_NR likewise resolved only the Character slot. The alternate skotukeda fixture has a missing `WI_DefaultGarment` and five missing grooms. A wardrobe test needs a second identity with a resolvable authored garment or a newly authored, separately identified Halloween outfit. |

## Reproduce the rig and Player checks

Use a checkout with the Persona example, native Editor and Player built. Run the same independent Blender check on both authored exports. The output folder should be new.

```sh
source_dir="$HOME/Projects/persona/metahuman/Halloween/DCC"
tina="$HOME/Projects/persona/metahuman/MC Tina - Persona Authored Import/MC Tina - Authored Body and Face.glb"
study="$(mktemp -d)"
target/debug/examples/import_metahuman_dcc "$source_dir" "$study/Halloween.glb"
"/Applications/Blender.app/Contents/MacOS/Blender" --background --factory-startup \
  --python-exit-code 1 --python scripts/verify_persona_dcc_rig.py -- "$study/Halloween.glb" "$tina"
target/debug/foreplay-editor --persona-source "$study/Halloween.glb" "$study/Neutral.png" front head
```

The local [study folder](../../port_mounts/persona-halloween-stage4/) contains the source checksums, import and Blender reports, source renders, independent neutral and posed comparisons and the relocated scene. To repeat the native Player check on that staged scene, run the following.

```sh
target/debug/foreplay-player --scene port_mounts/persona-halloween-stage4/Relocated/Scene.fscn \
  --headless --ticks 72
```

The OpenRigLogic geometry verifier used the same evidence source as the [Halloween reference study](halloween-reference.md). It writes the joint-only deformed vertices in render layout order, then compares displacements against Persona targets by source mesh and vertex order. Its generated oracle source and comparison script stay alongside the local artifacts.

## Reproduce the source skin check

The scratch [skin source probe](../../port_mounts/persona-halloween-stage4/skin-source-probe/) uses the public Creator texture data API and requires the original Halloween Unreal asset in the project. With UE 5.9, run the `PersonaSkinSource` commandlet with `-Character=/Game/Characters/Halloween.Halloween`, `-Out=NEW_DIRECTORY` and `-NullRHI`. It writes authored base color and normal maps for face and body. Copy the [material manifest](../../port_mounts/persona-halloween-stage4/SkinMaps/persona-materials.json) alongside the colors and reimport the two original DNA files against that directory. The [local comparison](../../port_mounts/persona-halloween-stage4/SkinMaps/Studio%20Color%20Comparison.json) records 33,944 pixels with a difference of more than two RGB levels between the neutral Studio clay and the textured result at the same camera and lights.

## Reproduce the authored eye check

Use the existing [Creator eye bake commandlet](../../scripts/ue_persona_eye_bake_src/README.md) with `-Character=/Game/Characters/Halloween.Halloween`. The current macOS host needed `-norhithread` so the Texture Graph could complete its initial Metal readback. The successful run evaluated the live left and right Creator preview materials. The [bake receipt](../../port_mounts/persona-halloween-stage4/EyeMaps/Unreal%20Eye%20Bake%20Receipt.txt) records the actual materials, map sizes and commandlet result.

The [combined derivative](../../port_mounts/persona-halloween-stage4/Authored%20Eyes/) binds the original face and body colors plus both baked eye colors. Its neutral, blink and gaze images use Studio's head framing. Appearance parity still needs captured Creator images at the same camera and lighting. Eye-shell and tear-line optics and the missing groom and wardrobe assets remain separate checks.

## Authored skin normal maps

The separate local **Halloween - Persona Normal Map Study** binds the two original 4096² Creator `Normal` textures to the exact head and body GLB material slots. The GLB derivative stores the glTF tangent-space convention by inverting the Creator map's green channel. A decoded-pixel comparison verified every channel. The original maps and the GLB's original binary bytes, geometry accessors, rig, clips, and eye and skin color textures were preserved.

At identical front cameras on Metal, the maps changed 11,057 pixels by more than two RGB levels in the head view and 1,437 in the full view. Of the full-view changes, 1,072 were below row 179. The top 32 background rows matched exactly in both views. The relocated Player scene loaded the pinned 100 MiB GLB with one jaw control, both skins, and both clips and ran 72 ticks of the authored neck check. These captures establish use of the authored normal data. A matched Creator comparison is still needed for material calibration. [Study project](</Users/xmacbookm5/Projects/persona/metahuman/Halloween - Persona Normal Map Study/Neutral.persona.json>) · [Native receipt](</Users/xmacbookm5/Projects/persona/metahuman/Halloween - Persona Normal Map Study/Native Verification.json>)
