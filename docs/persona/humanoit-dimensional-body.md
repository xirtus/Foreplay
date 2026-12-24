# Humanoit shoulder span and arm length in Persona

The Andreas dimensional study uses the same 56,742-vertex body, face, separate eyes, and 342-joint skeleton as the prior local clay study. Each variant stores its fitted surface, local joint transforms, inverse binds and flex clip together in ordinary glTF. Shoulder span and arm length change the neutral joint positions as well as the surface.

| Control | Verified range | Moving joints at the endpoints |
| --- | --- | --- |
| Shoulder span | −10% to +10% | Upper-arm pivot moved up to 15.59 mm and elbow/wrist pivots moved up to 17.02 mm. Each endpoint updates 264 inverse binds. |
| Arm length | −10% to +10% | Elbow pivot moved up to 26.87 mm and the wrist pivot moved up to 50.02 mm. Each endpoint updates 256 inverse binds. |

The upstream shoulder-span adjustment moves part of the portrait by up to 2.93 mm. Persona’s shoulder variants keep the rest portrait vertices and normals exact and taper the shoulder adjustment through a 35 mm template neck band. The largest intentional difference from the source adjustment inside that band was 5.77 mm. The arm-only variants follow the measured upstream geometry and retain the face and eye surfaces without the neck taper.

## Verification

The bake builds signed endpoint responses and predicts four additional Humanoit cases held out of the basis, including two combinations. It compares rest, left elbow flex, and right shoulder/elbow counterflex. All nine variants carry separate portable Persona documents pinned to their GLB bytes. The native Player implementation reopened all nine, sampled both flex poses, and returned to rest. It produced matched front and profile clay frames for neutral, +6% arm length, and the −4% shoulder / +7% arm combination.

| Native measurement | Maximum error |
| --- | ---: |
| Body shape effect compared with Humanoit, outside the preserved portrait and neck band | 0.233 mm |
| Body shape effect on held-out variants | 0.223 mm |
| Portrait and separate eyes compared with the neutral Persona view | 0.000068 mm |
| Return to rest | 0.000305 mm |
| Absolute posed surface compared with Humanoit | 6.912 mm |

The absolute pose comparison includes deformation differences already present on the neutral rig. The effect comparison subtracts the neutral posing difference. The evidence covers this one skeleton, its four-influence source skin and the measured keyframes. Dressing and fitting a different topology require separate implementation. The variants are local studies based on a user-supplied Humanoit project and a clay export.

## Edit in Persona Studio

Open the calibrated working GLB through **Open character source**. Use **Shoulder span** and **Arm length** under **Calibrated body proportions**. Each slider moves continuously from −10% to +10%. Select **Play flex** to edit during the clip. **Pause flex** and **Flex time** let you compare the fitted arms at a specific pose, and **Rest preview** returns to the static source view. The fitted rig updates in a background worker and the animation keeps its current place. Choose a new folder and select **Publish body revision** to save the adjusted rig, inverse binds and pose animation with a pinned Foreplay scene.

The basis contains the neutral and four signed endpoint samples. Studio evaluates from neutral on each edit, retaining the source portrait and permanent face morphs. The animated draft and the published scene use the Player evaluator. This path lives in Studio's source panel. In **Persona Live**, the sandbox previews the published dimensions and accepts the rig's compatible morph controls. Open the calibrated working GLB in Studio for further dimensional authoring.

The native Studio interaction check changed both sliders during flex, sought 0.50 seconds, and published the adjusted rig. The saved scene reopened at the same sample with identical positions and UVs. In the published −4% shoulder-span and +7% arm-length case, the shoulder pivots were 12.46 mm closer together and the forearms were 18.08 mm and 18.15 mm longer. The maximum difference from independently sampled Humanoit body effects outside the protected neck was 0.081 mm in flex and 0.223 mm in counterflex. [Interaction and Player verification](../trajectories/notes/2026-12-21T02-12-00Z_persona_live_dimensional_authoring.md)

```sh
FOREPLAY_PERSONA_DIMENSIONAL_STUDIO_FIXTURE="$working_glb" \
  cargo test --offline --locked -p foreplay-editor --lib \
  dimensional_studio_preview_and_publish_from_calibrated_local_source -- --nocapture
```

Prepare the local workspace once using the calibrated samples.

~~~sh
uv run --offline --with numpy python scripts/prepare-persona-dimensional-studio.py \
  "$editable_head_glb" "$saved_basis" "$new_working_glb" --mesh 2
~~~

## Publish one pair

After the endpoint samples are saved, the baker can publish continuously valued shoulder and arm percentages anywhere within the captured −10% to +10% ranges. It writes the adjusted GLB, a Persona document pinned to that GLB, a Player scene with the flex clip selected, and a receipt in a new directory. It uses the installed `super-persona` CLI for publication. Use `--verification-samples` with an independently sampled matching pair when a direct Humanoit comparison is required. If the pair has no matching sample in either directory, the receipt identifies a bounded estimate and leaves the direct comparison metrics empty.

```sh
uv run --offline --with numpy python scripts/bake-persona-dimensional-body.py \
  "$editable_head_glb" "$saved_basis" "$new_variant_dir" --mesh 2 \
  --shoulder 3.75 --arm -6.25 --character-tool "$super_persona"
```

To capture the same pair independently, use `--shoulder=3.75 --arm=-6.25` with the Humanoit sampler and a fresh sample directory, then pass that directory to the baker's `--verification-samples` option. The two routes produced the same variant GLB byte for byte. Player reopened the published scene and completed 180 ticks. Its outside-neck shape effect matched the independently evaluated Humanoit pair within 0.072 mm in the left flex and 0.214 mm in the right counterflex. The rest-to-return body positions were identical. The wrist moved about 28 mm in rest geometry, and the bake updated 264 inverse binds.

The matched clay source retains all four jaw and nose width targets, both separate eyes, the source UVs, skin weights and material records. Player applied all four face controls at rest and in the flex pose while eye positions stayed fixed. The source Andreas wardrobe is empty. An outfit bound to the changing skeleton needs a coupled fit, and this tool rejects that rig layout.

## Review a published body in motion

Open the Studio-published `Scene.fscn` in Foreplay Editor and select Andreas. In **Persona Live**, choose **Humanoit dimensional flex** under **Animation clip**, then select **Preview clip**. The scene sets that clip and the pinned character revision on publication. Shoulder span and arm length are baked into the published rig. Use the calibrated Studio sliders and publish another revision to review a different pair.

The shared Player preview API reopened the real Studio revision and the 0/0 revision from the same basis. Hardware captures use matched front and profile cameras at 0.00, 0.50, and 1.00 seconds. In the adjusted preview the shoulder pivots are 11.68 mm farther apart and the forearms are 16.14 mm and 16.21 mm shorter. The distances persist through the posed samples. At 0.50 s the body moves 157.86 mm from rest at the point of maximum motion. The measured surface differs from independently skinned GLB geometry by less than 0.00050 mm at that frame and from the calibrated CLI revision by less than 0.00063 mm.

At the 1.00 s Humanoit key, the dimensional surface effect differs by at most 0.072 mm over 3,424 shoulder vertices and 0.029 mm over 2,746 forearm vertices. The 0.50 s sample verifies GLB clip interpolation using the published joint tracks and the independently baked calibration. The upstream oracle sampled the full flex key. Portrait drift stays under 0.00016 mm and eye drift under 0.000004 mm. The preserved original mesh data includes the UVs, skin weights, two eye meshes, and all four face targets. An in-memory Persona Live jaw override moves the jaw by 3.75 mm from rest through full flex while leaving the eyes and the surface outside the portrait and neck masks exactly fixed. The published sources retain their original bytes and the body returns within 0.00026 mm after the clip.

For the executable check, link `scripts/verify-persona-dimensional-preview.rs` against the matching built Player, renderer, IR, math, image and JSON libraries. Pass the Studio scene, same-basis neutral scene, independently calibrated scene and a new output folder. It exercises the same `PersonaClipPreview` API called by Persona Live and requires hardware for the matched frames. Then run the geometry audit using the source head GLB and the same independent oracle from the dimensional study.

~~~sh
uv run --offline --with pillow --with scipy python scripts/audit-persona-dimensional-preview.py \
  "$editable_head_glb" "$neutral_glb" "$studio_glb" "$calibrated_glb" \
  "$independent_oracle" "$capture_dir"
~~~

## Reproduce

Run the sampler against the installed Humanoit evaluator and the matching neutral project. The measured installation was Humanoit commit `29ef3b4d429ff6211194d36fe369158e784d0e1c`. Set `HUMANOIT_PACKAGES_ROOT` to the installed Companion's data directory if it uses a separate package root.

```sh
mkdir "$study/samples"
node scripts/sample-persona-dimensional-body.mjs "$humanoit_install" "$source_project" "$study/samples"
uv run --offline --with numpy python scripts/bake-persona-dimensional-body.py \
  "$neutral_glb" "$study/samples" "$study/variants" --mesh 2
```

The baker requires a new output directory. It verifies the original topology and skin against the sampled project, replaces only the intended body position/normal accessors and skeleton transforms, and appends derived inverse binds and a clip. The original binary buffer remains intact in the derivative. `dimensional-body-receipt.json` records the byte hashes, joint displacement, body and portrait metrics, and clip track counts.

For a variant from the full batch, place the selected GLB next to its document and use `super-persona create-character` with the `humanoit` origin. In the scene, set `persona_document_revision = 0`, `persona_clip = "Humanoit dimensional flex"`, and `persona_clip_loop = false`. Open with the current `foreplay-player --scene "$scene" --headless --ticks 180` to exercise the pose and return. The exact-module render probe in `scripts/verify-persona-dimensional-playback.rs` additionally dumps every native position at the four time samples. Use `--render` for all selected variants and `--portrait` to exercise the four existing Andreas face targets. Compile the probe in a scratch folder beside links to Player’s `portable_persona.rs` and `portable_persona/`, using the `foreplay-player` profile's matching Cargo dependencies.
