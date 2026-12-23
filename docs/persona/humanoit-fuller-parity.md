# Fuller identities in Humanoit and Persona

Old Fat Lady and Fat Man use the distinct physiques and faces from the supplied Tripo models. The Studio handoffs pair each existing Humanoit project with its corresponding eye-adapted GLB. The Humanoit projects use fitted body and face attachments on Humanoit's template. The portable GLBs use the original Tripo rig and surface with localized eye adaptation. Each source opened from a separate copy with its original bytes intact.

The comparison uses 640 × 640 front, right profile and three-quarter perspectives with the same 35° field of view, 3.20 m distance and 0.89 m center height. The fitter and the portable viewer place the characters at 1.63 m and 1.78 m. The sheets show the Humanoit recipe, the portable GLB in the Humanoit renderer and the same GLB in native Metal Player. The lighting and material presentation differ across renderers.

## Geometry and rig

| Verified property | Old Fat Lady | Fat Man |
| --- | ---: | ---: |
| Original positions, normals, UVs and skin influences retained exactly | 13,770 | 14,036 |
| Original triangle triples retained exactly | 22,255 of 22,583 | 23,367 of 23,978 |
| Removed triangles in the eye region | 328 | 611 |
| Original joint transforms and inverse binds retained exactly | 87 | 87 |
| Separate adapted Humanoit eye joints | 2 | 2 |
| Maximum surface movement in the 12° head turn | 26.49 mm | 33.46 mm |
| Maximum movement below the head or drift after pose return | 0 mm | 0 mm |

The unaffected original points cover the body and face. Changes to the index stream are confined to triangles around the eyes, where the adapted GLBs also add vertices. The two eye surfaces travel with the head and retain four named gaze controls. This study renders centered gaze through the head turn. Eyelid closure remains a separate check.

Each cast file preserves its original 4,096 × 4,096 Tripo color map exactly. The skin study changes the normal and roughness maps. Both originals have a single body primitive and material with clothing contours and color baked into the surface. Dedicated garment assets and per-pixel face and clothing masks are missing from these handoffs, so there is no basis to claim exact preservation of garment roughness and normals. The original Humanoit archives contain body and face attachments and no separate clothing or groom attachments.

The supplied projects have an A-pose and empty authored joint-angle, body-detail and facial-expression settings. The comparison adds a new 12° head-turn clip to each portable GLB by appending a quaternion timeline. The clip preserves the cast geometry, materials, eye controls and bind data, and returns to rest at two seconds. The upstream check applies the equivalent measured angle in the recipe and samples the same authored quaternion from the shared GLB. Player opened one skin and one animation per scene and advanced 180 normal headless ticks. The hardware capture also rendered a return frame at 240 ticks. Independent skinning from the stored weights and inverse binds verified the original body remained still below the head and measured an exact return.

## Packed roughness and metalness in Player

The original matched sheets show an overly metallic finish in Player. Each GLB supplies blue-channel metalness in its packed metallic-roughness texture and uses the glTF default factor of 1. The original and adapted Old Fat Lady maps have a blue range of 0–111 out of 255, and Fat Man uses 0–212. The renderer used green for roughness and applied full metalness from the factor alone. An isolated zero-factor control changed 58,631 and 82,519 pixels by more than five RGB levels in the front frames, showing how much that material response affected the casts. [glTF 2.0 metallic-roughness texture](https://registry.khronos.org/glTF/specs/2.0/glTF-2.0.html#metallic-roughness-material)

The unified G-buffer and transparent raster shaders now sample both packed channels and multiply them by their respective draw factors. The Player and hardware sandbox importers opt in for the source metallic-roughness map on the primary UVs. Ordinary roughness-only maps keep their former scalar metalness, and missing maps use a white channel in both slots. The dedicated Persona skin preview still converts its source to SRMF for its separate shader.

Four renderer tests passed, including independent G and B response in both opaque and blended draws, unchanged legacy and empty-map behavior, blend ordering and anisotropy. A second Metal capture used the current Player GLB loader and the rebuilt shared renderer. It compared each unmodified source to a scratch copy with B set to white and identical R, G and A channels. All 12 rest and head-turn comparisons retained identical draw geometry and depth. In the rest front view, preserving source metalness changed 58,978 pixels on Old Fat Lady and 83,189 on Fat Man by more than five RGB levels. The local comparison folder contains the corrected views and GPU receipt.

## Reproduce locally

Use the installed Humanoit QA checkout and the local authorized asset folder with the original `tribo` files, `humanoit/Tripo-Body-Studies/Fuller-Cast` archives, and `Persona-Tripo-Cast` derivatives. The prep script creates a new output folder, uses `persona-humanoit publish` to open the archive with the existing GLB, and creates a separate portable scene with the head-turn clip. It writes source hashes, original surface and binding checks, and pose measurements to `Source receipt.json`.

```sh
uv run --offline --with pillow --with scipy python scripts/prepare-persona-fuller-comparison.py \
  "$persona_assets" target/debug/persona-humanoit target/debug/super-persona "$new_dir"
node scripts/capture-persona-fuller-humanoit.mjs \
  "$humanoit_install" "$qa_editor_url" "$chromium" "$new_dir"
for name in 'Old Fat Lady' 'Fat Man'; do
  target/debug/foreplay-player --scene "$new_dir/$name/Scene.fscn" --headless --ticks 180
done
```

The local Humanoit capture runs in an isolated Chromium QA session. It reads the original archive through the Humanoit project reader and uses the renderer's own camera and capture API.

Build the Rust capture probe against one complete Cargo build of `foreplay-player` by linking its matching `foreplay_player`, `foreplay_ir`, `bevy_math`, `image`, and `serde_json` rlibs from `target/debug/deps`. Run the resulting executable with the same comparison directory. The probe uses Player's public scene hydration, normal ticking and offscreen HDR render API, and requires hardware rendering. This run used the available Player library build with fingerprint `64161aab283e1118`. Neither fixture uses the newer optional secondary-motion fields.

The review sheets, individual frames and scene folders are local QA artifacts under `~/Projects/persona/Fuller Identity Comparison`. The asset files are excluded from release packages.
