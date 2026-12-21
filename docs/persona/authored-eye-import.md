# Authored eye maps in Persona Studio

The DCC import preserves the left and right eyeball meshes, UVs, skin weights, and facial targets. A GLB with eye material extras `personaEye: true` uses the Studio imported eye pass. This path samples the supplied map through each eyeball’s existing UV coordinates and adds depth-tested corneal highlights using the Studio lighting. It preserves the original face, body, and animation payload.

Use the eye color PNGs from the relevant local Creator export. If one official `Eyes_Color.png` covers both eyes, pass it in both color positions. Optional normal PNGs must already use the same eyeball UV layout.

```sh
python3 -B scripts/attach_persona_dcc_eyes.py \
  "$source/Character.glb" "$left_eye_png" "$right_eye_png" "$new_study" \
  --groom "$source/groom/Roots.pgbind" "$source/groom/Curves.pgdraw"

cargo run --offline -p super-persona --example attach_authored_groom -- \
  "$new_study/Character.persona.json" "$new_study/Character.glb" \
  "$new_study/groom/Roots.pgbind" "$new_study/groom/Curves.pgdraw"

cargo run --offline -p foreplay-editor --bin foreplay-editor -- \
  --persona-source "$new_study/Character.persona.json" "$new_study/Front.png" front head
```

Omit `--groom` for a GLB without an authored groom, and open the resulting GLB directly. The script writes a new folder. It appends base color and optional normal maps, leaves all original buffer bytes in place, and records both GLB digests. With `--groom`, it checks each old source fingerprint and updates only the fingerprint field of the two copied sidecars. Persona’s attachment and curve decoders still validate the copied payloads when opening the new character. [Portable authored groom workflow](authored-groom-documents.md)

Tina’s Creator look selects Iris006 on both eyes and includes distinct pupil, cornea, sclera, and limbal settings. Local UE 5.9 exported its Iris006 mask and normal, the iris color picker, sclera textures, the eye-edge masks, and lacrimal normals. The authoring template also uses a separate lacrimal material slot. The ordinary Studio eye pass currently supports the eyeball color, compatible normal maps, and corneal highlights. A refractive lacrimal layer requires its authored geometry and an equivalent transparent material path. [Tina look settings](mhpkg-look-import.md)

An MC Tina review used the real Iris006 and sclera texture inputs with a Persona approximation of their Creator layer settings. The ordinary `--persona-source` route rendered neutral front and profile, left gaze at 0.7, and bilateral blink at 1.0. In the front eye band, the gaze and blink captures differed from neutral in 4,197 and 4,500 pixels, respectively, at a threshold of two RGB levels. The original position, UV, rig, morph, and animation buffer bytes matched exactly, as did every groom byte after the source fingerprint.

UE 5.9’s Texture Graph commandlet path also needs `TextureGraph.AllowCommandlets=1` under `[ConsoleVariables]` in the scratch project’s `DefaultEngine.ini`. The first eye bake had a rendering RHI but lacked this opt-in. The editor module existed while its texture export subsystem remained uninitialized. The subsequent “Texture Graph not selected” message originated from the failed initialization before the task adopted the loaded graph. A native commandlet can check the public Texture Graph update and run state before loading the character.

With commandlet mode enabled, UE 5.9 evaluated Tina’s live left and right Creator eye materials through the installed DCC graph and exported two 2048×2048 base-color maps. The native commandlet exited successfully and the ordinary Studio source viewer rendered the resulting character document. This exact-color derivative is separate from the earlier source-map approximation. Persona supplies the corneal lighting for the resulting display. [Reproducible UE eye-bake commandlet](../../scripts/ue_persona_eye_bake_src/README.md)

The local lacrimal source study records 276 authored eye-edge vertices and 552 eye-shell vertices. Its 21 weighted joints matched the existing Studio head skin names and ordering. The underlying 24,408 head layout vertices matched the fitted GLB within 0.000527 mm. The tear-line moved by up to 12.443 mm on the authored full blink and 1.516 mm on the 0.7 left gaze. The prep payload carries polygon topology, UVs, skin influence weights, and three pose samples alongside the authentic eye-edge masks and lacrimal normals.

## Studio optical layers

The lacrimal adapter appends Tina’s eye-edge and eye-shell primitives to the existing official-color GLB. It validates the authored head positions and joint identities before appending all six facial targets and both vertex influence sets. The original byte buffer and all original material assignments, including the iris pigments, remain exact. The same groom is pinned to the derivative.

The wet edge uses its authored UV fade, 0.015 maximum opacity, 0.22 roughness, and tiled normal detail. The shell uses the reflected material’s UV shadow attenuation. Persona Studio draws both through its depth-tested alpha-over path. The shell’s live scene-color sampling and the tear-line’s camera-relative offset remain separate rendering work. The portable approximation uses the original eyelid geometry and visible highlights without adding a separate refraction shader.

Against the official-color baseline at the same cameras, the layers changed 689 pixels in the front view and 52 in profile. Each change was inside the eye bounds. The isolated wet edge brightened 368 RGB channels in front and 12 in profile, with no darkened channels. Full blink covered both pupil regions. The fronts differed at six corner pixels with at most three RGB levels of change and the profile pair matched byte for byte at the pixel level. The gaze control continued to draw the two transparent layers over the authored moving eye parts.

Use the pose data and prepared opacity maps from the local lacrimal study with the official-color starting document.

```sh
python3 -B scripts/attach_persona_lacrimal.py \
  "$official/Character.glb" "$inputs/Lacrimal All Authored Shapes.json" \
  "$inputs/Lacrimal Source Opacity.png" "$inputs/Eyeshell UV Shadow.png" \
  "$new_study" --edge-normal "$inputs/Lacrimal Tiled Normal.png" \
  --surface-map "$inputs/Neutral Roughness Map.png" \
  --groom "$official/groom/Roots.pgbind" "$official/groom/Curves.pgdraw"
```

Create the portable `.persona.json` with `attach_authored_groom` as shown above. Open the new document through Studio’s existing source entry point.
