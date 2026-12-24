# Native reference-character preview

Open **Inspect source** in Persona Sandbox and choose a commercial DCC export folder or ZIP containing `head.dna` and `body.dna` together. An available indexed pair can also open directly from a local `.mhpkg`. Those DNA members can belong to packaged dependencies. Use an export of the actual character from its authoring tool for a verified assembly. Persona reads ZIP members in memory without unpacking a project folder. The LOD0 preview uses the source positions, UVs, normals and evaluated face joints. Blink, jaw and gaze use baked deformation targets. Head components share the same target weights, so the eye and lid surfaces move together.

Use **Save GLB copy** to save the current facial weights to a new file. Place the saved file from **Import Character** in the sandbox or move it into a configured character library. A saved GLB provides the same named controls through the sandbox UI, OSC and MCP. The GLB keeps the neutral source geometry, the original head and body skin weights, joint names, joint parentage, and neutral bind transforms. On characters with a `lowerarm_l` joint, select **Persona forearm check** in **Player clip** to exercise the body skin in a published scene. The bundled clip checks the binding by bending the forearm and returning it to the original pose.

Persona reuses corresponding head and body joint nodes when their neutral binds and upstream parents agree. Use **Persona neck check** in **Player clip** to exercise the shared neck chain. If binds disagree, Persona reports the mismatch and keeps the rigs separate. Live RigLogic/RBF solving, authored face blend shapes, higher LOD playback, and assembly of grooms and garments remain open. Export folders missing one of the DNA streams retain their inspection report.

## Export the authored character from a commercial DCC host

Use the character authoring tool's **DCC Export**. For a local rig-only export, run the repository helper in the commercial DCC host (version 5.9). It opens the named editable character and writes the official head/body DNA into a new folder with the filenames Persona expects. It requires an existing face rig. The helper calls the local export library and saves no vendor-owned assets. [Export documentation](https://dev.epicgames.com/documentation/metahuman/metahuman-creator-export-tool-in-unreal-engine) · [Scripting documentation](https://dev.epicgames.com/documentation/metahuman/python-scripting-for-metahuman-creator)

```sh
PERSONA_UE_CHARACTER=/Game/Tina/MC_Tina.MC_Tina \
PERSONA_UE_DNA_OUTPUT=/tmp/tina-persona-dna \
  /path/to/UnrealEditor-Cmd /path/to/Project.uproject -run=pythonscript \
  -script="$PWD/scripts/ue_export_persona_dna.py" -unattended -nop4 -NullRHI -NoAnalytics
```

## Optional texture bindings

Put PNG maps under the DCC folder and create `persona-materials.json`. Bind each map to the exact LOD0 mesh name listed by the importer. The normal map should use the glTF tangent convention. When exporting a packed material map for this adapter, supply glTF metallic/roughness channels. A source SRMF texture should first go through its explicit channel conversion. This path does not reconstruct source material graphs.

```json
{
  "meshes": {
    "head_lod0_mesh": {
      "base_color": "maps/head-albedo.png",
      "normal": "maps/head-normal.png"
    },
    "body_lod0_mesh": {
      "base_color": "maps/body-albedo.png",
      "normal": "maps/body-normal.png",
      "metallic_roughness": "maps/body-metallic-roughness.png"
    }
  }
}
```

Lashes require a base-color alpha map and an explicit `alpha_cutoff` in the manifest. The preview reports omitted eye-shell, eyelid edge and saliva passes, which need the upstream transmission and overlay shaders. A direct package view exposes the available DNA with a clay material. Use separate exported PNGs for a material preview.

## Command-line checks

```sh
cargo run --offline -p foreplay-persona --example import_metahuman_dcc -- path/to/DCC /tmp/character-preview.glb
cargo run --offline -p foreplay-persona --example import_metahuman_dcc -- path/to/DCC.zip /tmp/character-zip-preview.glb
cargo run --offline -p foreplay-persona --example import_metahuman_dcc -- path/to/character.mhpkg /tmp/package-preview.glb
cargo run --offline -p foreplay-persona --example import_metahuman_dcc -- path/to/head.dna path/to/body.dna path/to/maps /tmp/character-with-maps.glb

cargo run --offline -p foreplay-editor --bin foreplay-editor -- --persona-source path/to/DCC /tmp/character-front.png front head
FOREPLAY_METAHUMAN_DCC_FIXTURE=path/to/DCC FOREPLAY_METAHUMAN_DCC_OUTPUT=/tmp/character-jaw.glb \
  cargo test --offline -p foreplay-editor --lib native_metahuman_dcc_previews_and_saves_facial_targets -- --ignored

blender --background --factory-startup --python-exit-code 1 \
  --python scripts/verify_persona_dcc_rig.py -- /tmp/character-preview.glb /tmp/package-preview.glb
```

## Verified fixtures

- The Halloween DCC export imported as DNA 2.5. Every visible LOD0 position matched the OpenRigLogic neutral export exactly, and all six authored facial targets had nonzero displacement. The standard Persona source viewer rendered the resulting GLB.
- A deflated ZIP of the same Halloween pair produced a byte-identical GLB. An archive with a parent-directory entry was rejected without writing an output file.
- The MC Tina package imported as DNA 2.8 from its stored head/body assets. The same pair with a separate material manifest embedded four exported PNGs. The two Tina previews use identical position buffers and facial targets. Persona rendered the clay and textured results.
- The skinned Halloween and Tina GLBs each carry 870 head joints, 342 body joints and up to 12 weights per vertex. Blender independently loaded both skeletons and checked normalized weights, bind reconstruction, and the forearm clip. Halloween moved 7,061 body vertices by more than 1 mm, and Tina moved 7,055. Both returned to rest within 0.01 mm. Persona's source viewer rendered both skinned GLBs and listed all six facial controls.
- Editor exported both characters as a portable scene. Player loaded Halloween at revision 1 with jaw weight 0.41 and Tina at revision 0. The native Metal renderer sampled the published clip at rest and at 0.6 s with a fixed camera. Halloween changed 1,746 depth pixels, and Tina changed 1,608. Both returned to the starting geometry at 1.2 s.
- Package inspection resolved the two stored DNA assets under the Fab shorts dependency. The shared Archetype head and Alina body each have a 92-vertex neck boundary, separated by up to 132.174 mm. The official 5.9 export of the actual MC Tina asset produced a head in DNA 2.5 and a body in DNA 2.8. The 92-vertex neck boundaries agree within 0.002 mm in both the original neutral geometry and the posed Blender check. The export shares 27 binds with the body, matching Halloween's verified DCC pair. Blender's neck clip moved 30,270 Tina head vertices and 30,294 Halloween head vertices by more than 1 mm. The authored Tina head includes 782 native blend shape channels. Persona's clay preview uses the joint-driven part of its six facial controls.
- The fixed-camera Metal comparison used two Player characters published and relocated by Editor. The authored neck clip moved 30,160 Player vertices and changed 25,562 depth pixels. At rest, the authored and dependency previews differed in 127,291 depth pixels. The authored head reaches 1.687410 m, within 4.25 mm of the captured reference-character face bounds. [Reference capture](mhpkg-ue-reference.md)
- The current preview omits the reference character's eye shader and head/body material blending. Final texture, groom, outfit, and rendered appearance parity remain separate acceptance gates.
