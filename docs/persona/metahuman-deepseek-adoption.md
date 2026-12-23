# MC Tina appearance import

Persona can display the actual Tina's authored face and body skin colors now. The native DCC intake baked both original albedo maps into the official mixed DNA 2.5/2.8 rig. The six primitive position buffers stayed byte-identical to the clay GLB. Both embedded PNGs matched the extracted source files, and the normal Persona source viewer rendered the result with two skins, two pose clips and six editable facial controls. [Native DCC workflow](metahuman-native-preview.md)

| Area | Verified output | Persona adoption |
| --- | --- | --- |
| Skin | The source decoder verified 97 textures. The Editable material contract identifies the actual character overrides and the 9 face and 11 body texture slots. | A local `persona-materials.json` binds exported PNGs by exact mesh name. Use `base_color` from `/Game/Tina/Tex/head/Head` for `head_lod0_mesh` and `/Game/Tina/Tex/Body/Body` for `body_lod0_mesh`. Texture and scene shaders still need the other authored material data. [Texture census](mhpkg-texture-findings.md) · [Material contract](mhpkg-material-contract.md) |
| Hair | The independent validator checked 281,867 source strands and 11,475,378 vertices, including all 3,380 guide strands. Round 8 also measured widths, colors and root directions. The selected MessyWavy roots lie within 0.0665 mm on average and 0.362 mm at most of the authored groom-head bind surface, with renderer strand order accounted for. | The regular Persona source viewer reads the source-pinned authored groom from Tina's portable document and renders 20,000 of the 68,005 bound curves at its preview cap. Drawing the authored groom in an ordinary Player scene remains open. [Strand bundle](mhpkg-groom-cpp-findings.md) · [Round 8](mhpkg-groom-attrs-round8.md) |
| Clothing | The independent cloth validator checked 126 blocks across three assets and six collections, covering 60,196 vertices and 106,891 render triangles. The selected tank top and shorts include stored sim arrays. | The renderer diagnostic can draw the captured render meshes. The editable character still needs the outfit's mapping from garment joints to Tina's authored skeleton, the fitted rest state and the simulation or baked-motion handoff. The casual outfit contains render arrays at four levels of detail. [Cloth payload](mhpkg-cloth-cpp-findings.md) |

## Material provenance

The two verified PNG bindings supply authored **base color**. Tina's `Tex/Body/2` is the Editable graph's `Chest_Normal` override. The package's `T_Body_SRMF` belongs to the Alina shorts dependency's baked material. It provides a verified channel contract for that material. Tina's own full-body normal and skin response need the authored slot exports or verified data from her assembled character. Iris and cornea shading, cavity, animated texture deltas, fuzz, and subsurface scattering remain outside the textured derivative. [Material contract](mhpkg-material-contract.md)

## Groom attachment handoff

Round 8 independently measured root attachment against the style's `SKM_MH_Groom_Head`. A separate Persona commandlet now exports the actual triangle, barycentrics, original strand index, bind-space triangle positions and rest offset. The saved MessyWavy export covers all 67,290 render roots and 715 guides. It reproduces the 0.066518 mm mean and 0.362233 mm maximum render offset, and reconstructs all source roots within 0.000235 mm. The dependency groom-head binding fails the strict position and UV correspondence to Tina's authored GLB. [Groom binding measurements](mhpkg-groom-attrs-round8.md) · [Attachment exporter and receipt format](../../scripts/ue_persona_groom_attachment_src/README.md)

Unreal 5.9 generated a transient UV-transfer binding from that groom head to MC Tina's actual FaceMesh. The exported attachment uses the authored target's 2,226 mesh vertices. All mapped to the Persona LOD0 head within 0.000096 mm and with identical UV coordinates. Persona's source-pinned root evaluator followed the actual Blender-sampled neck animation. 67,964 of 68,005 roots moved by more than 1 mm, with 26.8537 mm peak movement and zero measured return drift.

The `persona_bound_groom` example uses Persona's shared Hero Strand renderer to draw the verified source curves on the authored scalp. Each submitted curve starts at its exact posed root. The example rotates its source offsets between the saved and posed triangle frames, using the source per-point widths and a mean linear source color per strand. Both 768×768 Apple M5 Metal captures use the same camera. The matched hair-off controls are byte-identical.

| Draw | Curves | Source points | Posed render | Peak process memory footprint | Hair-on difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Representative subset | 17,099 | 765,496 | 3.76 s | 1.49 GB | 41,779 pixels |
| Complete MessyWavy groom | 68,005 | 3,115,191 | 5.25 s | 2.88 GB | 44,669 pixels |

The complete groom's rest and posed captures differ by 75,852 pixels. The maximum measured change in a curve's segment length or root-to-point distance was 0.000151 mm, and all submitted roots matched the evaluated scalp exactly. These are offscreen render measurements. The curves use rigid per-root transport. Guide simulation, collision and strand interpolation, iris and cornea materials, and normal Editor and Player scene integration remain open.

`scripts/prepare_persona_bound_groom_render.py` prepares the source groom and the actual neck samples from the exact textured GLB. The default is 16,384 followers. Pass `--followers 67290` for all MessyWavy curves. Preparation validates the source strand and attribute hashes, and keeps the body mesh in its authored layout after Blender verifies the neck clip leaves it stationary.

```sh
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/prepare_persona_bound_groom_render.py -- \
  path/to/tina-skin.glb path/to/messy-skin.pgbind \
  port_mounts/persona-mc-tina-groom-attachment/MessyWavy.authored.pgroot \
  /tmp/tina-bound-prepared
cargo run --offline -p foreplay-render --example persona_bound_groom -- \
  path/to/tina-skin.glb path/to/messy-skin.pgbind \
  /tmp/tina-bound-prepared /tmp/tina-bound-captures
```

## Repeat the checks

Run with new output paths to leave the existing datasets and receipts intact.

```sh
python3 -B scripts/ue_persona_groom_cpp_probe.py \
  --json /tmp/persona-review-groom.json --txt /tmp/persona-review-groom.txt \
  --manifest /tmp/persona-review-groom-manifest.json
python3 -B scripts/ue_persona_cloth_cpp_probe.py \
  --json /tmp/persona-review-cloth.json --txt /tmp/persona-review-cloth.txt \
  --manifest /tmp/persona-review-cloth-manifest.json
```
