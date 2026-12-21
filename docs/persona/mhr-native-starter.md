# MHR full-body Persona starter
**Round-33 evidence re-run:** [g3-mhr-lod1-starter-evidence.md](research/g3-mhr-lod1-starter-evidence.md) — fresh Blender cook reproduced the neutral/pose/expression numbers and byte-identical GLB/receipt digests; new test pins the counts and reopen digests.


The starter cooks the official Momentum Human Rig v1.2.2 LOD 1 FBX into a self-contained GLB. It carries the authored topology and UVs, all 126 FBX armature joints, one to four original skin influences per vertex, and all 117 MHR surface directions. Carry the included license with the asset. [Source release and license](https://github.com/facebookresearch/MHR/releases/tag/v1.2.2)

Run the cooker offline after obtaining the release's original assets.zip.

```sh
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/cook_persona_mhr_starter.py -- /path/to/assets.zip /path/to/new-starter-folder
```

The cooker checks the archive digest before it reads the LOD 1 rig and copies the license. Pick **Import Character** in Persona Sandbox and open **MHR Full Body Starter.glb**. Use **Persona Live** for face and body controls. The **Body** section contains 20 independently signed body directions and five hand directions. The **Face** section contains 20 head directions and 72 expression directions. The labeled blink, jaw, smile and cheek controls retain the same MHR shape indices already used by the Persona bust cooker. The remaining directions retain numbered labels to make their source indices easy to trace.

The asset opens at neutral. Its **Forearm flex** clip checks skinning on the original FK skeleton. Play the clip in an animation-capable GLB tool such as Blender to see the flex and return to neutral. The cooker samples the clip in the source and the reopened GLB and verifies that the hand moves while the feet remain planted. It separately checks that body shape, blink, and jaw controls deform the imported mesh.

The verified cook retained 36,874 triangles. UV splits increased the GLB vertex count from 18,439 to 19,455. Rest and mid-pose surfaces matched the source within 0.0011 mm and 0.0048 mm respectively in the Blender round trip. Those figures measure FBX-to-GLB agreement for the authored test motion. The review uses a neutral clay material and ordinary GLB skinning. The separate native MHR parameter transform, proportion-aware inverse binds, pose correctives, eye geometry, groom, wardrobe and a complete runtime pose workflow remain open.

## Secondary-motion calibration driver

The separate calibration clip samples pelvis and chest transforms at 120 Hz. It uses the fitted-shorts GLB and preserves its original rig, geometry, materials and clip. The four-second drive includes a start, stop, 40° turn and a 19.62 cm hop with a landing, then returns to exact rest. Compare the same input in Houdini, SuperPersona and Player. The fixture drives the skeleton as a rigid assembly so local deformation and garment contact can be measured separately.

```sh
blender --background --factory-startup --python-exit-code 1 \
  --python scripts/cook_persona_secondary_motion_study.py -- \
  "/path/to/MHR Full Body Starter - Studio Shorts.glb" "/path/to/new-study"
```

The cooker writes an animated GLB, a CSV of row-major glTF scene transforms in metres, and a digest receipt. [Native playback and source verification](../trajectories/notes/2026-12-21T00-09-12Z_persona_secondary_motion_driver.md)
