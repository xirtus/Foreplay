# MHR planted squat and reach

The motion study extends the clothed Persona MHR starter with two 2.5-second clips. The **Planted squat** uses a two-link leg solve to keep the original ankle positions and foot orientations through a shallow squat. **Right reach** uses the original shoulder, elbow, and wrist chain with a turn through the upper spine. The original **Forearm flex** stays available.

The cooker adds glTF animation channels and their buffers to a new GLB. It preserves the original binary prefix and all existing mesh, material, node, bind, morph, metadata, and animation entries. The body retains its 126-joint rig and 117 authored controls, and the original studio shorts remain a separate skinned mesh.

## Cook and verify locally

```sh
blender -b --factory-startup --python-exit-code 1 \
  --python scripts/cook_persona_mhr_motion_studies.py -- \
  "/path/to/MHR Full Body Starter - Studio Shorts.glb" "/path/to/new-motion-study.glb"

blender -b --factory-startup --python-exit-code 1 \
  --python scripts/verify_persona_mhr_motion_studies.py -- \
  "/path/to/MHR Full Body Starter - Studio Shorts.glb" "/path/to/new-motion-study.glb"
```

In a pinned Foreplay scene, set `persona_clip` to `Planted squat` or `Right reach`. The clips have linear glTF TRS keys at 24 fps. Set `persona_clip_loop` to `true` for repeated playback.

## Local verification

Blender tested all frames and half-frames, 121 poses per clip. Clearance is the minimum signed distance from a sampled shorts vertex to the evaluated body surface.

| Measure | Planted squat | Right reach |
| --- | ---: | ---: |
| Pelvis drop | 105.00 mm | 0 mm |
| Peak knee bend | 58.44° | 2.57° |
| Peak right wrist excursion | 157.54 mm | 608.66 mm |
| Maximum ankle drift | 0.117 mm | 0 mm |
| Maximum sole drift | 1.076 mm | 0 mm |
| Minimum sampled shorts clearance | 2.567 mm | 4.926 mm |
| Body and garment drift at the last frame | 0 mm | 0 mm |

Both shorts tests kept every sampled vertex above the body surface. Left blink, right blink, and jaw drop each deformed the same rig at the reach peak. This receipt covers the original studio shorts in these two motions.

Foreplay Player reopened both published scenes with the same source skin and all three clips. At the peak, the Player sampler measured 22,443 moved vertices for **Planted squat** and 14,627 for **Right reach**. Both last frames matched the corresponding rest pose.
