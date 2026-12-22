# Athletic cast motion studies

The portable Foreplay project at `~/Projects/persona/Persona-Tripo-Cast/Athletic Cast Motion Studies/Persona.foreplay` opens Lean Athletic Woman and Bodybuilder Woman side by side with one looping motion study each. Each character is pinned at revision 0. The source catalog files are read-only inputs.

| Catalog character | New clip | Measured motion | Maximum sole drift | Maximum sampled edge stretch |
| --- | --- | --- | --- | --- |
| Lean Athletic Woman | Athletic planted squat | Pelvis drops 1.25% of body height, knees reach 28.06° of flexion | 0.00085% of height | 1.874× |
| Bodybuilder Woman | Athletic right reach | Wrist travels 30.59% of body height and rises 20.97% | 0 | 1.808× |

Both clips run for 2.5 seconds at 24 fps. Blender sampled 121 poses per clip, including half-frames. Both bodies and both pairs of eyes returned exactly to rest. All four gaze targets on both eyes displaced their geometry at the peak of each motion. Distances use normalized asset coordinates, with height approximately 1.0. The stretch measurement covers original mesh edges longer than 0.3% of height.

Each derivative begins with the exact source binary buffer and appends animation data. The original nodes, vertices, weights, skins, textures, materials, eyes and forearm clip remain intact. Each outfit is baked into the original skinned body primitive. Independent garment clearance requires a separate garment mesh.

The native Player loader reopened both pinned characters and sampled each selected clip. The squat moved 14,747 vertices at its peak and the reach moved 12,438. Both timed endpoints matched the opening pose.

## Reproduce the studies

Set `profile` to `lean` or `bodybuilder` and set `source` to the corresponding original `- Humanoit skin, gaze and body rig.glb` file in `~/Projects/persona/Persona-Tripo-Cast`. Use a new path for `derivative`.

```sh
blender -b --factory-startup --python-exit-code 1 \
  --python scripts/cook_persona_athletic_motion_studies.py \
  -- "$profile" "$source" "$derivative"
blender -b --factory-startup --python-exit-code 1 \
  --python scripts/verify_persona_athletic_motion_studies.py \
  -- "$profile" "$source" "$derivative"
```

The cooker checks the named catalog mesh, its 23-joint rig, the glTF forward direction, direct limb chains and their bind proportions. The shallow squat solves both knees from planted ankle anchors. The reach uses the bodybuilder's measured arm lengths and original elbow plane. The verifier checks exact source preservation before opening each derivative and playing it in Blender.
