# 2026-12-20T22:04:47Z_persona_tina_iris006_eye_study

- **Timestamp:** `2026-12-20T22:04:47Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-asset-import`
- **Verifier:** `PASS` via `target/debug/foreplay-editor --persona-source on source-driven-preview/Tina - Neutral.persona.json (front and profile), Tina - Gaze Left.persona.json (front), and Tina - Blink.persona.json (front), plus explicit glTF and groom byte comparison and Studio Eye Pose Receipt.json` (repaired=False)

## Task
Integrate authenticated local Tina eye materials into the ordinary Persona Studio import route while retaining the original GLB geometry, controls, and groom.

## Context
Installed authorized UE 5.9 MetaHuman Character content, user-owned local MC Tina reference, native Foreplay Editor Metal.

## Trajectory
### Turn 1
**Action:**
```
Read the reflected Tina Creator look and inspect the local installed official DCC eye map names and Iris006, cornea and lacrimal asset slots.
```
**Observation:**
```
Both eyes specify Iris006, same tint/iris parameters and independently stored pupil/cornea/sclera values. Official material parameter inputs resolve the F iris masks and separate eyeEdge optical layer.
```

### Turn 2
**Action:**
```
Run UnrealEditor-Cmd /tmp/persona-tina-authored-eyes.rrq3iB/RawProbe/RawProbe.uproject -run=pythonscript -Script=/tmp/persona-tina-authored-eyes.rrq3iB/raw_texture_export.py -NullRHI -unattended -nosplash -nop4 -stdout -FullStdOutLogOutput -DDC-ForceMemoryCache.
```
**Observation:**
```
Nine installed eye resources exported through official TextureExporterPNG, including F iris mask and normal, the color picker, sclera diffuse/normal, eye-edge masks and tears normal.
```

### Turn 3
**Action:**
```
Implement scripts/attach_persona_dcc_eyes.py. Adapt the real source maps under current documented optics and form a derivative with two Persona eye materials and preserved hair pair. Verify original glTF JSON mesh/skin/animation and every binary view as well as the groom contents after the source pin.
```
**Observation:**
```
All old materials and all channel payloads matched exactly outside the two eye material assignments. Original binary buffer byte prefix is identical. Both new groom source pins match the output GLB and all remaining groom payload bytes are identical.
```

### Turn 4
**Action:**
```
Generate three pinned CharacterDocument variants using /tmp/persona-tina-authored-eyes.rrq3iB/pose-docs. Run target/debug/foreplay-editor --persona-source for front neutral, profile neutral, front left gaze and front blink.
```
**Observation:**
```
All four native commands rendered. Neutral, 0.7 authored left gaze and full authored blink preserve 68,005 packaged groom curves and six DCC-derived facial controls.
```

### Turn 5
**Action:**
```
Compare rendered eye-band RGB and track dark pupil centroids from the same neutral/gaze/blink review.
```
**Observation:**
```
4,197 and 4,500 eye-band pixels changed in gaze and blink. Left and right dark-pupil masks shifted left by 13.10 and 11.41 pixels, and both masks disappeared at full blink. Exact Unreal Graph commandlet was built and still processing the transient authoring mesh at this checkpoint.
```

## Verifier Notes
This gate verifies the source-texture adaptation and native Studio preview. It excludes official graph output parity and separate refractive lacrimal geometry.
