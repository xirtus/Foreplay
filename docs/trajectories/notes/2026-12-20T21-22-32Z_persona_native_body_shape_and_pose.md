# 2026-12-20T21-22-32Z_persona_native_body_shape_and_pose

- **Timestamp:** `2026-12-20T21:22:32Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `character-deformation`
- **Verifier:** `PASS` via `uv run --offline --with numpy python scripts/bake-persona-body-basis.py "/tmp/persona-native-body-basis.ZnANja/Andreas native rest.glb" /tmp/persona-native-body-basis.ZnANja "/tmp/persona-native-body-basis.ZnANja/Andreas body reverified.glb" --mesh 2 --rest-error-mm 0.01 --pose-error-mm 0.5` (repaired=True)

## Task
Add native Humanoit body width controls with an original-source-preserving neutral mesh and compare their effect against actual upstream poses.

## Trajectory
### Turn 1
**Action:**
```
Run the installed Humanoit oracle on the original Andreas recipe and audit waist, chest, shoulder span, hip, limb girth and arm length samples against the primary joint coordinates.
```
**Observation:**
```
Shoulder span and arm length moved primary joints by up to 17.02 and 50.02 mm. Waist, forearm width and thigh width did not move the primary pivots. Their maximum corrective helper shifts were 4.727, 3.301 and 0.688 mm.
```

### Turn 2
**Action:**
```
Capture actual Humanoit neutral and two manual arm/leg pose states, six signed width endpoints and two in-range combined samples. Export the matching neutral rig, then append shape morphs and the captured standard TRS clip.
```
**Observation:**
```
The first bake found that the earlier head-study export represented static bones with matrix fields. Re-exported a new separate body neutral with explicit glTF translation, rotation and scale so the animation channels do not alter the source bind layout. Verified 56,742 vertices, 342 joints and three body regions.
```

### Turn 3
**Action:**
```
Run scripts/bake-persona-body-basis.py --mesh 2 --rest-error-mm 0.01 --pose-error-mm 0.5 and compare the derivative bytes to an independent replay. Compare rest and posed shape-differential values against the upstream oracle.
```
**Observation:**
```
All six endpoints and two held-outs passed at rest and both poses. The largest posed shape-effect error was 0.341 mm; the fixed-rig posed baseline absolute error reached 6.701 mm. The final bake and verifier receipt reproduced byte-identically. Only morph accessors/defaults and pose clip data were added; the source bytes/rig and original head study match their original checksums.
```

### Turn 4
**Action:**
```
Open the edited revision 1 using Foreplay Player --scene --headless --ticks 120. Run an exact-source PortablePersonaScene probe for fixed-camera Metal poses and compare native vertex deltas at t=0,1,2,3.
```
**Observation:**
```
Native Player loaded three controls, one skin and one clip. The edited native draws changed 10,523 to 10,524 body vertices in the test poses; both eye meshes matched the unedited pose bitwise. The first return test required bitwise certainty despite float quaternion interpolation; a 0.000003 normalized tolerance measured actual return error at 0.000000147. Native compared to the real mixed recipe within 0.256 mm at reach, 0.180 mm at counterpose and 0.000245 mm at rest/return.
```

## Verifier Notes
Signed ±12% waist, forearm and thigh width slice verified on the original Humanoit identity. Scope is fixed bind at the captured keyframes, without wardrobe or variable-bone rig calibration.
