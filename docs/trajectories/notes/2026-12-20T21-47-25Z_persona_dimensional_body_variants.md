# 2026-12-20T21-47-25Z_persona_dimensional_body_variants

- **Timestamp:** `2026-12-20T21:47:25Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `character-deformation`
- **Verifier:** `PASS` via `uv run --offline --with numpy python scripts/bake-persona-dimensional-body.py "/tmp/persona-native-body-basis.ZnANja/Andreas native rest.glb" /tmp/persona-dimensional-body.mj7YwT /tmp/persona-dimensional-body.mj7YwT/variants-recheck --mesh 2 + /private/tmp/foreplay-persona-player.pHrsTz/player --scene "$STUDY/$variant/Scene.fscn" --headless --ticks 180 for all nine variants` (repaired=True)

## Task
Fit shoulder-span and arm-length controls jointly into the Andreas surface and body rig, preserve source and portrait, and verify actual posed Player reopen.

## Context
fp-engine stage 3 Humanoit parity. Local-only Andreas Humanoit project and existing neutral clay reference.

## Trajectory
### Turn 1
**Action:**
```
Run the installed Humanoit evaluator against Andreas with four signed dimensional endpoints and four held-out combinations at rest and both flex poses. Set HUMANOIT_PACKAGES_ROOT to the installed Companion package directory on the retry.
```
**Observation:**
```
The first command selected the empty developer package directory and returned ENOENT. The retry captured 27 pose/surface observations from Humanoit commit 29ef3b4d on the 56,742-vertex and 342-joint source. Shoulder span moved primary arm pivots up to 17.02 mm. Arm length moved the elbow by 26.87 mm and the wrist by 50.02 mm.
```

### Turn 2
**Action:**
```
Run the dimensional bake. Verify the upstream portrait region and compare the separate source eyes. Apply the exact portrait hold and the 35 mm neck transition only to shoulder edits.
```
**Observation:**
```
The initial face gate rejected shoulder cases. The upstream portrait vertices moved by up to 2.93 mm under shoulder span and were exactly unchanged under arm length. The shoulder correction preserved the face, and intentional transition difference from Humanoit peaked at 5.764 mm.
```

### Turn 3
**Action:**
```
Rebuild source positions, local joint transforms, inverse binds and the three-key flex clip as nine portable GLBs. Rerun the variant bake and the existing fixed-bind width bake.
```
**Observation:**
```
At signed endpoints, arm length updated 256 inverse binds and shoulder span updated 264. All nine GLBs and the prior width-study GLB reproduced byte for byte. Source Humanoit archive and previous Andreas GLBs retained their original SHA-256 values.
```

### Turn 4
**Action:**
```
Compile the exact Player module probe with rustc. After a submodule-path compile error, stage the real portable_persona.rs and portable_persona/ beside the test source and relink the current Player dependencies. Run the probe and the actual Player entry point on all nine pinned documents.
```
**Observation:**
```
The exact-module probe sampled rest, flex, counterflex and return and rendered 12 matched front/profile Metal frames. The actual Player reopened all nine at revision 0, one skin and one clip per scene, then completed 180 ticks each.
```

### Turn 5
**Action:**
```
Reverse the Player placement normalization and compare native vertices to the Humanoit oracle in metres. Compare the effects relative to each neutral flex and separately track the portrait, separate eyes, and return.
```
**Observation:**
```
Maximum native shape-effect error outside the protected band was 0.23215 mm across all samples and 0.22273 mm at held-outs. Face and eyes stayed within 0.000068 mm relative to the neutral native pose, and return drift was 0.000305 mm. Absolute counterflex difference reached 6.91160 mm.
```

## Verifier Notes
Separate native variants regenerate surface and bind state together. Measured scope is this source skeleton and exact flex keys. Live dimension editing and fitting wardrobes are separate.
