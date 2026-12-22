# 2026-12-20T19-34-34Z_persona_gnm_cast_rigs

- **Timestamp:** `2026-12-20T19:34:34Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `character-tools`
- **Verifier:** `PASS` via `Blender --background --factory-startup --python-exit-code 1 --python scripts/bind_persona_cast.py -- PROFILE SOURCE.glb NEW_OUTPUT.glb` (repaired=False)

## Task
Investigate whether GNM helps Persona's athletic cast get body rigs; retain the original neutral appearance and verify a local alternative.

## Context
Foreplay Editor, Blender 5.2, two local Humanoit-style GLBs with authored gaze geometry and no original skins.

## Trajectory
### Turn 1
**Action:**
```
Read the GNM website, paper, and prediction README; recursively inspect glTF joint and triangle metadata in ~/Projects/persona; use target/debug/foreplay-editor --persona-source on potential donors.
```
**Observation:**
```
GNM Head has four articulated head/eye joints and face prediction, not body skinning. The existing lean Runway Woman has 66 joints; the 87-joint 331e5116 is a different fuller-figure export. No matching skin export for the exact 12,885- or 12,853-vertex targets.
```

### Turn 2
**Action:**
```
Fit 23 body landmarks and solve Blender bone heat against temporary welded proxies. Write only append-only GLB skin attributes, nodes, inverse binds and a forearm flex clip using scripts/bind_persona_cast.py.
```
**Observation:**
```
Blender bound every source body vertex. Independent metadata checks confirmed byte-identical original BIN prefix, plus same source indices, positions, UVs, maps, materials and named gaze targets. The two eyes bind to the head.
```

### Turn 3
**Action:**
```
Render rest and direct test flex with target/debug/foreplay-editor --persona-source; repeat the actual exported clip in Blender via the script’s readback; run python3 -B scripts/verify-persona-cast.py --require-rig --require-gaze on both local output GLBs.
```
**Observation:**
```
Both rigged cast assets retain their appearance and visibly flex the left elbow. Lean neutral max 6.37e-08 source units, flex max 0.245, zero foot and return drift. Bodybuilder neutral max 9.66e-08, flex max 0.277, zero foot and return drift. Neither model claims a tested Unreal mannequin retarget or a blink control.
```

## Verifier Notes
Both profile commands passed after the final edit; metadata, Persona visual pose and Blender clip readback verified.
