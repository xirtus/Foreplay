# 2026-12-20T19-26-49Z_persona_mhr_native_starter

- **Timestamp:** `2026-12-20T19:26:49Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python-exit-code 1 --python scripts/cook_persona_mhr_starter.py -- /tmp/persona-mhr-starter.U8VncV/assets.zip /tmp/persona-mhr-starter.U8VncV/next-cook` (repaired=True)

## Task
Build and verify the real full-body MHR native starter increment for Persona milestone 6.

## Context
Foreplay workspace on macOS. Blender and existing native Persona CLI. Use original official Apache-2.0 asset from Momentum Human Rig v1.2.2.

## Trajectory
### Turn 1
**Action:**
```
curl -fL https://github.com/facebookresearch/MHR/releases/download/v1.2.2/assets.zip and shasum -a 256 -c pinned digest
```
**Observation:**
```
Original archive matched e4f4f205cd87c0fa106577ba1de4fc763e4eb197c924461d2ef7e6944e9d6b94 and contains LOD1 FBX and LICENSE.txt.
```

### Turn 2
**Action:**
```
Add scripts/cook_persona_mhr_starter.py and run the first-cook Blender command.
```
**Observation:**
```
FBX loaded and GLB exported. Reimport also created a Blender bone-display mesh so selecting every mesh caused ValueError. Filtered the actual scene mesh by its armature modifier.
```

### Turn 3
**Action:**
```
/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python-exit-code 1 --python scripts/cook_persona_mhr_starter.py -- /tmp/persona-mhr-starter.U8VncV/assets.zip /tmp/persona-mhr-starter.U8VncV/next-cook
```
**Observation:**
```
Blender round trip passed. 18,439 source vertices, 19,455 seam-split export vertices, 36,874 triangles, 126 named joints, 117 editable source directions, one forearm-flex clip. Source skin weights and stationary feet matched. Max surface difference was 1.091e-6 m in rest and 4.773e-6 m at pose apex.
```

### Turn 4
**Action:**
```
target/debug/foreplay-editor --persona-source STARTER.glb Neutral\ Front.png front, then profile and a temporary GLB with MHR body 01 at 0.8
```
**Observation:**
```
Native Persona reported one mesh, one skin, one animation and 117 morph weights. The edited render differed at 26,859 RGB pixels with threshold 5/255. The source binary payload was unchanged.
```

### Turn 5
**Action:**
```
Add Body - scene control mapping to independent signed body/identity and document the workflow.
```
**Observation:**
```
MHR body axes are separate from convex body presets. Native signed channel test was queued behind other workspace builds at the time the Blender and Persona gates passed.
```

## Verifier Notes
Authentic FBX round trip and native reference preview. Native rig parameter transform, learned correctives, eye geometry, clothing and grooms require separate acceptance.
