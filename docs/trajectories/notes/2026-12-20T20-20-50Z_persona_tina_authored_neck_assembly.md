# 2026-12-20T20-20-50Z_persona_tina_authored_neck_assembly

- **Timestamp:** `2026-12-20T20:20:50Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `'/Applications/Blender.app/Contents/MacOS/Blender' --background --factory-startup --python-exit-code 1 --python scripts/verify_persona_dcc_rig.py -- /tmp/persona-dcc-rig.eD7rZL/shared/halloween.glb /tmp/persona-dcc-rig.eD7rZL/shared/tina-dependencies.glb /tmp/persona-dcc-rig.eD7rZL/shared/tina-authored.glb && python3 -B /tmp/persona-dcc-rig.eD7rZL/shared/build_animation_gate.py` (repaired=True)

## Task
Diagnose the real MC Tina neck mismatch and verify original authored MetaHuman assembly without replacing original materials or geometry.

## Context
Unreal 5.9 official local export, Blender 5.2 independent glTF skinning, Foreplay Player Metal armature rendering.

## Trajectory
### Turn 1
**Action:**
```
Inspect docs/persona/mhpkg-mc-tina.md, raw .mhpkg DNA members, and the matched Unreal preview report. Compare corresponding body and head GLB bind nodes.
```
**Observation:**
```
Only stored DNA entries were under the Fab shorts dependency, with a 100.2 mm head pivot mismatch. Halloween shared bind matrices agreed at roughly 1.5e-6. The raw package neck boundaries were up to 132.174 mm apart.
```

### Turn 2
**Action:**
```
Run local UnrealEditor-Cmd with -run=pythonscript -NullRHI and official MetaHumanCharacterExportBlueprintLibrary.export_dna for /Game/Tina/MC_Tina.MC_Tina.
```
**Observation:**
```
Official export emitted a 55,034,085-byte authored head in DNA 2.5 and a 4,590,097-byte authored body in DNA 2.8. The pre-existing same-minor check rejected this valid pair. Removed the equal-version check while retaining per-part supported decoders.
```

### Turn 3
**Action:**
```
Build exporter from current Persona sources with Cargo-built dependency artifacts via env CARGO_MANIFEST_DIR="$PWD/crates/foreplay-persona" python3 -B /tmp/persona-dcc-rig.eD7rZL/shared/build.py and import both officially exported parts.
```
**Observation:**
```
The decoded real pair reused 27 verified shared joint nodes, retained both skins and displayed the forearm and neck clips. Its highest head vertex had Y 1.687410 m, within 4.25 mm of the captured Unreal face bounds. Package dependency files stayed isolated and warned about their mismatched binds.
```

### Turn 4
**Action:**
```
'/Applications/Blender.app/Contents/MacOS/Blender' --background --factory-startup --python-exit-code 1 --python scripts/verify_persona_dcc_rig.py -- /tmp/persona-dcc-rig.eD7rZL/shared/halloween.glb /tmp/persona-dcc-rig.eD7rZL/shared/tina-dependencies.glb /tmp/persona-dcc-rig.eD7rZL/shared/tina-authored.glb
```
**Observation:**
```
All three fixtures verified. Authored Tina maximum neutral neck boundary gap 0.001414 mm, posed 0.001324 mm. Halloween maximum neutral 0.001000 mm, posed 0.000651 mm. Dependency pair stayed visibly separated. Authored Tina and Halloween neck clips moved 30,270 and 30,294 head vertices, respectively.
```

### Turn 5
**Action:**
```
Run scripts/ue_export_persona_dna.py against the same asset through Unreal commandlet and compare head.dna/body.dna bytes to initial official export with cmp.
```
**Observation:**
```
Unreal PythonScriptCommandlet exited result 0. Both files reproduced exactly, from the same actual character and without writing Unreal assets.
```

### Turn 6
**Action:**
```
target/debug/foreplay-editor --persona-export-portable /tmp/persona-dcc-rig.eD7rZL/shared/Scene.fscn /tmp/persona-dcc-rig.eD7rZL/shared/Relocated; python3 -B /tmp/persona-dcc-rig.eD7rZL/shared/build_animation_gate.py
```
**Observation:**
```
Three real Player module tests passed. At fixed Metal camera, neck flex moved 30,160 vertices and changed 25,562 depth pixels, and returned to bind. Authored vs dependency rest comparison changed 127,291 depth pixels.
```

### Turn 7
**Action:**
```
target/debug/foreplay-editor --persona-source /tmp/persona-dcc-rig.eD7rZL/shared/tina-authored.glb /tmp/persona-dcc-rig.eD7rZL/shared/tina-authored-front.png front head; copy verified derivatives into ~/Projects/persona/metahuman/MC Tina - Persona Authored Import.
```
**Observation:**
```
Front source preview rendered and reported two skins, two clips and six editable controls. Derivative GLB checksum matched 770367de1e028fd429bcfdab42682b8c3b7068af484695ec94096e956ac8a73a. The existing assets were not replaced.
```

### Turn 8
**Action:**
```
rustfmt --edition 2024 --check crates/foreplay-persona/src/metahuman_dcc.rs; direct full foreplay-persona rustc --test after addition of neck matching test.
```
**Observation:**
```
Formatting passed. Concurrent in-progress edits in dna_v28_eval.rs left mismatched rotation signatures at the time of the direct full-library build. Scoped importer, real Blender and Player gates were observed passing.
```

## Verifier Notes
Official exporter repeatable byte-for-byte. Verified original asset geometry assembled at rest and during tested neck flex. Native face blend shapes, materials/grooms/outfits and upstream final visual parity remain open.
