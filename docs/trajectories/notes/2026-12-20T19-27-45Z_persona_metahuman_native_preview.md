# 2026-12-20T19-27-45Z_persona_metahuman_native_preview

- **Timestamp:** `2026-12-20T19:27:45Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `python3 -B /tmp/persona-dcc-wave.J0Bnxa/verify.py` (repaired=False)

## Task
Turn local MetaHuman DCC and package DNA inspection into a usable Persona preview with actual source geometry and controls.

## Context
MetaHuman Creator 2.5 Halloween and 2.8 MC Tina package, private local asset fixtures, Foreplay macOS Metal viewer.

## Trajectory
### Turn 1
**Action:**
```
Inspect both indexed DNA versions and compile cargo build --offline -p foreplay-persona --example import_metahuman_dcc.
```
**Observation:**
```
The 2.5 export has the same descriptor, definition, behavior and geometry layer versions that the existing 2.8 parser validates. The first native decoder build and Halloween import passed.
```

### Turn 2
**Action:**
```
Decode original Halloween reference GLB positions and compare each decoded LOD0 vertex coordinate with independently exported OpenRigLogic preview.
```
**Observation:**
```
Maximum absolute coordinate deviation was 0 metres. Untextured eye-shell overlay was visibly white, so the preview was changed to report and omit native shader-dependent surfaces.
```

### Turn 3
**Action:**
```
CARGO_MANIFEST_DIR=crates/foreplay-persona CARGO_PKG_NAME=foreplay-persona python3 -B /tmp/persona-dcc-wave.J0Bnxa/link-exact.py; run the linked import_metahuman_dcc on the Halloween folder, MC Tina .mhpkg, and extracted Tina head/body streams with four exported PNGs.
```
**Observation:**
```
All three completed. DNA 2.5 and 2.8 each expose six facial targets. Clay and textured Tina variants share position arrays. Four authored base-color/normal PNGs were embedded. Used matching Cargo dependency artifacts while the workspace build lock was held.
```

### Turn 4
**Action:**
```
python3 -B /tmp/persona-dcc-wave.J0Bnxa/verify.py
```
**Observation:**
```
Passed. Visible Halloween positions remain exact. All six targets move vertices on both versions. A saved jaw weight changes the standard Persona viewport when reopening a GLB.
```

### Turn 5
**Action:**
```
Integrate the DCC and package source branches with EditableGlb and queue the native source save/reopen test.
```
**Observation:**
```
Branch uses the same existing shape controls and output writer. Verification of the newly built editor entry point is still queued behind independent workspace build tasks.
```

## Verifier Notes
Native viewer consumed final importer GLB outputs. Full skeletal, eye-shader, head/body material blending, groom, clothing, ZIP and live body motion remain separate checks.
