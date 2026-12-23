# 2026-12-21T00-31-12Z_persona_andreas_dimensional_live_pose

- **Timestamp:** `2026-12-21T00:31:12Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona-dimensions`
- **Verifier:** `PASS` via `rustc-linked scripts/verify-persona-dimensional-preview.rs with Player fa7271e7e94c3e16, then uv run --offline --with pillow --with scipy python scripts/audit-persona-dimensional-preview.py original-glb neutral-glb studio-glb calibrated-glb independent-oracle capture-folder` (repaired=False)

## Task
Verify an approved Andreas dimensional revision in the same posed preview used by Persona Live, using matched cameras and the existing Humanoit calibration.

## Context
fp-engine local Player build fa7271e7e94c3e16 on macOS Metal, read-only published Studio scene, same-basis neutral, and independently sampled Humanoit calibration.

## Trajectory
### Turn 1
**Action:**
```
Inspect the published Studio scene and PersonaClipPreview used by Editor ClipReview.
```
**Observation:**
```
The published scene already pins revision 0 and selects the non-looping Humanoit dimensional flex animation. No source changes were needed for the handoff.
```

### Turn 2
**Action:**
```
Build and execute scripts/verify-persona-dimensional-preview.rs using the existing Player library and the published, neutral and independently calibrated scenes.
```
**Observation:**
```
The public preview opened all three scenes. Metal captured front and profile for the neutral and Studio revision at 0.00, 0.50 and 1.00 seconds. The original scenes retained the same bytes.
```

### Turn 3
**Action:**
```
Run scripts/audit-persona-dimensional-preview.py with the published GLB, existing independent oracle, and native preview geometry.
```
**Observation:**
```
The adjusted shoulder span increased 11.678 mm and the left and right forearms shortened 16.142 and 16.206 mm through the flex. At the 0.50 s frame the preview matched the independently skinned GLB within 0.000492 mm. At the full flex key the shoulder and forearm shape contributions matched Humanoit within 0.07172 and 0.02808 mm. Source skin weights, UVs, eye meshes, and portrait morphs were exact.
```

### Turn 4
**Action:**
```
Advance an in-memory preview with the Live jaw control at 0.8 and compare rest, midpoint and full flex against the original published preview.
```
**Observation:**
```
The jaw moved 3.750 mm at each frame. Both eye meshes and body positions outside the portrait and neck stayed exactly equal. Return drift was 0.000257 mm.
```

## Verifier Notes
The shared API called by the new Editor preview was exercised against the actual file-backed revision. The Editor click path was not re-run on this asset. The independent upstream pose capture represents the recorded full flex key, while the half-second result is checked against the calibrated portable rig and independent GLB skinning.
