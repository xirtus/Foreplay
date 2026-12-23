# 2026-12-20T23-51-17Z_persona_fuller_identity_pose

- **Timestamp:** `2026-12-20T23:51:17Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona-pose-parity`
- **Verifier:** `PASS` via `uv run --offline --with pillow --with scipy python scripts/prepare-persona-fuller-comparison.py ~/Projects/persona target/debug/persona-humanoit target/debug/super-persona /tmp/persona-fuller-views.Kb1t14/final-reproduce, compare both derivative GLBs with cmp, and run target/debug/foreplay-player --scene <each Scene.fscn> --headless --ticks 180` (repaired=False)

## Task
Compare two additional supplied identity handoffs in Humanoit and native Persona at rest and in a verified pose, preserving all original asset files.

## Context
fp-engine local Persona asset intake, upstream Humanoit isolated QA, and Foreplay Player Metal. All character source and capture assets are local.

## Trajectory
### Turn 1
**Action:**
```
Run persona-humanoit publish with the original archive and neutral export for each identity.
```
**Observation:**
```
Both original archives and both adapted GLBs matched their handoff copies byte for byte.
```

### Turn 2
**Action:**
```
Run scripts/prepare-persona-fuller-comparison.py and compare a clean reproduction of both Head turn.glb outputs.
```
**Observation:**
```
Both reproduced byte for byte. All original surface attributes and 87 original joint transforms and inverse binds per character remained exact. The adjusted triangle triples were confined to the eye regions.
```

### Turn 3
**Action:**
```
Check the append-only 12-degree head rotation independently with NumPy and the source inverse binds, then run scripts/capture-persona-fuller-humanoit.mjs.
```
**Observation:**
```
Maximum original surface movement was 26.4869 mm and 33.4574 mm. Lower bodies and pose returns had zero displacement. Each Humanoit run captured 12 images in three matched views.
```

### Turn 4
**Action:**
```
Link scripts/verify-persona-fuller-playback.rs against native Player build 64161aab283e1118 and run the published scenes through target/debug/foreplay-player --headless --ticks 180.
```
**Observation:**
```
Both real scenes completed 180 ticks with one source skin and one clip. The Metal capture produced seven matched views per identity and exposed a metallic finish absent from the reference.
```

### Turn 5
**Action:**
```
Reopen isolated JSON-only GLB derivatives with metallicFactor zero under the same camera and lighting.
```
**Observation:**
```
This control changed over five RGB levels in 58,631 Old Fat Lady and 82,519 Fat Man pixels. Inspection found that native raster discarded the packed blue metalness channel.
```

## Verifier Notes
The geometry, bind and clip gate passed. Native capture uses the earlier full Player build and displays the packed metalness bug identified by this comparison. The comparison validates a local append-only head turn with centered gaze; the archives have no separately authored outfit, groom or face-expression layers.
