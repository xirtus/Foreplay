# 2026-12-20T22-33-59Z_persona_packaged_fitted_revision_roundtrip

- **Timestamp:** `2026-12-20T22:33:59Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `rust-persona`
- **Verifier:** `PASS` via `/private/tmp/foreplay-persona-player.pHrsTz/player --scene </tmp/persona-package-fit-pins-dcuc3uah/Undo Relocated>/Persona.foreplay --headless --ticks 95` (repaired=True)

## Task
Verify the packaged Persona Editor and Player keep a fitted character revision, rig, outfit and scalp attachment across undo and relocation.

## Context
Foreplay bundled Editor, native Mac Player, and the earlier native MHR wizard fixture. The fixture references approved local data and user originals were untouched.

## Trajectory
### Turn 1
**Action:**
```
super-persona publish-controls Neutral.persona.json 0 <five fitted controls>; installed ForeplaySandbox --persona-export-portable Scene.fscn NEW_FOLDER
```
**Observation:**
```
Copied the real offline wizard asset into a scratch scene. The installed macOS Editor exported neutral revision 0 and fitted revision 1, both pinned to the same GLB with its embedded training shorts and cropped hair.
```

### Turn 2
**Action:**
```
Validate relocated current manifest and the .Character.persona.json.revision-0.persona.json history entry
```
**Observation:**
```
The initial scratch glob also included hidden history. Tightened the two expected file names. Verified one current document, one expected history file, a single byte-exact GLB, zero published controls on the neutral revision and five on the fitted revision.
```

### Turn 3
**Action:**
```
/private/tmp/foreplay-persona-player.pHrsTz/player --scene <relocated fit comparison>/Persona.foreplay --headless --ticks 95
```
**Observation:**
```
Player completed 95 ticks and reported revisions 0 and 1 separately, each with one source skin and one clip. The fitted node had all five controls.
```

### Turn 4
**Action:**
```
Fresh signed bundle copy, --gui Fitted Only.fscn, then MCP persona_set_controls, persona_commit, persona_undo_commit and persona_export_scene
```
**Observation:**
```
The installed Editor committed face/mhr_head_01 at 0.25 and restored the published value 0.5182319 on undo. The selected character kept the source skin and clip, with no outstanding preview.
```

### Turn 5
**Action:**
```
/private/tmp/foreplay-persona-player.pHrsTz/player --scene </tmp/persona-package-fit-pins-dcuc3uah/Undo Relocated>/Persona.foreplay --headless --ticks 95
```
**Observation:**
```
Player completed all 95 ticks with revision 1, five controls, one source skin and one source clip. Source SHA-256 matched 249070a091ccef74e217f6c76caa28cd21e44082c3ce35263e615be61bf9d871 and the scene carried no extra instance override.
```
