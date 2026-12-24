# 2026-12-20T22-03-34Z_persona_installed_cast_roundtrip_and_asset_recovery

- **Timestamp:** `2026-12-20T22:03:34Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `python3 -B scripts/verify-persona-preview.py '/Users/xmacbookm5/Projects/persona/preview/Persona Studio Cast Preview.app' --cast-installed --player /private/tmp/foreplay-persona-player.pHrsTz/player && python3 -B scripts/verify-persona-preview.py '/Users/xmacbookm5/Projects/persona/preview/Persona Studio Revision Preview.dmg' --recover-installed` (repaired=True)

## Task
Verify an installed two-character Persona cast roundtrip and recover a missing a portable character source.

## Context
macOS arm64 preview bundles. All exported project tests ran on temporary copies. User character originals were preserved. Physical packaged GUI, actual Linux/Windows/SexOS launch and remaining gates are tracked separately.

## Trajectory
### Turn 1
**Action:**
```
Open Persona Studio Workshop Preview by bundle ID through native CUA, paste the Lean Athletic Woman GLB path and inspect the Add Person window.
```
**Observation:**
```
The dialog was centered and accepted the full path. Native coordinate input returned noWindowsAvailable. The packaged physical click-through remains open.
```

### Turn 2
**Action:**
```
Add the shared file recheck, the selected-character undo action, and portable export/reopen to Persona's local MCP bridge. Keep export's exclusive new-directory creation and verify committed state before acting.
```
**Observation:**
```
The Editor loopback tests rejected a preview-only export and undo on the wrong selected actor. They then verified the same selected actor and saved value after moving and reopening a portable project.
```

### Turn 3
**Action:**
```
Run CARGO_TARGET_DIR=/tmp/persona-studio-target-LSxHca cargo test --offline --locked -p foreplay-editor --lib worldcraft::persona --jobs 2.
```
**Observation:**
```
Three tests passed. The separate Wizard fixture test was skipped by this command and has its own verified receipt. Import, frame, undo, save/reopen, and missing/tampered/restored asset pointer coverage passed.
```

### Turn 4
**Action:**
```
Set FOREPLAY_SANDBOX_CAPTURE_SOURCE to the rigged Lean Athletic Woman GLB and run the Editor local-capture regression.
```
**Observation:**
```
Metal drew the selected character at 1120x700. The matching frame after undo confirmed the draw was contributed by the character. The first low and high draws were 914.6 and 441.0 ms respectively and include cold startup/resize overhead.
```

### Turn 5
**Action:**
```
Run the Revision disk image recovery verifier. Trace persona_inspect and persona_set_controls timing after boot.
```
**Observation:**
```
One run observed an initial MCP reply followed by three short timeouts before the selection became steady. The verifier now waits for two successful reads of the same native selection before editing.
```

### Turn 6
**Action:**
```
Run the Cast preview against the two real rigged local assets. Record protocol timings and collect the native Player process sample.
```
**Observation:**
```
Actual Editor placed both GLBs, applied MCP and OSC changes, undid the latest commit and reopened the moved project. The debug Player initially exceeded 30 seconds. Sampling showed it computing the portable source SHA-256 receipt. The verifier now stops the Editor child before launching Player and gives the latter a separate bounded startup interval.
```

### Turn 7
**Action:**
```
python3 -B scripts/verify-persona-preview.py '/Users/xmacbookm5/Projects/persona/preview/Persona Studio Cast Preview.app' --cast-installed --player /private/tmp/foreplay-persona-player.pHrsTz/player
```
**Observation:**
```
Strict code signature and fresh-copy checks passed. Both cast actors were placed. Gaze down reopened at 0.25 and waist at 0.125 after undo. Both exported GLBs matched original source digests. Native Player opened all three pinned actors, with two controls on the edited actor.
```

### Turn 8
**Action:**
```
python3 -B scripts/verify-persona-preview.py '/Users/xmacbookm5/Projects/persona/preview/Persona Studio Revision Preview.dmg' --recover-installed
```
**Observation:**
```
Read-only disk image checksum and clean install passed. Exported and relocated the starter, committed blink 0.25, detected the missing GLB, restored it, and observed the same digest, rig, three clips, 119 controls and blink value.
```

### Turn 9
**Action:**
```
python3 -B -m unittest -v scripts.test_persona_houdini_live
```
**Observation:**
```
Three tests passed. The test host uses mocked Houdini parameters and real loopback OSC. No live Houdini executable was observed locally.
```
