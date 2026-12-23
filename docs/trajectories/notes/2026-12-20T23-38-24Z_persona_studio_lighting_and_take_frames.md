# 2026-12-20T23-38-24Z_persona_studio_lighting_and_take_frames

- **Timestamp:** `2026-12-20T23:38:24Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -p foreplay-editor --lib --no-run --jobs 2 && /tmp/persona-offline-wizard.xJd8U2/build-target/debug/deps/foreplay_editor-40974e87b522d49c --test-threads=1 persona_live_transports_drive_selected_geometry_and_commit_once character_library_accepts_accessibility_activation graphical_provider_wizard_reviews_approves_submits_and_imports && FOREPLAY_SANDBOX_CAPTURE_SOURCE='/Users/xmacbookm5/Projects/persona/humanoit/Petite-01.glb' FOREPLAY_SANDBOX_CAPTURE_FOLDER=/tmp/persona-studio-look-proof/petite /tmp/persona-offline-wizard.xJd8U2/build-target/debug/deps/foreplay_editor-40974e87b522d49c --test-threads=1 --include-ignored --nocapture capture_character_studio_lighting && python3 -B -m unittest -v scripts.test_persona_houdini_live` (repaired=True)

## Task
Verify stable native sandbox lighting and record live controls into an editable local take frame.

## Context
Foreplay native Editor on Apple M5 Metal. Existing source Petite 01 GLB, synthetic two-channel take, shared debug Cargo target, independent local graphical provider fixture.

## Trajectory
### Turn 1
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -p foreplay-editor --lib capture_character_studio_lighting --jobs 2 -- --include-ignored --nocapture
```
**Observation:**
```
The initial compile reported E0432/E0433 because the concurrent provider panel needed the native provider-http feature. The feature moved to the native Cargo dependency table. A subsequent concurrent run saw the pre-edit ControlTake artifact and reported E0599 for Clone.
```

### Turn 2
**Action:**
```
Add validated ControlTake serialization and selected-frame recording, wire the Persona Live button and three MCP operations, extend the existing real loopback test to record one OSC-controlled frame, undo and reopen the moved take.
```
**Observation:**
```
The input take stays byte-identical. Unmapped controls and unrelated frames retain their saved values. The selected-frame recording stores a newly pinned portable copy through EditorCommand.
```

### Turn 3
**Action:**
```
CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -p foreplay-editor --lib --no-run --jobs 2
```
**Observation:**
```
Exit 0 after recompiling super-persona and Editor. Cargo emitted the normal Editor unit test binary at the tested path.
```

### Turn 4
**Action:**
```
/tmp/persona-offline-wizard.xJd8U2/build-target/debug/deps/foreplay_editor-40974e87b522d49c --test-threads=1 persona_live_transports_drive_selected_geometry_and_commit_once character_library_accepts_accessibility_activation graphical_provider_wizard_reviews_approves_submits_and_imports
```
**Observation:**
```
All three focused tests passed in 11.38 seconds. The take gate used a negative authored frame index, real UDP OSC, the TCP command bridge, stale-revision rejection, an untouched other channel, scene undo and a relocated verified digest with reopened jaw 0.625. The other gates exercised the Add Person accessibility action and the graphical Meshy loopback.
```

### Turn 5
**Action:**
```
FOREPLAY_SANDBOX_CAPTURE_SOURCE='/Users/xmacbookm5/Projects/persona/humanoit/Petite-01.glb' FOREPLAY_SANDBOX_CAPTURE_FOLDER=/tmp/persona-studio-look-proof/petite /tmp/persona-offline-wizard.xJd8U2/build-target/debug/deps/foreplay_editor-40974e87b522d49c --test-threads=1 --include-ignored --nocapture capture_character_studio_lighting
```
**Observation:**
```
One capture test passed in 103.86 seconds on Apple M5 Metal. Both views submitted the same 18 draw items. Maximum static changes over two RGB levels were 4221 to 0 at 640x400 and 85683 to 0 at 1120x700. The 1120x700 debug blocking-readback median was 1662 ms for world and 1260 ms for Studio under other workstation load.
```

### Turn 6
**Action:**
```
python3 -B -m unittest -v scripts.test_persona_houdini_live && git diff --check
```
**Observation:**
```
All three bridge tests passed with real OSC sockets and mocked Houdini callbacks. Diff whitespace verification passed. From existing handoff SHA-256, the original Petite asset still matched 39c332ec266353c389f0d71097bb75a463aa8021f939b053eeaad9887ae992a3. Preserved the four images and receipt in the local Persona Studio Lighting Study.
```

## Verifier Notes
Verified native Editor production modules and native Metal captures. Standalone installed update, physical macOS clicking, interactive viewport budgets, and installed Houdini are distinct acceptance checks.
