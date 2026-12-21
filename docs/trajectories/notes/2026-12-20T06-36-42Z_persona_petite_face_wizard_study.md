# 2026-12-20T06-36-42Z_persona_petite_face_wizard_study

- **Timestamp:** `2026-12-20T06:36:42Z`
- **Teacher:** `openai/gpt-6-codex` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona-authoring`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo test --locked -p foreplay-editor --lib persona_studio::source_intake::tests -- --nocapture && CARGO_INCREMENTAL=0 cargo build --locked -p foreplay-editor --bin foreplay-editor && CARGO_INCREMENTAL=0 cargo test --locked -p foreplay-editor --test persona_face_studio -- --nocapture && python3.14 /tmp/persona-face-cook/verify.py '/Users/xmacbookm5/Projects/persona/humanoit/Petite-Face-Study/Petite - face study.glb'` (repaired=True)

## Task
Study the attached Humanoit face and wizard features, test their workflow, and build a full-character example with an editable face for Persona.

## Context
Foreplay's Persona Studio is the native implementation. Source is the user's existing local Petite-01.glb. Humanoit Companion data was used locally to author regional offsets. The pasted wizard handoff was treated as a feature specification, with no live editor edits or provider requests.

## Trajectory
### Turn 1
**Action:**
```
Read the pasted wizard handoff, local Humanoit wizard source and tests, and Persona Studio's GLB intake.
```
**Observation:**
```
The upstream wizard is a revisioned approval flow. Native GLB intake already loads skins and morph weights but initially had a single studio angle and discarded COLOR_0.
```

### Turn 2
**Action:**
```
HUMANOIT_PACKAGES_ROOT=/Users/xmacbookm5/Humanoit/PrivateAssets/Companion/Packages node cook-persona-face-study.mjs /Users/xmacbookm5/Projects/persona/humanoit/Petite-01.glb /tmp/persona-face-cook
```
**Observation:**
```
The first run rejected a strided position accessor. Reading the declared stride allowed assembly. Verified exact agreement with Humanoit triangle ordering and retained all 59,742,592 original binary bytes. Added four face-shape morphs and six weights across lids, lashes, and two eyes.
```

### Turn 3
**Action:**
```
Render the model through the pre-change editor and inspect the hair-card GLB primitive and source material.
```
**Observation:**
```
The preview rendered the cards nearly white. The source uses COLOR_0 for strand color while its texture supplies the card coverage.
```

### Turn 4
**Action:**
```
Add Persona source angles and head framing, Face shape sliders, and linear COLOR_0 modulation in the character viewport, then run CARGO_INCREMENTAL=0 cargo test --locked -p foreplay-editor --lib persona_studio::source_intake::tests -- --nocapture && CARGO_INCREMENTAL=0 cargo build --locked -p foreplay-editor --bin foreplay-editor
```
**Observation:**
```
The first build needed an explicit bool closure parameter. The repaired build passed six intake tests for color, skin, camera and morph save/reopen and built the editor executable.
```

### Turn 5
**Action:**
```
CARGO_INCREMENTAL=0 cargo test --locked -p foreplay-editor --test persona_face_studio -- --nocapture
```
**Observation:**
```
The native Face Studio integration test passed with the live renderer.
```

### Turn 6
**Action:**
```
WIZARD_BROWSER=1 HUMANOIT_PACKAGES_ROOT=/Users/xmacbookm5/Humanoit/PrivateAssets/Companion/Packages node --test tests/wizard/model.test.mjs tests/wizard/head-workflow.test.mjs tests/wizard/comparison.local-qa.test.mjs tests/wizard/providers.test.mjs tests/wizard/generation.local-qa.test.mjs tests/app/face-shape.test.mjs
```
**Observation:**
```
37 tests passed, including master-to-ten-view generation on synthetic images, four-frame comparison layout, branch approvals, and mocked provider recovery. Installed pinned dev dependencies in temporary work storage. The Chrome channel was missing, and a Brave trial gave a transparent Canvas pixel mismatch. The final run used installed Chrome for Testing. Only the executable path changed in the temporary test copies.
```

### Turn 7
**Action:**
```
Run target/debug/foreplay-editor --persona-source for original and edited fronts, edited profile, blink, gaze and full character, then python3.14 /tmp/persona-face-cook/verify.py '/Users/xmacbookm5/Projects/persona/humanoit/Petite-Face-Study/Petite - face study.glb'
```
**Observation:**
```
Nine meshes, three skins and ten editable morph weights rendered through the native editor. The original binary, skins, textures, hair, brows, teeth and garments were checked byte-for-byte or structurally. The reviewed PNG shows the native hair color fix and the remaining card-edge artifacts.
```

## Verifier Notes
The upstream Humanoit checks and compiled-editor captures were executed separately. Persona's wizard graph, automated photo fitting and paid provider connectors remain open.
