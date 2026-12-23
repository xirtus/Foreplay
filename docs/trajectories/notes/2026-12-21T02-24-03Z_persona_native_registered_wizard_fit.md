# 2026-12-21T02-24-03Z_persona_native_registered_wizard_fit

- **Timestamp:** `2026-12-21T02:24:03Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `persona-wizard-face-fit`
- **Verifier:** `PASS` via `PERSONA_REGISTERED_PHOTO_STUDY=/tmp/persona-native-wizard-fit.nrgx4L/point-and-fit.COYaDV /tmp/persona-native-wizard-fit.nrgx4L/native-wizard-verify native_wizard_generates_and_reviews_registered_photo_fit --ignored --nocapture && target/debug/foreplay-player --scene "port_mounts/persona-native-wizard-registered-fit/Relocated Wizard QA/Scene.fscn" --headless --ticks 2 && git diff --check` (repaired=True)

## Task
Generate and review the calibrated real-photo fit directly in the native offline Wizard.

## Context
Foreplay/Super Persona, registered HSRD-100 pair FA04/AB02 by Digital Reality Lab (CC BY 4.0), pinned MHR assembly. Exact photo, fit request and GLB stayed unchanged. No provider call or public upload.

## Trajectory
### Turn 1
**Action:**
```
Move the existing fit and evidence modules into super-persona, leave the CLI on fit_landmarks_to_proposal, and add revision-gated PersonaWizard::generate_face_fit. Wire Fit calibrated landmarks to a native worker and reuse the proposal review and publication controls.
```
**Observation:**
```
The native action saves a pending proposal with source and approved-reference pins, held-out errors, exclusions, and prior. Repeated matching fit leaves approvals and the Wizard revision unchanged.
```

### Turn 2
**Action:**
```
Compile the exact current Super Persona and Editor Wizard panel via python3 /tmp/persona-native-wizard-fit.nrgx4L/build.py /tmp/persona-native-wizard-fit.nrgx4L and exercise the egui pointer test.
```
**Observation:**
```
Initial archived byte-equality assertion failed because the same numerical algorithm compiled across crate boundaries differed by up to 1.251e-12 pixels. The current CLI and GUI bytes matched each other. The repaired test checks exact source/reference/exclusions and 1e-9 numeric equivalence to the prior fixture.
```

### Turn 3
**Action:**
```
PERSONA_REGISTERED_PHOTO_STUDY=/tmp/persona-native-wizard-fit.nrgx4L/point-and-fit.COYaDV /tmp/persona-native-wizard-fit.nrgx4L/native-wizard-verify native_wizard_generates_and_reviews_registered_photo_fit --ignored --nocapture
```
**Observation:**
```
1 passed. Native pointer actions opened the existing project, generated a pending eight-control proposal, refused final assembly until fit approval, preserved approval on identical repeated fit, published the reviewed fixture, and returned Place in scene.
```

### Turn 4
**Action:**
```
Run scripts/verify-persona-face-fit.py with the shared-solver CLI on the orthographic and perspective synthetic fixtures, including authored default and holdout isolation tests.
```
**Observation:**
```
Both suites passed. SHA pins, holdout separation, bounds, and older request behavior were retained.
```

### Turn 5
**Action:**
```
Copy the pointer-published fixture to port_mounts/persona-native-wizard-registered-fit/Relocated Wizard QA and run target/debug/foreplay-player --scene "port_mounts/persona-native-wizard-registered-fit/Relocated Wizard QA/Scene.fscn" --headless --ticks 2. Verify actual source digest, approved reference digests, six exclusions and seven original holdout points.
```
**Observation:**
```
Player opened revision 0 with 8 controls, 1 original source skin and 1 original source clip, and completed two ticks. Native reported held-out front 18.598→16.876 px, profile 23.119→21.557 px, and zero saturated controls.
```

## Verifier Notes
Exact-source native Wizard panel exercised through AccessKit-derived pointer input; the independent full workspace Cargo gate was separately queued. Initial calibration and source-vertex review remain external to the native fit button, and individual mouth errors remain.
