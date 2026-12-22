# 2026-12-20T22-55-38Z_persona_neutral_photo_geometry_qa

- **Timestamp:** `2026-12-20T22:55:38Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo test --offline --locked -j2 -p super-persona --test offline_wizard; PERSONA_OFFLINE_WIZARD_STUDY="$met_work/project" "$met_work/panel-gate" native_wizard_reviews_and_rejects_marble_geometry_qa --ignored --nocapture; PERSONA_OFFLINE_WIZARD_STUDY="$met_work/positive-control" "$met_work/panel-gate" native_wizard_reviews_and_publishes_the_fitted_mhr_study --ignored --nocapture; "$met_work/legacy-gate" "$met_work/positive-control"` (repaired=True)

## Task
Validate the native MHR front/profile fit with a neutral same-object photo fixture and verify that the Wizard makes regressions visible during review.

## Context
Foreplay native WizardPanel and Super Persona, exact clothed MHR LOD1 assembly, and two Open Access photographs of Met accession 07.286.116. Local geometry QA only. No private inputs, user asset changes, or external jobs.

## Trajectory
### Turn 1
**Action:**
```
Retrieve the accession record for Met object 247994 and inspect the paired studio photographs DP-14287-059 and DP-14287-060.
```
**Observation:**
```
The API marked accession 07.286.116 public domain. Both 514 × 624 views show the same unnamed marble head. The fixture was staged solely for local geometric QA.
```

### Turn 2
**Action:**
```
Review the visible model and photograph correspondences, pin the exact reviewed PNGs and source GLB, split independent camera, training and held-out samples, then run calibrate-met.py.
```
**Observation:**
```
Six front and five profile eyelid/ear camera anchors yielded 6.16 and 8.52 px RMS respectively. Camera models were estimated weak perspective with no original lens calibration. Locked out-of-sample vertices did not appear in training. The scratch and original MHR GLBs shared SHA-256 249070a091ccef74e217f6c76caa28cd21e44082c3ce35263e615be61bf9d871.
```

### Turn 3
**Action:**
```
Run native persona-face-fit on the scratch MHR wizard assembly and the pinned photograph landmarks.
```
**Observation:**
```
Front held-out RMS was 15.33 to 20.19 px and profile held-out RMS was 19.86 to 15.19 px. Three of six editable face controls reached their authored bounds. The specimen was unsuitable for validating a successful real-photo character fit.
```

### Turn 4
**Action:**
```
Add an explicit per-view holdout regression warning in the native Wizard and a derived optional control-endpoint count from the authored GLB ranges.
```
**Observation:**
```
The panel retains explicit artist review. The summary accepts previously saved snapshots lacking the count and validates recorded counts against the exact artifacts.
```

### Turn 5
**Action:**
```
Compile the current native WizardPanel and extend its scratch pointer-driven test with the real rejected proposal.
```
**Observation:**
```
The first test inspected accesskit button labels for static review messages and could not see the warning. Read the actual egui painted text in a fixed 1440 × 900 viewport instead. The test then observed Front holdout got worse and 3 of 6 controls at a limit.
```

### Turn 6
**Action:**
```
Drive Request fit changes and attempt Publish character through the same native panel.
```
**Observation:**
```
The saved face fit was changes-requested, assembly stayed pending, and publication returned a review-required error. No Persona character was created for the marble fixture.
```

### Turn 7
**Action:**
```
Run the existing shared offline_wizard suite, the positive synthetic native panel test, and the compatibility probe against a copy of an approved pre-count snapshot.
```
**Observation:**
```
Shared suite passed 3/3. The unchanged positive native fixture published revision 18, eight approved inputs and five editable controls, then Place in scene returned the published path. The older snapshot published and its bound summary refreshed without changing approval, source digest, or controls.
```

## Verifier Notes
Warning, rejection, retained positive publication, and legacy compatibility passed. The figures support a rejected geometric fit for this fixture, with one regressed view and three saturated controls. The camera estimates and a stylized statue cannot establish arbitrary real-photo fit quality.
