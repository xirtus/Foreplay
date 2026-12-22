# 2026-12-21T01-11-23Z_persona_calibrated_landmark_evidence

- **Timestamp:** `2026-12-21T01:11:23Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `python3 -B scripts/verify-persona-face-fit.py <exact-fitter> <MHR GLB> <scratch/verify-evidence-perspective> --perspective; python3 -B scripts/verify-persona-face-fit.py <exact-fitter> <MHR GLB> <scratch/verify-evidence-orthographic>; PERSONA_OFFLINE_WIZARD_STUDY=<scratch/corroborated-AB02> <exact-source evidence-panel-gate> native_wizard_exposes_correspondence_exclusions_and_rejects_exhausted_fit --ignored --nocapture; PERSONA_OFFLINE_WIZARD_STUDY=<scratch/evidence-legacy-positive> <exact-source evidence-panel-gate> native_wizard_reviews_and_publishes_the_fitted_mhr_study --ignored --nocapture` (repaired=True)

## Task
Reject unsupported photographed face landmarks before optimization and verify whether the existing calibrated real-camera fixture can support an acceptable editable fit.

## Context
Native Persona face fitter and Wizard, shared dependency artifacts, existing clothed MHR test source, local HSRD-100 by Digital Reality Lab (CC BY 4.0) QA capture. No account, private photos, remote provider jobs, or product publication.

## Trajectory
### Turn 1
**Action:**
```
Review the prior HSRD-100 capture and compare actual detector observations against triangulated corroboration from two independent views.
```
**Observation:**
```
Archived real-camera calibration and decoded photographs were reused in scratch. The same-capture AB02 foreground mask was retrieved as one verified 78 KiB archive member. No large source image set or geometry pack was downloaded again.
```

### Turn 2
**Action:**
```
Add optional foreground run masks and independent perspective observations to the native fitter's input contract. Check candidate visibility, ray crossing, source reprojection and candidate reprojection before passing any sample to the optimizer.
```
**Observation:**
```
The evidence path preserves the old orthographic and perspective inputs, scores only accepted measurements, keeps holdout vertices out of training, and reports rejected candidates. The 77.27-degree profile was denied at preprocessing with one valid training point and zero holdouts.
```

### Turn 3
**Action:**
```
Run the native fitter on the already-staged 61.05-degree pair using fixed support tolerances and six independent registration anchors. Compare a four-mode and an eight-mode basis selected only from training-point response.
```
**Observation:**
```
The four-mode fit held out three front and four profile marks, reduced front RMS 50.80 to 37.62 px and profile 50.85 to 40.29 px, and hit 3/4 control limits. The eight-mode fit reduced RMS to 36.66 and 39.75 px but hit 7/8 limits. Both real-fit proposals were deemed unsuitable for publication.
```

### Turn 4
**Action:**
```
Drive positive and negative evidence cases against exact current Rust code and the existing clothed MHR verification asset.
```
**Observation:**
```
The synthetic fixture rejected one outside-mask point and one geometrically inconsistent point, then scored the independent front and profile holdouts under 0.22 px. With the profile corroboration removed, it returned no proposal. The legacy orthographic verifier passed.
```

### Turn 5
**Action:**
```
Expose the pinned per-view rejection counts in the native Wizard and run its exact real-camera pointer workflow.
```
**Observation:**
```
The initial scratch compile linked a foreplay_persona build predating SecondaryMotionProfile. Selecting current shared-target dependency artifacts resolved the compile. Wizard rendered three exclusions in each view and three of four controls at their limit, saved Request fit changes, left final assembly pending and refused Publish. The input GLB remained byte-identical.
```

### Turn 6
**Action:**
```
Rerun the original synthetic native Wizard publication gate after adding the optional rejection counts.
```
**Observation:**
```
Wizard published the isolated synthetic fixture at revision 18, with all eight inputs and five live face controls, and returned the handoff to Place in scene.
```

## Verifier Notes
Evidence rejection, end-to-end review non-publication, and synthetic controls passed. A real fit with acceptable residuals and sufficient head-control range remains open. Capture source https://huggingface.co/datasets/digitalrealitylab/HSRD-100.
