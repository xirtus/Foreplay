# 2026-12-21T00-40-22Z_persona_perspective_real_camera_qa

- **Timestamp:** `2026-12-21T00:40:22Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-persona`
- **Verifier:** `PASS` via `CARGO_TARGET_DIR=/tmp/persona-offline-wizard.xJd8U2/build-target cargo build --offline --locked --example persona-face-fit -p super-persona --jobs 2; python3 -B scripts/verify-persona-face-fit.py <built-example> <MHR GLB> <scratch/cargo-perspective> --perspective; python3 -B scripts/verify-persona-face-fit.py <built-example> <MHR GLB> <scratch/cargo-orthographic>; PERSONA_OFFLINE_WIZARD_STUDY=<scratch/real-camera-qa> <exact-source panel-gate> native_wizard_reviews_and_rejects_real_camera_qa --ignored --nocapture` (repaired=True)

## Task
Support calibrated perspective front/profile face fitting and exercise a released real-camera pair while preserving photographed input privacy.

## Context
Native Persona MHR authored-control fitter, the controlled synthetic MHR fixture and one anonymized HSRD-100 capture by Digital Reality Lab, CC BY 4.0. The real photographs and locator data remain in scratch. No provider services, accounts or paid jobs.

## Trajectory
### Turn 1
**Action:**
```
Check the primary terms and released camera metadata for several real-face datasets.
```
**Observation:**
```
Several datasets restrict use to noncommercial research or require account access. Digital Reality Lab's HSRD-100 release explicitly allows reuse under CC BY 4.0 and documents participant release. One released capture includes 112 original photographs, per-camera XMP and corresponding masks.
```

### Turn 2
**Action:**
```
Extend the Rust fit request with rectified calibrated perspective cameras and add a corresponding independent projection mode to the existing verifier.
```
**Observation:**
```
The existing orthographic route remains usable. The perspective branch uses supplied intrinsics and a fixed rigid transform, constrains authored weights and checks depth, transform validity and the split between fit and held-out vertices.
```

### Turn 3
**Action:**
```
Build persona-face-fit in the existing shared target and run both verifier projections against the immutable clothed MHR GLB.
```
**Observation:**
```
Perspective holds improved from 4.175 to 0.162 px in front and 3.497 to 0.155 px in profile, with a maximum recovered control error of 0.01788. Orthographic regression passed at 4.080 to 0.159 px and 4.226 to 0.157 px. Invalid transforms, depth and mixed metadata were rejected.
```

### Turn 4
**Action:**
```
Fetch selected public HSRD-100 members with byte ranges and validate ZIP CRCs. Rectify scratch crops from the studio's locked XMP poses and exact focal/Brown3 calibration, then pin the reference digests.
```
**Observation:**
```
The first shell range request used unsupported equals syntax; a positional argument recovered the 64 KiB central directory with HTTP 206. Calibrated pairs separated by 77.27 and 61.05 degrees were selected. Raw images and local detector data stayed in scratch.
```

### Turn 5
**Action:**
```
Measure real-photo fit from fixed author-independent cameras and separate anatomical alignment anchors.
```
**Observation:**
```
At 77.27 degrees held-out RMS rose 50.59 to 53.96 px front and 40.56 to 44.43 px profile. At 61.05 degrees front improved 31.50 to 21.36 px while profile rose 53.91 to 55.01 px. Four of five controls reached limits in both runs.
```

### Turn 6
**Action:**
```
Check detected candidates by calibrated triangulation across overlapping views and compare the selected profile pixels against the studio mask.
```
**Observation:**
```
Nearby-view triangulated tracks reprojected within 8.6 px, while corresponding E06 lip suggestions differed by 101–150 px from the independent reprojection. The lower lip and chin candidates were 56.8 and 26.1 px beyond the rectified profile foreground edge.
```

### Turn 7
**Action:**
```
Attach the rejected real-camera proposal through the exact native Wizard panel in a scratch pointer test and attempt publication after requesting changes.
```
**Observation:**
```
Both geometric warnings were shown along with four controls at bounds. Wizard saved changes-requested, kept final assembly pending and refused publication. No real-person character exists from these QA inputs. Source assembly bytes stayed identical.
```

## Verifier Notes
The projection, holdout verifier and exact native rejection passed. The real human shape acceptance gate remains open because both photographed pairs regressed in profile and four controls saturated. HSRD-100 by Digital Reality Lab, CC BY 4.0, https://huggingface.co/datasets/digitalrealitylab/HSRD-100.
