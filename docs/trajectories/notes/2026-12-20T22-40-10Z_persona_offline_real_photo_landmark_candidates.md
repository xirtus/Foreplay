# 2026-12-20T22-40-10Z_persona_offline_real_photo_landmark_candidates

- **Timestamp:** `2026-12-20T22:40:10Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `persona-photo-fitting`
- **Verifier:** `PASS` via `swiftc -warnings-as-errors scripts/detect-persona-photo-landmarks.swift -o /tmp/persona-photo-fit-fixture.4wDo9A/persona-photo-landmarks, followed by the final real-pair, EXIF and failure checks` (repaired=True)

## Task
Prove local real-photo landmark extraction for the Persona front/profile wizard without uploading project photos or applying an unreviewed fit.

## Context
macOS arm64, Apple Vision 2D facial landmark request revision 3, and two local copies of public archival photographs. Photo calibration and wizard publication remain separate.

## Trajectory
### Turn 1
**Action:**
```
Read Apple Vision API documentation and the two pinned Wikimedia archival source pages
```
**Observation:**
```
Apple Vision supplies region points in image coordinates. Wikimedia identifies both archival photos as U.S. federal government works. The exact source files were saved only under the local scratch directory.
```

### Turn 2
**Action:**
```
Run a scratch VNDetectFaceLandmarksRequest revision 3 probe on both real photos
```
**Observation:**
```
Each photo returned exactly one face. Face-relative output included a full set of candidate points. The profile was reported at 45 degrees, so the detector estimate is not used as camera calibration.
```

### Turn 3
**Action:**
```
Add scripts/detect-persona-photo-landmarks.swift and compile with swiftc -warnings-as-errors
```
**Observation:**
```
The tool emits image-space candidates and exact file receipts locally. The first test that compared differently oriented renderings observed a 2.75 pixel difference in nose landmarks.
```

### Turn 4
**Action:**
```
Normalize the EXIF image transform physically with ImageIO, then compile with swiftc -warnings-as-errors and run the archival pair and rejection checks
```
**Observation:**
```
The final pair produced 85 in-bounds candidates in front and 83 in profile, with two out-of-crop profile marks. The two lossless copies of the same face with differing EXIF orientation produced zero nose-point drift. Duplicate files, non-images, and photographs containing two faces were rejected without valid JSON output.
```

### Turn 5
**Action:**
```
Render the point review over the two archival images and inspect it
```
**Observation:**
```
The front observations stayed aligned with eyes, brows, nose, lips and contour. The profile included extrapolated positions on the occluded side, making visibility review and source-vertex mapping necessary before a calibrated fit.
```
