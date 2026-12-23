# 2026-12-20T07-36-45Z_andreas_humanoit_open_bundle

- **Timestamp:** `2026-12-20T07:36:45Z`
- **Teacher:** `openai/gpt-6-codex` (`cot_access=none`, `effort=n/a`)
- **Domain:** `humanoit-character-authoring`
- **Verifier:** `PASS` via `HUMANOIT_PACKAGES_ROOT=/Users/xmacbookm5/Humanoit/PrivateAssets/Companion/Packages node verify-andreas-project.mjs /Users/xmacbookm5/Projects/persona/tribo/Andreas-Humanoit/Andreas.humanoit` (repaired=True)

## Task
Give Andreas a direct Open file in Humanoit, equivalent to how the fuller-figured study was opened, with editable face and body.

## Trajectory
### Turn 1
**Action:**
```
HUMANOIT_PACKAGES_ROOT=/Users/xmacbookm5/Humanoit/PrivateAssets/Companion/Packages node cook-andreas-humanoit.mjs
```
**Observation:**
```
Used the original Andreas Tripo GLB and an assumed 178 cm study scale. Fitted 22 facial regions and a 54,412-vertex body. The registered surface p95 distances were 1.10 mm fit-to-scan and 5.08 mm scan-to-fit. Packed both fitted DNA attachments into one Humanoit archive.
```

### Turn 2
**Action:**
```
HUMANOIT_PACKAGES_ROOT=/Users/xmacbookm5/Humanoit/PrivateAssets/Companion/Packages node verify-andreas-project.mjs /tmp/persona-andreas-humanoit/Andreas.humanoit
```
**Observation:**
```
The real project reader rejected an extraneous attachment-size value above the generic numeric limit. Rebuilt using the filename-plus-digest attachment metadata written by Humanoit.
```

### Turn 3
**Action:**
```
Render the scan and fitted face in front and profile with Blender Workbench.
```
**Observation:**
```
The fitted face retains the major profile and front contours with visible local differences in eyelid and cheek relief. The Persona GLB materials and UE5 rig were not transferred into the Humanoit study.
```

### Turn 4
**Action:**
```
HUMANOIT_PACKAGES_ROOT=/Users/xmacbookm5/Humanoit/PrivateAssets/Companion/Packages node verify-andreas-project.mjs /Users/xmacbookm5/Projects/persona/tribo/Andreas-Humanoit/Andreas.humanoit
```
**Observation:**
```
The final archive reopened through Humanoit's readProject. Both checksummed assets were loaded in the runtime order and tested with the 22-region face, 342 body joints, editable gaze and blink.
```

## Verifier Notes
Run in /tmp/persona-humanoit-import-audit. Used an isolated IndexedDB shim for the file-open and attachment path.
