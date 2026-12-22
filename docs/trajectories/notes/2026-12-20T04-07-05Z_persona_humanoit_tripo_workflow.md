# 2026-12-20T04-07-05Z_persona_humanoit_tripo_workflow

- **Timestamp:** `2026-12-20T04:07:05Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `human-character-authoring`
- **Verifier:** `PASS` via `cd /tmp/persona-humanoit-import-audit && HUMANOIT_PACKAGES_ROOT=/Users/xmacbookm5/Humanoit/PrivateAssets/Companion/Packages node verify-local-scans.mjs && HUMANOIT_PACKAGES_ROOT=/Users/xmacbookm5/Humanoit/PrivateAssets/Companion/Packages node cook-bald-female.mjs && cmp "/tmp/persona-humanoit-female-candidate/Tripo-Bald-Female-Body-Study.dna" "/Users/xmacbookm5/Projects/persona/humanoit/Tripo-Bald-Female-Body-Study.dna"` (repaired=True)

## Task
Check whether Humanoit can rig native Tripo geometry, preserve the male physique, and try the newly provided bald female in Humanoit.

## Context
Humanoit 1.1.0 source 29ef3b4d and installed character-5.9 package. Used local input GLBs and public code. No provider jobs, source replacements, or paid operations were started.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Follow the product import and fitting paths to distinguish editable template geometry from a directly skinned source.
**Action:**
```
Inspect docs/browser-and-mcp.md, skills/humanoit-tripo/SKILL.md, src/app/dialogs.js, src/conform/topology.js, src/conform/apply.js and src/conform/body.js at upstream 29ef3b4d.
```
**Observation:**
```
Custom mesh fits Humanoit template geometry; checked Conform import requires matching topology and matching joints to import joints. Direct generic GLB import can also route to the garment workflow.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Run the shipped geometry parser and body solver on both local sources without modifying projects.
**Action:**
```
cd /tmp/persona-humanoit-import-audit && HUMANOIT_PACKAGES_ROOT=/Users/xmacbookm5/Humanoit/PrivateAssets/Companion/Packages node verify-local-scans.mjs
```
**Observation:**
```
The first run missed the pack in the default developer path. Pointed the official loader at the existing Companion package root. REPORT {"name":"muscular man 3d model.glb","sourceVertices":5581,"fitVertices":54412,"fitTriangles":108820,"p95FitToScan":3.230865478515625,"p95ScanToFit":10.39339542388916,"within5mmFitToScan":0.961240167610086,"fittedWith":4} REPORT {"name":"09cc9a41-8b70-4262-a7bf-866d2ad16253.glb","sourceVertices":2531687,"fitVertices":54412,"fitTriangles":108820,"p95FitToScan":1.7627347707748413,"p95ScanToFit":1.4735548496246338,"within5mmFitToScan":0.9710909358229802,"fittedWith":4}
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Exercise a Humanoit-editable candidate on the denser female scan while preserving the original GLB.
**Action:**
```
cd /tmp/persona-humanoit-import-audit && HUMANOIT_PACKAGES_ROOT=/Users/xmacbookm5/Humanoit/PrivateAssets/Companion/Packages node cook-bald-female.mjs && cmp "/tmp/persona-humanoit-female-candidate/Tripo-Bald-Female-Body-Study.dna" "/Users/xmacbookm5/Projects/persona/humanoit/Tripo-Bald-Female-Body-Study.dna"
```
**Observation:**
```
VERIFIED {"source":"/Users/xmacbookm5/Projects/persona/tribo/09cc9a41-8b70-4262-a7bf-866d2ad16253.glb","heightCm":166,"sourceVertices":2531687,"fitVertices":54412,"faceFitted":false,"p95FitToScanMm":1.7627347707748413,"p95ScanToFitMm":1.4735548496246338,"nativePriorCount":288,"decodedBytes":4226601} The shipped DNA parser reopened the 4.2 MB body project asset with 288 fitted prior values. It is a body identity with Humanoit eyes and head available through the standard template, and contains no new fitted facial likeness.
```

## Verifier Notes
All component commands passed in order. The cook used its temporary output paths on the first successful pass. Work stayed local and no active Humanoit document was changed.
