# 2026-12-20T22-10-28Z_persona_petite_paired_appearance

- **Timestamp:** `2026-12-20T22:10:28Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `character-asset-interoperability`
- **Verifier:** `PASS` via `uv run --offline --with numpy python scripts/bake-persona-petite-pose.py "$original_glb" /tmp/persona-petite-parity.L6ER8S "$rebake_glb"; cmp of rebaked GLB and receipt; persona-humanoit publish/verify/save-project; native Player --scene "$scene" --headless --ticks 180 and exact Player module matched-camera probe` (repaired=True)

## Task
Verify actual Petite 01 Humanoit recipe and portable Persona GLB at rest and in a supported pose, with exact eye, hair and outfit evidence.

## Context
fp-engine local Persona stage 3. User GLB is the original appearance checkpoint. Humanoit save is a reconstruction from the matching shipped recipe and existing authorized installed Shadow Blonde data.

## Trajectory
### Turn 1
**Action:**
```
Search the local Persona and Companion sources. Run an isolated Humanoit body evaluator against the shipped `asian` recipe in its supported poses and compare with `Petite-01.glb`.
```
**Observation:**
```
The user-supplied export had no adjacent saved project. Its 56,742 body/face vertices independently match the shipped `asianFitted` recipe exactly. All body indices and packed body UVs also matched.
```

### Turn 2
**Action:**
```
Install the existing Humanoit QA dependencies in a scratch checkout, start its loopback-only Vite backend, and execute scripts/capture-persona-petite-humanoit.mjs with an isolated browser profile.
```
**Observation:**
```
The initial Vite command lacked development dependencies. Offline npm ci hit uncached package metadata, and the copied lockfile did not match for npm ci. npm install in the scratch checkout resolved them. QA applied the authorized installed Shadow Blonde groom, saved the reconstructed project, reopened it, and captured both the recipe and original/posed portable GLBs across the three view cameras.
```

### Turn 3
**Action:**
```
Run scripts/sample-persona-petite.mjs and scripts/bake-persona-petite-pose.py on the genuine export and isolated 12-degree Humanoit head pose. Repeat the bake and compare both generated files using cmp.
```
**Observation:**
```
The one-channel derivative retained all 59,742,592 original binary bytes as a prefix and re-encoded identically on replay. The bake retained all three 342-joint skins and measured 0.12944 mm maximum shape-effect error.
```

### Turn 4
**Action:**
```
Run persona-humanoit publish, verify and save-project against the reconstructed upstream archive and the original GLB. Compare the source bytes, project archive and embedded asset digest.
```
**Observation:**
```
The native handoff copied the source GLB exactly and the recreated Humanoit archive saved back byte-identically. The exact 6,100,180-byte 20,000-strand Shadow Blonde attachment and both Sand garment recipes survived.
```

### Turn 5
**Action:**
```
Open the separate native posed scene with /private/tmp/foreplay-persona-player.pHrsTz/player --scene "$scene" --headless --ticks 180. Build the exact Player module probe using a dependency set with the latest super-persona CharacterSource API and compare captured native geometry to the oracle.
```
**Observation:**
```
Player reported one clip and three skins and completed 180 ticks. The first scratch link used stale super-persona metadata, which lacked the current matches_glb_bytes method. Linking the current rlib repaired it. The native probe captured six Metal views, matched all 18 primitive UV arrays, preserved all opaque triangles and both rigged outfits, and reproduced the head-turn shape effect within 0.12941 mm.
```

### Turn 6
**Action:**
```
Compare original/shared Humanoit and native coverage and assemble the reproducible matched-camera evidence.
```
**Observation:**
```
Portable Player retained 18,580 of 30,794 hair triangles and 8,294 of 14,976 brow triangles after its alpha cutoff. Humanoit retained the original glTF anisotropy material, and Player has no corresponding portable binding. The two boards include all 18 captures.
```

## Verifier Notes
Exact source handoff and named attachment behavior pass. Portable head-turn proof leaves blend/anisotropy parity and live groom/wardrobe evaluation open.
