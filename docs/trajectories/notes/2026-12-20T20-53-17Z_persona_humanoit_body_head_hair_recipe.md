# 2026-12-20T20-53-17Z_persona_humanoit_body_head_hair_recipe

- **Timestamp:** `2026-12-20T20:53:17Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `rust-character-interoperability`
- **Verifier:** `PASS` via `cargo test --manifest-path /tmp/persona-recipe-upstream.7aWlxl/Cargo.toml --offline --test humanoit_project --test humanoit_handoff -j 3` (repaired=True)

## Task
Extend the exact Humanoit project handoff with typed body, face, neck and hair edits, then verify a real project reevaluates with the upstream solver.

## Trajectory
### Turn 1
**Action:**
```
Inspect pinned Humanoit 29ef3b4d upstream proportions.js, head/catalog.js, neck.js, hair-studio/curves.js, storage.js and the three real local project archives.
```
**Observation:**
```
Existing paired GLBs contain baked body/head geometry. Real source archives have Epic v3 recipes and no authored groom or nondefault body/head sliders. Upstream defines the exact typed maps, units, limits and Studio groom parameters.
```

### Turn 2
**Action:**
```
Implement HumanoitRecipeEdits, raw-field archive updates, recipe-checkout and recipe-save plus regression tests for legacy proportions, range guards, source state and stale revision handling.
```
**Observation:**
```
Test build caught one raw-string delimiter accidentally closed by a hex color and one Result comparison that assumed serde_json Error supported equality. Fixed the delimiter and used predicate matching. Seven archive and five handoff tests passed afterward.
```

### Turn 3
**Action:**
```
Install the pinned upstream source dependencies in a temporary clone. Point HUMANOIT_PACKAGES_ROOT at the user-authorized installed Companion character package. Run the official ZIP digest validator and readProject on a real Andreas derivative.
```
**Observation:**
```
The short npm ci path encountered an upstream package-lock workspace mismatch. Normal install in the isolated clone succeeded. The official modules accepted the new Waist, Shoulder, Jaw, Nose, Neck and Waves values, with both original DNA attachments byte-identical.
```

### Turn 4
**Action:**
```
Re-register the real body and face DNA with Humanoit loadEpic, enableReference, enableHead and readIdentity. Evaluate before/after snapshots with calculate and run the genuine Waves preset/style/projector/children/follower pipeline.
```
**Observation:**
```
Moved 42,307 body vertices, 273 joints, and 6,676 head vertices. Generated 8,100 fitted fibers. The independent hairstyle length comparison changed all 480 tips and held all 480 roots fixed. Actual neutral and edited diagnostic arrays are in the fixture directory.
```

### Turn 5
**Action:**
```
Render original and edited diagnostic meshes in the packaged native Persona inspector and replay recipe-save from the rebuilt executable. Compare the second archive byte-for-byte and verify the original paired files against the local user originals.
```
**Observation:**
```
Native front and profile preview commands succeeded. The final replay matched the inspected edited archive. The original paired GLB and editable project retained their exact original bytes.
```

## Verifier Notes
Twelve exact-source Rust tests and a real upstream solver replay through installed Companion assets. Native Persona preview renders diagnostic upstream-evaluated geometry; native live Humanoit body/head/groom solvers remain open.
