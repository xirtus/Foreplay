# 2026-12-20T21-02-26Z_persona_native_jaw_nose_basis

- **Timestamp:** `2026-12-20T21:02:26Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `character-deformation`
- **Verifier:** `PASS` via `uv run --offline --with numpy python scripts/bake-persona-head-basis.py "/tmp/persona-native-head-basis.dUJcQX/Andreas native rest.glb" /tmp/persona-native-head-basis.dUJcQX "/tmp/persona-native-head-basis.dUJcQX/Andreas editable head reverified.glb" --mesh 2 --max-error-mm 0.01` (repaired=True)

## Task
Sample and verify an actual native head control slice against the original Humanoit semantic solver without applying incompatible deltas to the Tripo source.

## Trajectory
### Turn 1
**Action:**
```
Inspect the actual paired Andreas GLB and evaluate the installed upstream Humanoit model using the original attached body and face DNA.
```
**Observation:**
```
The Tripo skin mesh has 15,240 vertices. The evaluated Humanoit body has 54,412 welded vertices and a 24,049-vertex native head. Its matching UV-split surface has 56,742 vertices and 342 joints, so the Tripo mesh cannot accept these deltas by index.
```

### Turn 2
**Action:**
```
Build a separate neutral native-topology clay reference from the official evaluated position arrays and exporter rig helpers. Sample jaw width and nose width at each signed ±64 endpoint and four held-out singles or combinations.
```
**Observation:**
```
The reference stores original Humanoit UVs and skinning for the evaluated identity. All baseline and response samples retain the same expanded vertex order. Mesh 0 selected an eye and correctly failed neutral layout validation; the matching surface is mesh 2.
```

### Turn 3
**Action:**
```
Run scripts/bake-persona-head-basis.py with the exact-matching mesh 2, then compare JSON and complete old BIN payload. Replay the helper and compare resulting GLB/receipt byte-for-byte.
```
**Observation:**
```
All four endpoints had zero float32 error. The largest of the four held-out errors was 0.0002394658368 mm. The appender retained UVs, weights, rig and inverse binds, materials, diagnostic eyes, and all original BIN bytes. Both user originals kept their original checksums.
```

### Turn 4
**Action:**
```
Inspect the native rest, animated-by-morph and upstream reference variants in packaged Persona. Rebuild the reference pose using the same morph path to avoid a normal-generation difference. Run the Persona-capable Foreplay Player on the saved held-out revision.
```
**Observation:**
```
Rest images were exactly pixel-identical. Both morph-path versions of the mixed held-out pose differed by more than 2 RGB levels in 2 pixels. Foreplay Player loaded revision 1 with 2 controls, 1 skin, and advanced 2 ticks.
```

## Verifier Notes
The exact upstream numeric and native render checks cover the two signed control axes and four held-out samples in the −64 to +64 domain. The older Tripo mesh and its source materials remain untouched and require separate topology mapping.
