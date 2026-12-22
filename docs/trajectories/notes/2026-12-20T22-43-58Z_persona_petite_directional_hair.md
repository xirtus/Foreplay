# 2026-12-20T22-43-58Z_persona_petite_directional_hair

- **Timestamp:** `2026-12-20T22:43:58Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-character-rendering`
- **Verifier:** `PASS` via `cargo test --offline --locked -p foreplay-render --lib unified_source_alpha --jobs 2 && uv run --offline --with pillow --with numpy python /tmp/persona-alpha-cards.MifRdH/compare-aniso.py` (repaired=True)

## Task
Audit the supplied Humanoit hairstyle options and restore the original Petite direct-light anisotropy in the existing native blended raster pass.

## Context
Pinned Humanoit commit 29ef3b4d429ff6211194d36fe369158e784d0e1c. User GLB is reference-owned and immutable. Current Player packed draw geometry supports primary UV and normals.

## Trajectory
### Turn 1
**Action:**
```
Load libraryItems from /tmp/humanoit-repo/services/content-catalog.mjs in Node and search local Persona and Humanoit hairstyle exports.
```
**Observation:**
```
Only shadow-blonde is advertised as a Companion hairstyle. Existing Persona alternatives are the skinned MHR scalp crop and the local MC Tina authored MessyWavy groom. The other two pictured browser styles had no identified local export.
```

### Turn 2
**Action:**
```
Read Khronos KHR_materials_anisotropy documentation and decode the real Petite GLB material, texture sampler, indices, tangent and UV accessors.
```
**Observation:**
```
Hair strength 0.482, direction map index 6 and 30,794 nondegenerate primary UV triangles. Area-weighted derivative tangent direction median 4.76 degrees, P90 15.06 degrees and handedness agreement 99.63 percent.
```

### Turn 3
**Action:**
```
Patch Player glTF extension intake and shared imported material binding; add direct-light anisotropic GGX branch in unified raster WGSL.
```
**Observation:**
```
Blend-only direct shading uses the original linear RG direction and B strength field, rotation, texture wrapping and base-level filtering. Other draws use a shared zero-strength uniform.
```

### Turn 4
**Action:**
```
Run /tmp/persona-alpha-cards.MifRdH/validate /tmp/persona-alpha-cards.MifRdH/anisotropy_fragment.wgsl.
```
**Observation:**
```
The exact composed WGSL passed Naga parsing and validation.
```

### Turn 5
**Action:**
```
cargo test --offline --locked -p foreplay-render --lib unified_source_alpha --jobs 2
```
**Observation:**
```
2 passed. Renderer verified blend/depth/resident behavior, linear strength-zero neutrality, directional modulation and 90 degree rotation.
```

### Turn 6
**Action:**
```
python3 /tmp/persona-alpha-cards.MifRdH/build-anisotropy.py
```
**Observation:**
```
Initial scratch link needed the same serde_core build for serde and serde_json. Reusing matching deps and correcting scratch crate labels allowed the actual Player modules and current renderer to bind.
```

### Turn 7
**Action:**
```
python3 /tmp/persona-alpha-cards.MifRdH/prepare-aniso.py; run petite-aniso --source-blend against the three scratch studies
```
**Observation:**
```
The control and source GLB share the exact binary chunk and differ only in the documented strength JSON. Untouched original source, strength zero and repeated original each opened with six Metal views plus a resident profile. All seven source renders repeated byte-for-byte.
```

### Turn 8
**Action:**
```
uv run --offline --with pillow --with numpy python /tmp/persona-alpha-cards.MifRdH/compare-aniso.py
```
**Observation:**
```
The baseline and source have byte-identical geometry captures and unchanged source files. The resident profile changed only within the region above row 220, totaling 3625 changed pixels at max 12 levels. The blocking profile differs from the resident in 9 pixels at max 8 levels. The local comparison board uses the GPU-resident profiles.
```

### Turn 9
**Action:**
```
git diff --check; rustfmt --check --edition 2024 --config skip_children=true crates/foreplay-player/src/portable_persona/glb.rs crates/foreplay-render/src/unified_pipeline/imported_material.rs
```
**Observation:**
```
Both pass. Repeated Cargo test after the final edit passes both tests in 3.01 seconds.
```

## Verifier Notes
Actual Metal. Scope is blended direct raster and primary-UV derivative tangents. Separate source assets and renderer release evidence are kept local.
