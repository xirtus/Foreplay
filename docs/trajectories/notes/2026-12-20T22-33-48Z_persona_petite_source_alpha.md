# 2026-12-20T22-33-48Z_persona_petite_source_alpha

- **Timestamp:** `2026-12-20T22:33:48Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-character-rendering`
- **Verifier:** `PASS` via `/tmp/persona-alpha-cards.MifRdH/alpha-smoke && python3 /tmp/persona-alpha-cards.MifRdH/build-petite.py` (repaired=True)

## Task
Honor Petite 01 source alpha in the native Player while preserving exact author geometry, and verify captured and GPU-resident results.

## Context
fp-engine local Mac Metal. User-supplied Petite GLB and the earlier separately baked head-turn derivative are immutable. Only the opted-in imported raster path is in scope.

## Trajectory
### Turn 1
**Action:**
```
Inspect Player portable_persona/glb.rs and the unified raster imported material and viewport pass.
```
**Observation:**
```
Player classified both MASK and BLEND using a centroid discard, losing 12,214 Petite hair-card triangles.
```

### Turn 2
**Action:**
```
Patch portable_persona/glb.rs, imported_material.rs, unified_pipeline.rs and the forward transparent vertex and fragment shaders.
```
**Observation:**
```
Opted-in BLEND primitives retain source triangle order, source culling and pixel alpha. Their HDR draws use opaque depth, direct scene lighting and back-to-front material draw ordering.
```

### Turn 3
**Action:**
```
Run /tmp/persona-alpha-cards.MifRdH/validate against transparent_vertex.wgsl and the composed transparent fragment and shared lighting module.
```
**Observation:**
```
Both WGSL modules passed Naga parsing and validation.
```

### Turn 4
**Action:**
```
Compile the exact renderer regression as a standalone smoke against the workspace foreplay-render rlib and run /tmp/persona-alpha-cards.MifRdH/alpha-smoke.
```
**Observation:**
```
The first run measured extra dielectric specular in the expected emission-only overlap. Clearing direct light after the opaque occlusion comparison made the independent pure-alpha expectation exact. Final hardware run exited 0 and matched the GPU-resident and blocking frame pixels.
```

### Turn 5
**Action:**
```
python3 /tmp/persona-alpha-cards.MifRdH/build-petite.py
```
**Observation:**
```
After linking a matching serde_core trio and current super-persona metadata, the native Player probe reopened the study and captured six Metal frames plus a GPU-resident profile. All 18 source UV arrays and both eyes, all 11 garment sections and full 30,794 hair-card triangle counts passed.
```

### Turn 6
**Action:**
```
Compare the paired profile pixels and SHA-256 of both original GLBs.
```
**Observation:**
```
The rear hair patch rose from 6,372 to 6,603 covered pixels. All 409,600 profile pixels match between the resident and blocking paths. The original GLB and pose GLB hashes stayed equal to their earlier verified values.
```

### Turn 7
**Action:**
```
cargo test --offline --locked -p foreplay-render --lib unified_source_alpha_blends_in_depth_order_in_capture_and_resident_frames --jobs 2
```
**Observation:**
```
This earlier workspace invocation exited 101 compiling a separate foreplay-persona Matsynth module with an unresolved foreplay_matsynth dependency. Exact-path standalone hardware capture and test are independently verified.
```

### Turn 8
**Action:**
```
git diff --check; rustfmt --check --edition 2024 --config skip_children=true scripts/verify-persona-petite-playback.rs crates/foreplay-render/src/unified_pipeline/transparent_material.rs
```
**Observation:**
```
Both formatting checks exited 0.
```

## Verifier Notes
Real Metal hardware for the exact renderer test and current portable Player import, including ZeroCopyGpuOnly. The earlier ordinary workspace Cargo test hit a separate dependency change.
