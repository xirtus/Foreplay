# 2026-12-20T23-07-49Z_persona_cast_skin_provenance

- **Timestamp:** `2026-12-20T23:07:49Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `foreplay-character-materials`
- **Verifier:** `PASS` via `uv run --offline --with numpy --with pillow python scripts/audit-persona-cast-skin.py "$persona_root" "$historical_masks" "$companion_library" "$new_audit_dir" and cmp JSON and three crop PNGs with saved evidence` (repaired=True)

## Task
Audit the existing donor transfer on three cast assets and test an isolated garment- and facial-detail-safe material contribution without updating source assets.

## Context
The local Persona workspace contains user-owned Tripo models, their published derivatives, Petite 01 as the baked donor, historical fit and mask evidence and a separate installed Porcelain package.

## Trajectory
### Turn 1
**Action:**
```
Inspect /tmp/persona-three-new.eS9Iwp/materials.py, stage.py, body fit receipts and all three texture-guard.npz files.
```
**Observation:**
```
The Lean and Bodybuilder workflows retained Tripo base color plus fine donor detail, fitted eye paint, adapted normal and roughness. The Pregnant workflow actually used fitted Petite albedo projection and replaced grid-baked roughness and normals. Its saved guard was UV coverage.
```

### Turn 2
**Action:**
```
Inspect Petite-01.glb and the pinned installed Companion texture records.
```
**Observation:**
```
The active Petite character material has 4096 by 2048 color, packed roughness and normal at texture slots 8, 7 and 9. The installed Soft Porcelain tile hashes match the three catalog pins. The Companion optical features and makeup features belong to the donor coordinate system.
```

### Turn 3
**Action:**
```
Implement scripts/audit-persona-cast-skin.py. Compare all active cast image blobs with the corresponding earlier cook and compare guarded decoded RGB.
```
**Observation:**
```
All nine image blobs match. Lean and Bodybuilder checked exact preserved decoded pixels, and both retained packed roughness R and B. No full semantic face or wardrobe masks are present on these derivatives.
```

### Turn 4
**Action:**
```
Replay the historical recipe with the installed NumPy, Pillow and SciPy in /tmp/persona-cast-skin-replay.HYj6kt using source assets by read-only path.
```
**Observation:**
```
Lean and Bodybuilder reproduced all six maps byte-for-byte. The initial Pregnant replay exposed its u8 joint accessor and VEC4 weights. Accepting those types in the audit reader allowed the independent Pregnant replay to reproduce all three maps byte-for-byte.
```

### Turn 5
**Action:**
```
Rasterize the original Lean forearm triangles, exclude atlas overlap with other triangles and historical protected eye/wardrobe domains, erode by twelve pixels and apply a subtle real Porcelain color detail inside the resulting crop.
```
**Observation:**
```
The test changed 32369 pixels of 72226 permitted after exclusions, with at most six channel levels of difference. Exactly zero of 16704990 protected pixels changed. No body map, GLB, character revision or outfit file changed.
```

### Turn 6
**Action:**
```
Repeat the final audit using the stored Historical masks directory, then cmp its JSON and all three PNG crops with the original local evidence. Run git diff --check and Python py_compile.
```
**Observation:**
```
All four artifacts reproduced byte-for-byte. Both repository checks passed.
```

## Verifier Notes
Exact material replay for all three cast examples and isolated derived texture crop only. No asset overwrite or live selection was performed.
