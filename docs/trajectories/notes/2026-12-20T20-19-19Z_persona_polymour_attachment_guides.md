# 2026-12-20T20-19-19Z_persona_polymour_attachment_guides

- **Timestamp:** `2026-12-20T20:19:19Z`
- **Teacher:** `openai/gpt-6` (`cot_access=none`, `effort=n/a`)
- **Domain:** `rust-character-attachment-editing`
- **Verifier:** `PASS` via `cargo test --offline --manifest-path /tmp/persona-sculpt-verify.tM6oVB/Cargo.toml persona_sculpt` (repaired=False)

## Task
Verify a Polymour garment round trip on real rigged assets and add a constrained guide-root proposal that reopens natively.

## Trajectory
### Turn 1
**Action:**
```
Run scripts/verify-persona-sculpt-attachment.py with packaged persona-sculpt, the local Polymour sex-3d MCP OBJ runner, and the bundled MHR Studio Shorts, Petite jacket, and saved native Petite hair-card assets.
```
**Observation:**
```
1,231 MHR shorts vertices, 22,876 Petite sleeve vertices, and 29,999 saved Petite card vertices moved exactly. Other GLB metadata and the original BIN prefix passed exact checks, including three skins, eight unrelated meshes and 887 saved guide bindings on Petite. No-op output was byte-identical and amended revisions were refused.
```

### Turn 2
**Action:**
```
Implement and test persona-sculpt groom-list, groom-propose, and groom-apply. Execute Cargo bridge tests with exact source links.
```
**Observation:**
```
Four bridge tests passed. The native Petit source contains 887 authenticated-by-source-fingerprint guide anchors; editing node 17 primitive 0 guide 0 left 886 peers and all BIN bytes exact. Stale proposal generated no output.
```

### Turn 3
**Action:**
```
Run Persona Studio ForeplaySandbox --persona-source on baseline and edited GLBs at the same 512x512 profile camera. Rerun baseline and render an edited head turn at groom:18.
```
**Observation:**
```
All three native forms restored 887 roots, with zero fitted or unresolved. FFmpeg-decoded images showed 32 localized pixels above 2 RGB levels in the edit and zero above that threshold on the baseline repeat.
```

## Verifier Notes
Four exact-source bridge tests plus real headless Polymour garment and hair-card gates and packaged native Persona gallery render. Root offset edits are scoped to existing guide anchors with fixed scalp triangle binding.
