# 2026-12-16T19-50-00Z_ue5_pbr_textures_materials_extract

- **Timestamp:** `2026-12-16T19:50:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `ue5-asset-extraction`
- **Verifier:** `PASS` via `python3 scripts/ue_extract_pbr_textures.py --verify` (repaired=True)

## Task
Wave 41 (Lane 41A): Extract headless UE5 Texture2D PBR maps (<= 1024px PNG) and Material/MaterialInstanceConstant slot bindings for VoyagerThirdPersonShooter and FluidFlux.

## Context
Repo: deluxeSoftware/fp-engine, script: scripts/ue_extract_pbr_textures.py (GPL-3.0-only)

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect ue_surface_mesh.py, ue_surface_codec, and raw Texture2D/Material uassets to discover Source compression formats and graph exclusions.
**Action:**
```
Inspect properties.jsonl.gz, surface.jsonl.gz, and raw Texture2D/Material uasset exports in Voyager and FluidFlux.
```
**Observation:**
```
surface.jsonl.gz excludes weapon/ammo materials via EXCLUDED regex; 16-bit TSCF_UEDELTA (TSF_G16/TSF_RGBA16) uses 0x8080-biased u16 delta prediction, unlike 8-bit wrapping_add.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Build PbrDecoder parsing all Material, MaterialInstanceConstant, and MaterialFunction uassets directly, with MaterialAttributes GUID resolution and 16-bit ImageCoreDelta restoration + SWAR 2x2 downscaling to <= 1024px RGBA8 PNGs.
**Action:**
```
write_file(scripts/ue_extract_pbr_textures.py) && python3 scripts/ue_extract_pbr_textures.py --project fluidflux
```
**Observation:**
```
FluidFlux extracted 44 PNGs and 188 materials; inspection caught MakeMaterialAttributes port leakage in MaterialFunctionCall and _A vs _D tie-breaking.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Restrict MaterialAttributes traversal strictly to the target pin port, add BFS depth + folder proximity tie-breaking, prevent albedo/normal cross-leakage, extract Voyager & FluidFlux, and verify offline.
**Action:**
```
edit_file(scripts/ue_extract_pbr_textures.py) && python3 scripts/ue_extract_pbr_textures.py && python3 scripts/ue_extract_pbr_textures.py --verify
```
**Observation:**
```
Passed: FluidFlux 44/44 PNGs (56,660,942 bytes) & 188 materials / 38 meshes; Voyager 1,006/1,006 PNGs (664,733,125 bytes) & 934 materials / 535 meshes.
```

## Verifier Notes
Verified 100% PNG magic, IHDR <= 1024px, per-chunk CRC32, zlib IDAT decompression, SHA-256 digests, and mesh/material slot coverage.
