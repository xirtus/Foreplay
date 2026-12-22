# Round 45 — G5-2 hole diagnosis by projected strand geometry; persisted-LOD build state

**Summary:** the Round-44 bare-crown result is consistent with **sub-pixel
strand rasterisation**, not missing strands: every rendered hair-mask pixel
lies on projected source-strand geometry, and the projected geometry mask is
2–3× larger than the rendered mask. True-hole separation still needs a
higher-resolution capture (not run). Persisted-LOD Studio capture still not
verified (editor lib blocked by unrelated concurrent compile error). Cards:
no cached card buffer dump exists; probe does not serialise card data.

## Geometric strand rasterisation coverage (Round 45)

Script [g5_full_groom_geometry_coverage.py](../../scripts/g5_full_groom_geometry_coverage.py),
receipt `port_mounts/persona-tina-g5-1-g5-2/g5_geometry_coverage.json`.
Method: project every source strand vertex (all in frame) with the same
Round-44 camera, link consecutive vertices per strand (Bresenham 1-px
centreline) → geometry mask G; compare with rendered hair mask M
(>8/255 vs no-hair baseline).

| style | G px | M px | G∩M exact | G px with M in 3×3 | vertices in frame |
| --- | ---: | ---: | ---: | ---: | ---: |
| UpdoDutchBraid | 10,440 | 3,515 | 3,476 (98.9 %) | 3,887 (37.2 %) | 5,702,644 |
| HighPonytail | 16,926 | 7,492 | 7,430 (99.2 %) | 8,161 (48.2 %) | 2,657,543 |
| MessyWavy | 14,555 | 7,650 | 7,620 (99.6 %) | 8,407 (57.8 %) | 3,115,191 |

- all rendered mask pixels lie on projected strand geometry (98.9–99.6 %);
- the geometry centreline mask is 2–3× larger than the rendered mask, and
  42–63 % of geometry pixels have no rendered hair within 3×3 → consistent
  with sub-pixel strand widths at 640×960 (source widths ~0.00001–0.00025 m,
  ≈1.7 mm/px) losing pixels, rather than absent strands.
- The Round-44 "expected root pixel hit" of 15–25 % is therefore not by
  itself evidence of a bald hole: roots are vertices and all project; a
  1-px-thin line model is only sampled sporadically.
- **Still open:** a higher-resolution same-camera capture (e.g. 1280×1920)
  was not produced; only then can "no visible holes" be claimed. No claim.

## Persisted-LOD Studio capture — still not verified

- Retry `cargo build -p foreplay-editor --bin foreplay-editor` failed in the
  editor lib on an **unrelated concurrent change**: the new
  `PersonaSourceHair::VolumetricGroomClip { clip, time: f32 }` variant on an
  `Eq`-derived enum (`crates/foreplay-editor/src/persona_studio.rs:338`).
- To unblock, removed `Eq` from that enum's derive (kept PartialEq) and
  re-started the build; at wrap it was still compiling (0 errors so far).
- Prepared input `Wardrobe Fit Study/Tina.g5-lod1.persona.json` (copy with
  authored_groom.render_config.strand_lod_subdivisions=1, original untouched).
  When the build lands: `--persona-source … front head` expected 3,047,186
  packed segments (default 6,094,372) + `Authored groom strand LOD · 1
  subdivisions (persisted render_config)` log line.

## Cards — cached dump / probe scope (no fake)

- Cached data: `port_mounts/persona-mc-tina-texture-pixels/…-Hair_M_UpdoDutchBraid_CardsAtlas_{Tangent,Attribute}.png`,
  `…-Hair_L_HighPonytail_CardsAltas_Attribute.png / CardsAtlas_Tangent.png` and
  related `RootUVSeedCoverage/TangentCoordU/ColorXYDepthGroupID` textures
  exist. No card quad vertex/index/atlas-UV dump exists (no `*card*.bin/json`).
- `scripts/ue_persona_groom_cpp_probe_src/GroomCppProbe.cpp` reads
  FHairDescription vertex/strand attrs and only the **count**
  `GP.CardsRootBulkDatas.Num()` for bindings; it never serialises card
  buffers. So there is no cached quad/index/UV dump to load.
- Re-running the probe requires re-staging `/tmp/mc_tina_ue` (gone) per
  `scripts/ue_persona_groom_cpp_probe_src/README.md` (UBT sandbox workarounds:
  dotnet hook lib, `-NoUBA`, `-UBARootDir=/tmp/mhpkg_uba_root`). UE 5.9
  engine is present at `/Users/Shared/Epic Games/UE_5.9`. This was not
  re-run (time).
- Minimal real card slice: extend GroomCppProbe to read the groom asset's
  card source data (HairStrandsCore `FHairGroupsCardsSourceDescription` / card
  root bulk data: per-card quad vertex + index buffers, atlas UVs and the
  CardsAtlas texture hashes), then persist `GroomCardsAsset {quad_count,
  index_count, atlas_sha256, provenance: source-recovered}` and feed a card
  pass. Until that dump exists, `cards_enabled=false` is an authored
  placeholder only — no card geometry claimed.

---

## Round 46 — persisted-LOD Studio capture VERIFIED

The editor build eventually completed (binary 22:46, `build=0`). Same-binary
captures (front, head, 512²):

`Tina.g5-lod1.persona.json` (authored_groom.render_config.strand_lod_subdivisions=1):
- `Authored groom strand LOD · 1 subdivisions (persisted render_config)`
- `Authored groom · 68005 rendered curves · 68005 packed · 68005 pinned roots`
- `Authored groom segments · 3047186 packed segments · 292529856 bytes · 402653184 capacity bytes`
- PNG sha256 `6283814a8fc99d39…` — equals the Round-24 `--hair-look subdiv=1`
  LOD1 image (same compact tier).

Default `Tina.persona.json` (render_config default 2):
- `Authored groom strand LOD · 2 subdivisions (persisted render_config)`
- `Authored groom segments · 6094372 packed segments · 585059712 bytes · 805306368 capacity bytes`
- PNG sha256 `d21635aad7a084a1…` — equals the ROUND15 default.

Logs: `studio-lod1-persisted.log`, `studio-default-ctl.log`; PNGs
`studio-lod1-persisted.png`, `studio-default-ctl.png` in
`port_mounts/persona-tina-g5-1-g5-2/`. So a document's persisted
`render_config.strand_lod_subdivisions` reaches the Studio hero draw and
changes the actual segment/bytes (halved) — not just a stored field.

Higher-res geometry coverage: NOT run (bounded; would require recompiling and
re-running the full clay example at 1280×1920). The Round-45 projected-geometry
coverage result stands.
