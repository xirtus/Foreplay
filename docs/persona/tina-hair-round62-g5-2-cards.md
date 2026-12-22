# Round 62 — G5-2: StrandToCardBaker-derived cards + persisted physics defaults

**Status: real derived cards baked, persisted in the CharacterDocument groom
receipt, reopen verified, and rendered at the fixed head camera — but the card
look is NOT a quality pass** (huge dark strips over the face; spec ratio
41.36 vs 7.58 for strands; mask 2.4×). No G5-2 pass claimed. No source card
data claimed: provenance is `strand_to_card_baker_derived`. Interim LOD config
(subdivisions 1) is kept.

## 1. Bake — real cards from the full MC Tina MessyWavy strands
New example `crates/foreplay-persona/examples/persona_g5_card_bake.rs`:
reads the authenticated 68,005 MessyWavy source strands / 3,115,191 vertices
(with the MessyWavy clay seat), identifies the 715 source guides, builds
`HairLockCluster`s for those guides (clump 0, curl 0), and calls
`StrandToCardBaker::bake_cards(&strands, &clusters, 4, 4)`.

Result **8,564 quads**, atlas 4×4, all finite. Geometry JSON sha256
`bc6b86104ac08cefcc088773776c2c0ceb39c51a4381e56732f8e315a7adf030`;
texture atlas (HairCardTextureAtlas::bake_procedural_strand_atlas 1024²) sha256
`2ffe8be11940a13f4191caa39d885b169d5effe635edfacc8ff717077aecad28`.
Files: `port_mounts/persona-tina-g5-2-cards/messy-cards.geometry.json`
(~1.2 MB), `messy-cards.atlas.rgba`, `g5_cards_receipt.json`.

## 2. Persist in CharacterDocument / GroomReceipt (slice)
New `GroomCardsReceipt` on `CharacterGroomReceipt.cards` (serde default None,
legacy-compatible): quad_count, atlas_cols/rows, geometry_sha256,
atlas_sha256, atlas_width/height, provenance (must be
`strand_to_card_baker_derived`). `GroomRenderConfig` also gained authored
physics defaults: physics_damping 0.1, physics_collision_radius_m 0.01,
physics_gravity_scale 1.0 (physics_enabled stays false; no simulation claim).

Persisted into a Tina document copy
`Wardrobe Fit Study/Tina.g5-cards.persona.json` (original untouched):
cards = the receipt above, render_config: subdivisions 1, cards_enabled true,
physics defaults. Reopen verified with `cargo run -p super-persona --example
inspect_g5_cards_doc -- <doc>`: reads back quad_count=8564 atlas 4x4 sha
bc6b8610…, atlas_sha 2ffe8be1…, provenance strand_to_card_baker_derived,
physics defaults 0.1/0.01/1.0, serde round-trip equal.
Tests: `cargo test -p super-persona --test character_document_groom` → 4 passed
(new round62_cards_receipt_and_physics_defaults_survive_reopen: cards + physics
serde round-trip, legacy None, wrong provenance rejected, program save→open).
Note: GroomRenderConfig/GroomReceipt dropped Eq derive (f32 physics fields).

## 3. Fixed-camera card render — opt-in env → measured
Studio env hook (default unchanged): `FOREPLAY_G5_CARDS_GEOMETRY` (atlas JSON),
`FOREPLAY_G5_CARDS_ATLAS` (rgba), `FOREPLAY_G5_CARDS_ONLY=1` (clears hero
strands); sets dispatch.hair_cards via pack_hair_card_quads, hair_atlas_dims
4×4, hair_texture_atlas 1024².
Capture `studio-cards-only.png` (512², front head, sha 66d4f550…, log shows
"G5 derived cards attached · 8564 quads · atlas 4x4" + persisted LOD 1
subdivisions; 3,047,186 hero segments were packed but hero cleared in
cards-only mode).

| metric | strands H06 (Round 17) | **cards (Round 62)** |
| --- | ---: | ---: |
| spec ratio | 7.583 | **41.356** |
| mean L* | 23.42 | **12.79** |
| mean a* | 13.81 | 6.82 |
| chroma | 23.69 | 11.65 |
| hair_mask_px | 35,459 | **85,873** |
| hairline arc | 63/97 | 97/97 |

The cards are visually bad: broad black strips cover the left face/eye and
temple; the card geometry crosses the face substantially. This is a derived
card look (not source cards) and not a quality pass. Hole metric: cards cover
more (mask 2.4×, hairline 97/97 saturated) but that is over-coverage not
quality; no hole-free claim.

## 4. What is still missing for a G5-2 pass
- Card quality: needs proper card selection/clumping (e.g. assign followers),
  realistic card width/alpha/atlas sampling, and likely fewer/aimed cards
  (guide-only clusters gave wide strips). The procedural atlas hash is used
  but its cells are not authored hair textures.
- Physics: config fields are persisted authored defaults only; no solver and
  no simulated result.
- LOD subdivision persists and is honoured (Round 46 / kept here).
