# Foreplay CitySample Crowds & EZRiver PCG Biome — Clean-Room Tier 0 Template

A clean-room, **`MPL-2.0`** Tier 0 configuration scaffold combining:
1. **`CitySampleCrowd` Character DataAsset & `AnimToTexture` VAT Atlas Layout** (`foreplay-core::mass_city`):
   - `CrowdSkeletonGender::{Masculine, Feminine}` × `CrowdBodyWeight::{Underweight, Normal, Overweight}` modular character resolution (`CrowdCharacterDataAsset`), `CrowdSkinMelanin` (`melanin 0.0..=1.0`, `redness`, `roughness`, `BodyColorAtlas` UV lookup), `CrowdHairColorSpec`, non-clipping `CrowdOutfitCompatibility` validation, and GPU `AnimToTextureAtlasLayout` (`Bone` & `Vertex` modes) paired with `VatCrowdBatcher` (`64`-byte `VatCrowdInstance`).
2. **`EZRiver` Procedural River Ribbon, Waterfall Detector & Terrain Bed Carver** (`foreplay-core::pcg_biome_assemblies`):
   - `ProceduralRiverGenerator` cross-section sampling `(pos, tangent, width, depth, longitudinal_slope)`, automatic `RiverSegmentKind::{CalmFlow, WhitewaterRapids, WaterfallDrop}` segmentation, `PlungePoolAnchor` mist/foam emitter placement at waterfall bases, `RiverCrossingCandidate::{SteppingStones, TimberBridge}` detection on shallow narrows, and U/V terrain heightfield riverbed carving (`evaluate_river_terrain_carve`, `carve_heightfield`) with raised levees and terraced banks, unified with `PcgWaterRiverSampler`.

> **Zero Binary Asset Duplication:** This Tier 0 template stores pure Markdown/JSON schemas only — zero `.uasset`, `.umap`, or proprietary textures/meshes from `City Sample Crowds-903037e9` or `RiverGeneratorPCGBiome` are copied into git. See the full [Wave 12 Stage A+C Audit](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/wave12-crowds-and-ezriver/01_feature_audit.md).

---

## 1. Template Files

| File | Purpose | Target `foreplay-core` Symbols (`MPL-2.0`) |
|---|---|---|
| [ezriver_pcg_tuning.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/ezriver-and-city-crowds/ezriver_pcg_tuning.json) | Procedural river sampling, waterfall/plunge-pool thresholds, crossing criteria, U/V terrain carving, and 5-zone ecological PCG tuning (`BiomeRiver`) | `ProceduralRiverGenerator`, `ProceduralRiverConfig`, `WaterClassificationConfig`, `PcgWaterRiverSampler` |
| [city_crowds_vat.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/ezriver-and-city-crowds/city_crowds_vat.json) | Modular `(gender, body_weight)` compatibility catalog, `CrowdSkinMelanin` presets, `CrowdHairColorSpec`, `AnimToTextureAtlasLayout` (`Bone` & `Vertex`), and `VatCrowdBatcher` / `MassCityFeelSpec` tuning | `CrowdCharacterDataAsset`, `CrowdOutfitCompatibility`, `CrowdSkinMelanin`, `AnimToTextureAtlasLayout`, `VatCrowdBatcher`, `MassCityFeelSpec` |

---

## 2. Quickstart Verification

```bash
cargo test -p foreplay-core && cargo clippy -p foreplay-core --all-targets -- -D warnings
```
