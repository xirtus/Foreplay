# Megawave Plan — Photoreal 3D People Wave 2 (1-Year Horizon Compression)

## Reality Anchor (`b52ec6ec5`)
Merged foundations: PR `#1230` (Wave 1 Photoreal AMOK), PR `#1180`/`#1228` (100p 60 FPS GPU `flesh_gpu.rs`), PR `#1206` (`PortraitRealismGpuRunner`), PR `#1209` (`PixSomaV2 + FPCINE01`), PR `#1231` (`RayPipeline` post chain).
Remaining gap: Studio 3D preview ignores lens/lighting/turntable rigs, `flesh_gpu`/`ModalJiggle` ignore `SoftTissueProfile`, `person_draft.rs` flattens bilateral fat pads, and there is no 1-command GPU proof factory for lenses/lights/archetypes/scan-bakes.

## Horizon 24×7 Peak → Compressed Tiers
| Tier | Capability | Measurable Bar |
| :--- | :--- | :--- |
| **`NOW` (Wave 2)** | Camera/lens + `Person + BakedSurfaceMaps -> GPU` (`S1`), regional modal soft-tissue & flex GPU bridge around `#1191` (`S2`), `person_draft` bilateral fat + archetype (`S3`), live Studio GPU lookdev + biological body preview (`S4`) | 4 real Metal GPU proof sheets; modal Hz/hang monotonicity; 0 P0/P1 Ashizukai gaps |
| **`NOW` Factory Asset** | `foreplay-render --example persona_lookdev_lab -- OUT_DIR` | One command emits `lens_compression_strip.png`, `lighting_rigs_strip.png`, `archetypes_and_flex_gallery.png`, `scan_baked_person_gpu.png`, `lookdev_lab_metrics.json` |
| **`NEXT_WAVE`** | Wire `SoftTissueProfile` directly into `jiggle.rs` post-`#1191` and fuse `PortraitRealismGpuRunner` (`#1206`) into Studio interactive viewport | Single unified 60 FPS interactive viewport across portraits and full-body crowds |
| **`TRUE_LONG_POLE`** | High-density head/hand sculpted base topology (Dec 31 Claude window) + 4D dynamic wrinkle scan packs | Today probe: `scan_bake` + `disp16` already validates transfer accuracy (`0.0000 mm`) |
