# 2026-12-18T12-42-00Z_mst_extract_audio_ui

- **Timestamp:** `2026-12-18T12:42:00Z`
- **Teacher:** `google/gemini-4-carbon` (`cot_access=summary`, `effort=high`)
- **Domain:** `ue5-binary-extraction`
- **Verifier:** `PASS` via `python3 scripts/ue_mst_extract_audio_ui.py --verify` (repaired=False)

## Task
Extract 100% of Audio/SFX (SoundWave/SoundCue) and 100% of UI Widgets & Item Icons (WidgetBlueprint/DT_Items/DT_Buildables/DT_Farmables/DT_Fishes icons) from Hyper MST Pro V5 into port_mounts/port-archives/hyper-mst/ using scripts/ue_mst_extract_audio_ui.py with --verify.

## Context
Repo: deluxeSoftware/fp-engine, script: scripts/ue_mst_extract_audio_ui.py, codec: scripts/ue_surface_codec/target/release/foreplay-surface-codec

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Inspect existing Unreal audio/widget/codec decoders and locate the MST source project on disk after checking FabLibrary vs Unreal Projects SHA-256 parity.
**Action:**
```
read_file(ue_surface_audio.py, ue_surface_widgets.py, ue_surface_codec/src/main.rs, ue_mst_extract_actors.py) && verify SHA-256 of HyperMultiplayerSurvivalT against creatures.json
```
**Observation:**
```
FabLibrary MST path was replaced on disk by ~/Documents/Unreal Projects/HyperMultiplayerSurvivalT, whose Map_MST_Pro.umap SHA-256 matches creatures.json (275c238d...); contains 612 SoundWaves, 85 SoundCues, 226 WidgetBlueprints, 20 DataTables/CompositeDataTables, and 2595 Texture2Ds.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Probe SoundWave UCB payloads and UI/Icon Texture2D PixelFormat/Adjust* properties before writing the extractor so no subtle format or alpha inversion breaks extracted assets.
**Action:**
```
python3 probes across all 612 SoundWaves, 85 SoundCues, 226 WidgetBlueprints, 20 DataTables, and UI Texture2Ds
```
**Observation:**
```
All 612 SoundWaves have 1 UCB block decoding via foreplay-surface-codec + ue_surface_audio.pcm (tag 1 and 65535 unshuffle), max 92.17s, 0 silent. 564 item/jigsaw icons use TSF_RGBA16F TC_HDR SRGB=False with AdjustMinAlpha=1.0/AdjustMaxAlpha=0.0 (and T_Icon_SM_wooden_axe_Stone_Jigsaw omits AdjustMinAlpha despite inverted SceneCapture alpha); 186 WidgetBlueprints have designer trees (1624 nodes) and 40 inherit parent widgets.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Implement scripts/ue_mst_extract_audio_ui.py reusing ue_surface_audio, ue_extract_pbr_textures, ue_city_properties, ue_surface_nodes, and foreplay-surface-codec, applying UE AdjustMinAlpha/AdjustMaxAlpha/AdjustBrightness/AdjustSaturation plus TC_HDR sRGB conversion, and run extraction + offline verification.
**Action:**
```
python3 scripts/ue_mst_extract_audio_ui.py && python3 scripts/ue_mst_extract_audio_ui.py --verify
```
**Observation:**
```
Extracted and verified 612 SoundWaves (192,728,798 WAV bytes, 55,482,401 frames), 85 SoundCues, 24 DialogueWaves, 32 MetaSoundSources, 1 FoleyAudioBank, 3 SurfaceImpacts; 1,024 UI/icon PNGs (584,215,499 bytes, 567 alpha-adjusted, 1 fallback alpha-inverted), 13 DataTable icon/metadata mappings (DT_Items=331, DT_Buildables=135, DT_Farmables=28, DT_Fishes=20, DT_Equipment=86, DT_Attribute_State_Effects=31, DT_CraftingRecipes=177, DT_Ammo=10, DT_Playable_Maps=1, DT_CommonInput_Actions=34, DT_RichText_Icons=1), and 226 WidgetBlueprints (186 designer trees, 1,624 nodes, 189 brush_refs, 188 text_blocks).
```

## Verifier Notes
Offline SHA-256, PCM16 RIFF/WAVE header/amplitude, CRC32/zlib PNG scanline, DataTable icon ref, and WidgetBlueprint tree checks passed cleanly.
