# 2026-12-18T10-39-50Z_oxide_mst_cave_cabin_asset_swap_report

- **Timestamp:** `2026-12-18T10:39:50Z`
- **Teacher:** `openai/gpt-6` (`cot_access=summary`, `effort=n/a`)
- **Domain:** `game-engine-asset-planning`
- **Verifier:** `PASS` via `cargo test --offline --release -p oxide-mst four_player_full_survival_lifecycle_save_reload_and_delta_parity` (repaired=False)

## Task
Write a before-the-swap report for GPL Oxide covering original procedural cave rock, the Timber Camp crafting cabin and nearby woods and shore, Neptune water, and existing SupraSurfer characters. The user narrowed the remaking scope to the multiplayer MST cave and cabin scene and excluded the older framework gallery and Fernbank Island map.

## Context
fp-engine, sibling Oxide and fp-engine-waterfall checkouts, existing Gemini render captures, and locally mounted Hyper MST reference assets. Report only.

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Use the two MST sheets to identify the playable scene and translate visible strengths into measurable capture targets.
**Action:**
```
Inspected the native Oxide and mst_pro render sheets with view_image and matched the attachment views to ISLAND_POIS and the mst_pro capture function.
```
**Observation:**
```
The Oxide cabin and playable cave correspond to Timber Camp & Farms and Starter Cavern. The separate mst_pro sheet adds low shoreline, cave pool, and homestead views. The older framework and Fernbank Island sheets were excluded from the remake scope.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Use the existing harness to reduce water integration work and establish which multiplayer claims are supported by each executable.
**Action:**
```
rg -n 'MstServer|MstClient|struct OxideSim|replica|listen|loopback' crates/foreplay-player/src/oxide_mst_view.rs ../fp-engine-waterfall/crates/foreplay-player/src/bin/mst_pro.rs; git -C ../fp-engine-waterfall log -4 --oneline
```
**Observation:**
```
The live Oxide view owns a local OxideSim and draws staged water quads. mst_pro uses an in-process MstServer and four MstClient instances. Its 4ad919e baseline contains the Neptune water integration.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Treat the archive inventory as the input to the scoped ledger and qualify the available character donors before proposing the first pass.
**Action:**
```
Read hyper-mst/scene/world.json and mesh index, counted the distinct placed IDs, and read JSON headers for the local SupraSurfer GLBs.
```
**Observation:**
```
The mounted archive has 2,749 placements and 208 unique placed mesh IDs across three maps. The Casual Woman and Athletic Man GLBs each expose one 24-joint skin and one animation.
```

### Turn 4
**Reasoning Summary (CoT-Proxy):** Plan two playable areas with checks for visual quality, asset completeness, and stable multiplayer state.
**Action:**
```
Wrote docs/ports/fernbank/oxide-mst-asset-swap-report.md and verified local Markdown links and mounted placement counts using python3.
```
**Observation:**
```
Report checks passed: 17 links, 3 maps, 2,749 placements, 208 placed mesh IDs.
```

### Turn 5
**Reasoning Summary (CoT-Proxy):** Verify the available standalone multiplayer baseline after the final report edit.
**Action:**
```
cargo test --offline --release -p oxide-mst four_player_full_survival_lifecycle_save_reload_and_delta_parity (in ../oxide)
```
**Observation:**
```
test world::tests::four_player_full_survival_lifecycle_save_reload_and_delta_parity ... ok; 1 passed; 0 failed; 82 filtered out; finished in 0.05s.
```

## Verifier Notes
Ran in the sibling oxide checkout after the final report edit. The report link and inventory checks also passed. The standalone test is a baseline receipt for simulation only.
