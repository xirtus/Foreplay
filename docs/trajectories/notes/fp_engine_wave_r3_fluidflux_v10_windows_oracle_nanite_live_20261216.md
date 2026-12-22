# fp_engine_wave_r3_fluidflux_v10_windows_oracle_nanite_live_20261216

- **Timestamp:** `2026-12-16T21:52:00Z`
- **Teacher:** `google/gemini-4-hydrogen` (`cot_access=summary`, `effort=high`)
- **Domain:** `rust_wgpu_realtime_fluids_and_nanite`
- **Verifier:** `PASS` via `CARGO_INCREMENTAL=0 cargo test --release -p foreplay-render -- nanite_cluster_gpu fluid_flux_gpu fluid_flip_gpu fluid_particles_gpu && python3 scripts/check_gaps.py` (repaired=False)

## Task
Close the photorealism and real-time fluid physics gap between Foreplay Rust FluidFlux and Windows UE5 FluidFlux 3.0 (verified against user-supplied 1080p60 Waterfall and Underwater Tunnel videos), eliminate all boulder water-curtain/frost/caustic artifacts, and wire live Nanite Cluster-DAG GPU culling.

## Context
repo=/Users/xmacbookm5/Projects/deluxeSoftware/fp-engine; crates=foreplay-render,foreplay-player (MPL-2.0); Apple Silicon Metal wgpu 30

## Trajectory
### Turn 1
**Reasoning Summary (CoT-Proxy):** Extracted 16 1080p60 keyframes from the user's Windows UE5 FluidFlux 3.0 Waterfall and Underwater Tunnel videos and inspected them pixel-by-pixel. Identified the exact photorealism gaps: 3-octave flow-advected liquid normals with distance/grazing AA, 32-step adaptive SSR reflecting dark cliffs, 3-layer physical foam (subsurface aeration beneath glossy Fresnel/GGX + velocity-stretched seafoam lace), multi-stream rock-hugging waterfalls with glossy blue curved lips, submerged rock caustics, and bright sunny yellow MI_Boat.
**Action:**
```
ffmpeg extract 16 frames into port_mounts/oracle-runs/ue59-fluidflux/windows_video_refs/ and inspect with read_file
```
**Observation:**
```
Captured 8 Waterfall frames (15s-195s) and 8 Underwater Tunnel frames (15s-215s) establishing ground-truth Windows UE5 photorealism targets.
```

### Turn 2
**Reasoning Summary (CoT-Proxy):** Applied v4->v8 visual-debug iterations across fluid_flux_v2.rs and fluid_flux_pbr.rs, diffing every capture against captures_v2 and Windows UE5 frames. Found and fixed 5 root-cause visual defects: (1) dry water vertices using sample_landscape_h shooting +6m up steep banks -> clamped to min(land_h, local_water_cap) - 0.35; (2) upper-cliff Niagara WaterfallStream snowballs -> lowered to wispy alpha 0.16; (3) RiverDynamic 25x HDR submerged rock caustics projecting vertical rainbow stripes -> scaled to 0.24x upward-facing gold-white with sloped river waterline; (4) wet-rock grazing Fresnel/specular explosion when micro-detail normals pushed dot(N,V) -> 0 causing white frost on boulders -> clamped dot(N,V)>=0.08 and geom_N grazing clamp; (5) RiverDynamic submerged .fpm rock riverbed rejected by s.r > land_h + 0.18 -> exempted preset 3 so foaming rapids fill the gorge cleanly.
**Action:**
```
Iterative edits to crates/foreplay-player/src/fluid_flux_pbr.rs and crates/foreplay-player/src/bin/fluid_flux_v2.rs with release captures v4-v10
```
**Observation:**
```
All 5 visual bugs eliminated and visually verified via read_file across Waterfall, RiverDynamic, Beach, and Coastline.
```

### Turn 3
**Reasoning Summary (CoT-Proxy):** Wired NaniteClusterCullerGpu (128-tri 30-bit Morton Cluster-DAG + 4-level boundary-locked QEM LOD + 1-draw GPU indirect vertex pulling) live into FluidFluxFullPbrProps for all meshes >= 2,000 triangles sharing the exact same fs_pbr fragment shader. Fixed a 4-line build_with_config/NaniteCullParams signature mismatch on first compile.
**Action:**
```
Edit fluid_flux_pbr.rs + fluid_flux_v2.rs and run release capture v9/v10 + live Metal GPU test suite
```
**Observation:**
```
Compiled cleanly and culled 35.6%-71.8% of clusters in GPU compute (Waterfall 22,458/34,893 @ 22.9ms, Coastline 8,382/14,746 @ 38.6ms, Beach 3,234/11,458 = 71.8% culled, RiverDynamic 7,609/12,555) with zero visual regression.
```

## Verifier Notes
28/28 live Apple Silicon Metal GPU tests passed in 0.62s; gap ledger check_gaps.py passed; all 4 captures_v10 PNGs visually verified against Windows UE5 FluidFlux 3.0 reference frames.
