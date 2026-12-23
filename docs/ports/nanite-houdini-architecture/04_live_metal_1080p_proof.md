# Live Apple Silicon Metal 1080p City Sample Proof & GPU Telemetry Receipt

**Executable:** [city_sample_live.rs](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/crates/foreplay-render/examples/city_sample_live.rs) (`MPL-2.0`, zero `unsafe`, zero `todo!()`)  
**Command:** `cargo run --release -p foreplay-render --example city_sample_live`  
**Hardware Adapter:** `Apple M5 (Metal) - Driver:  [IntegratedGpu]`  
**Resolution:** `1920 × 1080` (`1080p`, `2,073,600` pixels, `240 × 135 = 32,400` 8×8 VisBuffer material tiles)

---

## 1. Live Measured Apple Metal 1080p Benchmark (`5` Warmup + `30` Synchronized Frames)

| Metric | Measured Live Value | Notes |
| :--- | ---: | :--- |
| **4 km × 4 km Metropolis Cook Time** | **`1.59 ms`** | `MetropolisConfig::city_sample_4km()` (`7522` buildings, `96172` packed roots) |
| **Botanical PCG Tree Synthesis** | **`0.88 ms`** | Real `UrbanStreetOak` (`4750` tris) + `CoastalPalm` (`2068` tris) |
| **Median 1080p Frame Time** | **`9.30 ms`** (**`107.6 FPS`**) | Full GPU cull + 1080p HDR/VisBuf raster + 8×8 tile classify + MegaLights/ACES |
| **Mean 1080p Frame Time** | **`9.64 ms`** (**`103.7 FPS`**) | Synchronized per-frame wall-clock GPU completion (`PollType::wait_indefinitely`) |
| **Min / P99 1080p Frame Time** | **`8.58 ms` / `13.48 ms`** | Zero mid-frame CPU readback stalls |
| **Total Live GPU VRAM Allocated** | **`47.94 MiB`** | Packed instances (`5.87 MiB`), 1080p targets (`39.55 MiB`), Nanite codec pool (`220.7 KiB`) |
| **Nanite `PackedClusterPool` Codec** | **`3.88×` smaller** | `108` clusters (`Full12B` + 8-bit local indices: `220.7 KiB` vs `855.6 KiB`) |
| **Moving Traffic Delta Upload** | **`16384 B/frame`** | `DirtyInstanceDeltaUploader` (**`99.73%`** PCIe/UMA bandwidth saved) |

---

## 2. Live 1080p Rendered Views & GPU Visibility / 8×8 Tile Telemetry

| Camera View | Visible Instances | Buildings / Trees / Traffic / Lights | SW / HW Clusters | Virtual Tris | Pixel Stats (Mean / Std / Coverage) |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **1. Dusk Waterfront Skyline** ([city_sample_dusk_1080p.png](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/docs/ports/nanite-houdini-architecture/renders/city_sample_dusk_1080p.png)) | `26041` | `22323` / `2188` / `312` / `515` | `24095` / `1946` | `4.66B` | `luma=0.595`, `std=0.219`, `non_black=100.0%` |
| **2. Downtown Boulevard Canyon** ([city_sample_boulevard_1080p.png](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/docs/ports/nanite-houdini-architecture/renders/city_sample_boulevard_1080p.png)) | `19829` | `15938` / `2067` / `356` / `605` | `15456` / `4373` | `3.19B` | `luma=0.404`, `std=0.231`, `non_black=100.0%` |

### 8×8 VisBuffer Material Tile Distribution (`32,400` Screen Tiles)

| Material Bucket | Dusk Waterfront Active Tiles | Boulevard Canyon Active Tiles |
| :--- | ---: | ---: |
| `MAT_SKY` (Rayleigh/Mie Dusk Sky) | `12371` | `785` |
| `MAT_BUILDING_GLASS` (Curtain Wall + Lit Dusk Rooms) | `10511` | `15321` |
| `MAT_BUILDING_MASONRY` (Podiums, Pilasters, Crowns) | `8907` | `10055` |
| `MAT_ROAD_ASPHALT` (Wet Boulevards, Crosswalks, Freeway) | `2596` | `7330` |
| `MAT_TREE_BARK` (`pcg_botanical_tree` Watertight Bark) | `1144` | `2249` |
| `MAT_TREE_CANOPY` (`pcg_botanical_tree` Leaf-Spray Cards) | `1788` | `5661` |
| `MAT_TRAFFIC_EMISSIVE` (Headlights, Taillights, Streetlights) | `253` | `302` |
| `MAT_HOUDINI_WATER` (Dual-Rest Advected Waterfront Bay) | `6882` | `0` |
