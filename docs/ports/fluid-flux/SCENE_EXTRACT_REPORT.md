# FluidFlux — Real UE5 Headless Scene Extraction Report (Wave 39 / Lane 39A)

> **Extractor Script (`GPL-3.0-only`):** [ue_extract_fluidflux_scene.py](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/scripts/ue_extract_fluidflux_scene.py)
> **Source UE5 Pack (Read-Only):** `~/Documents/Unreal Projects/HyperGameDevSuiteCoreGDSC/Content/FluidFlux/` (`863` files: `851` `.uasset`, `12` `.umap`)
> **Verified Provenance Receipts:** [fluid-flux.json (index)](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/docs/ports/rewrite-source-audit/indices/fluid-flux.json) (`index.sqlite` SHA-256 `49201d1afcc32648daaa8b3f8a4c95e3da603a1ba95dd98e94a7adda96d2f57a`), [fluid-flux.json (properties)](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/docs/ports/rewrite-source-audit/properties/fluid-flux.json) (`properties.jsonl` uncompressed SHA-256 `ed1797ecacdc8ff0833ed5f317fa357fda5112f1c876146a14703daad409684b`)
> **Extracted Output Directory (Git-Ignored):** `port_mounts/port-archives/fluid-flux/scene/`

---

## 1. Summary Counts & Verification Gate

| Subsystem | Extracted Count | Details | Verification Result |
|---|---:|---|---|
| **StaticMeshes (`meshes/*.fpm`)** | **38 / 38** | `8,711,484` vertices, `2,903,828` triangles, `43` sections, `313,614,700` bytes (`mesh-index.json` + `mesh-bounds.json`) | **38 / 38 passed** `ue_surface_mesh.validate_mesh` + SHA-256 digest match |
| **Worlds (`.umap` in `world.json`)** | **12 / 12** | `957` active `PersistentLevel` actors (`1,517,364` bytes, SHA-256 `2ebe7997890fe9267011459e8fa6eb35b61899c834007eed88ae4989fc26b12d`) | **12 / 12 verified** (`974` mesh parts, `192` ISM instances, `190` spline meshes) |
| **Landscapes (`terrain*.fpl` + `.json`)** | **4 / 4** | Real `Landscape` + `HeightmapTexture` elevation grids (`FluxWaterfallMap`, `FluxBeachMap`, `FluxIslandMap`, `FluxCoastlineMap`) | **81,923 total seam checks, 0 seam errors**; all 4 `.fpl` pass `ue_hyper_terrain.verify` |
| **Materials (`materials.json`)** | **188 / 188** | `115` `Material` + `73` `MaterialInstanceConstant` (`20` mesh-referenced; `45` albedo, `48` normal, `5` ORM, `1` emissive; `38` meshes / `45` slots: `37` bound + `8` default) | **188 / 188 verified** (`foreplay.pbr_materials/1`, `0` missing slot/texture refs) |
| **PBR Textures (`textures/*.png`)** | **44** (`<= 1024px`) | `56,660,942` bytes (`22` albedo, `19` normal, `3` other; `16` sRGB, `28` linear; `TSCF_PNG` / `TSCF_None`) | **44 / 44 verified** via `ue_extract_pbr_textures.py --verify` (`0` corrupt PNGs) |

### Exact `ue5 < 1010` Bulk Tail Fix
- All `38` `StaticMesh` packages and all `ue5=1009` `.umap` `Texture2D` heightmaps omit UE `5.3+` (`ue5 >= 1010`) `ScriptSerializationEndOffset` splits, so `ue_surface_nodes.export_range()` returns `(begin, end) = (0, length)`.
- [ue_extract_fluidflux_scene.py](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/scripts/ue_extract_fluidflux_scene.py) slices `data[start + begin : start + length]` when `d.version < 1010` (both in `cook_static_mesh()` for `StaticMeshDescriptionBulkData` and in `extract_landscape()` for `Texture2D` heightmaps), recovering all `38/38` meshes and all `184` heightmap textures with `0` failures.

---

## 2. All 38 Cooked StaticMeshes (`meshes/*.fpm`)

All `38` `.fpm` files are stored in `port_mounts/port-archives/fluid-flux/scene/meshes/<id>.fpm` (`FPUE5MSH` binary, raw UE cm vertex coordinates transformed to Foreplay Y-up meters in `world.json` via `[UE.Y*0.01, UE.Z*0.01, -UE.X*0.01]`):

| ID | Asset | Source Path | Vertices | Triangles | Sections | `.fpm` Bytes | Foreplay Bounds (m) `min -> max` |
|---:|---|---|---:|---:|---:|---:|---|
| `29` | `SM_Boat` | `Demo/Environment/Boat/Mesh/SM_Boat.uasset` | 2,712 | 904 | 5 | 97,712 | `[-1.06, 0.04, -2.65] -> [1.06, 0.76, 2.56]` |
| `40` | `SM_Crate` | `Demo/Environment/Crate/Mesh/SM_Crate.uasset` | 468 | 156 | 1 | 16,880 | `[-0.50, -0.48, -0.50] -> [0.50, 0.50, 0.49]` |
| `52` | `SM_Fish` | `Demo/Environment/Fish/Meshes/SM_Fish.uasset` | 912 | 304 | 1 | 32,864 | `[-0.05, -0.13, -0.45] -> [0.05, 0.16, 0.49]` |
| `60` | `SM_Ball` | `Demo/Environment/Floating/Meshes/SM_Ball.uasset` | 2,880 | 960 | 1 | 103,712 | `[-0.50, -0.50, -0.50] -> [0.50, 0.50, 0.50]` |
| `61` | `SM_Bottle` | `Demo/Environment/Floating/Meshes/SM_Bottle.uasset` | 1,068 | 356 | 1 | 38,480 | `[-0.05, -0.16, -0.05] -> [0.05, 0.18, 0.05]` |
| `101` | `SM_Leaf` | `Demo/Environment/Palm/SM_Leaf.uasset` | 93 | 31 | 1 | 3,380 | `[-0.48, -0.48, -1.78] -> [0.46, 0.60, 1.23]` |
| `102` | `SM_Palm` | `Demo/Environment/Palm/SM_Palm.uasset` | 7,059 | 2,353 | 1 | 254,156 | `[-3.49, -0.43, -3.61] -> [3.70, 15.35, 4.28]` |
| `115` | `SM_PlantBending` | `Demo/Environment/Plant/Meshes/SM_PlantBending.uasset` | 195 | 65 | 1 | 7,052 | `[-0.37, 0.00, -0.51] -> [0.25, 1.00, 0.37]` |
| `132` | `SM_GroundRevealRock001` | `Demo/Environment/Rocks/Environments/Meshes/GroundRevealRock001/SM_GroundRevealRock001.uasset` | 40,608 | 13,536 | 1 | 1,461,920 | `[-1.19, -0.08, -1.68] -> [1.26, 0.57, 1.66]` |
| `136` | `SM_GroundRevealRock002` | `Demo/Environment/Rocks/Environments/Meshes/GroundRevealRock002/SM_GroundRevealRock002.uasset` | 31,767 | 10,589 | 1 | 1,143,644 | `[-1.77, -0.21, -0.89] -> [1.77, 0.96, 0.89]` |
| `140` | `SM_River_Rock_01` | `Demo/Environment/Rocks/Environments/Meshes/River_Rock_01/SM_River_Rock_01.uasset` | 6,114 | 2,038 | 1 | 220,136 | `[-0.29, -0.07, -0.25] -> [0.27, 0.32, 0.24]` |
| `226` | `SM_River` | `Demo/Maps/River/SM_River.uasset` | 11,094 | 3,698 | 1 | 399,416 | `[-25.50, -11.44, -51.10] -> [25.50, -3.77, 44.02]` |
| `238` | `SM_Cylinder2` | `Demo/Tools/Meshes/SM_Cylinder2.uasset` | 324 | 108 | 1 | 11,696 | `[0.00, 0.00, -1.00] -> [1.00, 1.59, 1.00]` |
| `239` | `SM_Triangle` | `Demo/Tools/Meshes/SM_Triangle.uasset` | 24 | 8 | 1 | 896 | `[-1.00, 0.00, -0.50] -> [0.00, 1.00, 0.50]` |
| `272` | `SM_DebugCircle` | `Editor/Meshes/SM_DebugCircle.uasset` | 768 | 256 | 1 | 27,680 | `[-0.50, 0.00, -0.50] -> [0.50, 0.00, 0.50]` |
| `273` | `SM_DebugCube` | `Editor/Meshes/SM_DebugCube.uasset` | 96 | 32 | 1 | 3,488 | `[-0.50, -0.50, -0.50] -> [0.50, 0.50, 0.50]` |
| `454` | `SM_Aquarium` | `Surface/Glass/Meshes/Cube/SM_Aquarium.uasset` | 122,880 | 40,960 | 1 | 4,423,712 | `[-0.50, -0.50, -0.50] -> [0.50, 0.50, 0.50]` |
| `455` | `SM_BoxSideBottom` | `Surface/Glass/Meshes/Cube/SM_BoxSideBottom.uasset` | 30 | 10 | 1 | 1,112 | `[-0.50, -0.50, -0.50] -> [0.50, 0.50, 0.50]` |
| `456` | `SM_FludSectionMesh_512x512` | `Surface/Glass/Meshes/Cube/SM_FludSectionMesh_512x512.uasset` | 12,288 | 4,096 | 1 | 442,400 | `[-0.50, -0.50, -0.50] -> [0.50, 0.50, 0.50]` |
| `457` | `SM_RotationHandleFull` | `Surface/Glass/Meshes/Sphere/SM_RotationHandleFull.uasset` | 12,288 | 4,096 | 2 | 442,412 | `[-1.00, -1.00, -0.04] -> [1.00, 1.00, 0.04]` |
| `458` | `SM_Sphere_Glass` | `Surface/Glass/Meshes/Sphere/SM_Sphere_Glass.uasset` | 61,440 | 20,480 | 1 | 2,211,872 | `[-0.50, -0.50, -0.50] -> [0.50, 0.50, 0.50]` |
| `462` | `SM_Tunnel` | `Surface/Glass/Meshes/Tunnel/SM_Tunnel.uasset` | 4,224 | 1,408 | 1 | 152,096 | `[-3.07, 0.04, 0.00] -> [3.07, 4.62, 20.00]` |
| `463` | `SM_Tunnel_Frame` | `Surface/Glass/Meshes/Tunnel/SM_Tunnel_Frame.uasset` | 1,104 | 368 | 1 | 39,776 | `[-3.07, 0.04, 0.00] -> [3.07, 4.62, 20.00]` |
| `464` | `SM_Tunnel_Glass` | `Surface/Glass/Meshes/Tunnel/SM_Tunnel_Glass.uasset` | 4,230 | 1,410 | 1 | 152,312 | `[-3.07, 0.04, 0.00] -> [3.07, 4.62, 20.00]` |
| `465` | `SM_Tunnel_Plane` | `Surface/Glass/Meshes/Tunnel/SM_Tunnel_Plane.uasset` | 240 | 80 | 1 | 8,672 | `[-10.00, 0.00, 0.00] -> [10.00, 0.00, 20.00]` |
| `488` | `SM_DecalBox` | `Surface/Lighting/Meshes/SM_DecalBox.uasset` | 36 | 12 | 1 | 1,328 | `[-0.50, -0.50, -0.50] -> [0.50, 0.50, 0.50]` |
| `489` | `SM_InvertSphere` | `Surface/Lighting/Meshes/SM_InvertSphere.uasset` | 2,880 | 960 | 1 | 103,712 | `[-0.50, -0.50, -0.50] -> [0.50, 0.50, 0.50]` |
| `490` | `SM_LightCone` | `Surface/Lighting/Meshes/SM_LightCone.uasset` | 762 | 254 | 1 | 27,464 | `[-0.52, -0.52, -0.51] -> [0.53, 0.53, 0.51]` |
| `612` | `SM_Distant` | `Surface/Meshes/SM_Distant.uasset` | 534 | 178 | 1 | 19,256 | `[-19.00, 0.00, -20.00] -> [0.50, 0.00, 20.00]` |
| `613` | `SM_FluxPlane1024x1024` | `Surface/Meshes/SM_FluxPlane1024x1024.uasset` | 6,291,456 | 2,097,152 | 1 | 226,492,448 | `[-0.50, 0.00, -0.50] -> [0.50, 0.00, 0.50]` |
| `614` | `SM_FluxPlane128x128` | `Surface/Meshes/SM_FluxPlane128x128.uasset` | 98,304 | 32,768 | 1 | 3,538,976 | `[-0.50, 0.00, -0.50] -> [0.50, 0.00, 0.50]` |
| `615` | `SM_FluxPlane16x16` | `Surface/Meshes/SM_FluxPlane16x16.uasset` | 1,536 | 512 | 1 | 55,328 | `[-0.50, 0.00, -0.50] -> [0.50, 0.00, 0.50]` |
| `616` | `SM_FluxPlane1x1` | `Surface/Meshes/SM_FluxPlane1x1.uasset` | 6 | 2 | 1 | 248 | `[-0.50, 0.00, -0.50] -> [0.50, 0.00, 0.50]` |
| `617` | `SM_FluxPlane256x256` | `Surface/Meshes/SM_FluxPlane256x256.uasset` | 387,096 | 129,032 | 1 | 13,935,488 | `[-0.50, 0.00, -0.50] -> [0.50, 0.00, 0.50]` |
| `618` | `SM_FluxPlane32x32` | `Surface/Meshes/SM_FluxPlane32x32.uasset` | 6,144 | 2,048 | 1 | 221,216 | `[-0.50, 0.00, -0.50] -> [0.50, 0.00, 0.50]` |
| `619` | `SM_FluxPlane512x512` | `Surface/Meshes/SM_FluxPlane512x512.uasset` | 1,572,864 | 524,288 | 1 | 56,623,136 | `[-0.50, 0.00, -0.50] -> [0.50, 0.00, 0.50]` |
| `620` | `SM_FluxPlane64x64` | `Surface/Meshes/SM_FluxPlane64x64.uasset` | 24,576 | 8,192 | 1 | 884,768 | `[-0.50, 0.00, -0.50] -> [0.50, 0.00, 0.50]` |
| `621` | `SM_FluxPlane8x8` | `Surface/Meshes/SM_FluxPlane8x8.uasset` | 384 | 128 | 1 | 13,856 | `[-0.50, 0.00, -0.50] -> [0.50, 0.00, 0.50]` |

---

## 3. All 12 `.umap` Levels (`world.json`)

- **Schema:** `foreplay.fluid_flux_world/1` (`1,517,364` bytes)
- **Coordinate System:** Foreplay Y-up right-handed meters (`position_m = [UE.Y * 0.01, UE.Z * 0.01, -UE.X * 0.01]`, conjugated quaternion `rotation_quat_fp`, Foreplay local scale `scale_fp = [UE.SY, UE.SZ, UE.SX]`, and `4x4` column-major `matrix_fp` transforming Foreplay-space `.fpm` vertices).
- **Exact Actor/Component Accounting:**
  - `957` active `PersistentLevel` actors across `12` maps (`539` `StaticMeshActor`, `4` `Landscape`, `12` `BP_FluxSimulationDomain_C`, `1` `BP_FluxCoastlineDomain_C`, `4` `BP_FluxOceanWave_C`, `15` `BP_FluxSurface_*_C`, `15` `BP_FluxModifier*`, `67` `BP_FluxNiagaraActor_C`, `121` other `BP_Flux*` actors).
  - `974` mesh-bearing components (`StaticMeshComponent`, `InstancedStaticMeshComponent`, `SplineMeshComponent`), including SCS Blueprint-inherited components (`BP_FluxBoatPawn_C`, `BP_FluxCrate_C`, `BP_FluxGlass*`, `BP_FluxRotatorActor_C`, `BP_BreakableDam_C`, `BP_FluxSurface_*_C`, `BP_FluxSimulationDomain_C`), `9` `InstancedStaticMeshComponent`s (`192` instance transforms), and `190` `SplineMeshComponent`s (`BP_FluxGlassSplineActor_C`).
  - Note on `BP_FluxWaterfall`: there is no Blueprint class named `BP_FluxWaterfall` in FluidFlux (`index.sqlite` / `properties.jsonl.gz`); `FluxWaterfallMap.umap` models its waterfall using `BP_FluxSimulationDomain_C` (`BP_FluxSimulation`), `BP_FluxSurface_River_C` (`BP_FluxSurface` with `MI_WaterfallOver`), `BP_FluxModifierSourceActor_C`, `BP_FluxModifierContainerActor_C` (`BP_FluxModifierForceComponent_C` with `M_FluxModifierWhirlpool`), `BP_FluxNiagaraActor_C` (`BP_FluxSplashes` at `[-37.1, 6.54, 2.72]` m and `BP_FluxSplashes2` at `[-37.1, -15.32, 16.17]` m), and `Landscape`.
  - Unresolved engine-internal meshes outside `Content/FluidFlux/` (recorded explicitly in `unresolved_engine_meshes`): `/engine/enginesky/sm_skysphere` (`2`), `/engine/maptemplates/sm_template_map_floor` (`3`). Engine basic shapes (`/engine/basicshapes/*`, `/engine/enginemeshes/{cube,cylinder}`) map to `1000001..1000005`.

| Map ID | Level | `.umap` Path | UE5 | Actors | StaticMeshActors | Mesh Parts | ISM Instances | SplineMeshes | SimDomains | FluxSurfaces | Modifiers | Niagara | Landscape |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `203` | `FluxBeachMap` | `Demo/Maps/FluxBeachMap.umap` | 1009 | 81 | 47 | 55 | 0 | 0 | 1 | 2 | 1 | 11 | `442x316` |
| `205` | `FluxCoastlineMap` | `Demo/Maps/FluxCoastlineMap.umap` | 1009 | 164 | 93 | 216 | 0 | 50 | 1 | 1 | 2 | 11 | `2541x2414` |
| `206` | `FluxIslandMap` | `Demo/Maps/FluxIslandMap.umap` | 1018 | 147 | 85 | 195 | 0 | 77 | 1 | 1 | 1 | 20 | `316x316` |
| `207` | `FluxOceanMap` | `Demo/Maps/FluxOceanMap.umap` | 1009 | 72 | 27 | 55 | 0 | 0 | 0 | 1 | 0 | 4 | — |
| `208` | `FluxRiverDynamicMap` | `Demo/Maps/FluxRiverDynamicMap.umap` | 1009 | 100 | 58 | 76 | 96 | 0 | 1 | 1 | 2 | 7 | — |
| `209` | `FluxRiverStaticMeshMap` | `Demo/Maps/FluxRiverStaticMeshMap.umap` | 1009 | 89 | 56 | 63 | 0 | 0 | 1 | 2 | 2 | 3 | — |
| `211` | `FluxSectionMap` | `Demo/Maps/FluxSectionMap.umap` | 1018 | 31 | 8 | 22 | 48 | 0 | 1 | 1 | 1 | 3 | — |
| `212` | `FluxWaterfallMap` | `Demo/Maps/FluxWaterfallMap.umap` | 1018 | 195 | 158 | 170 | 48 | 0 | 1 | 1 | 3 | 7 | `190x127` |
| `228` | `UseCase_01_Buoyancy` | `Demo/Maps/UseCases/UseCase_01_Buoyancy.umap` | 1009 | 40 | 3 | 40 | 0 | 0 | 4 | 4 | 1 | 1 | — |
| `229` | `UseCase_02_InverseTube` | `Demo/Maps/UseCases/UseCase_02_InverseTube.umap` | 1009 | 19 | 3 | 74 | 0 | 63 | 1 | 1 | 2 | 0 | — |
| `231` | `FluxCausticsGeneratorMap` | `Demo/Tools/CausticsGenerator/Maps/FluxCausticsGeneratorMap.umap` | 1009 | 14 | 0 | 3 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| `841` | `WaveProfileMap` | `Tools/WaveProfile/WaveProfileMap.umap` | 1009 | 5 | 1 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | — |
| **Total** | **12 Maps** | — | — | **957** | **539** | **974** | **192** | **190** | **12** | **15** | **15** | **67** | **4 Maps** |

---

## 4. Extracted Landscapes (`HeightmapTexture` `TSF_BGRA8`)

All `4` `.umap` levels that contain UE `Landscape` actors had their `HeightmapTexture` mip-0 payloads decoded (`TSF_BGRA8`, including `TSCF_UEDELTA` stripe prediction via `ue_hyper_terrain.bgra_delta` for `ue5=1018` maps), validated across every shared component seam (`0` mismatches out of `81,923` seam vertices), and written to `FPUE5LND` `.fpl` + JSON metadata/height outputs:

| Map | `.fpl` File | JSON File | Grid `(W × H)` | Valid Samples | Holes | Tiles | Heightmap Texs (`UEDELTA`) | Seam Checks / Errors | `.fpl` Bytes | Foreplay World Bounds (m) `min -> max` |
|---|---|---|---:|---:|---|---:|---:|---:|---:|---|
| `FluxWaterfallMap` | `terrain.fpl` | `terrain_waterfall.json` | `190 × 127` | `24,130 / 24,130` | `false` | 6 (`q=63`) | 6 (6) | `446 / 0` | 48,324 | `[-252.00, -45.60, -252.00] -> [252.00, 67.50, 504.00]` |
| `FluxBeachMap` | `terrain_beach.fpl` | `terrain_beach.json` | `442 × 316` | `139,672 / 139,672` | `false` | 35 (`q=63`) | 35 (0) | `3,688 / 0` | 279,408 | `[-98.60, -58.23, -217.50] -> [216.40, 4.87, 223.50]` |
| `FluxIslandMap` | `terrain_island.fpl` | `terrain_island.json` | `316 × 316` | `87,949 / 99,856` | `true` (3 ocean corner tiles omitted) | 22 (`q=63`) | 22 (22) | `2,163 / 0` | 199,776 | `[-98.60, -29.44, -154.50] -> [216.40, 2.89, 160.50]` |
| `FluxCoastlineMap` | `terrain_coastline.fpl` | `terrain_coastline.json` | `2541 × 2414` | `5,101,718 / 6,133,974` | `true` (64 ocean tiles omitted) | 316 (`q=127`) | 121 (0) | `75,626 / 0` | 12,268,012 | `[-968.04, -26.02, -1108.22] -> [962.36, 61.02, 923.78]` |

- The other `8` maps (`FluxOceanMap`, `FluxRiverDynamicMap`, `FluxRiverStaticMeshMap`, `FluxSectionMap`, `UseCase_01_Buoyancy`, `UseCase_02_InverseTube`, `FluxCausticsGeneratorMap`, `WaveProfileMap`) contain **no** UE `Landscape` actor (`0` `LandscapeComponents`). `FluxRiverStaticMeshMap` uses `SM_River` (`id=226`) and `FluxSectionMap` uses `SM_FludSectionMesh_512x512` (`id=456`) + `SM_BoxSideBottom` (`id=455`).

---

## 5. Exact Verification Commands Observed After Final Edit

```bash
cargo build --release --manifest-path scripts/ue_surface_codec/Cargo.toml
python3 scripts/ue_extract_fluidflux_scene.py --resume
python3 scripts/ue_extract_fluidflux_scene.py --verify
```

- `ue_extract_fluidflux_scene.py --verify` passed offline (`38` meshes, `957` actors across `12` maps, `974` parts, `192` ISM instances, `4` terrains).
- Independent verification via `ue_surface_mesh.validate_mesh` passed `38/38`, and `ue_hyper_terrain.verify` passed all `4/4` `.fpl` files (`190x127`, `442x316`, `316x316`, `2541x2414`).

---

## 6. PBR Textures & Material Slot Bindings (Wave 41 / Lane 41A)

- **Extractor Script (`GPL-3.0-only`):** [ue_extract_pbr_textures.py](file:///Users/xmacbookm5/Projects/deluxeSoftware/fp-engine/scripts/ue_extract_pbr_textures.py)
- **Outputs:**
  - `port_mounts/port-archives/fluid-flux/scene/textures/<id>_<name>.png` (`44` RGBA8 PNGs capped at `<= 1024px`, `56,660,942` bytes; `16` sRGB, `28` linear)
  - `port_mounts/port-archives/fluid-flux/scene/materials.json` (`foreplay.pbr_materials/1`), mapping `meshes[mesh_id] -> [slot_materials]` (`38` StaticMeshes, `45` slots: `37` bound + `8` default `WorldGridMaterial`), `materials[name]`, `materials_by_id[id]` (`188` total: `115` `Material` + `73` `MaterialInstanceConstant`), and `textures[rel_path]`.
- **Verification:**
  ```bash
  python3 scripts/ue_extract_pbr_textures.py --verify
  ```
  Passed offline: `44/44` PNGs verified (`IHDR <= 1024px`, CRC32, `zlib` `IDAT` scanlines, SHA-256 digests) and `188/188` materials + `38/38` meshes verified.
