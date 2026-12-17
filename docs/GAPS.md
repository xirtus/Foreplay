# Foreplay Engine — Honest Master Gap Ledger (`docs/GAPS.md`)

> **Rule Zero:** No subsystem may be called "Ported", "Closed", or "Complete" until every open gap under it passes **all three gates**:
> - **Gate A (Build & Determinism):** `cargo test` + `cargo clippy -- -D warnings` + fixed-step determinism.
> - **Gate B (Visual Proof):** Side-by-side 1080p/720p render inspection against **Mac Metal UE 5.9 Oracle** renders AND/OR real-world reference photos.
> - **Gate C (Performance Proof):** Measured Metal/Vulkan GPU frame time (`ms/pass`) & VRAM (`MB`) vs UE 5.9 baseline.
>
> **Truth Ladder:** `L0: Unextracted` → `L1: Extracted (100% source assets/shaders/audio)` → `L2: Live Wired (Unified Renderer, zero paperware)` → `L3: 1:1 Parity (visual + behavior oracle matched)` → `L4: Moonshot Superior (beats UE5 in realism & efficiency)`.

---

## Summary Dashboard (Honest Status — `2026-12-16`)

| Track / Subsystem | Current Level | Target | Blocking Reality Today |
|---|---:|---:|---|
| **Unified AAA Renderer (`foreplay-render`)** | `L0–L1` | `L4` | 5 siloed renderers; >50% (`~39k` LOC) dead/test-only; `fluid_flux.rs` has 0 shadows/AO/SSR; `wgpu_backend.rs` untextured vertex-color |
| **Nanite Rust Rewrite (`foreplay-nanite`)** | `L0` | `L4` | **0 pixels rendered anywhere**; `visbuf_pipeline.rs` is a fake CPU bbox proxy; `nanite_virtual_stream.rs` has 0 callers; `fluid_flux.rs` uses crude Rossignac-Borrel decimation |
| **Niagara Rust Rewrite (`foreplay-niagara`)** | `L1` | `L4` | Pure-ALU sine-wave circle quads only; 0 flipbooks, 0 ribbons, 0 mesh particles, 0 soft depth fade, 0 shadows, 0 SWE/terrain collision, 12/17 FluidFlux Niagara systems missing |
| **Port 1: FluidFlux 1:1 + Moonshot Water** | `L1` | `L4` | Meshes/landscapes extracted, but `43` PNGs silently fail to load (`materials.json` path/schema bug); `0` HLSL extracted (`ue_deep_uasset_scrape.py:866` drops >200 char strings); SWE hidden on waterfall cliff & replaced by flat cosine ribbon |
| **Port 2: Hyper GameDev Suite (Track H)** | `L1–L2` | `L3` | `parity.json` = **`0 / 93` equivalent** (`93/93 partial`), `0` UE oracle runs captured |
| **Port 3: Voyager FPS** | `L1–L2` | `L3` | `436` `.fpm` + `99` `.fpa` + `22` `.umap` extracted, but split-brain 3-way duplication (`bin/voyager_fps.rs` vs toy `VoyagerLiveArena` in Fernbank); missing full textures/audio/anims in Unified Renderer; 12/15 `foreplay-fps` modules unwired |
| **Port 4: Skate 3 (`skate_v2`)** | `L1` | `L3` | `skate_v2.rs` (2,755 LOC) has **0 live usages**; Fernbank runs toy stub on invisible floating `y=6m` plane with `manual_tilt: 0.0` hardcoded |
| **Port 5: X-Tricky (`j3games/xtricky`)** | `L0` | `L3` | Real 72,965 LOC `j3games/xtricky` repo ignored; `xtricky_snow.rs` dead code; Fernbank spawns on **invisible `y=95m` plane over `-60m` ocean** with lying HUD hints & broken camera/physics |
| **Port 6: CitySample Vehicles / Flight / AI** | `L1` | `L3` | 20/21 `foreplay-ai` modules (~99%) unwired; `vehicle.rs`/`vehicle_demolition.rs`/`aerial_armor.rs` unwired in Fernbank; AegeanHarbor 100% invisible due to Frame-1 cull bug |
| **Fernbank 2.0 Open World** | `L0` | `L4` | Not started; current `--fernbank` is Hyper's coastal island with 7 glued floating-pad zones (`fernbank_independence_report.json` 100% claim is false) |

---

## P0 — FluidFlux & Photorealistic Water / Waterfall Gaps

- [ ] **GAP-FF-001 (`L0→L1`) — Extract 100% FluidFlux HLSL & Material Graphs:** **MAJOR PROGRESS (`2026-12-16`):**
  - Mac UE 5.9 headless extractor (`scripts/ue59_mac_fluidflux_extract.py`) extracted **81/81 full-res 4K `Texture2D`s** (`439 MB`), **12/12 `SoundWave`s** (`39 MB` WAVs), and **73/73 `MaterialInstanceConstant`s** with **0 errors**.
  - New O(N) verbatim HLSL extractor (`scripts/ue_extract_verbatim_hlsl.py`) extracted **38 material files (66 verbatim HLSL blocks: `MF_ShallowIntegrateVelocity`, `MF_DampWave`, `MF_Swirl`, `MF_LightScattering`, `MF_UnderwaterReflection`, `MF_Aberration`, `MF_Blur`, `MF_ContainerVolume`, etc.)** and **29 Niagara files (117 verbatim GPU compute HLSL shaders: `NS_FluxSplashArea`, `NS_FluxFoam`, `NS_Bubbles`, `NS_FluxFishes`, `NS_FluxRain`, etc.)** into `port_mounts/oracle-runs/ue59-fluidflux/exports/fluidflux_verbatim_hlsl.json`.
  - Remaining to close `GAP-FF-001`: export `VolumeTexture` caustics, `WP_DefaultWaveProfile` LUT raw float array, and `14` swimming `AnimSequence`s.
- [ ] **GAP-FF-002 (`L0→L1`) — Mac Metal UE 5.9 Oracle Visual Reference Pack:** **PARTIAL PROGRESS (`2026-12-16`):** Added `--capture <dir>` to `bin/fluid_flux` and captured all 4 Foreplay baseline renders (`1280×720`) in `port_mounts/oracle-runs/ue59-fluidflux/captures/`, visually confirming: (1) Rossignac-Borrel decimation mangles rocks into spiked clay blobs (`foreplay_FluxRiverDynamicMap.png`), (2) zero PBR textures / zero shadows / zero AO, (3) razor-sharp rectangular paper-card waterfall ribbon (`foreplay_FluxWaterfallMap.png`), (4) unchecked refraction ghost-halo bleed around rocks (`foreplay_FluxBeachMap.png`), (5) blinding solid white mist wall (`foreplay_FluxCoastlineMap.png`), (6) swimming-pool cyan river color + uniform dot particles. **Blocked for live UE 5.9 MetalRHI screenshots:** Xcode 27.3 requires `xcodebuild -downloadComponent MetalToolchain` once before `UnrealEditor -RenderOffScreen` can compile Metal shaders.
- [ ] **GAP-FF-003 (`L1→L2`) — Fix Silently Broken FluidFlux PBR Texture & Material Loading:** Stop painting flat sine-wave vertex colors (`fluid_flux.rs:518-565`). Load and bind real extracted Albedo + Normal + ORM/Roughness textures for all `38` `.fpm` meshes (`SM_GroundRevealRock001/002`, `SM_River_Rock_01`, `SM_Boat`, `SM_Palm`, `SM_Crate`, etc.) and landscape layers (`T_CliffRockTile_03_D/N`, `T_Sand_D/NAC`, `T_GroundGrass_D/N`).
- [ ] **GAP-FF-004 (`L1→L2`) — Real Shadows, GTAO & IBL in Fluid Scenes:** Add 4-cascade Directional Shadow Maps (CSM) with PCF/PCSS soft penumbras, contact shadows, GTAO crevice darkening inside basalt gorges/boulders, and Hillaire sky IBL cubemap so cliffs and water are grounded in real lighting—zero flat Blinn-Phong.
- [ ] **GAP-FF-005 (`L1→L2`) — Kill the Fake Cosine Waterfall Ribbon; Run True Continuous SWE Over Cliff + Rocks:** Remove `is_waterfall_lower` SWE hiding (`fluid_flux.rs:4005`) and the disconnected cosine-striped `WaterfallCascadeMesh` (`fernbank_world_props.rs:1905-2090`). Rasterize real `Landscape + StaticMesh` rocks into the `512×256`–`1024×256` SWE heightmap, implement `MF_ShallowIntegrateVelocity` (`OvershootingLimit/Blend`) + `MF_DampWave` + `MI_WaterfallOver` (`WaterDitherSlope`, tangent-stretched velocity-advected `T_WaveFoam` + normal maps + live scene-color refraction), augmented by SWE-coupled ballistic fluid streams & FLIP spray sheets.
- [ ] **GAP-FF-006 (`L1→L2`) — Real Water Reflections, Depth-Tested Refraction & Underwater Meniscus:** Add Planar Reflection + Hi-Z raymarched SSR (reflecting cliffs, boulders, waterfall mist, palms, boat), depth-tested Snell refraction (no foreground bleeding!), 3-tap RGB caustics (`LightDirectionShift=0.008`) with foam shadow (`MF_CausticsFoamShadow`), persistent wet-rock/sand drying hysteresis (`WetmapDryingDelay`/`Speed`), and true screen-space half-submerged meniscus (`MF_WaterlineCurve`, `MF_Aberration`, `MF_Blur`, god-rays, lens droplets).
- [ ] **GAP-FF-007 (`L1→L3`) — Coastline Jump-Flood SDF, 21-Frame Breaking Wave LUT, Buoyancy, Swimming & Spatial Audio:** Implement GPU Jump-Flood `BP_FluxCoastlineDomain` SDF, `WP_DefaultWaveProfile` plunging-tube displacement, 5-pontoon `DA_BuoyancyBoat` / `Crate` / 8-bone `Ragdoll` async GPU-to-CPU readback buoyancy, boat driving, mannequin swimming (`14` clips), and spatialized `22`-clip river/waterfall audio.
- [ ] **GAP-FF-008 (`L3→L4`) — Moonshot Water Superiority Track:** Narrow-band 3D FLIP/MPM plunge & breaking-crest splash solver (`< 1.2 ms` GPU), adaptive multi-resolution SWE (`5 cm` near waterfalls/player), and deep-shadowed volumetric mist plumes beating UE 5.9 Metal in both realism and frame time/VRAM.

---

## P0 — Unified Renderer, Real Nanite & Real Niagara Gaps

- [ ] **GAP-ENG-001 (`L0→L2`) — Consolidate 5 Fragmented Renderers Into One Unified `foreplay-render` Pipeline:** Quarantine/archive dead paperware (`~39k` LOC) and unify `hyper_draw.rs`, `bin/fluid_flux.rs`, `bin/voyager_fps.rs`, `bin/athenaion_open_world.rs`, and `wgpu_backend.rs` onto ONE real PBR/Shadows/GTAO/IBL/SSR/AgX/TAA render graph.
- [ ] **GAP-NAN-001 (`L0→L3`) — Real Nanite Rust Rewrite (`foreplay-nanite`):**
  - Offline `.fpnan` Cluster-DAG cooker (`128`-tri meshlets, balanced graph partitioning, boundary-locked QEM simplification, `64 KiB` compressed virtual pages) replacing `decimate_cooked_mesh_for_batch` and fake `visbuf_pipeline.rs`.
  - GPU 2-pass Hi-Z occlusion culling + SSE `< 1.0 px` DAG cut + real async disk-to-VRAM LRU page streaming.
  - Hybrid Hardware + Compute Software micro-polygon 64-bit `VisBuffer` rasterizer + single-pass analytic-derivative PBR material resolve + micro-displacement.
- [ ] **GAP-NIA-001 (`L1→L3`) — Real Niagara Rust Rewrite (`foreplay-niagara`):**
  - Data-driven emitter/module stack reading UE5 `NiagaraSystem`/`RapidIterationParameters` (`Spawn`, `Initialize`, `Update`, `Collision`, `Death-Burst Sub-Emitters`, `SimStage`).
  - All 4 renderers: **Flipbook Sprites** (extracted `4×2`/`8×8` splash & mist atlases + optical-flow blending + **depth-buffer soft-particle fade** + shadow reception + back-to-front sorting + backlit HG scattering), **Ribbons** (waterfall tendrils, snow rooster-tails, contrails, tracers), **GPU Instanced Meshes** (`SM_Fish`, `SM_Leaf`, `SM_Bottle`, `SM_Ball`, `SM_PlantBending`), and **Volumetric Mist Sheets**.
  - Direct GPU compute binding to `FluidFluxGpu` cells + terrain heightfield + rock SDF + scene depth buffer (`NMS_FluxStateData`, `NMS_FluxForce`, `NMS_FluxGroundCollision`).

---

## P1 — Standalone 1:1 Project Port Gaps (Finish BEFORE Fernbank 2.0 Integration)

- [ ] **GAP-HYP-001 (`L2→L3`) — Hyper GameDev Suite `93/93` Equivalent:** Extract missing Hyper textures/materials/audio, capture UE Oracle baselines, drive `docs/ports/hyper-gamedev-suite/parity.json` from `0/93` → `93/93` equivalent while keeping Track H assets/UI strictly isolated.
- [ ] **GAP-VOY-001 (`L1→L3`) — Voyager FPS 1:1:** Extract 100% of Voyager `Texture2D` PBR sets, `MaterialInstanceConstant`s, animations, audio, and Niagara VFX; eliminate 3-way duplication; wire all 15 `foreplay-fps` modules across all 22 extracted `.umap` levels inside the Unified Renderer.
- [ ] **GAP-SK8-001 (`L1→L3`) — Skate 3 1:1:** Eliminate 3-way duplication; wire `foreplay-physics::skate_v2` (enriched from `SK8-ENGINE/skate-3-rust-engine` study) with decoupled board/body/feet IK, full right-stick Flick-It + keyboard bindings, manuals (fix `manual_tilt: 0.0`), rail/ledge spline grinds, curved bowl/vert pumping, active-ragdoll bails, camera feel, and foley audio in a dedicated standalone Skate Park sandbox.
- [ ] **GAP-XTR-001 (`L0→L3`) — X-Tricky 1:1 (Real `j3games/xtricky` Port):** Delete the invisible `[220, 95, 180]` floating pad; REA-port `/Users/xmacbookm5/Projects/j3games/xtricky` (`72,965 LOC`) including real sculpted alpine mountain terrain, GPU-deformable snowpack (`xtricky_snow`), carving, full grab/spin/frontflip/backflip/press/rail/UBER trick controls + gamepad, snow rooster-tail Niagara ribbons, and cliff wingsuit handoff in a standalone Alpine Mountain vertical slice.
- [ ] **GAP-VEH-001 (`L1→L3`) — Vehicles, Heroic Flight & Athena AI:** Wire `foreplay-physics::{vehicle, vehicle_demolition, aerial_armor}` and `foreplay-ai` (`athena_ecs`, `crowd`, `statetree_smartobjects`, `eyes`, `flock`) into live gameplay; eliminate `fernbank_vehicles.rs`/`fernbank_locomotion.rs` duplicates; fix Frame-1 static GPU commit bug.

---

## P2 — Fernbank 2.0 Purpose-Built Open World Gaps (Starts ONLY After P0–P1 Pass Gates)

- [ ] **GAP-FB2-001 (`L0→L3`) — Purpose-Built `4 km × 4 km` Streaming World Map:** Author real unified geography (Alpine Summit & Glaciers → Meltwater Basalt Gorge & Multi-Tier Waterfalls → Voxel/SDF Cave & Bunker Network → Coastal City, Paved Highways & Skate District → Tropical Bay, Reefs & IFFT Ocean) with zero floating pads and zero Hyper map dependency.
- [ ] **GAP-FB2-002 (`L0→L3`) — One Unified Seamless Player State Machine:** Single ECS player (`foreplay-sim` + `foreplay-physics`) seamlessly transitioning across On-Foot/Parkour/Climb/Melee, Voyager 1P-3P Shooting, X-Tricky Snowboarding, Skate 3 Skateboarding, Wingsuit/Flight, Driving/Boats, and Swimming/Diving.
- [ ] **GAP-FB2-003 (`L0→L3`) — True 100% Fernbank Asset Independence & Brand Isolation:** Replace placeholder procedural capsule rigs and all Hyper source world/mesh/audio dependencies with honest provenance in `docs/ports/fernbank/assets.md`.
