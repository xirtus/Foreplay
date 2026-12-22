# Stage A Porting & Parity Audit: 3JGames Three.js Flagships → Foreplay

> **Scope:** Read-only architectural, shader, physics, gameplay, and asset audit of the four 3JGames Three.js flagships (`suprasurfer`, `xtricky` + `3jsurftricky` + `surfmechanics`, `tartarus`, `jem+tekkaman movie` / `tekkajem game`) and `Three.js Water Pro v3.5.1.zip` (inspected in-memory via `unzip -l` / `zipfile`, zero extraction or asset duplication).
> **Target Engine:** Foreplay (`/Users/xmacbookm5/Projects/sexlife/Foreplay`) — 2-Step Migration Pipeline (`foreplay-threejs` + `QuickJsComponentRunner` → Native Rust + WGSL Compute + `foreplay-export::wasm_webgpu` ≤ 128 KB core runtime).

---

## 1. Executive Portfolio Matrix

| Project | Path (Read-Only) | Stack & Versions | Total Files / Footprint | Code Files / LOC | Shader / TSL Files | Primary Asset Footprint | License & Clean-Room Status |
| :--- | :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| **Suprasurfer** | `/Users/xmacbookm5/Projects/suprasurfer` | `three ^0.185.1` (`three/webgpu` + `three/tsl`), `vite ^8.2.2`, WebAudio Worklets | 7,029 files / **2,807.51 MB** | 563 / 90,618 LOC | 53 inline TSL/GLSL | 88 `.glb` (1,568.33 MB), 3,154 `.bvh` (867.09 MB), 27 `.gif` (163.04 MB), 3,092 `.json` (27.92 MB) | First-party 3JGames + open `poseidon` ref → **Safe for MPL-2.0 runtime** |
| **Xtricky** (`xirtus-mountain`) | `/Users/xmacbookm5/Projects/j3games/xtricky` | `three ^0.180.0`, `@dimforge/rapier3d-compat ^0.20.0`, `vite ^7.1.0`, `3JSE_Harness_v0.2` | 1,335 files / **650.14 MB** | 733 / 72,965 LOC | 51 inline GLSL/TSL | 196 `.glb` (579.35 MB), 74 `.jpg` (28.16 MB), 26 `.png` (5.09 MB) | First-party 3JGames + Solonenko/Mobley Jerlov tables → **Safe for MPL-2.0 runtime** |
| **3JSurfTricky** (companion) | `/Users/xmacbookm5/Projects/j3games/3jsurftricky` | `three 0.184.0`, `vite ^6.0.0` | 39 files / **28.37 MB** | 27 / 6,147 LOC | 4 inline GLSL | 8 `.glb` (28.08 MB) | First-party 3JGames → **Ideal Wave 0 vertical slice** |
| **SurfMechanics** (archive) | `/Users/xmacbookm5/Projects/j3games/surfmechanics` | KSPS C/C++ (`KS/`, `NGL/`, `NSL/`, `NVL/`), `poseidon-ref`, `waterpro-ref` | 6,425 files / **3,071.02 MB** | 2,442 / 731,421 LOC | 177 (incl. refs) | 3,182 `.png` (2,062.14 MB), 123 `.glb` (737.37 MB), 94 `.fbx` (51.47 MB) | KSPS C/C++: **Public Domain / MIT** (likenesses excluded); `waterpro-ref`: **Proprietary (do not copy)** |
| **Tartarus** (`tartarus`) | `/Users/xmacbookm5/Projects/j3games/tartarus` | `three 0.185.1` (`three/webgpu` + `three/tsl`), `@dimforge/rapier3d-compat 0.20.0`, `vite 7.1.0` | 738 files / **989.20 MB** | 258 / 42,030 LOC | 17 inline TSL | 382 `.glb` (955.93 MB), 62 `.webp` (7.85 MB), 22 `.json` (19.04 MB) | First-party 3JGames → **Safe for MPL-2.0 runtime** |
| **TekkaJem** (`jem+tekkaman movie/tekkajem game`) | `/Users/xmacbookm5/Projects/jem+tekkaman movie/tekkajem game` | `three 0.186.1` (`three/webgpu` + `three/tsl`), `vite 7.1.0` *(outer movie dir: 4,205 files / 2,704.17 MB)* | 1,083 files / **980.02 MB** | 817 / 98,839 LOC *(src/: 427 / 69,474 LOC)* | 208 in `src/` (203 repo-wide matched) | 115 `.glb` (954.28 MB), 5 `.png` (13.34 MB), 89 `.json` (2.04 MB) | First-party prototype (IP/likenesses stay in game content; mechanics & RPG core genericized for MPL-2.0) |
| **Three.js Water Pro v3.5.1** | `/Users/xmacbookm5/Projects/j3games/Three.js Water Pro v3.5.1.zip` | `three >=0.181.0` (`three/webgpu` + `three/tsl` + WebGL2 fallback), TS `5.6.3`, Vite `6.0.1` | 641 files (734 zip entries) / **44.53 MB** uncompressed | 373 `.ts` (175 in `src/`) / 1.87 MB TS | Full TSL shader-class & WebGPU compute suite | 33 `.jpg` (12.43 MB: foam/splash/sand/rock), 10 `.glb` (11.33 MB), 4 `.mp3` (4.73 MB) | **PROPRIETARY (`DRG Software Solutions LLC`) — DO NOT COPY.** Clean-room algorithm reference only. |

> [!CAUTION]
> **Licensing & Clean-Room Boundary (`AGENTS.md` Compliance):**
> `Three.js Water Pro v3.5.1.zip` carries `© 2025–2026 DRG Software Solutions LLC. Proprietary — licensed, not sold.` Never copy its TypeScript, TSL, or texture assets into Foreplay (`MPL-2.0` runtime or `GPL-3.0-only` editor). All Foreplay water shaders must be **clean-room Rust + WGSL implementations** derived strictly from published papers (Tessendorf 2001/2004, JONSWAP Hasselmann 1973, Solonenko & Mobley 2015 Jerlov tables) and first-party 3JGames (`suprasurfer` / `xtricky` / `tartarus` / public-domain `KSPS`).

---

## 2. Per-Project Deep Feature Audits

### 2.1 Target 1: `suprasurfer` — Infinite Sculpted Barrel & Island Life Sandbox

- **Architecture & Dual-Generation Water:**
  - **Legacy Build (`game/src/`):** FFT ocean cascade (`game/src/vendor/poseidon/{Ocean,OceanCascade,fft,spectrum,maps,fresnel,oceanSurfaceMaterial,atmosphere,sky}.js`) stitched to a KSPS-inspired column wave (`game/src/wave/waveMaterial.js`). Explicitly superseded by `DESIGN.md` due to seam artifacts, stretched foam, and column curtains.
  - **Ground-Up Redesign (`src/perfect/`, 22 files — WebGPU + TSL):**
    - `PerfectWave.js`: Single continuous sculpted cross-section mesh (`SEG = { F:16, IN:44, TIP:5, OUT:34, BACK:24, BF:16 }`, `NU = 139`) parameterized by height `H` (2–40 m), `aspect`, `tubeLen`, `wrap` (up to ~330°), `lipThick`, `peelDir`. Smoothly morphs along the peel line (`shoulder → open face → pocket → barrel → foam ball`) with zero seams; wave frame moves with the curl while coastline/reef stream past.
    - `WaterImpactField.js`: Shared CPU + TSL GPU impulse field (`CAP = 6` active impact slots packed in `uniformArray` of `Vector4`s). Evaluates a damped cavity rebound + travelling gravity-wave packet (`impactResponse(r, t, width, amplitude, speed, life, foamGain)`) so CPU surfer/splash contact and GPU wave displacement/foam match identically.
    - `waveSurfaceMaterial.js`, `GaussianSpray.js`, `DiveImpactFX.js`, `RideContact.js`, `TubeRider.js`, `SwimControls.js`, `SwimPose.js`, `SwimStyles.js`, `ShaderWarmup.js`.
- **Open-World Island Subsystems (`src/`):**
  - **Surfing & Skate:** `src/game/` (`BalanceMeter.js`, `Rider.js`, `Score.js`, `TubeCam.js`, `autopilot.js`) + `src/skate/` (9 files: `park.js`, `physics.js`, `tricks.js`, `skatePose.js`, `goals.js`, `fx.js`).
  - **Sailing & Hydrofoil:** `src/sailing/` (15 files: `FoilDynamics.js`, `SailingPhysics.js`, `MarineField.js`, `MarineContact.js`, `Navigation.js`, `VesselPlans.js`, `YachtInterior.js` + `rosebud/` social hub).
  - **Multi-Modal Traversal & Vehicles:** `src/drive/` (15 files incl. custom `engineSynth.worklet.js` WebAudio AudioWorklet), `src/air/` (10 files: flight physics & airfield), `src/crash/a320/` (airframe damage), `src/sub/` (submarine), `src/traversal/` (21 files: `CliffClimbController.js`, `DivePhysics.js`, `HarborDiveTower.js`).
  - **Underwater Reef & Combat:** `src/reef/` (27 files: `Reef.js`, `PredatorCombat.js`, `MermaidPlayer.js`, `Arsenal.js`, `DiveHud.js`, `InstanceBatches.js`) + `src/gunplay/` (FPS viewmodels/ballistics) + `src/combat/`.
  - **Life Sim, Career, Cinema & Story:** `src/career/` (20 files), `src/story/` (38 files across `scenes/ch1..ch5`, `beats/`, `opening/`), `src/cinema/` (14 files: camera rigs, head-look, voice bank), `src/expedition/` (`WorldStreamer.js`, `FastPassMap.js`), `src/treasure/` (14 files: metal detector, tide, dig).
- **Asset Bottleneck:** 2.81 GB total dominated by **88 unoptimized `.glb`s (1,568 MB)** and **3,154 raw `.bvh` mocap clips (867 MB)**. Stage B must bake `.bvh` into quantized binary animation banks (`foreplay-core` / `fpck` external packs) and convert `.glb` to meshlets + KTX2/BC7 textures.

---

### 2.2 Target 2: `xtricky` (+ `3jsurftricky` & `surfmechanics`) — All-Seasons Alpine Physics, Freestyle Tricks & Surf Heritage

#### A. `xtricky` (`xirtus-mountain`)
- **Core Stack:** `three ^0.180.0` + `@dimforge/rapier3d-compat ^0.20.0` + `vite ^7.1.0`. Includes `3JSE_Harness_v0.2/` directly in the repo root.
- **World & Causal Surface Field (`mountain-core/field/`, 14 files + `src/world/`, 39 files):**
  - 3 shared regional alpine worlds, **120 authored route families** (600 branch definitions), instant **Winter / Summer** seasonal toggle (`mtsummer/src/`, 42 files).
  - `world-field.js`, `trail-field.js`, `cliff-field.js`, `gaussian-contact-projection.js`, `liquid-contact-fx.js`, `liquid-spray-sheets.js`, `paint-deposits.js`: A unified causal ground-response field queried by skis, boards, tires, hooves, boots, and paintballs, with persistent write-back (ruts, tracks, paint).
  - **Physical Water Optics (`src/world/vendor/poseidon-water.js`):** Implements **Solonenko & Mobley (2015)** Jerlov `1C` & `3C` coastal absorption/scattering tables (`600/550/450 nm`) with Petzold particle forward-scattering `g = 0.924` and diffusion attenuation `μ = sqrt(3·a·(a + b·(1 - g)))`, replacing ad-hoc SSS swatches with physically accurate path-length transmittance `exp(-μ·d)`.
- **Multi-Sport Physics & Locomotion:**
  - **Snow & Air (`src/aero-vision.js`, `src/rider.js`, `src/climbing/`):** True Earth gravity (`9.81 m/s²`), preload jump (`3–5 m/s`), landing strain/absorption, wingsuit, BASE, speed riding, and a deep **paraglider canopy aerodynamics model** (brake turns, wingovers, spirals, speedbar, big ears, front-riser dive/collapse, full stall).
  - **Freestyle Trick & Combo Engine (`src/freestyle/`, 19 files):** `controller.js`, `contact-network.js`, `flow-response.js`, `gestures.js`, `grab-pose.js`, `bowl.js`, `mogul-gardens.js`, `rock-ramp.js`, `recovery.js`. Supports rail/rock/blade grinds, frontside/backside boardslides, wallrides, nose/tail manuals with dynamic instability & balance correction, combo multipliers with repeat-trick decay (`repeats` set), `CHAIN_GRACE` timer, flow meter, and bail recovery.
  - **Animation & Retargeting (`src/locomotion/`, 22 files + `src/characters/`, 9 files):** Inertialized blending (`inertialize.js`), bone retargeting (`retarget.js`), Anima rig, `skate-anim-graph.js`, `skate-blade-contact.js`, plus horse gaits (`mountain-core/horse/`), bicycles, motorcycles, 4x4 rock crawlers, snowmobiles, and paintball combat (`src/combat/`, 22 files).
  - **Runtime Residency (`src/runtime/`, 12 files):** `performance-governor.js`, `gpu-timer.js`, `actor-residency.js`, `physics-residency.js`, `spatial-residency.js`, `underwater-pass.js`.

#### B. `3jsurftricky` ("Space Surf Tricky")
- **Why It Matters for Foreplay:** At only **27 code files (6,147 LOC)** and **28.37 MB** (8 `.glb`s), this is the cleanest standalone vertical slice for Stage B Wave 0 validation.
- **Exact Mechanics (`src/game/WaveField.js` + `src/game/mech.js`):**
  - **Closed-Form Analytic Half-Pipe Tsunami (`h(x, z, t)`):** Both the rider's **5 suspension rays** and the water vertex shader (`src/render/Ocean.js`) evaluate the exact same closed-form function — zero mesh-collider mismatch, zero fall-through.
  - **Measured SURF SPACE Constants (`mech.js`, meter-scaled `1/80`):** `MAX_SPEED = 15 m/s`, `SPRING = 10 s⁻²`, `DAMP = 1 s⁻¹`, `THROTTLE = 6.75 m/s²`, `JUMP = 3.0 m/s`, `AIR_YAW = 9 rad/s`, `AIR_FRAMES_TRICK = 45`, `LAND_TOL = 0.5`, `LAND_KICK = 0.75 m/s` + 2 s zero-drag boost on square landing.
  - **Signature Drift-Carve Feel:** Board steers *itself* (turn rate `4.5 → 1.35 rad/s` with speed) while water pulls velocity toward heading at `8 s⁻¹` (`4 s⁻¹` while carving = arcade drift).

#### C. `surfmechanics` (Reference Archive)
- Houses the **public-domain / MIT** Kelly Slater's Pro Surfer (`KS/`, `NGL/`, `NSL/`, `NVL/` — 503 `.cpp`, 732 `.h`, 108 `.c`, notably `wave.cpp`) alongside `poseidon-ref/` (WebGL2/WebGPU FFT cascade) and `waterpro-ref/`. Only KSPS algorithms (stripped of likenesses) and `poseidon-ref` are eligible for MPL-2.0 clean-room porting.

---

### 2.3 Target 3: `tartarus` — Procedural Hollow-Earth WebGPU Souls/FF7R Action RPG

- **Core Stack:** `three 0.185.1` (`three/webgpu` + `three/tsl` `RenderPipeline` & `MeshPhysicalNodeMaterial`) + `@dimforge/rapier3d-compat 0.20.0` + `vite 7.1.0`.
- **Procedural Voxel/SDF Cave World (`src/world/`):**
  - `sdf/cave-sdf.js` + `macro-graph.js` + `sdf/rock-detail.js`: Authored macro cavern graph warped, pinched, bedded, tilted-block fractured, and decorated with speleothems.
  - `mesher/surface-nets.js` + `mesher/mesh-worker.js` + `chunks.js`: **16 m chunks** meshed via **Surface Nets** in a Web Worker pool. LOD0 (`0.5 m` voxel) builds Rapier trimesh colliders; LOD1/LOD2 stream beyond. Enforces a **2.5 ms/frame** install/collider budget, predictive 32 m (2 s) lookahead streaming, and 6 m LOD hysteresis.
- **FF7R + Sekiro Hybrid Combat Engine (`src/combat/ff/`, 21 files):**
  - `combat-core.js` + `combat-data.js`: Pure simulation decoupled from renderer. Dual stances (`OPERATOR_CHAIN`, `PUNISHER_CHAIN`), ATB gauge & 6 abilities (`Braver`, `Focused Thrust`, `Infinity Spin`, `Fire`, `Cure`, `Flare`), `Limit Break`, Tactical Mode slow-mo, directional locked/unlocked dodge rolls (`dodgeIntent`).
  - `duel.js`: Sekiro-style `deflectWindow`, `chainPosture`, `postureRegen`, `riposteDamage`, perilous attack counters (`rollPerilous`, `perilousAnswered`), perfect dodge, and blade-clash detection.
  - `giant.js`: Multi-part giant boss targeting (`makeParts`, `strikePart`, `mendLegs`, `entersPhaseTwo`).
  - `fierce.js` + `knockback.js` + `swing-feel.js`: Fury escalation, breadcrumb navigation, pounce arcs, hitstop (`src/feel/hitstop.js`), and AI LOD (`src/world/perf/ai-lod.js`).
  - **Hybrid Modes:** First-person gunplay (`src/combat/{gun,ballistics,damage}.js`), allied cave party (`src/party/`, 6 files), Rosebud ATB social/persuasion actions, winged armor flight (`src/anim/wings.js`), and rock crawler vehicle (`src/physics/vehicles/`, 14 files).
- **WebGPU TSL Rendering & Shared 3JGames DNA (`src/render/`, 25 files):**
  - `water.js`: Direct TSL WebGPU port of Xtricky's Jerlov `1C` underwater pass (`physics/field/water-optics.js`): fog integrated strictly over the **submerged ray segment** (half-submerged lens accuracy), midpoint single-scattering inscatter, crisp meniscus line, dual-noise swimming distortion, and bioluminescent Lethe bed glow.
  - Reuses Xtricky's 3D causal ground field (`src/world/cave-field.js`) and Suprasurfer's swim strokes & 75 s breath/dive computer (`src/player/swim-state.js`).
  - Custom TSL shaders for rock triplanar/bedding (`rock-material.js`), flashlight volumetric beam (`flashlight-beam.js`), glowing creature eyes (`creature-eyes.js`), gore/contact FX, and color grading (`grade.js`).
- **Asset Footprint:** 989.20 MB dominated by **382 `.glb`s (955.93 MB)** + 62 `.webp` textures (7.85 MB) + 22 `.json` (19.04 MB).

---

### 2.4 Target 4: `jem+tekkaman movie` / `tekkajem game` — Multi-Genre Orbital Action, Stealth, Platformer & Pure-Core RPG

- **Workspace Split:**
  - Outer `/Users/xmacbookm5/Projects/jem+tekkaman movie` (4,205 files, **2,704.17 MB**) is a hybrid Blender/Python film pipeline (1,470 `.py` scripts, 552 `.png` = 888.67 MB, 37 `.mp4` = 764.31 MB, HTML screenplays) containing the standalone playable WebGPU game in `tekkajem game/`.
  - `tekkajem game/` (`tekkajem-golden-armada-prototype`): `three 0.186.1` (`three/webgpu` + `three/tsl` + HDR bloom + WebGL2 fallback), `vite 7.1.0`, **1,083 files / 980.02 MB** (115 `.glb` = 954.28 MB), **817 code files / 98,839 LOC** (`src/` alone: 427 JS files, 69,474 LOC, **208 TSL/shader files**).
- **Five Interlocking Gameplay Modes:**
  1. **Orbital 6-DOF Combat (Tekkaman + Pegas):** Suit jets, magnetic boot attachment to moving fleet hulls, Lance melee chains + magnetic throw/recall, Tek Wire grapple/reel, combat-earned Voltekka chest beam, escape-pod towing, flight rings, procedural Earth/atmosphere/12,500 stars/volumetric-style nebula.
  2. **Hologram AI & City Combat (Synergy + Jem):** Violet holographic companion with hull scan, non-solid decoy echoes that draw turret fire, Showtime 6-knight projection, Hologram City with 4 following bandmates & 4-seat JemMobile, tactical focus (`src/tac/`, 13 files incl. `merge-loop.js`, `command-menu.js`, `remap-model.js`).
  3. **Interior Stealth Sabotage (Andro):** Physical phase-breach into fitted reflective gold vaults with **native filtered planar reflections**, dithered cloak/camera fades, 6 rigged Red Soldiers, 119,998-tri Dobrai guardian, 38-second extraction.
  4. **Mutan 3D Platformer Subsystem (`src/mutan/`, 179+ files):** Remarkably complete standalone game-within-a-game: **44 abilities** (`abilities/`), **18 enemies** (`enemies/`), **45 levels** (`levels/`), **54 world mechanics** (`world/`), hub/dioramas/fabricator (`hub/`).
  5. **Renderer-Free RPG & Campaign Core (`src/rpg/`, 6 files + `src/campaign/`, 10 files + `src/story/`, 18 files + `src/tekkajem/`, 8 files):**
     - `src/rpg/core.js`: Pure, headless, node-tested progression engine using an idempotent `store.grantOnce(id, ...)` ledger (zero double-grant bugs on reload/replay), XP/level curves, DAG skill grids with SP & prerequisite validation, equipment loadouts, shop stock, and link-gated TekkaJem fusion (`isReserved`, `linkGate`).
     - 8-chapter campaign (`ch1-sanno-falls` through `ch7-starlight-rooftop` + `epilogue`) with concert (`src/concert/`), pier (`src/pier/`), and multi-stage flagship/crown/rooftop finale (`src/finale/`).
- **Verification Harness Heritage:** Extensive Playwright/headless visual & perf harnesses (`tools/perf-budget/`, `tools/rpg-harness/`, `tools/m3-gates/`, `tools/flagship-harness/`) — directly reusable as Stage B parity acceptance gates!

---

### 2.5 Reference Benchmark: `Three.js Water Pro v3.5.1.zip` (Proprietary — Clean-Room Algorithm Target)

- **Inventory (via `unzip -l`, not extracted):** 641 files (734 entries), **44.53 MB** uncompressed; 373 `.ts` files (175 in `src/`), 33 `.jpg` (12.43 MB: 4 foam, 8 splash, sand/rock 1K PBR), 10 `.glb` (11.33 MB), 4 `.mp3` (4.73 MB).
- **Architectural Highlights to Re-Implement Clean-Room in Foreplay WGSL:**
  1. **3-Cascade JONSWAP FFT Compute (`src/simulation/waves/webgpu/shaders/{spectrum,fft,computeNormals,sampleBuffers}.ts`):** Packs `Dx, Dy, Dz` displacement components into combined radix-2 shared-memory (`workgroupArray` + `workgroupBarrier`) FFT passes (3× fewer compute dispatches) with bit-reversal fused into spectrum time-evolution.
  2. **Rank-2 Separable Tessendorf (2004) iWave Wake Compute (`WakeIWaveCompute.ts`):** Factors the non-local `√(-∇²)` 441-tap `(2P+1)²` 2D convolution into a rank-2 separable kernel (`G ≈ Σᵣ λᵣ · eᵣ ⊗ eᵣ`) executed as two 1D compute passes + persistent world-anchored foam energy + sponge edge damping.
  3. **Clipmap LOD Surface + Hull Masking (`WaterSurfaceGeometry.ts`, `WaterMasking.ts`):** Concentric clipmap rings snapped to camera grid + depth/stencil boat-hull cutout mask.
  4. **Multi-Pass Underwater & Surface Pipeline (`RenderPassManager.ts`):** `SceneCapturePass` → `WebGPUWaterDepthPass` → `WaterReflectionGBufferPass` → `SSRPass` → `MaskPass` → `SunShaftPass`, plus modular TSL shader classes (`fresnel`, `sss`, `caustics`, 4-slot `foam*`, `RainRipples`, `Underwater`, `AtmosphericFog`).
  5. **GPU Spray & Buoyancy (`SpraySystem.ts`, `BuoyancySystem.ts`):** Baked hull emitters → GPU compute `emission`/`simulate`/`droplet` passes; multi-point pontoon buoyancy via `WebGPUWaveSampler`.

---

## 3. Mapping to Foreplay's 2-Step Migration Pipeline

Foreplay already ships the core building blocks for a zero-rewrite onboarding path followed by incremental native graduation:
- **Step 1 (Instant 1:1 Parity):** `foreplay-threejs` (`import_threejs_json_to_ir`, `compile_ir_to_threejs_project`, `feel::collect_feel_knobs`, `transpiler`) + `foreplay-script::QuickJsComponentRunner` (`crates/foreplay-script/src/ts_eval.rs`) + `foreplay-physics::rapier_backend`.
- **Step 2 (Native 120+ FPS & ≤ 128 KB WebGPU Export):** `foreplay-core` (Bevy ECS), `foreplay-render` (`wgpu_backend`, `meshlet::GpuMeshletCuller`, `gpu_gi_compute`), `foreplay-physics`, `foreplay-audio`, and `foreplay-export::wasm_webgpu` (`FPCKWASM` custom section packaging).

### 3.1 Step 1 vs. Step 2 Graduation Matrix

| Flagship | Step 1: Instant 1:1 Parity (`foreplay-threejs` + `QuickJsComponentRunner`) | Step 1 Gaps to Close in Foreplay | Step 2: Native Rust + WGSL Graduation (120+ FPS + 128 KB WASM Core) |
| :--- | :--- | :--- | :--- |
| **`3jsurftricky`** *(Wave 0 Pilot)* | Ingest scene & 8 GLBs via `foreplay-threejs`; run `mech.js` & `WaveField.js` verbatim in `QuickJsComponentRunner`; bind `WaveField` uniforms via `FeelSpecKnob`. | Bump `THREEJS_TARGET_VERSION` (`^0.174.0` → `^0.186.0`); expose `three/webgpu` + `three/tsl` import mode in `ThreeJsExportOptions`. | Port `WaveField.js` to WGSL vertex displacement + shared Rust `f32` evaluator; port `mech.js` 5-ray suspension to Rust ECS system. Core `.wasm` easily **< 64 KB** (external `.fpck` for GLBs). |
| **`suprasurfer`** | Run `src/perfect/` (`PerfectWave`, `TubeRider`, `SwimControls`, `Score`) + `src/skate/` + `src/career/` in `QuickJsComponentRunner`; bridge WebGPU TSL wave material through `foreplay-threejs`. | Add `uniformArray` / TSL `MeshPhysicalNodeMaterial` passthrough in `foreplay-threejs`; route `engineSynth.worklet.js` to `foreplay-audio`; stream external `.bvh`/`.glb` (never inline 2.8 GB!). | Graduate `PerfectWave` + `WaterImpactField` + `poseidon` FFT into **WGSL Compute Ocean (`foreplay-render`)**; bake 3,154 BVHs into compressed `foreplay-core` skeletal clips; meshlet-pack 88 GLBs via `foreplay-render::meshlet`. |
| **`xtricky`** | Leverage existing `3JSE_Harness_v0.2` conventions; map `@dimforge/rapier3d-compat` calls to `foreplay-physics::rapier_backend`; run `src/freestyle/controller.js` & route atlas in `QuickJsComponentRunner`. | Add `rapier3d-compat` shim in `QuickJsComponentRunner` host bindings; map `src/runtime/performance-governor.js` to Foreplay frame budgeter. | Graduate `mountain-core/field/` causal field + `src/freestyle/` trick state machine + paraglider aerodynamics + inertialized animation (`src/locomotion/inertialize.js`) to native Rust ECS + WGSL terrain/snow projection compute. |
| **`tartarus`** | Map `src/combat/ff/combat-core.js` (already renderer-free!) directly into `QuickJsComponentRunner`; bridge `cave-sdf` + `surface-nets` chunks via `foreplay-ir` procedural mesh nodes; map Rapier trimeshes to `foreplay-physics::trimesh_convex`. | Replace Web Worker pool (`mesh-worker.js`) with `foreplay-core` async task pool; port `water.js` TSL `RenderPipeline` underwater pass into `foreplay-render` post-process hook. | Graduate `cave-sdf.js` + `surface-nets.js` to **WGSL Compute Marching/Surface-Nets + async Rust trimesh builder** (eliminating 2.5 ms JS stall); graduate `combat/ff/` + `duel.js` + `giant.js` to Rust RPG combat crate; pack 382 GLBs into streaming meshlet `.fpck`. |
| **`tekkajem game`** | Run `src/rpg/core.js`, `src/tac/`, `src/campaign/`, `src/story/` directly in `QuickJsComponentRunner` (all pure JS!); ingest 115 GLBs & TSL materials via `foreplay-threejs` (`0.186.1`). | Support filtered planar reflection render targets (`Andro` gold interiors) and HDR bloom pass config in `foreplay-threejs::compiler.rs`; split `src/mutan/` as an optional sub-scene package. | Graduate orbital 6-DOF + magnetic-boot physics, Synergy decoy targeting, Mutan platformer physics, and `src/rpg/core.js` to native Rust ECS; keep `foreplay-export::wasm_webgpu` engine core **≤ 128 KB** with on-demand chapter `.fpck` streaming. |

> [!IMPORTANT]
> **128 KB WebGPU Export Budget Strategy (`foreplay-export::wasm_webgpu`):**
> None of the 4 flagships can embed their 28 MB – 2.8 GB asset libraries inside a 128 KB `.wasm` binary. The 128 KB budget applies strictly to the **compiled Rust/WASM engine + gameplay runtime core** (`\0asm` module + `FPCKWASM` manifest/scene IR), while `.glb` meshlets, KTX2 textures, baked skeletal clips, and audio banks stream asynchronously from chunked `.fpck` / HTTP range bundles (`foreplay-export::archive::FpckArchive`).

---

## 4. Cross-Pollination Architecture Map

The four flagships already share significant DNA (`xtricky` → `tartarus` causal field & Jerlov optics; `suprasurfer` → `tartarus` swimming; `xtricky` + `3jsurftricky` + `suprasurfer` freestyle tricks). Foreplay should consolidate these into **three reusable `MPL-2.0` engine subsystems**:

```mermaid
flowchart LR
  subgraph Water["1. FluidFlux / Poseidon WGSL Water (MPL-2.0)"]
    W1["suprasurfer: PerfectWave 139-seg barrel + WaterImpactField 6-slot impulse + poseidon FFT"]
    W2["xtricky & tartarus: Solonenko-Mobley Jerlov 1C/3C optics + submerged-ray underwater pass"]
    W3["Water Pro (Clean-Room Spec): 3-cascade JONSWAP FFT + rank-2 separable Tessendorf iWave + clipmap + buoyancy"]
    W_OUT["foreplay-render::water_wgsl + foreplay-physics::buoyancy"]
    W1 --> W_OUT
    W2 --> W_OUT
    W3 --> W_OUT
  end

  subgraph Tricks["2. Skate / Surf / Snow Trick-Combo Engine (MPL-2.0)"]
    T1["xtricky: src/freestyle/ grinds, boardslides, wallrides, manuals, repeat-decay, flow"]
    T2["3jsurftricky: mech.js drift-carve + 5-ray suspension + air-trick & clean-landing kick"]
    T3["suprasurfer: src/skate/tricks.js + BalanceMeter + TubeRider"]
    T_OUT["foreplay-core::trick_combo + foreplay-physics::board_suspension"]
    T1 --> T_OUT
    T2 --> T_OUT
    T3 --> T_OUT
  end

  subgraph RPG["3. Hyper / Moore's RPG Core (MPL-2.0)"]
    R1["tartarus: src/combat/ff/ ATB, stances, Sekiro deflect/posture, giant multi-part bosses, Surface Nets SDF"]
    R2["tekkajem: src/rpg/core.js grantOnce ledger, skill-grid DAG, src/tac/ pause HUD, src/story/ dialogue"]
    R3["suprasurfer: src/bonds/ + src/career/ + src/expedition/ WorldStreamer"]
    R_OUT["foreplay-core::rpg_combat + foreplay-core::progression + foreplay-render::sdf_mesher"]
    R1 --> R_OUT
    R2 --> R_OUT
    R3 --> R_OUT
  end
```

### 4.1 `suprasurfer` + `Water Pro` (Clean-Room) + `xtricky`/`tartarus` → **FluidFlux / Poseidon WGSL Water**
1. **Spectral Ocean Compute (WGSL):** Clean-room 3-cascade JONSWAP spectrum + combined `Dx/Dy/Dz` radix-2 shared-memory FFT compute shader (eliminating 3× dispatch overhead) feeding a camera-snapped clipmap mesh.
2. **Interactive Wake & Impulse Layer (WGSL):** Combine Tessendorf (2004) rank-2 separable iWave 2-pass 1D compute (for persistent boat/board wakes & foam decay) with `suprasurfer`'s analytical `WaterImpactField` (6-slot localized cavity + gravity-wave packet for exact CPU-GPU splash/buoyancy parity).
3. **Sculpted Playable Barrel Overlay:** Port `suprasurfer/src/perfect/PerfectWave.js` as a seamless displacement/mesh layer that blends into the spectral ocean using the **same** physical shading model.
4. **Unified Optical & Underwater Pass (WGSL):** Adopt `xtricky`/`tartarus`'s Solonenko & Mobley (2015) Jerlov `1C`/`3C` transport attenuation `μ = sqrt(3a(a + b(1-g)))` (`g = 0.924`) across both surface SSS and `tartarus`'s submerged-ray underwater post-process (half-submerged lens meniscus, midpoint inscatter, optional bioluminescent bed vs. sun shafts).

### 4.2 `xtricky` + `3jsurftricky` + `suprasurfer` → **Unified Skate / Surf / Snow Trick-Combo System**
1. **Suspension & Carve Kernel:** Unify `3jsurftricky`'s 5-ray spring-damper + velocity-lag drift-carve (`8 s⁻¹` straight / `4 s⁻¹` turning) with `xtricky`'s `mountain-core/field/` causal surface query (snow/ice/powder/asphalt/water) and `foreplay-threejs/src/parametric_polyamour.rs`'s existing `GrindSpline` infrastructure!
2. **Freestyle State Machine:** Port `xtricky/src/freestyle/controller.js` (rail/rock/blade grinds, FS/BS boardslides, wallrides, nose/tail manuals with sinusoidal instability + pitch damping, `CHAIN_GRACE` combo linker, repeat-trick decay, flow meter, bail recovery) and merge with `3jsurftricky`'s clean-landing forward kick + 2 s zero-drag reward and `suprasurfer/src/skate/tricks.js`.
3. **Animation Blending:** Port `xtricky/src/locomotion/inertialize.js` (cubic/quintic inertialization) so trick-to-carve-to-bail transitions remain 120 FPS silk-smooth without graph explosion.

### 4.3 `tartarus` + `tekkajem game` → **Hyper / Moore's RPG Core**
1. **Combat & Encounter Engine (`tartarus/src/combat/ff/`):** Pure deterministic Rust state machine implementing Operator/Punisher stance chains, ATB resource + Tactical slow-mo, Sekiro deflect/posture/riposte windows (`duel.js`), multi-part giant boss hitboxes & phase transitions (`giant.js`), fierce AI fury/pounce/breadcrumbs (`fierce.js`), and hitstop/knockback.
2. **Progression, Save Ledger & Tactical HUD (`tekkajem game/src/rpg/` + `src/tac/`):** Port `src/rpg/core.js`'s idempotent `grantOnce(id, ...)` transaction log, DAG skill-grid unlock validator, link-gated fusion roster, and `src/tac/merge-loop.js` normalized HUD snapshot contract.
3. **Procedural World Streaming (`tartarus/src/world/`):** Port `cave-sdf.js` + `surface-nets.js` into a WGSL compute + Rust async chunk streamer with strict per-frame install budgets (2.5 ms) and Rapier trimesh generation, usable for both hollow-earth caves and open-world dungeons.

---

## 5. Prioritized Implementation Checklist for Stage B

All runtime crates remain **`MPL-2.0`**; editor/compiler/harness crates remain **`GPL-3.0-only`**. Tags follow `AGENTS.md` RustPorts discipline (`[mechanical]` vs `[semantic]`).

### Phase B0 — Pipeline Readiness & Wave 0 Vertical Slice (Highest ROI)
- [ ] **B0.1 `[mechanical]` Upgrade `foreplay-threejs` (`GPL-3.0-only`):** Bump `THREEJS_TARGET_VERSION` from `^0.174.0` to `^0.186.0`; add `RendererBackend::WebGpuTsl` option in `ThreeJsExportOptions` (`crates/foreplay-threejs/src/compiler.rs`) supporting `three/webgpu`, `three/tsl`, and `MeshPhysicalNodeMaterial`.
- [ ] **B0.2 `[semantic]` Extend `QuickJsComponentRunner` Host Bindings (`MPL-2.0`):** Expose `foreplay-physics::rapier_backend` shim (covering `@dimforge/rapier3d-compat` rigidbody/collider/raycast calls) and `FeelSpec` uniform bridge in `crates/foreplay-script/src/ts_eval.rs`.
- [ ] **B0.3 `[mechanical]` Port `3jsurftricky` as First End-to-End Parity Proof (`MPL-2.0`):** Ingest via Step 1 (`QuickJsComponentRunner`), verify against `ridecheck` / `wavecheck` invariants, then graduate `WaveField.js` + `mech.js` to Rust + WGSL and verify `foreplay-export::wasm_webgpu` core `.wasm` ≤ 128 KB.

### Phase B1 — FluidFlux / Poseidon WGSL Water Subsystem (`foreplay-render` + `foreplay-physics`, `MPL-2.0`)
- [ ] **B1.1 `[semantic]` Clean-Room 3-Cascade JONSWAP + Combined Dx/Dy/Dz Radix-2 WGSL Compute FFT:** Implement in `crates/foreplay-render/src/water_fft.rs` (zero code copied from `Water Pro`; cite Hasselmann 1973 & Tessendorf 2001).
- [ ] **B1.2 `[semantic]` Clean-Room Rank-2 Separable iWave Wake + `WaterImpactField` WGSL:** Implement Tessendorf 2004 separable 2-pass wake compute + `suprasurfer` 6-slot analytical impact packet with shared Rust CPU evaluator for `foreplay-physics` buoyancy.
- [ ] **B1.3 `[mechanical]` Jerlov 1C/3C Optics & Submerged-Ray Underwater Pass (WGSL):** Port `xtricky/src/world/vendor/poseidon-water.js` + `tartarus/src/render/water.js` into `foreplay-render` post-process pipeline.
- [ ] **B1.4 `[semantic]` Sculpted `PerfectWave` Barrel Module:** Port `suprasurfer/src/perfect/PerfectWave.js` (139-segment continuous cross-section) as an optional playable wave mesh over the spectral ocean.

### Phase B2 — Unified Skate / Surf / Snow Trick-Combo & Causal Field (`foreplay-core` + `foreplay-physics`, `MPL-2.0`)
- [ ] **B2.1 `[semantic]` Freestyle Trick-Combo State Machine:** Port `xtricky/src/freestyle/controller.js` + `3jsurftricky/src/game/mech.js` + `suprasurfer/src/skate/tricks.js` into a unified Rust crate/module integrated with `foreplay-threejs/src/parametric_polyamour.rs` `GrindSpline`s.
- [ ] **B2.2 `[semantic]` Causal Surface Field & Inertialized Animation:** Port `xtricky/mountain-core/field/world-field.js` and `src/locomotion/inertialize.js` to Rust ECS + WGSL surface-decal/rut projection.

### Phase B3 — Hyper / Moore's RPG Core & Procedural SDF World (`foreplay-core` + `foreplay-render`, `MPL-2.0`)
- [ ] **B3.1 `[mechanical]` Headless RPG Progression & Save Ledger:** Port `tekkajem game/src/rpg/core.js` (`grantOnce`, skill-grid DAG, link-gated roster, presets) with 100% deterministic Rust unit + `proptest` coverage in `foreplay-verifier`.
- [ ] **B3.2 `[semantic]` FF7R + Sekiro Hybrid Combat Engine:** Port `tartarus/src/combat/ff/{combat-core,duel,giant,fierce,knockback,swing-feel}.js` to Rust ECS with headless combat parity tests.
- [ ] **B3.3 `[semantic]` Async Surface Nets SDF Chunk Mesher:** Port `tartarus/src/world/{sdf/cave-sdf,mesher/surface-nets,chunks}.js` to Rust worker pool / WGSL compute with 2.5 ms frame budget and `foreplay-physics::trimesh_convex` colliders.

### Phase B4 — Asset Streaming & Multi-GB Flagship Packaging (`foreplay-export` + `foreplay-render`)
- [ ] **B4.1 `[mechanical]` External `.fpck` Asset Pipeline:** Build CLI/harness pipeline (`foreplay-export` + `foreplay-render::meshlet`) to convert the flagships' 789 combined `.glb`s (~4.1 GB) and 3,154 `.bvh`s (867 MB) into streamed meshlet + KTX2 + quantized skeletal clip chunks without duplicating source repos.
- [ ] **B4.2 `[mechanical]` Visual & Perf Parity Gates:** Port `tekkajem game/tools/perf-budget/` and `tartarus/scripts/perf-bench.mjs` into `foreplay-verifier` automated 120 FPS + perceptual diff benchmarks.
