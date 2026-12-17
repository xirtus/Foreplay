# Rust Ports & Decompilations — Feature Audit & Clean-Room Architecture Blueprint

**Date:** 2026-12-14  
**Scope:** Shallow-clone technical audit of 7 Rust port / decompilation repositories plus read-only inspection of local debranded Skate assets, synthesized into clean-room `MPL-2.0` runtime designs and `GPL-3.0-only` `foreplay-porthost` / `foreplay-editor` upgrades for **Foreplay**.

---

## 1. Executive Summary & Licensing Boundary Matrix

Foreplay enforces a strict dual-licensing boundary (`AGENTS.md`):
- **Runtime crates (`MPL-2.0`):** `foreplay-ir`, `foreplay-core`, `foreplay-polyamour`, `foreplay-platform`, `foreplay-render`, `foreplay-physics`, `foreplay-audio`, `foreplay-net`, `foreplay-script`, `foreplay-gdscript`. **No GPL/LGPL code may be copied or linked here.** All mechanics derived from copyleft or unlicensed repositories must be implemented **clean-room** from behavioral specifications.
- **Tooling / Editor / PortHost crates (`GPL-3.0-only`):** `foreplay-editor`, `foreplay-threejs`, `foreplay-harness`, `foreplay-atlas`, `foreplay-porthost`, `foreplay-export`, `foreplay-verifier`.

| Repository | Actual Subject | Upstream License | Foreplay Reuse Policy | Primary Target Crates |
| :--- | :--- | :--- | :--- | :--- |
| `skate6743/skate2-rust-port` | Native Rust reconstruction of *Skate 2* (Xbox 360) + Skate 3 physics link | `GPL-3.0-only` | **Clean-room spec only** for runtime; architectural reference for oracle/netcode | `foreplay-physics`, `foreplay-net`, `foreplay-porthost`, `templates/skate-sandbox/` |
| `chasmlol/skate3clone` | Bevy 0.18 Rust reconstruction of *Skate 3* with parity oracle | Unlicensed (All Rights Reserved) | **Clean-room spec only** (behavioral & harness patterns, zero code copy) | `foreplay-physics`, `foreplay-porthost`, `templates/skate-sandbox/` |
| `horizon-rust/horizon` | Rust Minecraft-compatible client/server, spatial world, WASM mods, MCP | `LGPL-3.0-or-later` (pre-relicense `MIT`) | Clean-room architecture for runtime; pattern reference for tooling/MCP | `foreplay-net`, `foreplay-core`, `foreplay-script`, `foreplay-harness` |
| `pedryvo/rrt2-decomp` | Clean-room Rust port of *Railroad Tycoon II* + PE oracle | `GPL-3.0-or-later` | Clean-room deterministic sim & routing patterns; oracle methodology | `foreplay-core`, `foreplay-ir`, `foreplay-porthost`, `foreplay-verifier` |
| `retro-gaming-tools/z-rust` | Static x86 PE/LE-to-Rust recompiler + SDL3 host for Bitmap Brothers' ***Z* (1996 RTS)** *(not Zelda)* | `MIT` (`recompiler/`, `runtime/`, `mods/`); guest code excluded | Direct MIT architectural reference for `foreplay-porthost` static-recomp host | `foreplay-porthost`, `foreplay-platform` |
| `sunsided/room` | Complete Rust port of `doomgeneric` (DOOM) on `winit` + `wgpu` | `GPL-2.0` | Clean-room BSP/portal/arena patterns; strangler-fig porting harness | `foreplay-render`, `foreplay-porthost` |
| `SubmitGame/awesome-decomp-games` | Auto-refreshed catalog of 3,470 decomp/recomp/port projects (3,352 games) | Metadata/Code (`LICENSE` + `LICENSE-CODE`) | Roadmap intelligence & decomp target prioritization | `foreplay-porthost`, `docs/ports/` |

---

## 2. Local Debranded Skate Assets Inventory (Read-Only Audit)

All local assets were inspected read-only without copying or unpacking.

### 2.1 Rigged Skater Character (`.glb`)
- **Path:** `/Users/xmacbookm5/Projects/Meshy_AI_Andreas_Xirtus_Rigged_20261111_animated_mixamo_All_animation.glb`
- **Format & Size:** glTF 2.0 binary (`Khronos glTF Blender I/O v4.5.51`), `31,477,412` bytes (`30.02 MB`).
- **Scene Graph:** 1 scene, 26 nodes, 1 skinned mesh (`char1`), 1 skin (`Skin[0]`) with **24 Mixamo joints**:
  `mixamorig:Hips`, `Spine`, `Spine1`, `Spine2`, `Neck`, `Head`, `HeadTop_End`, `Left/RightShoulder`, `Left/RightArm`, `Left/RightForeArm`, `Left/RightHand`, `Left/RightUpLeg`, `Left/RightLeg`, `Left/RightFoot`, `Left/RightToeBase` (plus `headfront`).
- **Embedded Animations (2):** `Running`, `Walking`.
- **Integration Note:** The 24-joint Mixamo rig maps 1:1 onto the 24-bone human skeleton structure used by Skate's physics/ragdoll body, requiring only 9 procedural/board-attached auxiliary transforms (`SKATEBOARD_ROOT`, `TRUCK_FRONT`, `TRUCK_BACK`, 4 wheels, and 2 reparented foot/toe IK targets) plus procedural/retargeted skate clips (`push`, `ollie`, `flip`, `grab`, `grind`, `manual`).

### 2.2 Urban Environment (`apexcity`)
- **Path:** `/Users/xmacbookm5/Projects/j3games/apexcity`
- **Licensing (`licenses/city-assets.txt`):** Clean, zero extracted proprietary game assets. Combines CC0 Poly Haven modular apartment/factory kits, CC-BY/CC-BY-SA Stunt Rally buildings/vehicles/facades, and original street furniture/bridges/tunnels/road markings.
- **Reusable Skate Sandbox Geometry & Materials:**
  - **City & Architecture:** `city/architecture.glb`, `city/masonry-kit.glb`, `mobile/city/architecture.glb` (LOD).
  - **Skateable Street Props (with `-low` LODs):** `city/props/bench.glb` (grindable ledge/bench), `hydrant.glb`, `lamp.glb`, `cafe.glb`, `shrub.glb`.
  - **PBR Surface Sets (WebP ARM/Color/Normal):** `city/road/{cracked,smooth}-*.webp`, `city/sidewalk/{brick,slab}-*.webp`, `city/facade/{brick,concrete}-*.webp`, `city/race/concrete-*.webp` — directly mappable to Foreplay surface friction/sound profiles (smooth asphalt, cracked concrete, brick plaza, metal bench rail).
  - **Environment & Audio:** `environment/cumulus-sky*.webp`, `mobile-sky-pmrem.png`, `tree-volume.glb`, `audio/collision-impact.wav`, `collision-scrape.wav`, `recorded-road.wav`, `recorded-skid.wav`.

### 2.3 Reference Three.js Skate Prototype (`skate-threejs-main.zip`)
- **Path:** `/Users/xmacbookm5/Projects/j3games/skate-threejs-main.zip` (`2,922,578` bytes, 556 entries; 217 app entries).
- **Notable Reference Assets & Modules (for `foreplay-threejs` dual-engine comparison):**
  - Animation/motion clips: `public/assets/olie_animation.glb`, `push.glb`, `animation-library.glb`, `public/motion-sets/skate.json`, `meshy-character.json`.
  - Gameplay modules: `src/skate/{tricks.ts, grind.ts, rail-steel.ts, input.ts, mirror.ts, ragdoll.ts, skater-anim.ts, skater-rig.ts, skate-model.ts, fall/board-fall.ts, fall/get-up.ts}` and `src/camera/skate-camera.ts`.
  - Automated visual/physics test gauntlet: `tools/GAUNTLET.md`, `collide-sweep.mjs`, `grind-auto.mjs`, `ragdoll-drop.mjs`, `stance-check.mjs`, `switch-check.mjs`, `turn-check.mjs`, `lean-check.mjs`.

---

## 3. Debranded Skate Sandbox Blueprint (`MPL-2.0` Clean-Room)

Synthesizing behavioral specifications from `skate2-rust-port` and `skate3clone` into Foreplay's **`MPL-2.0`** runtime (`foreplay-physics`, `foreplay-core`, `foreplay-net`) and **`templates/skate-sandbox/`**.

### 3.1 Architecture Split

```
templates/skate-sandbox/
├── scene.fpir                # foreplay-ir scene referencing apexcity props + Meshy skater
├── physics_tuning.ron        # Data-driven truck, wheel, deck, surface, and Flick-It curves
└── scripts/                  # Optional foreplay-script / GDScript session & scoring hooks

crates/foreplay-physics/src/skate/   (MPL-2.0, zero Bevy/render coupling in core math)
├── mod.rs                    # Public SkateWorld, SkateBody, SkateInput, SkateEvent API
├── flickit.rs                # Pure-Rust Flick-It gesture recognizer (rustc --test standalone)
├── board_assembly.rs         # 7-part rigid-body skateboard (deck + 2 trucks + 4 wheels, 6 joints)
├── surface.rs                # Surface friction, rolling resistance, landing quality, powerslide
├── grind.rs                  # Spline/edge rail queries, lock-in cone, balance & pop-out
├── manual.rs                 # Pitch balance spring-damper, nose/tail manual state graph
├── transition.rs             # Quarterpipe/bowl pumping, lip launch, coping alignment
├── stance.rs                 # Regular/Goofy/Switch/Fakie mirroring & mongo push detection
└── ragdoll.rs                # 24-bone animated vs. ragdoll inverse mass/inertia cache switch
```

### 3.2 Core Physics & Rigid-Body Specification

1. **Deterministic Clock & Solver Budget:**
   - **Input poll rate:** `60 Hz` (`1/60 s`, `0x3c888889` f32) with optional `FrameTimed` mode and configurable `0–30 ms` input delay for playtest parity.
   - **Fixed physics step:** `120 Hz` (`2` fixed physics ticks per `60 Hz` canonical pad poll, matching `skate3clone`'s `FIXED_TICKS_PER_RETAIL_POLL = 2`).
   - **World parameters:** Gravity `[0.0, -9.8, 0.0]`, default velocity/constraint solver iterations `50` (clamped `25..=200`), sleep cooldown `2` ticks, freezing energy threshold `1e-5`.
2. **Multi-Body Skateboard Assembly (`board_assembly.rs`):**
   - **Parts (7):** 1 triangle-mesh/convex deck, 2 truck capsules (front/back), 4 wheel spheres/cylinders connected by **6 articulated constraints** (2 kingpin/bushing steering hinges + 4 wheel axles).
   - **Truck/Wheel Tuning:** Parameterized via `physics_tuning.ron` (truck radius/width multipliers, wheel radius/half-width, static/dynamic friction, zero restitution on trucks/wheels for non-bouncy landings, world mass multiplier).
   - **Deck Impulse & Flip Torque:** Pop impulse applied at tail/nose contact point; flip/shuvit angular impulses derived from Flick-It vector and stance mirror state.
3. **Flick-It Gesture Recognizer (`flickit.rs` — Bevy-free, independently testable):**
   - **Ring Buffer:** `201`-sample right-stick history (`Stick2 { x, y }`).
   - **Radial Normalization:** Zero epsilon `0.001`, radial deadzone `0.25`, radial gain `1.4285715`, component filter threshold `0.1`, anticipation magnitude gate `0.9`, user-tunable per-stick multiplier (`0.40..=1.20`), deadzone, anti-deadzone, and trigger threshold (`0%..=90%`, default `20%`).
   - **Pattern Matcher:** Ordered `PatternNode` sequence with coordinate tolerances, `max_gap = 10` samples, deterministic candidate scoring/arbitration with stable tie-breaking, and `MirrorState` transformation for Regular/Goofy/Switch/Fakie.
   - **Clean Separation:** Pattern matching emits `GestureCandidates` / `TrickIntent` events rather than directly mutating rigid-body velocities, allowing `foreplay-verifier` to fuzz input streams independently.
4. **Grinds, Manuals, Transitions & Ragdoll Bails:**
   - **Grind Detection (`grind.rs`):** Spatial KD-tree / BVH line-segment queries over tagged `apexcity` rail/ledge splines (`bench.glb` edges, sidewalk curbs, masonry ledges). Evaluates board velocity alignment, truck/deck contact geometry (50-50, 5-0, Nosegrind, Boardslide, Lipslide, Crooked, Smith/Feeble), and locks onto parametric spline `t` with friction and balance torque.
   - **Manuals (`manual.rs`):** Partial right-stick deflection below anticipation gate (`< 0.9`) enters Nose/Tail manual balance state with pitch PID damping.
   - **Skeleton & Ragdoll (`ragdoll.rs`):** Precomputes four 24-bone caches (`animated_inv_mass`, `ragdoll_inv_mass`, `animated_inv_inertia`, `ragdoll_inv_inertia`) matching our 24-joint Meshy `.glb`. On wipeout threshold (excessive impact impulse, bad landing pitch/roll, or obstacle torso collision), switches atomically to ragdoll caches and detaches board constraint; recovers via get-up blend back to animated caches.
5. **Skater Rig & `apexcity` Wiring (`templates/skate-sandbox/`):**
   - Load `Meshy_AI_Andreas_Xirtus_Rigged_20261111_animated_mixamo_All_animation.glb` via Foreplay's glTF loader.
   - Bind the 24 `mixamorig:*` joints + 9 board/IK nodes (`SKATEBOARD_ROOT`, `TRUCK_FRONT`, `TRUCK_BACK`, 4 wheels, `LEFT/RIGHTTOEBASE_REPARENTED`) to produce a unified **33-bone pose buffer**.
   - Use two-bone foot IK (`LeftUpLeg -> LeftLeg -> LeftFoot` and right mirror) to pin feet to board grip-tape sockets during riding/manuals/grinds and release cleanly during flip tricks and off-board walking/running (reusing the embedded `Walking`/`Running` clips for off-board locomotion).
   - Stream `apexcity` city blocks (`architecture.glb`, `masonry-kit.glb`, `bench.glb`, `hydrant.glb`, `lamp.glb`) with surface-material tags (`AsphaltSmooth`, `AsphaltCracked`, `ConcreteSlab`, `Brick`, `MetalRail`).
6. **Multiplayer Netcode (`foreplay-net`):**
   - Adopt `skate2-rust-port`'s key netcode upgrade over lockstep input-only lobbies: **local authoritative skater simulation + compact replay-frame streaming** (quantized root transform + board transform + compressed pose/trick state deltas). Eliminates cross-machine physics desyncs and allows smooth interpolation/ghost playback across packet loss.

### 3.3 1,000-Frame `foreplay-porthost` Differential Oracle Plan

To guarantee behavioral stability and enable exact regression/parity testing against reference traces (whether a recorded golden trace, `skate-threejs` gauntlet scenario, or user-owned oracle):

1. **Permit-Based Deterministic Stepping (`foreplay-porthost`):**
   - Implement `OracleClock` with explicit `fixed_permits: u64`, `fixed_ticks_completed: u64`, and `input_frames_completed: u64`.
   - Each 1,000-frame scenario executes **1,000 canonical 60 Hz input frames = 2,000 deterministic 120 Hz physics ticks** in headless mode (`foreplay-harness --headless --oracle-run <scenario.json>`).
2. **Canonical Input Trace (`CanonicalPadState`):**
   - Fixed-width binary/JSONL stream: `frame_idx`, `left_stick (i16, i16)`, `right_stick (i16, i16)`, `lt/rt (u8, u8)`, `buttons (u16)`.
3. **Per-Frame Parity Snapshot & First-Divergence Reporting:**
   - Capture per frame: board COM position/rotation/linear+angular velocity, skater pelvis COM, active `TrickState`/`GrindState`/`Stance`, contact count + normal impulse sum, and **33-bone world transforms**.
   - Compute deterministic `SHA-256` state digest per frame plus floating-point tolerance bands (`pos <= 1e-4 m`, `rot <= 1e-3 rad`, `vel <= 1e-3 m/s`, `state_enum == exact`).
   - On mismatch, halt or log the **exact first divergent frame** with field-level diff and export a replay clip for inspection in `foreplay-editor`'s **Port Diff** workspace.
4. **10-Scenario 1,000-Frame CI Gauntlet (`foreplay-verifier`):**
   - `01_flat_push_carve`, `02_mongo_switch_fakie`, `03_ollie_kickflip_360flip`, `04_powerslide_footbrake`, `05_manual_nosemanual_combo`, `06_bench_5050_boardslide`, `07_curb_pop_in_out`, `08_quarterpipe_pump_air`, `09_high_speed_bail_ragdoll`, `10_offboard_mount_dismount`.
5. **Evidence Hygiene:** Tag every physics constant and state rule in `docs/ports/` with confidence levels (`exact`, `high`, `medium`, `hypothesis`) following `skate2-rust-port` and `rrt2-decomp` (`[V]`/`[S]`/`[D]`/`[?]`).

---

## 4. Engine Upgrades from the 5 Other Repositories

### 4.1 `horizon-rust/horizon` — Networking, Spatial Sharding, Sandboxed WASM & Shared MCP
- **Networking & Interest Management (`foreplay-net`):**
  - Framed binary packet codec with packet registry, payload negotiation, and RSA/AES transport encryption (`horizon-protocol` pattern).
  - Delta entity/attachment synchronization (`entity_data`, `attachment_sync`) and chunk/region view-distance interest filtering (`viewed_levels`).
  - **NAT-Traversal Invite Relay (`horizon-relay` pattern):** Invite-code encrypted tunnels through a lightweight relay so Foreplay games can host "Play with Friends" sessions with zero port-forwarding.
  - Server-authoritative movement/state invariant checks (`horizon-anticheat` / `horizon-antidupe` pattern) to reject impossible teleports or item duplication.
- **Spatial Sharding & Deterministic Threading (`foreplay-core`, `foreplay-platform`):**
  - Region/chunk spatial partitioning (`region` -> `chunk` -> `heightmap` + `poi_snapshot`) with atomic `fs_sync` persistence for streaming large worlds (`apexcity` and open-world templates).
  - Core-aware worker pool sizing (`horizon-threads/sizing.rs`), bounded job queues (`capped.rs`), and built-in allocation/heap/CPU sampling probes (`alloc_count`, `heap_census`, `sampler`).
- **Sandboxed WASM Mod Runtime (`foreplay-script`):**
  - Adopt `horizon-mod-wasm`'s **compile-budget enforcement** (`compile_budget.rs`), persistent compiled module cache (`module_cache.rs`), and explicit capability registration (`registration_capabilities.rs`) so third-party game mods run safely across desktop and SexOS.
- **Shared MCP Control Plane & Layer CI (`foreplay-harness`, Workspace CI):**
  - Single shared MCP crate (`horizon-mcp` pattern) powering CLI, dedicated server, and editor.
  - Automated CI dependency-layer guard (`docs/layers.md`) to enforce Foreplay's `MPL-2.0` vs. `GPL-3.0-only` crate boundaries on every PR.

### 4.2 `pedryvo/rrt2-decomp` — Deterministic Simulation, Command Queue & Graph Routing
- **Pure Simulation Isolation (`foreplay-core`, `foreplay-ir`):**
  - Strict separation of `rt2-sim` (zero GPU/UI/audio deps) from rendering and UI. Enables headless 1000x-realtime simulation, instant replay scrubbing, and deterministic lockstep multiplayer.
  - Explicit deterministic RNG (`rng.rs`) and floating-point control (`fp.rs`) so cross-platform runs (macOS ARM64, Linux x86_64, Windows, SexOS) stay bit-identical.
- **Lockstep Timestamped Command Queue (`foreplay-ir`, `foreplay-net`):**
  - Mirrors Foreplay's `EditorCommand` discipline: every state mutation is a compact serialized packet `(id: u8, len: u16, sim_tick: u32, payload)` queued and drained deterministically *before* `sim_advance()`. Local commands execute on the current tick; networked commands execute at `packet.tick <= world.tick`.
- **Generational / Bitmap Object Pools (`foreplay-core`):**
  - Cache-friendly fixed-stride arenas with free-bitmaps (`pool.rs`) for O(1) live-ID validation on incoming network/replay commands.
- **Graph & Track Routing (`foreplay-core` / AI & Navigation):**
  - Discrete graph/track topology (`track.rs`, `tilemark.rs`, `trains.rs`) with deterministic tie-breaking pathfinding — reusable for city traffic/pedestrian spline graphs (`apexcity` roads/sidewalks), rail/grind networks, and strategy/tycoon templates.
- **Fidelity Scenario Runner (`foreplay-porthost`, `foreplay-verifier`):**
  - Declarative `fidelity-scenarios.toml` + automated headless oracle comparison (`rt2-oracle`) with strict `[V]` (verified vs oracle), `[S]` (static), `[D]` (data), `[?]` (hypothesis) annotations.

### 4.3 `retro-gaming-tools/z-rust` — Static Recompiler Host Runtime & Declarative Port Manifests
> **Important Factual Correction:** `retro-gaming-tools/z-rust` is **not** a *Zelda* port. It is an **MIT-licensed static x86 PE/LE-to-Rust recompiler (`recompiler/`) and SDL3 host runtime (`runtime/`)** for Bitmap Brothers' ***Z* (1996 RTS)** (`WINZ.EXE` Win95 & `ZED.EXE` DOS).

- **Reusable Upgrades for `foreplay-porthost` (MIT-Compatible Architecture):**
  - **Declarative Port Manifest (`recomp.json` pattern):** Declares required user-owned binaries with mandatory **SHA-256 verification** (`recompFiles`), virtual CD/filesystem mount rules, virtual registry keys, version-to-launcher labels, and themed launcher metadata. Directly upgrades `foreplay-porthost` so users supply legally owned game files with zero copyrighted assets in Foreplay.
  - **Modular Host HAL (`runtime/src/host/`):** Clean trait/module separation for legacy API shims (`ddraw`, `dinput`, `glide`/`gl`, `audio`, `midi` via SoundFont `.sf2`, `timers`, `disc` ISO/CUE/BIN mounting, `gamepad`-as-mouse) + deterministic execution trace logger (`runlog.rs`).
  - **Clean Legal Split:** Recompiler/runtime/host/mods stay permissive (`MIT`/`MPL-2.0`), while lifted guest binaries remain isolated and user-supplied.
- **Addendum — Clean-Room Z-Targeting / Lock-On Camera & Action State Machine (`foreplay-core` / `foreplay-physics`):**
  - Because `z-rust` does not contain Zelda Z-targeting, Foreplay should implement a clean-room `MPL-2.0` **Lock-On Action Camera & Combat FSM** inspired by *Ocarina of Time* / *Majora's Mask* (see `Zelda64Recomp` and `Shipwright` in §4.5):
    - **Target Acquisition:** Frustum + distance + line-of-sight cone scoring with sticky hysteresis and left/right target cycling.
    - **Dual-Anchor Framing Camera:** Orbits behind player while framing both player and target within safe screen margins, smoothly interpolating focal point, lateral offset, and spring-damped wall-collision pullback.
    - **Relative Action FSM:** Switches locomotion from camera-relative free-run to target-relative strafe/backflip/side-hop/jump-attack states with input buffering and cancel windows.

### 4.4 `sunsided/room` — Compact BSP/Portal Rendering & Strangler-Fig Porting Harness
- **Compact 2.5D/3D BSP, Portal/Sector Culling & Arena Memory (`foreplay-render`, `foreplay-core`):**
  - `r_bsp` / `r_segs` / `r_plane` / `r_draw`: Deterministic front-to-back BSP traversal with 1D/2D portal/solidseg occlusion clipping — valuable as an ultra-fast indoor visibility culler and retro/software-rasterizer fallback mode (rendering to a `wgpu` texture + fullscreen swapchain blit, ideal for low-power targets and SexOS early bring-up).
  - `z_zone`: Tagged zone memory allocator (`STATIC`, `LEVEL`, `CACHE`, `PURGELEVEL`) for deterministic level-lifetime bulk frees with zero fragmentation.
- **Strangler-Fig Incremental Porting Methodology (`foreplay-porthost`):**
  - `room` proved a clean 0-to-100% C-to-Rust migration pattern directly applicable to `foreplay-porthost` when porting legacy C/C++ engines (e.g., Godot C++ modules or classic game engines):
    1. Compile upstream C/C++ in a `-sys` crate (`build.rs` `lib_sources`).
    2. Reimplement one module at a time in Rust with `#[no_mangle] extern "C"` symbols.
    3. Run `c_tests/` comparing the C function and Rust replacement **side-by-side on identical inputs** for bit-for-bit parity.
    4. Remove the `.c` file from `build.rs` once parity passes, iterating until `lib_sources` is empty.

### 4.5 `SubmitGame/awesome-decomp-games` — High-Value Decomp & Recomp Targets

From the catalog's `data/games.json` snapshot (`2026-12-13`: **3,470 projects**, **3,352 unique games**, **1,351 static recomps**, **814 decomps**, **399 engine remakes**, **353 source ports**, **53 browser ports**, **42 verified browser-playable**):

| Tier | Project / Tool | Type / Platform | Stars | Why It Matters to Foreplay |
| :--- | :--- | :--- | ---: | :--- |
| **1. Rust Ports** | `SK8-ENGINE/skate-3-rust-engine` | Engine remake (Xbox 360) | 815 | Direct Rust ecosystem companion to our Skate Sandbox physics/data research (`vendor/skate3-engine` is also referenced by `skate2-rust-port`). **GPL-3.0-only** (README/LICENSE checked 2026-12-15). The devs confirmed through the user (2026-12-15) that we may use/study it; no EA/Skate trademarks, assets or copyrighted game content. The engineering goal is an independent, better/leaner MPL-2.0 skate system using it as a behavioural lesson, not vendoring it. |
| **1. Rust Ports** | `Grissyelda/dx-rust` (*Deus Ex*) | Engine remake (PC) | 104 | Immersive-sim ECS, dialogue/inventory/stealth AI, UnrealScript-to-Rust architecture. |
| **1. Rust Ports** | `nickmass/libsm64-rust` (*SM64*) | Source port (N64) | 45 | Gold-standard 3D platformer analog movement, surface-normal wall/floor/ceiling collision, and camera feel. |
| **1. Rust Ports** | `retro-gaming-tools/hmf2-rust` (*Heavy Metal: F.A.K.K. 2*) | Source port (PC) | 15 | Same `retro-gaming-tools` static-recomp/host architecture as `z-rust` applied to a 3D id Tech 3 action game. |
| **2. Static Recomp Toolchains** | `ran-j/PS2Recomp`, `BlackLabelHQ/RecompOne`, `sp00nznet/xboxrecomp`, `fearkov/3dsrecomp` | Tooling (PS2/Xbox/3DS) | 119–3,979 | Reference binary-to-native lifting pipelines for `foreplay-porthost` multi-console support. |
| **3. 3D Action / Camera / Physics** | `Zelda64Recomp/Zelda64Recomp` & `HarbourMasters/Shipwright` (*OoT/MM*) | Static recomp / Port (N64) | 7,820+ | Definitive behavioral reference for Z-targeting, lock-on camera framing, and 3D action-adventure state machines. |
| **3. Open-World / Sim Benchmarks** | `OpenMW/openmw`, `OpenRCT2/OpenRCT2`, `OpenTTD/OpenTTD`, `OpenRA/OpenRA`, `diasurgical/DevilutionX` | Engine remakes (PC) | 6,834–17,969 | Proven clean-room asset-loading, scripting/modding, deterministic lockstep, and cross-platform UI patterns. |
| **4. Browser / WebGPU Targets** | `ssx3.online`, `skate.aaddpp.lol`, `shar-wasm`, `z2rs.com`, `generals.wasm.ltd` | WASM / WebGL / WebGPU | — | Validates Foreplay's WebGPU + `foreplay-threejs` export pipeline for instant browser-playable builds. |

---

## 5. Recommended Next Execution Waves

1. **Wave 1 (`foreplay-physics`, `MPL-2.0`):** Implement Bevy-free `skate::flickit` + `skate::board_assembly` + `skate::stance` with standalone unit tests and `proptest` invariants in `foreplay-verifier`.
2. **Wave 2 (`templates/skate-sandbox/`):** Wire `Meshy_AI_Andreas_Xirtus_Rigged_20261111_animated_mixamo_All_animation.glb` (24 joints + 9 board/IK nodes) and `apexcity` street props (`bench.glb`, `architecture.glb`) into a playable `foreplay-ir` sandbox scene with foot IK and surface friction tags.
3. **Wave 3 (`foreplay-porthost`, `GPL-3.0-only`):** Build the `OracleClock` 1,000-frame headless differential runner, `recomp.json`-style SHA-256 asset manifest validator, and Port Diff divergence viewer.
4. **Wave 4 (`foreplay-net` & `foreplay-core`, `MPL-2.0`):** Add replay-frame skater streaming, `horizon`-style invite-code NAT relay + region/chunk spatial sharding, and `rrt2`-style timestamped command queue + deterministic RNG.
