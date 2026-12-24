# MyProject Ocean & Marine Ecosystem Packs — Stage A + Stage C Audit & Foreplay Mapping

> **Target UE Directories (Read-Only):**
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Content/OceanAnimalsMegaPack`
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Content/OceanMonsterFish`
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Content/OceanMonsterFish_02`
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Content/OceanMonsterFish_03`
>
> **Scraped Manifest:** [deep_uasset_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/myproject-ocean-and-plugins/deep_uasset_scrape.json) (`434` Ocean assets deep-scraped; `0` parse errors)  
> **Port Targets:** `crates/foreplay-ai` (`flock.rs`), `crates/foreplay-physics` (existing `character_controller.rs` + Wave 5 `parkour_climb::SwimController` target), `crates/foreplay-render` (`water.rs`), `crates/foreplay-threejs` (`compiler.rs`)  
> **Audit Policy:** Zero `.uasset` / `.umap` binary blobs copied into Foreplay; 100% clean-room Rust / Bevy `0.20` + `wgpu 30` WGSL architecture; runtime crates strictly **`MPL-2.0`** (`AGENTS.md`).

---

## 1. Executive Summary & Disk Footprint Matrix

Across the four Ocean content packs inside `MyProject/Content/` (UE `5.8`), Unreal stores **`1,290` files** (`1,274` `.uasset`, `16` `.umap`) totaling **`3,556.8 MB` (`3,729,480,547` bytes)**, spanning **28 marine animal species/variants** plus 1 amphibious sea-turtle mount/rider demo (`MountRider`).

| Metric | `OceanAnimalsMegaPack` | `OceanMonsterFish` | `OceanMonsterFish_02` | `OceanMonsterFish_03` | **Total** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Files (`.uasset` / `.umap`)** | `460` / `3` (`463`) | `232` / `5` (`237`) | `224` / `5` (`229`) | `358` / `3` (`361`) | **`1,274` / `16` (`1,290`)** |
| **Disk Size** | `1,173.0 MB` | `824.2 MB` | `666.3 MB` | `893.3 MB` | **`3,556.8 MB`** |
| **Distinct Marine Species** | `15` | `5` | `5` | `4` (+`MountRider` pair) | **`29` (`28` + Rider)** |
| **AnimBPs / BlendSpaces** | `15` / `14` | `0` / `0` | `0` / `0` | `7` / `8` | **`22` / `22`** |
| **Actor / Controller BPs** | `18` (+`3` Demo) | `0` | `0` | `2` (+`6` `MountRider`) | **`29`** |
| **Autonomous Boid / AI** | **None** (spline rails) | **None** (raw anims) | **None** (raw anims) | **None** (player-driven) | **0% AI parity** |

### Key Findings
1. **Zero Autonomous Schooling or Predator AI Upstream:** `OceanAnimalsMegaPack` relies entirely on deterministic `USplineComponent` rails (`BP_*_Spline`) with look-at target spheres and speed timers; `OceanMonsterFish` and `OceanMonsterFish_02` ship raw skeletal meshes and animation clips with **no Blueprints or AnimBPs**; `OceanMonsterFish_03` adds a player-controlled `Character` switcher (`BP_OceanMonsterFish`) rather than autonomous ecosystem AI.
2. **High-Value Locomotion & Shader Schemas:** Despite lacking AI, the packs encode rich marine locomotion states (`SwimSlow`/`SwimFast`, `TurnLeft`/`Right`/`Up`/`Down`, `Glide`, `Emersion`/`Immersion`, `Puff`, `Beached`, `Attack_1..6`, `WithMoving` root-motion vs. `WithoutMoving` in-place), physical-material seabed camouflage (`BP_CuttlefishSplineSystem`), baked Vertex Animation Texture (VAT) LODs (`SM_Cuttlefish_VertexAnim`, `SM_Dolphin_VA`), `MSM_Subsurface` thickness maps, dry/wet roughness switching, and bioluminescent emissive masks.
3. **99%+ Size Is Binary Media:** Under Foreplay's Dual-Tier Asset Strategy, all `3.56 GB` of `.uasset`/`.umap` files stay out of Git. Tier 0 captures flock/swim/shader tuning in JSON (`templates/ocean-marine-ecosystem/marine_flock_tuning.json`), while Tier 1 production builds transcode PBR/normal/SSS/VAT textures into `.fntc` (`foreplay-render::ntc`) and `.fpck` archives (`foreplay-export`).

---

## 2. Complete Species, Skeleton, Animation & Blueprint Inventory

### 2.1 `OceanAnimalsMegaPack` (`15` Species + Demo/Environment)

Every species (except `Cuttlefish`) pairs a `SKM_*` skeletal mesh, `PA_*` physics asset, `AnimBP_*` (`AnimNode_BlendSpacePlayer` + `AnimNode_LayeredBoneBlend` on `b_Jaw` for mouth/jaw), and an open/closed-loop `BP_*` spline Actor (`BP_BelugaWhaleSpline`, `BP_BlueWhale_Spline`, etc.):

| Species | Mesh(es) | AnimBP & BlendSpace(s) | Key Animation Clips | Blueprint & Audio/Specials |
| :--- | :--- | :--- | :--- | :--- |
| **Beluga Whale** | `SKM_BelugaWhale`, `SM_BelugaWhale` | `AnimBP_BelugaWhale`, `BelugaWhale_Blendspace` | `Idle`, `SwimSlow`, `SwimFast`, `PoseL`, `PoseR`, `PoseJaw` | `BP_BelugaWhaleSpline`, 4 call WAVs (`S_Beluga_*`) |
| **Blue Whale** | `SKM_BlueWhale` | `AnimBP_BlueWhale` (+`_Reference`), `Anim_BS1D_BlueWhale` | `Idle`, `Swim`, `Swim_Fast`, `Pose_L`, `Pose_R`, `MouthOpen` | `BP_BlueWhale_Spline`, `M_BlueWhale_Bristles` baleen |
| **Cuttlefish** | `SKM_Cuttlefish`, `SM_Cuttlefish_VertexAnim` | *(No AnimBP)* | `Anim_Cuttlefish_Swim` (skeletal) + VAT LOD0..2 | `BP_CuttlefishSplineSystem` & `BP_Cuttlefish_VA_SplineSystem` (camo line-trace) |
| **Dolphin** | `SKM_Dolphin`, `SM_Dolphin_VA` | `AnimBP_Dolphin`, `Blendspace_Dolphin` | `Idle`, `Swim`, `Left`, `Right`, `Jaw` | `BP_Dolphin`, 3 skins (`A/B/C` + `_Wet`), VAT `MI_Dolphin_VA_LOD0..2` |
| **Giant Squid** | `SKM_GiantSquid`, `SM_GiantSquid` | `AnimBP_GiantSquid`, `GiantSquid_BlendSpace` | `ArmsMoving`, `Fins`, `Up`, `Down`, `L`, `R` | `BP_GiantSquid`, deep-sea emissive/SSS shader |
| **Great White Shark** | `SKM_GreatWhiteShark` | `GreatWhiteShark_AnimBP`, `GreatWhiteShark_BlendSpace` | `Idle`, `SwimSlow`, `SwimFast`, `SwimLeft`, `SwimRight`, `Pose_L/R`, `Mouth`, `Attack` | `BP_GreatWhiteShark_Spline` (apex attack + mouth proximity) |
| **Hammerhead Shark** | `SKM_HammerheadShark`, `SM_HammerheadShark` | `AnimBP_HammerheadShark`, `HammerheadShark_BlendSpace` | `Idle`, `Swim`, `Left`, `Right`, `Jaw` | `BP_HammerheadShark_Spline` |
| **Humpback Whale** | `SKM_HumpbackWhale`, `SM_HumpbackWhale_MuseumPose_{A,B}` | `HumpbackWhale_AnimBP`, `HumpbackWhale_BlendSpace` | `Idle`, `Swim`, `Pose_L`, `Pose_R`, `MouthOpen` | `BP_HumpBackWhale_Spline`, Baby/Museum/Scratched/Moist MIs, 4 whale songs |
| **Manatee** | `SKM_Manatee`, `SM_Manatee` | `AnimBP_Manatee`, `BlendSpace_Manatee` | `Idle`, `Swim`, `PoseLeft`, `PoseRight` | `BP_Manatee`, `FuzzyShading` algae/moss toggle (`NoMoss` MI) |
| **Manta Ray** | `SKM_MantaRay` | `MantaRay_AnimBP`, `MantaRay_BlendSpace1D` | `Swim`, `Glide` | `BP_MantaRay_Spline`, `A/B` + `_Wet` skins |
| **Orca** | `SKM_Orca` | `AnimBP_Orca`, `BS1D_Orca` | `Swimming`, `Glide`, `L`, `R`, `Jaw`, `Eating`, `Begging`, `Beached` | `BP_Orca_Spline` (surface/breach/beached states) |
| **Sperm Whale** | `SKM_SpermWhale`, `SM_SpermWhale` | `AnimBlueprint_SpermWhale`, `SpermWhale_BlendSpace` | `Idle`, `Swim`, `PoseL`, `PoseR`, `Mouth`, `SideFins` | `BP_SpermWhale`, Albino MI, 5 echolocation click/song WAVs |
| **Stingray** | `SKM_Stingray` | `Stingray_AnimBP`, `Stingray_BlendSpace1D` | `Swim`, `Glide` | `BP_Stingray_Spline` |
| **Sunfish (Mola)** | `SKM_Sunfish` | `Sunfish_AnimBP`, `Sunfish_Direction_BlendSpace1D`, `Sunfish_Speed_BlendSpace1D` | `Swim`, `Pose_L`, `Pose_R`, `Breathing` | `BP_Sunfish_Spline`, dual 1D BlendSpaces (speed + yaw direction) |
| **Whale Shark** | `SKM_WhaleShark` | `AnimBP_WhaleShark`, `BlendSpace_WhaleShark` | `Idle`, `Swim`, `L`, `R`, `Mouth` | `BP_WhaleShark_Spline`, `FakeSSSGlow` |

**Demo & Environment Assets (`OceanAnimalsMegaPack`):**
- `Demo/Blueprints/`: `BP_SwimmingGameMode` -> `BP_SwimmingSpectator` (6-DOF `MoveForward`, `MoveRight`, `MoveUp`, `Increase/Decrease_Speed`, mouse look with `IsHeadMountedDisplayEnabled` VR pitch lock) + `WBP_Instructions`.
- `Levels/`: `Demonstration.umap`, `Demonstration_DeepSea.umap`, `Overview.umap`.
- `Particles/` & `Blueprints/`: `BP_Dustmotes_CameraFollow` (`P_DustMotes`, `P_DustMotes_Deep`), `BP_Light`, `S_UnderwaterBubbles`.

### 2.2 `OceanMonsterFish` (`5` Species — Raw Meshes & Paired In-Place / Root-Motion Clips)

All five species include `SK_*`, `SK_*_Skeleton`, `Phy_*_PhysicsAsset`, demo `.umap`, and multi-skin materials, with **zero AnimBPs or Blueprints**:

| Species | Anims | Skin Variants | Notable Mechanics / Clips |
| :--- | :---: | :---: | :--- |
| **AnglerFish** | `18` | `8` (`Skin1..8`) | `Attack_1..4` (`_WithoutMoving`), `Death_1..2`, `Emersion`, `Immersion` (surface transition), `Swimming_1..2`, `TurnLeft/Right`, `SkinAll_Emissive` esca lure, `SkinDry_Roughness` vs `SkinWet_Roughness`, `SkinAll_{1,2}_SSS` + `SSSMask` |
| **CarideanShrimp** | `44` | `3` | Paired root-motion + `_WithoutMoving` across `Attack_01..06`, `Death_01..02`, `Idle_01..02`, `Swim_01..04`, `Turn{Up,Down,Left,Right}_01..02`, `Thickness` SSS map |
| **MarlinSailfish** | `25` | `3` | `Attack_01..02`, `Death_01..02`, `Idle_01`, `Swim_01..04`, `Turn{Up,Down,Left,Right}_01`, `Twist_01` (fast pelagic roll/evade), paired `_WithoutMoving` |
| **MorayEel** | `31` | `3` | `Idle_01..02`, `attack_01..04`, `death_01..02`, `swim_01..08`, `turn_{up,down,left,right}_01`, `twist_01..02` (serpentine ambush coil), paired `_withoutmoving` |
| **Stingray** | `23` | `3` | `Attack_01..04`, `Death_01..04`, `Idle`, `Swim_01..02`, `Turn_{up,down,left,right}`, `skin2` bioluminescent emissive variant |

### 2.3 `OceanMonsterFish_02` (`5` Species — Raw Meshes, `MSM_Subsurface` Materials)

Ships paired `WithMoving` / `WithoutMoving` animations and `M_*` (`MSM_Subsurface`) + `MI_*` skin instances, with **zero AnimBPs or Blueprints**:

| Species | Anims | Skin Variants | Notable Mechanics / Clips |
| :--- | :---: | :---: | :--- |
| **AnglerFish_02** | `20` | `4` | `Attack_01..04`, `Death_01..02`, `Idle`, `Swimming1..2`, `Turn{Up,Down,Left,Right}`, `Skin4_Emissive` lure + `_thickness` SSS |
| **Piranha** | `24` | `4` (body + eye) | `Attack_01..05`, `Death_01..02`, `Swimming_01..03`, `idle`, `Turn{Up,Down,Left,Right}` — prime pack-schooling predator |
| **Porcupinefish (Diodon)** | `22` | `4` | `Attack1..5`, `Death`, `Death_idle`, `Idle`, `Puff_WithMoving` / `Puff_WithoutMoving` (defensive inflation), `Swimming1..3` |
| **SharkGoblin** | `23` | `4` | `Attack_01..04`, `Death_01..03`, `Swimming_01..02`, `idle_01..02`, `Turn{Up,Down,Left,Right}` (deep-sea ambush shark) |
| **Shark_Megalodon** | `23` | `4` | `Attack_1..4`, `Death_1..2`, `Idle`, `Swim_01..04`, `Turn{Up,Down,Left,Right}` (colossal apex boss predator) |

### 2.4 `OceanMonsterFish_03` (`4` Marine Actors + `MountRider` Turtle Demo)

Unlike Packs 1–2, Pack 3 ships full `ABP_*` State-Machine AnimBPs, `BS_*` BlendSpaces, a unified `Character` actor (`BP_OceanMonsterFish` switching on enum `FishType`), `BP_MainController`, and `Demo/M_Water`:

| Actor / Subsystem | Skeleton & AnimBP | BlendSpaces & Montages | Notable Mechanics |
| :--- | :--- | :--- | :--- |
| **BlueWhale & WhaleCalf** | `SK_blue_whale` (`ABP_Whale`), `SK_blue_whale_calf` (`ABP_WhaleCalf`) | `BS_Whale`, `BS_WhaleCalf`, `AM_While_attack_01/02`, `AM_WhileCalfattack_01/02` | Mother/calf pod pairing (`follow_leader_weight` in `FlockSimulation`), tail/breach attacks, `M_Baleen` + `M_Whale_TongueEyes` |
| **HammerheadShark** | `SK_HammerheadShark` (`ABP_HammerheadShark`) | `BS_HammerheadShark_1D`, `AM_Attack_01..04_InPlace` | 4 swim speeds (`AS_Swim_01..04`), 4 directional turns, 4 melee bite montages |
| **HorseshoeCrab** | `SK_HorseshoeCrab` (`ABP_HorseshoeCrab`) | `BS_HorseshoeCrab_Walk`, `BS_HorseshoeCrab_Fly` (swim) | Dual benthic-walk + swim state machine (`AS_swimming_start`/`end`, directional swim `Left/Right/Reverse`, `AM_attack`, `AM_attack_swimming`), skin 3 emissive |
| **SpiderCrab** | `SK_SpiderCrab` (`ABP_SpiderCrab`) | `BS_SpiderCrab_Walk` (2D strafe/walk/run), `BS_SpiderCrab_Fly` (swim) | `AM_attack_01..04_inplace`, `AM_dodge_inplace`, `AS_acid_inplace` (ranged/AoE acid), paired `InPlace` + `Root_Motion` clips |
| **MountRider (Sea Turtle + Rider)** | `SK_Mount` + `SK_Rider` (`ABP_Rider_ClimbUp`) | `BS_Mount_Move`, `BS_Rider_Move`, `BS_Rider_Riding` | `BP_Mount`, `BP_Rider`, `BP_Mount_AutoBot`, `BP_Rider_AutoBot`, `BP_MountRider_Controller`: `AS_rider_climb_on`/`climb_down`/`saddle_up`, `AM_turtle_attack_1..4` |

---

## 3. Spline, Swimming, Shader & Predator Mechanics Deep Dive

### 3.1 Spline Pathing & Procedural Steering (`OceanAnimalsMegaPack`)
Every `BP_*_Spline` actor in `OceanAnimalsMegaPack` drives locomotion via:
- **Distance-Along-Spline Integration:** `Distance += MovementSpeed * dt`, wrapping modulo `GetSplineLength()`, sampled via `GetLocationAtDistanceAlongSpline` + `GetRotationAtDistanceAlongSpline`.
- **Two-Point Spine Banking (`LookAt_Front` / `LookAt_Back`):** Advances two offset probes (`Lookat_Front_Offset`, `Lookat_Back_Offset`) ahead/behind the creature on the spline, computes `FindLookAtRotation` / `Cross_VectorVector` signed turn angle (`Calculate_Turning_Angle`), and feeds `Direction` + `Speed` into the `AnimBP` `BlendSpace` (`Animate Turning Blendspace`) while `RInterpTo` smooths body orientation.
- **Dynamic Speed Cycling:** Alternates between `Movement_Speed_Min` and `Movement_Speed_Max` using `Dynamic_Anim_Fast_Length` / `Slow_Length` ± `Dynamic_Anim_Time_Randomness` via `FInterpTo` (`Dynamic_Speed_Acceleration`/`Deceleration`) and `BlendSpace_Acceleration`/`Deceleration`.
- **Player Proximity Mouth Trigger:** `Animate Mouth when Near Player` checks `GetDistanceTo` `GetPlayerCameraManager` to trigger jaw/mouth layered bone blends (`Anim_BelugaWhale_PoseJaw`, `GreatWhiteShark_Mouth`, `HumpbackWhale_MouthOpen`).
- **Seabed Camouflage Trace (`BP_CuttlefishSplineSystem` & `BP_Cuttlefish_VA_SplineSystem`):** Downward `LineTraceSingle` (`Trace_Surface_Length`) inspects `BreakHitResult_PhysMat` against `PhysMat_Sand` / `PhysMat_Rock` and smoothly `FInterpTo`-lerps dynamic material instance scalar weights (`Mat_No_Camo`, `Mat_Rock`, Sand).

### 3.2 Material Shaders (`Subsurface`, `Wetness`, `Vertex Animation`, `Water Optics`)
1. **Subsurface Scattering (`MSM_Subsurface`):** Used by `M_Cuttlefish`, `M_Dolphin_Parent`, `M_GiantSquid`, `M_Manatee`, `M_Rays`, `M_Orca`, and **all** `OceanMonsterFish_{01,02,03}` body/head materials via `SSS` / `Thickness` grayscale maps (`SSS_Opacity`, `SSS_Multiply`, `Subsurface_Amount`, `SubsurfaceColor`), or `FakeSSSGlow` (`M_WhaleShark`).
2. **Wetness & Micro-Detail Normals:**
   - `OceanAnimalsMegaPack` ships dual dry/wet Material Instances (`MI_*_Wet`) lowering roughness (`Rough_Body_Min`/`Max`, `Rough_Tex_Value_A`/`B`) and boosting `Specular` (`Spec_Body`, `Spec_Eye`) while blending `T_Scratches_Norm` / `T_Organic_Wrinkleskin_Norm` via `BlendAngleCorrectedNormals`.
   - `OceanMonsterFish/AnglerFish` explicitly splits `T_AnglerFish_Body_SkinDry_Roughness` and `T_AnglerFish_Body_SkinWet_Roughness` for `Emersion`/`Immersion` transitions.
3. **Vertex Animation Swim-Wobble (`WPO`):**
   - `M_Cuttlefish_VertexAnim` and `M_Dolphin_VertexAnim_Parent` implement Unreal's `MS_VertexAnimationTools_MorphTargets` pipeline (`CustomizedUVs` 2 & 3, `T_Cuttlefish_VA_LOD0` / `T_Dolphin_LOD2_VA` + `_Norm`, `TimeWithSpeedVariable`, `UnpackNormalFromFloat`) to animate instanced static meshes (`BP_Cuttlefish_VA_SplineSystem`) on the GPU with zero skeletal skinning cost.
   - `OceanMonsterFish_03/Demo/Materials/M_Water` drives translucent surface waves via `WorldPositionOffset` (`Wave Height`, `Wave Size`, `Wave Speed`, `SpeedX`, `SpeedY`).
4. **Underwater Optics & Caustics (`OceanAnimalsMegaPack/Materials/Environment/`):**
   - `M_OceanSurface`: 4-layer scrolling normal blend (`Water_Tile1..4`, `Water_Speed1..4`, `BlendAngleCorrectedNormals`) + `Fresnel` (`BaseReflectFractionIn`, `Exp_In`) + `T_Cubemap_Sky_cloud_layers`.
   - `M_Caustics`: `MD_LightFunction` combining 3 caustic scales (`Caustic_Scale1..3`, `Caustic_Speed1..3`) distorted by `T_CausticFlowMap` + `T_Caustics_Blurred` (`DisableCaustics_OnlyBlurred`).

### 3.3 Apex-Predator & Ecological Behavior Archetypes
The 29 actors partition naturally into 5 ecological roles:
1. **Apex Solitary / Pair Predators:** `GreatWhiteShark` (MegaPack), `Shark_Megalodon`, `SharkGoblin`, `HammerheadShark` (Pack 1 & 3), `Orca` (breach/beached/eating), `GiantSquid`, `SpermWhale`.
2. **Ambush & Defensive Specialists:** `AnglerFish` / `AnglerFish_02` (bioluminescent lure + `Emersion`/`Immersion`), `MorayEel` (crevice twist/bite), `Porcupinefish_Diodon` (`Puff` defensive inflation radius spike), `SpiderCrab` (`AS_acid_inplace` + dodge).
3. **Pack-Hunting Schooling Predators:** `Piranha` (frenzy school + `Attack_01..05`), `MarlinSailfish` (high-speed pelagic pursuit + `Twist_01`).
4. **Peaceful Schooling & Pod Cruisers:** `Dolphin`, `Cuttlefish`, `CarideanShrimp`, `MantaRay`, `Stingray`, `Sunfish`, `BlueWhale` + `WhaleCalf` pod, `BelugaWhale`, `HumpbackWhale`, `Manatee`, `WhaleShark`.
5. **Benthic / Amphibious & Mountable:** `HorseshoeCrab` (`Walk`↔`Fly`/swim), `SpiderCrab` (`Walk`↔`Fly`/swim), `MountRider` (`SK_Mount` sea turtle + `SK_Rider`).

---

## 4. Stage C — Foreplay Engine Mapping & Gap Analysis

### 4.1 `foreplay-ai::flock` (`crates/foreplay-ai/src/flock.rs`, `MPL-2.0`)
Already production-ready in Foreplay as a clean-room, deterministic (`SplitMix64`), rollback-safe 3D Reynolds boids solver with `BTreeMap<(i32, i32, i32), Vec<usize>>` uniform spatial hashing (fixing `AdvancedFlockSystem`'s cross-thread data races, `1/0` NaN blowups, and flee/avoidance overwrite bugs):
- **Schooling & Pod Mapping:** `FlockSimulation::spawn_in_sphere` + `step(threats, obstacles)` directly replaces MegaPack's static `BP_*_Spline` rails for `Dolphin`, `Cuttlefish`, `CarideanShrimp`, `MantaRay`, `Stingray`, `Piranha`, and `BlueWhale`+`WhaleCalf` pods (`follow_leader_weight` + `follow_target: Option<Vec3>`).
- **Aquarium Containment (`AquariumBounds`):** `center`, `half_extents`, and `max_height: Option<f32>` enforce sea-floor and water-surface ceilings (preventing unscripted beaching except when explicitly transitioning to `Anim_Orca_Beached` or `Emersion`).
- **Apex Predator Evasion (`FlockThreat`):** Apex predators (`GreatWhiteShark`, `Shark_Megalodon`, `Orca`, `HammerheadShark`, `GiantSquid`) emit dynamic `FlockThreat { position, awareness_radius }` volumes that trigger additive flee steering scaled by `escape_speed_multiplier` (`1.8×–2.6×`).
- **Predator Hunting Brain:** Because `FlockSimulation` models schooling/fleeing rather than predator target selection, apex predators pair `foreplay-ai::{SensoryPerception, UtilityBrain, HtnPlanner}` (`crates/foreplay-ai/src/`) to evaluate prey density, stamina/cooldowns, and ambush/lunge transitions.

### 4.2 `foreplay-physics::parkour_climb::SwimController` (Wave 5 Gap) & Existing Physics
- **Observed Current State:** `crates/foreplay-physics/src/` currently exposes `character_controller` (`CharacterBody3DController::move_and_slide`), `rapier_backend`, `server_2d`, `skate`, `trimesh_convex`, and `vehicle`. **`foreplay-physics::parkour_climb::SwimController` does not yet exist** in the workspace.
- **Buoyancy Foundation Already Available:** `crates/foreplay-render/src/water.rs` already implements multi-probe `BuoyancySolver` (`BuoyancyProbe`, `BuoyancyBodyState`, `BuoyancyResult`) and `WaterFeelSpec::apply_to_buoyancy`.
- **Wave 5 Target Scope (`foreplay-physics::parkour_climb::SwimController`):**
  1. Replace `BP_SwimmingSpectator` with deterministic 6-DOF swim movement (pitch-aligned thrust, vertical dive/surface inputs, hydrodynamic drag, oxygen/stamina integration, water-surface `max_height` meniscus clamping).
  2. Support amphibious `Walk` ↔ `Swim` state transitions for `HorseshoeCrab`, `SpiderCrab`, `AnglerFish` (`Emersion`/`Immersion`), and `MountRider` (`ABP_Rider_ClimbUp` saddle mount/dismount over `CharacterBody3DController`).
  3. Feed velocity + curvature angular velocity into `foreplay-core::anim_tree` (`Direction`/`Speed` blendspace inputs, replacing MegaPack's `LookAt_Front`/`LookAt_Back` helper spheres).

### 4.3 `foreplay-render::water` & `foreplay-threejs` (`MPL-2.0` / `GPL-3.0-only`)
- **Jerlov Underwater Optics (`crates/foreplay-render/src/water.rs`):** `JerlovWaterType::{OceanicI, Coastal1C, Coastal3C, Coastal5C}`, `JerlovWaterOptics::from_turbidity(t)` (Beer-Lambert RGB `absorption` + `scattering` + Petzold `petzold_g = 0.924` Henyey-Greenstein phase + Schlick Fresnel `fresnel_f0 = 0.02037`), and 48-byte `GpuWaterOpticsUniforms` cleanly supersede MegaPack's ad-hoc `M_OceanSurface` + `Demonstration_DeepSea` fog.
- **Ecosystem Depth Mapping:**
  - *Shallow Reef / Coastal Lagoons (`Coastal1C`, turbidity `0.33`):* `Cuttlefish`, `CarideanShrimp`, `Dolphin`, `Manatee`, `Stingray`, `HorseshoeCrab`.
  - *Pelagic Open Ocean (`OceanicI`, turbidity `0.00`):* `BlueWhale`, `HumpbackWhale`, `GreatWhiteShark`, `MarlinSailfish`, `MantaRay`, `Sunfish`, `WhaleShark`.
  - *Turbid River/Estuary (`Coastal3C`–`5C`, turbidity `0.66–1.00`):* `Piranha`, `Porcupinefish_Diodon`.
  - *Bathyal / Abyssal Deep Sea (`OceanicI` + depth Beer-Lambert extinction + `FakeSSSGlow`/emissive):* `AnglerFish`, `AnglerFish_02`, `GiantSquid`, `SharkGoblin`, `SpiderCrab`.
- **Dual-Engine Three.js TSL (`crates/foreplay-threejs/src/compiler.rs`):** `TslMaterialKind::JerlovWater` provides WebGPU/TSL coastal water parity (`three/webgpu` + `three/tsl`).
- **Remaining Shader Extensions (Wave 5 Render):**
  1. Clean-room WGSL **GPU Swim-Wobble Vertex Shader** (analytic traveling-wave spine sine `sin(phase - z * freq) * mask_tail` + optional `.fntc`-compressed VAT morph buffer for 1,000+ instanced `Cuttlefish`/`Dolphin`/`Piranha` schools without UE's 3DS Max `MS_VertexAnimationTools_MorphTargets` dependency).
  2. **Subsurface + Wetness PBR Material Hook:** Map `SSS`/`Thickness` masks and dynamic `wetness` roughness scalar (`SkinDry_Roughness` -> `SkinWet_Roughness`) onto `foreplay-render::pbr_gi`, plus half-submerged underwater meniscus + 3-octave flowmap caustics.
