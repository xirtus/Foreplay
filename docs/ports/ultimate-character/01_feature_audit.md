# Ultimate Character (`UltimateCharacter` UE 4.20) — Stage A Feature Audit & Stage C Clean-Room Architecture Report

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Source UE Project:** `/Users/xmacbookm5/Library/Application Support/com.epicgames.eglv2/FabLibrary/Ultimate Character-d00ce006` (audited read-only in-place; **zero `.uasset`/`.umap` files copied** into Foreplay)  
> **Extract Manifest:** [deep_uasset_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/ultimate-character/deep_uasset_scrape.json) (`1,568` deep-scraped assets; schema `foreplay.ue_deep_scrape/0.1`)  
> **Stage C Runtime Implementation (`MPL-2.0`):** [parkour_climb.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/parkour_climb.rs), [aerial_armor.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/aerial_armor.rs), & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/lib.rs)  
> **Stage C Tier-0 Template:** [templates/ultimate-character/README.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/ultimate-character/README.md) & [character_locomotion.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/ultimate-character/character_locomotion.json)  
> **Audit Scope:** `UltimateCharacter.uproject`, `Config/*.ini`, and all `2,310` files across `Content/UltimateCharacter/**`.

---

## 1. Executive Summary & Disk Footprint

`UltimateCharacter` is a **pure-Blueprint Unreal Engine 4.20** (`FileVersion: 3`, `EngineAssociation: "4.20"`, `0` C++ source files) third-person/first-person action-adventure character kit. Its core technical contributions live inside **`UMC.uasset`** (`4.62 MB` / `4,726.0 KB` `ActorComponent`), **`BaseCharacter_BP`** (`5.74 MB`), **`PlayerCharacter_BP`** (`5.70 MB`), **`AICharacter_BP`** (`5.30 MB`), **`BaseWeapon_BP`** (`1.92 MB`), **`BP_Ladder`**, **`BP_CreepyWall`**, and **`173` user-defined data structs/enums/tables** covering **12-state ledge/free/braced/creepy-wall/rope/ladder climbing**, **obstacle vaulting (`Small`/`Medium`/`Large`)**, **4-way directional dodging**, **multi-surface damage & directional blocking**, **nested dual-ring radial inventory HUD**, and **sight/hearing AI Behavior Trees with EQS pickup seeking**.

At the same time, direct disk and `.uasset` FName-table inspection reveals two decisive findings for Foreplay:
1. **93.0% ExternalSample Media Bloat (`3,193.93 MB` of `3,434.16 MB`):** Nearly the entire 3.43 GB pack consists of bundled Epic Paragon sample heroes (`ParagonKwang`, `ParagonNarbash`, `ParagonTwinBlast`, `ParagonWraith`) and `InfinityBladeEffects` rather than engine logic.
2. **Real-World Traversal & Cross-Pack Gaps:** While `UltimateCharacter` defines strong braced/free ledge hanging, `BP_CreepyWall`, `BP_Ladder`, and `FSwing` rope metadata, it **lacks** curved-wall continuous shimmy + outer/inner 90° corner wrapping, stamina-gated climb leaps, a true constraint-enforced **grapple pendulum/winch**, an actual **3D swimming/buoyancy/oxygen controller** (only `SurfaceType1="Water"` and water splash FX exist), per-part **modular skeletal customization**, and **aerial/armored vehicle physics** (`Heroic Flight` & `ModernRPG`). Foreplay's Stage C clean-room modules in `foreplay-physics` close every traversal, aquatic, aerial, and armored-vehicle gap in pure `MPL-2.0` Rust.

### 1.1 Project Manifest (`UltimateCharacter.uproject`) & `Config/*.ini`
- **Engine & Source:** `EngineAssociation: "4.20"`, `cpp_count: 0`, `header_count: 0`, `unique_gameplay_tags_total: 0` (pre-GameplayTag Blueprint enum/struct architecture).
- **Default Maps & Framework Classes (`DefaultEngine.ini`):**
  - `EditorStartupMap`: `/Game/UltimateCharacter/Maps/Demo_1.Demo_1`
  - `GameDefaultMap`: `/Game/UltimateCharacter/Maps/MainMenu.MainMenu`
  - `GlobalDefaultGameMode`: `/Game/UltimateCharacter/Blueprints/World/GameMode_BP.GameMode_BP_C`
  - `GameInstanceClass`: `/Game/UltimateCharacter/Blueprints/World/GameInstance_BP.GameInstance_BP_C`
  - `RecastNavMesh`: `RuntimeGeneration=Dynamic`, `bForceRebuildOnLoad=True`, `[EnvironmentQueryEd] EnableEnvironmentQueryEd=True`
- **Physics & Custom Collision Channels (`DefaultEngine.ini`):**
  - `DefaultGravityZ=-980.0`, `DefaultTerminalVelocity=4000.0`, `DefaultFluidFriction=0.30`, `bEnablePCM=True`, `MaxPhysicsDeltaTime=0.033333`.
  - Custom Channels: `ECC_GameTraceChannel1="Weapon"`, `ECC_GameTraceChannel2="Projectile"`, `ECC_GameTraceChannel3="Collision_Weapon"`, `ECC_GameTraceChannel4="Collision_Projectile"`, `ECC_GameTraceChannel5="Collision_Pickup"`, **`ECC_GameTraceChannel6="Collision_Ledge"`** (`DefaultResponse=ECR_Ignore`, `bTraceType=True`).
  - **11 Physical Surfaces:** `Water`, `Wood`, `Flesh`, `Glass`, `Stone`, `Metal`, `Head`, `Body`, `Hand`, `Leg`, `Rubber`.
- **Input Bindings (`DefaultInput.ini`):**
  - Traversal/Action: `JumpButton` (`SpaceBar` / `Gamepad_FaceButton_Bottom`), `ReleaseLedge` (`B` / `Gamepad_FaceButton_Right`), `CrouchButton` (`C` / `Gamepad_RightThumbstick`), `RunningButton` (`LeftShift` / `Gamepad_LeftThumbstick`).
  - Combat/Camera/UI: `FireButton` (`LMB`/`RT`), `SecondaryFireButton` (`RMB`/`LT`), `ReloadButton` (`R`/`FaceLeft`), `BlockButton` (`B`/`FaceRight`), `UseButton` (`E`/`FaceTop`), `FocusOnTarget` (`K`), `InventoryButton` (`I`/`SpecialLeft`), `InventoryMenuSelect` (`LeftShoulder`), `PauseMenu` (`Escape`/`SpecialRight`), plus 6 axis mappings (`MoveForward`, `MoveRight`, `Turn`, `TurnRate`, `LookUp`, `LookUpRate`).

### 1.2 Global Disk Footprint & Tier-0 / Tier-1 Split
Measured directly across `/Users/xmacbookm5/Library/Application Support/com.epicgames.eglv2/FabLibrary/Ultimate Character-d00ce006`:

| Directory / Asset Tier | Files | Size (MB) | Share | Notes |
|---|---:|---:|---:|---|
| **`ExternalSamples/` (Tier-1 Media Samples)** | **1,444** | **3,193.93** | **93.0%** | `ParagonKwang` (`380` / `1,197.96 MB`), `ParagonNarbash` (`474` / `1,069.48 MB`), `ParagonTwinBlast` (`276` / `487.79 MB`), `ParagonWraith` (`287` / `435.75 MB`), `InfinityBladeEffects` (`27` / `2.94 MB`) |
| **Local Tier-1 Heavy Media (`Textures`, `Meshes`, `Sounds`, `Materials`, `Animations`, `Effects`)** | **476** | **186.00** | **5.4%** | `Textures/` (`108` / `110.78 MB`), `Meshes/` (`79` / `32.30 MB`), `Sounds/` (`116` / `24.33 MB`), `Materials/` (`108` / `10.29 MB`), `Animations/` (`39` / `5.36 MB`), `Effects/` (`26` / `2.94 MB`) |
| **Core Tier-0 Logic, Data & Maps (`Blueprints/`, `Maps/`, `Config/`, `.uproject`)** | **390** | **54.23** | **1.6%** | `Blueprints/` (`383` / `51.49 MB`), `Maps/` (`2` / `2.72 MB`), `Config/` (`4` / `0.02 MB`), `.uproject` (`1`) |
| **Total Package** | **2,310** | **3,434.16** | **100%** | `2,303` `.uasset` (`3,431.41 MB`), `2` `.umap` (`2.72 MB`), `4` `.ini`, `1` `.uproject`; `1,568` assets deep-scraped in `deep_uasset_scrape.json` |

---

## 2. Subsystem-by-Subsystem Audit (`Content/UltimateCharacter/**`)

### 2.1 Locomotion, Traversal & Climbing (`UMC.uasset`, `BP_Ladder`, `BP_CreepyWall`, `Data/Movement/**`)
- **Ultimate Movement Component (`UMC`, `4,726.0 KB`):**
  - **`EClimbingState` (12 states):** `None`, `Released`, `FreeHanging`, `BracedHanging`, `RopeHanging`, `BracedClimbing`, `FreeClimbing`, `RopeClimbing`, `FreeSwinging`, `BracedCreepy`, `LadderStart`, `LadderClimbing`.
  - **`EClimbingStart` (4 entry modes):** `Ground`, `InAir`, `HangedToUp`, `Swing`.
  - **`ECheckState` & `ECorrectionType`:** `ECheckState` (`None`, `Jump`, `Grab`, `Climb`), `ECorrectionType` (`None`, `Decrease`, `Increase`).
  - **Multi-Trace Wall/Ledge Probes:** `ForwardTrace`, `InAirForwardTrace`, `GetForwardTraceDist`, `CheckActorExtends`, `CalculateLedgeLocation`, `HeadDistToLedge`, `FootDistToLedge`, `TraceToClosestPoint`, `AlignToWorld`, `AlignFreehangToWorld`, `SideAlignToWorld`, `CheckDistanceAlignment`, `CheckZAlignment`, `FinalDistAlignment`, `FinalZAlignment`, `IsForwardMoveAllowed`, `IsSideMoveAllowed`, `BracedMovingStepSize`, `FreeHangMovingStepSize`, `LadderMovingStepSize`, and `ReleaseLedge`.
  - **Obstacle Vaulting & Hanged Jumps (`EJumpingState`):** `None`, `SmallObstacle`, `MediumObstacle`, `LargeObstacle`, `BracedHangUp`, `BracedHangSide`, parameterized via `FJumpThreshold` (`FloatRange` thresholds for small/medium/large obstacles), `FJumpObstacleAnims` (`MediumDefaultHeight`, `LargeDefaultHeight`), and `FBracedHangJumping` (`Up`, `Left`, `Right` via `FHangedJumpBase` & `FHangedJumpSide`).
  - **Ladders (`BP_Ladder`) & Creepy Walls (`BP_CreepyWall`):** `BP_Ladder` procedurally constructs rungs via `InitializeLadderMesh` / `InitializeLadderSteps` (`LadderHeight`, `StepHeight`, `SM_Ladder`, `SM_Ladder_Step`) with top/bottom `Entrance_1`/`Entrance_2` `BoxComponent` triggers (`bPotentialLadder`, `FindLadder`, `OnStartClimbLadder`, `FLadderClimbing` `ClimbCurve` + `HandSocket`/`FootSocket`). `BP_CreepyWall` uses an overlap `BoxComponent` to unlock `BracedCreepy` / `GrabCreepyLedge` surface-crawling.
  - **Ground Locomotion, Dodge & Fall Landing (`BaseCharacter_BP`, `PlayerCharacter_BP`):**
    - Crouch (`Crouch`, `UnCrouch`, `IsCrouching`), Sprint (`RunningModifier`, `UpdateRunningSpeed`, `RunLoopSound`/`RunStopSound`), 4-way Dodge (`FDodgeDirection`: `Forward`, `Backward`, `Left`, `Right`; `FDodgeInfo`: `LaunchForce`, `JumpForce`), and 3-tier Fall Landing (`ELandMode`: `None`, `Low`, `Medium`, `Hard` via `FLandingAnims` `MinAirTime` + `LandingCurve` curve).
- **Observed UE4 Blueprint Gaps:**
  - Wall traces (`BracedMovingStepSize` / `FreeHangMovingStepSize`) assume relatively flat or pre-tagged walls (`BP_CreepyWall` / `Collision_Ledge` channel) and couple wall alignment directly to `AnimMontage` play callbacks (`CreateProxyObjectForPlayMontage`), lacking analytic curved-wall tangent projection, continuous inner/outer 90° corner wrap transitions, stamina gating on climb leaps, and physics-driven mantle clearance checks.

### 2.2 Grappling & Rope Swing (`FSwing` vs. True Pendulum Winch)
- **Found in `UltimateCharacter`:** `EClimbingState` declares `RopeHanging`, `RopeClimbing`, and `FreeSwinging`, backed by `FSwing` (`SwingForce`, `GeneralMultiplier`, `ZMultiplier`, `FlipAnimation`, `Animation`) and `FClimbingAnimations`/`FHangingAnimations` `Rope` slots inside `UMC`.
- **Gap Identified:** `UltimateCharacter` does **not** include a projectile grapple launcher, variable-length taut rope distance constraint solver, active reel-in winch impulse, or detach velocity-preserving launch trajectory.
- **Stage C Solution:** `foreplay-physics::parkour_climb::GrapplePendulumSolver` implements an inelastic PBD/XPBD radial rope constraint (`rope_length` clamping + outward radial velocity removal + physical tension telemetry), tangential swing pumping, active reel-in winch impulse, and 100% velocity-preserving detach with configurable launch boost.

### 2.3 Swimming & Water Traversal (Audit Gap -> Stage C `SwimController`)
- **Found in `UltimateCharacter`:** Only `Water_PM.uasset` (`SurfaceType1="Water"`) in `DefaultEngine.ini` and weapon/explosion water-splash particle cues (`P_Twinblast_VortexGrenade_ExplodeWater`, `P_Wraith_Primary_HitWorld_Water` inside `HitEffects_Info`).
- **Gap Identified:** **Zero swimming, buoyancy, dive propulsion, or oxygen management** exists in `UMC`, `BaseCharacter_BP`, or `PlayerCharacter_BP`.
- **Stage C Solution:** `foreplay-physics::parkour_climb::SwimController` supplies surface tread vs. 3D underwater dive `(yaw, pitch)` propulsion, neutral-depth buoyancy trim, hydrodynamic quadratic drag, and head-submersion oxygen/breath drain + hypoxia telemetry—pairing directly with `foreplay-render::water`.

### 2.4 Modular Character Customization & Multi-Hero Switching
- **Found in `UltimateCharacter`:** Instead of modular body-part skeletal mesh swapping (head/torso/arms/legs/armor morphs), `UltimateCharacter` uses **Blueprint inheritance + socketed weapon/item attachment + menu hero selection**:
  - **Character Hierarchy (`32` Blueprints, `20.43 MB`):** `BaseCharacter_BP` -> `PlayerCharacter_BP` / `AICharacter_BP` -> **11 playable/AI archetypes**: `Mannequin` (`Player_Mannequin_BP`), 4 Paragon heroes (`Player_Kwang_BP`, `Player_Narbash_BP`, `Player_TwinBlast_BP`, `Player_Wraith_BP` + AI twins), and 4 Boggy creatures (`BomberBoggy`, `GuardianBoggy`, `GuardianBoggy_Defender`, `PunchBoggy`, `SlimeBoggy`).
  - **Main Menu Hero Carousel (`MainMenu.umap`):** Switches `ActiveCharacter` / `PlayerCharacterClass` across spotlighted character stands (`MI_StandKwang`, `MI_StandNarbash`, `MI_StandTwinBlast`, `MI_StandWraith`, `HighlighStand`).
  - **Socketed Attachments (`FSockets`):** Defines `Head`, `Pelvis`, `LeftHand`, `RightHand`, `LeftFoot`, `RightFoot`, plus weapon/item `AttachSocket`, `InventoryAttachSocket`, `1PMesh` (first-person arms), and `Mesh3P` (third-person body).
- **Foreplay Mapping:** Maps cleanly onto `foreplay-core::experience::PawnData` (for clean hero archetype swapping without `3.19 GB` duplicated sample packs) and `foreplay-rpg::EquipmentSlots` (for slot-based equipment/stat modifiers).

### 2.5 Combat, Weapons, Blocking, Stun & Physical Surface Modifiers
- **Weapon Hierarchy (`23` Blueprints, `6.91 MB` + `30` Items + `13` Projectiles + `12` DamageTypes):**
  - `BaseWeapon_BP` (`EWeaponType`: `InstantGun`, `ProjectileGun`, `Sword`; `EWeaponState`: `Idle`, `Firing`, `Reloading`, `Equiping`).
  - `BaseGun_BP` -> `GunInstant_BP` (hitscan) & `ProjectileGun_BP` (`Wraith_Canon_BP`, `Wraith_HighTech_Rifle_BP`, `TwinBlast_Gun_L_BP`, `TwinBlast_Gun_R_BP`).
  - `BaseBow_BP` (`AnimBP_Bow`, `BS_Aim_Bow`): progressive draw bending (`CurrentBending`, `MaxBending`, `BendingMultiplier`, `UpdateBending`) and ballistic arc spline preview (`ArcSpline` + `SM_Beam`).
  - `BaseMelee_BP` (`KwangSword_BP`, `BoggySword_BP`, `NarbashMace_{1,2}_BP`, `Punch_BP`, `Stone{Medium,Big}_BP`): `ComboSections` map driven by `ComboCheck_AN` and `MeleeAttack_ANS` anim-notifies.
  - **Attack Items (`EAttackItems`):** `Bombard` (`BaseBombard_BP` curved radial expansion via `BaseBombardCurve`/`FinishRadialBombard`), `Summon` (`Base_SummonItem_BP` spawning friendly `GuardianDefender`/`PunchBoggy`/`Slime`), `Throw` (`Base_ThrowItemBP` with spline preview), and `Arrow` (`Base_Arrow_ItemBP`).
- **Directional Blocking, Stun & Multipliers:**
  - `EBlockTypes`: `None`, `Melee`, `InstantGun`, `ProjectileGun`, `Throw`, `Bombard`, `Suicide`; configured per-character via `Player_BlockConfig_Struct` (`BlockCounter`, `BlockResetTimer`, `BlockingCameraAnimate`).
  - `Stun_Struct`: accumulates `Stun_Points` against `Stun_PointsThreshold` to trigger `Stun_Time` (`P_Stun_Stars_Base`).
  - `FDamageModifiers` + `DifficultyMultiplier_Struct` (`Easy`/`Normal`/`Hard`) + `11` PhysicalMaterial bone/surface multipliers (`Head`, `Body`, `Hand`, `Leg`, `Flesh`, `Metal`, `Wood`, `Glass`, `Stone`, `Water`, `Rubber`) + `HitEffects_Info` / `ExplosionEffect_BP`.

### 2.6 Camera Subsystem (`T_PlayerCamera_Struct`, `T_CameraSpringArm_Struct`, `CamBoomAnimate`)
- **`T_CameraSpringArm_Struct`:** `TargetArmLength`, `SocketOffset`, `ProbSize`, `Rotation`, `bUsePawnControlRotation`, `bEnableCameraLag`, `CameraLagSpeed`, `bEnableCameraRotationLag`, `CameraRotationLagSpeed`.
- **`T_PlayerCamera_Struct`:** `SpringArm`, `Cursor` (`T_Cursor_Struct`: `M_Cursor_Decal`, `Size`), `UseControllerRotationYaw`, `ViewPitch` (`FloatRange`: `CameraPitchMin`..`CameraPitchMax`), `ViewYaw` (`FloatRange`: `ViewYawMin`..`ViewYawMax`).
- **Dynamic Camera Modes (`PlayerCharacter_BP`):**
  - Timeline-interpolated `CamBoomAnimate` (`CamBoomLengthTarget`, `CamBoomOffsetTarget`, `CamBoomRotTarget`, `NormalFOV` vs. `TargetingCameraFOV` ADS zoom) and `BlockingCameraAnimate`.
  - Target lock/focus (`FocusCameraOnActor`, `RotateCameraToActor`, `FocusedActor`, `CameraFocusActor`).
  - 6 dedicated per-weapon/item `CameraShake` classes (`BaseInstantGun`, `BaseProjectileGun`, `BaseBombard`, `BasePunch`, `BaseSummon`, `BaseThrows`).
  - Dual `1PMesh` / `Mesh3P` perspective toggle (`IsFirstPerson`).

### 2.7 AI, Radial Wheel HUD, DemoRoom & Checkpoint Save
- **AI (`38` Blueprints, `3.32 MB`):** `AIController_BP` (`AIPerception` sight + hearing + `PawnSensingComponent`), recognition progress meter (`MinRecognizeTime`, `RemainRecognizeTime`, `UpdateRecognitionBar`), `Base_BT` & `Defender_BT` plus 12 modular sub-BehaviorTrees (`Attacks_Close`, `Attacks_Range`, `Attacks_Teleport`, `BlockAttack`, `CheckForPickup`, `FindAmmoPickup`, `FindHealthPickup`, `HeardNoise`, `OutAttackRange`, `RandomMove`, `RecognizeTarget`, `Target`), and EQS pickup generators (`AmmoPickup_EQSGen`, `HealthPickup_EQSGen`).
- **Radial Wheel HUD (`21` UMG Blueprints, `4.03 MB`):** Nested circular inventory & action wheels (`BaseCircle_WBP`, `InnerCircle_WBP`, `ItemActions_WBP`, `AttackItems_WBP`, `Circle_UMG_Type`), contextual `Action_UMG` (`MI_BlockCircle`), `ComboScore_WBP`, `AI_WidgetBP` (overhead HP + stun bar), and `BarCircular_WidgetBP`.
- **Checkpoints & Showcase Room:** `BP_CheckPoint` / `BP_Button_Checkpoint` (`FCheckpointData`: `SpawnClass`, `SpawnLocation`, `SpawnRotation`) and interactive `Demo_1.umap` `BP_DemoRoom` / `BP_DemoDisplay` / `BP_Double_Doors` / `BP_Spotlight_Follow` gallery.

### 2.8 Cross-Pack Stage C Need: Aerial & Armored Vehicle Physics (`Heroic Flight` & `ModernRPG`)
- `UltimateCharacter` contains zero aerial flight or tracked armored-vehicle simulation (`bCanFly` is merely the default inherited `UPawn` flag, never activated).
- To support `Heroic Flight` (hover-to-supersonic flight) and `ModernRPG` (fixed-wing aircraft + tracked battle tanks) directly inside Foreplay's unified `foreplay-physics` crate, Stage C pairs the traversal module (`parkour_climb.rs`) with `aerial_armor.rs` (`AerialFlightController` and `TrackedTankDynamics`).

---

## 3. Legacy UE4 Blueprint Pattern -> Cleaner Foreplay Rust (`MPL-2.0`) Design

| Domain / Source Blueprint | Legacy UE4 Bottleneck / Missing Feature | Cleaner Foreplay Rust Design (`MPL-2.0`) | Foreplay Location |
|---|---|---|---|
| `UMC` + `BP_CreepyWall` + `BP_Ladder` | AnimMontage-coupled wall traces; flat-wall bias; no curved shimmy, corner wrap, or stamina-gated climb leap | Analytic multi-ray surface normal & ledge-lip solver (`FreeClimbController`) with curved-wall tangent projection, inner/outer 90° corner wraps, stamina-gated leap, and clearance-checked mantle | `foreplay-physics::parkour_climb` |
| `FSwing` + `RopeHanging`/`FreeSwinging` | Montage-only rope stubs without distance constraint, winch, or launch velocity preservation | Constraint-enforced `GrapplePendulumSolver` with exact taut-rope projection, active reel-in winch impulse, tangential swing pump, and momentum-preserving detach | `foreplay-physics::parkour_climb` |
| `Water_PM` (material only) | No swim, dive, buoyancy, or oxygen controller in UE pack | `SwimController`: surface tread vs. 3D pitch/yaw dive propulsion, neutral-depth buoyancy trim, quadratic water drag, and head-submersion oxygen/hypoxia pool | `foreplay-physics::parkour_climb` + `foreplay-render::water` |
| *(Cross-pack `Heroic Flight` / `ModernRPG`)* | No aerial hover/supersonic or fixed-wing polar aerodynamics in pack | `AerialFlightController`: dual-mode `HeroicHover` (VTOL hover to Mach `>= 1.0` sonic boom) + `FixedWing` AoA lift/drag/stall polar, coordinated bank-turn roll/yaw, afterburner, and `FeelSpecKnob`s | `foreplay-physics::aerial_armor` |
| *(Cross-pack `ModernRPG`)* | No tracked armor dynamics or turret gyro-stabilization | `TrackedTankDynamics`: dual-track differential torque steering (neutral pivot spin + moving turn), suspension recoil pitch/roll, cannon recoil impulse, and gyro-stabilized turret/barrel elevation solver | `foreplay-physics::aerial_armor` |
| `Player_Kwang/Narbash/TwinBlast/Wraith` (`3.19 GB` samples) | Massive duplicate character/FX sample packs; inheritance-locked hero variants | Pure-data `PawnData` + `EquipmentSlots` + JSON Tier-0 locomotion/hero presets (`0` binary `.uasset` copies) | `foreplay-core::experience`, `foreplay-rpg`, `templates/ultimate-character/` |
| `BaseWeapon_BP`, `EBlockTypes`, `Stun_Struct`, `AIController_BP` | Monolithic `5.8 MB` character Blueprints; manual timer handles; pre-GAS ad-hoc structs | Composed cleanly via `foreplay-abilities` (`AbilitySystemComponent`, stun/block tags, damage executions), `foreplay-ai` (`SensoryPerception`, `UtilityBrain`, `HtnPlanner`), and `foreplay-core::camera_rig` | `foreplay-abilities`, `foreplay-ai`, `foreplay-core` |

---

## 4. Stage C Implementation & Verification Summary

- **Implemented in [crates/foreplay-physics/src/parkour_climb.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/parkour_climb.rs) (`MPL-2.0`):**
  - `FreeClimbController`: Multi-ray chest/head/foot/side/downward-lip wall solver over `PhysicsWorldState`, curved-wall shimmy (`left`/`right`/`up`/`down`), inner & outer 90° corner wrap transitions, stamina-gated climb leap (`ClimbActionResult::InsufficientStamina` guard), and clearance-checked ledge top-out mantle + `ClimbFeelSpec` `FeelSpecKnob` export.
  - `GrapplePendulumSolver`: Inelastic taut-rope radial constraint + tension calculation, tangential air-pump swing, active reel-in winch impulse, and momentum-preserving detach launch + `GrappleFeelSpec` `FeelSpecKnob` export.
  - `SwimController`: Surface tread vs. 3D underwater dive `(yaw, pitch)` propulsion, neutral-depth buoyancy trim, hydrodynamic drag, and head-submersion oxygen/breath drain & hypoxia damage telemetry + `SwimFeelSpec` `FeelSpecKnob` export.
- **Implemented in [crates/foreplay-physics/src/aerial_armor.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/aerial_armor.rs) (`MPL-2.0`):**
  - `AerialFlightController`: Dual-mode `HeroicHover` (VTOL hover -> supersonic Mach `>= 1.0` sonic-boom edge trigger) and `FixedWing` aerodynamics (AoA lift/drag/stall polar curve, transonic wave drag, bank-turn coordinated roll/yaw, afterburner boost) + `FlightFeelSpec` `FeelSpecKnob` export.
  - `TrackedTankDynamics`: Dual-track differential torque steering (zero-radius neutral pivot spin + moving turn), lateral track scrub grip, cannon fire hull recoil impulse + suspension pitch/roll torque, and gyro-stabilized turret azimuth & clamped barrel elevation solver + `TankFeelSpec` `FeelSpecKnob` export.
- **Exported from [crates/foreplay-physics/src/lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/lib.rs)** under `edition = "2024"`, `missing_debug_implementations`, and `clippy -D warnings`.
- **Tier-0 Template Scaffold Created:** [templates/ultimate-character/README.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/ultimate-character/README.md) & [templates/ultimate-character/character_locomotion.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/ultimate-character/character_locomotion.json) (`0` `.uasset` / `.umap` files).
