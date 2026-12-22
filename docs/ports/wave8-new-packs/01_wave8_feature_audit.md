# Wave 8 UE Packs & `MAUT` Plugin — Stage A + Stage C Feature Audit & Foreplay Mapping

> **Target UE Directories (Read-Only, Zero `.uasset`/`.umap` Copies):**
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Content/HeroicFlight` -> [heroic_flight_deep_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/wave8-new-packs/heroic_flight_deep_scrape.json)
> - `/Users/xmacbookm5/Documents/Unreal Projects/SliceMeshShootMatrixSlowB` -> [slice_mesh_bullet_time_deep_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/wave8-new-packs/slice_mesh_bullet_time_deep_scrape.json)
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Content/DUWepCustSys` -> [dunpix_weapon_custom_deep_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/wave8-new-packs/dunpix_weapon_custom_deep_scrape.json)
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Content/CompanionComponent` -> [companion_component_deep_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/wave8-new-packs/companion_component_deep_scrape.json)
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Content/GrabSystem` -> [replicated_grab_deep_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/wave8-new-packs/replicated_grab_deep_scrape.json)
> - `/Users/xmacbookm5/Documents/Unreal Projects/AdventurerSInventoryKit` -> [adventurers_inventory_deep_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/wave8-new-packs/adventurers_inventory_deep_scrape.json)
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Plugins/Multipla4529c8cbccf6V8` -> [multipla_plugin_deep_scrape.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/wave8-new-packs/multipla_plugin_deep_scrape.json) + `Source/MAUT/`
>
> **Wave 8 Deliverable Implemented Here:** `foreplay-fps::attachments` ([attachments.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-fps/src/attachments.rs), **`MPL-2.0`**)  
> **Audit Policy:** Zero `.uasset`/`.umap`/UE-plugin binary blobs copied into Foreplay; 100% clean-room Rust + Bevy `0.20` ECS; runtime crates strictly **`MPL-2.0`**, editor/compiler/verifier crates **`GPL-3.0-only`** (`AGENTS.md`).

---

## 1. Executive Summary & Disk Footprint Matrix

Across all seven Wave 8 Unreal packs and plugins (`5` UE `5.8`/Fab packs inside `MyProject` and `2` UE `4.27` standalone projects), Unreal stores **`1,695` `.uasset` files**, **`11` `.umap` maps**, **`50` plugin source/build/descriptor files**, and **`92` PNG/INI/uproject files** totaling **`1,895.21 MB` (`1,987,264,464` bytes)**. Every JSON scrape recorded **`0` parse errors** and **`0` `DefaultGameplayTags.ini` gameplay tags**.

| # | Pack / Plugin Name | UE Version | `.uasset` / `.umap` | Non-Asset Files | Total Disk Size | Deep-Scraped Logic Assets | Primary Domain & Core Architecture |
|---:|:---|:---:|---:|---:|---:|---:|:---|
| **1** | **`Heroic Flight`** (`HeroicFlight`) | `5.8` (Fab) | `297` / `2` | `0` | `785.59 MB` | `105` | Superhero hover-to-supersonic flight (`AC_Flight`), modular camera stack (`AC_CameraManager`, `CB_Flight`, `CB_LaserAim`), eye-laser beam VFX, meteor spawner (`BP_Meteor`) |
| **2** | **`SliceMeshShootMatrixSlowB`** | `4.27` (`ApexDestruction`) | `183` / `1` | `6` | `169.64 MB` (`169.62 MB` content) | `84` | Katana procedural mesh slicing (`BP_blade`, `BP_Slice_SM`, `BP_detached_SkelMesh`), enemy-only bullet-time (`BP_SlowTimeControl`), sliceable projectiles & AI cannons |
| **3** | **`Dunpix Ultimate Weapon Customization System`** (`DUWepCustSys`) | `5.8` (Fab) | `468` / `3` | `79` (UI PNGs) | `473.84 MB` (`459.88 MB` content) | `100` | DataTable-driven 7-slot modular sci-fi weapon builder (`BP_FullWep`, `DT_*`, `S_6Slots`, `S_WepInfo`), dual-mask camo shader (`M_WepSkin`), VCoin unlock save (`BP_GameSave`) |
| **4** | **`Companion Component`** | `5.8` (Fab) | `399` / `3` | `0` | `166.92 MB` | `190` | 4-domain AI squad/pet system (`Humanoid`, `Ground`, `Flying`, `Swimming`), `12` companion modes, resource gather/deposit, carry/revive, mountable turret/minitank, radial UI |
| **5** | **`Replicated Grab System`** (`GrabSystem`) | `5.8` (Fab) | `61` / `1` | `0` | `52.35 MB` | `26` | Replicated physics pickup/manipulation (`AC_GrabSystem`, `BP_Master_Grab`), raycast zoom, axis-locked/auto rotation, snap sockets (`BP_Child_SnappableActor`), throw torque |
| **6** | **`AdventurerSInventoryKit`** | `4.27` | `287` / `1` | `7` | `108.50 MB` (`108.44 MB` content) | `165` | Action-RPG inventory, gear stats & perk engraving (`BP_InventoryComponent`, `BP_PlayerStatsComponent`, `DT_Weapons`), holstered/equipped sockets (`BP_AttachItem`), rarity loot RNG |
| **7** | **`Multipla4529c8cbccf6V8`** (`MAUT` Plugin) | `5.8.0` (`GameplayAbilities`) | `0` / `0` | `88` (`7` C++/CS/uplugin src + `43` Intermediate/generated + `38` Binaries/Resources) | `138.37 MB` (`52 KB` source, `139 MB` binaries/intermediate) | `2` C++ classes | **MAUT (`Demonrraz`)** minimal GAS C++ scaffolding plugin: `AMAUT_Character` (`IAbilitySystemInterface`) + `UMAUT_AttributeSet` (`26` replicated `FGameplayAttributeData` fields) |
| — | **Combined Total** | `4.27` / `5.8` | **`1,695` / `11`** | **`180`** | **`1,895.21 MB`** | **`672` + `2` C++** | — |

### Key Cross-Pack Findings
1. **Revealing `Multipla4529c8cbccf6V8` (`MAUT`):** Despite the obfuscated Fab Marketplace directory hash (`Multipla4529c8cbccf6V8`), inspecting `MAUT.uplugin` and `Source/MAUT/` reveals it is **not** a replication middleware or networking transport plugin—it is Demonrraz's **MAUT** GAS starter plugin (`~52 KB` of C++ across `7` files; `139 MB` is compiled `Binaries/` + `Intermediate/`). Foreplay's `foreplay-abilities` crate already **surpasses** `MAUT` cleanly and fixes concrete bugs in `UMAUT_AttributeSet::PostGameplayEffectExecute`.
2. **Immediate Wave 8 Coverage Already in Foreplay:** `Heroic Flight`'s core hover-to-supersonic kinematics and camera behaviors map directly onto `foreplay-physics::aerial_armor::AerialFlightController` + `foreplay-core::camera_rig`; `SliceMeshShootMatrixSlowB`'s blade-mode plane slicing is implemented in `foreplay-polyamour::mesh_slicer` (`slice_polymesh_by_plane`) atop `ops::knife_bisect`; `AdventurerSInventoryKit`'s core inventory/equipment/loot maps onto `foreplay-rpg`; and **`Dunpix`'s modular weapon customization is now implemented & upgraded in `foreplay-fps::attachments` (`MPL-2.0`)**.
3. **Zero Silent Blueprint/Plugin Debt:** Four targeted, clean-room additions remain for full Wave 8 parity across all seven packs: (a) deterministic per-group bullet-time (`TimeDilationController`) + Rapier `trimesh_convex` collider emission from `mesh_slicer` halves, (b) server-authoritative `PhysicsGrabController` with raycast anti-cheat bounds, (c) multi-domain `CompanionBrain` orders/gather/perch over `foreplay-ai`, and (d) RPG item upgrade-level scaling curves + perk sockets + holster socket hooks in `foreplay-rpg` / `foreplay-fps`.

---

## 2. Stage A — Deep Technical Audit of All 7 Wave 8 Packs

### 2.1 `Heroic Flight` (`MyProject/Content/HeroicFlight` — `297` `.uasset`, `2` `.umap`, `785.59 MB`)
- **Maps:** `Maps/ExampleMap.umap`, `Maps/OverviewMap.umap`.
- **Core Flight & Control Components (`Gameplay/Components/`):**
  - `AC_Flight` (`ActorComponent`, `63` functions): Manages flight state transitions (`OnTakeOff`, `OnLand`, `OnCrashLanding`, `IsTouchingFloor`), thrust & speed tiers (`GetFlightSpeed`, `GetCurrentFlySpeedIndex`, `RequestBoost`, `UltraBoost`, `Brake`, `BrakeForDurationLoop`, `StrafeForce`), directional orientation (`Update Orientation Based on Speed`, `WantToChangeDirection`, `StartRotationLock`, `ApplyRotationLock`), combat eye-lasers (`FireLasers`, `StopLasers`, `GetLaserRaycastSourceLocation`, `GetSoftLockTarget`, `LockTarget`, `UnlockTarget`), and Niagara/post-process feedback (`ManageCloudVFX`, `ManageTrails`, `ManageFloatingParticles`, `ManageRadialBlur`, `UpdateWindShieldPosition`, `Manage Crash VFX`).
  - `AC_FlightControl` (`ActorComponent`, `12` functions): Binds 10 Enhanced Input `InputAction`s (`IA_Move`, `IA_Fly`, `IA_FlyStrafe`, `IA_Boost`, `IA_Break`, `IA_FocusAim`, `IA_LaserFire`, `IA_LockTarget`, `IA_Camera_Look`, `IA_Emote`) via `IMC_BaseContext`.
  - `BP_ExampleCharacter` + `BP_ExampleController` + `GM_HeroicFlight`.
- **Modular Camera Behavior Stack (`Camera/`):**
  - `AC_CameraManager` (`23` functions) manages a prioritized behavior stack (`CB_Base`, `CB_Walk`, `CB_Flight`, `CB_LaserAim`, `CM_BoostTakeOff`) using `CameraData` (`ArmLength`, `ArmLocation`, `ArmSocketOffset`, `DesiredControlRotation`, `FOV`, `LagSpeed`, `PitchMin`, `PitchMax`).
  - `CB_Flight` (`12` functions) dynamically scales `MatchFOVToSpeed`, `GetCurrentSpeedLagTarget`, `UpdateCameraLagByAngle`, `ToggleCameraSideIfNeeded`, and applies `Turbulence` via `BP_RandomBlendManager` + `5` `CameraShakeBase` classes (`Boost`, `Crash`, `Laser`, `Slide`, `Turbulence`).
- **Animation & Control Rig (`Animations/`, `Demo/Mannequins/Rigs/`):**
  - `ABP_HeroicFlight` (`94` functions) + `AB_ExampleAnimationBlueprint` + `IN_ABPEventHandler` (`TriggerEvent`), `3` 2D `BlendSpace` (`BS_FlightMin`, `BS_FlightMax`, `BS_FlightMaxStrafe`), `5` 1D `BlendSpace` (`BS_Brake`, `BS_Brake_360`, `BS_SlowDown*`), `13` `AnimNotify`/`AnimNotifyState` (`ANS_Accelerate`, `ANS_Brake`, `ANS_InvertVelocity`, `ANS_LockOrientationToFlat`, `AN_TakeOff`, `AN_Boost`), `35` `AnimSequence`s, and `3` `ControlRigBlueprint`s (`CR_Mannequin_BasicFootIK`, `CR_Mannequin_Body`, `CR_Mannequin_Procedural`).
- **Environmental Combat & VFX (`Gameplay/Meteors/`, `VFX/`, `Tools/`):**
  - `BP_Meteor` & `BP_MeteorSpawnArea`: Periodic meteor spawn box with burning comet trail (`NS_CometTrail`), impact `NS_FloorShockwave` + `NS_MeteorExplosion`, and `M_FireDome` / `M_Shockwave_Distortion`.
  - `10` `NiagaraSystem`s (`NS_Lasers`, `NS_LaserImpact`, `NS_WindTrail`, `NS_WindShield`, `NS_FloatingParticles`, `NS_CrashLanding`), `M_CenterScreenRadialBlur`, `M_WindLines`, and Blueprint utility helpers (`BP_Cooldown`, `BP_FloatEase`, `BP_FloatInterpolation`, `BP_RandomBlendManager`, `FL_GlobalFunctions`).
- **Upstream Limitations:** Tightly coupled to UE `CharacterMovementComponent` (`MOVE_Flying`) with tick-driven Blueprint math, single-player `PlayerController` assumptions, and non-deterministic `BP_RandomBlendManager` turbulence.

---

### 2.2 `SliceMeshShootMatrixSlowB` (`UE 4.27` — `183` `.uasset`, `1` `.umap`, `6` config/uproject, `169.64 MB`)
- **Engine & Config (`Config/DefaultEngine.ini`, `SliceMeshShootMatrixSlowB.uproject`):**
  - Targets UE `4.27` with `ApexDestruction` enabled.
  - Explicitly sets `r.DefaultFeature.MotionBlur = False` because UE temporal motion blur creates severe ghosting artifacts during rapid slow-motion / katana camera sweeps.
  - Startup map: `/Game/Slice/Maps/Level_SLICE`.
- **Katana Mesh-Slicing Pipeline (`Content/Slice/Blueprints/`):**
  - `BP_Player` (`32` functions): Manages sword combo states (`Combo Counter`, `Attack Anim 1/2` -> `sword1_montage`, `sword_combo1_montage`), `Cancut RIGHT` directional blade plane alignment (`Katana Up Vector`), `Slices Per Cut` / `Max Slices` recursion cap, `Slice Force Radius`/`Strength`, camera zoom (`CAMERA_zoomIN`/`OUT`/`reset1`/`reset2`), and depth-of-field (`UPDATEDOF`).
  - `BP_blade` (`Plane`-backed slicer): Uses UE `ProceduralMeshComponent::SliceProceduralMesh` (`bCreateOtherHalf = true`, `BladeSliceMaterial` cap material, `bGenerateMirroredCollision` / `bCreateCollision`, `AddRadialImpulse`) on overlap with `BP_Slice_SM` (`MeshToSLice/`), `BP_SliceProjectile`, and `Bp_Enemy_AI`.
  - `Bp_Enemy_AI` + `BP_detached_SkelMesh`: Converts/swaps skeletal enemy pose (`SM_pose`) into a sliceable procedural mesh on lethal slash, spawns `BP_detached_SkelMesh` simulating physics halves with `A_Blood_Metal` / `A_JustMetal` audio cues.
- **Matrix Bullet-Time & Projectile Deflection:**
  - `BP_SlowTimeControl`: Implements `Enemy_AllSlowExceptPlayer` (`1 / Slow Time`) and `Enemy_BackToNormalTime` by iterating `GetAllActorsOfClass` and setting `CustomTimeDilation` on enemies/projectiles while leaving the player at `1.0×` real-time speed.
  - `BP_SliceProjectile` + `Bp_EnemyCannonAI` + `BT_Cannon`/`BT_Enemy`/`BB_Cannon` + `BP_FacePlayerService` + `BP_DestrMesh_SPawn`: AI turrets and riflemen fire physical slow-mo bullets (`ActivateBulletTrail`) that the player can bisect mid-air with the katana.
- **Upstream Limitations:**
  1. `GetAllActorsOfClass` linear scan on every slow-mo toggle scales poorly and misses newly spawned projectiles mid-bullet-time.
  2. UE4 `CustomTimeDilation` + `ProceduralMeshComponent::SliceProceduralMesh` are non-deterministic across clients (no rollback snapshots, breaks multiplayer sync) and stall the main thread on high-poly meshes.
  3. Relies on deprecated UE4 `ApexDestruction` (`SM_Sphere_DM`).

---

### 2.3 `Dunpix Ultimate Weapon Customization System` (`MyProject/Content/DUWepCustSys` — `468` `.uasset`, `3` `.umap`, `79` PNGs, `473.84 MB`)
- **Data-Driven Enum & DataTable Architecture (`BluePrints/Enum/`, `DataTables/`, `Structures/`):**
  - `20` `UserDefinedEnum`s: `E_PartType` (`Scope`, `Barrel`, `Trigger`, `Magazine`, `Hand Guard`, `Stock`, `Ammo` — 7 core modular slots), `E_Scope` (`1xScope`, `1.5xScope`, `3xScope`), `E_Barrel` (`Single`, `Scatter`), `E_Trigger` (`Single`, `Auto`, `Burst`, `Pulse`), `E_Mag` (`1Cap`, `6Cap`, `25Cap`), `E_HandGuard` (`Normal`, `Fire`, `Tesla`), `E_Stock` (`Standard`, `Moderate`, `Heavy`), `E_Ammo` (`Bullet`, `Beam`, `Rocket`), `E_WeaponStatsNames` (`DAMAGE`, `FIRE RATE`, `ACCURACY`, `RELOAD TIME`, `CLIP SIZE`, `RANGE`), plus `E_AllWeaponParts` (`33` entries) and `E_CustParts` (`21` entries).
  - `10` `DataTable`s (`DT_Ammo`, `DT_Barrel`, `DT_HandGuard`, `DT_Mag`, `DT_Scope`, `DT_Stock`, `DT_Trigger`, `DT_PartsPricing`, `DT_AssetsDirectories`, `dt_allWepParts`) keyed against `S_WepInfo` (`Damage`, `DmgSec`, `SecondsOfDmg`, `FireRate`, `Accuracy`, `Range`, `ReloadTime`, `ClipSize`, `BlastArea`, `IsHitScan?`, `SKM_Part`, `PartIcon`), `S_AllPartsData` (`SkeletalMeshPart`, `SKAdditionalPart`), and `S_AssetsDirectory`.
- **Weapon Assembly, Camo Shader & Progression (`Actors/Weapons/`, `UI/`, `Materials/`):**
  - `BP_FullWep` (`57` functions) + `BPFL_QQuickHelper` (`27` functions): Swaps skeletal part meshes (`STRSetWepBarrel`, `STRSetWepHandGuard`, `STRSetWepScope`, `STRSetWepMagazine`, `STRSetWepStock`, `STRSetWepTrigger`, `STRSetWepAmmo`), plays per-slot dissolve/highlight timelines (`DissolveEquipedPart`, `GlowSelectedPart`, `TL_*`), applies 2-channel masked weapon camo colors (`M_WepSkin`, `MF_ColorMaskLerp`, `S_WepColors` `MaskedColor1`/`MaskedColor2`), and synthesizes weapon totals via `CalculateWeaponStats` / `CalculateMaxWeaponStats`.
  - `15` `WidgetBlueprint`s (`WBP_WepCustSystem`, `WBP_6CustWepSlots` supporting 6 saved custom loadouts with profanity filter `CheckFoulWordsExistance` + randomize button, `WBP_WepProgressBars`, `WBP_StudioUI` + `Act_CameraCapture` icon baker, `WBP_DeveloperTools`), persisted via `BP_GameSave` (`PlayerVCoins`, `PlayerUnlockedParts`, `S_6Slots`, `S_Plr2IngameWeps`).
- **Upstream Gaps Solved in Foreplay (`foreplay-fps::attachments`):**
  1. Dunpix uses a **flat 7-slot struct (`S_6Slots`)** with no parent-child socket hierarchy (e.g., `Handguard` cannot dynamically unlock `Underbarrel` / `TacticalRail` sockets or cascade-detach children on removal).
  2. No compatibility tag constraints or Picatinny/M-LOK rail clearance checks (`RailCollision`).
  3. Lacks `Muzzle` suppression, recoil pitch/yaw split, ADS transition speed, sway damping, and ballistic penetration/velocity synthesis onto a fixed-tick procedural weapon rig.

---

### 2.4 `Companion Component` (`MyProject/Content/CompanionComponent` — `399` `.uasset`, `3` `.umap`, `166.92 MB`)
- **4-Domain Companion Taxonomy (`E_CompanionClass` & `Companions/`):**
  - **Humanoid (`BP_Companion_Humanoid_Base`, `158` functions):** `Female` & `Giant` variants (`DT_HumaniodCompanions`), carry/revive downed player (`StartCarry`, `SetupCompanionForCarry`, `StartRevive`, `HealPlayer`, `Anim Montage_RevivePlayer`), explore POIs (`BTTask_ExplorePOI`, `EQS_POI`), and maintain per-companion `InventoryItems` (`UI_CompanionInventory` drag-and-drop).
  - **Ground (`BP_Companion_Ground_Base`, `116` functions):** `ADHD_Fox_Poly` (`BP_Companion_Ground_GiantFox`), `BP_Companion_Ground_Base_MiniTank`, `BP_Companion_Ground_Base_Turret` (autonomous enemy scanning + rotating turret barrel firing `BP_Turret_Projectile`), and tameable wild companions (`BP_Companion_Wild_Ground_Base`).
  - **Flying (`BP_Companion_Flying_Base`, `112` functions):** `ADHD_Bird` (`BS_Fly`) and `BP_Companion_Flying_Plane`, featuring player shoulder/perch landing socket checks (`Check If Landing Socket Is Available`, `OnRep_CurrentLandingSocketName`, `DistractEnemyAI`).
  - **Swimming (`BP_Companion_Swimming_Base`, `100` functions):** `ADHD_Fish_Poly` aquatic companion reacting to `CheckPlayerIsSwimming`.
- **State Machines, AI & UI (`BP_CompanionComp`, `194` functions):**
  - `E_CompanionMode` (`12` modes): `Idle`, `Follow`, `Wander`, `Interacting`, `RoamNearPlayer`, `Wait`, `Possessed` (player can directly possess any companion!), `MoveTo`, `Gather`, `Land`, `Carry`, `Swimming`.
  - `E_Companion_BattleState` (`Neutral`, `Passive`, `Flee`, `Aggressive`) & `E_Companion_ResourceState` (`Gather`, `CollectDeposit`, `FindFood`, `FindWater`, `SearchFor`, `GatherDeposit`) interacting with `BP_ResourceComp` world nodes (`BP_GatherIndicator`, `BP_DepositIndicator`, `BP_Unlockable`).
  - Uses `8` `BehaviorTree`s, `6` `BlackboardData`s, `3` `EnvQuery` (`EQS_FindNearestEnemy`, `EQS_Flee`, `EQS_POI`), `NLP_Companion` `NavLinkProxy`, and `13` `WidgetBlueprint`s including `UI_RadialMenu` / `UI_RadialMenu_Companion_Humanoid`.
- **Upstream Limitations:** Massive Blueprint duplication across 4 base `Character` classes (`~100–194` functions each), polling-heavy `BehaviorTree`s + UE `DetourCrowdAIController`, and unvalidated client-to-server RPC command surfaces.

---

### 2.5 `Replicated Grab System` (`MyProject/Content/GrabSystem` — `61` `.uasset`, `1` `.umap`, `52.35 MB`)
- **Core Classes (`Blueprint/`):**
  - `AC_GrabSystem` (`ActorComponent`, `26` functions): Performs line traces (`UpdateTrace`, `Trace Lenght`) from player view, toggles crosshair (`BP_Grab_HUD`), replicates grab state (`InteractServer`, `EndInteractServer`, `ForceInteractServer`, `MasterGrabSetMulti`), and drives hold distance (`Zoom Out In`, `Controlling Zoom by Trace`, `Zoom Clamp Min/Max`, `Location Interp Speed`).
  - `BP_Master_Grab` (`15` functions) + child presets `BP_Child_CantPushActor` (`CanPush?`) & `BP_Child_SnappableActor` (`BI_GrabSystem::BuildingInfos` arrow snap markers): Physics-enabled replicated grabbable actors with `OverlapMaterialServer` (`M_Opacity` ghost/overlap preview), `Throw Power`, `Release Max Speed`, and `AddTorquePowerForThrow`.
  - **Structured Manipulation (`Structure/`):** `F_AutoRotation` (`IsEnable?`, `Pitch`, `Yaw`, `Roll`), `F_DisabledRotaitonAxes` (`CanculateOnlyRightVector`, `CanculateOnlyUpVector`), and `F_SpawnActorInfos` (runtime static mesh prop spawning with `MassInKG`, `LinearDamping`, `AngularDamping`, `MaterialInterface` array, `MustDestroyActor`).
- **Upstream Limitations / Multiplayer Exploits:** `AC_GrabSystem` computes `WorldLocOwningClient` on the owning client and pushes `WorldLocServer` / `AddRotationServer` directly to the server via `SetActorLocRotMulti`, lacking server-side range bounds, collision sweep validation, mass-torque momentum clamping, or rollback determinism.

---

### 2.6 `AdventurerSInventoryKit` (`UE 4.27` — `287` `.uasset`, `1` `.umap`, `7` extra files, `108.50 MB`)
- **Engine & Config (`Config/DefaultEngine.ini`, `DefaultInput.ini`):**
  - UE `4.27` with PhysX substep tuning (`MaxSubstepDeltaTime = 0.016667`, `MaxSubsteps = 6`) and `13` input bindings (`Inventory`, `Interact`, `EquipPrimaryWeapon`, `EquipSecondaryWeapon`, `EquipHeavyWeapon`, `SelectPrimaryWeapon`, `SelectSecondaryWeapon`, `SelectHeavyWeapon`, `NextItem`, `PauseMenu`, `QuickSave`, `QuickLoad`, `Sprint`).
- **Inventory, Gear Progression & Socket System (`Content/InventoryKit/Blueprints/`):**
  - `BP_InventoryComponent` + `BP_PlayerStatsComponent` + `BP_InventoryKitFL`: Manages categorized inventory grids (`Weapon`, `Armor`, `TradeGoods`, `QuestItems`, `Documents`), base character stats (`Struct_BaseStats`: `DefaultHealth`, `DefaultArmor`, `DefaultWarriorDamage`, `DefaultHunterDamage`, `DefaultAssassinDamage`), and live totals (`Struct_BasePlayerStats`).
  - **Weapon/Armor Upgrade & Perk Engraving:** `Struct_MasterWeaponInfo` (`BaseDamageByLevel` map, `UpgradeItemsByLevel`, `EngraveItemsByPerk`, `MontageSetup`) and `Struct_MasterArmorInfo` (`ArmorByLevel`, `UpgradeItemsByLevel`, `EngraveItemsByPerk`) paired with `Struct_PerkInfo` (`Enum_PerkTypes`) and `DT_Weapons` (`Axe1/2`, `DaggerCommon`, `DualDagger`, `SpartanSwordEpic/Legendary`, `Spear`, `SpearWShield`, `HeavyWeapon`).
  - **Equipped vs. Holstered Socket Switching:** `BP_AttachItem` + `Struct_GearMeshSetup` + `Struct_WeaponSocketInfo` (`EquippedSocket` vs `SecondaryUnqeuippedSocket`, `AttachEquippedWeaponToHand` / `AttachEquippedWeaponToBack`, triggered by `BP_EquipMontageNotify`).
  - **Loot, Lore & Save Slots:** `Struct_FullRandomItemSpawn` + `Struct_RandomItemSpawn` + `Struct_RarityChance` (`Enum_ItemRarity` weighted drops), `DT_Documents` (`13` readable lore entries), `BP_InventoryPawn` 3D character render preview (`Curve_InventoryPawnCamera`), and `Struct_SavedPlayerInfo`/`Level`/`SlotInfo` + `Enum_GameDifficulty`.
- **Upstream Limitations:** Blueprint `ForEachLoop` / `DataTable` lookups with GUID-suffixed struct fields (`BaseDamageByLevel_13_*`), single-player save structs without idempotency ledgers (`grant_once`), and no rollback snapshot/hash verification.

---

### 2.7 `Multipla4529c8cbccf6V8` — `MAUT` C++ Plugin (`MyProject/Plugins/Multipla4529c8cbccf6V8` — `138.37 MB`)
- **Plugin Identity (`MAUT.uplugin`, `Source/MAUT/MAUT.Build.cs`):**
  - `FriendlyName: "MAUT"`, created by `Demonrraz` (`2024/11/14`), targeting UE `5.8.0`, runtime module `MAUT` depending on `"Core"` and `"GameplayAbilities"`.
  - Of the `138.37 MB` directory footprint, **`~139 MB` (`99.96%`) is precompiled `Binaries/` (`62 MB`) and `Intermediate/` (`77 MB`)**, while actual source (`Source/MAUT/` + `MAUT.uplugin`) is just **`7` files (`52 KB`)**.
- **Inspected C++ Classes:**
  1. **`AMAUT_Character`** (`MAUT_Character.h`/`.cpp`, inherits `ACharacter, public IAbilitySystemInterface`):
     - Creates `MAUT_AbilitySystemComponent` (`UAbilitySystemComponent`) and `MAUT_AttributeSet` (`UMAUT_AttributeSet`) as subobjects directly on the character pawn.
     - Calls `InitAbilityActorInfo(this, this)` in `PossessedBy` (server) and `OnRep_PlayerState` (client).
  2. **`UMAUT_AttributeSet`** (`MAUT_AttributeSet.h`/`.cpp`, inherits `UAttributeSet`):
     - Declares **26** replicated `FGameplayAttributeData` attributes (`DOREPLIFETIME_CONDITION_NOTIFY(..., COND_None, REPNOTIFY_Always)`):
       - **Vitals & Pools:** `CrawlingHealth`, `MaxCrawlingHealth`, `Shield`, `MaxShield`, `Health`, `MaxHealth`, `Resource`, `MaxResource`, `MaximumHealth`, `MaximumResource`, `HealthRecovery`, `ResourceRecovery`
       - **RPG / Combat Stats:** `ClassAttribute`, `Vitality`, `AttackPower`, `IncreaseDamage`, `AttackSpeed`, `CriticalDamage`, `ArmorPenetration`, `Armor`, `Resilience`, `BlockDamage`, `MovementSpeed`, `CooldownReduction`, `Weight`, `CollectionRadius`
- **Concrete Code Bugs & Architectural Flaws Found in `Source/MAUT/`:**
  1. **Broken Self-Clamping in `PostGameplayEffectExecute` (`MAUT_AttributeSet.cpp` L37–146):** Every non-current attribute (`MaxShield`, `MaxCrawlingHealth`, `MaxHealth`, `MaxResource`, `AttackPower`, `Armor`, etc.) is clamped to `[0.0f, X.GetCurrentValue()]`—which clamps `BaseValue` down to `CurrentValue` (breaking permanent buffs vs temporary `GameplayEffect` modifiers) and performs **zero** proportional scaling (`AdjustAttributeForMaxChange`) when `MaxHealth` / `MaxShield` / `MaxResource` changes.
  2. **Broken Replication Macro (`MAUT_AttributeSet.h` L29–129):** All 26 `OnRep_*` handlers take `()` with no `OldValue` parameter and pass `Attr.GetCurrentValue()` as the old value into `GAMEPLAYATTRIBUTE_REPNOTIFY`, disabling Unreal GAS prediction rollback delta detection.
  3. **Duplicate Redundant Attributes:** Ships both `MaxHealth` and `MaximumHealth`, and both `MaxResource` and `MaximumResource`, inviting Blueprint binding divergence.
  4. **Pawn-Owned ASC Without Replication Mode:** Mounting `UAbilitySystemComponent` directly on `ACharacter` rather than `PlayerState` wipes ability state across pawn respawn, and never sets `EGameplayEffectReplicationMode::Mixed` or rollback snapshots.

---

## 3. Stage C — Foreplay Engine Mapping & Remaining Wave 8 Gaps

### 3.1 Clean-Room Mapping onto Existing & New Foreplay Crates (`MPL-2.0` Runtime)

| Wave 8 Pack / Subsystem | Foreplay Crate & Module | Current Status | Clean-Room Architecture & Upgrade Over UE Upstream |
|:---|:---|:---|:---|
| **`Heroic Flight`** (`AC_Flight`, `CB_Flight`, `CameraData`) | `foreplay-physics::aerial_armor` ([aerial_armor.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/aerial_armor.rs)) + `foreplay-core::camera_rig` ([camera_rig.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/camera_rig.rs)) | **Core Ready** | `AerialFlightController` (`FlightFeelSpec::heroic_superhero()`) handles hover-to-supersonic thrust, AoA lift/drag/stall polar, coordinated bank turns, transonic wave drag, and Mach `1.0` sonic-boom edge triggers; `SpringArm`, `TraumaShake`, and `LockOnController` replace `AC_CameraManager` + `CB_Flight` + `CameraShake_*` deterministically with `FeelSpecKnob` tuning. |
| **`Dunpix Weapon Customization`** (`DUWepCustSys`: `S_6Slots`, `S_WepInfo`, `BP_FullWep`) | **`foreplay-fps::attachments`** ([attachments.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-fps/src/attachments.rs)) + `weapon` + `ballistics` | **Implemented (Wave 8)** | Clean-room `WeaponBuild`, `AttachmentPart`, `AttachmentSlotKind` (10 slots), hierarchical `Handguard -> {Underbarrel, TacticalRail}` socket unlocking & cascade detach to `AttachmentInventory`, compatibility tags, millimeter `RailZone` / `RailOccupancy` clearance checking (`RailCollision`), and deterministic `CompiledWeaponStats` synthesis onto `ProceduralWeaponRig` + `ballistics::Projectile`. |
| **`Multipla4529c8cbccf6V8` (`MAUT` Plugin)** (`UMAUT_AttributeSet`, `AMAUT_Character`) | `foreplay-abilities` ([lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/lib.rs)) | **100% Surpassed** | `AttributeSet` + `AbilitySystemComponent` + `GameplayEffect` provide base/current modifier stacking, dynamic `bind_max_attribute_with_scaling` (fixing MAUT's self-clamping & missing proportional scaling), hierarchical `GameplayTagContainer`, rollback snapshots, and Bevy `0.20` ECS components—making MAUT redundant (`0` remaining gaps). |
| **`SliceMeshShootMatrixSlowB`** (`BP_blade`, `BP_Slice_SM`) | `foreplay-polyamour::mesh_slicer` ([mesh_slicer.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-polyamour/src/mesh_slicer.rs)) + `ops` ([ops.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-polyamour/src/ops.rs)) | **Watertight Slicer Ready** | `slice_polymesh_by_plane` (`SlicePlane`, `SliceOptions`) splits straddling faces into `(above, below)` halves with exact half-edge cut loops, planar-projected UV cap triangulation, semantic cap tags, and separation impulses—eliminating `ProceduralMeshComponent` CPU stalls. |
| **`AdventurerSInventoryKit`** (`BP_InventoryComponent`, `DT_AllItems`, `Struct_FullRandomItemSpawn`, `Struct_SavedPlayerInfo`) | `foreplay-rpg` ([inventory.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-rpg/src/inventory.rs), [loot.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-rpg/src/loot.rs), [save.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-rpg/src/save.rs)) | **Core Ready** | `Inventory`, `EquipmentSlots` (auto-binding GAS buffs & slotted abilities), `LootTable` (`SplitMix64`), `CraftingRegistry`, `QuestLog`, and `SaveLedger::grant_once` + `RpgSavePayload` already provide deterministic, anti-dupe RPG persistence. |
| **`Companion Component`** (AI perception, EQS, BTs, crowd steering) | `foreplay-ai` ([perception.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/perception.rs), [utility.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/utility.rs), [htn.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/htn.rs), [tactics.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/tactics.rs), [crowd.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/crowd.rs)) | **AI Substrate Ready** | `SensoryPerception` + `MemoryBank`, `UtilityBrain`, `HtnPlanner`, `CombatSlotAllocator`, and ORCA `CrowdAvoidance` replace polling Behavior Trees and `DetourCrowdAIController` with rollback-safe AI. |
| **`Replicated Grab System`** (network transport & physics joints) | `foreplay-physics` ([lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/lib.rs), [rapier_backend.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/rapier_backend.rs)) + `foreplay-net` ([lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-net/src/lib.rs)) | **Joint & Net Core Ready** | `SpringJoint3D`, `DistanceJoint3D`, Rapier `ImpulseJointSet`, and `CompactReplayFrame` + `relay.rs` provide the low-level physics joints and binary state replication channels. |

---

### 3.2 Explicit Remaining Wave 8 Gaps (Actionable Port Queue)

To complete 100% clean-room parity across all seven Wave 8 packs without duplicating existing crates:

1. **Gap 8A — `SliceMeshShootMatrixSlowB` Bullet-Time & Rapier Slice-Collider Bridge (`foreplay-core` + `foreplay-physics`, `MPL-2.0`):**
   - Add a deterministic **`TimeDilationController`** (per-faction/tag time scales so player stays at `1.0×` while tagged enemies/projectiles scale to `1/N`, integrated cleanly with fixed-tick accumulators and rollback snapshots—eliminating UE's `GetAllActorsOfClass` `CustomTimeDilation` desyncs).
   - Wire `foreplay-polyamour::mesh_slicer::slice_polymesh_by_plane` outputs into a runtime **`SliceableBody`** bridge in `foreplay-physics` that rebuilds `trimesh_convex` Rapier colliders for the two capped halves, applies its emitted separation impulses, and enforces a `max_slices_per_cut` budget.
2. **Gap 8B — `Replicated Grab System` Server-Authoritative `PhysicsGrabController` (`foreplay-physics`, `MPL-2.0`):**
   - Build a clean-room `PhysicsGrabController` on `PhysicsWorldState` / Rapier3D supporting raycast pickup, clamped zoom-along-ray (`zoom_min..=zoom_max`), `AutoRotation` / `DisabledRotationAxes` orientation lock, arrow-socket snap alignment, mass-capped throw impulse/torque, and **strict server-side range + collision sweep validation** (fixing `AC_GrabSystem`'s unvalidated client `WorldLocServer` exploit).
3. **Gap 8C — `Companion Component` Multi-Domain Squad Orders & Resource Loop (`foreplay-ai` + `foreplay-rpg`, `MPL-2.0`):**
   - Add a unified **`CompanionAgent`** / **`CompanionRoster`** layer atop `foreplay-ai` (`UtilityBrain` + `HtnPlanner`) + `foreplay-rpg::Inventory` covering `CompanionClass` (`Humanoid`, `Ground`, `Flying`, `Swimming`), the 12 `CompanionMode` orders (`Follow`, `Wait`, `Wander`, `MoveTo`, `Gather`, `Carry`, `Revive`, `Land`, `Possessed`), `BattleState` (`Neutral`/`Passive`/`Flee`/`Aggressive`), flying perch sockets, and deployable turret/mini-tank targeting.
4. **Gap 8D — `Heroic Flight` Eye-Laser & Meteor Bombardment Hooks (`foreplay-physics::aerial_armor` / `foreplay-fps`, `MPL-2.0`):**
   - Extend `AerialFlightController` telemetry / combat hooks with continuous raycast beam-heat impact events (`FireLasers`), speed-driven camera FOV/radial-blur normalized intensity (`0.0..=1.0`), and a deterministic `MeteorSpawner` (`SplitMix64` impact zone + shockwave impulse) for aerial sandbox demos.
5. **Gap 8E — `AdventurerSInventoryKit` Item Level Curves, Perk Engraving & Holster Sockets (`foreplay-rpg`, `MPL-2.0`):**
   - Extend `foreplay-rpg::ItemDef` / `EquipmentSlots` with level-indexed stat scaling tables (`BaseDamageByLevel` / `ArmorByLevel` + `UpgradeCost`), attachable `PerkSocket` engravings (`Enum_PerkTypes`), and `EquippedSocket` vs `HolsteredSocket` state toggling (`AttachToHand` / `AttachToBack`).
