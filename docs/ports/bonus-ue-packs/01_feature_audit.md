# Bonus UE 5.8 Packs (`ModernRPGBUNDLEV701`, `ProceduralCaves`, `SimpleMultiplayerSurvival`) — Stage A Feature & Architecture Audit

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)
> **Source UE Projects (Read-Only):**
> - `/Users/xmacbookm5/Documents/Unreal Projects/ModernRPGBUNDLEV701` -> [modern_rpg_extract.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/bonus-ue-packs/modern_rpg_extract.json)
> - `/Users/xmacbookm5/Documents/Unreal Projects/ProceduralCaves` -> [procedural_caves_extract.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/bonus-ue-packs/procedural_caves_extract.json)
> - `/Users/xmacbookm5/Documents/Unreal Projects/SimpleMultiplayerSurvival` -> [multiplayer_survival_extract.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/bonus-ue-packs/multiplayer_survival_extract.json)
> **Audit Policy:** Zero `.uasset` / `.umap` binary files copied into Foreplay. All runtime mappings strictly respect Foreplay's **`MPL-2.0`** runtime vs. **`GPL-3.0-only`** editor/tooling boundary (`AGENTS.md`).

---

## 1. Executive Summary & Disk Footprint Matrix

All three bonus packs target **Unreal Engine 5.8** (`EngineAssociation: "5.8"`), contain **zero C++ source files** (`has_cpp: false`), and contain **zero `DefaultGameplayTags.ini` entries** (relying on Blueprint ActorComponents, Enums, and DataTables instead of GAS). Across all three packs, **91.6% of total disk size (`2,573.49 MB` of `2,807.82 MB`)** is Tier-1 heavy media (textures, meshes, audio, animations) that stays out of Git.

| Project | UE Version | Enabled Plugins | Total Files | Total Size (MB) | Tier-0 Logic/Data (MB) | Tier-1 Heavy Media (MB) | Primary Genre / Role |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| **`ModernRPGBUNDLEV701`** | `5.8` | `OnlineSubsystemSteam`, `ApexDestruction`, `ChaosVehiclesPlugin`, `AnimationLocomotionLibrary`, `AnimationWarping` | 4,036 | 2,244.03 | 194.05 (8.6%) | 2,049.98 (91.4%) | Modern open-world action-RPG + tactical shooter + vehicles + survival |
| **`ProceduralCaves`** | `5.8` | None | 119 | 128.16 | 28.39 (22.2%) | 99.77 (77.8%) | Spline/curve-driven procedural cave tunnel & instanced-mesh generator |
| **`SimpleMultiplayerSurvival`** (`Dreamrise_SMSK`) | `5.8` | None | 337 | 435.63 | 11.89 (2.7%) | 423.74 (97.3%) | Lightweight replicated multiplayer survival, harvesting, crafting & zombie AI |
| **Combined Total** | `5.8` | 5 | **4,492** | **2,807.82** | **234.33 (8.3%)** | **2,573.49 (91.7%)** | — |

---

## 2. Per-Project Subsystem Audit

### 2.1 `ModernRPGBUNDLEV701` (4,036 files, 2,244.03 MB)
- **Content Breakdown:** `483` Blueprints (`133.20 MB`), `221` UI widgets (`48.95 MB`), `83` AI assets (`8.31 MB`), `62` DataTables/Curves (`0.68 MB`), `48` Input assets (`0.13 MB`), `3` Levels (`2.79 MB`), plus `1,000` Textures (`1,289.91 MB`), `695` Audio (`138.85 MB`), `506` Materials (`24.52 MB`), `261` Static Meshes (`101.50 MB`), `43` Skeletal Meshes (`204.71 MB`), `170` Animations (`90.37 MB`), and `55` VFX (`44.84 MB`).
- **Input & Physics Config:** 53 legacy action bindings (`Aim`, `Shoot`, `FireMode`, `Reload`, `Grenade`, `Melee`, `StealthKill`, `LeanLeft`/`LeanRight`, `HoldBreath`, `ToggleNightVision`, `ToggleShoulder`, `SwitchCamera`, `Flashlight`, `Laser`, `Building`, `Inventory`, `Journal`, `Map`, `FastSave`, `UseFood`/`UseWater`/`UseHeal`, `HandBrake`, `ControlChassis`, `EnableRadar`, `HeatTraps`, `UnguidedMissile`). Physics: `MaxSubstepDeltaTime = 0.016667`, `MaxSubsteps = 6`, `bSubstepping = False`.
- **Key Extracted Subsystems (from `logic_asset_sample`):**
  - **Vehicles & Machinery (`Cars/`, `ActorComponents/Machinery/`):** `BP_BaseCar`, `BP_MuscleCar`, `BP_SportCar`, `FC_Steering`, `AC_VehicleController`, `AC_VehicleHealth`/`Death`/`Hit`, `AC_ExitFromVehicle`, `AC_EnemiesDetector`, in-car `BP_Radio`/`DT_Radio` stations, and dashboard UI (`WB_Fuel`, `WB_Oil`, `WB_Speedometer`, `WB_Tachometer`).
  - **Tactical Shooter & Combat (`ActorComponents/Weapon/`, `DemoContent/LyraContent/`):** `AC_Weapon`, `AC_Aiming`, `AC_Reload`, `AC_HoldBreath`, `AC_HolsterWeapon`, `AC_WeaponBlock`, `AC_SpineRotation`, `AC_ArmorEquipment`, `AC_Grenades`, `AC_ShoulderSwitch`, `AC_ViewSwitch`, `DT_HitDegrees`/`E_HitDirection` directional hit reactions.
  - **AI & Tactical EQS (`General/Blueprints/AI/`):** `BP_MainAIController`, `BT_CloseCombat_AI`, `BT_Shooting_AI`, `BT_Stuned_AI`, `AC_FightHandler`, `AC_Suspicious`, `AC_AI_Stats_Helper`, cover/flank EQS (`EQS_FindCoverNearPlayer`, `EQS_SearchHide`, `EQS_LeftWalk`/`RightWalkPoint`), patrol points, and explosive barrels/mines/traps.
  - **Survival, Traversal & Open World (`ActorComponents/Character/`, `Areas/`):** `AC_Inventory`, `AC_Conditions`, `AC_Characteristics` + `DT_StaminaValues`, `AC_FallDamage` + `FC_FallDamage`, `AC_Swimming`, `AC_Parachute` + `AC_DistanceGround`, `AC_Minimap`, `AC_SavePlayerLocation`, `BP_TravelPoint`/`BP_TeleportationPoint`, and persistent save actors (`BP_SaveDoors`, `BP_SaveBarrels`, `BP_SaveMines`, `BP_SaveShooterAI`).

### 2.2 `ProceduralCaves` (119 files, 128.16 MB)
- **Content Breakdown:** `20` Blueprints (`2.69 MB`), `2` Levels (`25.19 MB`), `3` UI widgets (`0.51 MB`), `32` Materials (`0.40 MB`), `33` Static Meshes (`40.85 MB`), `27` Textures (`54.87 MB`).
- **Key Extracted Subsystems:**
  - **Runtime Cave Generator (`Cave_Blueprints/`):** `BP_ProceduralCave`, `BP_InGameCaveHandler`, `BP_UpdateOnTickExample`.
  - **Cross-Section Profile Curves (`Curves/`):** `BigMiddle`, `ClosedEnd`, `ExampleCurve`, `OneToFive`, `OneToSix`, `OneToThree` (1D radius/width profiles modulating tunnel cross-sections along a path).
  - **Parametric Instancing & Randomization (`Library_Blueprints/`, `Structs_Enums/`):** `BP_RandomizationLibrary`, `E_ApplicationMode`, `E_RotationModes`, `F_CustomCutoffSettings`, `F_CustomISMSettings` (Instanced Static Mesh rock/stalactite dressing), `F_CustomRotationSettings`, `F_CustomScaleSettings`, plus interactive spline/point editing (`WBP_PointController`).
- **Architectural Limitation:** Pure UE spline-mesh + ISM rock shell placement — lacks true volumetric overhang carving, destructive excavation, watertight underground traversal colliders, or LOD streaming.

### 2.3 `SimpleMultiplayerSurvival` (`Dreamrise_SMSK` — 337 files, 435.63 MB)
- **Content Breakdown:** `37` Blueprints (`5.06 MB`), `14` Enhanced Input assets (`IMC_Default` + 13 `IA_*`, `0.05 MB`), `9` UI widgets (`1.80 MB`), `4` AI assets (`0.10 MB`), `1` DataTable (`DT_SimpleInventorySystem_ItemData`, `0.02 MB`), `2` Levels (`4.86 MB`), plus `55` Textures (`246.14 MB`), `29` Static Meshes (`88.67 MB`), `36` Audio (`25.94 MB`), `31` Animations (`23.47 MB`), `5` Skeletal Meshes (`2.30 MB`).
- **Key Extracted Subsystems:**
  - **Multiplayer Survival Loop (`Dreamrise_SMSK/Blueprints/`):** `BP_SMSK_Gamemode`, `BP_SMSK_PlayerCharacter`, `BP_SMSK_PlayerController`, and 9 Blueprint Interfaces (`BPI_PlayerBase`, `BPI_PlayerMovement`, `BPI_PlayerStats`, `BPI_PlayerAnimation`, `BPI_InteractionSystem`, `BPI_Holdable`, `BPI_SimpleInventorySystem`, `BPI_AIInterface`, `BPI_PlayerUserInterface`).
  - **Inventory, Loot & Holdables:** `BPC_SimpleInventorySystem` + `BFL_SimpleInventorySystem` + `DT_SimpleInventorySystem_ItemData`, `BPC_SMSK_LootComponent`, `BP_LootBox`/`BP_LootItem`, and modular `BP_Holdable` hierarchy (`Food_Bread`, `MeleeWeapon_Hatchet`, `RangeWeapon_{AK47,Colt,Glock,M4}`, `BuildHammer_{Bench,Torch}`).
  - **Harvesting & Base Building:** `BP_Harvestable` / `BP_Harvestable_Stone`, `BP_Building_Base` / `Bench` / `Torch`, and recipe UI (`W_BuildingRecipe`, `W_BuildingRequirement`).
  - **Survival Horde AI:** `BP_ZombieAI`, `BP_ZombieSpawner`, `BT_Zombie`, `BB_Zombie`, `BTTask_FindRandomLocationInRadius`, `BTTAsk_CallAIAction`.

---

## 3. Mapping to Existing Foreplay Crates (`MPL-2.0` Runtime)

Every core mechanic across all three bonus packs maps cleanly onto Foreplay's existing **`MPL-2.0`** crates — replacing Blueprint VM overhead and unvalidated RPCs with deterministic, rollback-ready Rust ECS systems:

| Bonus Pack Subsystem | Source Pack(s) | Existing Foreplay Crate / Module | Clean-Room Mapping & Foreplay Advantage |
| :--- | :--- | :--- | :--- |
| **Inventory, Holdables, Loot Boxes & Crafting Recipes** (`AC_Inventory`, `BPC_SimpleInventorySystem`, `BPC_SMSK_LootComponent`, `W_BuildingRecipe`) | `ModernRPGBUNDLEV701`, `SimpleMultiplayerSurvival` | `foreplay-rpg` (`inventory`, `crafting`, `loot`, `save`) | Directly covered by `Inventory` (stack/weight limits, atomic transfers), `EquipmentSlots` (auto-binding GAS buffs/abilities), `CraftingRegistry` (station-tag gated atomic recipes), `LootTable` (`SplitMix64` seeded rolls), and `SaveLedger` (`grant_once` idempotency replacing `BP_SaveDoors`/`BP_SaveBarrels`). |
| **Vitals, Stamina, Conditions, Weapons & Combat States** (`AC_Characteristics`, `DT_StaminaValues`, `AC_Conditions`, `AC_Weapon`, `AC_ArmorEquipment`, `BPI_PlayerStats`) | `ModernRPGBUNDLEV701`, `SimpleMultiplayerSurvival` | `foreplay-abilities` (`AbilitySystemComponent`, `AttributeSet`, `GameplayEffect`, `EffectContainer`) | Replaces ad-hoc Blueprint components with unified hierarchical `GameplayTag`s, dynamic `MaxHealth`/`MaxStamina` proportional scaling, snapshotted `EffectSpec` damage executions, timed reload/melee/stealth-kill frame windows, and bit-exact rollback. |
| **AI Perception, Suspicion, Cover/Flank & Horde Spawners** (`AC_Suspicious`, `BT_Shooting_AI`, `EQS_FindCover*`, `BT_Zombie`) | `ModernRPGBUNDLEV701`, `SimpleMultiplayerSurvival` | `foreplay-ai` (`perception`, `utility`, `htn`, `crowd`, `blackboard`) | Replaces polling Blueprint BTs with event-driven `SensoryPerception` + `MemoryBank` (suspicion decay), `UtilityBrain` curve scoring (cover/flank/melee/ranged), `HtnPlanner`, and zero-alloc `CrowdAvoidance` (RVO2/ORCA) for zombie hordes. |
| **Multiplayer Replication, Lobbies & Authoritative Survival Sync** (`OnlineSubsystemSteam`, `BP_SMSK_Gamemode`, replicated stats/inventory/building) | `ModernRPGBUNDLEV701`, `SimpleMultiplayerSurvival` | `foreplay-net` (`CompactReplayFrame`, lockstep command queue, lobby/chat) + `foreplay-core::rollback` | Replaces fragile UE Blueprint replication with compact binary `CompactReplayFrame` streaming, deterministic timestamped command queues for harvest/build/craft actions, and server-authoritative anti-dupe validation. |
| **Procedural Caves, Profile Curves & Rock Dressing** (`BP_ProceduralCave`, `Curves/*`, `F_CustomISMSettings`) | `ProceduralCaves` | **SDF Cave Chunking** (`templates/tartarus-and-xtricky/tartarus_combat_sdf.json`, `foreplay-core::pcg`, `foreplay-physics::trimesh_convex`, `foreplay-render::meshlet`) | Upgrades static UE spline-shell caves into **Surface Nets 3D SDF chunks** (16 m chunks, 0.5 m LOD0 voxels, 2.5 ms/frame install budget, automatic Rapier trimesh colliders) while preserving `ProceduralCaves`'s 1D cross-section profile curves (`BigMiddle`, `ClosedEnd`) as radial SDF tunnel modulators + GPU-instanced speleothem scatter (`F_CustomISMSettings`). |
| **Vehicles, Parachute, Swimming & Lean/ADS** (`ChaosVehiclesPlugin`, `BP_BaseCar`, `AC_Parachute`, `AC_Swimming`, `LeanLeft/Right`) | `ModernRPGBUNDLEV701` | `foreplay-physics` (`rapier_backend`, `character_controller`) + `foreplay-render::water` | `BuoyancySolver` + `OceanWaveField` handle swimming natively; vehicle raycast suspension & tactical FPS lean/ADS/recoil are tracked in the Wave 5 Remaining Gaps list ([02_master_engine_capabilities.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/02_master_engine_capabilities.md)). |
