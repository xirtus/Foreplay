# Hyper Game Development Suite Core (GDSC) — Stage A Feature & Architecture Audit

> **Target UE Project:** `/Users/xmacbookm5/Documents/Unreal Projects/HyperGameDevSuiteCoreGDSC`  
> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Priority:** `#1 Priority UE Port`  
> **Audit Policy:** Zero `.uasset` files copied into Foreplay; 100% clean-room Rust / Bevy 0.20 / WGSL architecture; strict MPL-2.0 runtime vs. GPL-3.0-only tooling licensing boundary.

---

> This is the initial source inventory. The [runtime scorecard](parity.json) records each verified behavior and its remaining comparison work. The [play guide](play-guide.md) lists the current controls and acceptance runs.

## 1. Executive Summary & Project Metadata

| Field | Value |
| :--- | :--- |
| **Project Name** | `HyperGameDevSuiteCoreGDSC` (`Game Development Suite - Core`, v5.0) |
| **Unreal Engine Version** | **UE 5.8** (`EngineAssociation: "5.8"`, `FileVersion: 3`) |
| **Default Startup Map** | `/Game/Hyper/_Templates/GameDevelopmentSuite/Core/Maps/Menu/Map/Map_MainMenu_GDS-C` |
| **Default GameInstance** | `BP_GameInstance_Base` (online override: `BP_GameInstance_HOI`) |
| **Total Files on Disk** | **14,581 files** |
| **Total Disk Footprint** | **13.0 GB** (`Content/`: 11.0 GB, `Plugins/`: 1.6 GB, `Build/`: 9.5 MB, `Config/`: 488 KB) |
| **Top-Level `Source/`** | None (gameplay logic is Blueprint + DataTables in `Content/Hyper/`; native C++ lives in 7 custom plugins under `Plugins/`) |
| **Enabled Plugins (`.uproject`)** | **24 total** (17 Epic/UE engine plugins + **7 custom Hyper C++ plugins** with 638 C++/C# source files totaling 8.8 MB) |
| **Gameplay & Engine Subsystems** | **93 distinct subsystems** (**86** deduplicated `Content/Hyper/` + `Content/Hyper/Core/` modules + **7** custom C++ plugins) |
| **Gameplay Tags** | **2,211 total tags** (**2,136** across 53 `Config/Tags/*.ini` files + **75** in `DefaultGameplayTags.ini`) + **6** tag redirects |
| **Enhanced Input Assets** | **93 assets** (1 `IMC_Sandbox` + 92 `IA_*` Input Actions across 13 input domains) |
| **Levels / Maps (`.umap`)** | **71 total** (68 in `Content/Hyper/`, 3 in `Plugins/`), including 8 cooked template/save/lobby maps |

### Key Architectural Finding: Dual-Tier Asset Strategy
The disk audit proves why Foreplay's **Dual-Tier Asset Strategy** is decisive:
- **Tier 2 (Heavy Media + Prebuilt Binaries):** **~12.6 GB (97.0%)** of the UE project is textures (`7.5 GB`), motion-matching animations (`2.3 GB`), precompiled Windows `.pdb`/`.dll` plugin binaries (`1.5 GB`), meshes (`693.8 MB`), movies/MetaHumans (`169 MB`), audio/VFX/materials (`118.5 MB`), and World Partition actor files (`183.1 MB`). **None of this enters Foreplay's Git repository** — heavy media streams on-demand via Foreplay's asset catalog (`glTF 2.0` / `KTX2` / `Ogg` / procedural WGSL).
- **Tier 1 (Logic, Schemas, Tags, Input, C++ Source):** Only **~318 MB** in UE binary `.uasset`/`.ini`/`.cpp` form (`8.8 MB` C++ source, `7.8 MB` DataTables/Structs/Enums, `301 KB` `.ini` configs & tags, `134 KB` Enhanced Input, `167 MB` Blueprints, `67 MB` UI widgets). Re-architected as clean Rust ECS crates (`foreplay-abilities`, `foreplay-core`, `foreplay-physics`) + TOML/JSON schemas in `templates/hyper-rpg/`, **100% of Hyper's gameplay logic and data compresses to < 5 MB in Git** with zero Blueprint VM overhead and deterministic 60 Hz simulation.

---

## 2. Enabled Plugins & C++ Module Breakdown

### 2.1 Epic / Built-in UE 5.8 Plugins (17)
| Plugin | Role in Hyper | Foreplay Equivalent |
| :--- | :--- | :--- |
| `AnimationLocomotionLibrary` | Distance matching, orientation warping | `foreplay-core::ik_motion` + `anim_tree` |
| `MotionTrajectory` | Future/past trajectory prediction for Motion Matching | `foreplay-core::ik_motion::TrajectoryPredictor` |
| `MoverExamples` | UE 5.8 Mover 2.0 network-predicted movement | `foreplay-physics::character_controller` + `foreplay-core::rollback` |
| `GameplayInteractions` | SmartObject + StateTree contextual interactions | `foreplay-abilities::interaction` + `foreplay-core::navigation` |
| `CommonUI` | Cross-input (KB/M + XSX + PS5) UI routing & styles | `foreplay-core::ui_layout` + `egui` / game HUD runtime |
| `CurveExpression` | Curve-driven animation expressions | `foreplay-core::animation` |
| `FieldSystemPlugin` | Physics impulse/destruction fields | `foreplay-physics::rapier_backend` |
| `GameFeatures` | Modular feature loading (HyperAIStudio editor dep) | Cargo workspace features + `foreplay-ir` asset packs |
| `HairStrands` | Groom hair rendering (MetaHumans) | Tier 2 optional / `foreplay-render` strand shader |
| `NiagaraFluids` | GPU fluid simulation | `foreplay-render` WGSL compute particles |
| `OnlineSubsystemEOS` | Epic Online Services lobby/RTC/crossplay | `foreplay-net` EOS adapter trait |
| `SteamSockets` | Steam P2P / dedicated server sockets | `foreplay-net` Steam adapter trait |
| `WaveformEditor` | Audio waveform editing | `foreplay-audio::timeline` |
| `BlueprintFileUtils` | File I/O from Blueprints | `foreplay-platform` sandboxed VFS |
| `DrawDebugLibrary` | Debug shape/line drawing | `foreplay-render` debug gizmo batcher |
| `MeshModelingToolsetExp` / `GeometryScripting` | Editor procedural mesh tools | `foreplay-polyamour` (`HalfEdgeMesh` + `foreplay-core::pcg`) |

### 2.2 Custom Hyper C++ Plugins in `Plugins/` (7)
| Plugin | Version | Modules | C++ Source | Prebuilt Binaries | Core Capabilities |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`HyperFPS`** | 1.0.0 | `HyperFPSRuntime`, `HyperFPSAnimGraph`, `HyperFPSEditor` | 90 files (968.6 KB, 28 headers) | 52 files (**1.2 GB**) | Procedural FP aiming, weapon sway, recoil, arm IK solver (`HyperFPSArmSolver`), movement cycle, pose calibration, view-model profiles |
| **`HyperGlobalSaveSystemPlugin`** | 1.0.0 | `HyperGlobalSaveSystemPlugin`, `HyperSaveEditor` | 56 files (858.2 KB, 23 headers) | 5 files (4.7 MB) | Async save/load codec, object graph capture, actor identity & streaming/World Partition persistence, screenshot capture, restore participants |
| **`HyperOnlineIntegration`** | 1.0.0 | `HyperOnlineBootstrap`, `HyperOnlineIntegration`, `HyperOnlineSteam`, `HyperOnlineEOS`, `HyperOnlineIntegrationEditor` | 272 files (3.4 MB, 145 headers) | 8 files (158.6 MB) | Unified online provider abstraction (Steam, EOS, Null): auth, lobbies, matchmaking, cloud saves, achievements, commerce, voice chat RTC, host migration |
| **`HyperLoadingScreen`** | 1.0.0 | `HyperLoadingScreen` | 92 files (762.5 KB) | 4 files (74.9 MB) | Startup movies, animated emblem/artwork layouts, tip carousel, world pause protocol, loading task queue |
| **`HyperPSOPrecaching`** | 1.1.24 | `HyperPSOPrecaching`, `HyperPSOPrecachingEditor` | 80 files (570.3 KB, 34 headers) | 46 files (151.6 MB) | Shader/PSO precompilation, reference collector/preloader, compute warmup, World Partition smooth streaming profile, HLOD warmup |
| **`HyperInstanceOptimizer`** | 1.0.0 | `HyperInstanceOptimizer` (Editor) | 30 files (181.3 KB, 12 headers) | 2 files (784 KB) | Cook-time static mesh spatial batching into ISM/HISM with eligibility policy & inspectable reports |
| **`HyperAIStudioLite`** | 1.0.0 | `HyperAIStudioLite` (Editor) | 12 files (155.4 KB, 5 headers) | 2 files (790 KB) | Unreal MCP bridge for sharing selected assets/actors/Blueprint context with AI agents |

---

## 3. Disk Size & Asset Inventory Breakdown (Dual-Tier Strategy)

### 3.1 File Extension Distribution
| Extension | File Count | Total Size | Role |
| :--- | ---: | ---: | :--- |
| `.uasset` | 13,585 | 11.3 GB | UE binary assets (textures, anims, meshes, BPs, DataTables, UI) |
| `.pdb` | 23 | 1.5 GB | Windows debug symbols for custom Hyper plugins |
| `.dll` | 89 | 67.9 MB | Windows prebuilt plugin DLLs |
| `.mov` / `.mp4` | 12 | 76.8 MB | Startup / UI / loading screen videos |
| `.umap` | 71 | 32.4 MB | Levels & showcase maps |
| `.cpp` / `.h` / `.inl` / `.cs` | 639 | 6.9 MB | Custom Hyper plugin C++ & UnrealBuildTool source |
| `.ini` | 89 | 303.6 KB | Project settings + 53 modular GameplayTag registries |
| Other (`.log`, `.wav`, `.png`, `.bmp`, `.blend`, `.md`, `.uplugin`, etc.) | 73 | 18.8 MB | Logs, icons, docs, raw source assets |
| **TOTAL** | **14,581** | **13.0 GB** | |

### 3.2 Dual-Tier Asset Classification
| Tier | Category | Files | Disk Size | % of Total | Foreplay Migration Policy |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Tier 2 (Heavy)** | Textures (`T_*`, `HDR_*`, `LUT_*`) | 1,785 | **7.5 GB** | 57.66% | External CDN / on-demand `KTX2` streaming; procedural WGSL fallbacks |
| **Tier 2 (Heavy)** | Animations & Motion Matching (`Locomotion/`) | 2,436 | **2.3 GB** | 17.48% | External `glTF` anim packs + procedural IK/motion synthesis in `foreplay-core` |
| **Tier 2 (Heavy)** | Plugin Prebuilt Binaries (`.pdb`/`.dll`) | 119 | **1.5 GB** | 11.86% | Discarded (compiled natively via `cargo` for macOS/Linux/Win/Web/SexOS) |
| **Tier 2 (Heavy)** | Meshes & PhysicsAssets (`SM_`/`SK_`/`SKM_`) | 575 | **693.8 MB** | 5.21% | External `glTF 2.0` + `foreplay-render::meshlet` + `foreplay-polyamour` |
| **Tier 2 (Heavy)** | Other Heavy Assets (`>=500 KB`), MetaHumans, Movies, VFX, Audio, Materials | 1,495 | **567.8 MB** | 4.37% | External media packs + WGSL shaders + `foreplay-audio` (`Ogg`/`Opus`) |
| **Tier 2 (World)** | World Partition External Actors/Objects | 4,154 | **183.1 MB** | 1.37% | Replaced by `.fscn` chunked spatial streaming (`foreplay-ir`) |
| **Tier 1 (Logic)** | Blueprints, Components, Interfaces, AnimBPs | 895 | **167.4 MB** | 1.26% | Clean-room Rust ECS systems (`foreplay-abilities`, `foreplay-core`, `foreplay-physics`) |
| **Tier 1 (Logic)** | UI Widgets (`WBP_` / CommonUI) | 290 | **66.8 MB** | 0.50% | Data-driven HUD/menu layouts in `foreplay-core::ui_layout` + `templates/hyper-rpg/` |
| **Tier 1 (Logic)** | Other Logic/Data Assets (`<500 KB`) & Maps (`.umap`) | 1,143 | **108.6 MB** | 0.81% | Canonical `.fscn` scenes & prefab registries in `foreplay-ir` |
| **Tier 1 (Data)** | Plugin C++ Source (`.h`/`.cpp`/`.cs`) | 638 | **8.8 MB** | 0.07% | Behavioral specification reference for Rust ports |
| **Tier 1 (Data)** | DataTables, DataAssets, Structs, Enums, Curves | 814 | **7.8 MB** | 0.06% | Typed Rust structs + TOML/JSON tables in `templates/hyper-rpg/data/` |
| **Tier 1 (Data)** | Config, Gameplay Tags (`.ini`) & Enhanced Input (`IA_`/`IMC_`) | 167 | **435.6 KB** | 0.00% | `GameplayTagRegistry` + `InputActionMap` TOML in `foreplay-abilities` / `foreplay-ir` |

### 3.3 Top Content Folders by Size
- `Content/Hyper/ResourcePack`: **5.9 GB** (3,077 files — `Tileable_Materials` 2.0 GB, `Weapons` 1.4 GB, `Props` 627.9 MB, `Structures` 254.1 MB, `Tools` 155.8 MB, `Sounds` 22.6 MB, `UI_Elements` 14.1 MB)
- `Content/Hyper/Locomotion`: **4.7 GB** (3,500 files — GASP Motion Matching pose search databases, traversal, locomotion animations, character visuals)
- `Content/__ExternalActors__` + `__ExternalObjects__`: **195.4 MB** (4,154 files)
- `Content/MetaHumans` + `Movies` + `Splash`: **111.5 MB**
- **All remaining 63 gameplay logic folders in `Content/Hyper/` combined:** **~400 MB** (`UI` 69.4 MB, `Dialogue` 50.0 MB, `DayNightCycle` 41.1 MB, `Core` 35.7 MB, `Inventory` 27.8 MB, `Equipment_Manager` 27.6 MB, `MainMenu` 23.4 MB, `CombatSystem` 17.5 MB, `MapSystem` 13.9 MB, `Attribute_System` 12.6 MB, etc.)

---

## 4. 100% Zero-Gap Subsystem Inventory (93 Subsystems across 14 Domains)

Every single folder in `Content/Hyper/` (65 folders) and `Content/Hyper/Core/` (75 folders) — deduplicated to **86 gameplay/framework subsystems** (44 shared + 5 renamed Core/Top pairs + 12 top-only + 25 core-only, excluding scaffolding `Core`, `_Foundations`, `_Templates`, `ResourcePack`) — plus all **7 custom C++ plugins** is accounted for below.

### Domain 1: Locomotion, Traversal, First-Person & Physics (7 Subsystems)
1. **`Locomotion`** (`Core/Locomotion`, `Hyper/Locomotion`, `LI_Locomotion.umap`) — GASP Motion Matching + UE 5.8 Mover 2.0 (`AC_CH_Extended_Movement_Abstract`), walk/jog/sprint/crouch/dodge/jump/traverse/mantle/jetpack/strafe/twin-stick.
2. **`FirstPerson`** (`Core/FirstPerson`, `Hyper/FirstPerson`, `LI_FirstPerson.umap`) — FP/TP camera switch (`AC_CH_FirstPersonCamera`), FP equipment visualizer & weapon rig profiles (`DA_FPSRig`, `DA_AK_47`, `DA_Bow`, `DA_DualMelee`, `DA_Shotgun`, `DA_Pistol`, `DA_Grenade`).
3. **`HyperFPS` (C++ Plugin)** — Procedural weapon sway, recoil, arm IK (`HyperFPSArmSolver`), movement cycle bob, ADS pose calibration.
4. **`SwimmingSystem`** (`Core/SwimmingSystem`, `Hyper/SwimmingSystem`, `LI_Swimming.umap`) — Water volume detection, surface/underwater transitions, vertical swim/dive, oxygen drain (`AC_CH_Swimming_Mover` / `CMC`).
5. **`Ragdoll`** (`Core/Ragdoll`, `Hyper/Ragdoll`, `LI_Ragdoll.umap`) — Full/partial physics ragdoll, capsule tracking, physics-to-animation get-up blend (`AC_CH_Ragdoll_Mover`, `IA_GetupFromRagdoll`).
6. **`MountSystem`** (`Core/MountSystem`) — Mount/dismount state & rider attachment framework.
7. **`Teleport`** (`Hyper/Teleport`) — Instant/targeted actor teleportation (`IA_TeleportToTarget`).

### Domain 2: Abilities, Attributes, Health & Status Effects (5 Subsystems)
8. **`AbilitySystem`** (`Core/AbilitySystem`) — Tag-driven active/passive abilities (`AC_PC_AbilityManager_Abstract`, `BP_Ability_Abstract`), 98 ability/target tags, cast stages (`F_Ability_CastingStages`), cooldowns, damage curves, AOE/Beam/LineTrace/Projectile delivery (`E_Ability_Type`, `E_Ability_CastType`, `E_Ability_TargetType`).
9. **`Attribute_System`** (`Core/Attribute_System`, `Hyper/Attribute_System`, `LI_Attributes.umap`) — Non-persistent vitals (`Health`, `Stamina`, `Mana`, `Magic`, `Energy`, `Food`, `Hydration`, `Oxygen`, `Shield`, `Weight`) + persistent stats/multipliers (`140` tags), `BP_State_Effect_Abstract` buffs/debuffs (`DT_Status_Effects`, `DT_Attribute_State_Effects`), skill scaling curves (`PDA_SkillAttributeScaling`), floating hit/damage text (`F_DamageTextInfo`), revive & death behaviors.
10. **`ActorHealth`** (`Core/ActorHealth`, `Hyper/ActorHealth`, `LI_ActorHealth.umap`) — Lightweight standalone health/damage component for destructible props/world actors.
11. **`Level_Manager`** (`Core/Level_Manager`, `Hyper/Level_Manager`, `LI_Levels.umap`) — XP, character leveling, skill points, milestones (`32` tags).
12. **`ClassSelection`** (`Core/ClassSelection`) — 12 RPG character classes (`Barbarian`, `Cleric`, `Engineer`, `Healer`, `Hunter`, `Mage`, `Ranger`, `Rogue`, `Shaman`, `Thief`, `Warrior`, `Witch`).

### Domain 3: Combat, Equipment, Attachments & Targeting (6 Subsystems)
13. **`CombatSystem`** (`Hyper/CombatSystem`, `LI_Combat_Framework_Actions.umap`) — Melee combos, dual-wield, ranged ballistics, recoil/spread, ammo, reload, throwables (grenades, flashbangs, sticking spears), additive hit reactions.
14. **`DefenseSystem`** (`Hyper/DefenseSystem`) — Blocking, parrying, damage mitigation, moving/spline targets.
15. **`Equipment_Manager`** (`Core/Equipment_Manager`, `Hyper/Equipment_Manager`, `LI_Equipment.umap`) — Typed equipment slots (`E_Equipment_Slots`), leader-pose skeletal sync (`AC_CH_LeaderPose_Abstract`), character previewer, fire modes (`E_FireMode`), surface impact pools (`F_SurfaceImpactPool`), screen-shake & hitstop/time-dilation (`DA_Time_Dilation_OnKill`).
16. **`AttachmentSystem`** (`Core/AttachmentSystem`) — Modular weapon attachments (37 attachment tags: sights/scopes, magazines, suppressors, muzzle brakes, foregrips, stocks, tactical lights/lasers) with visual/audio overrides.
17. **`LoadoutManager`** (`Core/LoadoutManager`) — Saved equipment/ability loadout presets (`4` tags).
18. **`TargetLocking`** (`Core/TargetLocking`, `Hyper/TargetLocking`) — Soft/hard target lock-on camera & reticle tracking (`AC_CH_Target_Locking`).

### Domain 4: Inventory, Items, Crafting, Vendors & Economy (7 Subsystems)
19. **`Inventory`** (`Core/Inventory`, `Hyper/Inventory`, `LI_InventoryCraftingHotbarLootChestVendor.umap`) — Slot/weight-bounded inventories (`Player`, `NPC`, `Storage`, `Vendor`, `CraftingStations`), hotbar (`IA_Hotbar_00..09`), loot chests, pickups, item splitting/stacking/transferring, 40 `ItemAction.*` tags, 654 `Items.*` tags.
20. **`ItemAllocator`** (`Core/ItemAllocator`, `Hyper/ItemAllocator`) — Loot tables, procedural item distribution & spawn allocation.
21. **`Rarity`** (`Core/Rarity`) — 6 item rarity tiers (`None`, `Common`, `Uncommon`, `Rare`, `Epic`, `Legendary`) with tooltip color mapping.
22. **`Crafting`** (`Core/Crafting`, `Hyper/Crafting`, `LI_Crafting.umap`) — Recipe-driven crafting (`DT_CraftingRecipes`, `37` recipe tags, `43` crafting station tags), batch crafting (`1/5/10/All/Custom`), station proximity & unlock requirements.
23. **`Vendor`** (`Core/Vendor`, `Hyper/Vendor`, `LI_Vendors.umap`) — Buy/sell merchant inventory, currency validation, vendor interest filtering, batch trades.
24. **`InspectionSystem`** (`Core/InspectionSystem`) — 3D rotate/zoom item inspection mode (`Character State.MovementBlocked.Inspection`).
25. **`UnlockSystem`** (`Core/UnlockSystem`) — Blueprint/recipe/tech/factory research unlock progression (`20` `Factory.*` tags).

### Domain 5: Quests, Dialogue, Narrative & Knowledge (7 Subsystems)
26. **`QuestManager`** (`Core/QuestManager`, `Hyper/QuestManager`, `LI_Quests.umap`) — Solo & shared multiplayer quests (`AC_GS_SharedQuestManager_Abstract`), multi-stage/objective directors, prerequisites, fail conditions, fast-travel hooks, map/status markers (`110` tags).
27. **`DialogueSystem` / `Dialogue`** (`Core/DialogueSystem`, `Hyper/Dialogue`, `LI_Dialogue.umap`) — Branching DataTable dialogues (`DT_Dialogues`, `206` tags + `49` predefined dialogues), conditional options, sentence resolvers, camera transitions, skip modes, voice & subtitle manager (`AC_PC_Subtitle_Manager_Abstract`).
28. **`World_Dialogue`** (`Core/World_Dialogue`, `LI_WorldDialogue.umap`) — Ambient/diegetic 3D bark & proximity NPC dialogue without camera lock.
29. **`VisualNovelSystem`** (`Core/VisualNovelSystem`, `Hyper/VisualNovelSystem`) — Portrait/expression visual-novel presentation layer atop Dialogue.
30. **`NarrativeOrchestrator`** (`Core/NarrativeOrchestrator`) — High-level story beat / chapter pacing (`10` tags).
31. **`DatabankSystem`** (`Core/DatabankSystem`) — Codex/lore/bestiary entries (`26` tags).
32. **`Guide_System` / `GuideSystem`** (`Core/Guide_System`, `Hyper/GuideSystem`, `LI_Guide.umap`) — Contextual tutorial & onboarding guides (`27` tags).

### Domain 6: AI, NPCs, Companions, Perception & Factions (6 Subsystems)
33. **`AI`** (`Hyper/AI`, `LI_BasicAI.umap`) — Example AI controllers, StateTree/BehaviorTree setups, shooter AI (`8` tags).
34. **`NPCBehaviorSystem`** (`Core/NPCBehaviorSystem`, `Hyper/NPCBehaviorSystem`) — Daily routines, patrol loops, SmartObject slot reservations, melee/ranged combat strategies (`151` `NPC.*` tags + `21` `NPCBehavior.*` tags).
35. **`CompanionSystem`** (`Core/CompanionSystem`) — Recruitable/commandable AI allies (`33` tags).
36. **`Perception`** (`Core/Perception`, `Hyper/Perception`) — Sight/hearing senses, stealth escalation/de-escalation (holstering vs. equipping weapon, stealing), alert states (`15` tags).
37. **`TeamAffiliation`** (`Hyper/TeamAffiliation`, `LI_TeamAffiliation.umap`) — Faction/team hostility matrix (`Player`, `Enemy`, `Order`, `Chaos`, `Balance`, `Group_01..10`) + reputation (`11` tags).
38. **`Memory`** (`Core/Memory`, `Hyper/Memory`, `LI_Memory.umap`) — Persistent NPC/world event memory store (`29` tags).

### Domain 7: Interaction, Lockpicking & World Activities (8 Subsystems)
39. **`Interaction`** (`Core/Interaction`, `Hyper/Interaction`, `LI_Interaction.umap`) — Unified trace-based interaction (`ECC_GameTraceChannel1`), interfaces for `Interact`, `Hold`, `Toggle`, `Grab`, `CanInteract`, cycling overlapping prompts.
40. **`LockSystem`** (`Core/LockSystem`, `Hyper/LockSystem`) — Key/tag/security-level locked doors & containers.
41. **`LockpickSystem`** (`Core/LockpickSystem`) — Interactive lockpicking minigame (`IA_Rotate_Pick`, `IA_EngageLock`, `IA_Cancel_LockPicking`).
42. **`BuildingSystem`** (`Core/BuildingSystem`, `Hyper/BuildingSystem`) — Ghost placement, grid/surface snapping, spline placement, elevation/rotation, radial menu, repair/upgrade/destroy (`6` tags, `11` input actions).
43. **`Environment_Building`** (`Hyper/Environment_Building`) — Structural world-building pieces & placement helpers.
44. **`FarmingSystem`** (`Core/FarmingSystem`) — Crop planting, growth timers, harvesting.
45. **`Fishing`** (`Core/Fishing`) — Cast/bite/reel fishing activity (`Character State.MovementBlocked.Fishing`).
46. **`TreeCutting`** (`Hyper/TreeCutting`) — Harvestable trees, felling & log-carrying state (`Character State.Carrying Logs`).

### Domain 8: World, Time, Weather, Maps & Navigation (9 Subsystems)
47. **`TimeManager`** (`Core/TimeManager`, `Hyper/TimeManager`) — Calendar (months/days/seasons), game clock, time scaling.
48. **`DayNightCycle`** (`Core/DayNightCycle`, `Hyper/DayNightCycle`) — Sun/moon/sky progression driven by `TimeManager` & seasonal daylight curves.
49. **`WeatherManager` / `WeatherSystem`** (`Core/WeatherManager`, `Hyper/WeatherSystem`) — Biome-driven weather transitions (`Clear`, `PartlyCloudy`, `Cloudy`, `Overcast`, `Foggy`, `LightRain`, `Rainy`, `Blizzard`, `HailStorm`, `SandStorm`).
50. **`MapSystem`** (`Core/MapSystem`, `Hyper/MapSystem`, `LI_MapAndTravel.umap`) — World map, minimap, compass, fog-of-war discovery, zoom layers, NPC/quest markers, world beacons, fast travel.
51. **`MapManagement`** (`Core/MapManagement`) — Level loading, travel & map registry helpers.
52. **`LevelInstanceManager`** (`Hyper/LevelInstanceManager`, `LI_Level_Instance_Manager.umap`) — Dynamic level-instance streaming & village/interior swaps.
53. **`RegionManager`** (`Hyper/RegionManager`) — Named world regions/biomes & enter/exit triggers (`29` `Area.*` tags).
54. **`PowerManagment`** (`Core/PowerManagment`) — Base/factory electrical power grid state.
55. **`MeshToActorSwapSystem`** (`Core/MeshToActorSwapSystem`) — Proximity/interaction swap of cheap instanced foliage/props into full interactive actors (`ECC_GameTraceChannel3`).

### Domain 9: UI, HUD, CommonUI, Prompts & Audio/VFX Feedback (9 Subsystems)
56. **`UI`** (`Core/UI`, `Hyper/UI`, `LI_HUDAndMenus.umap`) — 290 `WBP_` widgets, CommonUI input router, platform controller icon packs (KB/M, XSX, PS5), Inter font, localization, circular progress bar materials.
57. **`MainMenu`** (`Core/MainMenu`, `Hyper/MainMenu`, `LI_MainMenuReference.umap`) — Title screen, settings (`68` `GameSettings.*` tags), save slot picker, lobby entry.
58. **`Information_Prompt`** (`Core/Information_Prompt`, `Hyper/Information_Prompt`, `LI_Information.umap`) — Toast banners, announcements (`29` tags), floating world info bubbles.
59. **`InputPromptRenderer`** (`Core/InputPromptRenderer`, `Hyper/InputPromptRenderer`, `LI_InputPrompt.umap`) — Dynamic key/gamepad glyph rendering for active input device.
60. **`Outliner_System`** (`Core/Outliner_System`, `Hyper/Outliner_System`, `LI_Outliner.umap`) — Post-process highlight outlines for interactables/targets/allies.
61. **`PingSystem`** (`Core/PingSystem`, `Hyper/PingSystem`, `LI_Ping.umap`) — Co-op 3D world pings & radial ping wheel (`5` tags).
62. **`FootstepSystem`** (`Core/FootstepSystem`, `Hyper/FootstepSystem`, `LI_Footsteps.umap`) — Surface-aware audio/VFX footsteps across all 13 `PhysicalSurfaces` + `14` `Foley.Event.*` tags.
63. **`BackgroundMusicSystem`** (`Core/BackgroundMusicSystem`) — Dynamic ambient/combat BGM playback.
64. **`HyperLoadingScreen` (C++ Plugin)** — Async loading screen overlays, startup movies, tip carousel, world pause protocol.

### Domain 10: Save, Respawn & Persistence (4 Subsystems)
65. **`Save`** (`Core/Save`, `Hyper/Save`, `LI_Save.umap`, `Map_Save_WorldPartition.umap`) — Blueprint save managers, save slots, death-screen options, `BPI_Saveable_Actor`/`Component`.
66. **`HyperGlobalSaveSystemPlugin` (C++ Plugin)** — Native binary/codec object-graph serializer, async write pipeline, World Partition actor persistence, save thumbnails.
67. **`Respawn`** (`Core/Respawn`, `Hyper/Respawn`, `LI_Respawn.umap`) — Player death, respawn timers, spawn point selection.
68. **`RespawnActorManager`** (`Core/RespawnActorManager`, `Hyper/RespawnActorManager`) — Timed world pickup/enemy/resource node respawning.

### Domain 11: Multiplayer, Sessions, Players, Chat & Guilds (7 Subsystems)
69. **`OnlineMultiplayerFramework`** (`Core/OnlineMultiplayerFramework`, `Hyper/OnlineMultiplayerFramework`, `Map_OMF_Lobby_HOI.umap`) — Full multiplayer lobby, host/join flow, game environment templates.
70. **`HyperOnlineIntegration` (C++ Plugin)** — Steam + EOS + Null provider abstraction, lobbies, matchmaking, RTC voice, achievements, cloud saves, host migration.
71. **`SessionManager`** (`Core/SessionManager`, `Hyper/SessionManager`, `LI_OMF_Session_Manager.umap`) — Game mode presets (`Co-op`, `Survival`, `MMO`, `BattleRoyale`, `CaptureTheFlag`, `Domination`), host type, region, session state.
72. **`PlayerManager`** (`Core/PlayerManager`, `Hyper/PlayerManager`, `LI_OMF_Player_Manager.umap`) — Player roster, parties, invites, team assignment, scoring/scoreboard (`PDA_ScoreLabelMap`), kick/permissions (`5` tags).
73. **`ReplicationSubSystem`** (`Core/ReplicationSubSystem`, `Hyper/ReplicationSubSystem`, `LI_Replication.umap`) — Reusable Blueprint/component replication helpers.
74. **`ChatSystem`** (`Core/ChatSystem`, `Hyper/ChatSystem`) — Text chat, slash commands, autocomplete (`IA_FocusChat`, `IA_AutoComplete`), push-to-talk voice (`IA_PushToTalk`).
75. **`GuildManager`** (`Core/GuildManager`) — Player clans/guilds & membership persistence.

### Domain 12: Events, Sequences, Avatars, Tag Mapping & Core Utilities (11 Subsystems)
76. **`EventTrigger` / `EventManager`** (`Core/EventTrigger`, `Hyper/EventManager`, `LI_Event_Manager.umap`) — Global decoupled event bus (`84` `Event Triggers.*` tags).
77. **`SequenceManager`** (`Core/SequenceManager`, `Hyper/SequenceManager`, `LI_Sequences.umap`) — Level Sequence / cutscene playback & skip coordination.
78. **`AvatarContext`** (`Core/AvatarContext`, `Hyper/AvatarContext`, `LI_AvatarContext.umap`) — Character visual/avatar context & appearance state.
79. **`GameModeSystem`** (`Core/GameModeSystem`) — Mode-specific rulesets (`11` `GameType.*` tags, `Wave`, `Scorestreak`).
80. **`SelectionFlow`** (`Core/SelectionFlow`) — Reusable multi-step selection flow (character/class/loadout/map).
81. **`GameplayTags`** (`Core/GameplayTags`, `Hyper/GameplayTags`) — Core GameplayTag helper library & container queries.
82. **`TagMapper`** (`Hyper/TagMapper`) — Tag-to-asset, tag-to-icon, and tag-to-display-name lookup registries.
83. **`Generic`** (`Core/Generic`, `Hyper/Generic`) — Base `BP_GameInstance_Base`, common math/array/actor utility libraries.
84. **`ActorIdentifier`** (`Core/ActorIdentifier`) — Stable GUID/tag identity for cross-system actor references & save persistence.
85. **`Console_Command_Manager`** (`Core/Console_Command_Manager`) — Runtime debug/cheat console command router (`1` `Commands` tag).
86. **`GameVersion`** (`Core/GameVersion`) — Build version metadata & save/network compatibility check.

### Domain 13: Performance, Pooling, Instancing & Streaming Optimization (6 Subsystems)
87. **`ObjectPool` / `ObjectPooler`** (`Core/ObjectPool`, `Hyper/ObjectPooler`, `LI_Pooling.umap`) — Reusable actor/projectile/VFX pool to avoid runtime `SpawnActor` hitching.
88. **`PeriodicPlayerDistanceChecker`** (`Core/PeriodicPlayerDistanceChecker`, `Hyper/PeriodicPlayerDistanceChecker`) — Throttled distance-culling tick manager.
89. **`PlayerProximity`** (`Core/PlayerProximity`, `Hyper/PlayerProximity`, `LI_Distance.umap`) — Proximity enter/exit spatial triggers for LOD/activation.
90. **`Performance`** (`Hyper/Performance`, `LI_Precache.umap`) — Runtime PSO precache & performance benchmark showcase.
91. **`HyperPSOPrecaching` (C++ Plugin)** — Automatic shader/PSO warmup, reference preloader, smooth World Partition streaming & HLOD warmup.
92. **`HyperInstanceOptimizer` (C++ Plugin)** — Non-destructive cook-time static mesh spatial instancing (ISM/HISM).

### Domain 14: AI Agent & Editor Tooling (1 Subsystem)
93. **`HyperAIStudioLite` (C++ Plugin)** — Unreal MCP context bridge for AI agents (superseded natively by Foreplay's `foreplay-harness` JSON-RPC/MCP server).

---

## 5. Extracted Configuration, Gameplay Tags, Input Actions & Engine Defaults

### 5.1 Gameplay Tag Taxonomy (2,211 Total Tags + 6 Redirects)
Extracted directly from `Config/DefaultGameplayTags.ini` (`75` tags, `6` redirects, `NumBitsForContainerSize=12`, `NetIndexFirstBitSegment=16`) and all `53` modular `Config/Tags/*.ini` files (`2,136` tags):

| Top-Level Root | Tag Count | Source File(s) | Representative Sub-Hierarchy |
| :--- | ---: | :--- | :--- |
| `Items` | 654 | `Tags_Items.ini` + `DefaultGameplayTags.ini` (37 attachments) | `Items.Equipment.Melee.*`, `Items.Attachment.*`, `Items.Structure.Transport.*`, consumables, resources |
| `Dialogue` + `PredefinedDialogues` | 255 | `Tags_DialogueManager.ini` (206), `Tags_PredefinedDialogues.ini` (49) | Branching dialogue nodes, speaker states, bark presets |
| `NPC` + `NPCBehavior` + `Shooter Ai` | 180 | `Tags_NPC_ID.ini` (42), `Tags_NPC_Targets.ini` (44), `Tags_NPC_StateTree.ini` (34), `Tags_NPC_Tasks.ini` (31), `Tags_NPCBehavior.ini` (21), `Tags_AIShooter.ini` (8) | `NPCBehavior.CombatStrategy.Melee.*`, `Ranged.*`, `EnterAlert`, `EnterCombat`, `SmartObjects.SlotEvent` |
| `Attribute` + `State Effect` + `Perks` + `Misc Attributes` | 144 | `Tags_AttributeManager.ini` (140), `Tags_ItemAttributes.ini` (4) | `Attribute.Non-Persistent.Character.{Health,Stamina,Mana,Magic,Energy,Food,Hydration,Oxygen,Shield,Weight}`, `Attribute.Persistent.Character.*`, `Attribute.Persistent.Combat.Crosshair.*`, `State Effect.*`, `Perks.*` |
| `Quest` + `GameDevelopmentSuite` + `BlackTide` | 113 | `Tags_QuestManager.ini` (110), `Tags_BlackTide.ini` (3) | Main/side quest IDs, objective stages, showcase quests |
| `Ability` + `Target` + `Abilities` + `GameplayCue` | 101 | `Tags_AbilityManager.ini` (98), `DefaultGameplayTags.ini` (3) | `Ability.Active.{Fireball,Blink,Charge,Chain Lightning,Frost Nova,Grappling Hook,Healing Rain,Heavy Strike,Life Drain,...}`, `Target.*`, `Abilities.{ContextualAnim,MoveTo}` |
| `Event Triggers` | 84 | `Tags_EventTriggers.ini` | Global gameplay event bus channels |
| `CraftingStations` + `Recipe` + `Factory` | 100 | `Tags_CraftingStations.ini` (43), `Tags_Recipes.ini` (37), `Tags_FactoryResearch.ini` (20) | Station types, craftable recipes, research tiers |
| `GameSettings` | 68 | `Tags_GameSettings.ini` | Graphics, audio, input, gameplay & session settings keys |
| `ItemAction` + `InventoryTypes` + `Equipment*` + `Rarity` + `Loadout` | 69 | `Tags_ItemActions.ini` (40), `Tags_EquipmentConfigs.ini` (9), `Tags_Rarity.ini` (7), `Tags_InventoryTypes.ini` (6), `Tags_Loadout.ini` (4), `Tags_Equipment.ini` (3) | `ItemAction.{Consume,Craft,Drop,Equip,Inspect,Repair,Split,Trade,Transfer,Unequip,Use}`, `Rarity.{Common..Legendary}` |
| `Companion` + `Skill` + `Milestones` + `Class` | 77 | `Tags_Companion.ini` (33), `Tags_LevelManager.ini` (32), `Tags_Classes.ini` (12) | 12 RPG classes, skill tree nodes, companion orders |
| `Announcement` + `Memories` + `Area` + `Guides` + `Databank` | 140 | `Tags_Announcements.ini` (29), `Tags_Memory.ini` (29), `Tags_Regions.ini` (29), `Tags_Guides.ini` (27), `Tags_Databank.ini` (26) | World regions, lore codex, tutorials, NPC memories |
| `Character State` + `Emote` + `Foley` + `MotionMatching` | 59 | `Tags_CharacterStates.ini` (21), `Tags_Emotes.ini` (17), `DefaultGameplayTags.ini` (21) | `Character State.{Dead,Dodging,Flying.Jetpack,Invincible,Ragdolling,Swimming,MovementBlocked.*}`, `Foley.Event.*`, `MotionMatching.*` |
| `Perception` + `Team Affiliation` + `Reputation` + `Permissions` + `TrapEffect` | 50 | `Tags_Perception.ini` (15), `Tags_TeamAffiliation.ini` (15), `Tags_Reputation.ini` (11), `Tags_Permissions.ini` (5), `Tags_TrapEffect.ini` (4) | Stealth escalation, 15 factions, trap CC (`Slow`, `Stunned`, `Rooted`, `Hang`) |
| `Scorestreak` + `GameType` + `NarrativeOrchestrator` + `BuildingSystem` + `Pings` + `SmartObject` + `StateTree` + `SecuritySystem` + Misc | 61 | Remaining 11 `Tags_*.ini` + `DefaultGameplayTags.ini` | Building actions, pings, wave/scorestreak, smart object types |

### 5.2 Enhanced Input Actions (1 IMC + 92 `IA_*` Assets) & `DefaultInput.ini`
- **Input Runtime:** `EnhancedPlayerInput` + `EnhancedInputComponent` (`bEnableInputModeFiltering=True`), `CommonUI` action router (`UI.Action.Escape` -> `Escape` / `Gamepad_Special_Right`, `UIActionProcessingPriority=10000`, gamepad analog cursor accel `1500` / max speed `2200` / deadzone `0.25` / hover slowdown `0.40`).
- **Axis Defaults (`DefaultInput.ini`):** Gamepad sticks deadzone `0.25`, sensitivity `1.0`; Mouse sensitivity `0.07`, `bEnableMouseSmoothing=True`, `bCaptureMouseOnLaunch=True`, `DoubleClickTime=0.20s`, `FOVScale=0.01111`.
- **Supported Controller Profiles (`DefaultGame.ini`):** `MouseAndKeyboard`, `Gamepad_XSX`, `Gamepad_PS5` (with thrashing protection: limit `30` switches per `3.0s`, cooldown `1.0s`).
- **All 92 Input Actions by Domain (`IMC_Sandbox`):**
  - **GASP Locomotion (16):** `IA_Move`, `IA_Move_WorldSpace`, `IA_Look`, `IA_Look_Gamepad`, `IA_Jump`, `IA_Crouch`, `IA_Sprint`, `IA_Walk`, `IA_Strafe`, `IA_Traverse`, `IA_Aim`, `IA_Interact`, `IA_TwinStick_AimDirection`, `IA_TeleportToTarget`, `IA_NextPawn`, `IA_NextVisualOverride`
  - **Extended Movement (12):** `IA_MoveForward`, `IA_MoveBackward`, `IA_MoveLeft`, `IA_MoveRight`, `IA_Turn`, `IA_LookUp`, `IA_Jump`, `IA_Crouch`, `IA_Sprint`, `IA_Walk`, `IA_Dodge`, `IA_Toggle_Jetpack`
  - **Swimming & Ragdoll (4):** `IA_Dive`, `IA_SwimVerticalUp`, `IA_SwimVerticalDown`, `IA_GetupFromRagdoll`
  - **Camera (5):** `IA_FirstPerson_ThirdPerson_Switch`, `IA_ShoulderCamera_Switch`, `IA_RearCamera`, `IA_ThirdPerson_Camera_ZoomIn`, `IA_ThirdPerson_Camera_ZoomOut`
  - **Combat (6):** `IA_Aiming`, `IA_Defend`, `IA_Lock_Target`, `IA_Reload`, `IA_Sheath`, `IA_Toggle_FireMode`
  - **Interaction (6):** `IA_TryInteract`, `IA_Primary_Action`, `IA_Secondary_Action`, `IA_Cycle_Forward`, `IA_Cycle_Backward`, `IA_Left_Control`
  - **Inventory & Hotbar (14):** `IA_Hotbar_00`..`IA_Hotbar_09`, `IA_OpenClose_OpenInventory`, `IA_DropItem`, `IA_PrimaryItemAction`, `IA_SecondaryItemAction`
  - **Building (11):** `IA_SpawnBuildable`, `IA_StopBuildMode`, `IA_AddSplinePoint`, `IA_ElevateGhost`, `IA_ElevateGhostDown`, `IA_RotateGhostUp`, `IA_RotateGhostDown`, `IA_OverrideToNoSnapping`, `IA_TryRepair`, `IA_OpenRadialMenu`, `IA_CloseRadialMenu`
  - **Dialogue (3):** `IA_NextDialogue`, `IA_HoldDialogue`, `IA_Skip`
  - **Lockpicking (3):** `IA_Rotate_Pick`, `IA_EngageLock`, `IA_Cancel_LockPicking`
  - **World Map & Minimap (5):** `IA_OpenCloseMap`, `IA_MapZoomIn`, `IA_MapZoomOut`, `IA_MiniMapZoomIn`, `IA_MiniMapZoomOut`
  - **Multiplayer, Chat, Ping & UI (7):** `IA_FocusChat`, `IA_AutoComplete`, `IA_PushToTalk`, `IA_Ping`, `IA_OpenPingRadialMenu`, `IA_OpenClose_Scoreboard`, `IA_OpenClose_InGameMenu`

### 5.3 Physics, Networking & Rendering Defaults (`DefaultEngine.ini` / `DefaultNetworkPrediction.ini`)
- **7 Custom Collision Channels:** `Interaction` (Trace), `Damageable` (Object), `MeshToActor_Swap` (Object), `Projectile` (Object), `MapElement` (Object), `Buildable` (Trace), `Traversable` (Trace).
- **13 Physical Surfaces:** `Grass`, `Rock`, `Wood`, `Water`, `Sand`, `Snow`, `Cloth`, `Concrete`, `Glass`, `Flesh`, `Frozen`, `Organic`, `Metal`.
- **Network & Simulation (`DefaultNetworkPrediction.ini` + `DefaultGame.ini`):** `FixedTickFrameRate=60` Hz, `bForceEngineFixTickForcePhysics=True`, `SimulatedProxyNetworkLOD=Interpolated`, `100ms` interpolation buffer, `TotalNetBandwidth=200000`, `MaxDynamicBandwidth=40000`, Steam port `7777` / query `27015`, EOS lobby RTC + host migration enabled.
- **UE 5.8 Rendering Profile:** Nanite (`r.Nanite.ProjectEnabled=1`, `r.Nanite.Foliage=True`), Lumen GI & Reflections with Hardware Ray Tracing (`r.DynamicGlobalIlluminationMethod=1`, `r.ReflectionMethod=1`, `r.Lumen.HardwareRayTracing=True`), Virtual Shadow Maps (`r.Shadow.Virtual.Enable=1`), TSR (`r.AntiAliasingMethod=4`), Motion Blur disabled, PSO Precaching + Niagara `DelayActivation` on pipeline compile.
- **8 Cooked Maps (`DefaultGame.ini`):** `Map_MainMenu_GDS-C`, `Map_GDS-C`, `Map_GDS-C_Showcase`, `Map_OMF_Lobby_HOI`, `LI_Save`, `LI_Save_Workshop`, `Map_Save_Cave_Blockout`, `Map_Save_WorldPartition`.

---

## 6. Legacy UE Pattern -> Better Foreplay Rust / Bevy 0.20 / WGSL Design

All runtime crates remain strictly **`MPL-2.0`**; editor/tooling crates remain **`GPL-3.0-only`**.

| Hyper UE 5.8 Pattern | Pain Points in UE | Better Foreplay Rust / Bevy 0.20 / WGSL Architecture | Target Foreplay Crate(s) |
| :--- | :--- | :--- | :--- |
| **53 `Config/Tags/*.ini` + `FGameplayTagContainer` (`2,211` tags)** | String/FName hashing, GC overhead, Blueprint redirector fragility | Compile-time/startup interned **`TagId(u32)`** + hierarchical **`TagBitSet`** (bitset ancestor matching in O(1) CPU instructions) loaded from TOML/JSON with schema validation | **`foreplay-abilities`** *(new MPL-2.0)* + `foreplay-ir` |
| **`Core/AbilitySystem` + `Core/Attribute_System` (`BP_Ability_Abstract`, `AC_CH_Attribute_Manager_Abstract`, `DT_Status_Effects`)** | Heavy UObject ActorComponents, Blueprint VM tick cost, manual replication boilerplate | Pure Bevy 0.20 ECS components: `AttributeSet` (dense `SmallVec`/flat array of `(TagId, BaseValue, CurrentValue)`), `StateEffect` stack with deterministic duration/tick modifiers, `AbilitySpec` + `CastStageStateMachine` (Instant/Channeled/CastTime -> Projectile/Beam/LineTrace/AOE) | **`foreplay-abilities`** *(MPL-2.0)* |
| **`Core/Inventory` + `Equipment_Manager` + `AttachmentSystem` + `Crafting` + `Vendor` + `Rarity`** | Deep Blueprint inheritance (`AC_Inventory_Abstract`), nested `F_*` USTRUCTs, fragile DataTable string keys | Strongly-typed **`ItemDefId(u32)`** catalog in `foreplay-ir::catalog`, ECS `InventoryContainer` (slot + weight constraints, stack/split/transfer commands), `EquipmentSlots` with attachment modifier graph, deterministic `RecipeBook` & `VendorLedger` | **`foreplay-abilities`** *(MPL-2.0)* + `foreplay-ir` |
| **`Core/QuestManager` + `DialogueSystem` + `World_Dialogue` + `NarrativeOrchestrator` + `Databank` + `Memory`** | Massive `DT_Dialogues` + Blueprint objective directors, hard to diff/test | Declarative RON/JSON **Quest DAG** & **Dialogue Graph** with tag-predicate conditions (`TagQuery`), `WorldMemory` key-value store, `QuestJournal` ECS resource with shared co-op sync, `proptest` reachability verification | **`foreplay-abilities`** *(MPL-2.0)* + `templates/hyper-rpg/` |
| **`Locomotion` (GASP 4.7 GB) + `Swimming` + `Ragdoll` + `HyperFPS` (C++ 1.2 GB binaries)** | 4.7 GB pose-search DB + 1.2 GB Windows PDBs + Mover 2.0/CMC split | Unified **60 Hz fixed-tick Rapier3D** `CharacterController` (`foreplay-physics`) with 7 named `CollisionGroups` & 13 `PhysicalSurface` IDs, state machine (`Grounded`/`Crouch`/`Dodge`/`Mantle`/`Swim`/`Jetpack`/`Ragdoll`), procedural **Rust `FirstPersonRig`** (spring-damper sway, recoil, bob, 2-bone analytical arm IK in `foreplay-core::ik_motion`) | `foreplay-physics` + `foreplay-core` *(MPL-2.0)* |
| **`CombatSystem` + `DefenseSystem` + `TargetLocking`** | Blueprint hitboxes + `DA_Time_Dilation_OnKill` + ad-hoc trace channels | Deterministic hitscan/ballistic/melee sweep queries against `Damageable`/`Projectile` Rapier layers, `ParryWindow` / `HitstopClock` ECS resource, `TargetLock` frustum+distance scorer | `foreplay-physics` + **`foreplay-abilities`** *(MPL-2.0)* |
| **`AI` + `NPCBehaviorSystem` + `Perception` + `TeamAffiliation` + `CompanionSystem`** | Heavy StateTree + EQS + PerceptionComponent per-tick overhead | Bevy ECS **Utility/Behavior Tree** + `SmartObjectSlot` spatial registry, `FactionMatrix` bitmask (`TeamId`), batched sight/hearing `PerceptionSystem` over `foreplay-core::navigation` NavMesh | `foreplay-core` + **`foreplay-abilities`** *(MPL-2.0)* |
| **`Interaction` + `Lockpick` + `BuildingSystem` + `Farming` + `Fishing` + `TreeCutting`** | 5 separate Blueprint interfaces (`BPI_Interact/Hold/Toggle/Grab/CanInteract`) | Single `Interactable` component + `InteractionMode` enum (`Tap`/`Hold`/`Toggle`/`Grab`), grid/spline `BuildGhost` validator on `Buildable` channel, `MeshToActorSwap` spatial promotion | `foreplay-physics` + **`foreplay-abilities`** *(MPL-2.0)* |
| **`TimeManager` + `DayNightCycle` + `WeatherManager` + `MapSystem` + `RegionManager`** | Blueprint tick updates + UMG layered map textures | Deterministic `WorldClock` + `BiomeWeatherStateMachine` driving `foreplay-render::pbr_gi` sky/sun/fog uniforms directly in WGSL; `WorldMapRegistry` + fog-of-war bitgrid + fast-travel beacons | `foreplay-core` + `foreplay-render` *(MPL-2.0)* |
| **`HyperGlobalSaveSystemPlugin` + `Save` + `Respawn`** | Complex UObject graph reflection + World Partition actor serialization | Zero-boilerplate **`serde` + versioned binary/JSON** snapshot of `ActorId(Uuid)` + `Saveable` ECS components (`foreplay-ir::fscn` delta format) with async background write & atomic rename | `foreplay-ir` + **`foreplay-abilities`** *(MPL-2.0)* |
| **`HyperOnlineIntegration` + `SessionManager` + `PlayerManager` + `ReplicationSubSystem` + `ChatSystem`** | 272 C++ files wrapping Steam/EOS/Null + Blueprint replication wrappers | Trait-based `OnlineProvider` (`Local`/`Steam`/`EOS`) in `foreplay-net`, Bevy ECS delta-compressed replication + 60 Hz rollback (`foreplay-core::rollback`), built-in lobby/party/scoreboard/chat | `foreplay-net` + `foreplay-core` *(MPL-2.0)* |
| **`HyperPSOPrecaching` + `HyperInstanceOptimizer` + Nanite/Lumen/VSM** | Runtime DX12/Vulkan PSO stutter requiring 80-file precache plugin + cook-time ISM tool | **Pre-compiled WGSL pipelines** (`wgpu 30`) eliminate PSO stutter by design; GPU-driven indirect instancing + `foreplay-render::meshlet` + `gpu_gi_compute` / `wavefront_restir` replace Nanite/Lumen/HISM natively | `foreplay-render` *(MPL-2.0)* |
| **`UI` (290 WBP / CommonUI) + `MainMenu` + `InputPromptRenderer` + `Outliner` + `HyperLoadingScreen`** | 69 MB binary UMG widgets + Slate/CommonUI boilerplate | Data-driven `foreplay-core::ui_layout` + `cosmic-text` + dynamic KB/M/XSX/PS5 glyph atlas + WGSL jump-flood/sobel `Outliner` pass + zero-stall async scene loader | `foreplay-core` + `foreplay-render` + `foreplay-editor` |
| **`FootstepSystem` + `BackgroundMusicSystem` + `Dialogue` Voice** | MetaSounds + ResonanceAudio | Surface-indexed `PhysicalSurface -> AudioBank` lookup in `foreplay-audio::spatial3d` + layered adaptive BGM in `foreplay-audio::timeline` | `foreplay-audio` *(MPL-2.0)* |
| **`HyperAIStudioLite` (Unreal MCP)** | External plugin bridging Unreal Editor to MCP | Native **`foreplay-harness`** JSON-RPC/MCP server reading/writing `foreplay-ir` directly via `EditorCommand` | `foreplay-harness` *(GPL-3.0-only)* |

---

## 7. Prioritized Stage B Implementation Wave Checklist (Zero-Gap Parity Gates)

All waves follow `AGENTS.md` RustPorts discipline (`[semantic]` vs. `[mechanical]`, zero silent `todo!()` on commit, MPL-2.0 runtime boundary enforced in `Cargo.toml`).

| Wave | Tag | Target Crate(s) | Scope & Deliverables | Zero-Gap Parity & Verifier Gate |
| :--- | :--- | :--- | :--- | :--- |
| **B0: Foundation — Tags, Input, Collision & IR Schemas** | `[semantic]` | `foreplay-abilities` *(new MPL-2.0)*, `foreplay-ir`, `foreplay-physics` | 1. Scaffold `crates/foreplay-abilities` (`license = "MPL-2.0"`).<br>2. Implement `GameplayTagRegistry` + `TagBitSet` + import all **2,211** Hyper tags & 6 redirects as TOML/JSON schema.<br>3. Define all **92** `InputAction` IDs + KB/M/XSX/PS5 binding profiles in `foreplay-ir`.<br>4. Register all **7** custom collision layers & **13** physical surfaces in `foreplay-physics`. | `cargo test -p foreplay-abilities -p foreplay-physics`; `proptest` verifying 100% of 2,211 tags round-trip, ancestor bitmask queries match string prefix semantics, and zero GPL deps in runtime crates. |
| **B1: Attributes, Status Effects, Abilities & Combat Core** | `[semantic]` | `foreplay-abilities`, `foreplay-physics` | 1. `AttributeSet` (all 10 non-persistent vitals + persistent multipliers + curves).<br>2. `StateEffect` buff/debuff/DOT/HOT stack + `ActorHealth` + `LevelManager` + 12 `ClassSelection` presets.<br>3. `AbilitySystem` (cast stages, cooldowns, cost, Projectile/Beam/LineTrace/AOE) covering all 98 ability tags.<br>4. `CombatSystem` (melee, ranged, recoil/spread, ammo, reload, throwables) + `DefenseSystem` (block/parry) + `TargetLocking`. | Deterministic 60 Hz simulation unit & `proptest` state-machine suite in `foreplay-verifier`: no NaN/underflow on vitals, cooldown/cost atomicity, hitstop/parry determinism. |
| **B2: Inventory, Equipment, Attachments, Crafting & Economy** | `[semantic]` | `foreplay-abilities`, `foreplay-ir` | 1. `InventoryContainer` (5 types, slot/weight limits, hotbar 0–9, split/stack/transfer, 40 `ItemAction`s, 6 `Rarity` tiers).<br>2. `EquipmentManager` + `AttachmentSystem` (37 attachment modifiers) + `LoadoutManager` + `ItemAllocator` loot tables.<br>3. `Crafting` (recipes, batch craft, stations) + `Vendor` (buy/sell/currency) + `UnlockSystem` + `InspectionSystem`. | `proptest` conservation-of-items invariant (split/merge/transfer/trade/craft never dupes or loses items); 100% of 654 `Items.*` tags load cleanly. |
| **B3: Locomotion, First-Person Rig (`HyperFPS`), Swimming & Ragdoll** | `[semantic]` | `foreplay-physics`, `foreplay-core` | 1. 60 Hz Rapier3D `ExtendedCharacterController` (walk/sprint/crouch/dodge/jump/traverse/jetpack/swim/mount/teleport).<br>2. Clean-room Rust port of `HyperFPS` (`FirstPersonRig`: procedural sway, recoil, movement bob, ADS pose blend, 2-bone arm IK in `foreplay-core::ik_motion`).<br>3. `Ragdoll` active-ragdoll & get-up transition + `FootstepSystem` across all 13 physical surfaces (`foreplay-audio`). | Deterministic replay test (`foreplay-core::rollback`): identical input tape produces bit-exact transform & velocity over 3,600 ticks (60s). |
| **B4: Quests, Dialogue, AI/NPCs, Interaction & World Systems** | `[mechanical]` + `[semantic]` | `foreplay-abilities`, `foreplay-core`, `foreplay-render` | 1. `QuestManager` (solo + co-op shared), `DialogueSystem` + `World_Dialogue` + `VisualNovel` + `NarrativeOrchestrator` + `Databank` + `Memory` + `GuideSystem`.<br>2. `NPCBehaviorSystem` + `Perception` (sight/hearing/stealth) + `TeamAffiliation` (15 factions) + `CompanionSystem`.<br>3. `Interaction` (`Tap`/`Hold`/`Toggle`/`Grab`) + `LockSystem`/`Lockpick` + `BuildingSystem` (ghost/snap/spline) + `Farming`/`Fishing`/`TreeCutting` + `MeshToActorSwap`.<br>4. `TimeManager` + `DayNightCycle` + `WeatherManager` (10 weather states) + `MapSystem` (minimap/compass/fog-of-war/fast-travel) + `RegionManager` + `PowerManagement`. | Dialogue/Quest DAG validator (zero deadlocks or missing tag refs); AI perception & faction hostility matrix unit tests; Day/Night + Weather shader uniform integration test. |
| **B5: Global Save (`HyperGlobalSaveSystem`), Multiplayer (`HyperOnlineIntegration`) & UI/HUD** | `[mechanical]` | `foreplay-ir`, `foreplay-net`, `foreplay-core`, `foreplay-audio` | 1. `GlobalSaveSystem` (`serde` versioned binary/JSON delta snapshots, `ActorIdentifier`, async write, save slots, `Respawn`/`RespawnActorManager`).<br>2. `OnlineProvider` (`Local`/`Steam`/`EOS` trait adapters), `SessionManager` (6 game mode presets), `PlayerManager` (party/team/scoreboard), `ChatSystem`, `GuildManager`, `PingSystem`.<br>3. HUD/Menu layouts (`MainMenu`, `InformationPrompt`, `InputPromptRenderer`, `Outliner`, `LoadingScreen`, `BackgroundMusicSystem`). | Save -> reload -> compare full ECS world state equality test (`foreplay-verifier`); 2-client loopback session join/sync/chat integration test. |
| **B6: `templates/hyper-rpg/` Vertical Slice & Zero-Gap Showcase** | `[mechanical]` | `templates/hyper-rpg/`, `foreplay-harness`, `foreplay-editor` | 1. Assemble playable `templates/hyper-rpg/` vertical slice (Main Menu -> Showcase Playground matching `Map_GDS-C_Showcase`) using lightweight procedural/glTF Tier 1 assets (< 5 MB in Git).<br>2. Wire `foreplay-harness` MCP commands to inspect/spawn/test every Hyper subsystem.<br>3. Run full workspace `cargo test --workspace` + `foreplay-verifier` adversarial suite. | End-to-end headless & GPU showcase smoke test passing on macOS/Linux/SexOS; 93/93 subsystems accounted for with zero stubs. |

