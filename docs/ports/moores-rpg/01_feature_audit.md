# Moore's RPG Template (`MooreSRPGTemplate`) — Stage A Feature & Architecture Audit

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)
> **Source UE Project:** `/Users/xmacbookm5/Documents/Unreal Projects/MooreSRPGTemplate` (inspected in-place; **zero `.uasset`/`.umap` files copied** into Foreplay)
> **Audit Scope:** 100% disk inventory across `.uproject`, `Config/*.ini`, `Source/` (absent), and all 20 subdirectories of `Content/MRPGT/`.
> **Project Version:** `MRPGT` v`2.15` (`ProjectDisplayedTitle`: `"Moore RPG Template"`, `ProjectID`: `D29CA99A7B1B40A6B17CC105E5133335`)

---

## 1. Executive Summary & Disk Footprint

`MooreSRPGTemplate` is a **100% Blueprint-driven open-world medieval action-RPG template** targeting **Unreal Engine 5.8** (`FileVersion: 3`, `EngineAssociation: "5.8"`). There is **no `Source/` directory** (zero custom C++ modules); all gameplay systems, combat, AI, survival, inventory, quests, dialogue, crafting, enchanting, lockpicking, dynamic 3D books, mount riding, minimap/compass, and save/load serialization are implemented via Blueprint graphs, Blueprint Interfaces, DataTables, Structs, Enums, Behavior Trees, Enhanced Input, and UE 5.8 engine plugins.

### 1.1 Engine & Plugin Manifest (`MooreSRPGTemplate.uproject`)

| Plugin Name | Enabled | Target / Purpose in `MooreSRPGTemplate` |
|---|---|---|
| `PoseSearch` | **true** | Motion-matching / pose-history linkage in 7 `AnimBP_*` assets |
| `DaySequence` | **true** | Time-of-day sequencer (`DateActor` -> `SunMoonDaySequenceActor`, `DSCA_CelestialVault`) |
| `CelestialVault` | **true** | Physically based sun, moon (`MoonAge`, `MoonDiscComponent`), star catalog (`CelestialStarCatalog`) in `SmallWorld_MH.umap` |
| `Water` | **true** | `WaterBodyLake`, `WaterBodyRiver`, `WaterZone`, `WaterBodyCollision` profile, Gerstner waves |
| `WaterExtras` | **true** | Extended water body tooling & buoyancy/transition helpers |
| `WaterAdvanced` | **true** | Shallow water / advanced fluid interaction |
| `Niagara` | **true** | Spell, teleporter, enchanted-item, and weather VFX (`Content/MRPGT/FX/`) |
| `NiagaraFluids` | **true** | Grid/fluid Niagara simulations for water & spell effects |
| `MetaHumanCharacter` | **true** | MetaHuman skeletal rigs (`metahuman_base_skel`), `ABP_Face`, and 53 `MHP_*`/`AS_MHP_*` dialogue facial animations |
| `StaticMeshEditorModeling` | **true** | Editor-side mesh editing |
| `CascadeToNiagaraConverter` | **true** | Legacy particle migration tooling |
| `MegascansPlugin` | *false* | Disabled (Win64/Mac/Linux); Megascans surfaces already baked into `Materials/AutoLandscapeMaterial/Megascans` |
| `CircularDependenciesDetector` | *false* | Disabled Marketplace diagnostic plugin |

### 1.2 Global File Counts & Disk Size Breakdown

- **Total Files on Disk:** **7,581 files**
- **Total Size on Disk:** **18.289 GiB** (`18,727.66 MiB` / `19,637,372,374 B`)
- **C++ `Source/` Directory:** **None** (0 files)

| File Extension | Count | Size (MiB) | Notes |
|---|---:|---:|---|
| `.uasset` | 7,561 | 18,442.72 | All content assets under `Content/MRPGT/` |
| `.umap` | 13 | 284.82 | 6 in `Levels/`, 1 in `Lockpicking_Minigame/`, 2 in `Materials/`, 4 in `MedievalBuildings01/` |
| `.ini` | 5 | 0.10 | `DefaultCrypto`, `DefaultEditor`, `DefaultEngine`, `DefaultGame`, `DefaultInput` |
| `.mingfx` | 1 | 0.02 | `Config/DefaultScalability.ini.mingfx` |
| `.uproject` | 1 | <0.01 | `MooreSRPGTemplate.uproject` (1,039 B) |
| **Total** | **7,581** | **18,727.66** | **18.289 GiB** |

### 1.3 All 20 `Content/MRPGT/` Subdirectories

| # | Subdirectory | Files | `.uasset` | `.umap` | Size (MiB) | Share of Content | Primary Role |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `MedievalBuildings01` | 2,262 | 2,258 | 4 | 8,604.85 | 45.95% | Modular medieval village architecture, props, materials, waterplane demos |
| 2 | `SkeletalMeshes` | 714 | 714 | 0 | 3,535.63 | 18.88% | Modular Male/Female bodies, armor, clothing, capes, cloaks, hair, horse, bows |
| 3 | `DemoContent` | 1,061 | 1,061 | 0 | 2,939.14 | 15.69% | Wolf pack, Manny/Quinn mannequins & rigs, KiteDemo foliage/rocks, FirstPerson, HDRI |
| 4 | `Textures` | 543 | 543 | 0 | 1,969.80 | 10.52% | PBR textures, 143 UI icons, 24 landscape layers, borders, alphas, progress bars |
| 5 | `Animation` | 1,336 | 1,336 | 0 | 528.83 | 2.82% | 15 AnimBPs, 61 BlendSpaces, 9 AimOffsets, 205 Montages, 1,019 Sequences, 6 Notifies |
| 6 | `StaticMeshes` | 182 | 182 | 0 | 283.39 | 1.51% | Weapons, armor pickups, chests, books, food, potions, camping gear, traps, vegetation |
| 7 | `Blueprints` | 365 | 365 | 0 | 175.59 | 0.94% | Core RPG architecture: Characters, NPCs, Items, Spells, Quests, Dialogue, Map, Survival |
| 8 | `Materials` | 239 | 237 | 2 | 165.91 | 0.89% | Master materials, 98 MIs, 25 UI MIs, AutoLandscapeMaterial + Megascans |
| 9 | `Audio` | 232 | 232 | 0 | 132.93 | 0.71% | 108 SoundWaves + 29 Dialogue waves, 63 SoundCues + 29 Dialogue cues, 2 Attenuations, 1 Concurrency |
| 10 | `FX` | 86 | 86 | 0 | 88.15 | 0.47% | 13 Niagara VFX families (Fireball, FlameThrowing, MagicArrow, MagicShield, HealSelf, Snow, etc.) |
| 11 | `Levels` | 16 | 10 | 6 | 85.35 | 0.46% | `MainMenuLevel`, `SmallWorld`, `SmallWorld_MH`, `OtherWorld`, `OtherWorld_MH`, `TestingLevel_MH` |
| 12 | `UserInterface` | 94 | 94 | 0 | 66.99 | 0.36% | 60 UMG WidgetBlueprints + 34 Medieval/Gothic Font & FontFace assets |
| 13 | `Dynamic_Books` | 85 | 85 | 0 | 57.75 | 0.31% | Interactive 3D skeletal page-turning book system + CanvasRenderTarget text rendering |
| 14 | `MetaHuman` | 56 | 56 | 0 | 42.77 | 0.23% | `ABP_Face`, `AS_EyeBlinks`, 27 `AS_MHP_*` & 26 `MHP_*` facial dialogue performances |
| 15 | `Retargeting` | 12 | 12 | 0 | 33.79 | 0.18% | IK Rigs (`IK_Manny`, `IK_Orlando`, `IK_Vivian`), RTGs, combined MH physics assets |
| 16 | `Lockpicking_Minigame` | 67 | 66 | 1 | 8.54 | 0.05% | Skyrim-style radial tumbler lockpicking minigame + RenderTarget overlay + force feedback |
| 17 | `ArtificialIntelligence` | 122 | 122 | 0 | 7.72 | 0.04% | 2 Behavior Trees, 4 Blackboards, 1 Decorator, 61 Services, 54 Tasks |
| 18 | `Input` | 93 | 93 | 0 | 0.35 | <0.01% | 77 Enhanced Input Actions, 14 IMCs, 1 custom InputTrigger, 1 PlayerMappableInputConfig |
| 19 | `Rendering` | 5 | 5 | 0 | 0.03 | <0.01% | 2 Exposure curves + 3 Water Gerstner/Lake/River-to-Lake transition assets |
| 20 | `PreviewMeshCollections` | 4 | 4 | 0 | 0.01 | <0.01% | `FemaleWithDress`, `MetahumanFemale`, `MetahumanMale`, `PMC_HorseAndTack` |
| | **Content/MRPGT Total** | **7,574** | **7,561** | **13** | **18,727.54** | **100.00%** | |

---

## 2. Config Defaults, Enhanced Input & Gameplay Tags Audit (`Config/*.ini`)

### 2.1 `Config/DefaultEngine.ini`
- **Maps & GameModes (`/Script/EngineSettings.GameMapsSettings`):**
  - `EditorStartupMap`: `/Game/MRPGT/Levels/SmallWorld_MH.SmallWorld_MH`
  - `GameDefaultMap`: `/Game/MRPGT/Levels/MainMenuLevel.MainMenuLevel`
  - `GameInstanceClass`: `/Game/MRPGT/Blueprints/GameInstance/BP_MRPGT_GameInstance.BP_MRPGT_GameInstance_C`
  - `GlobalDefaultGameMode`: `/Game/MRPGT/Blueprints/GameMode/BP_MainMenuGameMode.BP_MainMenuGameMode_C`
  - `GlobalDefaultServerGameMode`: `/Game/MRPGT/Blueprints/GameMode/BP_MyOpenWorldGameMode.BP_MyOpenWorldGameMode_C`
- **Custom Collision Channels & Profiles (`/Script/Engine.CollisionProfile`):**
  - `ECC_GameTraceChannel1` = **`Projectile`** (Object channel, `ECR_Block`)
  - `ECC_GameTraceChannel2` = **`Player`** (Object channel, `ECR_Block`)
  - `ECC_GameTraceChannel3` = **`NPC`** (Object channel, `ECR_Block`)
  - `ECC_GameTraceChannel4` = **`HeightChecks`** (Trace channel, `ECR_Ignore`)
  - `ECC_GameTraceChannel5` = **`Volume`** (Object channel, `ECR_Overlap`)
  - Custom Profile: **`WaterBodyCollision`** (`QueryOnly`, overlaps `WorldDynamic`/`Pawn`/`PhysicsBody`/`Vehicle`/`Destructible`, ignores `Visibility`/`Camera`).
- **Renderer Settings (`/Script/Engine.RendererSettings`):**
  - Virtual Shadow Maps enabled (`r.Shadow.Virtual.Enable=1`)
  - Lumen GI & Reflections enabled (`r.DynamicGlobalIlluminationMethod=1`, `r.ReflectionMethod=1`, `r.GenerateMeshDistanceFields=True`, `r.Lumen.TraceMeshSDFs=1`, HW-RT translucent refraction disabled)
  - Auto-Exposure extended luminance range (`r.DefaultFeature.AutoExposure=True`, `Bias=3.465679`)
  - GPU Skinning: 16-bit bone indices (`r.GPUSkin.Support16BitBoneIndex=True`), unlimited bone influences (`r.GPUSkin.UnlimitedBoneInfluences=True`), Skin Cache compiled (`r.SkinCache.CompileShaders=True`), experimental skeletal chunking (`SkeletalMesh.UseExperimentalChunking=1`)
  - Texture streaming pool: `r.Streaming.PoolSize=1000` (1,000 MiB)
  - Shader targets: D3D12 SM5/SM6, D3D11 SM5
- **Audio & Navigation & Physics:**
  - Audio: `48000 Hz`, `1024` frame buffer, `4` source workers, `65536 KB` cache
  - Navigation: `RecastNavMesh` with `RuntimeGeneration=Static`
  - Physics: `bSubstepping=False`

### 2.2 `Config/DefaultGame.ini` & `DefaultCrypto.ini` & `DefaultScalability.ini.mingfx`
- **Maps Cooked:** `SmallWorld_MH`, `MainMenuLevel`, `OtherWorld_MH`
- **Packaging:** `UsePakFile=True`, `bUseIoStore=True`, Oodle/Kraken compression, `English` (`en`) culture, `AsyncLoadingScreen` (`LIT_CircularThrobber`, `ALSL_Classic`, Roboto Bold 32pt `"LOADING"`).
- **Crypto (`DefaultCrypto.ini`):** AES pak encryption configured (`bEncryptPakIniFiles=True`, `bEncryptPakIndex=True`, `bEncryptUAssetFiles=True`, `bEnablePakSigning=False`). Note: Foreplay does not inherit UE's AES key; Foreplay uses standard open asset bundles.
- **Scalability (`DefaultScalability.ini.mingfx`):** Standard 5-tier UE scalability profiles (`0`, `1`, `2`, `3`, `Cine`) across `AntiAliasing`, `ViewDistance`, `Shadow`, `GlobalIllumination`, `Reflection`, `PostProcess`, `Texture`, `Effects`, `Foliage`, `Shading`.
- **`DefaultEditor.ini`:** Only `AdvancedPreviewScene.SharedProfiles` (Epic Headquarters, Grey Wireframe, Grey Ambient) and `EditorPerformanceProjectSettings`.

### 2.3 `Config/DefaultInput.ini` & Enhanced Input Architecture
- **Active Input Classes:**
  - `DefaultPlayerInputClass=/Script/EnhancedInput.EnhancedPlayerInput`
  - `DefaultInputComponentClass=/Script/EnhancedInput.EnhancedInputComponent`
  - `EnhancedInputDeveloperSettings.bEnableUserSettings=True` (enables player key rebinding via `PMIC_Game` & `InputMappingWidget`)
- **Axis Properties:**
  - Gamepad Left/Right sticks: `DeadZone=0.25`, `Exponent=1.0`, `Sensitivity=1.0`
  - Mouse X/Y/2D: `DeadZone=0.0`, `Sensitivity=0.07`, `bEnableMouseSmoothing=True`, `bCaptureMouseOnLaunch=True`, `LockOnCapture`
  - Legacy fallback mappings still present: `Jump` (`SpaceBar` / `Gamepad_FaceButton_Bottom`), `Move Forward/Backward` (`W`/`S`/`Gamepad_LeftY`), `Move Right/Left` (`A`/`D`/`Gamepad_LeftX`), `Look Up/Down` (`MouseY` -1.0 / `Gamepad_RightY`), `Turn Right/Left` (`MouseX` / `Gamepad_RightX`).
- **Gameplay Tags Audit (`DefaultGameplayTags.ini`):**
  - **Finding:** There is **NO `DefaultGameplayTags.ini`** in `Config/`, and a binary scan across all 365 Blueprints found **0 `GameplayTag` references**.
  - **Architecture Implication:** `MooreSRPGTemplate` does **not** use UE's Gameplay Ability System (GAS) or `FGameplayTagContainer`. Instead, all state, school, damage type, status, perk, quest, and combat-mode taxonomies are encoded via **70 Blueprint Enums** and **44 DataTables**. In Foreplay, we should replace these fragile UE Enum switchboards with strongly typed Rust `enum`s + bitflags/hierarchical `GameplayTag` identifiers where appropriate.

---

## 3. 100% Subsystem Inventory

### 3.1 Blueprints (`Content/MRPGT/Blueprints/` — 365 Assets)

| Category | Count | Complete Asset Inventory |
|---|---:|---|
| **Root** | 2 | `BP_Forge`, `DateActor` |
| **ActorComponents** | 2 | `BP_CombatManager`, `BP_EquipmentManager` |
| **Characters** | 4 | `BP_Character`, `BP_Character_MH`, `BP_Horse`, `BP_HorseNoSaddle` |
| **Controllers** | 6 | `BP_InGamePlayerController`, `BP_MainMenuPlayerController`, `AIController_NPC_Humanoid`, `AIController_NPC_Combatant`, `AIController_NPC_Follower`, `AIController_NPC_Nonhumanoid` |
| **GameInstance & Modes** | 5 | `BP_MRPGT_GameInstance`, `BP_MainMenuGameMode`, `BP_MyOpenWorldGameMode`, `BP_MyOpenWorldGameMode_MH`, `BP_StartingLevelGameMode` |
| **HUDs** | 2 | `HUD_InGame`, `HUD_MainMenu` |
| **Chairs** | 2 | `BP_Bench`, `BP_Chair` |
| **DamageTypes** | 10 | `DT_Blunt`, `DT_Cold`, `DT_DefaultDamageType`, `DT_Electrical`, `DT_Healing`, `DT_Heat`, `DT_Piercing`, `DT_Psychic`, `DT_Slashing`, `DT_Wind` |
| **EnchantedItems** | 1 | `BP_EnchantedItem` |
| **ItemContainers** | 3 | `BP_MRPGT_Container_Master`, `BP_MRPGT_Chest_A`, `BP_MRPGT_Cabinet_A` |
| **ItemPickups** | 5 | `BP_ItemPickup_Master`, `BP_Harvestable_Master`, `BP_HarvestableAppleTree`, `BP_Harvestable_Apple`, `BP_Mugwort` |
| **Locations & Splines** | 3 | `BP_Location`, `BP_PatrolLocation`, `BP_PatrolPath` |
| **LockableDoors** | 1 | `BP_MRPGT_LockableDoor_Master` |
| **MapSystem** | 37 | **Actors/Comps (5):** `BP_Custom_Waypoint`, `BP_MinimapCreator`, `BP_North`, `BP_Waypoint`, `Minimap_Icon_Component` <br>**Interfaces (4):** `Interface_Compass`, `Interface_Map`, `Interface_Map_Icon`, `Interface_PC_Map` <br>**Widgets (7):** `WBP_Compass`, `WBP_Compass_Icon`, `WBP_Map`, `WBP_Map_Icon`, `WBP_Minimap`, `WBP_Minimap_Icon`, `WBP_Waypoint` <br>**Materials (2):** `M_Minimap`, `MPC_Minimap` <br>**Textures (19):** `T_CircleMask`, `T_CircleMaskSmooth`, `T_Circle_A_Symbol`, `T_Circle_B_Symbol`, `T_Circle_N_Symbol`, `T_Compass_Marker`, `T_Compass_Points`, `T_Feather01`, `T_Green_NPC_Icon`, `T_Highlight_Icon`, `T_House_Icon`, `T_Map`, `T_MinimapTarget`, `T_MinimapTarget_Tex`, `T_NPC_Icon`, `T_Player_Icon`, `T_TreeIcon`, `T_Waypoint`, `T_Wolf_Icon` |
| **NPCs (Base Classes)** | 12 | `BP_NPC_Master`, `BP_NPC_Master_MH`, `BP_NPC_HumanoidCombatant`, `BP_NPC_HumanoidCombatant_MH`, `BP_NPC_Nonhumanoid`, `BP_NPC_QuestGiver`, `BP_NPC_QuestGiver_MH`, `BP_NPC_QuestSubject`, `BP_NPC_QuestSubject_MH`, `BP_NPC_Trader`, `BP_NPC_Trader_MH`, `BP_NPC_SpawnPoint` |
| **NPCs (Data-Only Presets)** | 29 | `BP_NPC_Bandit001` (`_MH`), `BP_NPC_Bandit002` (`_MH`), `BP_NPC_Friendly001` (`_MH`), `BP_NPC_NPC006` (`_MH`), `BP_NPC_NPC009` (`_MH`), `BP_NPC_NPC010` (`_MH`), `BP_NPC_NPC012` (`_MH`), `BP_NPC_NPC013` (`_MH`), `BP_NPC_Talker001`..`004` (`_MH`), `BP_NPC_Trader001`..`002` (`_MH`), `BP_NPC_Wolf001` |
| **Projectiles & Spells** | 9 | `BP_Projectile_Master`, `BP_Projectile_Spell_Master`, `BP_Homing_Projectile_Master`, `BP_Fireball`, `BP_MagicSphere`, `BP_Magic_Arrow`, `BP_Conjure_Light`, `BP_Shield_Spell_Master`, `BP_Shield_Spell` |
| **SaveGame** | 3 | `SG_GameOptions`, `SG_SavedGame`, `SG_SavedGameList` |
| **StringTables** | 2 | `DialogueStringTable`, `MessagesStringTable` |
| **Survival** | 7 | `BP_Bed`, `BP_Bed_Volume`, `BP_Campfire`, `BP_TemperatureVolume`, `BP_TentBedroll`, `BP_VisualizedCampfire`, `BP_VisualizedTentBedroll` |
| **Teleporters & Traps** | 4 | `BP_Teleporter`, `NS_Teleporter_Blue`, `NS_Teleporter_Green`, `BP_Trap` |
| **UtilityBlueprints** | 6 | `BPFL_General`, `BPFL_MRPGT`, `BPU_SetLODs`, `BP_ItemRenderToTexture`, `BP_SpellRenderToTexture`, `BP_Spawner` |
| **Interfaces (`Interfaces/`)** | 46 | `Interface_ABP_Character`, `Interface_BookReading`, `Interface_CharStats`, `Interface_CharacterMenu`, `Interface_CharacterStatus`, `Interface_Container1`, `Interface_DamageType`, `Interface_Follower`, `Interface_GameState`, `Interface_GamepadNavigation`, `Interface_GeneralCharacter`, `Interface_GeneralCombat`, `Interface_Interactable`, `Interface_Inventory`, `Interface_Inventory1`, `Interface_ItemPreview`, `Interface_Items`, `Interface_ItemsMenu`, `Interface_Lockable`, `Interface_Lockpicking_Menu`, `Interface_Loot`, `Interface_MeleeCombatant`, `Interface_Menus`, `Interface_Messaging`, `Interface_Misc`, `Interface_Mount`, `Interface_NPC_Controller`, `Interface_NPC_Dialogue`, `Interface_NPCs1`, `Interface_PC_Followers`, `Interface_PerkWidget`, `Interface_Projectile`, `Interface_Quests`, `Interface_RangedCombatant`, `Interface_Skills`, `Interface_Sounds`, `Interface_Spawner`, `Interface_SpellCombatant`, `Interface_SpellPreview`, `Interface_SpellsMenu`, `Interface_Spells_General`, `Interface_StealthCombatant`, `Interface_Stealth_UI`, `Interface_Trader`, `Interface_Trap`, `Interface_Waypoints` |
| **DataTables (`DataTables/`)** | 44 | `AllowedSlotTypesLookupDataTable`, `AlternativeClothingMeshesDataTable`, `CraftingComponentsDataTable`, `GroomAssetsDataTable`, `ItemClothAssets`, `ItemTypesDataTable`, `ItemsColumnConfigDataTable`, `LevelsDataTable`, `LootTablesDataTable`, `NonHumanoidActionsDataTable`, `RichTextStyleDataTable`, `SpecialContainerItemsDataTable`, `SpecialNPCItemsDataTable`, `SpellTypesDataTable`, `SpellsColumnConfigDataTable`, `StartingItemsDataTable` (+ `Chainmail`, `PlateArmour`, `Dress`, `_Backup`), `StartingSpellsDataTable`, `WorldActionsDataTable` (`_MH`), `WorldContainersDataTable`, `WorldDialogueResponsesDataTable` (`_MH`), `WorldDialogueStepsDataTable` (`_MH`), `WorldDialoguesDataTable` (`_MH`), `WorldDiseasesDataTable`, `WorldItemsDataTable` (`_MH`), `WorldNPCDataTable`, `WorldPerkTiersDataTable`, `WorldPerksDataTable`, `WorldQuestObjectivesDataTable` (`_MH`), `WorldQuestRewardsDataTable`, `WorldQuestsDataTable` (`_MH`), `WorldSkillsDataTable`, `WorldSpellsDataTable`, `WorldWaypointsDataTable` |
| **Structures (`Structures/`)** | 50 | `ActionStruct`, `AlternativeClothingMeshesStruct`, `ChangedContainerStruct`, `CharacterStruct`, `CharactersPerkStruct`, `ConditionStruct`, `ContainerItemStruct`, `ContainerStruct`, `CraftingComponentStruct`, `DialogueProgressStruct`, `DialogueResponseStruct`, `DialogueStepStruct`, `DialogueStruct`, `DiseaseStruct`, `DroppedItemStruct`, `EnchantmentStruct`, `GameOptionsStruct`, `GroomAssetsStruct`, `ItemClothAssetStruct`, `ItemStruct`, `ItemTypeAllowedSlotsLookupStruct`, `ItemTypeStruct`, `ItemsColumnConfigurationStruct`, `LevelStruct`, `LocationStruct`, `LootSelectionStruct`, `LootTableStruct`, `MessageQueueStruct`, `NPCItemStruct`, `NPCMeshCompStruct`, `NPCSpellStruct`, `NPCStruct4`, `NonHumanoidActionStruct`, `PerkStruct`, `PerkTierStruct`, `QuestObjectiveStruct`, `QuestRewardStruct`, `QuestStruct`, `SavedGameInfoStruct`, `SavedGameStruct`, `SkillStruct`, `SocketAttachedActorsStruct`, `SpellEffectMaterialChangeStruct`, `SpellEffectStruct`, `SpellStruct`, `SpellTypeStruct`, `SpellsColumnConfigurationStruct`, `StartingItemStruct`, `StartingSpells`, `WaypointStruct` |
| **Enums (`Enums/`)** | 70 | `ActionSubTypeEnum`, `ActionTypeEnum`, `AntiAliasingEnum`, `AttackMethodEnum`, `AttackTypeEnum`, `BehaviourEnum`, `BeverageTypeEnum`, `CharacterStatusEnum`, `CharismaCheckFailureResponseEnum`, `ColdnessEnum`, `CombatStateEnum`, `CombatTypeEnum`, `CraftingSchoolEnum`, `DamageTypeEnum`, `DialogueResponseColourEnum`, `DialogueTypeEnum`, `DifficultyEnum`, `DiseaseEffectEnum`, `DiseaseEnum`, `EnchantmentComponentTypeEnum`, `EnchantmentTypeEnum`, `EquipmentSlotTypesEnum`, `FollowerTypeEnum`, `FontEnum`, `FontSizeCategoryEnum`, `HandEnum`, `HungerEnum`, `InputMappingTypeEnum`, `InventoryCategoriesEnum`, `InventoryModeEnum`, `ItemClickContextEnum`, `ItemRarityEnum`, `MaterialTypeEnum`, `MechanicTypeEnum`, `MessageBoxModeEnum`, `MessageBoxPurposeEnum`, `MessageBoxResponseEnum`, `MessageTypeEnum`, `MountSideEnum`, `NPCSubTypeEnum`, `NPCTypeEnum`, `NavTypeEnum`, `ObjectiveTypeEnum`, `PerkAffectedWeaponTypesEnum`, `PerkEffectEnum`, `PotionTypeEnum`, `QualityEnum`, `QuestStatusEnum`, `QuestTypeEnum`, `RewardTypeEnum`, `SavedGameTypeEnum`, `ScreenResolutionEnum`, `SexEnum`, `ShadowQualityEnum`, `SideEnum`, `SkillEnum`, `SkillTierEnum`, `SpelNiagaraSystemEnum`, `SpellChoiceMethodEnum`, `SpellEffectEnum`, `SpellNiagaraSystemEnum`, `SpellSchoolEnum`, `SpellTargetTypeEnum`, `TextureQualityEnum`, `ThirstEnum`, `TirednessEnum`, `ViewDistanceEnum`, `ViewModeEnum`, `WeaponOrSpellEnum`, `WidgetPurposeEnum` |

---

### 3.2 Artificial Intelligence (`Content/MRPGT/ArtificialIntelligence/` — 122 Assets)

- **Behavior Trees (2):** `BT_Humanoid_NPC`, `BT_NonHumanoid_NPC`
- **Blackboards (4):** `BB_Humanoid_NPC`, `BB_NPC_Combatant`, `BB_NPC_Follower`, `BB_NonHumanoid`
- **Decorators (1 + 1 misplaced in `Services/`):** `BTDecorator_RandomChance`, `BTDecorator_NotCloseEnoughYet`
- **Services (`Services/` — 61 files; includes 1 decorator and 4 tasks stored in `Services/`):**
  - *Perception & Target Evaluation (19):* `BTService_CheckAttacksOnSight`, `BTService_SightCheckAggressive`, `BTService_GetHasLineOfSight`, `BTService_CheckTargetActorDistance`, `BTService_CheckTargetActorStatus`, `BTService_GetTargetActorsBehaviour`, `BTService_GetTargetsLocation`, `BTService_GetIsTargetFacingTowardsSelf`, `BTService_CheckDurationHadCurrentTarget`, `BTService_SetAttackTarget`, `BTService_GoToLastKnownLocation`, `BTService_CheckIsPlayerWithinCustomRange`, `BTService_CheckIsTargetWithinCustomRange`, `BTService_CheckIsTargetWithinMeleeRange`, `BTService_CheckIsTargetWithinMissileRange`, `BTService_CheckIsTargetWithinShieldRange`, `BTService_CheckIsTargetWithinSpellRange`, `BTService_CheckIsTargetTooClose`, `BTService_GetIntelligence`
  - *Combat & Tactical State (20):* `BTService_DecideNextMove`, `BTService_GetAttackMethod`, `BTService_GetCombatState`, `BTService_GetCurrentCombatType`, `BTService_CheckWeaponDrawn`, `BTService_CheckIsMeleeAttacking`, `BTService_GetIsHoldingBlock`, `BTService_GetIsHoldingParry`, `BTService_GetIsUsingShield`, `BTService_CheckRangedWeaponIsReadyToFire`, `BTService_CheckIsHealthLow`, `BTService_CheckShouldFlee`, `BTService_CheckIsExperiencingDialogueFear`, `BTService_CheckIsExperiencingMagicalFear`, `BTService_GetIsDead`, `BTService_GetDeltaSecondsSinceLastCircle`, `BTService_GetDeltaSecondsSinceLastRetreat`, `BTService_GetDeltaSecondsSinceLastStrafe`, `BTService_SetMaxWalkSpeed`, `BTService_SetMaxWalkSpeed1`
  - *Spellcasting Evaluation (6):* `BTService_CheckIsSpellReady`, `BTService_ChooseSpell`, `BTService_GetBestSpellFiringLocation`, `BTService_GetIsCastingImmediateSpell`, `BTService_GetSpellMechanism`, `BTService_IsChargingSpell`, `BTService_IsCurrentSpellShortRange`
  - *Follower, Dialogue & Patrol (11):* `BTService_CheckIsAFollower`, `BTService_CheckIsFollowingPlayer`, `BTService_CheckIsHavingDialogue`, `BTService_GetWantsToBeginDialogue`, `BTService_FindPatrolPath`, `BTService_FindRandomPatrol`, `BTService_HasValidPatrolLocation`, `BTService_GetWaitTime`, `BTService_FaceActor`, `BTService_RotateTowardsActor`
  - *Misplaced Tasks/Decorators in `Services/` (5):* `BTDecorator_NotCloseEnoughYet`, `BTTask_GetLocationBehindNPC`, `BTTask_LookAt`, `BTTask_SetWalkingSpeed`, `BTTask_StopMovement`
- **Tasks (`Tasks/` — 54 files):**
  - *Melee & Defense (11):* `BTTask_DrawWeapon`, `BTTask_SheatheWeapon`, `BTTask_MeleeAttackTarget`, `BTTask_Block`, `BTTask_CeaseHoldingBlock`, `BTTask_Parry`, `BTTask_CeaseHoldingParry`, `BTTask_EnterCombatState`, `BTTask_LeaveCombat`, `BTTask_SetCombatState`, `BTTask_SetInCombatNonhuman`
  - *Ranged Combat (5):* `BTTask_LoadRangedWeapon`, `BTTask_AimRangedWeapon`, `BTTask_FireRangedWeapon`, `BTTask_SetPitchOfRangedWeapon`, `BTTask_ResetPitchOfRangedWeapon`
  - *Spellcasting (8):* `BTTask_ChooseBuffSelfSpell`, `BTTask_GetTypeOfSpell`, `BTTask_ChargeSpell`, `BTTask_CeaseChargingSpell`, `BTTask_ReleaseSpell`, `BTTask_ImmediateSpellAttack`, `BTTask_CeaseCastingImmediateSpell`, `BTTask_StopHandSpellEffects`
  - *Movement, Positioning & Patrol (17):* `BTTask_ChasePlayer`, `BTTask_ResumeFollowingPlayer`, `BTTask_FindRandomPatrol`, `BTTask_GetNextPatrolLocation`, `BTTask_GetStartingLocation`, `BTTask_SetRandomLocation`, `BTTask_SetRandomLocationImproved`, `BTTask_GetCirclingLocation`, `BTTask_GetStrafeLocation`, `BTTask_GetRandomRetreatLocation`, `BTTask_GetRandomRetreatLocationByCone`, `BTTask_GetSpellMaxRangeRetreatLocation`, `BTTask_GetRandomFleeLocation`, `BTTask_ResetCircleTimer`, `BTTask_ResetRetreatTimer`, `BTTask_ResetStrafeTimer`, `BTTask_RotateTowardsActor`, `BTTask_RotateTowardsLocation`
  - *Targeting, Dialogue & Blackboard Utility (13):* `BTTask_GetPlayerCharacter`, `BTTask_GetPreferredCombatType`, `BTTask_CheckLineOfSight`, `BTTask_SetFocus`, `BTTask_ClearFocus`, `BTTask_SetShouldFaceActor`, `BTTask_SetTargetAcquired`, `BTTask_LoseCurrentTarget`, `BTTask_LoseCurrentTargetNH`, `BTTask_ForgetAllTargets`, `BTTask_BeginDialogue`, `BTTask_SetBBBooleanValue`

---

### 3.3 Enhanced Input System (`Content/MRPGT/Input/` — 93 Assets)

- **Player Mappable Config (1):** `PMIC_Game`
- **Custom Input Trigger (1):** `InputTrigger_MovementInputEnabled`
- **Input Mapping Contexts (14):**
  1. `IMC_General_Game` (Core locomotion, camera, combat, dodge, stealth, vanity cam, HUD toggles, menu hotkeys)
  2. `IMC_General_UI` (Directional menu navigation, select, back, tab cycling, favourites)
  3. `IMC_Character` (`IA_Wait`)
  4. `IMC_Inventory` (`IA_Drop_Item`, `IA_Favourite`, `IA_Menu_Select2`, `IA_Read`)
  5. `IMC_SpellsMenu` (`IA_Menu_Select2`, `IA_Favourite`, equip spell right/left)
  6. `IMC_Buying` (`IA_Buy`, `IA_ExitTrade`, `IA_Switch_Inventory`)
  7. `IMC_Selling` (`IA_Sell`, `IA_ExitTrade`, `IA_Switch_Inventory`)
  8. `IMC_Taking` (`IA_Take`, `IA_Take_All`, `IA_ExitContainerMenu`, `IA_Switch_Inventory`)
  9. `IMC_Storing` (`IA_Store`, `IA_ExitContainerMenu`, `IA_Switch_Inventory`)
  10. `IMC_Crafting` (`IA_Craft`, `IA_ExitCrafting`)
  11. `IMC_Enchanting` (`IA_Enchant`, `IA_ExitEnchanting`)
  12. `IMC_Mounted` (`IA_Dismount`, `IA_Horse_Jump`)
  13. `IMC_Reading` (`IA_CloseBook`, `IA_NextPage`, `IA_PreviousPage`, `IA_TakeBook`)
  14. `IMC_Lockpicking` (`IA_Lockpicking_Rotation`, `IA_Lockpicking_Unlock`, `IA_Lockpicking_Close`)
- **All 77 Input Actions (`IA_*`):**
  - *Movement & Camera (19):* `IA_Move_Forwards`, `IA_Move_Backwards`, `IA_Move_Left`, `IA_Move_Right`, `IA_Jump`, `IA_Run`, `IA_Toggle_Run`, `IA_Sprint`, `IA_Crouch`, `IA_ToggleCrouch`, `IA_Dodge_Backwards`, `IA_Dodge_Left`, `IA_Dodge_Right`, `IA_Look_Around`, `IA_Look_Up_Down`, `IA_Turn_Left_Right`, `IA_Move_Camera_Up`, `IA_Move_Camera_Down`, `IA_SwitchToVanityCamera`, `IA_Zoom_In`, `IA_Zoom_Out`
  - *Combat & Mounts (9):* `IA_Use_Left_Hand`, `IA_Use_Right_Hand`, `IA_PowerAttackLH`, `IA_PowerAttackRH`, `IA_Sheathe`, `IA_Open_Visor`, `IA_ToggleHood`, `IA_Dismount`, `IA_Horse_Jump`
  - *World Interaction & Survival (5):* `IA_Interact`, `IA_Wait`, `IA_Read`, `IA_TakeBook`, `IA_CloseBook`, `IA_NextPage`, `IA_PreviousPage`
  - *Lockpicking (3):* `IA_Lockpicking_Rotation`, `IA_Lockpicking_Unlock`, `IA_Lockpicking_Close`
  - *Menus & HUD Toggles (16):* `IA_Main_Menu`, `IA_Open_Character_Menu`, `IA_Open_Crafting_Menu`, `IA_Open_Enchanting_Menu`, `IA_Open_Options_Menu`, `IA_Open_Spells_Menu`, `IA_Toggle_Inventory`, `IA_Toggle_Favourites_Menu`, `IA_ToggleMap`, `IA_ToggleMinimap`, `IA_ToggleCompass`, `IA_ToggleHelpInfo`, `IA_ExitContainerMenu`, `IA_ExitCrafting`, `IA_ExitEnchanting`, `IA_ExitTrade`
  - *UI Navigation & Actions (23):* `IA_Menu_Up`, `IA_Menu_Down`, `IA_Menu_Left`, `IA_Menu_Right`, `IA_Menu_Select`, `IA_Menu_Select2`, `IA_Menu_Back`, `IA_Menu_Resume`, `IA_Menu_Toggle_Option`, `IA_Next`, `IA_Previous`, `IA_Switch_Inventory`, `IA_Buy`, `IA_Sell`, `IA_Take`, `IA_Take_All`, `IA_Store`, `IA_Drop_Item`, `IA_Favourite`, `IA_Craft`, `IA_Enchant`

---

### 3.4 Animation, Retargeting, MetaHuman & PoseSearch (`Animation/` 1,336 + `Retargeting/` 12 + `MetaHuman/` 56)

#### Key Architectural Finding: 4× Asset Duplication Tax & PoseSearch Usage
1. **PoseSearch Status:** The `PoseSearch` plugin is enabled in `.uproject` and referenced inside **7 AnimationBlueprints** (`AnimBP_Character_Male`, `AnimBP_Character_Male_MH`, `AnimBP_Horse`, `AnimBP_NPC_Combatant_3`, `AnimBP_NPC_Combatant_3_MH`, `AnimBP_NPC_Master`, `AnimBP_NPC_Master_MH`) for pose-history/motion-matching hooks. However, **zero standalone `PoseSearchDatabase` or `ChooserTable` `.uasset` files** exist in `Content/MRPGT/Animation/` — locomotion and combat stances are currently driven by traditional **61 BlendSpaces**, **9 AimOffsets**, **205 AnimationMontages**, and **1,019 AnimationSequences**.
2. **4× Variant Duplication:** Almost every humanoid AnimBP, BlendSpace, AimOffset, Montage, and Sequence is duplicated **4 times** (`Male`, `Female`, `Male_MH`, `Female_MH`) to accommodate UE4 Mannequin vs. MetaHuman (`metahuman_base_skel`) skeletons. In Foreplay, a single canonical humanoid rig + runtime retargeting + `PoseSearchDatabase` eliminates ~75% of this duplication!

#### Complete Animation Inventory (`Content/MRPGT/Animation/` — 1,336 Assets)
- **Skeletons (5):** `SK_Mannequin`, `metahuman_base_skel`, `Face_Archetype_Skeleton`, `Horse_A_Skeleton`, `Bow_B_Skeleton`
- **AnimationBlueprints (15):**
  - Player (4): `AnimBP_Character_Male` (`_MH`), `AnimBP_Character_Female` (`_MH`)
  - NPC Master (4): `AnimBP_NPC_Master` (`_MH`), `AnimBP_NPC_Master_Female` (`_MH`)
  - NPC Combatant (4): `AnimBP_NPC_Combatant_3` (`_MH`), `AnimBP_NPC_Combatant_3_Female` (`_MH`)
  - Creatures & Props (3): `AnimBP_Horse`, `AnimBP_Wolf`, `AnimBP_Bow`
- **AnimNotifyStates (6):** `ANS_Allow_Attack_Queueing`, `ANS_Chargeable_Spell`, `ANS_Disable_Movement_Input`, `ANS_Melee_Attack`, `ANS_Ranged_Attack`, `ANS_Staggering`
- **AimOffsets (9):** `AO_Bow_A_TP_5` (4 variants), `AO_Spells_TP_5` (4 variants), `AO_Horse_Head_Turning` (1)
- **BlendSpaces (61):**
  - Humanoid 2D/1D (14 archetypes × 4 Male/Female/MH variants = 56): `BS_MovementBasic_TP`, `BS_CrouchingMovement_TP_4`, `BS_HandToHand_TP_4`, `BS_2HMeleeWeapon_TP_4`, `BS_DualMelee_TP_4`, `BS_MeleeWpnRHShieldLH_TP_4`, `BS_MeleeWpnRHSpellLH_TP_4`, `BS_MeleeWpnLHSpellRH_TP_4`, `BS_DualSpell_TP_6`, `BS_SpellRHOnly_TP_4`, `BS_SpellShield_TP`, `BS_RangedCombat_TP_4`, `BS1D_Human_On_Horse_A_4`, `BS1D_Human_On_Horse_B_4`
  - Non-Humanoid (5): `BS1D_Horse`, `BS_Horse_Lean`, `BS_Bow_B`, `BS_Wolf`, `BS_Wolf_Combat`
- **AnimationMontages (205 = 51 humanoid archetypes × 4 variants + 1 horse):**
  - *Melee Combos (12 archetypes):* `AM_Attack_2HMelee_Seq4..6`, `AM_Attack_DualMelee_Seq4..6`, `AM_Attack_MeleeLH_Seq4..6`, `AM_Attack_MeleeShield_Seq4..6`
  - *Power Attacks (4):* `AM_PowerAttack_2HMelee_Seq2`, `AM_PowerAttack_DualMelee_Seq2`, `AM_PowerAttack_MeleeLHOnly_Seq2`, `AM_PowerAttack_MeleeShield_Seq2`
  - *Unarmed & Ranged (4):* `AM_Punch_A1`, `AM_Punch_B1`, `AM_Kick_A1`, `AM_Attack_Bow2`
  - *Magic Casting (6):* `AM_CastMagic_Left_Forward_A1/B1`, `AM_CastMagic_Left_Up1`, `AM_CastMagic_Right_Forward_A1/B1`, `AM_CastMagic_Right_Up1`
  - *Block, Parry & Dodge (7):* `AM_Shield_Blocks1`, `AM_Dual_Parry_A1`, `AM_Parry_2HMelee1`, `AM_Parry_RH_A1`, `AM_Dodge_Backwards`, `AM_Dodge_Left`, `AM_Dodge_Right`
  - *Draw & Sheathe (10):* `AM_Draw`/`AM_Sheathe` × (`2HMelee1`, `Bow_LH1`, `Weapon_LH1`, `Weapon_RH1`, `Weapons_BH1`)
  - *Hit Reactions & Deaths (8):* `AM_FrontHit1`, `AM_BackHit1`, `AM_LeftHit1`, `AM_RightHit1`, `AM_ForwardsDeath1`, `AM_BackwardsDeath1`, `AM_LeftDeath1`, `AM_RightDeath1`
  - *Horse (1):* `AnimationMontages/Horse/AM_Horse_Rear_A`
- **AnimationSequences (1,019):**
  - `Human` base (194), `DualSpell` (128), `TwoHanded` (98), `DualMelee` (94), `Ranged` (94), `MeleeShield` (84), `MeleeLHSpellRH` (82), `H2H` (56), `SpellRH` (56), `MeleeRHSpellLH` (44), `SpellShield` (44), `Hits` (16), `Deaths` (14), `Horse` (19), `Bow` (2)
- **ImportedFromBlender (10):** `Anim_Run_Basic`, `Anim_Sit_On_Chair` (+ 6 retargeted variants), `SKM_Intermediate_Body_Male`, `SK_Intermediate_Skeleton_Male`
- **Retargeting (`Content/MRPGT/Retargeting/` — 12 Assets):** `IK_Manny`, `IK_Orlando`, `IK_Vivian`, `RTG_Manny_To_Orlando`, `RTG_Manny_To_Vivian`, `SKM_OrlandoCombined_MH`, `SKM_Vivian_Combined_MH`, and 5 `PA_Vivian_Combined_*_MH` PhysicsAssets.
- **MetaHuman Facial Performances (`Content/MRPGT/MetaHuman/` — 56 Assets):** `ABP_Face`, `AS_EyeBlinks`, plus 27 `AS_MHP_*` and 26 `MHP_*` lip-sync dialogue assets covering every voiced quest/trader/bandit line (e.g., `HelloTraveller`, `RescuePrincessPam`, `StoneAcreFarmBandit`, `KingArthurDied`, `SomeCallItJunk`, `YourMoneyOrYourLife`).

---

### 3.5 Dynamic Books (`Content/MRPGT/Dynamic_Books/` — 85 Assets)

An interactive, Skyrim-style diegetic 3D book reader:
- **Core Blueprints & Interface (5):** `BP_Book_Template_Dynamic`, `BP_Book_Template_Static`, `BP_Notebook_Dynamic`, `BP_Notebook_Static`, `BPI_Interactable`
- **UI & Localization (2):** `BookControlsWidget`, `ST_Books` (StringTable of book contents), `Font_CustomFont`
- **Dynamic Text Rendering (1):** `CRT_Flipping_Page_Class` (`CanvasRenderTarget2D` that rasterizes left/right/flipping page text onto the page UV at runtime)
- **Skeletal Rig & Page-Turn Animations (23):**
  - Skeletons (3): `SK_Binding_Notebook`, `SK_Base_Pages_Notebook`, `SK_Flipping_Page_Notebook`
  - Meshes (15): `SM_Notebook`, `SKM_Binding_Notebook`, `SKM_Base_Pages_Notebook` (`3` + Skeleton/PhysicsAsset), `SKM_Flipping_Page_Notebook` (`1`, `3` + Skeleton/PhysicsAsset) + 4 `Anim_*Notebook3_*` clips
  - Animations (5): `AS_Binding_Notebook_Open`, `AS_Base_Pages_Notebook_Open`, `AS_Flipping_Page_Notebook_Open`, `AS_Flipping_Page_To_LHS_Notebook`, `AS_Flipping_Page_To_RHS_Notebook`
- **Audio (9):** `S_Open_Book_Mono` (+ Cue), `S_Close_Book_Mono` (+ Cue), `S_Flipping_Page_Mono` (+ Cue), `SW_FlipPage`, `SW_FlipPage2`, `SW_FlipPage3`
- **Materials (12) & Textures (20):** `M_Base_Lit`, `M_Base_Unlit_Emissive`, 10 `MI_*` (blue/grey/red leather bindings, lit/unlit base & flipping pages), leather & worn paper PBR sets
- **Standalone Demo Harness (12):** `BP_PlayerCharacter`, `IMC_Default`, 8 Demo `IA_*`, `W_Demo_HUD`, `T_Crosshair_Green_D`

---

### 3.6 Lockpicking Minigame (`Content/MRPGT/Lockpicking_Minigame/` — 67 Assets)

A Bethesda-style radial tumbler + tension-wrench lockpicking minigame rendered via SceneCapture to a UI RenderTarget:
- **Core Blueprints & Components (6):** `BP_Minigame_Lockpicking`, `BP_Door_Lockable`, `BPI_Interactable`, `AC_Lockpicking`, `AC_Lockpicking_Successful`, `WBP_Minigame_Lockpicking`
- **Difficulty & Feedback & Text (3):** `E_Lock_Difficulties` (Enum), `FFE_Lockpicking` (ForceFeedbackEffect), `ST_HUD_Lockpicking` (StringTable)
- **Render Target & Materials (9):** `RT_Minigame_Lockpicking`, `M_Minigame_Lockpicking`, `M_Base_Lit`, `M_Base_Unlit_Emissive`, 5 `MI_*` (`MI_Door`, `MI_Lockpicking_Housing`, `MI_Lockpicking_Lock`, `MI_Lockpicking_Lockpick_01_Merged`, `MI_Lockpicking_Lockpick_02`)
- **Meshes (7) & Textures (16):** `SM_Door`, `SM_DoorFrame`, `SM_Lockpicking_Housing`, `SM_Lockpicking_Lock`, `SM_Lockpicking_Lockpick_01_Bottom`, `SM_Lockpicking_Lockpick_01_Top`, `SM_Lockpicking_Lockpick_02` + 4 PBR texture sets (D/M/N/R)
- **Audio (9):** `SA_Door`, `S_Door_Open_Mono` (+ Cue), `S_Door_Close_Mono` (+ Cue), `S_Lockpick_Feedback_Mono` (+ Cue), `S_Lockpick_Break_Mono` (+ Cue)
- **Standalone Demo (17):** `Level_Demo.umap`, `BP_GameMode`, `BP_PlayerCharacter`, `BP_PlayerController`, `WBP_Demo_HUD`, `IMC_Default`, 10 Demo `IA_*`, `T_Crosshair_Green_D`

---

### 3.7 World, DaySequence/CelestialVault, Water & Rendering (`Levels/` 16 + `Rendering/` 5 + `Materials/` 239)

- **Levels (`Content/MRPGT/Levels/` — 6 `.umap` + 10 `.uasset`):**
  - `MainMenuLevel.umap` (+ `MainMenuLevel_BuiltData`) — Menu backdrop
  - `SmallWorld_MH.umap` (**EditorStartupMap**, primary MetaHuman open world) & `SmallWorld.umap` (+ 7 landscape layer infos: `Material_A..E`, `Material_Blend`, `Foliage_Remover`)
  - `OtherWorld_MH.umap` & `OtherWorld.umap` (secondary travel realm via `BP_Teleporter`; + 2 layer infos: `Grass`, `Soil`)
  - `TestingLevel_MH.umap` (sandbox test gym)
- **Day/Night Celestial Setup (verified in `SmallWorld_MH.umap` & `DateActor.uasset`):**
  - Instantiates `/Script/CelestialVault.CelestialVaultDaySequenceActor` (`DSCA_CelestialVault`) with `DaySequenceCollectionAsset`, `DaySequenceTime`, `CelestialStarCatalog`, `MoonDiscComponent`, `MoonLightComponent`, `MoonAge`, and `MI_Moon`.
  - `Blueprints/DateActor.uasset` tracks calendar date/time and drives `SunMoonDaySequenceActor` (also integrates with `WaitingWidget` time-skip and `BP_TemperatureVolume` diurnal temperature shifts).
- **Water & Fluid Setup (verified in `SmallWorld_MH.umap`, `Rendering/Water/`, and `MedievalBuildings01/EpicGamesContent/WaterPlane/`):**
  - `SmallWorld_MH.umap` instantiates `/Script/Water.WaterZone`, `WaterBodyLake_1` (`WaterBodyLakeComponent`), `WaterBodyRiver_1` (`WaterBodyRiverComponent`), `CompositeWaterBodyTexture`, and `WaterBrushManager`.
  - `Rendering/Water/` provides `GerstnerWaves_Lake1`, `Water_Material_Lake2`, `Water_Material_River_To_Lake_Transition1`.
  - `Rendering/` root provides `TestExposureCurve`, `TestExposureCurve1`.
  - `MedievalBuildings01/EpicGamesContent/WaterPlane/` also contains legacy ocean/lake/translucent water planes (`BP_OceanWater`, `M_OceanWater_1`, `M_TranslucentWater`, `M_Water_Still`, and 3 example `.umap`s).
- **Landscape & Materials (`Materials/` — 239 assets):**
  - `AutoLandscapeMaterial` with slope/height auto-blending, runtime virtual textures (`MountainVT`), landscape grass types, Megascans surfaces (`ForestGround`, `MossyCreekStones`, `Snow`, `Nordic_Beach_Rocks`), 32 `MasterMaterials`, 98 `MaterialInstances`, 25 UI `MaterialInstances`, 1 `MaterialParameterCollection`, 1 `SubsurfaceProfile`.

---

### 3.8 User Interface (`Content/MRPGT/UserInterface/` — 94 Assets + 9 Subsystem Widgets)

- **Fonts (34):** 17 Font + FontFace pairs (`BlackCastleMF`, `Cardinal`, `Cardinal-Alternate`, `Carlito` Regular/Bold/Italic/BoldItalic, `Eadui`, `GothicLeaf`, `HamletOrNot2`, `MedievalSharp` Regular/Bold/Oblique/BoldOblique, `Morris_Initials`, `SIDHN___`) supporting runtime user font choice (`FontChoiceWidget`).
- **All 60 `UserInterface/WidgetBlueprints/` Screens:**
  - *Main Menu, Save/Load & Settings (11):* `MainMenuWidget`, `OptionsMenuWidget`, `SaveGameWidget`, `LoadGameWidget`, `SavedGameWidget`, `QualityWidget`, `ScreenResolutionWidget`, `FontChoiceWidget`, `InputMappingWidget`, `KeyboardWidget`, `CreditsWidget`
  - *Character Sheet, Status & Survival (14):* `CharacterMainWidget`, `CharacterGeneralWidget`, `CharacterInfoWidget`, `CharacterStatusWidget`, `CharacterConditionWidget`, `CharacterDiseaseWidget`, `CharacterDiseasesWidget`, `CharacterEnchantmentWidget`, `CharacterEnchantmentsWidget`, `CharacterSpellEffectWidget`, `CharacterSpellEffectsWidget`, `CharacterSkillWidget`, `CharacterSkillsWidget`, `WaitingWidget`
  - *Quests & Perks (11):* `CharacterQuestsWidget`, `CharacterQuestWidget`, `CharacterQuestObjectiveWidget`, `PerkWidget`, `PerksAlchemyWidget`, `PerksArcheryWidget`, `PerksBlankWidget`, `PerksDestructionWidget`, `PerksShieldsWidget`, `PerksStealthWidget`, `PerksSwordsWidget`
  - *Inventory, Crafting, Enchanting, Trade & Containers (5):* `ItemMainWidget`, `ItemListWidget`, `ItemWidget`, `ItemInfoWidget`, `ItemPreviewWidget` (reused across Inventory/Buy/Sell/Take/Store/Craft/Enchant via `InventoryModeEnum` & `ItemsColumnConfigDataTable`)
  - *Spells & Favourites (7):* `SpellsMainWidget`, `SpellListWidget`, `SpellWidget`, `SpellInfoWidget`, `SpellPreviewWidget`, `FavouritesMainWidget`, `FavouriteWidget`
  - *Dialogue, HUD & Notifications (12):* `DialogueMainWidget`, `DialogueResponseWidget`, `DetectabilityWidget` (stealth eye), `DarkScreenWidget`, `MenuNavigationWidget`, `ColumnOptionsMainWidget`, `ColumnOptionWidget`, `GenericMessageBoxWidget`, `MessageBoxWidget`, `MessagesWidget`, `MessageWidget`, `MessageNoFadeWidget1`
- **Subsystem Widgets (9 additional):** `WBP_Map`, `WBP_Map_Icon`, `WBP_Minimap`, `WBP_Minimap_Icon`, `WBP_Compass`, `WBP_Compass_Icon`, `WBP_Waypoint` (`Blueprints/MapSystem/`), `BookControlsWidget` (`Dynamic_Books/`), `WBP_Minigame_Lockpicking` (`Lockpicking_Minigame/`).

---

### 3.9 Audio, VFX & Art Libraries (`Audio/`, `FX/`, `StaticMeshes/`, `SkeletalMeshes/`, `Textures/`, `DemoContent/`, `MedievalBuildings01/`)

- **Audio (`Audio/` — 232 assets):** 108 gameplay `SoundWaves` + 29 `Dialogue` waves, 63 gameplay `SoundCues` + 29 `Dialogue` cues, 2 `SoundAttenuations`, 1 `ConcurrencySettings`.
- **FX (`FX/` — 86 assets):** 13 Niagara systems/materials: `ConjureFood`, `ConjureLight`, `Empty`, `EnchantedItem`, `Fireball`, `FlameThrowing`, `HealSelf`, `MagicArrow`, `MagicShield`, `MagicSphere`, `MagicalEnergy`, `SenseLife`, `Snow`.
- **Art Bulk (`MedievalBuildings01` 2,262 + `SkeletalMeshes` 714 + `DemoContent` 1,061 + `Textures` 543 + `StaticMeshes` 182 = 4,762 assets, 17.33 GiB):** Modular medieval architecture, layered armor/clothing/hair/cape/cloak meshes (Male_D / Female_A), Wolf & Horse meshes, weapons/potions/food/camping props, and 143 RPG icons. **In Foreplay Stage B**, we will build clean-room procedural / glTF 2.0 / `foreplay-polyamour` kitbashed vertical-slice assets and open CC0 PBR/audio placeholders rather than copying any proprietary UE `.uasset` binaries.

---

## 4. Legacy UE Pattern -> Better Foreplay Rust / Bevy 0.20 / WGSL Design

> **Licensing Boundary (`AGENTS.md`):** Runtime crates (`foreplay-ir`, `foreplay-core`, `foreplay-physics`, `foreplay-render`, `foreplay-audio`, and new `foreplay-ai`) MUST stay **`MPL-2.0`**. Editor/export/verifier tooling stays **`GPL-3.0-only`**.

| Legacy UE 5.8 Pattern (`MooreSRPGTemplate`) | Problems in Legacy UE Design | Better Foreplay Rust / Bevy 0.20 / WGSL Design | Target Foreplay Crate / Module |
|---|---|---|---|
| **365 Blueprints + 52 Blueprint Interfaces + 70 Enums + 50 Structs** | Blueprint VM overhead; runtime interface dispatch; circular ref risk; no compile-time exhaustiveness on 70 enums. | Strongly typed Rust `struct`s & `enum`s as Bevy 0.20 `Component`s / `Resource`s / `Event`s; `serde` RON/JSON data assets loaded via `foreplay-ir` (`Fscn`) with exhaustive `match` checks and zero VM overhead. | `foreplay-ir` + `templates/moores-rpg/` |
| **44 DataTables (`WorldItems`, `WorldQuests`, `WorldDialogues`, etc.) with `_MH` forks** | Duplicated `_MH` vs non-`_MH` tables; stringly-typed row lookups; brittle schema migrations. | Unified, typed `RpgRegistry` resource deserialized from validated `.ron`/`.json` tables (`ItemId`, `SpellId`, `QuestId`, `DialogueId`, `NpcId` newtypes) with referential-integrity validation at load time. | `templates/moores-rpg/src/data/` |
| **15 AnimBPs + 61 BlendSpaces + 205 Montages duplicated 4× (`Male`/`Female`/`_MH`) + partial `PoseSearch` hooks** | 4× asset bloat; rigid state-machine transitions; separate rigs for Classic vs MetaHuman. | Single canonical `Skeleton3D` + runtime retargeting + **`PoseSearchDatabase`** (`MotionSample`, `MotionQuery`, `MotionCostWeights`, `InertialBlendState`) combined with **`AnimationTree`** (`AnimationNodeBlendSpace1D/2D`, `AnimationNodeOneShot`, `AnimTreeTransition`) and typed `AnimNotifyWindow` intervals (replaces all 6 `ANS_*`). | `foreplay-core::ik_motion` + `foreplay-core::anim_tree` |
| **2 Behavior Trees + 4 Blackboards + 61 Services + 54 Tasks (`ArtificialIntelligence/`)** | Heavy per-tick Blueprint service polling (61 `BTService_*` polling distances/states every frame); misplaced tasks in `Services/`. | New **`foreplay-ai`** (`MPL-2.0`) crate: cache-friendly flat-array `BehaviorTree` + typed `Blackboard` + **Event-Driven Perception** (`SightSensor`, `HearingSensor`, `ThreatTable` updated on spatial hash/Rapier triggers instead of 61 polling services) + `NavMesh3D` pathing from `foreplay-core::navigation`. | **`foreplay-ai`** (new `MPL-2.0` crate) + `foreplay-core::navigation` |
| **77 `IA_*` + 14 `IMC_*` + `PMIC_Game` + `InputTrigger_MovementInputEnabled`** | Fragmented per-menu IMC assets with duplicated `_KB`/`_GP`/`_M` sub-actions; legacy `DefaultInput.ini` leftovers. | Hierarchical `InputContextStack` (`Gameplay`, `Mounted`, `UiNav`, `Inventory`, `Trade`, `Crafting`, `Enchanting`, `Reading`, `Lockpicking`) with unified `ActionId` enum, chord/hold/deadzone modifiers, movement-lock gate, and JSON user-rebind profiles. | `foreplay-core` (input context state machine) |
| **`CelestialVaultDaySequenceActor` + `DateActor` + `TestExposureCurve`** | Heavy Sequencer track evaluation + actor-bound sky dome; coupled calendar state. | Deterministic `WorldClock` + `CelestialEphemeris` (Julian day, solar azimuth/elevation, lunar phase `MoonAge`, starfield catalog) feeding a **physically based Bruneton/Hillaire WGSL atmospheric scattering + moon + starfield sky pass** and auto-exposure LUT in `foreplay-render`. | `foreplay-render` (new `celestial_sky.rs` + WGSL) + `templates/moores-rpg/` |
| **`WaterBodyLake` + `WaterBodyRiver` + `GerstnerWaves_Lake1` + `Water_Material_River_To_Lake_Transition1` + `NiagaraFluids`** | Heavy UE Water plugin spline-brush landscape deformation + multiple legacy `WaterPlane` duplicates. | Unified **WGSL Gerstner + FFT-normal water shader** (depth-based Beer-Lambert absorption, Snell refraction, planar/SSR reflections, river flowmap advection, shoreline foam) + analytical CPU/GPU wave height sampler (`sample_water_height(x, z, t)`) for Rapier buoyancy & swimming (`WaterBodyCollision` volume). | `foreplay-render` (new `water_wgsl.rs` + WGSL) + `foreplay-physics` |
| **`Lockpicking_Minigame` (SceneCapture -> `RT_Minigame_Lockpicking` -> `WBP_Minigame_Lockpicking`)** | Full extra scene capture render pass just to draw 3 meshes over HUD; tightly coupled `AC_Lockpicking` state. | Pure deterministic **`LockpickingStateMachine`** in `foreplay-core` (sweet-spot angle, tolerance by `LockDifficulty`, tension torque, pick durability/breakage, haptic/audio cues) rendered directly via lightweight secondary viewport camera/overlay pass in `foreplay-render` / `egui`. | `foreplay-core` (minigame FSM) + `foreplay-render` |
| **`Dynamic_Books` (`CanvasRenderTarget2D` + 3 skeletal meshes + page-turn anims)** | Expensive runtime `CanvasRenderTarget` redraws + 3 synchronized skeletal meshes per book. | **`BookReaderStateMachine`** in `foreplay-core` (pagination over `text_server.rs` shaped glyphs, page-flip spring curve `t ∈ [0,1]`) + single procedural curled-page mesh vertex shader in `foreplay-render` compositing crisp SDF/MSDF text atlas. | `foreplay-core` (`text_server` + book FSM) + `foreplay-render` |
| **60 UMG `WidgetBlueprints` + 7 `MapSystem` WBPs + 34 Fonts** | Duplicated widget trees; render-to-texture actor hacks (`BP_ItemRenderToTexture`, `BP_SpellRenderToTexture`); mixed gamepad/mouse focus bugs. | Unified **`RpgUiStateMachine`** + `foreplay-core::ui_layout` (`ControlLayoutNode`) / `egui` Studio-quality medieval skin: single data-driven `ItemGridScreen` parameterized by `InventoryMode` (Inventory/Buy/Sell/Take/Store/Craft/Enchant), vector/SDF compass & fog-of-war minimap, and unified focus-ring navigation for KB/Mouse/Gamepad. | `foreplay-core::ui_layout` + `templates/moores-rpg/src/ui/` |
| **`BP_CombatManager` + `BP_EquipmentManager` + 10 `DT_*` + Spells/Projectiles** | Monolithic character Blueprints (`BP_Character` / `BP_Character_MH`); manual socket attach structs. | Modular Bevy ECS systems: `CombatStats`, `DamageEvent { kind: DamageType, amount, source }`, `EquipmentSlots` (10+ typed slots with `AllowedSlots` validation), `HitboxWindow` driven by `AnimNotifyWindow`, `Projectile` + `HomingGuidance` on `foreplay-physics` collision layers (`Projectile`, `Player`, `NPC`, `HeightChecks`, `Volume`). | `foreplay-physics` + `templates/moores-rpg/src/combat/` |
| **Survival (`Hunger`, `Thirst`, `Tiredness`, `Coldness`, `BP_TemperatureVolume`, `BP_Campfire`, `BP_Bed`) & `SG_SavedGame`** | UE `USaveGame` binary blob coupled to BP struct versions. | Deterministic `SurvivalMeters` + `TemperatureField` (ambient diurnal curve + `Campfire`/`TemperatureVolume` heat sources) + versioned, schema-migrated `SaveGameV1` JSON/MessagePack snapshots (`SG_GameOptions`, `SG_SavedGame`, `SG_SavedGameList`) with atomic write & checksum. | `templates/moores-rpg/src/survival/` & `save/` |
| **Audio (`SoundCues`, `SoundAttenuations`, `MetaHuman` lip-sync)** | Proprietary `.uasset` cues & heavy MetaHuman rig solely for 26 dialogue lines. | `foreplay-audio::spatial3d` + `codecs` (OGG/WAV) with distance attenuation curves, concurrency voice stealing, and lightweight phoneme/viseme blendshape timeline (`LipSyncTrack`) driving face morph targets. | `foreplay-audio` + `foreplay-core::animation` |

---

## 5. Stage B Implementation Roadmap & Zero-Gap Parity Gates

All waves follow **RustPorts Discipline** (`AGENTS.md`): tag every wave `[mechanical]` or `[semantic]`, clear 100% of `todo!()` before wave commit, keep runtime crates strictly `MPL-2.0`, and gate each wave on `cargo test` + `foreplay-verifier` adversarial `proptest` suites.

### Wave 1 — Foundation: `foreplay-ai` Crate, Input Context Stack & Core RPG Data Model `[semantic]`
- [ ] **1.1** Scaffold `crates/foreplay-ai` (`MPL-2.0`): `BehaviorTree`, `BtNode` (Selector, Sequence, Parallel, Decorator, Task, Service), `Blackboard`, `BtStatus`, `PerceptionSystem` (sight cone, hearing radius, threat decay), and `PatrolSpline` integration with `foreplay-core::navigation::NavMesh3D`.
- [ ] **1.2** Add `InputContextStack` + `ActionBinding` + rebindable user profile serialization in `foreplay-core` covering all **14 `IMC_*` contexts** and **77 `IA_*` actions** with movement-lock gating (`InputTrigger_MovementInputEnabled`).
- [ ] **1.3** Scaffold `templates/moores-rpg/` with strongly typed Rust equivalents of all **70 Enums**, **50 Structs**, **10 DamageTypes**, and validated RON/JSON loaders for all **44 DataTable schemas** (`Items`, `Spells`, `Quests`, `Dialogues`, `NPCs`, `Perks`, `Skills`, `Diseases`, `LootTables`, `Crafting`, `Waypoints`).
- **Parity Gate 1:** `cargo test -p foreplay-ai -p foreplay-core` passes; 100% of 44 DataTable schemas round-trip serialize/deserialize with zero schema gaps; `foreplay-verifier` proptest verifies `InputContextStack` push/pop invariants and BT tick determinism.

### Wave 2 — Motion Matching (`PoseSearchDatabase`), `AnimationTree` & Combat/Equipment Core `[semantic]`
- [ ] **2.1** Extend `foreplay-core::ik_motion::PoseSearchDatabase` & `foreplay-core::anim_tree::AnimationTree` with `AnimNotifyWindow` tracks (replacing all 6 `ANS_*`: attack queueing, melee/ranged active frames, chargeable spell, stagger, movement-input lock) and runtime skeleton retargeting (collapsing 4× Male/Female/MH duplication to 1×).
- [ ] **2.2** Implement `CombatManager` + `EquipmentManager` in `templates/moores-rpg`: all 12 humanoid combat stances (H2H, 2H, Dual Melee, Sword+Shield, Melee+Spell LH/RH, Dual Spell, Spell+Shield, Ranged Bow, Mounted), light/power attack combos, block, parry, directional dodge, stamina/mana/health, and all 10 `DamageType` resistances.
- [ ] **2.3** Wire `foreplay-physics` custom collision layers matching `DefaultEngine.ini` (`Projectile`, `Player`, `NPC`, `HeightChecks`, `Volume`, `WaterBodyCollision`), melee sweep hitboxes, ballistic/homing spell projectiles (`Fireball`, `MagicArrow`, `MagicSphere`, `ShieldSpell`, `ConjureLight`), and `MountController` (`BP_Horse`).
- **Parity Gate 2:** All 52 montage archetypes & 14 locomotion blendspace modes represented in `PoseSearchDatabase` + `AnimationTree`; proptest verifies zero negative-HP/infinite-stamina/invalid-slot states across 10,000 randomized combat command sequences.

### Wave 3 — NPC AI Archetypes, Dialogue, Quests, Economy, Crafting & Survival `[mechanical]` + `[semantic]`
- [ ] **3.1** Port `BT_Humanoid_NPC` and `BT_NonHumanoid_NPC` (plus all 4 Blackboard schemas, 61 service predicates, and 54 task actions) into `foreplay-ai` compositions for Humanoid Combatant, Follower, QuestGiver, QuestSubject, Trader, and Wolf archetypes.
- [ ] **3.2** Implement Dialogue state machine (charisma checks, branching responses, colour coding, dialogue fear, viseme lip-sync cues), Quest tracker (objectives, stages, rewards), Trade/Container/Loot-table generator, Crafting (`BP_Forge`), Alchemy, Enchanting (`BP_EnchantedItem`), and 6 Perk Trees (`Alchemy`, `Archery`, `Destruction`, `Shields`, `Stealth`, `Swords`).
- [ ] **3.3** Implement Survival & World Systems: `Hunger`, `Thirst`, `Tiredness`, `Coldness`, `Disease` effects, `TemperatureVolume`, deployable `Campfire`/`TentBedroll`, `Bed` sleep/wait, `Harvestable` nodes, `Trap`, `Teleporter` (realm travel `SmallWorld` <-> `OtherWorld`), and versioned `SaveGame` (`Options`, `SavedGame`, `SavedGameList`).
- **Parity Gate 3:** Headless simulation test runs full quest loop (accept -> travel -> fight bandit/wolf -> loot -> trade -> craft -> rest -> save -> reload) with byte-identical post-reload state checksum.

### Wave 4 — Celestial Day/Night Sky, WGSL Water & Open-World Vertical Slice `[semantic]`
- [ ] **4.1** Implement `CelestialSkyPass` in `foreplay-render` (WGSL Rayleigh/Mie atmospheric scattering, sun/moon ephemeris, `MoonAge` phase rendering, starfield catalog, `WorldClock` + `DateActor` calendar + time-skip, extended-range auto-exposure).
- [ ] **4.2** Implement `WaterPass` in `foreplay-render` (WGSL Gerstner wave vertex displacement, river flowmap advection, lake-to-river transition blending, Beer-Lambert depth absorption, refraction/reflection, shoreline foam) + synchronized CPU wave-height query for buoyancy & swimming.
- [ ] **4.3** Assemble clean-room `SmallWorld` & `OtherWorld` `.fscn` vertical-slice levels with terrain auto-blending, medieval village hub, river/lake water bodies, patrol splines, spawn points, and spatialized 3D audio (`foreplay-audio`).
- **Parity Gate 4:** WGSL shaders compile and validate cleanly via `naga`/`wgpu`; 24-hour diurnal cycle and water height queries pass numerical stability & continuity tests; frame-time benchmark meets target budget.

### Wave 5 — Diegetic Minigames (`Lockpicking`, `Dynamic_Books`), Full RPG UI Suite & Map System `[mechanical]`
- [ ] **5.1** Implement `LockpickingStateMachine` in `foreplay-core` (all `E_Lock_Difficulties`, sweet-spot math, torque tension, pick breakage, force feedback/audio cues) + diegetic 3D lock overlay renderer.
- [ ] **5.2** Implement `BookReaderStateMachine` in `foreplay-core` (`text_server` pagination, `ST_Books` localization, page-turn spring animation, `TakeBook`/`CloseBook`/`NextPage`/`PreviousPage` bindings) + curled-page shader.
- [ ] **5.3** Implement all RPG UI screens via `foreplay-core::ui_layout` / `egui`: Main Menu, Options (Quality/Resolution/Fonts/KeyRebind), Save/Load, Character Sheet (General/Status/Diseases/Enchantments/SpellEffects/Skills/Quests/Perks), Unified Inventory/Trade/Container/Craft/Enchant grid, Spells & Favourites wheel, Dialogue, Stealth Detectability eye, Waiting modal, Notifications, World Map, Minimap, and Compass with custom waypoints.
- **Parity Gate 5:** 100% of 60 UI screens + 9 subsystem widgets reachable via both Mouse/KB and Gamepad navigation without focus traps; `foreplay-verifier` fuzzes lockpicking, book pagination, and UI state transitions for zero panics.

### Wave 6 — End-to-End Parity Verification & `foreplay-harness` MCP Automation `[semantic]`
- [ ] **6.1** Expose `moores-rpg` headless playtest hooks in `foreplay-harness` (JSON-RPC/MCP) for automated smoke tests across all levels (`MainMenu`, `SmallWorld`, `OtherWorld`, `TestingLevel`).
- [ ] **6.2** Run full `foreplay-verifier` adversarial suite (combat determinism, AI deadlock detection, save/load round-trip fuzzing, physics collision channel isolation, shader validation) and license audit (`MPL-2.0` vs `GPL-3.0-only`).
- **Parity Gate 6 (Zero-Gap Release Gate):** `cargo test --workspace` green, 0 `todo!()` remaining, 0 proprietary `.uasset` binaries in repo, 100% feature parity checklist signed off.
