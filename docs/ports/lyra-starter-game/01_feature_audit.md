# Epic Lyra Starter Game (`LyraStarterGame` UE 5.9) — Stage A Feature Audit & Stage C Clean-Room Architecture Report

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Source UE Project:** `/Users/xmacbookm5/Documents/Unreal Projects/LyraStarterGame` (audited read-only in-place; **zero `.uasset`/`.umap` files copied** into Foreplay)  
> **Extract Manifest:** [ue_extract.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/lyra-starter-game/ue_extract.json)  
> **Stage C Runtime Implementation:** [experience.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/experience.rs) (`MPL-2.0`) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/lib.rs)  
> **Stage C Tier-0 Template:** [templates/lyra-modular-shooter/](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/lyra-modular-shooter/README.md)  
> **Audit Scope:** `.uproject`, `Config/*.ini`, `Source/LyraGame/**`, and `Plugins/GameFeatures/{ShooterCore, TopDownArena, ShooterExplorer}/**`.

---

## 1. Executive Summary & Disk Footprint

`LyraStarterGame` is Epic Games' flagship **Unreal Engine 5.9** (`FileVersion: 3`, `EngineAssociation: "5.9"`) modular multiplayer game architecture reference. Rather than hardcoding shooter rules into a monolithic `GameMode` and `Character` class, Lyra decomposes gameplay into hot-pluggable **Experiences** (`ULyraExperienceDefinition`), **GameFeature Plugins** (`ShooterCore`, `TopDownArena`, `ShooterExplorer`), **PawnData** archetypes, **GameplayTag-routed Enhanced Input** (`ULyraInputConfig`), and a **weighted `CameraModeStack`**.

At the same time, direct C++ inspection reveals concrete Unreal Engine 5 architectural flaws and unfinished `//@TODO` stubs—including leaked GameFeature activations, editor-only (`#if WITH_EDITOR`) plugin refcounting, unimplemented dynamic input unbinding (`RemoveAdditionalInputConfig`), and an inverted `.Last()` bug in `GetBlendInfo()`. Foreplay's Stage C clean-room implementation in [experience.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/experience.rs) delivers all of Lyra's modular superpowers atop `bevy_ecs` `0.20` while eliminating those C++ bugs via deterministic `ExperienceActivationReceipt`s, transactional rollback, and strict FILO teardown.

### 1.1 Project Manifest (`LyraStarterGame.uproject`)
- **Modules (2):** `LyraGame` (`Runtime`, `Default`, extra deps `DeveloperSettings`, `Engine`) and `LyraEditor` (`Editor`, `Default`).
- **Plugins (74 enabled, 8 legacy VR/XR/PhysX/ResonanceAudio explicitly disabled):**
  - **Modular Gameplay Core:** `GameFeatures`, `ModularGameplay`, `ModularGameplayActors`, `GameplayAbilities`, `EnhancedInput`, `DataRegistry`, `AsyncMixin`, `ControlFlows`, `GameplayMessageRouter`.
  - **UI & Frontend Architecture:** `CommonUI`, `CommonGame`, `CommonUser`, `CommonLoadingScreen`, `CommonStartupLoadingScreen`, `GameSettings`, `GameSubtitles`, `UIExtension`, `PocketWorlds`.
  - **Networking, Audio & Rendering:** `ReplicationGraph`, `SignificanceManager`, `AESGCMHandlerComponent`, `DTLSHandlerComponent`, `OnlineServicesNull`, `OnlineServicesOSSAdapter`, `OnlineSubsystemSteam`, `Metasound`, `AudioModulation`, `Niagara`, `Water`, `GeometryScripting`, `Reflex`.
  - **Bundled GameFeature Plugins:** `ShooterCore`, `ShooterMaps`, `TopDownArena`, `ShooterExplorer`, `ShooterTests` (plus `GameplayStateTree`, `SmartObjects`, `ContextualAnimation`, `GameplayInteractions`).

### 1.2 Global Disk Footprint & Dual-Tier Split
Measured directly across `/Users/xmacbookm5/Documents/Unreal Projects/LyraStarterGame`:

| Directory | Files | Total Size (MB) | Notes |
|---|---:|---:|---|
| `Content/` (Base Game) | 2,967 | 1,817.78 | **Tier-0 logic/data:** `46.99 MB`; **Tier-1 heavy media:** `1,770.80 MB` |
| `Plugins/` (Total) | 6,173 | 600.41 | Includes `GameFeatures/` (`5,841` files / `218.86 MB`) + `LyraExampleContent` (`79` files / `370.86 MB`) + 13 modular framework plugins (`10.69 MB`) |
| `Source/` (C++ & Build Rules) | 496 | 1.73 | `482` `.h`/`.hpp`/`.cpp` files (`244` classes, `22` numeric `FeelSpec` knobs in `ue_extract.json`) + `.cs` files |
| `Config/` (`.ini` Defaults) | 46 | 0.15 | Engine, Game, Input, GameplayTags, DeviceProfiles, Localization |

**`Content/` Category Breakdown (2,967 files, `ue_extract.json`):**
- **Tier-1 Heavy Media (`1,770.80 MB`, never copied raw):** `texture` (`264` / `1,012.71 MB`), `audio` (`948` / `306.30 MB`), `animation` (`530` / `140.42 MB`), `vfx` (`45` / `86.63 MB`), `material` (`571` / `78.84 MB`), `other` (`308` / `74.53 MB`), `static_mesh` (`41` / `64.37 MB`), `skeletal_mesh` (`9` / `6.99 MB`).
- **Tier-0 Logic & Data (`46.99 MB`):** `ui` (`172` / `43.88 MB`), `blueprint` (`8` / `1.27 MB`), `ability_gas` (`25` / `1.05 MB`), `input` (`38` / `0.66 MB`), `level` (`3` / `0.11 MB`), `data` (`5` / `0.01 MB`).

**`Plugins/GameFeatures/` Breakdown (5,841 files, `218.86 MB`):**

| GameFeature Plugin | Files | Size (MB) | Purpose |
|---|---:|---:|---|
| `ShooterMaps` | 5,332 | 175.29 | World Partition / HLOD shooter arenas (`L_Expanse`, `L_Convolution_Blockout`, `L_FiringRange_WP`) |
| `ShooterCore` | 293 | 26.06 | Core shooter experiences, weapons, aim assist, accolades, elimination/control-point processors |
| `TopDownArena` | 104 | 11.26 | Top-down bomber arena camera, movement, bomb attributes, procedural grid arena |
| `ShooterTests` | 59 | 3.47 | Automated functional, network, input, and animation Gauntlet test actors |
| `ShooterExplorer` | 53 | 2.78 | Adventure/exploration layer building atop `ShooterCore` (StateTree AI, SmartObjects, map/inventory UI) |

---

## 2. Config Defaults, GameplayTags & Input Architecture (`Config/*.ini`)

### 2.1 `Config/DefaultEngine.ini`
- **Core Classes:** `GameEngine=/Script/LyraGame.LyraGameEngine`, `UnrealEdEngine=/Script/LyraEditor.LyraEditorEngine`, `AssetManagerClassName=/Script/LyraGame.LyraAssetManager`, `WorldSettingsClassName=/Script/LyraGame.LyraWorldSettings`, `LocalPlayerClassName=/Script/LyraGame.LyraLocalPlayer`, `GlobalDefaultGameMode=/Game/B_LyraGameMode.B_LyraGameMode_C`.
- **Iris Replication Spatial Filters:** `/Script/IrisCore.ObjectReplicationBridgeConfig` sets `DefaultSpatialFilterName=Spatial`, mapping `Pawn` to `Spatial` while keeping `Info`, `PlayerState`, and `SimObject` unspatially replicated (`None`) and excluding `LevelScriptActor` (`NotRouted`).
- **Physics & Networking:** `bSubstepping=False`, `MaxSubstepDeltaTime=0.016667`, `MaxSubsteps=6`, `net.MaxRPCPerNetUpdate=10`, `net.PingExcludeFrameTime=1`, `net.AllowAsyncLoading=1`, `net.DelayUnmappedRPCs=1`, `ConfiguredInternetSpeed=200000`.
- **Renderer:** `NearClipPlane=3.0`, `r.DynamicGlobalIlluminationMethod=1` (Lumen), `r.ReflectionMethod=1`, `r.Shadow.Virtual.Enable=1`, `r.AntiAliasingMethod=4` (TSR), `r.Substrate=1`, `r.CustomDepth=3`.

### 2.2 `Config/DefaultGame.ini`
- **GameFeature Policy:** `GameFeaturesManagerClassName=/Script/LyraGame.LyraGameFeaturePolicy`.
- **Asset Manager Scanning:** Scans primary types `Map`, `LyraGameData`, `PrimaryAssetLabel`, `GameFeatureData`, `LyraExperienceDefinition` (`/Game/System/Experiences`), `LyraUserFacingExperienceDefinition` (`/Game/System/Playlists`), `LyraLobbyBackground`, and `LyraExperienceActionSet`.
- **GAS Globals (`/Script/GameplayAbilities.AbilitySystemGlobals`):** `ReplicateActivationOwnedTags=True`, `PredictTargetGameplayEffects=False`, `MinimalReplicationTagCountBits=5`, and explicit failure tags `Ability.ActivateFail.{Cooldown, Cost, Networking, TagsBlocked, TagsMissing}`.
- **Input Thrashing Protection:** `bEnableInputMethodThrashingProtection=True`, limit `30` switches per `3.0s` (`1.0s` cooldown).

### 2.3 GameplayTags (`Config/DefaultGameplayTags.ini` + Plugin Tag INIs)
- **Base `DefaultGameplayTags.ini` (`99` tags extracted across `Config/*.ini`):**
  - `Ability.Type.{Action.{ADS, Dash, Drop, Emote, Grenade, Jump, Melee, Reload, WeaponFire}, Info.ShowLeaderboard, Passive.{AutoReload, AutoRespawn, ChangeQuickbarSlot}, StatusChange.{Death, Spawning}}`
  - `InputTag.{Jump, Ability.{Dash, Heal, Melee, Quickslot.Drop}, Weapon.{ADS, Fire, FireAuto, Grenade, Reload}}`
  - `UI.Layer.{Game, GameMenu, Menu, Modal}`, `HUD.Slot.{ExtraEquipment, InfrequentAbilities, LeftSideTouch*, RightSideTouch*, RespawnTimer}`
  - `Platform.Trait.{Input.{PrimarlyController, HasStrictControllerPairing, PrimarlyTouchScreen, SupportsMouseAndKeyboard, HardwareCursor}, ...}`
- **Plugin Tag Extensions:**
  - `ShooterCoreTags.ini` (**61 tags**): `Event.Movement.*`, `HUD.Slot.{EliminationFeed, Equipment, ModeStatus, PerfStats.*, Reticle, TeamScore, TopAccolades}`, `InputTag.Ability.{Emote, Interact, Quickslot.*, ShowLeaderboard, ToggleInventory, ToggleMap, ToggleMarkerInWorld}`, `Lyra.ShooterGame.Accolade.Elimination{Chain, Streak}.*`, `ShooterGame.GamePhase.{Warmup, Playing, PostGame}`.
  - `TopDownArenaTags.ini` (**8 tags**): `Ability.ActivateFail.CellAlreadyContainsBomb`, `GameplayCue.TopDownArenaGame.*`, `TopDownArena.ExtensionPoint.{AbilityBar, Players, StatsBar}`.
  - `ShooterExplorerTags.ini` (**44 tags**): `Explorer.SmartObject.{Activity.*, Event.*, Interact.*, Slot.Sync.*, State.*}`, `Explorer.Mood.{Awesome, Angry, Grumpy, Happy, None}`.

### 2.4 `Config/DefaultInput.ini`
- Sets `DefaultPlayerInputClass=/Script/LyraGame.LyraPlayerInput` and `DefaultInputComponentClass=/Script/LyraGame.LyraInputComponent`.
- Configures gamepad stick deadzones (`0.25`) and mouse sensitivity (`0.07`), `DefaultViewportMouseLockMode=LockOnCapture`, and `bEnableUserSettings=True` (`LyraInputUserSettings`).

---

## 3. Core C++ Modular Architecture Audit (`Source/LyraGame/**`)

### 3.1 Experiences & GameFeature Actions (`GameModes/` & `GameFeatures/`)
- **Experience Resolution Precedence (`ALyraGameMode::HandleMatchAssignmentIfNotExpectingOne`):**
  1. URL Options (`?Experience=...`)
  2. PIE Developer Settings override (`ULyraDeveloperSettings::ExperienceOverride`)
  3. Command line (`-Experience=...`)
  4. Map `ALyraWorldSettings::DefaultGameplayExperience`
  5. Dedicated server playlist / default fallback (`B_LyraDefaultExperience`).
- **Data Composition (`ULyraExperienceDefinition` + `ULyraExperienceActionSet`):**
  - Instead of Blueprint inheritance (explicitly blocked past 1 level in `ULyraExperienceDefinition::IsDataValid`), experiences compose `GameFeaturesToEnable`, `DefaultPawnData`, `Actions` (`TArray<TObjectPtr<UGameFeatureAction>>`), and reusable `ActionSets` (`LAS_ShooterGame_SharedInput`, `LAS_ShooterGame_StandardComponents`, `LAS_ShooterGame_StandardHUD`).
- **Loading & Activation Pipeline (`ULyraExperienceManagerComponent`):**
  - Replicates `CurrentExperience` (`OnRep_CurrentExperience`), transitions through `ELyraExperienceLoadState` (`Unloaded -> Loading -> LoadingGameFeatures -> LoadingChaosTestingDelay -> ExecutingActions -> Loaded -> Deactivating`), loads asset bundles (`Equipped`, `Client`, `Server`), activates `GameFeaturePlugins`, runs actions (`OnGameFeatureRegistering` -> `OnGameFeatureLoading` -> `OnGameFeatureActivating`), and broadcasts `OnExperienceLoaded_{HighPriority, Normal, LowPriority}`.
- **Action Suite (`Source/LyraGame/GameFeatures/`):**
  - `UGameFeatureAction_AddAbilities`: Watches `UGameFrameworkComponentManager` for `NAME_ExtensionAdded` / `ALyraPlayerState::NAME_LyraAbilityReady`, grants `ULyraAbilitySet`s, `UGameplayAbility`s, and `UAttributeSet`s per target `ActorClass`.
  - `UGameFeatureAction_AddInputBinding`: Binds additional `ULyraInputConfig` data assets onto pawns via `ULyraHeroComponent::AddAdditionalInputConfig`.
  - `UGameFeatureAction_AddInputContextMapping`: Registers `UInputMappingContext`s with priority into `UEnhancedInputLocalPlayerSubsystem` and `UEnhancedInputUserSettings`.
  - `UGameFeatureAction_AddWidgets`: Pushes `FLyraHUDLayoutRequest`s onto `UI.Layer.*` and `FLyraHUDElementEntry`s into `UIExtensionSystem` slots (`HUD.Slot.*`).
  - `UGameFeatureAction_AddGameplayCuePath` + `ULyraGameFeaturePolicy`: Observer hooks adding/removing `GameplayCueNotifyPaths` and triggering `ULyraHotfixManager`.
- **Observed C++ Bugs & `//@TODO` Gaps in Lyra:**
  1. `LyraExperienceManagerComponent.cpp:25` (`//@TODO: Handle deactivating game features, right now we 'leak' them enabled`) & line `386` (`//@TODO: This should be handled FILO as well`).
  2. `LyraExperienceManagerComponent.cpp:395` (`//@TODO: Ensure proper handling of a partially-loaded state too`) — no transactional rollback if an action fails mid-activation.
  3. `LyraExperienceManager.cpp:19-54`: `GameFeaturePluginRequestCountMap` refcounting only executes inside `#if WITH_EDITOR` (`if (GIsEditor)`); shipping builds unconditionally return `true` in `RequestToDeactivatePlugin`, risking premature unloading of shared plugins.
  4. `LyraExperienceManagerComponent.cpp:327`: Process-global `OnGameFeatureRegistering` / `OnGameFeatureLoading` mutation leaks across multiple PIE worlds.

### 3.2 `PawnData`, InitState Chain & Tag-Routed Input (`Character/` & `Input/`)
- **`ULyraPawnData` (`LyraPawnData.h`):** Non-mutable `UPrimaryDataAsset` binding `PawnClass`, `TArray<ULyraAbilitySet*> AbilitySets`, `ULyraAbilityTagRelationshipMapping* TagRelationshipMapping`, `ULyraInputConfig* InputConfig`, and `TSubclassOf<ULyraCameraMode> DefaultCameraMode`.
- **4-Stage InitState Synchronization (`ULyraPawnExtensionComponent` + `ULyraHeroComponent`):**
  - Coordinates asynchronous replication arrival (`Pawn`, `Controller`, `PlayerState`, `PawnData`, `InputComponent`) through `InitState_Spawned -> InitState_DataAvailable -> InitState_DataInitialized -> InitState_GameplayReady` via `IGameFrameworkInitStateInterface`.
- **Tag-Routed Input (`ULyraInputConfig` + `ULyraInputComponent` + `ULyraHeroComponent`):**
  - Separates `NativeInputActions` (`Move`, `Look.Mouse`, `Look.Stick`, `Crouch`, `AutoRun`) from `AbilityInputActions` (`InputAction -> InputTag`), binding every ability input to generic `Input_AbilityInputTagPressed(FGameplayTag)` / `Input_AbilityInputTagReleased(FGameplayTag)` handlers.
- **Observed C++ Gap:** `LyraHeroComponent.cpp:334-337`: `RemoveAdditionalInputConfig` is completely unimplemented (`//@TODO: Implement me!`), so deactivating a GameFeature leaves ability input bindings dangling on the pawn!

### 3.3 `CameraModeStack` & Penetration Avoidance (`Camera/`)
- **`ULyraCameraModeStack` (`LyraCameraMode.h/.cpp`):**
  - Maintains `CameraModeStack` ordered top (`[0]`) to bottom (`Last()`, clamped to `BlendWeight = 1.0f`).
  - **Smooth Interruption Preservation (`PushCameraMode`):** If a pushed mode already exists lower in the stack, computes its current visible contribution `ExistingStackContribution = prod(1 - w_i) * w_target` and promotes it to index `0` starting from that exact weight + inverted `BlendAlpha`, eliminating camera snaps on mid-blend reversals (e.g., ADS -> Hip -> ADS).
  - **Top-Down Contribution Culling (`UpdateStack`):** Evaluates `BlendFunction` (`Linear`, `EaseIn`, `EaseOut`, `EaseInOut` with `BlendExponent`), and as soon as any layer reaches `BlendWeight >= 1.0f`, calls `OnDeactivation()` and removes all lower layers.
  - **Bottom-Up Blend (`BlendStack`):** Starts at the bottom layer and blends upward (`Location`, normalized delta `Rotation`/`ControlRotation`, and `FieldOfView`).
- **`ULyraCameraMode_ThirdPerson`:** Evaluates pitch-driven `TargetOffset` curves, smooth crouch eye-height interpolation (`CrouchOffsetBlendMultiplier = 5.0`), and 7 `FLyraPenetrationAvoidanceFeeler` rays (`bDoPredictiveAvoidance`, `PenetrationBlendInTime = 0.1s`, `PenetrationBlendOutTime = 0.15s`).
- **Observed C++ Bug:** `LyraCameraMode.cpp:460`: `GetBlendInfo(OutWeightOfTopLayer, OutTagOfTopLayer)` fetches `CameraModeStack.Last()` (the *bottom* base layer!) instead of `CameraModeStack[0]` (the actual top layer).

### 3.4 AbilitySystem, Executions, Game Phases & Teams (`AbilitySystem/`, `Weapons/`, `Teams/`)
- **Ability Input Processing (`ULyraAbilitySystemComponent`):** Buffers `InputPressedSpecHandles`, `InputHeldSpecHandles`, and `InputReleasedSpecHandles` per frame in `ProcessAbilityInput()`, handling `OnInputTriggered`, `WhileInputActive`, and `OnSpawn` policies plus `ELyraAbilityActivationGroup` exclusivity (`Independent`, `Exclusive_Replaceable`, `Exclusive_Blocking`).
- **`ULyraAbilitySet`:** Grants attributes, abilities (tagged onto `DynamicSpecSourceTags` via `InputTag`), and gameplay effects atomically, returning `FLyraAbilitySet_GrantedHandles` for clean revocation via `TakeFromAbilitySystem()`.
- **Attributes & Executions (`ULyraHealthSet`, `ULyraCombatSet`, `ULyraDamageExecution`):**
  - Replicated `Health`, `MaxHealth`, `BaseDamage`, `BaseHeal` plus un-replicated meta-attributes `Damage` and `Healing` (`HideFromModifiers` on `Health` so only executions mutate it).
  - `ULyraDamageExecution` captures snapshotted `BaseDamage`, queries `ULyraTeamSubsystem::CanCauseDamage()` for team/self damage rules, and multiplies by `ILyraAbilitySourceInterface::GetDistanceAttenuation()` and `GetPhysicalMaterialAttenuation()`.
- **Weapons (`ULyraRangedWeaponInstance`, `ULyraGameplayAbility_RangedWeapon`, `ULyraWeaponStateComponent`):**
  - Heat-driven spread (`HeatToSpreadCurve`, `HeatToHeatPerShotCurve`, `HeatToCoolDownPerSecondCurve`), movement/stance spread multipliers (`StandingStill`, `Crouching`, `JumpingOrFalling`, `Aiming`), sweep-fallback bullet traces, and server-confirmed screen-space hit markers.
- **Nested Game Phases (`ULyraGamePhaseSubsystem`) & Team Tag Stacks (`ULyraTeamSubsystem`, `FGameplayTagStackContainer`):**
  - Supports nested phases (`ShooterGame.GamePhase.Playing` + child phase; starting a sibling ends non-ancestors while preserving shared ancestors) and `FFastArraySerializer`-replicated `FGameplayTagStack` counters per team/player/item.

---

## 4. `Plugins/GameFeatures/` Modular Showcase Audit

1. **`ShooterCore` (`293` files, `26.06 MB`):**
   - `ExplicitlyLoaded: true`, `BuiltInInitialFeatureState: "Registered"`.
   - Defines core shooter Experiences (`B_LyraShooterGame_ControlPoints`, `B_ShooterGame_Elimination`, `B_ShooterGame_Perf`), reusable ActionSets (`LAS_ShooterGame_SharedInput`, `LAS_ShooterGame_StandardComponents`, `LAS_ShooterGame_StandardHUD`), `UAimAssistInputModifier` (dual inner/outer reticle pull + slow with async visibility traces), accolade message processors (`AssistProcessor`, `ElimChainProcessor` with `4.5s` chain window, `ElimStreakProcessor`), and `TDM_PlayerSpawningManagmentComponent`.
2. **`TopDownArena` (`104` files, `11.26 MB`):**
   - Completely swaps the game genre via modular plugin activation: registers `ULyraCameraMode_TopDownArenaCamera` (lofted overhead camera evaluating `BoundsSizeToDistance` over `ArenaWidth`/`ArenaHeight` `1000x1000`), `UTopDownArenaAttributeSet` (`BombsRemaining`, `BombCapacity`, `BombRange`, `MovementSpeed`), `UTopDownArenaMovementComponent`, and arena phase rules (`Phase_Warmup`, `Phase_Playing`, `Phase_PostGame`) without touching shooter core code.
3. **`ShooterExplorer` (`53` files, `2.78 MB`):**
   - Declares explicit plugin dependency on `ShooterCore` in `ShooterExplorer.uplugin` (`"Enabled": true`), layering StateTree AI companion behavior (`L_STT_FollowPlayer`), SmartObject world interactions (`Explorer.SmartObject.*`), and adventure HUD actions (`IA_Interact`, `IA_ToggleInventory`, `IA_ToggleMap`, `IA_ToggleMarkerInWorld`) atop the shooter base.

---

## 5. Legacy UE5 Lyra Pattern -> Cleaner Foreplay Rust / Bevy `0.20` Design

| UE5 Lyra Subsystem & Source | Legacy UE5 Bottleneck / Bug | Cleaner Foreplay Rust / Bevy `0.20` Design (`MPL-2.0`) | Foreplay Location |
|---|---|---|---|
| `ULyraExperienceDefinition` + `ULyraExperienceActionSet` (`GameModes/`) | Blueprint 1-level subclassing hacks; soft-object string lookups & editor-only asset bundle metadata | Pure-data `ExperienceDefinition` + `ExperienceActionSet` structs (`serde` JSON/RON-serializable) validated deterministically before touching `World` | `foreplay-core::experience` |
| `ULyraExperienceManagerComponent` + `ULyraExperienceManager` (`GameModes/`) | **Leaks enabled GameFeatures** (`//@TODO`), **no FILO deactivation**, **no partial-load rollback**, `#if WITH_EDITOR`-only plugin refcounts | Transactional `ExperienceManager` with topological dependency DAG resolution, cycle detection, cross-target refcounting, mid-activation rollback, and strict FILO `ExperienceActivationReceipt` teardown | `foreplay-core::experience` |
| `UGameFeatureAction_*` (`GameFeatures/`) | Mutates process-global subsystems; relies on `UGameFrameworkComponentManager` reflection string hooks | Explicit enum `GameFeatureAction` (`InjectComponents`, `GrantAbilitySet`, `BindInputTagConfig`, `RegisterWidgetLayout`, `RegisterCameraMode`) keyed by numeric handles for O(1) exact undo + late-spawned entity hydration | `foreplay-core::experience` |
| `ULyraPawnData` + `ULyraInputConfig` + `ULyraHeroComponent` (`Character/`, `Input/`) | 4-stage `InitState` polling boilerplate; `RemoveAdditionalInputConfig` unimplemented (`//@TODO`) | `PawnData` + `InputTagConfig` + `InputTagRouter` ECS component with handle-keyed overlay layers (`add_overlay` / `remove_overlay`) and deterministic `Pressed`/`Held`/`Released` ability queues | `foreplay-core::experience` |
| `ULyraCameraMode` + `ULyraCameraModeStack` (`Camera/`, `TopDownArena/`) | UObject heap instance cache per mode; `GetBlendInfo()` bug reads `.Last()` (bottom) instead of `[0]` (top) | Value-type `CameraModeStack` ECS component supporting `ThirdPersonOffset`, `FirstPersonAds`, `TopDownArena`, `DeathOrbit`, exact curve inversion (`invert_weight`), top-down culling (`weight >= 1.0`), corrected `top_blend_info()`, and `FeelSpecKnob` export | `foreplay-core::experience` + `foreplay-core::camera_rig` |
| `ULyraAbilitySet` + `ULyraHealthSet` + `ULyraDamageExecution` (`AbilitySystem/`) | Heap `UAttributeSet` UObjects; non-deterministic rollback; server-only macro guards | Already matched & surpassed by `foreplay-abilities` (`AbilitySystemComponent`, `RpgDamageExecution`, `GameplayTagContainer`, bit-exact `AbilitySystemSnapshot`) | `foreplay-abilities` |
| `UGameplayMessageSubsystem` + `UIExtensionSystem` (`Plugins/`) | Weak-object delegate multicast soup with orphaned phase observers (`//@TODO` in `LyraGamePhaseSubsystem.h:60`) | Typed Bevy `0.20` `EntityEvent` triggers (`SignalDispatched`) + sorted deterministic `ExperienceUiRegistry` with handle-based removal | `foreplay-core::{lib, experience}` |
| `ULyraRangedWeaponInstance` + `ULyraWeaponStateComponent` (`Weapons/`) | Frame-dependent spread interpolation & UE trace callbacks | Deterministic fixed-tick ballistics, recoil/sway springs, lag-compensated `HitboxHistoryRing`, and typed `HitFeedbackEvent` | `foreplay-fps` + `foreplay-net` |

---

## 6. Stage C Implementation & Verification Summary

- **Implemented in [crates/foreplay-core/src/experience.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/experience.rs) (`MPL-2.0`, exported via `pub mod experience;` in [crates/foreplay-core/src/lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/lib.rs)):**
  - `ExperienceDefinition`, `ExperienceActionSet`, `GameFeaturePlugin`, `GameFeatureRegistry`, `ExperienceManager`, `ExperienceActivationReceipt`, and all 5 `GameFeatureAction` variants (`InjectComponents`, `GrantAbilitySet`, `BindInputTagConfig`, `RegisterWidgetLayout`, `RegisterCameraMode`) with topological dependency sorting, cycle rejection, refcounting, late-spawned entity hydration, transactional mid-activation rollback, and strict FILO deactivation.
  - `PawnData`, `InputTagConfig`, `InputTagBinding`, `InputTagRouter`, `AbilitySetSpec`, `AbilityTagRelationship`, and `RoutedInputDispatch`.
  - `CameraModeStack`, `CameraModeSpec`, `CameraModeKind` (`ThirdPersonOffset`, `FirstPersonAds`, `TopDownArena`, `DeathOrbit`), `CameraBlendFunction` (`Linear`, `EaseIn`, `EaseOut`, `EaseInOut` + analytical `invert_weight`), `CameraModeView`, top-down opaque culling, and `FeelSpecKnob` export.
- **Tier-0 Template Scaffold Created:** [templates/lyra-modular-shooter/README.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/lyra-modular-shooter/README.md) & [templates/lyra-modular-shooter/lyra_experience.json](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/templates/lyra-modular-shooter/lyra_experience.json) (zero `.uasset` files).
- **Clean-Room Verification:** Zero proprietary code or binary assets copied; `foreplay-core` remains strictly `MPL-2.0` under `edition = "2024"` with `missing_debug_implementations` and `clippy --all-targets -- -D warnings` passing cleanly.
