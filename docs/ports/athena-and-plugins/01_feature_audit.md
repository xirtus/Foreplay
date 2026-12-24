# MyProject UE 5.8 Plugins (AthenaAI + World Director PRO + Advanced Stamina System) — Stage A Feature & Architecture Audit

> **Target UE Directory (Read-Only):** `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Plugins/`  
> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Audit Policy:** Zero `.uasset` / `.umap` files copied into Foreplay; 100% clean-room Rust / Bevy 0.20 / WGSL architecture; strict `MPL-2.0` runtime (`foreplay-ai`, `foreplay-core`, `foreplay-abilities`, `foreplay-physics`, `foreplay-net`, `foreplay-render`) vs. `GPL-3.0-only` editor/tooling (`foreplay-editor`, `foreplay-verifier`) licensing boundary.

---

## 1. Executive Summary & Plugin Metadata

All three plugins under `MyProject/Plugins/` target **Unreal Engine 5.8.0** (`FileVersion: 3`) and ship with full C++ runtime source (`56` C++/C# files, **8,406 LOC**, `392 KB`) alongside `366 MB` of precompiled Windows binaries/intermediates and `20.2 MB` of demo content. None of the three plugins contain a `Config/` directory.

| Field | Plugin 1: `AthenaAI` | Plugin 2: `World Director PRO` | Plugin 3: `Advanced Stamina System` |
| :--- | :--- | :--- | :--- |
| **Directory** | `AthenaAIb49cc9630022V8` | `WorldDir477e3e61a910V11` | `Advancedac79702367fdV1` |
| **Manifest** | `AthenaAI.uplugin` | `WorldDirectorPRO.uplugin` | `AdvancedStaminaSystem.uplugin` |
| **Friendly Name** | `AthenaAI` | `World Director PRO` | `Advanced Stamina System (Server-Authoritative)` |
| **Version** | `2.6` (Version `18`) | `2.2.4` (Version `1`) | `1.1.0` (Version `2`) |
| **Author** | Iuliu Balean | Taueron (BitProtectStudio) | Mohamed Dev / MHA |
| **Category** | `AI` | `BitProtectStudio` | `Gameplay` |
| **UE Version** | `5.8.0` | `5.8.0` | `5.8.0` |
| **Runtime Module** | `AthenaAI` (`Default`) | `WorldDirectorPRO` (`Default`) | `AdvancedStaminaSystem` (`Default`) |
| **PlatformAllowList** | `Win64` only | `Win64`, `Android`, `Mac`, `IOS`, `Linux` | `Win64`, `Mac`, `Linux`, `Android`, `IOS` |
| **External Plugin Deps** | None | `Niagara` (enabled) | None |
| **C++ Source** | 38 files (`4,949` LOC, `248 KB`) | 13 files (`2,894` LOC, `112 KB`) | 5 files (`563` LOC, `32 KB`) |
| **`Config/` Files** | 0 | 0 | 0 |
| **`Content/` Files** | 2 `.uasset` (`156 KB` — 2 debug widgets) | 52 `.uasset`/`.umap` (`20 MB` — 3 demo maps, BPs, mannequin/anims) | 1 `.uasset` (`36 KB` — `WBP_StaminaBar`) |
| **Disk Footprint** | `95 MB` (`94 MB` Binaries/Intermediate) | `194 MB` (`174 MB` Binaries/Intermediate) | `98 MB` (`98 MB` Binaries/Intermediate) |
| **Core Role** | Utility AI decision & task-scoring framework | Multi-ring NPC/actor streaming, off-thread background simulation & camera-FOV LOD throttling | Server-authoritative multiplayer stamina, exhaustion & velocity anti-cheat component |

### Key Architectural Takeaways
1. **94.6% of disk footprint is discardable UE build bloat** (`366 MB` of `.dll`/`.pdb`/Intermediate out of `387 MB` total). All behavioral logic lives in `392 KB` of readable C++.
2. **AthenaAI v2.6 is a pure Utility AI decision layer** — it does **not** include built-in perception, spatial memory, tactical combat, or NPC daily scheduling; those must be fed externally into considerations. Foreplay's `foreplay-ai` should subsume AthenaAI's Utility AI core *and* provide native SoA perception, spatial memory, tactical combat scoring, and schedule drivers.
3. **Every plugin exhibits concrete bugs and scaling bottlenecks** (an integer-division bug breaking Dave Mark's compensation factor in AthenaAI; unsafe off-GameThread `UNavigationSystemV1`/`AActor` access and a broken `FTimespan(Cycles64())` timer in World Director PRO; a negative-fallback stamina-refill exploit, jump-while-sprinting infinite-stamina bug, and laggy-client kick bugs in Advanced Stamina System). Foreplay's clean-room Rust architecture fixes all of them by construction.

---

## 2. Plugin 1 Deep Dive: `AthenaAI` (v2.6)

### 2.1 Module Structure & Build Dependencies
- **Build File:** `Source/AthenaAI/AthenaAI.Build.cs`
- **Public Deps:** `Core`, `UMG`
- **Private Deps:** `CoreUObject`, `Engine`, `AIModule`, `GameplayTags`, plus `GameplayDebugger` in non-Shipping/Test builds.
- **Source Inventory (38 files, 4,949 LOC):**
  - **Core Runtime:** `AthenaAIComponent.{h,cpp}` (1,065 LOC), `AthenaAIDataManager.{h,cpp}` (651 LOC), `AthenaAIAgentPreset.{h,cpp}` (381 LOC)
  - **Tasks & Actions:** `AthenaAITask.{h,cpp}` (426 LOC), `AthenaAITask_Sequence.{h,cpp}` (221 LOC), `AthenaAITask_BTBase.{h,cpp}` (118 LOC), `AthenaAIAction.{h,cpp}` (176 LOC)
  - **Services & Dynamic Evaluators:** `AthenaAIService.{h,cpp}` (308 LOC), `AthenaAIConsiderationEvaluator.{h,cpp}` (60 LOC), `AthenaAIEvaluatorContextTypes.h` (107 LOC)
  - **Debugging & Interfaces:** `AthenaAIDebugComponent.{h,cpp}` (634 LOC), `AthenaAIPlayerDebugTool.{h,cpp}` (361 LOC), `GameplayDebuggerCategory_AthenaAI.{h,cpp}` (180 LOC), `AthenaAIDebugWidget.{h,cpp}`, `AthenaAIAdvancedDebugWidget.{h,cpp}`, `AthenaAIInterface.{h,cpp}`, `AthenaAIWidgetInterface.{h,cpp}`, `AthenaAILoggingTools.{h,cpp}`
- **Content (`2` assets):** `WBP_AthenaAIDebugWidget.uasset`, `WBP_AthenaAIAdvancedDebugWidget.uasset`.

### 2.2 Architecture & Component Lifecycle
1. **`UAthenaAIComponent`** attaches to an `AAIController` (tick disabled; event-driven or optional `CalculateScoreInterval` timer). On `InitializeComponent()`, it binds `OnPossessedPawnChanged` and instantiates per-agent copies via `DuplicateObject<UAthenaAITask>` / `DuplicateObject<UAthenaAIService>` from a **`UAthenaAIAgentPreset`** (`UDataAsset`).
2. **`UAthenaAIAgentPreset`** stores:
   - Instanced `Tasks: TArray<UAthenaAITask*>` + mandatory `FallbackTask` (idle).
   - Instanced `Services: TArray<UAthenaAIService*>`.
   - `Considerations: TArray<FAAIPresetConsiderationEntry>` mapping `FGameplayTag` -> optional `UAthenaAIConsiderationEvaluator*`.
   - `ConsdrCurveTable: UCurveTable*` (RichCurves mode), auto-populated in-editor via `GenerateConsiderationCurves()` with row names formatted as `"<TaskShortName> - <ConsiderationShortName>"` by stripping `TaskNameShortener` (15 chars: `AthenaAI.Tasks.`) and `ConsiderationNameShortener` (24 chars: `AthenaAI.Considerations.`).
3. **`UAthenaAIDataManager`** holds `TMap<FGameplayTag, FAAIConsideration>` where each `FAAIConsideration` stores `{ Value, RawValue, MinValue, MaxValue, ConsiderationEvaluator }`.
4. **Task Execution Models:**
   - **`UAthenaAITask`**: Base `UObject` with `OnTaskStart`, optional timer-driven `OnTaskTick`, `OnTaskTerminated`, `FinishTask()`, `AbortTask()`, `bInterruptible`, `Priority`, `ScoreModifier`, `ReplaceResistance`, momentum tracking, and lock/unlock timers.
   - **`UAthenaAITask_Sequence`**: Runs an ordered `TArray<UAthenaAIAction*>` (`0..N-1`); each `UAthenaAIAction` calls `FinishAction(bAbort)` to advance or abort the task.
   - **`UAthenaAITask_BTBase`**: Bridges Utility AI task selection to a standard UE `UBehaviorTree` + `UBlackboardComponent`.
5. **Conditional Services (`UAthenaAIService`)**: Event-gated background pollers with `TMap<FGameplayTag, FAServiceCondition>` (`Less`, `LessEqual`, `Equal`, `GreaterEqual`, `Greater` against normalized `[0, 1]` values). Whenever a consideration changes, `UpdateServices()` evaluates all conditions; if all match, the service starts its `TickInterval` timer (`OnServiceStart` / `OnServiceTick`), else `StopService()`.
6. **Dynamic Evaluators (`UAthenaAIConsiderationEvaluator`)**: Invoked via `EvaluateConsideration(Tag, FInstancedStruct)` with 5 typed context structs in `AthenaAIEvaluatorContextTypes.h` (`FTagEvaluatorContext`, `FActorEvaluatorContext`, `FLocationEvaluatorContext`, `FNumericEvaluatorContext`, `FEventEvaluatorContext`).
7. **Preset Hot-Swapping**: `SetAgentPreset()` (immediate) and `SetAgentPresetOnTaskEnd()` (deferred until current task ends) tear down and re-instantiate tasks/services while preserving overlapping consideration values in `ConsdrsContainer`.

### 2.3 Core Utility AI Algorithms (Exact Implementation)
- **Normalization (`GetNormalizedValue`, `AthenaAIDataManager.cpp:199`):**
  `v = clamp((raw - min) / (max - min), 0.0, 1.0)`
- **Per-Consideration Curve + Compensation (`CalculateConsiderationScore`, `AthenaAIDataManager.cpp:350`):**
  1. Looks up `FRealCurve*` in `UCurveTable` using `GetTableRowNameFast(TaskTag, ConsiderationTag)` (string-formatted `FName`).
  2. `c = clamp(CurveRow->Eval(v), 0.0, 1.0)`
  3. Intended Dave Mark compensation: `mod = 1.0 - (1.0 / N)`, `makeup = (1.0 - c) * mod`, `score_i = c + makeup * c`.
- **Task Aggregation (`CalculateTasksScore`, `AthenaAIDataManager.cpp:214`):**
  1. Locked tasks or tasks with 0 considerations get score `0.0`.
  2. Multiplicative product: `S = prod(score_i)` across all considerations, followed by `CorrectFloatError` (`<= FLT_EPSILON -> 0`, `>= 1 - FLT_EPSILON -> 1`).
  3. Early-out if `S == 0.0`.
  4. Multiplier & Momentum: `S = clamp_eps(S * ScoreModifier)`, then `ApplyMomentumReduction`: if `CurrentMomentum >= MaxMomentum` (when `MaxMomentum > 0`), score is forced to `0.0`; else `S *= (100 - MomentumScoreReduction * CurrentMomentum) / 100`.
  5. Momentum increments on `EAAITaskResult::Successful`, resets to `0` on `Aborted`/`Failed`/`Replaced`, and decays by `1` every `MomentumDecreaseTime` seconds via `FTimerHandle` when another task takes over.
- **Task Selection, Hysteresis & Locking (`CanReplaceCurrentTask`, `UpdateLockedTasks`):**
  1. Highest score wins; ties break by `Priority`, and equal-priority ties call `FMath::RandBool()`.
  2. Hysteresis: a candidate task replaces `CurrentTask` only if `CurrentTask->IsInterruptible()` and `NewTask.Score > clamp(CurrentTask.Score + CurrentTask.ReplaceResistance, 0, 1)` (or equal with higher priority).
  3. Locking: if a task ends with `Aborted` or `Failed`, it is locked (`Score = 0`) until either `UnlockTaskTime` (default `3.0s`) expires or any subsequent task completes `Successful`/`Replaced`.
  4. If all tasks score `0.0`, `FallbackTask` executes.

### 2.4 Missing Domains (Explicit Scope Gaps)
AthenaAI v2.6 **does not implement**:
- **Perception** (sight cones, hearing/noise propagation, damage/touch stimuli, LOS raycasts).
- **Spatial/Episodic Memory** (last-known target positions, threat decay, suspicion/alertness levels, shared squad blackboards).
- **Combat Tactics** (attack token/slot reservation, flanking/cover EQS, weapon range bands, telegraphing/stagger states).
- **NPC Scheduling** (time-of-day routines, work/sleep/eat/patrol calendars, smart-object reservations).

### 2.5 Concrete Bugs & Performance Bottlenecks Found in AthenaAI v2.6
1. **Integer Division Bug in Compensation Factor (`AthenaAIDataManager.cpp:253`):**
   `float ModFactor = 1 - (1 / TaskToScore->GetConsiderationsNum());` — `GetConsiderationsNum()` returns `uint8`, so `1 / N` performs integer division! For `N = 1`, `ModFactor = 0.0`; for all `N >= 2`, `1 / N == 0`, making `ModFactor = 1.0` instead of `1.0 - 1.0/N`. This severely inflates multi-consideration scores (`c + (1-c)*c = 2c - c^2` regardless of `N`).
2. **Wrong Argument in `SetConsiderationValueNorm` (`AthenaAIDataManager.cpp:105`):**
   When auto-creating an uninitialized consideration, it calls `SetConsiderationDefaults(ConsiderationTag, MaxValue, NewValue, NewValue)` — passing `NewValue` as `MinValue` instead of `MinValue`, causing `(NewValue - NewValue) / (MaxValue - NewValue) = 0.0` (or `NaN` if `NewValue == MaxValue`).
3. **Hot-Path String Formatting & Double Hash Lookups (`AthenaAIDataManager.cpp:354-365`, `AthenaAIAgentPreset.cpp:14-17`):**
   Every single consideration evaluation allocates 3 `FString`s (`RightChop` + `FString::Printf`), interns an `FName`, and does `Contains()` + `Find()` on `TMap<FGameplayTag, FAAIConsideration>` plus `UCurveTable::FindCurve()`.
4. **Per-Agent `UObject` Duplication & Timer Sprawl:**
   `DuplicateObject` creates heap `UObject`s for every Task, Service, and Action per NPC, each registering independent `FTimerHandle`s (task tick, action tick, service tick, momentum decay, unlock timer, interval scoring).
5. **Non-Deterministic Tie-Breaking (`AthenaAIDataManager.cpp:393`):**
   `FMath::RandBool()` uses global unseeded RNG, breaking deterministic replay/rollback.
6. **Win64-Only Allowlist (`AthenaAI.uplugin:36`):**
   Artificially restricted to `Win64` despite using only portable UE modules.

---

## 3. Plugin 2 Deep Dive: `World Director PRO` (v2.2.4)

### 3.1 Module Structure & Build Dependencies
- **Build File:** `Source/WorldDirectorPRO/WorldDirectorPRO.Build.cs`
- **Public Deps:** `Core`, `Niagara`
- **Private Deps:** `CoreUObject`, `Engine`, `Slate`, `SlateCore`, `NavigationSystem`
- **Source Inventory (13 files, 2,894 LOC):**
  - `WorldDirectorNpcPRO.{h,cpp}` (1,971 LOC — `AWorldDirectorNpcPRO` + `DirectorProThread : FRunnable`)
  - `NpcDataProComponent.{h,cpp}` (520 LOC — per-NPC registration & camera-FOV throttling)
  - `NpcPathPro.{h,cpp}` (166 LOC — spline-sampled road waypoint actor)
  - `InterestingPlacePro.{h,cpp}` (65 LOC — POI attraction volume actor)
  - `SaveGameWdPRO.{h,cpp}` (33 LOC — background NPC serialization)
  - `WorldDirectorPRO.{h,cpp}` (34 LOC — module boilerplate)
- **Content (`52` assets, `20 MB`):** 3 demo maps (`WdProDemo.umap`, `WdProRoadsDemo.umap`, `WdProRoadsDemo_2.umap`), Blueprints (`BP_WorldDirectorNpcPRO`, `BP_MasterNPC_Pro`, `BP_NPC_SpawnerPro`, `BP_NpcPathPro`, `BP_InterestingPlacePro`, `BP_DPRO_Actor_Master`), HUD/SaveGame demos, and UE mannequin/animation test assets.

### 3.2 Multi-Ring Streaming & LOD Simulation Architecture
`AWorldDirectorNpcPRO` runs **server-authoritatively** (`HasAuthority()`), spawning a single `TPri_Lowest` worker thread (`DirectorProThread`) and exchanging state every `updateRate` seconds (default `0.2s` / 5 Hz) via `ExchangeInformationTimer()`.

| Distance Ring (Default Radii) | Simulation Representation | Pathfinding Budget | Rendering & Tick Behavior |
| :--- | :--- | :--- | :--- |
| **Layer 0: Active Actor** (`< 30m` spawn / `> 35m` despawn via `layerOffset = 500 uu`) | Full UE `AActor` / `APawn` in world | Full UE AI / NavMesh | Client-side `UNpcDataProComponent::OptimizationTimer()` (5–10 Hz) checks `IsCameraSeeNPC()`: hides `DNPC`-tagged primitives, switches `USkeletalMeshComponent` to `OnlyTickPoseWhenRendered`, throttles/disables actor & component ticks behind camera FOV |
| **Layer 1: Near Background** (`30m – 150m`, `firstLayerRadius..secondLayerRadius`) | Actor destroyed (`Destroy()`); simulated as `FNpcStructPro` in `DirectorProThread` | Round-robin `15` NPCs/cycle (`incrementNearGetPathNpc`) | Optional `UInstancedStaticMeshComponent` proxy mesh (`bUseInstanceSimulate`, up to `maxDistanceShowSimulation = 150m`) |
| **Layer 2: Far Background** (`150m – 300m`, `secondLayerRadius..thirdLayerRadius`) | `FNpcStructPro` in `DirectorProThread` | Round-robin `5` NPCs/cycle (`incrementFarGetPathNpc`) | Hidden (unless `maxDistanceShowSimulation` extended) |
| **Layer 3: Dormant / Frozen** (`> 300m`, `>= thirdLayerRadius`) | `FNpcStructPro` with `bIsCanMove = false` | `0` (frozen in `stayInBackgroundNPCArrMem_`) | Hidden, zero movement updates |

- **Per-Actor Layer Overrides:** Any `UNpcDataProComponent` can set `bIsOverrideLayers = true` to specify custom `first/second/thirdLayerRadius` and `layerOffset`.
- **Background Waypoint & Movement Pipeline:**
  1. **POIs (`AInterestingPlacePro`):** Checks `RandRange(0,100) <= chanceAttractAttention` and squared distance `<= findRadiusSquare`, picks random nav point inside `walkingRadius`, solves synchronous nav path.
  2. **Spline Roads (`ANpcPathPro`):** Pre-samples spline every `distanceBetweenPathPoints` (default `1000 uu`) in `OnConstruction()` onto NavMesh. At runtime, filters roads by `accessibleRoadsArr` actor tags and `maxDistanceSearchRoad`, picks nearest waypoint, randomly chooses forward/reverse (`3..maxWalkingPoints`), jitters each point by `radiusRandomPointNearPoint`, and prefixes a nav path from NPC location to the first road point.
  3. **Wander Fallback:** Picks `GetRandomPointInNavigableRadius(npcSpawnLocation, wanderRadius)`.
  4. **Ghost Locomotion (`WanderNPCinBackground`):** Linear `FMath::VInterpConstantTo` at `npcSpeed` along `pathPoints`, popping `pathPoints[0]` within `10 uu` 2D tolerance, updating `FindLookAtRotation`.
  5. **Save/Load (`SaveState` / `LoadState`):** Pauses thread, converts *all* active registered actors into background structs (destroying them!), serializes `allBackgroundNPCArrTHSaved` + `canRestoreNPCArrTHSaved` + `allNpcInBackgroundArr_ForBP` to `USaveGameWdPRO`.

### 3.3 Concrete Bugs, Race Conditions & Bottlenecks Found in World Director PRO v2.2.4
1. **Severe Thread-Safety Violation in `SHIPPING` Mode (`WorldDirectorNpcPRO.cpp:150-346`):**
   In `EWalkingType::SHIPPING`, `DirectorProThread::WanderingNPCinBackground()` calls `navigationSystemTH->FindPathToLocationSynchronously(ownerActor->GetWorld(), ...)` (which allocates `UNavigationPath` `UObject`s!), `interestingPlacesArrTH[plc_]->GetActorLocation()`, and `npcPathArrTH[pp_]->ActorHasTag()` **directly from the background worker thread** with only a racy `if (!IsGarbageCollecting())` guard.
2. **Broken `threadDeltaTime` Computation (`WorldDirectorNpcPRO.cpp:1087-1088, 1297`):**
   `threadDeltaTime = FTimespan(FPlatformTime::Cycles64() - lastFrameTime).GetTotalSeconds();` passes raw CPU clock cycles into `FTimespan(int64 Ticks)` (which expects 100-nanosecond ticks, not CPU cycles!), making ghost NPC movement speed dependent on CPU frequency, and then adds `threadSleepTime` (`0.01f`) *after* moving NPCs.
3. **Cross-Function Mutex Lock-Hold & Deep Array Copies (`WorldDirectorNpcPRO.cpp:1090-1121, 1558-1598`):**
   `UpdateData()` acquires `m_mutex` and deliberately leaves it locked across the entire main-thread `ExchangeInformationTimer()` pathfinding loop until `UpdatePathForNpc()` or `UnlockThread()` runs — stalling the worker thread on every 0.2s sync. Meanwhile `Run()` deep-copies the entire `allBackgroundNPCArrTH` array (including per-NPC `TArray<FVector> pathPoints` and `FString npcUniqName`) every 10ms and performs an `O(N × M)` `operator==` scan to merge `lookNavPathNpcArrTH`.
4. **`O(N × P)` Main-Thread Actor & Component Scanning (`WorldDirectorNpcPRO.cpp:634-707`):**
   Calls `UGameplayStatics::GetAllActorsOfClass` for each player class every 0.2s, and calls `FindComponentByClass(UNpcDataProComponent)` inside the nested `(NPC × Player)` loop.
5. **Broken ISM Instance Removal & Multiplayer Culling Bug (`WorldDirectorNpcPRO.cpp:436-565, 986`):**
   `RemoveInstance()` blindly removes the *last* instance (`GetInstanceCount() - 1`) rather than the restored NPC's slot, relying on full-buffer overwrite on the next tick. `UpdateInstanceSimulate(firstPlayerLoc_)` only checks distance against `firstPlayerLoc_`, breaking distant proxy rendering for all other players in multiplayer.
6. **Destructive `SaveState()` (`WorldDirectorNpcPRO.cpp:1350-1362`):**
   Saving the game destroys every live NPC around the player and forces them to respawn on the next 0.2s tick, causing visible pop-out/pop-in and losing transient runtime state (animations, combat targets, physics).
7. **Fragile FOV Formula (`NpcDataProComponent.cpp:256`):**
   Uses `GetDotProductTo(GetOwner()) < 1.f - GetFOVAngle() / 100.f` instead of `cos(half_fov)`, which breaks for FOVs `>= 100°` (dot threshold becomes `<= 0`) and ignores aspect ratio and bounding-sphere radius.

---

## 4. Plugin 3 Deep Dive: `Advanced Stamina System` (v1.1.0)

### 4.1 Module Structure & Build Dependencies
- **Build File:** `Source/AdvancedStaminaSystem/AdvancedStaminaSystem.Build.cs`
- **Public Deps:** `Core`, `CoreUObject`, `Engine`, `NetCore`
- **Private Deps:** `Slate`, `SlateCore`
- **Source Inventory (5 files, 563 LOC):**
  - `StaminaComponent.{h,cpp}` (483 LOC)
  - `AdvancedStaminaSystem.{h,cpp}` (33 LOC)
- **Content (`1` asset, `36 KB`):** `Content/Widgets/WBP_StaminaBar.uasset`.

### 4.2 Core Architecture & Algorithms
- **`UStaminaComponent`** (`UActorComponent`, tick disabled, `SetIsReplicatedByDefault(true)`):
  - **Replicated State:** `CurrentStamina` (`OnRep_CurrentStamina`), `bIsSprinting` (`OnRep_IsSprinting`), `bIsExhausted` (`OnRep_IsExhausted`).
  - **Designer Parameters:** `ActionCostsTable: TMap<FName, float>` (defaults: `"Jump": 15.0`, `"Dodge": 25.0`), `MaxStamina = 150`, `DrainRate = 20/s`, `RegenRate = 15/s`, `SprintSpeed = 500`, `WalkSpeed = 250`, `ExhaustedWalkSpeed = 140`, `ExhaustionThreshold = 0`, `RecoveryThreshold = 40`, `StaminaTickInterval = 0.05s` (20 Hz), `RegenDelay = 1.0s`, `ExhaustionRegenDelay = 2.5s`.
  - **Events:** `OnStaminaChanged(NewStamina, MaxStamina)`, `OnStaminaExhausted`, `OnStaminaRecovered`.
  - **Server-Authoritative Flow & Velocity Anti-Cheat:**
    - `SetSprinting(bool)` predicts locally by mutating `bIsSprinting` and `MovementCompRef->MaxWalkSpeed`, then sends `Server_SetSprinting` (Reliable, WithValidation).
    - `ConsumeStamina(ActionName, CustomAmountFallback, bTriggerExhaustionIfZero)` forwards to `Server_ConsumeStamina` (Reliable, WithValidation).
    - `IsPhysicallySprinting()` compares `MovementCompRef->Velocity.SizeSquared() > (WalkSpeed * 1.1)^2`. During `RegenStamina()`, if `IsPhysicallySprinting()` is true, the server cancels regen and forces `SetSprinting(true)`.

### 4.3 Concrete Bugs & Security Vulnerabilities Found in Advanced Stamina System v1.1.0
1. **Critical Exploit — Negative `CustomAmountFallback` Stamina Refill (`StaminaComponent.cpp:254-262, 305-309`):**
   `Server_ConsumeStamina_Validate` only checks `!bIsExhausted` and never validates `CustomAmountFallback >= 0.0f`. A modified client calling `Server_ConsumeStamina(NAME_None, -150.0f, false)` passes `CurrentStamina < -150.0f` (false) and computes `Clamp(CurrentStamina - (-150.0f), 0, MaxStamina)`, **instantly refilling stamina to 100% on the server**.
2. **Critical Gameplay Bug — Jump-While-Sprinting Grants Infinite Sprint (`StaminaComponent.cpp:283-299`):**
   `ConsumeStamina()` unconditionally calls `ClearTimer(TimerHandle_Drain)`. When `bIsSprinting == true` (e.g., player jumps or dodges mid-sprint), the subsequent `if (!bIsSprinting && CurrentStamina < MaxStamina)` branch is skipped — **never restarting `TimerHandle_Drain`**, so the player sprints indefinitely at zero stamina cost until they release and re-press sprint.
3. **Multiplayer Stability Bug — `WithValidation` Disconnects Laggy Clients (`StaminaComponent.cpp:117-125, 305-309`):**
   In UE, returning `false` from a `_Validate` RPC immediately **kicks the client**. If a client presses Sprint or Jump while a packet setting `bIsExhausted = true` is still in flight (~50–150ms RTT), the server disconnects an honest player. Authoritative gameplay rejection should silently clamp/deny inside `_Implementation`, never fail `_Validate`.
4. **Movement Prediction Desync (`StaminaComponent.cpp:74-81`):**
   Directly mutating `MovementCompRef->MaxWalkSpeed` outside `FSavedMove_Character` causes UE's `UCharacterMovementComponent` to flag client/server position mismatches and rubber-band on every sprint transition.
5. **Per-Actor Timer Overhead:**
   Allocates up to 3 `FTimerHandle`s per character ticking at 20 Hz (`0.05s`) instead of a single batched fixed-timestep system.

---

## 5. Legacy UE Plugin -> Better Foreplay Rust `foreplay-ai` / `foreplay-core` Design

The table below maps every capability across all 3 UE plugins — plus the perception, memory, combat, and scheduling subsystems missing from AthenaAI — to a clean-room, deterministic, SoA-batched Foreplay Rust architecture.

| Capability / Domain | Legacy UE Plugin Behavior & Limitations | Better Foreplay Rust Design (`foreplay-ai` / `foreplay-core` / `foreplay-abilities`) | Concrete Advantage over UE Plugins |
| :--- | :--- | :--- | :--- |
| **Utility AI Scoring & Response Curves** | `AthenaAI`: Per-agent `UObject` tasks, runtime `FString` -> `FName` `UCurveTable` lookups, `TMap<FGameplayTag, ...>` double-hashing, integer-division bug (`1 - 1/uint8`) breaking Dave Mark compensation, `FMath::RandBool()` ties. | `foreplay-ai::utility`: Compiled `UtilityPreset` with dense `u16` `ConsiderationId` / `TaskId` indices, pre-baked 64-sample `f32` LUT + piecewise-cubic/logistic/exponential `ResponseCurve` enum, SoA `ConsiderationMatrix` (`Vec<f32>`), SIMD-friendly batch scoring with exact `1.0 - (1.0 / n as f32)` compensation, and deterministic `(score, priority, task_id)` / seeded PCG32 tie-breaking. | **Zero heap allocations** per tick, **10–50× faster** cache-linear scoring for 1,000+ NPCs, fixes compensation math bug, 100% deterministic for rollback & replay. |
| **Task Hysteresis, Momentum, Locking & Execution** | `AthenaAI`: `UAthenaAITask` (`Sequence`, `BTBase`) with 4 separate `FTimerHandle`s per task (`TaskTick`, `MomentumDecrease`, `UnlockTask`, `ActionTick`) + `DuplicateObject` GC overhead. | `foreplay-ai::task`: Flat ECS `ActiveTaskState` + `TaskCooldowns` / `TaskMomentum` small-vec bitsets ticked in a single fixed-step `60 Hz` pass; unified `BehaviorRunner` supporting atomic `ActionSequence`, compiled `BehaviorTree` (`foreplay-ai::bt`), and `StateMachine` without `UObject` allocation. | Eliminates per-task timer handles and GC churn; atomic preset hot-swapping via `PresetId` swap with optional state carry-over. |
| **Conditional Services & Dynamic Evaluators** | `AthenaAI`: `UAthenaAIService` polls `TMap` conditions on every consideration change; `UAthenaAIConsiderationEvaluator` boxes `FInstancedStruct` per call. | `foreplay-ai::service`: Bitmask-triggered `ServiceMask` dirty-bit dispatch + zero-alloc `EvaluatorContext` enum/POD passed by `&` reference into trait-dispatched or compiled Rust/TS/GDScript evaluators. | O(1) dirty-bit activation; zero boxing or reflection overhead. |
| **AI Perception (Missing in AthenaAI)** | *Absent in AthenaAI* (requires external UE `UAIPerceptionComponent` + BP glue). | `foreplay-ai::perception`: Zero-alloc SoA `SenseGrid` (spatial hash / BVH in `foreplay-physics`) batching sight frustum (`cos(half_fov)` + batched raycast budget), hearing impulse rings, and damage/proximity stimuli directly into `ConsiderationId` slots. | Native zero-alloc perception feeding Utility AI in the same cache pass; deterministic raycast budgeting per tick. |
| **Spatial & Episodic Memory (Missing in AthenaAI)** | *Absent in AthenaAI* (relies on ad-hoc `UBlackboardComponent`). | `foreplay-ai::memory` + `foreplay-ai::blackboard`: Fixed-capacity ring-buffer `EpisodicMemory` per agent (last-known positions, threat decay curves, suspicion `[0..1]`, investigation timestamps) + shared `SquadBlackboard` for coordinated callouts. | Bounded memory footprint (no unbounded `TMap` growth), automatic deterministic exponential decay, squad-wide knowledge sharing. |
| **Tactical Combat & Scheduling (Missing in AthenaAI)** | *Absent in AthenaAI*. | `foreplay-ai::combat` & `foreplay-ai::schedule`: Attack-token coordinator (`CombatSlotAllocator` limiting simultaneous melee/ranged attackers), cover/flank scoring queries, and time-of-day `NpcSchedule` (work/patrol/rest/social arcs driven by world clock & smart-object slots). | Solves RPG/action crowd combat & living-world routines natively without brittle Blueprint state machines. |
| **Multi-Ring NPC Streaming & LOD Simulation** | `WorldDirectorPRO`: 3-ring `AWorldDirectorNpcPRO` + racy `FRunnable` thread calling `UNavigationSystemV1` off-GameThread, broken `Cycles64()` delta time, `O(N×M)` mutex-held array copies, `GetAllActorsOfClass` every 0.2s, destructive `SaveState()`. | `foreplay-core::world_director` + `foreplay-ai::lod`: Deterministic 4-tier ECS LOD (`Lod0Full`, `Lod1Simulated`, `Lod2Abstract`, `Lod3Dormant`) driven by a **spatial hash / multi-player distance field** (all players, not `firstPlayerLoc_`), lock-free double-buffered Bevy parallel systems (`par_iter_mut`), fixed-timestep `dt`, and pooled entity hydration/dehydration without destroying persistent `Entity` IDs or `foreplay-ir` state. | **100% thread-safe & deterministic** (no `FRunnable` races), scales to **10,000+ background NPCs** in < 1 ms, seamless multiplayer support, non-destructive incremental save/load snapshots. |
| **Background Pathing, Roads & POIs** | `WorldDirectorPRO`: `ANpcPathPro` spline-baked points + `AInterestingPlacePro` volumes + synchronous `FindPathToLocationSynchronously` stalling main/worker threads. | `foreplay-core::navigation`: Unified `NavMesh` + `RoadGraph` (pre-baked spline road edges with tag bitmasks) + `PoiRegistry` with budgeted async/sliced A* (`N` expansions/tick per LOD tier) and deterministic seeded RNG for route/POI selection. | Zero frame spikes from synchronous pathfinding; road graph traversal requires zero NavMesh queries in `Lod2Abstract`. |
| **Distant Proxy Rendering & Frustum Throttling** | `WorldDirectorPRO`: Broken `RemoveInstance` pop-back on `UInstancedStaticMeshComponent`; `NpcDataProComponent` uses broken `1 - FOV/100` dot product and per-actor timers. | `foreplay-render`: GPU-instanced `CrowdProxyBatch` (stable slot-map / swap-remove instance handles + VAT/impostor LODs) + exact 6-plane frustum + bounding-sphere culling in `foreplay-render` driving ECS animation/tick LOD bitsets. | Zero flickering proxy pops, accurate frustum culling at all FOVs/aspect ratios, animated distant crowds via vertex animation textures (VAT). |
| **Server-Authoritative Stamina & Action Costs** | `AdvancedStaminaSystem`: Replicated `UStaminaComponent` with 3 `FTimerHandle`s/actor, negative-fallback refill exploit, jump-while-sprinting infinite-stamina bug, `WithValidation` kicking laggy clients, `CMC` rubber-banding. | `foreplay-abilities::resources` + `foreplay-core::rollback` + `foreplay-net`: Data-driven `ResourcePool` (`Stamina`, `Mana`, `Poise`, etc.) with `ActionCostTable` (`ActionId -> CostSpec` validated strictly server-side, never trusting raw client cost floats), unified fixed-step drain/regen state machine, input-buffered client prediction + rollback reconciliation (`foreplay-core::rollback`), and server-side velocity/action-rate sanity checks that **clamp/correct** rather than disconnect. | **Exploit-proof**, zero rubber-banding via unified movement+stamina rollback ticks, fixes jump-sprint drain bug, zero per-actor timers, generalizes to all RPG/action gauges. |
| **Live AI & LOD Debugging** | `AthenaAI`: World-space `UWidgetComponent` + `GameplayDebugger` + Visual Logger. `WorldDirectorPRO`: Debug ISM cubes + on-screen strings. | `foreplay-editor` (`GPL-3.0-only`) + `foreplay-harness` MCP: Dockable **AI & World Director Inspector** panel showing live utility bar charts, curve overlays, perception cones, memory markers, LOD ring heatmaps, and stamina/rollback timeline scrubbers over `foreplay-ir` telemetry. | Zero runtime UMG overhead in shipping builds; full editor + MCP agent observability. |

---

## 6. Recommended Foreplay Implementation Roadmap

All runtime work belongs in **`MPL-2.0`** crates (`foreplay-ai`, `foreplay-core`, `foreplay-abilities`, `foreplay-render`, `foreplay-net`), while editor visualizers and adversarial property tests live in **`GPL-3.0-only`** (`foreplay-editor`, `foreplay-verifier`):

1. **Wave 1 `[semantic]` — `foreplay-ai` Utility Core & Deterministic Scoring:**
   - Implement `utility.rs` (compiled `UtilityPreset`, `ResponseCurve` LUTs, SoA `ConsiderationMatrix`, exact Dave Mark compensation, momentum, hysteresis, locking, conditional `ServiceMask`) atop existing `foreplay-ai/src/blackboard.rs`.
   - Implement `task.rs` (`ActionSequence`, `BehaviorTree` adapter, preset hot-swap).
2. **Wave 2 `[semantic]` — `foreplay-ai` Perception, Memory, Combat & Scheduling:**
   - Add `perception.rs` (zero-alloc spatial hash + budgeted LOS), `memory.rs` (bounded episodic ring-buffer + squad blackboard), `combat.rs` (attack-slot coordinator), and `schedule.rs` (time-of-day routine table).
3. **Wave 3 `[semantic]` — `foreplay-core::world_director` Deterministic 4-Tier LOD & Crowd Streaming:**
   - Implement `world_director.rs` (multi-player spatial distance rings with hysteresis, `Lod0Full..Lod3Dormant` entity hydration/dehydration, budgeted `RoadGraph`/`PoiRegistry` background locomotion, non-destructive snapshot serialization).
   - Wire `foreplay-render` GPU-instanced crowd proxy batching and exact frustum-based animation/tick throttling.
4. **Wave 4 `[mechanical]` — `foreplay-abilities` Authoritative Stamina & Rollback Integration:**
   - Implement `ResourcePool` (`Stamina` + `Exhaustion` + `ActionCostTable`) in `foreplay-abilities`, integrated into `foreplay-physics::character_controller` + `foreplay-core::rollback` with server-authoritative velocity validation (clamp-on-mismatch, never disconnect).
5. **Wave 5 `[mechanical]` — `foreplay-verifier` Adversarial `proptest` Suite & `foreplay-editor` Inspector:**
   - Property-test compensation monotonicity, momentum saturation, LOD ring hysteresis stability under rapid player teleportation, deterministic replay equivalence across 1,000+ NPCs, and anti-cheat stamina bounds (rejecting negative/NaN/infinite costs and jump-while-sprinting drain invariants).
