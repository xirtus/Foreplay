# UE 5.9 `StateTree`, `SmartObjects`, `ZoneGraph`, `MassAI` & `MassCrowd` — Stage A Feature Audit & Stage C Clean-Room Architecture Report

> **Target UE 5.9 Directories (Read-Only, Audited In-Place):**
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Runtime/StateTree` (+ `Runtime/GameplayStateTree`)
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Runtime/SmartObjects` (+ `Runtime/GameplayBehaviorSmartObjects`, `Runtime/MassGameplay/Source/MassSmartObjects`)
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Runtime/ZoneGraph` (+ `Runtime/ZoneGraphAnnotations`)
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/AI/MassAI`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/AI/MassCrowd`
>
> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`, `crates/foreplay-ai`)  
> **Stage C Runtime Implementation:** [statetree_smartobjects.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/statetree_smartobjects.rs) (`MPL-2.0`) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-ai/src/lib.rs)  
> **Audit Policy:** Zero Epic C++ code or `.uasset` binary blobs copied into Foreplay; 100% clean-room Rust / Bevy `0.20` architecture; strictly `MPL-2.0` runtime code (`AGENTS.md`).

---

## 1. Executive Summary & UE 5.9 Plugin Inventory Matrix

Unreal Engine 5.9 replaces legacy polling-heavy `UBehaviorTree` + `UBlackboardComponent` + single-actor `UNavigationSystem` workflows with a four-pillar modern AI architecture:
1. **`StateTree`** (`Runtime/StateTree` + `Runtime/GameplayStateTree`): Flat-array compiled HFSM + Behavior Tree + Utility hybrid with property-bag bindings, event/delegate/tick/completion transitions, and `Changed` vs. `Sustained` ancestor-path diffing.
2. **`SmartObjects`** (`Runtime/SmartObjects` + `MassSmartObjects`): Spatial-indexed interactive world affordances (`USmartObjectDefinition`, multi-slot offsets, tag queries, priority preemption, and `Free -> Claimed -> Occupied -> Free` reservations).
3. **`ZoneGraph`** (`Runtime/ZoneGraph` + `Runtime/ZoneGraphAnnotations`): Lane-centric spline/polygon network topology (`FZoneGraphStorage`) supporting `Outgoing`, `Incoming`, `Adjacent` (`Left`, `Right`, `Splitting`, `Merging`, `OppositeDirection`) links and lane-level A* routing (`FZoneGraphAStar`).
4. **`MassAI` & `MassCrowd`** (`AI/MassAI` + `AI/MassCrowd`): ECS-style signal-driven `StateTree` execution (`UMassStateTreeProcessor`), 5-point cached lane slices (`FMassZoneGraphCachedLaneFragment`), crowd crossing wait-slots (`UMassCrowdSubsystem`), and dynamic disturbance annotations (`UMassCrowdDynamicObstacleProcessor`).

| UE 5.9 Plugin | Source Path (under `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/`) | Version | Modules (`Type`) | Source Files (`.h`/`.cpp`/`.cs`) | Total LOC | Source Size |
| :--- | :--- | :--- | :--- | ---: | ---: | ---: |
| **`StateTree`** | `Runtime/StateTree` | `0.1` (v1) | `StateTreeModule` (`Runtime`), `StateTreeEditorModule` / `StateTreeTestSuite` (`UncookedOnly`), `StateTreeDeveloper` (`DeveloperTool`) | 400 (`194 .h`, `202 .cpp`, `4 .cs`) | 130,399 | 4,927.2 KB |
| **`GameplayStateTree`** | `Runtime/GameplayStateTree` | — | `GameplayStateTreeModule` (`Runtime`) | 27 (`14 .h`, `12 .cpp`, `1 .cs`) | 2,601 | 93.8 KB |
| **`SmartObjects`** | `Runtime/SmartObjects` | `0.1` (v1) | `SmartObjectsModule` (`Runtime`), `SmartObjectsEditorModule` (`Editor`), `SmartObjectsTestSuite` (`UncookedOnly`) | 119 (`60 .h`, `56 .cpp`, `3 .cs`) | 25,311 | 948.4 KB |
| **`GameplayBehaviorSmartObjects`** | `Runtime/GameplayBehaviorSmartObjects` | — | `GameplayBehaviorSmartObjectsModule` (`Runtime`) | 11 (`5 .h`, `5 .cpp`, `1 .cs`) | 975 | 36.1 KB |
| **`ZoneGraph`** | `Runtime/ZoneGraph` | `0.5` (v1, Exp.) | `ZoneGraph` (`Runtime`), `ZoneGraphDebug` (`Runtime`), `ZoneGraphEditor` (`Editor`), `ZoneGraphTestSuite` (`UncookedOnly`) | 70 (`34 .h`, `32 .cpp`, `4 .cs`) | 16,415 | 566.4 KB |
| **`ZoneGraphAnnotations`** | `Runtime/ZoneGraphAnnotations` | — | `ZoneGraphAnnotations` (`Runtime`) | 15 (`7 .h`, `7 .cpp`, `1 .cs`) | 2,417 | 81.9 KB |
| **`MassAI`** | `AI/MassAI` | `0.4` (v1, Exp.) | `MassNavigation`, `MassNavMeshNavigation`, `MassZoneGraphNavigation`, `MassAIBehavior`, `MassAIReplication`, `MassAIDebug` (`Runtime`), + Editor/Test | 167 (`83 .h`, `75 .cpp`, `9 .cs`) | 18,717 | 742.0 KB |
| **`MassCrowd`** | `AI/MassCrowd` | `0.4` (v1, Exp.) | `MassCrowd` (`Runtime`) | 45 (`24 .h`, `20 .cpp`, `1 .cs`) | 4,482 | 170.8 KB |
| **Combined Audited Footprint** | — | — | — | **854 files** | **201,317** | **7,566.6 KB** |

---

## 2. Stage A Deep Dive — Plugin 1: `StateTree` & `GameplayStateTree`

### 2.1 Core Data Model & Compilation Layout (`StateTree.h`, `StateTreeTypes.h`, `StateTreeExecutionTypes.h`)
- **Flat Baked Asset (`UStateTree`):** Stores breadth-first packed `TArray<FCompactStateTreeFrame> Frames`, `TArray<FCompactStateTreeState> States`, `TArray<FCompactStateTransition> Transitions`, `FInstancedStructContainer Nodes` (Evaluators, Tasks, Conditions, Considerations), `FStateTreePropertyBindings`, and `FInstancedPropertyBag Parameters`.
- **State Node Structure (`FCompactStateTreeState`):**
  - Hierarchy indices: `Parent`, `ChildrenBegin..ChildrenEnd`, plus `LinkedState` / `LinkedAsset` for reusable subtrees.
  - Conditions & utility: `EnterConditionsBegin/Num`, `UtilityConsiderationsBegin/Num`, `Weight`.
  - Tasks & completion bitmasks: `TasksBegin/Num`, `CompletionTasksMask`, `CompletionTasksControl` (`Any` / `All`).
  - Transitions: `TransitionsBegin/Num` into `Transitions`.
- **Selection Behaviors (`EStateTreeStateSelectionBehavior`, `StateTreeTypes.h:173-199`):**
  - `None`, `TryEnterState`, `TrySelectChildrenInOrder`, `TrySelectChildrenAtRandom`, `TrySelectChildrenWithHighestUtility`, `TrySelectChildrenAtRandomWeightedByUtility`, `TryFollowTransitions`.
  - Utility selection (`SelectStateInternal_TrySelectChildrenWithHighestUtility`, `StateTreeExecutionContext.cpp:8498-8569`) scores every child via `EvaluateUtilityWithValidation(...)`, iteratively tries the highest-scoring candidate, and disqualifies/falls back to the next-best candidate if `SelectStateInternal` fails enter conditions.
- **Transition Triggers & Priorities (`StateTreeTypes.h:219-266`, `StateTreeTypes.h:669-752`):**
  - `EStateTreeTransitionTrigger`: bitflags `OnStateCompleted` (`OnStateSucceeded | OnStateFailed`), `OnStateSucceeded`, `OnStateFailed`, `OnTick`, `OnEvent`, `OnDelegate`.
  - `EStateTreeTransitionPriority`: `Low < Normal < Medium < High < Critical`.
  - Supports `FStateTreeRandomTimeDuration Delay` (`DelayedTransitions`), `bConsumeEventOnSelect`, and `EStateTreeStateSelectionRules` (`CompletedTransitionStatesCreateNewStates`, `CompletedStateBeforeTransitionSourceFailsTransition`, `ReselectedStateCreatesNewStates`).

### 2.2 Active Ancestor-Path Diffing (`StateTreeExecutionContext.cpp`)
- **Transactional Selection Before Mutation:** `TriggerTransitions()` (`StateTreeExecutionContext.cpp:6192`) evaluates transition handlers sorted stably by priority descending from leaf toward root, selects a candidate path via `SelectState()` (`SelectStateInternal`) *before* mutating active state, and only upon success runs `ExitState()` followed by `EnterState()`.
- **Shared-Ancestor Preservation (`ExitState` & `EnterState`, `StateTreeExecutionContext.cpp:4295-4504, 4025-4250`):**
  - `ExitState` computes `CommonStates = FActiveStatePath::Intersect(ActiveStates, Args->SelectedStates)` and exits non-common (`Changed`) states **bottom-up** (child to parent), stopping above shared non-sustained ancestors so parent tasks and timers remain untouched!
  - `EnterState` skips states already in `ActiveStates` when `!bSustainedState` and enters newly selected states **top-down** (parent to child).

### 2.3 Observed UE 5.9 Complexity, Limitations & `//@TODO`s
1. **Hard-Coded Depth Cap (`FStateTreeActiveStates::MaxStates = 8`, `StateTreeExecutionTypes.h:326`):** Caps active frame stack depth at 8 states; deep nested subtrees hit runtime ensures if compilation depth checks are bypassed.
2. **Reflection / `UObject` / `FInstancedStruct` Indirection (`StateTree.h:468-488`):** Requires per-thread `PerThreadSharedInstanceData` RW locks, GC pre/post callbacks (`HandleRuntimeValidationPreGC`/`PostGC`), and dynamic struct memswap choreography (`MoveTemporaryToInstance`, `StateTreeExecutionContext.cpp:3030`).
3. **Transition Request Drop Caveat (`StateTreeExecutionContext.cpp:6259-6262`):** Explicit `@todo`: `InstanceData.ResetTransitionRequests()` clears *all* queued requests unconditionally even if the highest-priority request failed selection!
4. **Heavy Boilerplate for `StateTreeComponent` (`StateTreeComponent.h`):** Coupled to `UBrainComponent`, `UGameplayTasksComponent`, and `FStateTreeReferenceOverrides` actor lifecycles.

---

## 3. Stage A Deep Dive — Plugin 2: `SmartObjects` & `MassSmartObjects`

### 3.1 Architecture (`SmartObjectDefinition.h`, `SmartObjectRuntime.h`, `SmartObjectSubsystem.h/.cpp`)
- **Definitions vs. Runtime Instances:**
  - `USmartObjectDefinition` (shared asset) holds `TArray<FSmartObjectSlotDefinition>` with per-slot `FVector3f Offset`, `FRotator3f Rotation`, `UserTagFilter`, `ActivityTags`, `RuntimeTags`, `FWorldConditionQueryDefinition SelectionPreconditions`, and `TArray<USmartObjectBehaviorDefinition*>`.
  - Tag policies (`SmartObjectTypes.h:45-64`): `ESmartObjectTagMergingPolicy` (`Combine` | `Override`) for activity tags, and `ESmartObjectTagFilteringPolicy` (`NoFilter` | `Combine` | `Override`) for user tags.
- **Spatial Indexing (`SmartObjectHashGrid.h`, `SmartObjectOctree.h`):**
  - Pluggable `USmartObjectSpacePartition`; default `USmartObjectHashGrid` wraps `THierarchicalHashGrid2D<2, 4, FSmartObjectHandle>` (`SmartObjectHashGrid.h:17`).
- **Slot State Machine & Priority Preemption (`SmartObjectRuntime.h:23-243`, `SmartObjectRuntime.cpp:135-182`):**
  - States: `ESmartObjectSlotState::{Invalid, Free, Claimed, Occupied}`.
  - `CanBeClaimed(ClaimPriority)`: true iff slot & parent object are enabled AND `(State == Free || (State == Claimed && ClaimedPriority < ClaimPriority))`.
  - Preempting an existing `Claimed` slot triggers `OnSlotInvalidatedDelegate` (`bAborted = true`) and emits `ESmartObjectChangeReason::OnReleased` before reassigning to the higher-priority claimer (`SmartObjectSubsystem.cpp:1407-1435`).
  - `MarkSlotAsOccupied()` requires `Slot.State == Claimed && Slot.User == ClaimHandle.UserHandle`; `MarkSlotAsFree()` validates `ClaimHandle.UserHandle == Slot.User` before returning to `Free`.
- **Mass Async Integration (`MassSmartObjectHandler.h`, `MassFindSmartObjectTask.h`, `MassClaimSmartObjectTask.h`, `MassUseSmartObjectTask.h`):**
  - Batches queries via `FindCandidatesAsync()` -> `ClaimCandidate()` -> `StartUsingSmartObject()` -> `ReleaseSmartObject()`, preventing concurrent threads from calling `USmartObjectSubsystem::FindSmartObjects` directly.

### 3.2 Observed UE 5.9 Gaps & Contention Hazards
1. **No Reservation TTL / Automatic Claim Expiry (`SmartObjectRuntime.h:200-243`):** `FSmartObjectRuntimeSlot` tracks `State`, `User`, and `ClaimedPriority`, with **zero expiration timestamp or tick-based lease cleanup**. If an AI agent gets interrupted, stunned, or despawned between `Claim` and `Occupy` without explicitly hitting `MarkSlotAsFree`, the slot leaks indefinitely in `Claimed` (or `Occupied`) state!
2. **Thread-Safety Disabled by Default (`SmartObjectSubsystem.h:16-18`, `SmartObjectSubsystem.cpp:2854-2857`):** `#define WITH_SMARTOBJECT_MT_INSTANCE_LOCK 0` is compiled out by default; `FindSmartObjects()` explicitly asserts single-threaded read access and does **not** atomically reserve the slot. Two actors running `FindSmartObject` -> `MarkSlotAsClaimed` across separate decision ticks or callbacks race on the same slot!
3. **Lack of Generation Counter on Slot Claims (`SmartObjectTypes.h:212-291`):** `FSmartObjectClaimHandle` pairs `SmartObjectHandle`, `SlotHandle`, and global `NextFreeUserID` rather than per-slot monotonic claim generations.

---

## 4. Stage A Deep Dive — Plugin 3: `ZoneGraph` & `ZoneGraphAnnotations`

### 4.1 SoA Network Storage & Link Topology (`ZoneGraphTypes.h`, `ZoneGraphBuilder.cpp`, `ZoneGraphQuery.cpp`)
- **Flat SoA Storage (`FZoneGraphStorage`, `ZoneGraphTypes.h:693-742`):**
  - `Zones` (`FZoneData`), `Lanes` (`FZoneLaneData` with `PointsBegin/End`, `LinksBegin/End`, `Width`, `Tags`, `ZoneIndex`), `LanePoints`, `LaneUpVectors`, `LaneTangentVectors`, `LanePointProgressions` (cumulative arc-lengths), `LaneLinks` (`FZoneLaneLinkData`), and `FZoneGraphBVTree` spatial acceleration.
- **32-Bit Tag Bitmasks (`FZoneGraphTagMask` + `FZoneGraphTagFilter`, `ZoneGraphTypes.h:115-229`):** Fast `AnyTags` / `AllTags` / `NotTags` filtering on lanes and zones.
- **Lane Link Model (`ZoneGraphTypes.h:351-399`, `ZoneGraphBuilder.cpp:593-755`):**
  - `EZoneLaneLinkType`: `Outgoing` (end-to-start across zones), `Incoming` (end-to-start into current lane), `Adjacent` (same-zone parallel/branching links).
  - `EZoneLaneLinkFlags`: `Left`, `Right`, `Splitting`, `Merging`, `OppositeDirection`.
  - `FZoneGraphBuilder` connects lanes via a `100.0f` (`1 m`) `THierarchicalHashGrid2D` using `ConnectionTolerance = 2.0f` (`2 cm`) endpoint snap tolerance and `AdjacentRadius = SourceLane.Width + ConnectionTolerance`.
- **Lane Queries (`ZoneGraphQuery.h/.cpp`):** Binary-search (`Algo::UpperBound`) progression lookup for `CalculateLocationAlongLane`, `AdvanceLaneLocation`, `GetLinkedLanes`, `FindNearestLocationOnLane`, and `FindNearestLane`.

### 4.2 Observed UE 5.9 Bugs & `TODO`s in `ZoneGraphAStar` & `ZoneShapeUtilities`
1. **Broken Multi-Hop Lane-Change Cost in `FZoneGraphPathFilter` (`ZoneGraphAStar.h:132-167`):**
   - Inside `GetTraversalCost()`, when `CurLane.ZoneIndex == NeighbourLane.ZoneIndex` (`!bDifferentZones`, i.e., an `Adjacent` Left/Right lane change), `if (IsStart(CurNode))` computes a `5.f * CurLane.Width` search box; for **any non-start node**, it hits `UE_LOGF(LogAStar, Warning, "Not handled")` and returns `TNumericLimits<FVector::FReal>::Max()`!
2. **Adjacent Links Blocked Mid-Route (`ZoneGraphAStar.cpp:30-37`):**
   - `FZoneGraphAStarWrapper::GetNeighbour()` explicitly restricts `EZoneLaneLinkType::Adjacent` (`Left | Right`) exclusively to `if (Node.IsStartOrIsEnd())`. Agents cannot change lanes in the middle of a multi-zone highway corridor during A* routing!
3. **Unsigned Same-Zone Travel Distance (`ZoneGraphAStar.h:153`):**
   - `FMath::Abs(EndLocation.DistanceAlongLane - LocationOnNeighbourNode.DistanceAlongLane)` permits backward travel along directed one-way lanes when `EndLocation` lies behind `LocationOnNeighbourNode`.
4. **Hardcoded / Unfinished Builder `TODO`s (`ZoneGraphBuilder.cpp:25, 198, 549`; `ZoneShapeUtilities.cpp:1660`):** Non-incremental rebuilds (`TODO: build incrementally only affected data`), fixed `500.0f`/`100.0f` hash grid cell sizes, and XY-plane projection assumptions in polygon lane generation (`TODO: ... instead of assuming XY plane`).

---

## 5. Stage A Deep Dive — Plugin 4: `AI/MassAI` & `AI/MassCrowd`

### 5.1 Signal-Driven ECS Behavior & Crowd Traffic Architecture
- **Dynamic Chunked StateTree Scheduling (`MassStateTreeProcessors.h/.cpp`):**
  - `UMassStateTreeActivationProcessor` activates entities lacking `FMassStateTreeActivatedTag` and fires initial execution signals.
  - `UMassStateTreeProcessor` (inheriting `UMassSignalProcessorBase`) groups `UStateTree` assets by fragment/subsystem dependency signature, wakes entities selectively via `UMassSignalSubsystem` (`SignalEntities`) instead of ticking dormant trees every frame, and tears down cleanly via `UMassStateTreeFragmentDestructor`.
- **Compact Quantized Lane Caching (`MassZoneGraphNavigationFragments.h:60-184`):**
  - `FMassZoneGraphCachedLaneFragment` caches up to `MaxPoints = 5` lane vertices ahead using quantized `FMassSnorm8Vector2D` tangents and `FMassInt16Real10` progression distances for L1-friendly crowd steering.
- **Crowd Lane Closing, Crossing Wait Slots & Density Weights (`MassCrowdTypes.h`, `MassCrowdSubsystem.h/.cpp`):**
  - `UMassCrowdSubsystem` mirrors each `ZoneGraphStorage` with per-lane `ECrowdLaneState` (`Opened` / `Closed`), crossing `FCrowdWaitAreaData` (`FCrowdWaitSlot` buffers), `FCrowdTrackingLaneData::NumEntitiesOnLane` occupancy counters, and density weights.
  - `UMassCrowdDynamicObstacleProcessor` (`MassCrowdNavigationProcessor.cpp:106-223`) promotes stationary pedestrians/vehicles (`CurrentSpeed < ObstacleStoppingSpeedTolerance` for `ObstacleTimeToStop`) into `FZoneGraphObstacleDisturbanceArea` annotations and removes them once moving again (`MassCrowdDynamicObstacleDeinitializer` cleans up on entity removal).

### 5.2 Observed UE 5.9 `MassAI` / `MassCrowd` Gaps
1. **Debug Validation & Diagnostic Noise (`MassStateTreeProcessors.cpp:65`, `MassZoneGraphPathFollowTask.cpp:128`, `MassZoneGraphFindEscapeTarget.cpp:93`):** Unconditional `AreContextDataViewsValid()` checks in non-debug builds and downgraded `Error -> Log` warnings when async lane switches desync `TargetLocation.LaneHandle` from `LaneLocation.LaneHandle`.
2. **Naive Escape Lane Selection (`MassZoneGraphFindEscapeTarget.cpp:102-106`):** `// TODO: could improve this by checking the adjacent lane type` (`Splitting` vs `Merging` vs `Adjacent`) instead of blindly stepping `50.0f` cm.

---

## 6. Stage C Clean-Room Foreplay Rust Upgrade (`crates/foreplay-ai/src/statetree_smartobjects.rs`)

All three subsystems are implemented cleanly in pure `MPL-2.0` Rust (`edition = "2024"`, `bevy_ecs::prelude::{Component, Resource}`, `bevy_math::{Vec3, Quat}`, `serde` bit-exact deterministic serialization, zero `unsafe`, zero `todo!()`):

| UE 5.9 Subsystem | Foreplay Rust API (`foreplay-ai::statetree_smartobjects`) | Key Clean-Room Upgrades & UE 5.9 Bugs Eliminated |
| :--- | :--- | :--- |
| **`StateTree` + `GameplayStateTree`** | `StateTreeAsset`, `StateTreeInstance`, `StateNode`, `StateNodeId`, `SelectionBehavior` (`FirstValid \| HighestUtility`), `StateTransition`, `StateTransitionTrigger` (`OnStateCompleted`, `OnStateFailed`, `OnEvent(String)`, `OnTickCondition`), `StateTreeStepOutput` | Unlimited tree depth (no `MaxStates = 8` cap); pure-Rust `Blackboard` + `WorldCondition` + `Consideration` evaluation (zero reflection/`UObject`/GC locks); deterministic utility tie-breaking; transactional selection before teardown; exact longest-common-prefix ancestor diffing (`exited_states` bottom-up, `entered_states` top-down, zero shared-ancestor churn); `CompletedTransitionStatesCreateNewStates` self-loop handling; delayed transitions + Bevy `Component` rollback snapshots. |
| **`SmartObjects` + `MassSmartObjects`** | `SmartObjectRegistry`, `SmartObjectDef`, `SmartObjectSlotTemplate`, `SmartObjectInstance`, `SmartObjectSlot`, `SmartObjectSlotState`, `SlotClaimHandle`, `ClaimPriority`, `TagMergingPolicy` | **Single-call atomic `find_and_claim_slot(agent_id, query_pos, required_tag)`** eliminating two-step Find/Claim contention races; **per-claim monotonic `claim_generation`** eliminating ABA stale-handle bugs; **tick-based reservation expiry (`step_tick`) + `release_agent_claims`** eliminating permanent slot leaks on agent interruption/despawn; **`begin_use_slot` & `use_slot`** lifecycle with world entry transforms (`position + rotation * offset`). |
| **`ZoneGraph` + `MassCrowd` Topology** | `ZoneGraphTopology`, `ZoneLane`, `ZoneLaneLink`, `LaneLinkKind` (`Outgoing`, `Incoming`, `AdjacentLeft`, `AdjacentRight`, `Merging`, `Splitting`, `Intersecting`), `LaneDirection`, `ZoneLaneRoute` | Full 3D polyline lanes (`Vec3` + cumulative arc-lengths); **`find_adjacent_passing_lane`** filtering same-direction non-closed lanes with tag matching and left/right preference; **consistent admissible A\* (`route_lanes`)** supporting mid-route `AdjacentLeft`/`AdjacentRight` lane changes, `Merging`/`Splitting`/`Intersecting` links, directed travel legality, and `closed` lane gating (fixing UE 5.9 `ZoneGraphAStar`'s `"Not handled"` non-start adjacent crash and `IsStartOrIsEnd()` block). |

---

## 7. Verification Plan

After integrating `statetree_smartobjects` into `crates/foreplay-ai/src/lib.rs`, verify all unit tests and strict workspace lints pass with zero warnings:

```bash
cargo test -p foreplay-ai && cargo clippy -p foreplay-ai --all-targets -- -D warnings
```
