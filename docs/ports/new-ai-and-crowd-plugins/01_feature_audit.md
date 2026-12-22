# New AI & Crowd UE Plugins (`GOAP`, `CrowdSim`, `NPCEyes`, `AdvancedFlockSystem`) — Stage A Feature & Architecture Audit

> **Target UE Directories (Read-Only):**
> - `/Users/xmacbookm5/Documents/Unreal Projects/ActionRPG/Plugins/GOAP`
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Plugins/CrowdSim76a5a120b75dV11`
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Plugins/NPCEyesS9dd5796ed7feV11`
> - `/Users/xmacbookm5/Documents/Unreal Projects/MyProject/Plugins/Advancedec584d1bcfc9V12`
>
> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`, `crates/foreplay-ai`)  
> **Audit Policy:** Zero `.uasset` / `.umap` binary blobs copied into Foreplay; 100% clean-room Rust / Bevy `0.20` architecture; strictly `MPL-2.0` runtime code inside `crates/foreplay-ai` (`AGENTS.md`).

---

## 1. Executive Summary & Plugin Metadata Matrix

All four Unreal Engine plugins ship with readable C++ source (**68** source files, **6,942 LOC**, **364 KB** across `.Build.cs`/`.h`/`.cpp`), alongside **627 MB** total disk footprint dominated by precompiled Windows binaries/intermediates (**539 MB**) and UE demo content (**87 MB** across `139` `.uasset`/`.umap` files). None of the four plugins ship any `Config/` files.

| Field | Plugin 1: `GOAP NPC` | Plugin 2: `Procedural NPC Crowds V3` (`CrowdSim`) | Plugin 3: `NPC Eyes Sight System PRO` (`NPCEyes`) | Plugin 4: `Advanced Flock System` |
| :--- | :--- | :--- | :--- | :--- |
| **Directory** | `ActionRPG/Plugins/GOAP` | `MyProject/Plugins/CrowdSim76a5a120b75dV11` | `MyProject/Plugins/NPCEyesS9dd5796ed7feV11` | `MyProject/Plugins/Advancedec584d1bcfc9V12` |
| **Manifest** | `GOAPNPC.uplugin` | `Pedestrian_System.uplugin` | `NPCEyesSightPRO.uplugin` | `AdvancedFlockSystem.uplugin` |
| **Friendly Name** | `GOAP NPC` | `Procedural NPC Crowds V3` | `NPC Eyes Sight System PRO` | `Advanced Flock System` |
| **Version** | `2.1` (Version `2`) | `3.1` (Version `1`) | `1.3.5` (Version `1`) | `1.3.8` (Version `1`) |
| **Author** | Narratech Laboratories | KomodoBit Games | Taueron (BitProtectStudio) | Taueron (BitProtectStudio) |
| **Category** | `AI` | `KomodoBit Games` | `BitProtectStudio` | `BitProtectStudio` |
| **UE Version** | `5.0.0` | `5.8.0` | `5.8.0` | `5.8.0` |
| **Runtime Module** | `GOAPNPC` (`Default`) | `Pedestrian_System` (`Default`) | `NPCEyesSightPRO` (`Default`) | `AdvancedFlockSystem` (`Default`) |
| **PlatformAllowList** | `Win64` | `Win64`, `Mac`, `IOS`, `Android`, `Linux` | `Win64`, `Android`, `Mac`, `IOS`, `Linux` | `Win64`, `Android`, `Mac`, `IOS`, `Linux` |
| **External Deps** | `AIModule` | `AIModule`, `GameplayTasks`, `NavigationSystem` | `Core`, `Engine`, `Slate` | `Core`, `Engine`, `Slate` |
| **C++ / C# Source** | `13` files (`1,143` LOC, `60 KB`) | `43` files (`3,257` LOC, `196 KB`) | `7` files (`1,084` LOC, `48 KB`) | `5` files (`1,458` LOC, `60 KB`) |
| **`Content/` Files** | `0` (`0 B`) | `63` (`62 MB`) | `37` (`11 MB`) | `39` (`14 MB`) |
| **`Binaries` + `Intermediate`** | `51 MB + 113 MB` | `64 MB + 93 MB` | `60 MB + 41 MB` | `60 MB + 57 MB` |
| **Total Disk Footprint** | `164 MB` | `220 MB` | `112 MB` | `131 MB` |
| **Core AI Role** | Goal-Oriented Action Planning (`A*`) | Spline pedestrian paths, distance spawner & BT crowd LOD | Multi-socket sight with light & projected-shadow traces | Multithreaded 3D Reynolds fish/bird boids + predator flee |

### Key Takeaways
1. **99.94% of disk size is non-portable UE bloat (`626.6 MB` binaries/intermediates/assets vs. `364 KB` C++ source).**
2. **All 4 plugins exhibit concrete algorithmic, concurrency, and correctness defects** (including a broken A\* relaxation condition and state-aliasing `operator==` in `GOAPNPC`; spline-key/distance confusion and `2 * pos` sphere-trace bugs in `Pedestrian_System`; off-GameThread `LineTraceSingleByChannel` crashes and `TryLock()` sight flicker in `NPCEyesSightPRO`; and unsynchronized cross-thread array mutations, `1/0` NaN blowups, and a remainder-drop bug in `AdvancedFlockSystem`).
3. **`foreplay-ai` upgrades all 4 domains into deterministic, rollback-ready `MPL-2.0` Rust modules:**
   - `foreplay-ai::goap` — True regressive backward-chaining A\* GOAP planner with procedural cost and spatial range checks (complementing `foreplay-ai::htn`).
   - `foreplay-ai::eyes` — Foveal vs. peripheral acuity zones, target illumination/shadow/crouch/speed multipliers, multi-point visibility evaluation, and deterministic `GazeController` (look-at + scan/saccade sweeps).
   - `foreplay-ai::flow_lane` — Poly-line/spline sidewalk flow attraction, deterministic right-hand bi-directional passing bias, and local crowd-density speed throttling atop `CrowdAvoidance` (RVO2/ORCA).
   - `foreplay-ai::flock` — 3D Reynolds boids with uniform spatial hashing, additive priority-blended avoidance/flee, oriented aquarium bounds containment, and deterministic wander/follow.

---

## 2. Plugin 1 Deep Dive: `GOAP NPC` (`GOAPNPC` v2.1)

### 2.1 Source Inventory & Dependencies
- **Build File (`GOAPNPC.Build.cs`):** Public `Core`; Private `CoreUObject`, `Engine`, `Slate`, `SlateCore`, `AIModule`.
- **Files (13 files, 1,143 LOC):**
  - `GOAPWorldState.{h,cpp}` (`47 + 71` LOC): Wraps `std::map<FString, bool> atoms` with `isIncluded`, `joinWorldState`, `operator==`.
  - `GOAPAction.{h,cpp}` (`126 + 97` LOC): `UGOAPAction : UObject` storing `name`, `cost`, `targetsType`, `TArray<FAtom> preconditions/effects`, `BlueprintImplementableEvent` `checkProceduralPrecondition(APawn*)` and `doAction(APawn*)`, plus `getTargetsList(APawn*)`.
  - `GOAPNode.{h,cpp}` (`66 + 99` LOC): Search node storing `GOAPWorldState world`, `int h`, `float g`, `int parent`, `UGOAPAction* action`.
  - `GOAPPlanner.{h,cpp}` (`74 + 177` LOC): `openList`/`closedList` `TArray<GOAPNode>` search (`lowestFinList`, `getAdjacent`, `generatePlan`).
  - `GOAPController.{h,cpp}` (`115 + 167` LOC): `AGOAPController : AAIController` managing `wsCurrentWorld`, `wsDesiredWorld`, `auxActions`, `plan`, and `executeGOAP()`.
  - `GOAPNPC.{h,cpp}` (`20 + 25` LOC): Module boilerplate.

### 2.2 Core Algorithm & Architecture
- Actions convert Blueprint `TArray<FAtom>` arrays into `std::map<FString, bool>` via `create_P_E()`.
- `GOAPPlanner::generatePlan()` initializes `start` with `*currentWorld` and runs an A\*-like loop:
  - Pops node with lowest `F = G + H` via linear scan (`lowestFinList`).
  - Stops when `current.getWorld().isIncluded(*goal)` (every goal atom matches).
  - Expands all actions whose `preconditions` are included in `current.getWorld()`, `!sameActionAsBefore`, and `checkProceduralPrecondition(p)` is true, applying `effects` forward onto `world`.
  - Computes `h` as Hamming mismatch count across atoms (`setH`).

### 2.3 Concrete Upstream Bugs & Bottlenecks Found in `GOAPNPC` v2.1
1. **Wrong Heuristic Target (`GOAPPlanner.cpp:117`):**
   `adjacent.setH(current.getWorld());` passes `current.getWorld()` instead of `*goal`! The heuristic measures distance to the *immediate parent* rather than the *goal*, turning A\* into blind Uniform-Cost Search with an inconsistent noise term.
2. **Dead / Impossible Relaxation Check & Stale Local Mutation (`GOAPPlanner.cpp:122-126`):**
   `else if (adjacent.getG() > adjacent.getG() + current.getG())` is mathematically impossible for any `current.getG() >= 0` (`x > x + y` is always `false`). Worse, `adjacent` is a temporary copy inside `adjacents`, not the matching entry in `openList`, so a cheaper path never updates `openList`.
3. **Node Equality Aliases Distinct World States (`GOAPNode.cpp:25-28`):**
   `bool GOAPNode::operator==(GOAPNode n) { return action == n.getAction(); }` compares *only* the `UGOAPAction*` pointer and ignores `world`! Thus `containsNode(adjacent, openList)` merges completely unrelated world states produced by the same action, and `openList.Remove(current)` can delete the wrong node.
4. **No Closed-Set Deduplication, Uninitialized `maxDepth`, & Reversed Plan Printing (`GOAPPlanner.cpp:10-18, 129-145`; `GOAPController.cpp:160-164`):**
   - Neither `GOAPPlanner()` nor `GOAPPlanner(c, g, a)` initializes `maxDepth`.
   - `generatePlan` never checks `closedList` before pushing states to `openList`, permitting oscillating cycles (`A -> B -> A -> B`) up to `closedList.Num() > maxDepth`.
   - `sol.Push(planNode.getAction())` stores the plan in reverse (`sol[Num()-1]` is the first action); `executeGOAP()` pops the back (`plan[plan.Num() - 1]`), while `debugInfo()` prints `plan[0..Num()-1]` backwards.
5. **Forward Search Instead of Regressive Backward Chaining (`GOAPPlanner.cpp:61-74`):**
   Forward search blindly branches on every satisfied action regardless of goal relevance, blowing up branching factor on rich NPC domains where goal-directed regressive planning (working backward from `goal` preconditions) dramatically prunes irrelevant actions.
6. **CDO Corruption, Raw `new` Leak, & Null Crash (`GOAPController.cpp:21, 38`; `GOAPAction.cpp:31`):**
   - `AGOAPController::BeginPlay()` stores `actions[i].GetDefaultObject()` in `auxActions`, mutating shared Class Default Objects across every NPC instance (`create_P_E()`, `setTarget()`).
   - `planner = new GOAPPlanner(...)` has no matching `delete` (leaks on controller destroy).
   - `UGOAPAction::getTargetsList(APawn* p)` calls `p->GetWorld()` and `GetAllActorsOfClass(..., targetsType, ...)` without checking `p != nullptr` or `targetsType != nullptr`.

---

## 3. Plugin 2 Deep Dive: `Procedural NPC Crowds V3` (`Pedestrian_System` v3.1)

### 3.1 Source Inventory & Dependencies
- **Build File (`Pedestrian_System.Build.cs`):** Public `Core`, `Engine`; Private `CoreUObject`, `Engine`, `Slate`, `SlateCore`, `AIModule`, `GameplayTasks`, `NavigationSystem`.
- **Files (43 files, 3,257 LOC):**
  - **V3 Runtime (`V3/`):** `AC_CrowdSpawnerV2.{h,cpp}`, `AC_NPCSpawnActivator.{h,cpp}`, `AC_ProceduralNPCOptimizer.{h,cpp}`, `PedestrianPathV2.{h,cpp}`, `ProceduralCrowdsSubsystem.{h,cpp}`, `BPFL_BehaviorTreeHelpers.{h,cpp}`, `I_NPCSpawningInterface.{h,cpp}`.
  - **V3 Behavior Tree Tasks (`V3/BehaviorTasks/`):** `BTTask_DetectBlockingObject.{h,cpp}`, `BTTask_FindNextWaypointV3.{h,cpp}`, `BTTask_FindRandomPathPointV3.{h,cpp}`, `BTTask_MoveCharacterAlongSpline.{h,cpp}`, `FindPathPointForward_V3.{h,cpp}`.
  - **V1 Legacy (`Public/`, `Private/`):** `CrowdSpawner`, `PedestrianDestroyer`, `NPCActionInterface` (34 numbered `NPCAction1..34` events), `BTTask_FindNextWaypoint`, `BTTask_FindPathPointForward`, `BTTask_FindRandomPathPoint`, `BTTask_PerformAction`, `BTTask_Wander`.

### 3.2 Core Algorithms
- **`APedestrianPathV2`:** Places `PathPointActor` waypoints (`DistanceBetweenPathPoints = 600`) and `SpawnerActor`s (`DistanceBetweenSpawners = 2000`) along a `USplineComponent`, with `CopySelectedSpline()` to snap onto road splines.
- **Spline Navigation (`UBTTask_MoveCharacterAlongSpline`):** Sphere-traces ahead of the pawn (`TraceStartLocation = 225`, `TraceDistance = 600`, `SphereRadius = 300`), extracts the owning actor's `USplineComponent`, projects `Hit.ImpactPoint` to spline distance (`ClosestDistance + SplineForwardOffset`), and adds random `PathfindingSeparation` box jitter to write `MoveToVector`.
- **Blocking Avoidance (`UBTTask_DetectBlockingObject`):** Forward sphere-trace (`TraceDistance = 75`, `SphereRadius = 35`); if blocked, randomly sidesteps left or right by `AvoidanceAmount = 250`.
- **Distance Streaming & Skeletal LOD (`UAC_NPCSpawnActivator`, `UAC_CrowdSpawnerV2`, `UAC_ProceduralNPCOptimizer`):** Caches spawner/pawn actors around player, triggers spawn/destroy within `MaxSpawnDistance = 8000`, and adjusts `USkeletalMeshComponent` update rate, shadows, movement tick interval, and Behavior Tree active state across `FProceduralNPCOptimizationLOD` distance bands.

### 3.3 Concrete Upstream Bugs & Bottlenecks Found in `Pedestrian_System` v3.1
1. **Spline Input-Key vs. Distance Mixing Bug (`BTTask_MoveCharacterAlongSpline.cpp:147-148`):**
   The primary branch correctly converts `FindInputKeyClosestToWorldLocation` to world distance via `GetDistanceAlongSplineAtSplineInputKey`, then adds `SplineForwardOffset = 600`. The fallback refind branch skips that conversion and adds `600.0f` directly to the raw input key (`0..N`), teleporting targets to the far end of the spline.
2. **Doubled World-Location Vector in Re-Find Sphere Traces (`BTTask_FindNextWaypointV3.cpp:98`; `BTTask_FindRandomPathPointV3.cpp:52`):**
   `const FVector EndRefind = Start + ControlledPawn->GetActorLocation();` adds the pawn's world coordinates to itself (`2 * pos`) instead of `Start + Forward`, sweeping a multi-kilometer cylinder across the map.
3. **Random-Before-Filter & `HitArray.Num() > 1` Drop Bugs (`BTTask_FindNextWaypointV3.cpp:64-91`, `BTTask_FindPathPointForwardV3.cpp:65-95`, `BTTask_MoveCharacterAlongSpline.cpp:65-89`):**
   Requires `HitArray.Num() > 1` (discarding valid single-waypoint hits) and rolls `RandomIndex` *before* checking `ActorHasTag(ObjectFilterTag)`, failing the BT task whenever a random hit happens to be a wall or prop.
4. **Unbounded Duplicate-Leaking `BTIgnoreArray` (`ProceduralCrowdsSubsystem.cpp:27-34`):**
   `AddToBTIgnoreArray` calls `BTIgnoreArray.Add(ActorToAdd)` instead of `AddUnique`, growing the global ignore list indefinitely with duplicate and stale pointers.
5. **Oscillating Random Avoidance (`BTTask_DetectBlockingObject.cpp:70`):**
   `const bool bGoRight = FMath::RandBool();` flips left/right randomly per check, causing oncoming pedestrians to dance left-and-right in deadlocks instead of consistently keeping right.
6. **Untracked Stack `FTimerHandle` & Uninitialized `TimerTickRate` (`AC_ProceduralNPCOptimizer.cpp:32-33, 124-131`):**
   `FTimerHandle TickTimerHandle;` is local to `BeginPlay()`, cannot be cancelled on `EndPlay()`, and `TimerTickRate` defaults to uninitialized memory/zero (`SetTimer` fails or fires continuously); `ToggleBehaviors` calls `BrainComponent->StartLogic()` repeatedly on every active tick, restarting Behavior Trees!
7. **Single-Player Lock-In & Whole-Level `AActor` Scan (`AC_NPCSpawnActivator.cpp:99`; `AC_CrowdSpawnerV2.cpp:85`; `AC_ProceduralNPCOptimizer.cpp:54`):**
   `CacheNPCActors` calls `GetAllActorsOfClass(AActor::StaticClass())` on `BeginPlay`, and spawner/optimizer logic hardcodes `GetPlayerPawn(0)`.
8. **Missing Crowd Flow Dynamics:**
   No continuous sidewalk corridor attraction, no bi-directional lane passing bias, and no local crowd-density speed throttling (causing dense crowds to jam or bump).

---

## 4. Plugin 3 Deep Dive: `NPC Eyes Sight System PRO` (`NPCEyesSightPRO` v1.3.5)

### 4.1 Source Inventory & Dependencies
- **Build File (`NPCEyesSightPRO.Build.cs`):** Public `Core`; Private `CoreUObject`, `Engine`, `Slate`, `SlateCore`.
- **Files (7 files, 1,084 LOC):**
  - `NPCEyesPointsPro.{h,cpp}` (`57 + 74` LOC): Target component listing skeletal socket names (`pointsNameArr`), target `USceneComponent`, and registered `lightComponentsArr`.
  - `NPCEyesSightProComponent.{h,cpp}` (`228 + 638` LOC): Sensor component + `NPCEyesProThread : FRunnable` executing background visibility, illumination, and shadow projection checks.
  - `NPCEyesSightPRO.{h,cpp}` (`15 + 19` LOC): Module boilerplate.

### 4.2 Core Algorithms
- **Multi-Point Target Sockets (`UNPCEyesPointsPro`):** Tests multiple body sockets (`head`, `spine`, `hand`, etc.) and short-circuits on the first visible socket.
- **Target Illumination Gate (`bIsTargetShouldBeIlluminated`):** For each socket, loops over `DirectionalLightComponent`, `PointLightComponent`, and `SpotLightComponent`, checks attenuation radius and `SpotLight->OuterConeAngle`, and line-traces from light to socket.
- **Shadow Spotting (`bIsCanFindShadow`):** Fires a ray from light through illuminated body sockets (`sunDistance` / `attenuationRadius + sunShadowDistance`) to locate a surface hit (`shadowHit_`), then tests if `shadowHit_` lies within the NPC's `maxViewingDistance` and `maxViewingAngle` and line-traces from NPC eyes to the shadow (`bIsShadow = true`).
- **Cone + Line-Trace Filter:** `viewAngle <= maxViewingAngle` (`90°`) and distance `<= maxViewingDistance` (`5000 uu`), verified via `LineTraceSingleByChannel`.

### 4.3 Concrete Upstream Bugs & Bottlenecks Found in `NPCEyesSightPRO` v1.3.5
1. **Severe Off-GameThread UObject & Physics Race (`NPCEyesSightProComponent.cpp:303-613`):**
   `NPCEyesProThread::Run()` runs on a background `FRunnableThread` while directly accessing `AActor*`, `GetComponentByClass`, `GetSocketLocation`, light components, and calling `ownerActor->GetWorld()->LineTraceSingleByChannel(...)` without GameThread marshaling or GC protection.
2. **Sight Flicker via `TryLock()` Empty Fallback (`NPCEyesSightProComponent.cpp:113-120, 626-637`):**
   `GetSeeEnemiesData` calls `m_mutex.TryLock()`. Whenever the worker thread holds the lock, `TryLock()` returns `false`, returning an empty `TArray` that makes `GetSeeEnemiesActorTimer()` broadcast false-negative `OnNotSeeEnemiesActors()`!
3. **Duplicate Sight Reporting (Shadow + Body) (`NPCEyesSightProComponent.cpp:311-549`):**
   When `bIsCanFindShadow` spots an enemy's shadow (`bIsSeeTargetShadow_ = true`), it only breaks the light loop and still runs the body-socket loop, adding the same enemy twice into `seeEnemiesDataArr`.
4. **Unclamped `acosf(DotProduct)` NaN Hazard & Light-Trace Ignore Bug (`NPCEyesSightProComponent.cpp:382, 400, 489, 518, 359, 493`):**
   - `acosf(FVector::DotProduct(...))` is never clamped to `[-1, 1]`, producing `NaN` when parallel vectors have dot product `1.0000001`.
   - Light traces pass `ownerActor` (the NPC) as the ignored actor and check `checkLightSocketHitResult_.GetActor() == enemy`, failing if skeletal sockets lie outside a capsule collider or if a trace doesn't hit the enemy itself.
5. **Thread-Name Comma-Operator Bug & Unsynced Parameters (`NPCEyesSightProComponent.cpp:218, 591-602`):**
   `(TEXT("%s_FSomeRunnable"), *ownerActor->GetName())` drops the format literal via the C comma operator; `SetEyesComponent`/`SetEyesParameters` write `npcEyesComponentRefTD`/`npcEyesParametersTD` without locking `m_mutex`; `rateSeeEvents` never updates `rateSeeEventsInThread` (`0.1f`).
6. **10 Hz `GetAllActorsOfClass` Polling (`NPCEyesSightProComponent.cpp:91-100`):**
   Every NPC scans all world actors for each enemy class 10 times per second on the GameThread.
7. **Missing Biophysical Vision Model:**
   Treats the entire `±90°` cone uniformly — no narrow high-acuity foveal zone vs. wide motion-sensitive peripheral zone, no crouch/speed concealment multipliers, and no head/eye `GazeController` (look-at tracking + saccade/scan sweeps).

---

## 5. Plugin 4 Deep Dive: `Advanced Flock System` (`AdvancedFlockSystem` v1.3.8)

### 5.1 Source Inventory & Dependencies
- **Build File (`AdvancedFlockSystem.Build.cs`):** Public `Core`; Private `CoreUObject`, `Engine`, `Slate`, `SlateCore`.
- **Files (5 files, 1,458 LOC):**
  - `FlockSystemActor.{h,cpp}` (`354 + 1,017` LOC): `AFlockSystemActor` (spawning `UInstancedStaticMeshComponent` boids inside `USphereComponent`, bounds `UBoxComponent`) + `FlockThread : FRunnable` running Reynolds flocking, leader wander/follow, predator flee, obstacle avoidance, and aquarium containment.
  - `AdvancedFlockSystem.{h,cpp}` (`15 + 19` LOC): Module boilerplate.

### 5.2 Core Algorithms
- **Reynolds 3D Boids:** Separation (`separationRadius / dist * separationScale`), Alignment (`avgVelocity * alignScale`), and Cohesion (`(avgPos - pos) * cohesionScale`) within `flockMateAwarenessRadius`.
- **Leader Wander & Seek:** Either a single global leader (`bUseOneLeader`), per-thread leader, or external `followActor` picks random destinations inside the oriented `BoxComponent` aquarium (or `flockWanderInRandomRadius`, clamped below `maxHeight`).
- **Predator Flee & Pursuit/Attack:** Detects `APawn` actors inside `BoxComponent`; either flees within `flockEnemyAwarenessRadius` with `escapeMaxSpeedMultiply` and `escapeMateRotationRate`, or pursues (`bFollowToPawn`) and deals damage within `attackRadius`.
- **Aquarium Bounds & Obstacle Avoidance:** Pushes out-of-box boids toward center (`SteeringAquarium`), pushes downward above `maxHeight` (`SteeringMaxHeight`), and steers away from `GetClosestPointOnCollision` (`SteeringAvoidance` / `SteeringAvoidanceComponent`).

### 5.3 Concrete Upstream Bugs & Bottlenecks Found in `AdvancedFlockSystem` v1.3.8
1. **Multiple Severe Cross-Thread Data Races (`FlockSystemActor.cpp:157-339, 820-851`):**
   - Calls `ownerActor->GetWorld()->GetTimeSeconds()`, `BoxComponentRef->GetComponentTransform()`, `AActor::GetActorLocation()`, and `UPrimitiveComponent::GetClosestPointOnCollision` directly from worker threads.
   - Mutates `flockThreadMembersArr[flockMemberID_]` element-by-element at line 322 *without* `m_mutex` while GameThread `GetFlockMembersData()` locks `m_mutex` to copy `flockThreadMembersArr`.
   - `PoolThreadArr[0]->flockThreadMembersArr` is read by sibling threads without synchronization; `SetOverlappingComponents` / `SetAvoidanceActor` overwrite `TArray`s unlocked.
   - `lastFrameTime` starts at `0.f` while `GetTimeSeconds()` is non-zero, causing a massive first-tick delta jump.
2. **Off-By-One Remainder Drop Bug & Uninitialized `numFlock` (`FlockSystemActor.cpp:14, 973`):**
   `if (flockID_ < mFlockMemberData.Num() - 1 && ...)` skips adding the final boid whenever `mFlockMemberData.Num() % maxUseThreads == 1`! `numFlock` is uninitialized in constructor, and `InitFlockParameters` unconditionally accesses `flockThreadMembersArr[0]` (crashes if 0 boids).
3. **Avoidance & Containment Overwrite Bug (`FlockSystemActor.cpp:220-275, 622-642`):**
   `fleeVec_ = avoidVec_` overwrites predator flee with obstacle avoidance, `SteeringAquarium` overwrites obstacle avoidance, and `SteeringAvoidanceComponent` overwrites `newVec_` on each overlapping primitive instead of summing — causing boids near a wall to ignore predators!
4. **Division-by-Zero NaN Corruption (`FlockSystemActor.cpp:684, 721, 868`):**
   `separationRadius / scale_` and `awarenessRadius / distanceToEnemy_` divide by zero whenever two boids or a boid and predator occupy the same coordinate.
5. **Broken Thread Priority & Comma-Operator Bug (`FlockSystemActor.cpp:49-81`):**
   `FlockThread` constructor switches on `flockParametersTHR.threadPriority` before `InitFlockParameters` populates it, and repeats `(TEXT("%s_FSomeRunnable"), *newActor->GetName())`.
6. **`O(N²)` Per-Thread Neighbor Scan & Cross-Partition Blindness (`FlockSystemActor.cpp:998-1017`):**
   Allocates a `TArray<int32>` per boid per frame and only inspects boids inside the same thread slice, severing flocking cohesion across thread boundaries; `Tick()` at line 493 checks `instanceIndex > GetInstanceCount()` (`>` instead of `>=`).

---

## 6. Clean-Room Foreplay Rust Upgrade Architecture (`crates/foreplay-ai`)

| Source UE Plugin | Foreplay Module (`MPL-2.0`) | Implemented Clean-Room Capabilities & Bug Fixes |
| :--- | :--- | :--- |
| **`GOAPNPC` v2.1** | `foreplay-ai::goap` | **True Regressive Backward-Chaining A\* Planner** (`GoapWorldState`, `GoapAction`, `GoapContext`, `GoapProceduralEvaluator`, `plan_goap_astar`, `plan_goap_astar_with_context`): binary-heap `f = g + h` with admissible `h_max` + dead-end pruning, strict consistency/no-clobber checks, full-world-state closed-set deduplication (`BTreeMap`), non-negative/finite cost validation, procedural cost & spatial `required_range` filtering, deterministic tie-breaking, and forward-ordered `GoapPlan` output. Complements `foreplay-ai::htn`. |
| **`NPCEyesSightPRO` v1.3.5** | `foreplay-ai::eyes` | **Biophysical Foveal/Peripheral Vision + Environmental Visibility + `GazeController`**: dual-zone `EyesAcuityConfig` (high-acuity foveal cone + wide motion-sensitive peripheral cone + 360° close proximity), multi-point `BodySocketSample` evaluation, `LightSourceSample` (directional/point/spot with smooth `InnerConeAngle`..`OuterConeAngle` falloff + clamped `acos`), shadow-projection detection (`ShadowSample`) deduplicated per target, target crouch/stance/speed visibility multipliers, and deterministic rollback-safe `GazeController` (`LookAtTarget`, `ScanSweep`, `SaccadeSequence` with neck yaw/pitch clamping). |
| **`Pedestrian_System` v3.1** (`CrowdSim`) | `foreplay-ai::flow_lane` | **Sidewalk Spline Flow & Density Throttling**: continuous arc-length `SidewalkLane` projection/lookahead (fixing UE input-key vs. distance bugs), lateral corridor containment, deterministic right-hand bi-directional pedestrian passing bias (eliminating `RandBool` oscillation), and local crowd-density speed scaling integrated cleanly with `CrowdAvoidance` (zero-alloc RVO2/ORCA). |
| **`AdvancedFlockSystem` v1.3.8** | `foreplay-ai::flock` | **3D Spatial-Hashed Reynolds Boids (`FlockSimulation`)**: `O(N)` uniform 3D spatial hash across the whole flock, zero-division-safe separation/alignment/cohesion, additive priority-blended predator flee + spherical obstacle avoidance + oriented `AquariumBounds` & `max_height` containment, and deterministic `SplitMix64` leader wander/target seek. |

---

## 7. Verification Plan

After implementing all four modules in `crates/foreplay-ai/src/` and exporting them from `lib.rs`, verify 100% pass and zero warnings under Foreplay's strict workspace lints (`edition = "2024"`, `missing_debug_implementations = "warn"`, `clippy -D warnings`):

```bash
cargo test -p foreplay-ai && cargo clippy -p foreplay-ai --all-targets -- -D warnings
```
