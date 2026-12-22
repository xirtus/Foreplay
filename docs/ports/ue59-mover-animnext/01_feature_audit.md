# UE 5.9 Mover 2.0, ChaosMover & AnimNext (`UAF`) — Stage A Audit & Stage C Clean-Room Architecture Report

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Source UE 5.9 Plugins (audited read-only on disk; zero `.uasset`/`.cpp`/`.h` proprietary code copied):**  
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/Mover/Source/` (`37M` plugin dir; `230` source files: `118` `.h`, `108` `.cpp`)  
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/ChaosMover/Source/` (`20M` plugin dir; `131` source files: `66` `.h`, `64` `.cpp`)  
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/MoverAnimNext/Source/` (`5.3M` plugin dir, `FriendlyName: "Mover UAF"`; `42` source files: `20` `.h`, `21` `.cpp`)  
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/UAF/` (`213M` plugin suite across 14 modules; `2,229` source files: `1,145` `.h`, `1,041` `.cpp`)  
> **Stage C Runtime Implementation (`MPL-2.0`):** [mover2.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/mover2.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/lib.rs)

---

## 1. Executive Summary & UE 5.9 Plugin Footprint

Unreal Engine 5.9 completes a generational architectural shift across both character/actor movement and skeletal animation:

1. **Mover 2.0 (`Mover` + `ChaosMover`) replaces legacy `UCharacterMovementComponent` (`CMC`):**
   - `CMC` is a single monolithic `ActorComponent` coupled tightly to `ACharacter`, `FSavedMove_Character`, and game-thread sweep callbacks. It mixes high-frequency rollback kinematic state with configuration parameters, struggles to compose simultaneous forces/root-motion warps cleanly, and historically drops/clamps momentum or sub-frame time across mid-tick landing transitions.
   - **Mover 2.0** decouples **data** (`FMoverTickStartData`, `FMoverSyncState`, `FMoverAuxStateContext`, `FMoverInputCmdContext`), **composable move generators** (`FLayeredMoveBase`, `ULayeredMoveLogic` / `UMovementModifierLogic` + `IMoveProposer`), **priority/mix-mode arbitration** (`FMovementMixer` producing `FProposedMove`), **modular movement modes** (`UBaseMovementMode`, `UBaseMovementModeTransition`), and **multi-substep time-refunding state machines** (`UMovementModeStateMachine`, `UE::ChaosMover::FMoverStateMachine`) backed by either `NetworkPrediction` (`UMoverNetworkPredictionLiaisonComponent`), standalone ticks (`UMoverStandaloneLiaisonComponent`), or async physics (`UChaosMoverSimulation`).
2. **AnimNext — rebranded in UE 5.9 as `UAF` (Universal Animation Framework) + `MoverAnimNext` — replaces legacy `UAnimInstance` / `AnimBP`:**
   - Legacy `AnimBP` inherits from `UAnimInstance`, storing implicit mutable state inside UObject graph nodes evaluated on the game thread via monolithic `FAnimNode_*` classes and virtual pointer trees.
   - **AnimNext / `UAF`** replaces OOP node inheritance with **flat, data-driven Trait Stacks** (`FRigUnit_AnimNextTraitStack`, `FNodeTemplateBuilder`) implementing orthogonal **Trait Interfaces** (`IUpdate`, `IEvaluate`, `IHierarchy`, `IInertializerBlend`, `ISmoothBlend`, `IDiscreteBlend`) compiled into contiguous `FNodeTemplate` + `FInstanceData` memory blocks and lowered into lazy `FEvaluationProgram` VM passes over `FLODPoseHeap`.
   - **`MoverAnimNext`** (`FriendlyName: "Mover UAF"`) bridges `UAF` directly into the **simulation/physics thread** (`IUAFMoverSimulationHost`, `RunGraphStepOnce`, `FUAFMoverGraphSnapshot`, `FUAFMoverSyncStateSyncExtension`, `FUAFMoverPose`) so animation state snapshots roll back alongside movement state during network misprediction resimulation.

### 1.1 Audited UE 5.9 Plugin Inventory

| Plugin | Disk Size | Source Files | Headers (`.h`) | Implementations (`.cpp`) | Key Dependencies (`*.uplugin`) | Primary Role in UE 5.9 |
|---|---:|---:|---:|---:|---|---|
| **`Mover`** | `37M` | `230` | `118` | `108` | `NetworkPrediction`, `MotionWarping`, `PoseSearch`, `Water`, `ChaosVD` | Core rollback movement framework, `FMoverSyncState`/`FMoverAuxStateContext`, `FLayeredMoveGroup`, `UBaseMovementMode`, `URollbackBlackboard` |
| **`ChaosMover`** | `20M` | `131` | `66` | `64` | `Mover` | Async physics-thread `UChaosMoverSimulation`, `Chaos::FCharacterGroundConstraintHandle`, `UChaosCharacterWalkingSource`, `UChaosCharacterLandingCheck`, `ChaosPathedMovement` |
| **`MoverAnimNext`** | `5.3M` | `42` | `20` | `21` | `Mover`, `UAF`, `UAFAnimGraph`, `UAFAnimNode`, `RigVM`, `ChaosMover` | Worker-thread UAF graph execution inside Mover substeps, `FUAFMoverGraphSnapshot` rollback sync, `RigUnit_GenerateMoverTrajectory`, `FUAFMoverPose` interpolation |
| **`UAF` (14 modules)** | `213M` | `2,229` | `1,145` | `1,041` | `RigVM`, `UAFAnimGraph`, `UAFAnimNode`, `UAFWarping`, `UAFPoseSearch`, `UAFChooser`, `UAFStateTree`, `UAFControlRig`, `UAFLayering`, `UAFMirroring`, `UAFMass` | Next-gen trait-stack animation runtime (`AnimNext` successor), `FEvaluationProgram`, `FBlendSmootherCoreTrait`, `FDeadBlendingState`, `FSteeringTrait` |

*(Cross-referenced additional UE 5.9 Mover examples: `MoverExamples` (`ZipliningMode.h`, `FollowSplineMode.h`, `FollowPathMode.h`) and `MoverIntegrations` (`MoverMassIntegration`).)*

---

## 2. Stage A Deep Audit: How UE 5.9 Mover 2.0 Replaces `UCharacterMovementComponent`

### 2.1 Strict State Partitioning: `FMoverTickStartData`, `FMoverSyncState`, and `FMoverAuxStateContext`

In legacy `CMC`, replication, client prediction, and tuning properties are intermingled on `UCharacterMovementComponent` and `FSavedMove_Character`. Mover 2.0 enforces a strict functional boundary inside `MoverSimulationTypes.h` and `MoverSyncState.h`:

- **`FMoverTimeStep` (`MoverTypes.h`):** Carries `ServerFrame`, `BaseSimTimeMs`, `StepMs`, `bIsResimulating`, and `bIsFirstResimFrame`, providing `FMoverTime::ElapsedSecondsTo()` with exact integer frame arithmetic in fixed-dt mode (`FrameCount != INDEX_NONE`) and millisecond arithmetic in variable-dt mode.
- **`FMoverTickStartData` (`MoverSyncState.h`):** Immutable tick input bundle consisting of:
  1. `InputCmd: FMoverInputCmdContext` (`FCharacterDefaultInputs`: `EMoveInputType::{Invalid, DirectionalIntent, Velocity, None}`, `MoveInput`, `OrientationIntent`, `ControlRotation`, `SuggestedMovementMode`, `MovementBase`, `bIsJumpJustPressed`, `bIsJumpPressed`; plus `FMoverMotionWarpingInputs::WarpTargets`).
  2. `SyncState: FMoverSyncState` — **high-frequency rollback-authoritative state**:
     - `MovementMode: FName` (mode active at end of prior frame)
     - `LayeredMoves: FLayeredMoveGroup` & `LayeredMoveInstances: FLayeredMoveInstanceGroup`
     - `MovementModifiers: FMovementModifierGroup` & `InstancedMovementModifiers: FMovementModifierInstanceGroup`
     - `SyncStateCollection: FMoverDataCollection` containing mandatory `FMoverDefaultSyncState` (`Location`, `Orientation`, `Velocity`, `AngularVelocityDegrees`, `MoveDirectionIntent`, `MovementBase`, `MovementBaseBoneName`, `MovementBasePos`, `MovementBaseQuat`) and optional mode-specific state structs (e.g. `FFloorResultData`, `FZipliningState`).
     - Implements `ShouldReconcile()`, `NetSerialize()`, and `Interpolate()`. Note `FMoverInstanceHandle` (`MoverTypes.h`) deliberately excludes itself from equality comparisons so locally minted 64-bit activation handles survive rewind/replay without triggering spurious server corrections.
  3. `AuxState: FMoverAuxStateContext` — **low-frequency auxiliary state** (`AuxStateCollection: FMoverDataCollection`) that changes rarely (speed overrides, gravity scale, stance/resource exhaustion) so high-frequency sync state frames stay compact and predictable.
- **`URollbackBlackboard` (`MoveLibrary/RollbackBlackboard.h`):** Replaces `UMoverBlackboard` for transient non-replicated simulation caches (e.g. `CommonBlackboard::LastFloorResult`, `LastFoundDynamicMovementBase`, `Blackboard::GroundDynamicsInfo`) using circular ring buffers (`EBlackboardSizingPolicy`, `EBlackboardPersistencePolicy`, `EBlackboardRollbackPolicy::{InvalidatedOnRollback, IgnoreRollback}`) to avoid heap churn and stale read leaks on rollback.

### 2.2 `FLayeredMoveBase` -> `ULayeredMoveLogic` / `IMoveProposer` & `FMovementMixer`

Instead of overriding `CalcVelocity` inside a giant `CMC` subclass for dashes, knockbacks, jumps, or root-motion montages, Mover 2.0 stacks independent move producers into `FProposedMove` (`MoveLibrary/MovementUtilsTypes.h`):

- **`FProposedMove`:** Contains `PreferredMode`, `DirectionIntent`, `LinearVelocity`, `AngularVelocityDegrees`, `bHasDirIntent`, and `MixMode: EMoveMixMode`.
- **UE 5.9 Layered Move Evolution (`Mover/README.md`, `LayeredMove.h`, `LayeredMoveBase.h`):**
  - Legacy struct-polymorphic `FLayeredMoveBase` (`FLayeredMove_LinearVelocity`, `FLayeredMove_JumpImpulseOverDuration`, `FLayeredMove_JumpTo`, `FLayeredMove_Launch`, `FLayeredMove_AnimRootMotion_SimDriven`) and `ULayeredMoveLogic` are actively **marked for retirement** (`README.md` L62-67) in favor of **Instanced Movement Modifiers** (`UMovementModifierLogic` + `FMovementModifierInstancedData` + `IMoveProposer`), which separate stateless logic UObjects from small replicated data structs and support async worker-thread execution (`SupportsAsync()`).
  - **Root Motion Warping (`AnimRootMotionWarpingTypes.h`, `AnimRootMotionLayeredMove.h`):** Snapshots `FMoverResolvedWarpTarget`s from `UMotionWarpingComponent` onto the game thread, replicates them via `FMoverMotionWarpingInputs`, and writes `LastPrimaryVisualComponentRelativeTransform` to the blackboard so `FLayeredMove_AnimRootMotion_SimDriven::GenerateMove_Async()` computes skew-warped velocity on the physics worker thread without touching UObjects.
- **Deterministic Blending (`FMovementMixer`, `MoveLibrary/MovementMixer.cpp`):**
  1. `MixPrioritizedMove()` aggregates all active layered moves and proposing modifiers into `CombinedLayeredMove`. Conflicting overrides (`OverrideVelocity`, `OverrideAll`, `OverrideAllExceptVerticalVelocity`) resolve strictly by highest `Priority`, breaking ties by earliest `StartSimTimeMs` (`CheckPriority`). `AdditiveVelocity` adds linearly unless blocked by a higher-priority override.
  2. `MixProposedMoves()` combines `CombinedLayeredMove` with the active mode's `GenerateMove()` output (`OverrideAllExceptVerticalVelocity` projects `UpDirection` out of the override and re-attaches the mode's existing vertical velocity—critical for allowing gravity falling during horizontal root motion).
  3. `ApplyResidualVelocity` / `ResidualClamping` (`FLayeredMoveFinishVelocitySettings`: `MaintainLastRootMotionVelocity`, `SetVelocity`, `ClampVelocity`) and `FinalizeMoveMix(FMoverFinalMixContext)` run before execution.

### 2.3 `UBaseMovementMode`, `UBaseMovementModeTransition` & Mid-Tick Substep Time Refunding

`UMovementModeStateMachine::OnSimulationTick` (`MovementModeStateMachine.cpp`) and `UE::ChaosMover::FMoverStateMachine` (`ChaosMoverStateMachine.cpp`) eliminate single-step frame momentum loss via a **time-refunding substep loop** (`while (TotalUsedMs < TimeStep.StepMs)`):

1. **Transition Evaluation (`UBaseMovementModeTransition`):** Evaluates mode-local `Transitions` first, then `GlobalTransitions` (`MovementModeTransition.h`). If `Evaluate()` returns `NextMode != CurrentModeName` (or `bAllowModeReentry`), `MovementEndState.RemainingMs` is set to the full `SubTimeStep.StepMs` and `Trigger()` runs before transferring remaining time to the next mode.
2. **Mode Execution & Partial-Frame Time Refund (`FallingMode.cpp`):**
   - `UFallingMode::SimulationTick_Implementation` sweeps `MoveDelta = ProposedMove.LinearVelocity * DeltaSeconds` (`TrySafeMoveUpdatedComponent`).
   - If `Hit.IsValidBlockingHit()` and `UAirMovementUtils::IsValidLandingSpot()` succeeds mid-tick (`Hit.Time < 1.0`, or after a wall-slide hit), `PctTimeApplied` captures the exact consumed fraction (`DeltaSecondsUsed = DeltaSeconds * PctTimeApplied`).
   - `CaptureFinalState` (`FallingMode.cpp` L361-417) refunds `RemainingMs = (1.0f - (DeltaSecondsUsed / DeltaSeconds)) * DeltaSeconds * 1000.f` (whenever `DeltaSeconds - DeltaSecondsUsed >= 0.0001f`), cancels vertical velocity (`bCancelVerticalSpeedOnLanding`), preserves horizontal ground velocity (and records `FMovementRecord::GetRelevantVelocity()`), queues `CommonLegacySettings->GroundMovementModeName` (`Walking`), and emits `FLandedEventData`.
3. **Substep Continuation & Safeguards (`MovementModeStateMachine.cpp` L314-733):**
   - `SubstepUsedMs = SubTimeStep.StepMs - RemainingMs` advances `CurrentBaseTimeStep.BaseSimTimeMs` and `TotalUsedMs`.
   - `AdvanceToNextMode()` switches to `Walking` immediately, and the next iteration of `while (TotalUsedMs < TimeStep.StepMs)` runs `Walking` for the remaining `RemainingMs` inside the **same tick**!
   - **Critical Edge-Case Fixes Observed in UE 5.9:**
     - *Infinite Refund Guard:* `NumConsecutiveFullRefundedSubsteps >= MaxTimesToRefundSubstep` forces time advancement if two modes ping-pong `RemainingMs == StepMs`.
     - *Single-Tick Layered Move Survival:* `bRemoveFinishedLayeredMoves = (SubstepUsedMs > 0.0f)` (`MovementModeStateMachine.cpp` L318-321, L729) prevents a 0-duration impulse/layered move from being purged after a 0-ms transition refund before it can apply to the target mode's re-run!
     - *Zero-Progress Ceiling Penetration:* `FallingMode.cpp` L273-295 consumes `PctTimeApplied = 1.0` when stuck against non-walkable geometry (`PctTimeApplied <= UE_KINDA_SMALL_NUMBER`) instead of endlessly refunding time.

### 2.4 `ChaosMover` & Extended Modes (`Sliding`, `Ziplining`, `PathedMovement`)

- **`ChaosMover` (`UChaosMoverSimulation`, `UE::ChaosMover::FMoverStateMachine`):** Moves movement simulation onto the Chaos physics thread using `Chaos::FCharacterGroundConstraintHandle` and `UChaosMoverSourceBase` (`UChaosCharacterWalkingSource`, `UChaosCharacterAirSource`, `UChaosCharacterSwimmingSource`, `UChaosCharacterFlyingSource`, `UChaosCharacterSmoothWalkingSource`) plus `UChaosCharacterLandingCheck` (`FractionalLandingImpulse`) so dynamic rigid bodies react physically to landing/pushing forces while preserving networked physics rollback (`FChaosNetLayeredMovesQueue`, `FChaosMoverPredictedTrajectoryData`).
- **Additional Modes:** `UCommonLegacyMovementSettings` + `WalkingMode`, `FallingMode`, `FlyingMode`, `SwimmingMode`, `NavWalkingMode`, `SmoothWalkingMode`, `SimpleSpringWalkingMode`, plus `ChaosPathedMovementMode` and `MoverExamples::UZipliningMode` / `UFollowSplineMode` (in `MoverExamples` and `README.md` Project Titan sliding/gliding/grappling references).

---

## 3. Stage A Deep Audit: How `AnimNext` (`UAF`) & `MoverAnimNext` Replace `AnimBP`

### 3.1 From `UAnimInstance` Inheritance to Composable Data-Driven Trait Stacks (`UAF`)

Legacy `UAnimInstance` / `AnimBP` relies on a rigid inheritance hierarchy, game-thread property binding, and polymorphic `FAnimNode_Base` sub-graphs where adding blending, inertialization, or procedural bone offsets requires creating or subclassing heavy `UAnimGraphNode_*` classes.

UE 5.9 `UAF` (`UAF` + `UAFAnimGraph` + `UAFWarping`) replaces this with a data-oriented **Trait ECS**:
- **Trait Stack Synthesis (`FRigUnit_AnimNextTraitStack`, `FNodeTemplateBuilder`):**
  - Instead of fixed node subclasses, a graph node is compiled from an ordered stack of lightweight traits (`FBaseTrait`, `FAdditiveTrait`, e.g., `FBlendSmootherCoreTrait`, `FBlendSmootherTrait`, `FSteeringTrait`, `FOffsetRootBoneTrait`, `FStrafeWarpingTrait`, `FOverrideRootMotionTrait`) identified by `FTraitUID`.
  - `FNodeTemplateBuilder` packs trait descriptors and per-instance state (`FTrait::FInstanceData`) contiguously in memory—eliminating per-node heap indirections and UObject GC tracking inside the evaluation hot loop.
- **Two-Phase Traversal (`IUpdate` -> `IEvaluate` -> `FEvaluationProgram`):**
  1. `IUpdate` (`UpdateGraph`, `FTraitUpdateState`): Propagates `DeltaTime`, `TotalWeight`, `TotalTrajectoryWeight`, `bIsBlendingOut`, and `bIsNewlyRelevant` top-down, dispatching trait events (`FAnimNextInertializationRequestEvent`) and updating blend smoothers (`FBlendSmootherCoreTrait` normalizing per-child `FAlphaBlend` weights).
  2. `IEvaluate` (`PreEvaluate` / `PostEvaluate`, `FEvaluateTraversalContext`): Instead of immediately writing bone matrices during graph traversal, traits append stateless VM instructions (`AppendTask`) into an `FEvaluationProgram`, which executes linearly over `FLODPoseHeap` (`FDeadBlendingState` extrapolating bone velocities, `FSteeringTrait` warping root rotation toward `TargetOrientation`).

### 3.2 `MoverAnimNext` ("Mover UAF") Lockstep Simulation Integration

`MoverAnimNext` (`UAFMoverSimulationHost.h`, `UAFMoverGraphStep.h`, `UAFMoverGraphStep.cpp`, `UAFMoverTypes.h`, `UAFMoverSyncStateSyncExtension.h`) closes the classic desync gap between gameplay movement and skeletal animation:
- **`IUAFMoverSimulationHost`:** Abstracts `MoverStandalone` (`UAFMoverKinematicHost`) vs. `ChaosMover` (`UAFMoverChaosHost`), exposing `GetStepState()`, `GetPreviousStepState()`, `GetVisualRelativeTransform()`, and `PredictTrajectory()`.
- **`RunGraphStepOnce()` (`UAFMoverGraphStep.cpp`):** Executes once per simulation `ServerFrame` (even during physics-thread substeps and rollback resimulation!), restores `FUAFAnimNodeStateSnapshot` from `FUAFMoverGraphSnapshot`, evaluates the UAF event graph (feeding `FUAFMoverTrajectoryHistory` + `FUAFMoverPredictedTrajectory` from `RigUnit_GenerateMoverTrajectory` / `RigUnit_TrajectoryAnalysis`), captures the post-step snapshot back into `FUAFMoverGraphSnapshot`, and outputs `FUAFMoverGraphStepResult` (`RootMotionDelta`, `BlendWeight`, `FinalLinearVelocity`, `FinalAngularVelocityDegrees`) plus `FUAFMoverPose` (`FLODPoseHeap`).
- **`FUAFMoverSyncStateSyncExtension`:** Optionally stores graph snapshots directly inside `FMoverSyncState::SyncStateCollection` (`UAFMover.SnapshotInSyncState`) for deterministic server reconciliation and smooth `FUAFMoverPose::Interpolate()` on the game thread.

---

## 4. Stage C Clean-Room Architecture: Foreplay `foreplay-physics::mover2` (`MPL-2.0`)

While UE 5.9 Mover 2.0 and UAF dramatically improve modularity over `CMC` and `AnimBP`, the C++ implementation still carries substantial Unreal Engine runtime scaffolding (`UObject` outer chains, `UScriptStruct` reflection, `TSharedPtr<FLayeredMoveBase>` heap allocations per move activation, `FTransactionallySafeRWLock` queues, `TWeakObjectPtr` component references, and `FArchive` `NetSerialize` virtual dispatch).

Foreplay's clean-room Rust architecture (`crates/foreplay-physics/src/mover2.rs`, `MPL-2.0`, edition 2024) captures the exact algorithmic strengths of Mover 2.0 + ChaosMover + AnimNext while making the hot path **100% zero-heap-allocation, `Copy`, and bit-exact**:

| UE 5.9 Concept | UE 5.9 C++ Overhead / Friction | Foreplay `foreplay-physics::mover2` Clean-Room Rust Design |
|---|---|---|
| `FMoverSyncState` + `FMoverDefaultSyncState` | Heap-allocated `FMoverDataCollection` (`TInstancedStruct`), `TWeakObjectPtr<UPrimitiveComponent>`, `TArray<TSharedPtr<FLayeredMoveBase>>` | **`MoverSyncState`** (`Copy + Clone + PartialEq + Serialize + Deserialize`): flat value struct holding `position: Vec3`, `velocity: Vec3`, `orientation_yaw: f32`, `active_mode: MoverModeId`, `movement_base_id: Option<NodeId>`, `is_grounded`, `floor_normal`, `sim_tick`, and an inline fixed-capacity `LayeredMoveStack` (`[Option<ActiveLayeredMove>; 16]`). Zero heap allocation; bit-exact `.to_bits()` rollback verification. |
| `FMoverAuxStateContext` | `FMoverDataCollection` wrapper with struct-type lookup | **`MoverAuxState`** (`Copy + Clone + PartialEq + Serialize + Deserialize`): explicit `max_speed_override: Option<f32>`, `gravity_scale: f32`, `stamina_exhausted: bool`, strictly isolated from `MoverSyncState`. |
| `FLayeredMoveBase` + `FLayeredMoveGroup` + `FMovementMixer` | Virtual `Clone()` / `GenerateMove()` heap allocations + 2 separate systems (legacy `FLayeredMoveBase` vs. `ULayeredMoveLogic`) | **`LayeredMove`** closed enum (`JumpImpulse`, `LaunchVelocity`, `RootMotionWarp { target_pos, duration_ticks }`, `DashBurst`, `KnockbackDecay`) + **`MixMode::{Additive, Override, OverrideVertical}`** + **`ProposedMove`** blended deterministically in stack-resident `ActiveLayeredMove` slots with `(priority, Reverse(start_tick), slot_idx)` tie-breaking. |
| `UBaseMovementMode` + `FMovementModeTickEndState::RemainingMs` | Virtual UObject graph + `MaxTimesToRefundSubstep` + manual `bRemoveFinishedLayeredMoves` flag across 3 classes | **`MoverModeId::{Falling, Walking, Flying, Swimming, Sliding, RailGrind}`** + **`TransitionEval::{Stay, Transition { next_mode, remaining_ms }}`** inside `MoverController::step()`. Mid-tick floor/water/rail hits refund exact unused `substep_ms` and advance `Walking`/`Sliding`/`RailGrind` in the same frame while preserving horizontal momentum and keeping 1-tick moves alive across 0-ms transitions. |
| `FRigUnit_AnimNextTraitStack` + `FNodeTemplateBuilder` + `IUpdate`/`IEvaluate` | `RigVM` bytecode + `FNodeTemplate` byte buffers + `FDeadBlendingState` heap `TArray`s | **`AnimNextTraitStack`** (`Copy + Clone + Serialize + Deserialize`): inline `[Option<AnimNextTrait>; 16]` stack of composable traits (`LocomotionGaitTrait`, `InertialBlendTrait`, `SlopeLeanTrait`, `LookAtAimTrait`) evaluating normalized gait/inertial blend weights (summing to `1.0`), procedural acceleration/turn lean angles, and clamped look-at aim offsets with zero OOP inheritance and zero allocations. |
| `UCommonLegacyMovementSettings` | Scattered across `UObject` `SharedSettingsClasses` | **`MoverFeelSpec`** with `to_feel_spec_knobs() -> Vec<FeelSpecKnob>` exposing all kinematic/mode/substep tuning parameters directly to Foreplay's editor & MCP harness (`foreplay-ir`). |

---

## 5. Verification & Integration Contract

- **Files Isolated To:**
  - Audit documentation: [01_feature_audit.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/ue59-mover-animnext/01_feature_audit.md)
  - Engine runtime (`MPL-2.0`): [mover2.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/mover2.rs), exported via `pub mod mover2;` in [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/lib.rs)
- **Downstream Engine Synergy:**
  - `PhysicsWorldState` (`shape_cast_sphere_3d`, `ray_cast_3d`, `grind_rails`) provides deterministic world collision & rail geometry without coupling `mover2` to raw OS calls or Rapier pointers inside rollback state.
  - `MoverSyncState` and `AnimNextTraitStack` remain pure `Copy` value types ready for Bevy `0.20` ECS components and `foreplay-net` deterministic rollback rings, while `foreplay-core::anim_tree::Skeleton3D` consumes `AnimNextEvalOutput` weights and procedural lean/aim transforms directly.
