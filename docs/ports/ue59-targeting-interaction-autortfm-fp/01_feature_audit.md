# UE 5.9 `GameplayTargetingSystem`, `InteractionInterface`, `AutoRTFM` & `FirstPersonSceneExtension` — Stage A Audit & Stage C Clean-Room Architecture Report

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Roadmap Items:** `#077` (`FirstPersonSceneExtension` / `FirstPersonWorldSpaceProjection`), `#079` (`GameplayTargetingSystem`), `#080` (`InteractionInterface`), `#084` (`AutoRTFM`)  
> **Source Artifacts Audited Read-Only on Disk (zero proprietary `.cpp`/`.h`/`.usf` code copied):**
> - **UE 5.9 `GameplayTargetingSystem` (`#079`):**
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/GameplayTargetingSystem/Source/GameplayTargetingSystem/Public/TargetingSystem/TargetingPreset.h` (`UTargetingPreset`)
>   - `Public/TargetingSystem/TargetingSubsystem.h` & `Private/TargetingSystem/TargetingSubsystem.cpp` (`UTargetingSubsystem`)
>   - `Public/Types/TargetingSystemTypes.h` (`FTargetingRequestHandle`, `FTargetingTaskSet`, `FTargetingDefaultResultData`, `FTargetingDefaultResultsSet`, `FTargetingSourceContext`, `FTargetingAsyncTaskData`, `FTargetingImmediateTaskData`)
>   - `Public/Tasks/TargetingTask.h`, `TargetingSelectionTask_AOE.h` & `Private/Tasks/TargetingSelectionTask_AOE.cpp` (`UTargetingSelectionTask_AOE`, `ETargetingAOEShape`)
>   - `Public/Tasks/TargetingSelectionTask_Trace.h` (`UTargetingSelectionTask_Trace`, `ETargetingTraceType`)
>   - `Public/Tasks/TargetingFilterTask_BasicFilterTemplate.h` & `Private/Tasks/TargetingFilterTask_BasicFilterTemplate.cpp`, `Public/Tasks/TargetingFilterTask_ActorClass.h`
>   - `Public/Tasks/TargetingSortTask_Base.h` & `Private/Tasks/TargetingSortTask_Base.cpp`, `Public/Tasks/TargetingFilterTask_SortByDistance.h` & `Private/Tasks/TargetingFilterTask_SortByDistance.cpp`
> - **UE 5.9 `InteractionInterface` (`#080`):**
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/InteractionInterface/Source/InteractableInterface/Public/InteractionTypes.h` (`FInteractionTargetConfiguration`, `FInteractionContextData`, `FInteractionContext`, `FInteractionQueryResults`)
>   - `Public/InteractableTargetInterface.h` (`IInteractionTarget`)
>   - `Public/InteractionTargetComponent.h` (`UInteractionTargetComponent`)
>   - `Public/InteractableInstigator.h` (`IInteractableInstigator`) & `Public/InteractionInstigatorComponent.h` (`UInteractionInstigatorComponent`)
>   - `Public/InteractableInterfaceLibrary.h` (`UInteractableInterfaceLibrary`)
>   - `Public/InteractionTask_WaitForTargets.h` & `Private/InteractionTask_WaitForTargets.cpp` (`UAbilityTask_GrantNearbyInteractionData`, `UGameplayAbility_Interact`, `IInteractionAbilityInterface`)
> - **UE 5.9 `AutoRTFM` (`#084`):**
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/AutoRTFM/Public/AutoRTFM.h` (`ETransactionResult`, `ETransactionStatus`, `EContextStatus`, `Transact`, `AbortTransaction`, `CascadingAbortTransaction`, `Open`, `Close`, `OnCommit`, `OnPreAbort`, `OnAbort`, `OnComplete`)
>   - `Public/AutoRTFM/CAPI.h`
>   - `Private/Transaction.h` & `Private/Transaction.cpp` (`AutoRTFM::FTransaction`, `Undo()`, `CommitNested()`, `CommitOuterNest()`)
>   - `Private/WriteLog.h` (`AutoRTFM::FWriteLog`, `FWriteLogEntry`, 64-bit packed `FRecord`)
> - **UE 5.9 First-Person World-Space Rendering (`#077`):**
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/FirstPersonSceneExtension.h` & `.cpp` (`FFirstPersonSceneExtension`, `FFirstPersonSceneExtensionRenderer`, `FFirstPersonViewBounds`)
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Renderer/Private/Shadows/FirstPersonSelfShadow.h` & `.cpp`, `Engine/Shaders/Private/FirstPersonSelfShadow.usf`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Engine/Public/SceneView.h` & `Private/SceneView.cpp` (`FFirstPersonParameters`, `FViewMatrices::WorldToFirstPerson`, `FViewMatrices::FirstPersonToWorld`, `GetFirstPersonHalfFieldOfViewPerAxis`)
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Engine/Private/Camera/CameraStackTypes.cpp` (`FMinimalViewInfo::TransformWorldToFirstPerson`, `TransformFirstPersonToWorld`, `CalculateFirstPersonFOVCorrectionFactor`)
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Engine/Public/Materials/MaterialExpressionFirstPersonOutput.h` & `Engine/Shaders/Private/MaterialTemplate.ush` (`ApplyMaterialFirstPersonTransform`, `TransformToFirstPerson`)
> **Stage C Runtime Implementations (`MPL-2.0`):**
> - [targeting_interaction_autortfm.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/targeting_interaction_autortfm.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/lib.rs)
> - [first_person_scene.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-fps/src/first_person_scene.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-fps/src/lib.rs)

---

## 1. Executive Summary

This report audits four Unreal Engine 5.9 gameplay and rendering architectures and specifies their deterministic, `MPL-2.0`, zero-`unsafe` clean-room Rust ports across `foreplay-abilities` and `foreplay-fps`:

1. **Composable Targeting Pipeline (`#079` — `GameplayTargetingSystem`):** Replaces ad-hoc target loops with a composable **Selection -> Filtering -> Sorting** preset pipeline (`TargetingPresetPipeline`) supporting `SphereAoe`, `ConeSector`, `CapsuleBeam`, and `RingAnnulus` selection shapes, multi-stage filtering (`TeamAffiliationFilter`, `RequiredTags`, `BlockedTags`, `HealthRatioBounds`, `NotOccludedMask`, `LineOfSightCallback`, `MaxTargetCap`), and normalized score sorting (`NearestDistance`, `FarthestDistance`, `CenterScreenAimAlignment`, `LowestHealthFirst`, `HighestThreatFirst`).
2. **Contextual Interaction Arbitration (`#080` — `InteractionInterface`):** Unifies world prompts (doors, loot chests, revive downed ally, zip-line, vehicle seat) via camera-ray alignment + proximity + priority tier scoring, gating on required/blocked `GameplayTag`s and line-of-sight, and driving deterministic `InstantTap`, `HoldDuration`, and `RepeatedMash` (with continuous decay) state machines that lock focus during active holds and cleanly cancel on input release, tether range break, or blocker tag activation.
3. **Transactional Ability Execution (`#084` — `AutoRTFM`):** Implements Software Transactional Memory undo-log semantics (`RtfmTransactionLog`, `transact_ability_mutation`) over `AbilitySystemComponent` attributes, tags, cooldowns, active effects, running ability state, and events—supporting nested sub-transactions, first-write hit-set deduplication, FIFO `on_commit` hooks, LIFO `on_abort` hooks, and bit-exact rollback upon `TransactionOutcome::Abort`.
4. **Anti-Wall-Clip Dual-FOV & Depth-Range First-Person Solver (`#077` — `FirstPersonSceneExtension` / `FirstPersonWorldSpaceProjection`):** Decouples world camera FOV (`75°..120°`) from distortion-free viewmodel FOV (`65°`) and maps viewmodel camera-space Z depth monotonically into `[near, near + fp_depth_range]` via finite, invertible projection matrices—keeping a `1.2 m` rifle barrel strictly in front of a `0.3 m` wall (`z_ndc_fp < z_ndc_wall`) with zero extra render pass while preserving exact world-space positions and normals for lighting and self-shadow rays. *(Note: in `docs/ports/03_300_gaps_and_moonshots_roadmap.md`, `#077` appears on line 32 for `FirstPersonSceneExtension` and is also reused in section A.5 line 299 for `MotoSynth`/`Phya`; this audit covers the `foreplay-fps` `#077` First-Person rendering milestone.)*

---

## 2. Stage A Deep Audit of UE 5.9 Source Subsystems

### 2.1 `GameplayTargetingSystem` (`#079`)

UE 5.9's `GameplayTargetingSystem` plugin structures target acquisition around data assets (`UTargetingPreset`) processed by `UTargetingSubsystem`:

- **Task Set & Data Stores (`TargetingPreset.h`, `TargetingSystemTypes.h`, `TargetingSubsystem.h/.cpp`):**
  - `UTargetingPreset` wraps `FTargetingTaskSet` (`TArray<TObjectPtr<UTargetingTask>>`), explicitly documenting the canonical ordering: **Selection -> Filtering -> Sorting** (`"selection tasks happen first before any filtering and sorting"`).
  - Requests operate through `FTargetingRequestHandle` bound to three core data stores: `FTargetingTaskSet`, `FTargetingSourceContext` (`SourceActor`, `InstigatorActor`, `SourceLocation`, `SourceSocketName`), and `FTargetingDefaultResultsSet` (`TArray<FTargetingDefaultResultData>` pairing `FHitResult` with `float Score`).
  - `UTargetingSubsystem` executes requests synchronously (`ExecuteTargetingRequest`) or time-sliced across frames (`StartAsyncTargetingRequest`, bounded by `ts.MaxAsyncTickTime = 0.01s`).
- **Selection Tasks (`TargetingSelectionTask_AOE.h/.cpp`, `TargetingSelectionTask_Trace.h`):**
  - `UTargetingSelectionTask_AOE` enumerates `ETargetingAOEShape::{Box, Cylinder, Sphere, Capsule, SourceComponent}` with `bIgnoreSourceActor`, `bIgnoreInstigatorActor`, and offset transforms.
  - `UTargetingSelectionTask_Trace` enumerates `ETargetingTraceType::{Line, Sphere, Capsule, Box}` along an aim/control vector (`ExplicitTraceDirection` or pawn control direction).
- **Filter Tasks (`TargetingFilterTask_BasicFilterTemplate.h/.cpp`, `TargetingFilterTask_ActorClass.h`):**
  - `UTargetingFilterTask_BasicFilterTemplate::Execute` iterates backwards over `FTargetingDefaultResultsSet::TargetResults`, invoking `ShouldFilterTarget(TargetingHandle, TargetData)` and removing rejected targets via `RemoveAtSwap`.
- **Sort Tasks (`TargetingSortTask_Base.h/.cpp`, `TargetingFilterTask_SortByDistance.h/.cpp`):**
  - `UTargetingSortTask_Base::Execute` calls `GetScoreForTarget` for every surviving target, finds `HighestScore`, normalizes each raw score via `SafeDivide(RawScores[i], HighestScore)` so multiple stacked sort tasks share equal `[0..1]` scale, flips sign via `bAscending ? 1.0f : -1.0f`, accumulates into `TargetResult.Score`, and sorts (`Sort` or `StableSort` when `bStableSort` is set).
  - `UTargetingFilterTask_SortByDistance` computes squared Euclidean distance (or closest collision point distance) from `GetSourceLocation`.

**Clean-Room Improvements for Foreplay:**
1. Adds `ConeSector` and `RingAnnulus` selection shapes natively alongside `SphereAoe` and `CapsuleBeam` (with candidate `bounding_radius` overlap).
2. Evaluates `MaxTargetCap(usize)` **after** sorting so top-ranked targets (closest, center-aimed, lowest HP, highest threat) survive truncation.
3. Combines static `NotOccludedMask` and caller-supplied `LineOfSightCallback` predicates cleanly in a deterministic, rollback-safe pipeline.

---

### 2.2 `InteractionInterface` (`#080`)

UE 5.9's `InteractionInterface` plugin decouples interactable objects from player abilities via interfaces and GAS tasks:

- **Target & Instigator Contracts (`InteractableTargetInterface.h`, `InteractableInstigator.h`, `InteractionTypes.h`):**
  - `IInteractionTarget` exposes two pure operations:
    1. `AppendTargetConfiguration(const FInteractionContext& Context, OUT FInteractionQueryResults& OutResults)` — populates `TArray<FInstancedStruct>` of `FInteractionTargetConfiguration` options (allowing multi-option targets such as a bench with two seats or a multi-door vehicle).
    2. `BeginInteraction(const FInteractionContext& Context)` — executes the confirmed interaction using `FInteractionContextData` (`Instigator` + `FGameplayTagContainer InteractionTags`).
  - `UInteractionTargetComponent` extends `UBoxComponent` and implements `IInteractionTarget` with `TargetConfigs` and `OnBeginInteractionCallback`.
  - `UInteractionInstigatorComponent` implements `IInteractableInstigator::OnAttemptToBeginInteractions`.
- **Proximity Scan Ability Task (`InteractionTask_WaitForTargets.h/.cpp`):**
  - `UAbilityTask_GrantNearbyInteractionData` periodically runs `OverlapMultiByChannel` inside `InteractionScanRange` (default `500.0` cm) at `InteractionScanRate` (`0.1s`), extracts `IInteractionTarget`s via `UInteractableInterfaceLibrary::AppendInteractableTargetsFromOverlapResults`, and fires `OnAvailableInteractionTargetsChanged` only when the candidate set changes.
  - `UGameplayAbility_Interact` runs server-authoritative / local-predicted scans (`LocalPredicted`, `ROLE_Authority`) and delegates candidate prioritization and triggering to `OnAvailableInteractionsUpdated` / `OnTriggerInteraction`.

**Clean-Room Improvements for Foreplay:**
UE 5.9 intentionally leaves multi-candidate focus scoring, tap-vs-hold-vs-mash input state machines, tether break detection, and tag interruption to game subclasses. Foreplay's `InteractionArbitrator` provides all of these out-of-the-box:
- Composite focus scoring across `(priority_tier, camera_aim_alignment, proximity)` with configurable weights and look-cone `min_aim_dot` + LoS gating.
- Explicit lock-on across `InstantTap`, `HoldDuration { seconds }`, and `RepeatedMash { required_presses, decay_per_sec }` emitting `[0.0, 1.0]` progress and structured `InteractionCancelReason`s (`ReleasedInput`, `TetherRangeBroken`, `BlockerTagActivated`, `MissingRequiredTag`, `TargetUnavailableOrOccluded`).

---

### 2.3 `AutoRTFM` (`#084`)

UE 5.9's `AutoRTFM` runtime enables speculative execution of gameplay/Verse scripts with compiler-instrumented software transactional memory:

- **Transaction Lifecycle (`AutoRTFM.h`, `CAPI.h`, `Transaction.h/.cpp`):**
  - `AutoRTFM::Transact(Functor)` enters a closed transactional nest (`EContextStatus::OnTrack`) and returns `ETransactionResult::{Committed, AbortedByRequest, AbortedByLanguage, AbortedByCascadingAbort}`.
  - `AutoRTFM::AbortTransaction()` / `CascadingAbortTransaction()` unwind execution and invoke `FTransaction::Abort()`.
  - `AutoRTFM::Open(...)` / `Close(...)` transition explicitly between non-transactional open code and instrumented closed code.
- **Undo Write-Log & HitSet (`WriteLog.h`, `Transaction.cpp`):**
  - Every closed memory write checks `FHitSet` (to avoid duplicating undo records for the same address within a transaction) and appends `(LogicalAddress, OriginalBytes, Size, Flags)` to `FWriteLog` (a block allocator packing `64`-bit `FRecord` descriptors alongside pre-write byte copies).
  - On `FTransaction::Abort()`:
    1. `CommitTasks.Reset()` drops all deferred commit handlers without executing them.
    2. `PreAbortTasks` execute backward (`LIFO`).
    3. `FTransaction::Undo()` iterates `WriteLog` in **reverse order** (`rbegin() -> rend()`), restoring pre-write bytes (`memcpy` or `CustomRollback`) to guarantee bit-exact rollback even across multiple overwrites of the same address.
    4. `AbortTasks` execute backward (`LIFO`).
  - On `FTransaction::Commit()`:
    - **Nested (`CommitNested`):** Merges `WriteLog`, `HitSet`, `CommitTasks`, `PreAbortTasks`, and `AbortTasks` into the parent `FTransaction` so a later outer abort cleanly undoes nested commits as well.
    - **Outermost (`CommitOuterNest`):** Clears abort handlers and executes `CommitTasks` in **forward order** (`FIFO`).

**Clean-Room Rust Mapping for Foreplay:**
Instead of requiring custom LLVM compiler passes (`-fautortfm`), Foreplay models `AutoRTFM` via a zero-`unsafe` transactional guard `RtfmTxContext<'a>` backed by `RtfmTransactionLog` over `AbilitySystemComponent`:
- First-write deduplication (`HitSet` equivalent) logs pre-mutation snapshots of attributes, loose tags, cooldowns, tag cooldowns, active effects, running ability, hitstop, buffered ability, and event length.
- Supports nested sub-transactions (`tx.nested(...)`), FIFO `on_commit`, LIFO `on_abort`, and reverse-order undo playback that restores `AbilitySystemComponent` bit-for-bit on `TransactionOutcome::Abort`.

---

### 2.4 `FirstPersonSceneExtension` & Dual-FOV Depth Projection (`#077`)

UE 5.9 introduces native single-pass first-person rendering across `FirstPersonSceneExtension`, `SceneView`, `CameraStackTypes`, `MaterialTemplate.ush`, and `FirstPersonSelfShadow`:

- **Primitive Partitioning (`FirstPersonSceneExtension.h/.cpp`):**
  - `FFirstPersonSceneExtension` maintains two dense scene arrays updated incrementally in `PreSceneUpdate` / `PostSceneUpdate`:
    1. `FirstPersonPrimitives` (`Proxy->IsFirstPerson()`): rendered with first-person FOV & depth compression (`FirstPersonBounds` computed as the union of world bounds and `WorldToFirstPerson`-transformed bounds to handle vertex-material lerps).
    2. `WorldSpaceRepresentationPrimitives` (`Proxy->IsFirstPersonWorldSpaceRepresentation()`): hidden from the primary view (`PrimitiveVisibilityMap == false`) so full-size world-space geometry casts accurate world shadows and Lumen HWRT reflections (`WorldSpaceRepresentationBounds`).
- **Dual-FOV & Scale Math (`SceneView.h`, `SceneView.cpp` L754-769, `CameraStackTypes.cpp` L476-516):**
  - `CalculateFirstPersonFOVCorrectionFactor()` computes:
    $$c_{\text{fov}} = \frac{\tan(\theta_{\text{world}} / 2)}{\tan(\theta_{\text{fp}} / 2)}$$
    Canceling the world projection's $1 / \tan(\theta_{\text{world}} / 2)$ factor so viewmodel geometry renders at $\theta_{\text{fp}}$ regardless of aspect ratio or ultrawide world FOV.
  - `FViewMatrices::Init` constructs `WorldToFirstPerson = TranslatedViewMatrix * Scale(c_fov * s, c_fov * s, s) * InvTranslatedViewMatrix` (in UE's Z-forward view space) and its exact inverse `FirstPersonToWorld`.
  - `UMaterialExpressionFirstPersonOutput` & `TransformToFirstPerson` (`MaterialTemplate.ush` L3911-3962) allow per-vertex interpolation `lerp(WorldPos, FirstPersonPos, FirstPersonInterpolationAlpha)` in `[0, 1]`.
- **World-Space Self-Shadowing (`FirstPersonSelfShadow.h/.cpp`, `FirstPersonSelfShadow.usf`):**
  - Preserves true world normals and un-morphed lighting/shadow directions by tracing HZB screen-space shadow rays from `TranslatedRayOrigin = TranslatedWorldPosition + NormalBias * WorldNormal`.

**Clean-Room Depth-Compression Upgrade for Foreplay (`first_person_scene.rs`):**
Uniform multiplicative scaling alone (`z' = s * z`) risks pushing near-camera hands/receivers behind the near clip plane (`s * d < near`) when `s` is made small enough for a `1.2 m` sniper barrel to clear a `0.3 m` wall. Foreplay retains `world_to_first_person` / `first_person_to_world` AND solves exact projective depth compression `[near, viewmodel_far] -> [near, near + fp_depth_range]` via an invertible `4x4` `first_person_projection` matrix:
- Let $Z_{\text{cap}} = z_{\text{ndc,world}}(n + \text{fp\_depth\_range})$ be the world NDC depth at the compressed ceiling `near + fp_depth_range` (e.g., `0.05 + 0.20 = 0.25 m < 0.30 m` wall).
- Map view depth $d \in [n, f_{\text{vm}}]$ via $A_{\text{fp}} = \frac{Z_{\text{cap}} f_{\text{vm}}}{f_{\text{vm}} - n}$, $B_{\text{fp}} = -A_{\text{fp}} n$ while keeping $w_{\text{clip}} = d$ and $x, y$ scaled by `1 / tan(fp_fov / 2)`:
  - `z_ndc_fp(near) == 0.0` (zero near-plane clipping!)
  - `z_ndc_fp(d)` is strictly monotonic in `[0.0, Z_cap]` for all $d \in [n, f_{\text{vm}}]$, guaranteeing `z_ndc_fp < z_ndc_wall` for a `1.2 m` barrel against a `0.3 m` wall in a single pass!
  - Screen-space `(x_ndc, y_ndc)` is bit-invariant across `75°..120°` world FOV changes!
  - Original `world_pos` and `world_normal` are preserved untouched for PBR lighting and shadow rays.

---

## 3. Stage C Clean-Room Architecture Summary

| UE 5.9 Source Subsystem | Foreplay Crate & Module | Core Rust Types & Functions |
|---|---|---|
| `UTargetingPreset`, `UTargetingSubsystem`, `TargetingSelectionTask_AOE`, `TargetingSortTask_Base` (`#079`) | `foreplay-abilities::targeting_interaction_autortfm` (`MPL-2.0`) | `TargetingShape`, `TargetingFilter`, `TargetingSortRule`, `TargetingPresetPipeline`, `TargetingOrigin`, `TargetingCandidate`, `TargetingPipelineResult` |
| `IInteractionTarget`, `UInteractionTargetComponent`, `UAbilityTask_GrantNearbyInteractionData` (`#080`) | `foreplay-abilities::targeting_interaction_autortfm` (`MPL-2.0`) | `InteractableCandidate`, `InteractableKind`, `InteractionMode`, `InteractionArbitrator`, `InteractionInstigatorState`, `InteractionEvent`, `InteractionCancelReason` |
| `AutoRTFM::Transact`, `FTransaction`, `FWriteLog` (`#084`) | `foreplay-abilities::targeting_interaction_autortfm` (`MPL-2.0`) | `RtfmTransactionLog`, `RtfmTxContext`, `RtfmWriteRecord`, `TransactionOutcome`, `TransactionReport`, `transact_ability_mutation` |
| `FFirstPersonSceneExtension`, `FViewMatrices::WorldToFirstPerson`, `TransformWorldToFirstPerson` (`#077`) | `foreplay-fps::first_person_scene` (`MPL-2.0`) | `FirstPersonRenderConfig`, `FirstPersonViewMatrices`, `FirstPersonVertexOutput`, `FirstPersonPrimitiveTag`, `FirstPersonSceneCollector`, `evaluate_first_person_view_projection`, `transform_viewmodel_vertex_anti_clip` |

---

## 4. Verification Contract

- **Owned Files:**
  - Audit report: [01_feature_audit.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/ue59-targeting-interaction-autortfm-fp/01_feature_audit.md)
  - Abilities module (`MPL-2.0`): [targeting_interaction_autortfm.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/targeting_interaction_autortfm.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-abilities/src/lib.rs)
  - FPS module (`MPL-2.0`): [first_person_scene.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-fps/src/first_person_scene.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-fps/src/lib.rs)
- **Verification Gates:**
  - `cargo test -p foreplay-abilities -p foreplay-fps` (`>= 10` new tests in `targeting_interaction_autortfm`, `>= 6` new tests in `first_person_scene`, all existing tests passing)
  - `cargo clippy -p foreplay-abilities -p foreplay-fps --all-targets -- -D warnings` (0 warnings, 0 `unsafe`, 0 `todo!()`)
