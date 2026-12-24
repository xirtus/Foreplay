# UE 5.9 RigLogic MetaHuman, NeuralMorphModel, ContextualAnimation & Locomotor — Stage A Feature Audit & Stage C Clean-Room Architecture Report

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`, `crates/foreplay-core`)  
> **Source UE 5.9 Plugins (audited read-only on disk; zero `.uasset`/`.cpp`/`.h` proprietary code copied):**  
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Animation/RigLogic/Source/RigLogicLib/Public/` & `RigLogicModule/Public/`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/MetaHuman/` (`MetaHumanRuntime`, `MetaHumanCharacterUAF`)
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Animation/MLDeformer/NeuralMorphModel/Source/NeuralMorphModel/`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/Animation/ContextualAnimation/Source/ContextualAnimation/`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/Animation/Locomotor/Source/Locomotor/`
> **Local Reference Systems (audited read-only):**
> - `/Users/xmacbookm5/Projects/j3games/xirtus-humankit/runtime/body/` (`head.ts`, `eyes.ts`) & `runtime/anim/ik.ts`
> - `/Users/xmacbookm5/Projects/j3games/rosebud/src/anim/` (`scene-director.js`, `couple-clips.js`)
> **Stage C Runtime Implementation (`MPL-2.0`):** [metahuman_contextual.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/metahuman_contextual.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/lib.rs)

---

## 1. Executive Summary

Unreal Engine 5.9 ships four specialized character deformation, facial rigging, multi-actor interaction, and procedural N-legged locomotion systems that go well beyond traditional single-skeleton bone blending:

1. **`RigLogic` + MetaHuman (`RigLogicLib` + `RigLogicModule` + `MetaHumanCharacterUAF`):** Evaluates DNA-driven facial rigs from GUI/raw FACS controls through Pose-Space Deformation (`PSDNet`) multiplicative corrective products into joint transforms, blendshape weights, and conditional animated wrinkle-map curves.
2. **`NeuralMorphModel` (`MLDeformer/NeuralMorphModel`):** Approximates expensive offline Chaos FEM / cloth simulations at runtime using tiny per-bone or global MLPs (`joint_angles -> hidden_latent -> morph_target_weights`) with input mean/std standardization.
3. **`ContextualAnimation` (`Experimental/Animation/ContextualAnimation`):** Coordinates multi-actor synchronized scenes (`Initiator`, `Target`, `Prop`) with spatial/tag selection criteria, motion-warped approach alignment onto sync points, and cross-actor IK hand/prop contact targets.
4. **`Locomotor` (`Experimental/Animation/Locomotor`):** Generates procedural stepping gaits for arbitrary biped, quadruped, hexapod, and octopod skeletons (`FLocomotor`) with spring-damped pelvis lead, parabolic foot swing arcs, and ground-normal body orientation.

While UE 5.9's C++ implementations prove the runtime math, they carry heavy Unreal Engine `UObject`/reflection scaffolding, polymorphic arena wrappers, game-thread component dependencies (`UMotionWarpingComponent`, `UWorld` line traces, `UE::NNE`), and several subtle runtime bugs (notably `Locomotor`'s ability to lift all legs simultaneously at high air-extension ratios, and `ContextualAnimation`'s 4-vertex `TriggerArea` assertion). Foreplay's clean-room Rust port consolidates all four pillars into cache-friendly, zero-`unsafe`, `MPL-2.0` SoA structures in `foreplay-core::metahuman_contextual`.

---

## 2. Stage A Audit — Pillar 1: UE 5.9 `RigLogic` & MetaHuman Facial Architecture

### 2.1 Upstream UE 5.9 C++ Classes & Pipeline
- **`Mirrors rl4::RigLogic` (`RigLogicLib/Public/riglogic/riglogic/RigLogic.h`, `Private/riglogic/riglogic/RigLogicImpl.cpp`):**
  - Stateless evaluator compiled from `dna::Reader` (`DefinitionReader.h`, `BehaviorReader.h`, `RBFBehaviorReader.h`, `MachineLearnedBehaviorReader.h`, `TwistSwingBehaviorReader.h`).
  - `RigLogicImpl::calculate(RigInstance*)` executes six deterministic stages in fixed order:
    1. `calculateMLControls` (neural facial region controls)
    2. `calculateRBFControls` (radial basis function pose solvers)
    3. `calculatePSDControls` (`PSDNetImpl.cpp`: sparse multiplicative products of clamped `[0, 1]` raw controls)
    4. `calculateJoints` (`BPCM` sparse joint matrix groups + `TwistSwing` quaternion propagation)
    5. `calculateBlendShapes` (LOD-filtered sparse blendshape linear table)
    6. `calculateAnimatedMaps` (`ConditionalTable.cpp`: piecewise linear `[from, to] -> clamp(slope * in + cut, 0, 1)` wrinkle-map masks)
- **`Mirrors rl4::RigInstance` (`RigLogicLib/Public/riglogic/riglogic/RigInstance.h`):** Holds per-character mutable input controls (GUI/raw) and output buffers (`JointOutputs`, `BlendShapeOutputs`, `AnimatedMapOutputs`, current `LOD`).
- **`Mirrors rl4::Configuration` & `rl4::Stats` (`Configuration.h`, `Stats.h`):** Selects scalar/SIMD backend, float/half-float precision, pruning thresholds, and reports LOD calculation counts.
- **`Mirrors FAnimNode_RigLogic` & `FRigUnit_RigLogic` (`RigLogicModule/Public/AnimNode_RigLogic.h`, `RigUnit_RigLogic.h`) + `MetaHumanCharacterUAF` (`MetaHumanCharacterUAF.uplugin`):** Connects `FSharedRigRuntimeContext` (`SharedRigRuntimeContext.h`) and DNA curve mappings into AnimGraph / UE 5.9 UAF graphs (`MetaHuman_Face_AnimGraph.uasset`, `RigLogicUAF`).

### 2.2 Observed UE 5.9 Limitations & Foreplay SoA Upgrades
- **UE 5.9 Overhead:** `RigLogicImpl` allocates 7 separate polymorphic `UniqueInstance` subsystems through `pma::MemoryResource*` arenas (`RigLogicImpl.cpp:46-55`) and writes PSD products back into the mutable raw input array (`PSDNetImpl.cpp:84`), making inspection and clean separation of raw FACS vs. corrective PSD weights awkward.
- **Foreplay Clean-Room Upgrade (`RigLogicDnaRig`, `FacsControl`, `PsdCorrectiveRule`, `PhonemeVisemeCoarticulator`):**
  - Canonical 52-channel ARKit/MetaHuman `FacsControl` enum (`[f32; 52]`) with named lookup and `FacsChannel` sparse descriptors.
  - **Zero-Allocation CSR Evaluation:** `RigLogicDnaRig` flattens `PsdCorrectiveRule` inputs (`psd_rule_offsets`, `psd_rule_inputs`, `psd_rule_weights`, `psd_rule_clamps`) and blendshape/joint/wrinkle drive entries into contiguous CSR arrays; `evaluate_into(&[f32; 52], &mut FacialPoseOutput)` performs zero heap allocations per frame.
  - **Non-Double-Deforming PSD Compensation:** Evaluates corrective products `prod_i clamp(f_i, 0, 1) * weight` into `psd_weights`, driving corrective blendshapes and anti-double-deform compensation terms cleanly.
  - **Built-In Speech & Eye Micro-Life (`PhonemeVisemeCoarticulator`):** Adds a 15-viseme coarticulation solver (`Sil`, `PP`, `FF`, `TH`, `DD`, `KK`, `CH`, `SS`, `NN`, `RR`, `AA`, `EE`, `IH`, `OH`, `OU`) with raised-cosine Dominance/Bell overlapping envelopes, 4 emotional valence layers (`Neutral`, `Happy`, `Angry`, `Exhausted`), and deterministic blink + micro-saccade cadence (informed by `xirtus-humankit/runtime/body/eyes.ts` micro-movement separation and cornea focus principles).

---

## 3. Stage A Audit — Pillar 2: UE 5.9 `NeuralMorphModel`

### 3.1 Upstream UE 5.9 C++ Classes & Pipeline
- **`Mirrors UNeuralMorphModel` (`NeuralMorphModel/Public/NeuralMorphModel.h`):** Generates compressed external morph targets driven by local per-bone/group networks (`ENeuralMorphMode::Local`) or a single global network (`ENeuralMorphMode::Global`, `NeuralMorphTypes.h`).
- **`Mirrors UNeuralMorphNetwork` & `UNeuralMorphNetworkInstance` (`NeuralMorphModel/Public/NeuralMorphNetwork.h`, `Private/NeuralMorphNetwork.cpp`):**
  - Stores per-input standardization arrays (`InputMeans`, `InputStd`) to normalize incoming joint angles/curves before inference.
  - Note: UE 5.9 deprecated its native `UNeuralMorphMLPLayer` / `UNeuralMorphMLP` binary reader (`NeuralMorphNetwork.h:22-77`) in favor of `UNNEModelData` + `UE::NNE::IModelCPU` (`MainModel` / `GroupModel`), coupling lightweight MLP inference to UE's NNE plugin lifecycle and UObject serialization.

### 3.2 Foreplay Clean-Room Upgrade (`NeuralMorphDeformer`)
- **Pure Flat `f32` SoA MLP:** `NeuralMorphDeformer` implements a self-contained, deterministic 2-layer MLP (`joint_angles -> hidden_latent -> morph_target_weights`) with input standardization `(x - mean) / std` (zero-std safe), selectable `ReLU` or `SiLU` activation, contiguous row-major `Vec<f32>` weights/biases, zero-allocation `infer_into()`, `byte_footprint()` memory auditing, and `pack_wgsl_uniform_floats()` for direct WGSL compute shader staging.

---

## 4. Stage A Audit — Pillar 3: UE 5.9 `ContextualAnimation`

### 4.1 Upstream UE 5.9 C++ Classes & Pipeline
- **`Mirrors UContextualAnimSceneAsset` & `UContextualAnimRolesAsset` (`ContextualAnimation/Public/ContextualAnimSceneAsset.h`, `Private/ContextualAnimSceneAsset.cpp`):** Defines `Roles`, `PrimaryRole`, `FContextualAnimSceneSection`s, `FContextualAnimSet`s, `WarpPointDefinitions`, `FContextualAnimAttachmentParams`, and `FContextualAnimIKTargetParams`.
- **`Mirrors FContextualAnimTrack`, `FContextualAnimSceneBinding`, `FContextualAnimSceneBindings`, `FContextualAnimIKTarget` (`ContextualAnimTypes.h`):** Tracks per-role animations, precomputed 15 Hz `AlignmentData`, `IKTargetData`, and `EContextualAnimIKTargetProvider` (`Autogenerated` vs. `Bone`).
- **`Mirrors UContextualAnimSelectionCriterion_*` (`ContextualAnimSelectionCriterion.h`, `Private/ContextualAnimSelectionCriterion.cpp`):** Provides `Distance` (`2D` / `3D`), `Cone` (`ToPrimary` / `FromPrimary` with `HalfAngle` and `Offset`), and `TriggerArea` polygon checks.
- **`Mirrors UContextualAnimSceneActorComponent` & `FContextualAnimWarpTarget` (`ContextualAnimSceneActorComponent.h`) + `UContextualAnimUtilities` (`ContextualAnimUtilities.h`):** Replicates bindings via `uint8 RepCounter` (`FContextualAnimRepBindingsData`), drives `UMotionWarpingComponent`, and evaluates `FindIdealStartTime`.

### 4.2 Observed UE 5.9 Gaps & Foreplay Upgrades
- **UE 5.9 Gaps:**
  1. `UContextualAnimSelectionCriterion_TriggerArea::DoesQuerierPassCondition` (`ContextualAnimSelectionCriterion.cpp:51`) hardcodes `check(PolygonPoints.Num() == 4)` and performs slow `acos` winding sums on every query.
  2. Offline alignment precomputation (`ContextualAnimSceneAsset.cpp:97-155`) depends on `FMemMark(FMemStack::Get())`, `USkeletalMeshComponent` socket lookup, and `AnimMontage` replication wrappers.
  3. Cross-referenced read-only with `rosebud/src/anim/couple-clips.js` (`coupleKey`, `furnitureShift`) and `scene-director.js` for paired role coordination and prop anchor preservation.
- **Foreplay Clean-Room Upgrade (`ContextualAnimScene`, `ContextualWarpTrack`, `IkContactTarget`):**
  - Pure value-type `ContextualRole::{Initiator, Target, Prop}` bindings + deterministic selection criteria (distance 2D/3D, directional cone, and required initiator/target gameplay tags).
  - **`ContextualWarpTrack`:** Evaluates a C1 cubic Hermite position trajectory combined with hemisphere-aligned shortest-arc `Quat::slerp` (using quintic smoothstep easing) onto the live `SyncPoint` relative to either a stationary or moving `Target` over `[warp_start_time, sync_time]`.
  - **`IkContactTarget`:** Computes smooth windowed world-space hand/prop attachment targets (`alpha` in `[0, 1]`) directly from target actor/prop live transforms.

---

## 5. Stage A Audit — Pillar 4: UE 5.9 `Locomotor`

### 5.1 Upstream UE 5.9 C++ Classes & Pipeline
- **`Mirrors FLocomotor`, `FLocomotorFootSet`, `FLocomotorFoot`, `FLocomotorPelvis`, `FLocomotorHead` (`Locomotor/Public/LocomotorCore.h`, `Private/LocomotorCore.cpp`):**
  - Multi-footset procedural stepper supporting arbitrary foot counts (`AddFootSet`, `AddFootToSet`).
  - Uses Daniel Holden's exponential `FVectorDamper` (`FastNegExp`), `FVectorSpring`, and `FQuatSpring` for pelvis lead, bobbing, and foot rotation smoothing.
  - Accumulates sub-step time (`MaxTimeStep = 1/120 s`), advances `CurrentGlobalPhase`, scales stride height with speed, pushes overlapping foot targets apart in the floor plane (`PushCirclesApartInFloorPlane`), and decomposes ground normals into pitch/roll (`CalcPitchRollFromNormal`).
- **`Mirrors FRigUnit_Locomotor` & `ELocomotorMovementStyle` (`Locomotor/Public/RigUnit_Locomotor.h`):** Exposes `Walk`, `Trot`, `Gallop` styles and `FMovementSettings`, `FStepSettings`, `FPelvisSettings` inside Control Rig.

### 5.2 Observed UE 5.9 Bugs & Foreplay Upgrades
- **Critical UE 5.9 Bug — Unchecked Simultaneous Foot Lift:** `FLocomotor::UpdateFeetTargets()` (`LocomotorCore.cpp:360-406`) determines `bInSwingPhase = CurrentPhase < FootPhaseWhenSwingEnds` strictly from the unwrapped phase clock, and clamps `PercentStrideInAirAtMaxSpeed` up to **`0.95` (`95%` in air!)** (`LocomotorCore.cpp:400`). There is **no contralateral/neighbor planted-support lock (`can_lift_foot`)** and **no support-polygon CoM stability check**—meaning at high speed or rapid phase catch-up, all 4 or 8 legs can lift off the ground at once!
- **Naive Body Centroid (`LocomotorCore.cpp:71-86`):** `FLocomotorPelvis::CalculateBodyTransform` averages all feet uniformly (including airborne swinging feet) rather than weighting the planted support polygon.
- **Foreplay Clean-Room Upgrade (`MultiLegLocomotor`, `RigPreset`, `GaitSchedule`):**
  - First-class `RigPreset` generators (`Biped`, `QuadrupedHorse`, `HexapodInsect`, `OctopodSpider`, `QuadMech`) plus custom N-leg configurations in Y-up Foreplay coordinates.
  - Explicit `GaitSchedule` (`WalkRipple`, `TrotDiagonal`, `GallopBound`, `ArachnidAlternatingTetrapod`) with **mandatory `can_lift_foot` invariant**: a leg may unplant only when its `stride_error` exceeds `stride_threshold`, its phase gate opens, AND its contralateral partner (plus active opposing support-group legs in `WalkRipple` / `ArachnidAlternatingTetrapod`) is firmly planted—guaranteeing zero simultaneous contralateral lift!
  - Computes **planted support-polygon centroid & CoM stability margin**, **velocity-lead target prediction**, **ground-normal body pitch/roll adaptation**, and **parabolic/cycloid swing arcs**.

---

## 6. Clean-Room Module Mapping Summary

| UE 5.9 Subsystem | Audited Upstream Headers | Foreplay `foreplay-core::metahuman_contextual` (`MPL-2.0`) |
|---|---|---|
| `RigLogic` DNA & PSD | `RigLogic.h`, `RigInstance.h`, `BehaviorReader.h`, `PSDNetImpl.cpp`, `ConditionalTable.cpp` | `FacsControl` (52), `FacsChannel`, `PsdCorrectiveRule`, `WrinkleRegion`, `FacialJointDelta`, `FacialPoseOutput`, `RigLogicDnaRig`, `PhonemeVisemeCoarticulator` |
| `NeuralMorphModel` | `NeuralMorphModel.h`, `NeuralMorphNetwork.h`, `NeuralMorphTypes.h` | `ActivationKind`, `NeuralMorphDeformer` (`infer`, `infer_into`, `byte_footprint`, `pack_wgsl_uniform_floats`) |
| `ContextualAnimation` | `ContextualAnimSceneAsset.h`, `ContextualAnimTypes.h`, `ContextualAnimSelectionCriterion.h`, `ContextualAnimSceneActorComponent.h` | `ContextualRole`, `ContextualSelectionCriterion`, `ContextualWarpTrack`, `IkContactTarget`, `ContextualAnimScene` |
| `Locomotor` | `LocomotorCore.h`, `RigUnit_Locomotor.h` | `RigPreset`, `GaitSchedule`, `GroundContactQuery`, `LegConfig`, `LegState`, `MultiLegLocomotor` |
