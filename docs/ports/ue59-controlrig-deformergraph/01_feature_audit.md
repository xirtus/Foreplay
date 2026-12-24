# UE 5.9 ControlRig PBIK, ControlRigSpline, ControlRigDynamics & DeformerGraph — Stage A/C Feature Audit & Clean-Room Architecture

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`, `crates/foreplay-core`)  
> **Track:** `18A` (`ControlRig PBIK, SplineIK & DeformerGraph Architect`)  
> **Roadmap Scope:** `Items #025–#036` from [03_300_gaps_and_moonshots_roadmap.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/03_300_gaps_and_moonshots_roadmap.md)  
> **Source UE 5.9 Plugins (audited read-only on disk; zero proprietary C++/HLSL copied):**
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/FullBodyIK/Source/PBIK/` (`Public/Core/PBIKSolver.h`, `PBIKBody.h`, `PBIKConstraint.h`, `Public/PBIK_Shared.h`, `Public/RigUnit_PBIK.h`, `Private/Core/{PBIKSolver,PBIKBody,PBIKConstraint}.cpp`)
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Animation/IKRig/Source/IKRig/Public/Rig/Solvers/IKRigFullBodyIK.h`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Animation/ControlRigSpline/Source/ControlRigSpline/` (`Public/ControlRigSplineTypes.h`, `Public/ControlRigSplineUnits.h`, `Private/{ControlRigSplineTypes,ControlRigSplineUnits}.cpp`)
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Animation/ControlRig/Source/ControlRig/` (`Public/Units/Highlevel/Hierarchy/RigUnit_FitChainToCurve.h`, `Public/Units/Simulation/RigUnit_SpringInterp.h`)
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/ControlRigDynamics/Source/ControlRigDynamics/` (`Public/RigParticleSimulation.h`, `Private/RigParticleSimulation.cpp`)
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Animation/DeformerGraph/` (`Source/OptimusCore/Public/{OptimusDeformer.h, OptimusKernelSource.h, IOptimusPersistentBufferProvider.h, IOptimusDeformerGeometryReadbackProvider.h}`, `Source/OptimusCore/Private/DataInterfaces/OptimusDataInterfaceMorphTarget.h`, `Shaders/Private/{DataInterfaceSkeleton.ush, DataInterfaceSkeletonCommon.ush, DataInterfaceMorphTarget.ush}`) and `/Users/Shared/Epic Games/UE_5.9/Engine/Shaders/Private/{MorphTargets.usf, GpuSkinCommon.ush}`
> **Stage C Implementation (`MPL-2.0`):** [controlrig_deformer.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/controlrig_deformer.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/lib.rs)

---

## 1. Executive Summary

Unreal Engine 5.9 pairs hierarchical ControlRig procedural posing with GPU-compute `DeformerGraph` (`Optimus`) mesh deformation across four core subsystems:

1. **Position-Based Full-Body IK (`PBIK` / `IKRigFullBodyIK`, Item `#025`):** Solves arbitrary multi-branch skeletons with multiple competing effectors (`LeftFoot`, `RightFoot`, `RightHand`, `Pelvis`) simultaneously via XPBD rigid-body pin and joint constraints, per-bone stiffness, preferred-angle anti-singularity hints, and root pre-pull.
2. **Spline-IK & Parametric Curve Fitting (`ControlRigSpline` / `FRigUnit_FitChainToSplineCurve`, Item `#026`):** Fits multi-bone spine, tail, tentacle, rope, and neck chains onto smooth spline curves with arc-length caching and rotational twist distribution.
3. **Secondary Bone Spring/Verlet Dynamics (`ControlRigDynamics` / `FRigUnit_SpringInterpV2`, Item `#027`):** Simulates ponytails, antennae, weapon holsters, and scabbards with world-space inertia, critical/under-damped frequency/damping parameterization, and cone angle limits.
4. **Compute Mesh Deformers (`DeformerGraph` / `OptimusCore` / `MorphTargets.usf`, Items `#029–#036`):** Replaces linear-blend skinning ("candy-wrapper" collapse) with Dual-Quaternion Skinning, evaluates sparse quantized morph delta targets, and applies 3D control lattice cages in compute kernels.

Foreplay's clean-room `MPL-2.0` implementation in `foreplay-core::controlrig_deformer` addresses concrete numerical flaws observed in UE 5.9's C++ implementation (unit-dependent centimeter inertia constants, unclamped `acos` NaN risk in joint limits, uniform Hermite cusp sensitivity, and fixed-up-vector spline frame flips) and pairs CPU reference kernels with a self-contained WGSL compute kernel (`DEFORMER_DQS_WGSL`) ready for `foreplay-render` and `foreplay-assets` tracks.

---

## 2. Stage A Audit — Pillar 1: UE 5.9 Full-Body PBIK (`#025`)

### 2.1 Audited UE 5.9 C++ Classes & Pipeline
- **`FPBIKSolver` (`PBIK/Public/Core/PBIKSolver.h`, `PBIKSolver.cpp`):**
  - Converts each active skeletal bone with solved children into a `PBIK::FRigidBody` (`PBIKBody.h`) positioned at the centroid of the bone and its solved children, sorted in leaf-to-root order (`Bodies.Sort(); Algo::Reverse(Bodies)`).
  - Creates `PBIK::FPinConstraint` entries for every effector (`PositionAlpha`, `RotationAlpha`, `StrengthAlpha`, `ChainDepth`, `PullChainAlpha`, `PinRotation`) and `PBIK::FJointConstraint` entries linking parent-child bodies (`PBIKConstraint.h`).
  - `Solve(const FPBIKSolverSettings&)` executes:
    1. `ApplyRootPrePull` (`EPBIKRootBehavior::PrePull`, `PinToInput`, `Free`) using shape-matching polar decomposition (`GetRotationFromDeformedPoints`) over effector centroids.
    2. `ApplyPreferredAngles` using `PBIK::CircularEaseOut` proportional to limb compression (`DistToSubRootCurrent < DistToChainRootInInputPose`) to bias knees/elbows away from straight-line singularities.
    3. `ApplyPullChainAlpha` pre-rotating and stretching sub-chains toward effectors.
    4. `SolveConstraints`: optional `SubIterations` with non-sub-chain bodies locked, followed by `Iterations` (default `20`, `OverRelaxation = 1.3`, `MaxAngle = 30 deg`) interleaving `Constraint->Solve`, `FinalPass` on the last iteration, and root-to-leaf `RemoveStretch` when `!bAllowStretch`.
- **`FPBIKBoneSetting` & `FIKRigFBIKBoneSettings` (`PBIK_Shared.h`, `IKRigFullBodyIK.h`):** Per-bone `RotationStiffness`, `PositionStiffness`, per-axis `EPBIKLimitType` (`Free`, `Limited`, `Locked`), and `PreferredAngles`.
- **`FRigUnit_PBIK` (`RigUnit_PBIK.h`) & `FIKRigFullBodyIKSolver` (`IKRigFullBodyIK.h`):** ControlRig and IKRig wrappers exposing `FRootPrePullSettings`, `FPBIKEffector`, and `FPBIKBoneSetting`.

### 2.2 Observed UE 5.9 Flaws & Foreplay Clean-Room Upgrades
1. **Hardcoded Centimeter Scale (`PBIKBody.cpp:78`, `PBIKSolver.h:20`):** UE 5.9 computes `InvMass = 1.0f / FMath::Max(0.5f, Mass * MassMultiplier * 100.0f)` assuming centimeters. In meter-scale engines like Foreplay (`1.0 = 1m`), dividing rotational torque `Offset x Push` (`m^2`) by `100.0 * Mass` under-scales angular impulses by ~100× and stalls convergence.
   - **Foreplay Fix:** Scale-invariant geometric moment of inertia (`I_geom ∝ L^2`), yielding dimensionless angular updates `[m * m / m^2 = rad]` independent of character scale (0.1 m to 100 m), while preserving stiffness-weighted mass splitting `(1 - rotation_stiffness) * inv_mass`.
2. **Euler Projection & Unclamped `acos` (`PBIKConstraint.cpp:279-298`):** `FJointConstraint::DecomposeRotationAngles` projects axes onto planes and calls `FMath::Acos(FromDotTo)` without clamping `FromDotTo` to `[-1, 1]`, risking `NaN` on floating-point overshoot, and treats hinges via a `2.0 deg` implicit lock threshold.
   - **Foreplay Fix:** Exact quaternion **Swing-Twist decomposition** around hinge or cone axes with `atan2` (zero `acos` domain errors, zero Euler gimbal lock), explicit `PbikJointLimit::{Free, Locked, Hinge { axis, min_rad, max_rad }, Cone { swing_limit_rad, twist_limit_rad }}`, and deterministic root-to-leaf forward-kinematic bone-length lock (`error < 1e-4`).

---

## 3. Stage A Audit — Pillar 2: UE 5.9 `ControlRigSpline` & Spline-IK (`#026`)

### 3.1 Audited UE 5.9 C++ Classes & Pipeline
- **`FControlRigSpline`, `ControlRigBaseSpline`, `ControlRigBSpline`, `ControlRigHermite` (`ControlRigSplineTypes.h/.cpp`):**
  - Supports uniform cubic B-spline (`ControlRigBSpline`, De Boor evaluation) and uniform cubic Hermite / Catmull-Rom (`ControlRigHermite`, `Tension = 0.5f`), caching `SamplesArray` and `AccumulatedLenth` (`SamplesPerSegment = 16`) with optional `Compression`/`Stretch` clamping.
- **`FRigUnit_FitChainToSplineCurve` & `FRigUnit_FitChainToSplineCurveItemArray` (`ControlRigSplineUnits.h/.cpp`, `RigUnit_FitChainToCurve.h/.cpp`):**
  - Samples the curve into `Samples` (clamped `4..64`), appends a tangent extension ray (`EndTangent * ChainLength`), and walks segments solving sphere-segment intersections to place each bone at exact `ItemSegments[Index]` chord length (`EControlRigCurveAlignment::{Front, Stretched}`), followed by primary/secondary axis aiming and eased `Rotations` distribution.

### 3.2 Observed UE 5.9 Flaws & Foreplay Clean-Room Upgrades
1. **Frenet/Fixed-Up Singularity (`ControlRigSplineTypes.cpp:485-492`, `ControlRigSplineUnits.cpp:177`):** `FControlRigSpline::SetControlTransforms` builds sample orientations using `UpVector = FVector::UnitY(); Binormal = Tangent.Cross(UpVector);`, causing sudden `180°` frame flips or zero-vector normalization collapse whenever a spline passes vertically (`Tangent || Y`).
   - **Foreplay Fix (`CatmullRomControlSpline`):** Precomputes **Double-Reflection Rotation Minimizing Frames (Parallel Transport / Wang et al. 2008)** across the arc-length LUT—completely free of vertical/inflection gimbal flips.
2. **Uniform vs. Centripetal Parameterization (`ControlRigSplineTypes.cpp:262`):** Uniform Catmull-Rom develops cusps and self-intersections when control point spacing varies sharply.
   - **Foreplay Fix:** **Centripetal Catmull-Rom ($\alpha = 0.5$)** via Barry-Goldman evaluation + exact analytical derivative tangents, paired with binary-searched monotonic `arc_lengths` (`sample_at_distance(s)`), sphere-curve chord intersection (`SplineIkChainSolver`) preserving exact bone lengths (or configurable squash/stretch factor), and smooth `start_roll_rad -> end_roll_rad` twist interpolation.

---

## 4. Stage A Audit — Pillar 3: UE 5.9 `ControlRigDynamics` Secondary Chains (`#027`)

### 4.1 Audited UE 5.9 C++ Classes & Pipeline
- **`RigParticleSimulation::FSimulationState`, `FParticle`, `FParticleTarget`, `FConeLimit`, `FSolverSettings` (`ControlRigDynamics/Public/RigParticleSimulation.h`, `RigParticleSimulation.cpp`):**
  - SoA particle arrays (`ParticleInfos`, `Particles`, `ParticleTargets`, `SkeletalConstraints`, `ConeLimits`, `FSimulationSpaceMotion`) integrated via time-corrected Verlet with XPBD compliance/damping (`A = alpha / dt^2`, `G = alpha * beta / dt`), directional vs. sim-space target blending (`TargetMode`), acceleration-mode frequency parameterization (`W = Strength * 2*PI`), and 3-particle XPBD cone angle gradients (`SolveConeLimit`).
- **`FRigUnit_SpringInterpV2` / `FRigUnit_SpringInterpVectorV2` (`ControlRig/Public/Units/Simulation/RigUnit_SpringInterp.h`):**
  - Exposes frequency (`Strength`), `CriticalDamping` ratio (`< 1` under-damped, `= 1` critically damped, `> 1` over-damped), `TargetVelocityAmount`, and external `Force`.

### 4.2 Foreplay Clean-Room Upgrade (`ControlRigSpringChain`)
- Combines world-space inertia (so trailing ponytails, antennae, holsters, and scabbards lag realistically behind character acceleration) with **closed-form analytical damped harmonic oscillator stepping** (unconditionally stable across arbitrary `dt` and high frequencies without Verlet timestep explosion), exact bone segment length projection, and per-joint **angular cone clamping** around the parent rest direction.

---

## 5. Stage A Audit — Pillar 4: UE 5.9 `DeformerGraph` (`OptimusCore`) & Skinning/Morphs (`#029–#036`)

### 5.1 Audited UE 5.9 C++ Classes & Shaders
- **`UOptimusDeformer` & `UOptimusKernelSource` (`OptimusDeformer.h`, `OptimusKernelSource.h`):** Node-graph compute deformer compiling `UOptimusComputeGraph` passes over skeletal mesh buffers (`DataInterfaceSkeleton.ush`, `DataInterfaceSkeletonCommon.ush`).
- **`IOptimusPersistentBufferProvider` & `IOptimusDeformerGeometryReadbackProvider` (`IOptimusPersistentBufferProvider.h`, `IOptimusDeformerGeometryReadbackProvider.h`):** Persistent GPU intermediate buffers across passes and deformed vertex readback hooks for collision/BLAS refitting.
- **`UOptimusMorphTargetDataInterface` & `MorphTargets.usf` (`OptimusDataInterfaceMorphTarget.h`, `DataInterfaceMorphTarget.ush`, `Engine/Shaders/Private/MorphTargets.usf`):** Compresses sparse non-zero morph deltas into bit-packed quantized integer batches (`GPUMorphUpdateCS` via `InterlockedAdd` + `GPUMorphNormalizeCS` multiplying by `PositionScale`).
- **`DG_Function_DualQuatSkin` & `DG_Function_LatticeDeform` (`DeformerGraph/Content/DeformerFunctions/`):** Authoring assets in UE 5.9 providing Dual-Quaternion skinning and 3D lattice deformation subgraphs inside `Optimus`.

### 5.2 Foreplay Clean-Room & WGSL Upgrades (`DualQuatSkin`, `PackedMorphDeltaTarget`, `FfdLatticeCage3D`, `DEFORMER_DQS_WGSL`)
1. **Dual-Quaternion Skinning (`DualQuatSkin`, `evaluate_dqs_vertex_batch`, `#030`):**
   - Represents rigid bone transforms as $\hat{q} = q_r + \epsilon q_d$ (`q_d = 0.5 * t * q_r`).
   - Enforces **antipodal hemisphere alignment** (`dot(q_ref_r, q_i_r) < 0 => negate(q_i)`) prior to Dual Quaternion Linear Blending (DLB), then normalizes both $q_r$ and $q_d$ (`||q_r|| = 1`, `dot(q_r, q_d) = 0`), eliminating Linear Blend Skinning's 180° "candy-wrapper" radial collapse (`radius == 1.0 * R` vs. LBS `0.0`).
   - Emits **`DEFORMER_DQS_WGSL`**, a self-contained WGSL compute kernel (`@workgroup_size(64)`) performing antipodal DQS + optional morph accumulation directly on `wgpu` storage buffers in `foreplay-render`.
2. **Sparse Quantized Morph Deltas (`PackedMorphDeltaTarget`, `#031`, `#034`, `#036`):**
   - Stores only affected `(vertex_index, [i16; 3] pos_delta, [i16; 3] normal_delta)` records with per-target scale factors (`12–16` bytes/affected vertex instead of dense `24` bytes × all mesh vertices).
3. **3D FFD Lattice Cage (`FfdLatticeCage3D`, `#029`, `#032`):**
   - Supports both piecewise **trilinear** grid cages and smooth global **Bernstein Bézier** volumes over arbitrary `[nx, ny, nz]` dimensions, preserving exact identity (`P(x) == x`) when unperturbed and transforming normals via finite-difference Jacobian inverse-transpose.

---

## 6. Clean-Room Module & Cross-Crate Mapping Summary (`Items #025–#036`)

| Roadmap ID | UE 5.9 Subsystem | Audited UE 5.9 Sources | Foreplay `foreplay-core::controlrig_deformer` (`MPL-2.0`) | Cross-Crate Consumers |
|---|---|---|---|---|
| `#025` | `ControlRig` Full-Body `PBIK` | `PBIKSolver.h/.cpp`, `PBIKBody.h/.cpp`, `PBIKConstraint.h/.cpp`, `PBIK_Shared.h`, `RigUnit_PBIK.h`, `IKRigFullBodyIK.h` | `FullBodyPbikSolver`, `PbikJointSetting`, `PbikEffector`, `PbikJointLimit`, `PbikRootBehavior`, `PbikSolverSettings` | `foreplay-core::anim_tree::Skeleton3D`, `foreplay-editor` |
| `#026` | `ControlRigSpline` Spline-IK | `ControlRigSplineTypes.h/.cpp`, `ControlRigSplineUnits.h/.cpp`, `RigUnit_FitChainToCurve.h/.cpp` | `CatmullRomControlSpline`, `SplineIkChainSolver`, `SplineIkFrame`, `SplineFitAlignment` | `foreplay-core`, `foreplay-editor` |
| `#027` | `ControlRigDynamics` Secondary Chains | `RigParticleSimulation.h/.cpp`, `RigUnit_SpringInterp.h` | `ControlRigSpringChain`, `SpringBoneConfig`, `SpringBoneState` | `foreplay-core`, `foreplay-physics` |
| `#028` | `ControlRigModules` Modular Graph | `ControlRigModules/` | Composable inputs compatible with `Skeleton3D` & `FullBodyPbikSolver` | `foreplay-editor`, `foreplay-assets` |
| `#029`, `#032` | `DeformerGraph` (`OptimusCore`) Compute + Readback | `OptimusDeformer.h`, `OptimusKernelSource.h`, `IOptimusPersistentBufferProvider.h`, `IOptimusDeformerGeometryReadbackProvider.h`, `DataInterfaceSkeleton*.ush` | `DEFORMER_DQS_WGSL`, `SkinVertexInput`, `DeformedVertexOutput`, `FfdLatticeCage3D` | `foreplay-render` WGSL pipelines, `foreplay-physics` BLAS refit |
| `#030` | Dual-Quaternion Volume-Preserving Skinning | `DeformerGraph/Content/DeformerFunctions/DG_Function_DualQuatSkin*`, `GpuSkinCommon.ush` | `DualQuatSkin`, `evaluate_dqs_vertex_batch`, `evaluate_lbs_vertex_batch`, `DEFORMER_DQS_WGSL` | `foreplay-render` |
| `#031`, `#033`–`#036` | Sparse Quantized Morph Deltas & FACS/ML Bridges | `MorphTargets.usf`, `OptimusDataInterfaceMorphTarget.h`, `DataInterfaceMorphTarget.ush` | `PackedMorphDeltaTarget`, `PackedMorphVertexDelta` (pairs with `metahuman_contextual::{RigLogicDnaRig, NeuralMorphDeformer}`) | `foreplay-assets`, `foreplay-render` |
