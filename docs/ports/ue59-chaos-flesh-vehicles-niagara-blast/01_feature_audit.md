# UE 5.9 `ChaosFlesh`, `ChaosVehicles`/`ModularVehicle`, `NiagaraFluids`, `Voronoi`/`PlanarCut` & UE 4.27 `BlastPlugin` — Stage A Audit & Stage C Architecture Report

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Scope:** Roadmap Items `#043–#056` and `#061–#064`  
> **Source Artifacts Audited Read-Only on Disk (zero proprietary `.cpp`/`.h`/`.ush` code copied):**
> - **UE 5.9 `ChaosFlesh` & Deformable XPBD (`#046–#048`):**
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/ChaosFlesh/Source/ChaosFlesh/Public/ChaosFlesh/FleshCollection.h`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Experimental/Chaos/Public/Chaos/{XPBDCorotatedConstraints.h, BlendedXPBDCorotatedConstraints.h, NeohookeanModel.h, XPBDVolumeConstraints.h, Deformable/GaussSeidelNeohookeanConstraints.h}`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Experimental/Chaos/Private/Chaos/{XPBDCorotatedConstraints.cpp, NeohookeanModel.cpp, Deformable/GaussSeidelNeohookeanConstraints.cpp}`
> - **UE 5.9 `ChaosVehiclesPlugin` & `ChaosModularVehicle` (`#043–#045`):**
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/ChaosVehiclesPlugin/Source/ChaosVehicles/Public/{ChaosVehicleMovementComponent.h, ChaosWheeledVehicleMovementComponent.h, ChaosVehicleManagerAsyncCallback.h, SnapshotData.h}` & `Private/ChaosVehicleMovementComponent.cpp`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/ChaosModularVehicle/Source/ChaosModularVehicleEngine/Public/ChaosModularVehicle/ModularVehicleSimulationCU.h`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Experimental/ChaosVehicles/ChaosVehiclesCore/Public/{AerofoilSystem.h, ThrustSystem.h, EngineSystem.h, TransmissionSystem.h, ArcadeSystem.h}` & `SimModule/{AerofoilModule.h, ThrusterModule.h, AxleModule.h, TransmissionModule.h}`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Experimental/ChaosVehicles/ChaosVehiclesCore/Private/{AerofoilSystem.cpp, ThrustSystem.cpp, TransmissionUtility.cpp, TransmissionSystem.cpp, SimModule/AerofoilModule.cpp, SimModule/ThrusterModule.cpp, SimModule/EngineModule.cpp, SimModule/TorqueSimModule.cpp}`
> - **UE 5.9 `Voronoi`, `PlanarCutPlugin`, `ConvexOptimizer`, `FieldSystem`, `Water`, `ChaosVD`, `ChaosCaching` & UE 4.27 `BlastPlugin` (`#048–#056`):**
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Experimental/Voronoi/{Public/Voronoi/Voronoi.h, Private/Voronoi/Voronoi.cpp}`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/PlanarCutPlugin/Source/PlanarCut/{Public/PlanarCut.h, Private/PlanarCut.cpp}`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Experimental/Chaos/Public/Chaos/{ConvexOptimizer.h, BVHParticles.h}`
>   - `/Users/Shared/Epic Games/UE_4.27/Engine/Plugins/Experimental/BlastPlugin/Source/ThirdParty/{lowlevel/include/NvBlast.h, lowlevel/include/NvBlastTypes.h, extensions/stress/include/NvBlastExtStressSolver.h, extensions/physx/include/NvBlastExtPxStressSolver.h, extensions/authoring/include/NvBlastExtAuthoringFractureTool.h}`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Experimental/FieldSystem/Source/FieldSystemEngine/Public/Field/FieldSystemObjects.h`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Experimental/ChaosVDData/Public/ChaosVDRecording.h`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/ChaosCaching/Source/ChaosCaching/Public/Chaos/{ChaosCache.h, CacheCollection.h, CacheManagerActor.h}`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/Water/Source/Runtime/Public/{BuoyancyComponent.h, WaterBodyComponent.h}`
> - **UE 5.9 `NiagaraFluids`, `NiagaraSimCaching`, `NiagaraNanite` & `VectorVM` (`#061–#064`):**
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/FX/NiagaraFluids/Shaders/NiagaraFluids.ush` & `Content/Modules/Grid3D/{Grid3D_AdvectVector.uasset, Grid3D_AdvectScalar.uasset, Grid3D_ComputeCurl.uasset, Grid3D_ComputeDivergence.uasset, Grid3D_ComputeGradient.uasset}` & `Content/Modules/Grid2D/Grid2D_Gas_3DBuoyancy.uasset`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/FX/Niagara/{Shaders/Private/NiagaraDataInterfaceGrid3DCollection.ush, Source/Niagara/Classes/NiagaraDataInterfaceGrid3DCollection.h}`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/FX/NiagaraSimCaching/Source/NiagaraSimCaching/Public/Niagara/NiagaraSimCachingPlugin.h`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/FX/NiagaraNanite/Source/NiagaraNanite/Internal/Renderer/NiagaraNaniteRendererProperties.h`
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/VectorVM/Public/VectorVM.h`
> **Stage C Runtime Implementation (`MPL-2.0`):** [chaos_flesh_vehicles_fluids.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/chaos_flesh_vehicles_fluids.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/lib.rs)

---

## 1. Executive Summary

This Stage A/C report audits Unreal Engine 5.9's tetrahedral soft-body deformer (`ChaosFlesh`), modular multi-surface vehicle dynamics (`ChaosVehiclesPlugin` + `ChaosModularVehicle`), real-time Voronoi half-space fracture (`Voronoi` + `PlanarCut`), Eulerian 3D gas/fire/smoke fluid grids (`NiagaraFluids`), and Unreal Engine 4.27's hierarchical support stress-graph fracture (`BlastPlugin`), alongside the adjacent roadmap capabilities (`#043–#056`, `#061–#064`).

Each core physics pillar is implemented in clean-room, deterministic, zero-`unsafe`, `MPL-2.0` Rust inside `foreplay-physics::chaos_flesh_vehicles_fluids`:

1. **`ChaosFlesh` Tetrahedral Neo-Hookean + Inversion-Recovering XPBD (`TetSoftBodyParticle`, `TetrahedronElement`, `ChaosFleshTetMesh` — `#046–#048`):** Precomputes rest inverse material matrices $D_m^{-1}$ and signed rest volumes $V_0 = \frac{1}{6}\det(D_m)$, solves coupled Macklin & Müller (2021) Neo-Hookean hydrostatic ($C_{\text{vol}} = \det(F) - (1 + \mu/\lambda)$) and deviatoric Frobenius ($C_{\text{dev}} = \|F\|_F$) XPBD constraints in sub-steps, and automatically engages proper-$SO(3)$ SVD polar recovery ($C_{\text{polar}} = \|F - R\|_F$ with $\det(R) = +1$) whenever $\det(F) \le 0$ so severely crushed or completely inverted tetrahedra restore positive rest volume without NaNs.
2. **`ChaosModularVehicle` Aerofoils, Thrusters, Differentials & Arcade Torque Control (`AerofoilSurface`, `ModularThruster`, `DifferentialSplitMode`, `ModularVehicleDynamics` — `#043–#045`):** Implements lever-arm aerodynamic lift/drag with post-stall dropoff (`compute_aerofoil_wrench`), gimbaled boost thrusters, RPM torque-curve engine mapping, front/rear + axle differentials (`Open`, `LockedSpool`, `LimitedSlipTorsen { bias_ratio }`), and airborne target-up/direct `ArcadeTorqueControl`.
3. **3D Voronoi Half-Space Convex Cutter & `Blast` Hierarchical Support Stress Solver (`slice_convex_hull_voronoi_cells`, `BlastSupportHierarchy` — `#049–#052`):** Exact B-Rep convex polyhedron half-space clipping against Voronoi seed bisectors $\text{dot}(p - \frac{s_i + s_j}{2}, s_j - s_i) \le 0$ preserving total box/hull volume, coupled to an iterative `Nv::Blast::ExtStressSolver`-style compressive/shear stress solver with parent-to-child hierarchical chunk promotion and world-anchored island BFS.
4. **`NiagaraFluids` 3D Staggered MAC-Grid Eulerian Gas/Fire/Smoke Solver (`NiagaraGasGrid3D` — `#061–#064`):** Staggered MAC velocity faces + cell-centered smoke density/temperature/fuel/pressure; RK2 MacCormack semi-Lagrangian advection with local stencil min/max bounds limiting; fuel combustion + Boussinesq `+Y` thermal buoyancy + radiative/exponential cooling; curl-based vorticity confinement; and symmetric damped-Richardson/Jacobi pressure projection guaranteeing monotonically decreasing $L_2$ divergence.

---

## 2. Roadmap Coverage Matrix (`#043–#056`, `#061–#064`)

| Item | UE Source System / Header | Key C++ Symbols Audited | Foreplay Target / Status |
|---|---|---|---|
| `#043` | `ChaosVehiclesPlugin` (`ChaosVehicleMovementComponent.h`, `ChaosWheeledVehicleMovementComponent.h`, `AerofoilSystem.cpp`, `TransmissionUtility.cpp`) | `UChaosWheeledVehicleMovementComponent`, `FVehicleEngineConfig`, `FVehicleDifferentialConfig`, `FTransmissionUtility::GetTorqueRatioForWheel`, `FAerofoil` | Implemented in `chaos_flesh_vehicles_fluids.rs` (`AerofoilSurface`, `DifferentialSplitMode`, `TorqueCurveMap`, extends `vehicle.rs`) |
| `#044` | `ChaosModularVehicle` (`ModularVehicleSimulationCU.h`, `AerofoilModule.h`, `ThrusterModule.h`, `AxleModule.h`, `TorqueSimModule.h`) | `FModularVehicleSimulation`, `FAerofoilSimModule`, `FThrusterSimModule`, `FAxleSimModule`, `FTorqueSimModule` | Implemented in `chaos_flesh_vehicles_fluids.rs` (`ModularVehicleDynamics`, `ModularThruster`, `compute_aerofoil_wrench`) |
| `#045` | `ChaosVehicles` Async & Network Rewind (`ChaosVehicleManagerAsyncCallback.h`, `SnapshotData.h`) | `FNetworkVehicleInputs`, `FNetworkVehicleStates`, `FBaseSnapshotData`, `FWheeledSnaphotData`, `FCachedSuspensionRaycast` | Audited; integrates with `vehicle::VehicleRollbackSnapshot` & `foreplay-net` |
| `#046` | `ChaosFlesh` & `Chaos::Softs` (`FleshCollection.h`, `XPBDCorotatedConstraints.h/.cpp`, `BlendedXPBDCorotatedConstraints.h`, `NeohookeanModel.h/.cpp`, `GaussSeidelNeohookeanConstraints.h/.cpp`, `XPBDVolumeConstraints.h`) | `FFleshCollection`, `FXPBDCorotatedTetrahedralConstraints`, `FBlendedXPBDCorotatedTetrahedralConstraints`, `FGaussSeidelNeohookeanTetrahedralConstraints`, `PsiNeohookeanMM`, `PNeohookeanMM` | Implemented in `chaos_flesh_vehicles_fluids.rs` (`TetSoftBodyParticle`, `TetrahedronElement`, `ChaosFleshTetMesh`) |
| `#047` | `ChaosCloth` & `ChaosClothAsset` | `FXPBDSpringConstraints`, `FXPBDBendingConstraints`, `FXPBDLongRangeConstraints` | Previously implemented in `destruction_cloth_crush.rs` (`XpbdClothMesh`); audited cross-coupling with `ChaosFleshTetMesh` |
| `#048` | `FieldSystemPlugin` (`FieldSystemObjects.h`) | `UFieldNodeBase`, `URadialVector`, `URadialFalloff`, `UUniformVector` | Audited; spatial impulse inputs drive `BlastSupportHierarchy` & `ChaosFleshTetMesh` |
| `#049` | `ChaosVD` (`ChaosVDDataModule.h`, `ChaosVDRecording.h`) | `FChaosVDRecording` | Audited; telemetry structs (`BlastSolverReport`, `GasStepStats`) structured for frame-trace serialization |
| `#050` | `Voronoi` + `PlanarCutPlugin` (`Voronoi.h/.cpp`, `PlanarCut.h/.cpp`) | `FVoronoiDiagram`, `FVoronoiCellInfo`, `FPlanarCells`, `CutWithPlanarCells` | Implemented in `chaos_flesh_vehicles_fluids.rs` (`ConvexPolyhedron`, `slice_convex_hull_voronoi_cells`, `slice_aabb_voronoi_cells`) |
| `#051` | UE 4.27 `BlastPlugin` (`NvBlast.h`, `NvBlastTypes.h`, `NvBlastExtStressSolver.h`, `NvBlastExtPxStressSolver.h`, `NvBlastExtAuthoringFractureTool.h`) | `NvBlastChunk`, `NvBlastBond`, `NvBlastSupportGraph`, `NvBlastActorApplyFracture`, `NvBlastActorSplit`, `ExtStressSolver`, `ExtStressSolverSettings`, `FractureTool` | Implemented in `chaos_flesh_vehicles_fluids.rs` (`BlastSupportHierarchy`, `BlastChunkNode`, `BlastSupportBond`, `BlastStressSettings`) |
| `#052` | `Chaos` Geometry Optimization (`ConvexOptimizer.h`, `BVHParticles.h`) | `Chaos::Private::FConvexOptimizer`, `Chaos::FBVHParticles` | Audited; `VoronoiShardCell` outputs clean watertight convex vertex/face hulls ready for compound collision |
| `#053–#056` | `Water`/`Buoyancy`, `Landmass`, `Dataflow`, `ChaosCaching` | `UBuoyancyComponent`, `ACacheManagerActor`, `UChaosCacheCollection` | Audited; `NiagaraGasGrid3D` & `ModularVehicleDynamics` expose deterministic state for caching/buoyancy |
| `#061` | `NiagaraFluids` (`NiagaraFluids.ush`, `NiagaraDataInterfaceGrid3DCollection.h/.ush`, `Content/Modules/Grid3D/*`) | `UNiagaraDataInterfaceGrid3DCollection`, `SampleTriCubicLagrange`, `Grid3D_AdvectVector`, `Grid3D_ComputeCurl`, `Grid3D_ComputeDivergence`, `Grid2D_Gas_3DBuoyancy` | Implemented in `chaos_flesh_vehicles_fluids.rs` (`NiagaraGasGrid3D`, `NiagaraGasConfig`) |
| `#062–#064` | `NiagaraSimCaching`, `NiagaraNanite`, `VectorVM` (`VectorVM.h`) | `UNiagaraSimCache`, `UNiagaraNaniteRendererProperties`, `VectorVM` bytecode | Audited; `NiagaraGasGrid3D` snapshots & deterministic CPU simulation match GPU parity contract |

---

## 3. Stage A Deep Source Audits

### 3.1 UE 5.9 `ChaosFlesh` Tetrahedral Neo-Hookean & Corotated XPBD (`#046`)

In UE 5.9, deformable soft tissues and tetrahedral meshes (`FFleshCollection` in `FleshCollection.h`) are simulated by `Chaos::Softs::FXPBDCorotatedTetrahedralConstraints`, `FBlendedXPBDCorotatedTetrahedralConstraints`, and `FGaussSeidelNeohookeanTetrahedralConstraints`:

- **Rest Material Matrix & Measure (`XPBDCorotatedConstraints.cpp`):**
  - Given rest positions $(\mathbf{X}_0, \mathbf{X}_1, \mathbf{X}_2, \mathbf{X}_3)$, builds $D_m = [\mathbf{X}_1 - \mathbf{X}_0, \mathbf{X}_2 - \mathbf{X}_0, \mathbf{X}_3 - \mathbf{X}_0]$, stores `DmInverse = Dm.Inverse()`, and element rest volume `Measure = |Dm.Determinant() / 6.0|`.
  - Computes Lamé parameters from $(E, \nu)$:
    $$\mu = \frac{E}{2(1 + \nu)}, \qquad \lambda = \frac{E \nu}{(1 + \nu)(1 - 2\nu)}$$
- **Macklin & Müller (2021) Stable Neo-Hookean Model (`NeohookeanModel.cpp`):**
  - `PsiNeohookeanMM` and `PNeohookeanMM` formulate the strain energy density and first Piola-Kirchhoff stress:
    $$\Psi_{\text{SNH}}(F) = \frac{\mu}{2}(\operatorname{tr}(F^T F) - 3) + \frac{\hat{\lambda}}{2}(J - \gamma)^2, \qquad \gamma = 1 + \frac{\mu}{\hat{\lambda}}$$
    using the exact cofactor matrix $\operatorname{cof}(F) = J F^{-T}$ (`JFinvT`) via cross-products of columns/rows so gradients remain finite and well-defined even when $J = \det(F) \le 0$.
- **Inversion Recovery & Corotated Polar Decomposition (`XPBDCorotatedConstraints.cpp`, `BlendedXPBDCorotatedConstraints.h`):**
  - `GetPolarDelta` computes proper rotation $R \in SO(3)$ via `Chaos::PolarDecomposition(Fe, Re, Se)` and enforces $C_1 = \|F - R\|_F$ with $\nabla_F C_1 = (F - R) / C_1$.
  - **Foreplay Stage C Design Improvement:** When solving sequential $C_D = \|F\|_F$ and $C_H = \det(F) - (1 + \mu/\lambda)$ naively one after another, large stiff timesteps can transiently shrink an element on the $C_D$ step before $C_H$ pushes back. Foreplay solves $(C_D, C_H)$ via an **exact $2 \times 2$ coupled XPBD system** whenever $\det(F) > \epsilon_{\text{inv}}$ (guaranteeing exact $\Delta \mathbf{p} \equiv \mathbf{0}$ equilibrium at $F = I$ for all $\mu, \lambda, \Delta t$), and automatically transitions to **proper-$SO(3)$ SVD polar recovery** ($\det(R) = +1$ via signed Jacobi 3x3 SVD of $F^T F$, handling rank-0, rank-1, rank-2, and negative-determinant reflections) whenever $\det(F) \le \epsilon_{\text{inv}}$.

### 3.2 UE 5.9 `ChaosVehiclesPlugin` & `ChaosModularVehicle` (`#043–#045`)

UE 5.9 splits monolithic vehicle logic (`UChaosWheeledVehicleMovementComponent`) into composable simulation tree nodes (`FSimModuleTree` driven by `FModularVehicleSimulation` in `ModularVehicleSimulationCU.h`):

- **Aerofoils (`AerofoilModule.cpp`, `AerofoilSystem.cpp`):**
  - Evaluates local airflow $\hat{\mathbf{u}}_{\text{air}} = -\hat{\mathbf{v}}_{\text{local}}$, angle of attack $\alpha = \arcsin(\text{ForceAxis} \cdot \hat{\mathbf{u}}_{\text{air}})$ in degrees, dynamic pressure $q = \frac{1}{2} \rho \|\mathbf{v}\|^2$, lift coefficient $C_L(\alpha) = 2 \sin\left(\frac{\theta \pi}{2 \alpha_{\text{stall}}}\right)$ for $|\theta| \le 2 \alpha_{\text{stall}}$ (smoothly rising to peak at $\alpha_{\text{stall}}$ and falling back to $0$ post-stall), and quadratic drag $C_D(\alpha) = 0.05 + \left(\frac{\theta}{\alpha_{\text{stall}} + |\delta|}\right)^2$.
  - Foreplay's `compute_aerofoil_wrench` applies this at arbitrary world-transformed lever arms (`local_offset`) including pitch-offset spoilers (negative camber/pitch generating `-Y` downforce $\propto v^2$) and `Wing`/`Elevator`/`Rudder` control deflections.
- **Thrusters (`ThrusterModule.cpp`, `ThrustSystem.h`):**
  - `FThrusterSimModule::Simulate` scales thrust by `Throttle * MaxThrustForce * (1 + Boost * BoostMultiplier)` and rotates the thrust vector via `Quat(SteeringAxis, SteerAngle)` around `ForceOffset`.
- **Differential & Arcade Torque Control (`TransmissionUtility.cpp`, `EngineModule.cpp`, `ChaosVehicleMovementComponent.cpp`):**
  - `FTransmissionUtility::GetTorqueRatioForWheel` applies `FrontRearSplit` across powered axles; Foreplay extends `SimpleDifferential` with explicit `DifferentialSplitMode` (`Open`, `LockedSpool`, `LimitedSlipTorsen { bias_ratio }`) where Torsen routes up to $\frac{b}{1 + b}$ of axle torque to the high-traction wheel.
  - `UChaosVehicleSimulation::ApplyTorqueControl` combines direct `FTorqueControlConfig` pitch/roll/yaw torques, angular velocity damping, and `FTargetRotationControlConfig` up-vector alignment (`FindBetweenNormals(CurrentUp, TargetUp)` clamped by `MaxAccel`).

### 3.3 UE 5.9 `Voronoi` / `PlanarCutPlugin` & UE 4.27 `BlastPlugin` (`#050–#051`)

- **3D Voronoi Cell Cutting (`Voronoi.h/.cpp`, `PlanarCut.h/.cpp`):**
  - UE 5.9 `FVoronoiDiagram` uses `voro++` to compute convex `FVoronoiCellInfo` polyhedra bounded by half-space bisectors between sites, which `FPlanarCells` converts into plane boundaries for `CutWithPlanarCells`.
  - Foreplay implements a pure-Rust, zero-third-party-C++ **B-Rep convex polyhedron half-space clipper** (`ConvexPolyhedron::clip_half_space` & `slice_convex_hull_voronoi_cells`): starting from an AABB or convex hull, each seed $s_i$ clips against $\text{dot}(p - \frac{s_i + s_j}{2}, s_j - s_i) \le 0$ for all $j \neq i$, tracking shared edge-intersection vertices, sorting planar cap polygon loops around the cut centroid, compacting vertices, and integrating exact signed tetrahedron fan volume/centroid via the Divergence Theorem ($\sum V_{\text{cell}} = V_{\text{hull}}$).
- **UE 4.27 `BlastPlugin` Hierarchical Stress Solver (`NvBlastTypes.h`, `NvBlast.h`, `NvBlastExtStressSolver.h`):**
  - `NvBlastAsset` stores hierarchical `NvBlastChunk` trees (`parentChunkIndex`, `firstChildIndex`, `childIndexStop`, `volume`, `centroid`) overlaid with an `NvBlastSupportGraph` of `NvBlastBond` edges (`normal`, `area`, `centroid`).
  - `Nv::Blast::ExtStressSolver` applies gravity (`addGravityForce`) and point impulses (`addForce`), relaxes forces/torques iteratively over intact support bonds, computes combined stress $\frac{\sigma_{\text{lin}} f_{\text{lin}} + \sigma_{\text{ang}} f_{\text{ang}}}{\text{hardness}}$, breaks overstressed bonds, and triggers `NvBlastActorSplit` hierarchy promotion from parent chunks to child chunks.

### 3.4 UE 5.9 `NiagaraFluids` 3D Eulerian Gas/Fire/Smoke Grid (`#061`)

In `NiagaraFluids/Content/Modules/Grid3D/` and `NiagaraDataInterfaceGrid3DCollection.ush`:
- Simulation stages execute per-cell 3D grid passes: `Grid3D_AdvectVector` / `Grid3D_AdvectScalar` (semi-Lagrangian / cubic Lagrange with min/max clamp `min(max(TriCubicValue, minv), maxv)` to prevent ringing), `Grid2D_Gas_3DBuoyancy` (thermal lift + density weight), `Grid3D_ComputeCurl` (vorticity confinement), `Grid3D_ComputeDivergence`, iterative pressure solve, and `Grid3D_ComputeGradient` velocity projection.
- Foreplay's `NiagaraGasGrid3D` uses a **staggered MAC grid** (`u_faces`, `v_faces`, `w_faces` + cell-centered `density`, `temperature`, `fuel`, `pressure`) so $\operatorname{div}(\nabla p)$ equals the exact 6-neighbor discrete Laplacian with **zero checkerboard modes**, paired with symmetric Richardson/Jacobi smoothing ($\alpha = h^2 / 8$) that mathematically guarantees **monotonically decreasing $L_2$ velocity divergence** every iteration!

---

## 4. Stage C Clean-Room Architecture (`foreplay-physics::chaos_flesh_vehicles_fluids`)

| Source System | Foreplay Rust Type / Function | Key Guarantees |
|---|---|---|
| UE 5.9 `ChaosFlesh` (`FXPBDCorotatedTetrahedralConstraints`, `NeohookeanModel`) | `TetSoftBodyParticle`, `TetrahedronElement`, `ChaosFleshTetMesh` | Precomputed $D_m^{-1}$ & signed $V_0$; coupled $2\times 2$ Neo-Hookean XPBD + proper-$SO(3)$ SVD polar inversion recovery for $\det(F) \le 0$; 0 NaNs |
| UE 5.9 `ChaosVehicles` & `ChaosModularVehicle` | `AerofoilSurface`, `ModularThruster`, `DifferentialSplitMode`, `ArcadeTorqueControl`, `ModularVehicleDynamics`, `compute_aerofoil_wrench` | Lever-arm lift/drag + stall dropoff; gimbaled boost thrusters; RPM torque curve; Torsen LSD torque routing; airborne target-up stabilization |
| UE 5.9 `Voronoi` / `PlanarCut` & UE 4.27 `BlastPlugin` | `ConvexPolyhedron`, `VoronoiShardCell`, `slice_convex_hull_voronoi_cells`, `BlastSupportHierarchy` | Exact watertight Voronoi cell clipping (`sum(volumes) == hull_volume`); iterative linear/angular bond stress solver; parent->child chunk promotion & world-anchored island BFS |
| UE 5.9 `NiagaraFluids` 3D Gas/Fire/Smoke | `NiagaraGasGrid3D`, `NiagaraGasConfig`, `GasStepStats` | Staggered MAC grid + RK2 MacCormack advection with min/max limiter; combustion + `+Y` Boussinesq buoyancy; curl vorticity confinement; monotonically decreasing $L_2$ divergence projection |

---

## 5. Verification Contract

- **Owned Files:**
  - Audit report: [01_feature_audit.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/ue59-chaos-flesh-vehicles-niagara-blast/01_feature_audit.md)
  - Engine module (`MPL-2.0`): [chaos_flesh_vehicles_fluids.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/chaos_flesh_vehicles_fluids.rs)
  - Crate export: [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/lib.rs)
- **Verification Gates:**
  - `cargo test -p foreplay-physics` ($\ge 15$ dedicated unit tests covering inverted-tet recovery, spoiler downforce & stall, Torsen LSD torque routing, 3D Voronoi volume conservation, Blast chunk promotion, and Niagara 3D buoyancy + monotonic divergence reduction)
  - `cargo clippy -p foreplay-physics --all-targets -- -D warnings` (0 warnings, 0 `unsafe`, 0 `todo!()`)
