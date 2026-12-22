# UE 5.9 Chaos Destruction, ChaosCloth (`XPBD`), `raingame` Crush & Drainage, and `spider-city` Web-Swing — Stage A Audit & Stage C Clean-Room Architecture Report

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`)  
> **Source Artifacts Audited Read-Only on Disk (zero proprietary `.cpp`/`.h`/`.js` code copied):**  
> - **UE 5.9 Chaos Destruction / GeometryCollection:**  
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/GeometryCollectionPlugin/Source/` (`138` `.h`/`.cpp` files)  
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Experimental/Chaos/Public/Chaos/` (`PBDRigidClustering.h`, `PBDRigidClusteredParticles.h`, `PBDRigidClusteringTypes.h`, `ClusterCreationParameters.h`, `StrainModification.h`) & `Private/Chaos/PBDRigidClustering.cpp`  
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Experimental/Chaos/Public/PhysicsProxy/` (`GeometryCollectionPhysicsProxy.h`, `ClusterUnionPhysicsProxy.h`) & `GeometryCollection/` (`GeometryCollection.h`, `GeometryCollectionConnectionGraphUtility.h`)  
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Experimental/GeometryCollectionEngine/Public/GeometryCollection/` (`GeometryCollectionDamagePropagationData.h`)  
> - **UE 5.9 ChaosCloth / Softs (`XPBD`):**  
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/ChaosCloth/Source/` (`54` `.h`/`.cpp` files: `ChaosClothConfig.h`, `ChaosClothConstraints.h`, `ChaosClothingSimulationSolver.h`)  
>   - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/Experimental/Chaos/Public/Chaos/` (`XPBDSpringConstraints.h`, `XPBDBendingConstraints.h`, `XPBDLongRangeConstraints.h`, `PBDLongRangeConstraintsBase.h`, `VelocityField.h`, `PBDSoftBodyCollisionConstraint.h`)  
> - **`j3games/raingame` (Havana & Berlin):**  
>   - `/Users/xmacbookm5/Projects/j3games/raingame/` (`crush.js`, `fracture.js`, `bumpers.js`, `mobility.js`, `coachwork.js`, `pavement.js`, `wet.js`, `waterfield.js`, `physics.js`, `drainage.test.js`, `berlin/soft-body.js`, `berlin/docs/vehicle-damage.md`)  
> - **`j3games/spider-city`:**  
>   - `/Users/xmacbookm5/Projects/j3games/spider-city/src/` (`player/Player.js`, `swinging/WebLine.js`, `core/Settings.js`)  
> **Stage C Runtime Implementation (`MPL-2.0`):** [destruction_cloth_crush.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/destruction_cloth_crush.rs) & [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/lib.rs)

---

## 1. Executive Summary

This report audits five tightly coupled physical simulation pillars across Unreal Engine 5.9 (`Chaos` destruction + `ChaosCloth` XPBD) and `j3games` (`raingame` + `spider-city`), mapping each algorithm to a deterministic, zero-`unsafe`, `MPL-2.0` clean-room Rust implementation in `foreplay-physics::destruction_cloth_crush`:

1. **Chaos Strain-Connectivity Real-Time Destruction (`FRigidClustering` / `FGeometryCollectionPhysicsProxy` / `FClusterUnionPhysicsProxy`):** Replaces monolithic single-body rigid destruction with pre-fractured chunk nodes linked by weighted internal `StrainBond`s (`area`, `max_strain_impulse`) plus ground-`anchored` nodes. Radial/point impacts sever strained bonds and trigger connected-component BFS/Union-Find from anchored seeds so detached islands automatically separate into coherent dynamic `ReleasedDebrisIsland` bodies with conserved mass, area-weighted center of mass, and inherited eject velocity.
2. **Vehicle Soft-Body Coachwork Crush & Latch Detachment (`raingame` `crush.js`, `fracture.js`, `bumpers.js`, `mobility.js`):** Upgrades `raingame`'s 4-corner + 6-cell flank deformation and bitmask panel fracture into an explicit 8-zone elasto-plastic hull solver (`CrushZone`) paired with hinged detachable panels (`Hood`, `Trunk`, `BumperFront`, `BumperRear`, `DoorLeft`, `DoorRight`) transitioning cleanly from `Latched` -> `Flapping` -> `Detached`, while tracking radiator/axle mechanical degradation and monotonic impact energy absorption.
3. **XPBD Cloth, Cape & Geodesic LRA Solver (`ChaosCloth` + `Chaos::Softs`):** Implements sub-stepped Extended Position-Based Dynamics (`compliance_distance`, `compliance_bending`), Kim et al. (2012) **Long-Range Attachment (LRA)** geodesic tethers (`FXPBDLongRangeConstraints`) from pinned root vertices to eliminate high-G rubber stretching, quadratic triangle aerodynamics (`FVelocityAndPressureField`), and analytic sphere/capsule body collider push-out (`FPBDSoftBodyCollisionConstraintBase`).
4. **Pendulum Web-Swing & Point-Launch Traversal (`spider-city` `Player.js`):** Models unilateral inextensible rope constraints (`dist < rope_len` freefall slack; `dist >= rope_len` zero-energy-gain radial position projection + radial velocity clamping), reel-in pumping, tangential steering, release loft kick, and web-zip point-launch impulses.
5. **Urban Storm-Drainage & Hydroplaning Runoff Grid (`raingame` `pavement.js`, `wet.js`, `waterfield.js` + NASA Horne hydroplaning):** Simulates street-crown topography, rainfall accumulation, overland gradient runoff, and finite-capacity (cloggable) storm-grate sinks on a 2D heightfield grid, feeding per-wheel water film depth $h(x, z)$ into a NASA Horne tire hydroplaning traction model (`TireHydroplaneState`).

---

## 2. Stage A Deep Audit of Source Systems

### 2.1 UE 5.9 Chaos Destruction (`FRigidClustering`, `FGeometryCollection`, `FClusterUnionPhysicsProxy`)

In UE 5.9, Chaos models real-time fracturing through hierarchical clustered rigid particles managed by `FGeometryCollectionPhysicsProxy`, `Chaos::FClusterUnionPhysicsProxy` (note: UE 5.9 splits proxy orchestration across `FGeometryCollectionPhysicsProxy` and `FClusterUnionPhysicsProxy` rather than a single `FClusteringPhysicsProxy` symbol), and `Chaos::FRigidClustering`:

- **Particle & Edge Graph Schema (`PBDRigidClusteredParticles.h`):**
  - `Chaos::TPBDRigidClusteredParticles` stores per-chunk `MClusterIds` (`ClusterId`), `MChildToParent`, `MCollisionImpulses`, `MStrains` (internal break threshold), `MExternalStrains`, `FRigidClusteredFlags` (`bInternalCluster`, `bAnchored`, `bUnbreakable`, `bChildToParentLocked`), and `MConnectivityEdges` (`TArray<TConnectivityEdge<FReal>>`, where each edge holds `Sibling` + `Strain`/`Area`).
  - `Chaos::EDamageEvaluationModel` (`PBDRigidClusteringTypes.h`) supports both `StrainFromDamageThreshold` and `StrainFromMaterialStrengthAndConnectivity` (scaling bond strength by shared contact surface area).
- **Connectivity Generation (`ClusterCreationParameters.h`, `GeometryCollectionConnectionGraphUtility.h`):**
  - `FGeometryCollectionConnectionGraphGenerator::UpdateConnectivityGraph` supports `PointImplicit`, `DelaunayTriangulation`, `MinimalSpanningSubsetDelaunayTriangulation`, `PointImplicitAugmentedWithMinimalDelaunay`, and `BoundsOverlapFilteredDelaunayTriangulation`.
- **Strain Evaluation, Island Discovery & Cluster Splitting (`PBDRigidClustering.cpp`, `StrainModification.h`, `GeometryCollectionDamagePropagationData.h`):**
  - During `FRigidClustering::AdvanceClustering` / `BreakingModel` / `ReleaseClusterParticlesImpl`:
    1. Collision impulses and Chaos Field external strains are accumulated per chunk (`MaxAppliedStrain = FMath::Max(Child->CollisionImpulses(), Child->GetExternalStrain())`).
    2. `FGeometryCollectionDamagePropagationData` optionally propagates excess strain across neighboring bonds via `BreakDamagePropagationFactor` (when a bond/piece fails) and `ShockDamagePropagationFactor` (for sub-threshold shockwaves).
    3. `FRigidClustering::FindIslandsInChildren` runs a graph traversal (`ProcessingQueue` + `ProcessedChildren` `TSet`) over surviving `ConnectivityEdges()` to partition remaining children into connected `FParticleIsland`s.
    4. Anchored islands (`bAnchored`) remain kinematically fixed, while disconnected multi-chunk islands are promoted via `CreateClustersFromNewIslands` (`CreateClusterParticleFromClusterChildren`) or released as independent rigid bodies (`RemoveChildFromParent`), inheriting parent linear + angular velocity (`ParentV + ParentW x (ChildP - ParentP)`).
  - `Chaos::FStrainModifierAccessor` and `Chaos::FStrainedProxyModifier` (`StrainModification.h`) expose strain ratio inspection (`GetMaxBreakStrainRatio`) and fatigue-thresholded breaking (`AdjustStrainForBreak`).

**Relation to Foreplay's existing `chaos_fracture.rs`:** Foreplay already contains `StructuralStressGraph` in [chaos_fracture.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/chaos_fracture.rs), which handles static load-bearing building columns and immediately shatters disconnected pieces into Voronoi debris. What is missing—and what UE 5.9 Chaos provides—is **bond-level edge strain graphs** (`StrainBond`) where surviving connected islands detach intact as coherent multi-chunk rigid bodies (`ReleasedDebrisIsland`) and can subsequently sustain additional impacts to shatter further!

---

### 2.2 UE 5.9 ChaosCloth & Soft-Body `XPBD` (`ChaosCloth` + `Chaos::Softs`)

UE 5.9's `ChaosCloth` plugin routes garment/cape/banner simulation through `Chaos::FClothingSimulationSolver` and `Chaos::FClothConstraints` (`ChaosClothConstraints.h`), configuring `UChaosClothConfig` (`ChaosClothConfig.h`):

- **Extended Position-Based Dynamics (`XPBDSpringConstraints.h/.cpp`, `XPBDBendingConstraints.h/.cpp`):**
  - Instead of iteration-count-dependent PBD stiffness, XPBD introduces compliance $\alpha = \frac{1}{k \Delta t^2}$ and maintains per-constraint Lagrange multipliers $\lambda$ (`Lambdas`, `LambdasDamping`) reset each substep (`Init()`).
  - Distance update (`GetXPBDSpringDelta`): for constraint $C(\mathbf{x}_1, \mathbf{x}_2) = \|\mathbf{p}_1 - \mathbf{p}_2\| - L_0$,
    $$\Delta \lambda = \frac{-C - \tilde{\alpha} \lambda}{w_1 + w_2 + \tilde{\alpha}}, \qquad \Delta \mathbf{p}_i = \pm w_i \Delta \lambda \hat{\mathbf{n}}$$
    making material stretch invariant under substep rate and mesh density.
  - Bending (`FXPBDBendingConstraints`): computes dihedral angle $\phi$ across shared edge triangles (`TVec4<int32>` `(p0, p1, p2, p3)`), applying elastic + buckling compliance (`BucklingRatio`, `XPBDBucklingStiffness`) and optional split damping (`bChaos_XPBDBending_SplitLambdaDamping`, `EXPBDSplitDampingMode::TwoPassBefore`).
- **Kim et al. (2012) Long-Range Attachment (`PBDLongRangeConstraintsBase.h`, `XPBDLongRangeConstraints.h`):**
  - Standard local edge constraints propagate tension slowly ($O(N)$ Gauss-Seidel passes across a cape of length $N$), causing severe rubbery elongation when a superhero dives or sprints at high velocity.
  - `Chaos::Softs::FXPBDLongRangeConstraints` precomputes geodesic (or Euclidean) rest distances (`bUseGeodesicDistance`, `EChaosClothTetherMode`) from each dynamic vertex (`EndParticle`, $w_{\text{end}} > 0$) to its nearest pinned/kinematic root (`StartParticle`, $w_{\text{start}} = 0$).
  - When current distance $d$ exceeds `TargetLength = RefLength * TetherScale`, a unilateral XPBD inequality constraint (`GetDelta`: `Offset = max(0, Length - TargetLength)`) pulls only the dynamic vertex back toward the tether sphere:
    $$\alpha = \frac{1}{k_{\text{tether}} \Delta t^2}, \qquad \Delta\lambda = \frac{\text{Offset} - \alpha \lambda}{1 + \alpha}, \qquad \mathbf{p}_{\text{end}} \mathrel{+}= \Delta\lambda \hat{\mathbf{d}}$$
    Notice `XPBDLongRangeConstraints.h` L236 simplifies $w_{\text{end}}$ into stiffness scaling because `Start` is kinematic ($w_{\text{start}} = 0$); in general normalized mass form the denominator is $w_{\text{end}} + \alpha$ (or $1 + \alpha$ when $w_{\text{end}}$ is normalized/absorbed).
- **Aerodynamic Drag, Lift & Pressure (`VelocityField.h`):**
  - `FVelocityAndPressureField::CalculateForceLowLevel` computes per-triangle relative flow $\mathbf{v}_{\text{rel}} = \mathbf{v}_{\text{wind}} - \frac{1}{3}(\mathbf{v}_0 + \mathbf{v}_1 + \mathbf{v}_2)$, triangle normal $\hat{\mathbf{n}}$, double area $2A = \|\mathbf{e}_{20} \times \mathbf{e}_{10}\|$, and splits two-sided drag/lift coefficients $(C_{d,\text{in}}, C_{d,\text{out}}, C_{l,\text{in}}, C_{l,\text{out}})$ by the sign of $\mathbf{v}_{\text{rel}} \cdot \hat{\mathbf{n}}$:
    $$\mathbf{F} = \frac{1}{4}\rho (2A) T_{\text{turb}} \Big[(C_d - C_l)(\mathbf{v}_{\text{rel}} \cdot \hat{\mathbf{n}})\mathbf{v}_{\text{rel}} \pm C_l \|\mathbf{v}_{\text{rel}}\|^2 \hat{\mathbf{n}}\Big] + \frac{1}{2}(2A) C_p \hat{\mathbf{n}}$$
    where $T_{\text{turb}} = \text{Tr} + \frac{1 - \text{Tr}}{\|\mathbf{v}_{\text{rel}}\|}$ smoothly interpolates between linear and quadratic aerodynamic drag!
- **Soft-Body Colliders (`PBDSoftBodyCollisionConstraint.h`):**
  - Resolves cloth vertices against body capsules/spheres with `CollisionThickness` margin and Coulomb tangential friction (`FrictionCoefficient`).

---

### 2.3 `j3games/raingame` Coachwork Crush, Panel Latches & Storm Drainage

1. **Elasto-Plastic Coachwork Crush & Panel Breakaway (`crush.js`, `fracture.js`, `bumpers.js`, `mobility.js`, `berlin/soft-body.js`):**
   - `crush.js` samples a vehicle's rest shell (`pressTool` axial folds + `sideTool` flank waist pleats), peaks elastic displacement at `105 ms` (`phase = age / 0.105`) with a damped cosine rebound (`1 + 0.067 * cos((phase - 1) * 4.2) * exp(-2.15 * (phase - 1))` settling by `0.33 s`), and locks permanent plastic dent (`dent[0..4]`, `sideCrush[0..6]`).
   - `mobility.js` (`foldImpact`) maps closing impact speed to normalized energy $e = \text{clamp}(v / 85, 0, 1)$, applies quadratic damage $\Delta = 0.035 + 0.97 e^2$ with impact-offset spillover between left/right corners and adjacent flank cells, and updates `alignmentLoss(dent)` via a Hermite smoothstep past `0.21`.
   - `bumpers.js` (`bumperRig`) splits chrome/trim bumpers into spring-damper sub-assemblies (`sag`, `angle`, `velocity` solved at `120 Hz`) that visibly sag, twist, and scrape against `roadHeight` once `damage > 0.12`.
   - `fracture.js` tracks bitmask panel loss (`FRONT`, `REAR`, `HOOD`, `BOOT`, `LEFT`, `RIGHT`, wheels `0..3`) triggered by combined speed and local dent thresholds (`peak >= 0.94` for bumpers/doors, `avg > 0.73` for hood/trunk).
   - **Clean-Room Upgrade for Foreplay:** Unifies these into `CoachworkCrushRig` with 8 perimeter `CrushZone`s (`FrontLeft`, `FrontCenter`, `FrontRight`, `SideLeft`, `SideRight`, `RearLeft`, `RearCenter`, `RearRight`), an explicit elastic yield threshold (sub-yield bumps rebound with `0.0` permanent dent!), energy-absorbing impulse conversion, radiator/axle mechanical degradation, and 3-stage panel latches (`Latched` -> `Flapping` spring-hinge -> `Detached` with computed eject velocity).

2. **Urban Storm-Drainage & Tire Hydroplaning (`pavement.js`, `wet.js`, `waterfield.js`, `physics.js`, `drainage.test.js`):**
   - `pavement.js` constructs a street crown cross-section (`crown = 0.012 - ... * (d / 6)^1.62`), sunken roadside gutters (`d in [5, 6]`), periodic storm grates (`every 20 m`), and runs an $O(N)$ priority-flood (`fillBasins`) from open drain cells to compute exact ponding depth `pondDepth(x, z, rain)` in millimetres.
   - `waterfield.js` (`tireWetness`) samples the 4 exact tire contact patches (`fl, fr, rl, rr`) using `tireLayout(model)` rather than treating the chassis as a single wet point.
   - **Clean-Room Upgrade for Foreplay:** Replaces the static pre-baked lookup with a real-time 2D shallow-runoff `StormDrainageGrid` (street crown elevation + cell-to-neighbor downhill flux + finite-capacity storm-grate sinks that can be dynamically clogged by debris!) coupled to NASA Horne's dynamic hydroplaning criterion:
     $$v_{\text{crit}} \approx 10.35\sqrt{p_{\text{psi}}} \text{ knots} \approx 6.35\sqrt{p_{\text{kPa}}} \text{ km/h}$$
     modulated by water film thickness $h(x, z)$ relative to tire tread depth.

---

### 2.4 `j3games/spider-city` Pendulum Web-Swing & Point-Launch (`Player.js`, `WebLine.js`, `Settings.js`)

In `spider-city/src/player/Player.js`, swinging feels physical because it is a true unilateral pendulum rather than an on-rails spline:
- **Attachment (`tryAttach`):** Anchors at `anchor`, initializes `ropeLength = clamp(dist, swingMinRope, webMaxRange)` (avoiding violent snap-teleports on attach), and ensures minimum forward launch speed (`swingLaunchSpeed`) + street-level clearance boost.
- **Unilateral Constraint (`updateSwing` + `solveSwingConstraint`):**
  - When `dist < ropeLength`, the strand is **slack** (free ballistic fall under gravity; `WebLine` increases catenary sag).
  - When `dist >= ropeLength`, the position is projected back onto the sphere `dist == ropeLength` (`p += -n * (dist - ropeLength)`) and outward radial velocity is removed (`if v.dot(n) > 0 { v -= n * (v.dot(n) * ropeStiffness); }`), preserving tangential kinetic energy without artificial radial energy gain!
- **Pumping, Reeling & Release (`updateSwing`, `releaseSwing`, `tryZip`, `trySlingshot`):**
  - Forward input pumps along the live tangential direction $\hat{\mathbf{t}}$, manual reel-in/reel-out shortens/lengthens `ropeLength` within `[min_rope, max_rope]` (generating centripetal speed amplification), jump/release adds a bottom-of-arc boost + aim-pitch loft kick, and `tryZip` executes a direct point-launch zip impulse toward a perch raycast hit.

---

## 3. Stage C Clean-Room Rust Architecture (`foreplay-physics::destruction_cloth_crush`)

All five subsystems live in a single deterministic, `MPL-2.0`, zero-`unsafe` module: [destruction_cloth_crush.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/destruction_cloth_crush.rs), re-exported from [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/lib.rs).

| Source System / Class | Foreplay Rust Type | Key Architectural Guarantees |
|---|---|---|
| Chaos `FRigidClustering` + `TConnectivityEdge` + `FindIslandsInChildren` | `FractureChunkNode`, `StrainBond`, `StrainDestructionGraph`, `ReleasedDebrisIsland` | Deterministic `BTreeMap` / `VecDeque` island BFS from `anchored` nodes; exact mass conservation (`sum(released.mass) + anchored_mass == initial_mass`); released islands compute exact combined mass, CoM, inertia proxy, and inherited impact eject velocity, and remain re-impacts/shatterable! |
| `raingame` `crush.js` + `fracture.js` + `bumpers.js` + `mobility.js` | `CrushZone`, `CoachworkPanel`, `PanelLatchState`, `CoachworkCrushRig` | 8 perimeter crush zones + 6 detachable/hinged panels; elastic yield gate (sub-yield impacts rebound with `0.0` permanent dent); spillover strain to neighbor zones; monotonic energy absorption; progressive `Latched` -> `Flapping` -> `Detached` state machine; radiator/axle health metrics. |
| UE 5.9 `ChaosCloth` (`FXPBDSpringConstraints`, `FXPBDBendingConstraints`, `FXPBDLongRangeConstraints`, `FVelocityAndPressureField`) | `XpbdClothParticle`, `XpbdDistanceConstraint`, `XpbdBendingConstraint`, `LraTetherConstraint`, `ClothBodyCollider`, `XpbdClothMesh` | Sub-stepped XPBD compliance solver (`alpha = 1 / (k * dt^2)`) with persisted substep Lagrange multipliers $\lambda$, geodesic Kim-2012 LRA tethers preventing high-G stretch, two-sided quadratic wind lift/drag, and analytic sphere/capsule collider push-out with Coulomb friction. |
| `spider-city` `Player.js` pendulum + zip traversal | `PendulumWebTether`, `WebTetherState`, `WebTetherInput`, `WebTetherConfig`, `WebTetherStepResult` | Symplectic integration + exact unilateral sphere projection (`dist >= rope_len`), zero-energy-gain tangential projection, reel-in centripetal acceleration, release loft kick, and `point_launch_impulse` web-zip. |
| `raingame` `pavement.js` + `waterfield.js` + NASA Horne hydroplaning | `StormDrainageGrid`, `StormGrateCell`, `HydroplaneConfig`, `TireHydroplaneState` | Finite-volume street-crown runoff + cloggable storm grates (`grate_capacity`, `clog_factor`); per-cell film depth $h(x, z)$ feeding NASA Horne critical speed & hydroplaning traction loss factor. |

---

## 4. Verification Contract

- **Owned Files:**
  - Audit report: [01_feature_audit.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/ue59-chaos-and-raingame/01_feature_audit.md)
  - Engine module (`MPL-2.0`): [destruction_cloth_crush.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/destruction_cloth_crush.rs)
  - Crate export: [lib.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-physics/src/lib.rs)
- **Verification Gates:**
  - `cargo test -p foreplay-physics` (>= 15 dedicated unit tests covering all 5 subsystems + invariants)
  - `cargo clippy -p foreplay-physics --all-targets -- -D warnings` (0 warnings, 0 `unsafe`, 0 `todo!()`)
