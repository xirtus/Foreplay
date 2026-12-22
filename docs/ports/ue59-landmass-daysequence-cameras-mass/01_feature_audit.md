# UE 5.9 `Landmass`, `DaySequence`, `GameplayCameras`, `MassEntity` & `SignificanceManager` — Stage A Feature Audit & Stage C Clean-Room Architecture Mapping

> **Port Target:** Foreplay Rust Game Engine (`/Users/xmacbookm5/Projects/sexlife/Foreplay`, `crates/foreplay-core`)  
> **Track / Roadmap Scope:** Track 19B (`Items #065–#068`, `#078`, `#085–#088`; canonical roadmap entries `#054` Landmass, `#078` GameplayCameras, `#085` MassEntity, `#086` SignificanceManager, `#090` DaySequence in [03_300_gaps_and_moonshots_roadmap.md](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/docs/ports/03_300_gaps_and_moonshots_roadmap.md))  
> **Audited UE 5.9 Sources (Read-Only on Disk; zero `.uasset` / `.cpp` / `.h` proprietary code copied):**
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/Landmass/`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Experimental/DaySequence/`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Cameras/GameplayCameras/`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Source/Runtime/MassEntity/`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Runtime/MassGameplay/Source/MassLOD/`
> - `/Users/Shared/Epic Games/UE_5.9/Engine/Plugins/Runtime/SignificanceManager/`
> **Stage C Clean-Room Module (`MPL-2.0`):** [ue59_world_cameras_mass.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/ue59_world_cameras_mass.rs)

---

## 1. Executive Summary & Subsystem Matrix

Unreal Engine 5.9 provides four foundational world-shaping, environmental sequencing, composable camera evaluation, and crowd-scaling runtime systems. Direct inspection of the UE 5.9 headers and `.cpp` implementations on disk establishes their exact internal math, data layouts, and production bottlenecks—all of which Foreplay resolves cleanly in zero-`unsafe`, deterministic, `MPL-2.0` Rust without `UObject` / editor-only lock-in:

| UE 5.9 Subsystem | Audited Upstream Headers & Sources | Key Upstream Classes / Structs | Observed UE 5.9 Coupling / Gaps | Foreplay Clean-Room Types (`ue59_world_cameras_mass.rs`) |
|---|---|---|---|---|
| **`Landmass`** (`Experimental/Landmass`) | `TerrainCarvingSettings.h`, `FalloffSettings.h`, `BrushEffectsList.h`, `LandmassActor.h`, `LandmassManagerBase.{h,cpp}`, `LandmassErosionBrushBase.h` | `ALandmassActor`, `ALandmassManagerBase`, `FBrushDataTree`, `EBrushBlendType`, `FLandmassTerrainCarvingSettings`, `FLandmassFalloffSettings`, `FLandmassBrushEffectsList`, `FBrushEffectTerracing`, `FBrushEffectCurlNoise` | **Editor-only** (`IsEditorOnly() == true` on `ALandmassActor` & `ALandmassManagerBase`); spline falloff & Jump-Flood 2D SDF live in `.uasset` materials/RTs; zero runtime/headless CPU heightfield API | `LandmassBrushBlendMode`, `LandmassFalloffCurve`, `LandmassTerraceSettings`, `LandmassCurlSettings`, `LandmassSplineBrush`, `LandmassHeightfieldCompositor` |
| **`DaySequence`** (`Experimental/DaySequence`) | `DaySequence.h`, `DaySequenceActor.h`, `DaySequenceTime.h`, `DaySequenceCollectionAsset.h`, `DaySequenceModifierVolume.h`, `DaySequenceModifierComponent.{h,cpp}`, `DaySequenceStaticTime.{h,cpp}`, `DaySequenceDirector.h`, `SunPositionSequence.cpp` | `UDaySequence`, `ADaySequenceActor`, `ADaySequenceModifierVolume`, `UDaySequenceModifierComponent`, `EDaySequenceModifierMode`, `EDayNightCycleMode`, `UE::DaySequence::FStaticTimeManager`, `UDaySequenceDirector`, `FSunPositionSequence` | Smooth volume blending forces expensive per-tick MovieScene root rebuilds (`bSmoothBlending`); volume SDF fade is strictly linear (`Clamp(-Distance / BlendAmount, 0, 1)`); tightly bound to `APlayerController::PlayerCameraManager` | `DaySequenceInterpMode`, `DaySequenceKeyframe`, `DaySequenceCurveTrack`, `DaySequenceVolumeShape`, `DaySequenceModifierVolume`, `DaySequenceSample`, `DaySequenceDirector` |
| **`GameplayCameras`** (`Cameras/GameplayCameras`) | `CameraPose.h`, `CameraRigAsset.h`, `CameraEvaluationContext.h`, `BlendStackCameraNode.h`, `SmoothBlendCameraNode.{h,cpp}`, `BaseFramingCameraNode.{h,cpp}`, `CameraFramingZone.h`, `CollisionPushCameraNode.{h,cpp}`, `PerlinNoise.{h,cpp}`, `CriticalDamper.{h,cpp}`, `PriorityQueueCameraDirector.h` | `UCameraRigAsset`, `FCameraEvaluationContext`, `FCameraPose`, `UBlendStackCameraNode`, `USmoothBlendCameraNode`, `UBaseFramingCameraNode`, `FCameraFramingZone`, `FCriticalDamper`, `UE::Cameras::FPerlinNoise`, `UCollisionPushCameraNode`, `UPriorityQueueCameraDirector` | `FPerlinNoise` uses non-deterministic `FMath::FRandRange` and can drift under large `DeltaTime` steps; `FCollisionPushCameraNodeEvaluator` resets push/pull interpolator state every tick; deadzone framing coupled to `UWorld` / `APlayerController` | `GameplayCameraPose`, `CameraBlendMode`, `CameraDeadzoneFramer`, `TraumaPerlinShake`, `GameplayCameraStack` |
| **`MassEntity` + `SignificanceManager`** (`Runtime/MassEntity`, `MassLOD`, `SignificanceManager`) | `MassArchetypeData.{h,cpp}`, `MassEntityManagerStorage.h`, `MassEntityTypes.h`, `MassEntityQuery.h`, `MassEntitySettings.h`, `MassLODTypes.h`, `MassLODCalculator.h`, `MassLODTickRateController.h`, `SignificanceManager.{h,cpp}`, `OrderedBudget.h` | `FMassArchetypeChunk`, `FMassArchetypeData`, `FConcurrentEntityStorage`, `FMassEntityQuery`, `TMassLODCalculator`, `TMassLODTickRateController`, `USignificanceManager`, `FManagedObjectInfo`, `FOrderedBudget` | `USignificanceManager` heap-allocates `FManagedObjectInfo` per `UObject*` without native bucketed tick scheduling or strict slot caps; `TMassLODCalculator` uses coarse distance-histogram approximations (`MaxBucketsPerLOD = 250`) rather than unified weighted scoring | `MassSoaChunk`, `MassChunkArchetype`, `MassChunkLocation`, `SignificanceBucket`, `SignificanceBudgetCaps`, `SignificanceEntry`, `SignificanceBudgetScheduler` |

---

## 2. Stage A Audit — Pillar 1: UE 5.9 `Landmass` Non-Destructive Spline Terrain Brushes

### 2.1 Audited Upstream C++ Classes & Pipeline
1. **Layer Blend & Brush Settings (`Landmass/Source/Runtime/Public/`):**
   - `EBrushBlendType` (`TerrainCarvingSettings.h:13-23`) and `EBrushBlendMode` (`LandmassActor.h:19-25`) define four non-destructive heightmap blend operations: `AlphaBlend` (raises & lowers), `Min` (lowers only, e.g. carving roads/riverbeds), `Max` (raises only, e.g. ridges/plateaus), and `Additive` (adds signed displacement relative to `Z = 0`).
   - `FLandmassTerrainCarvingSettings` (`TerrainCarvingSettings.h:26-46`) composes `BlendMode`, `bInvertShape`, `FLandmassFalloffSettings` (`FalloffMode::{Angle, Width}`, `FalloffAngle`, `FalloffWidth`, `EdgeOffset`, `ZOffset`), `FLandmassBrushEffectsList`, and `int32 Priority`.
   - `FLandmassBrushEffectsList` (`BrushEffectsList.h:161-179`) stacks modular modifiers: `FBrushEffectBlurring`, `FBrushEffectCurlNoise` (`Curl1Amount`, `Curl2Amount`, `Curl1Tiling = 16.0`, `Curl2Tiling = 3.0`), `FBrushEffectCurves`, `FBrushEffectDisplacement`, `FBrushEffectSmoothBlending` (`InnerSmoothDistance`, `OuterSmoothDistance`), and `FBrushEffectTerracing` (`TerraceAlpha`, `TerraceSpacing = 256.0f`, `TerraceSmoothness`, `MaskLength`, `MaskStartOffset`).
2. **Spatial Acceleration & Manager (`Landmass/Source/Editor/Public/LandmassManagerBase.h`):**
   - `ALandmassManagerBase : public ALandscapeBlueprintBrushBase` maintains an ordered brush array (`LandmassBrushes`) and a quadtree (`TArray<FBrushDataTree> BrushNodeData` up to `BrushTreeDepth <= 4` in `LandmassManagerBase.cpp:88`) tracking bounding extents (`FVector4 NodeExtents`) for dirty-region invalidation (`GetActorsWithinModifiedNodes`).
   - `Content/DistanceFields/` implements Jump-Flooding (`JumpFlood_Component2D.uasset`, `M_JumpFlood_Distance_2D.uasset`) to rasterize spline distance fields on GPU render targets inside `BP_Landmass_LayerStack.uasset`.

### 2.2 Observed UE 5.9 Gaps & Foreplay Upgrades
- **Editor-Only Restriction:** Both `ALandmassActor::IsEditorOnly()` (`LandmassActor.h:41`) and `ALandmassManagerBase::IsEditorOnly()` (`LandmassManagerBase.h:68`) hardcode `true`. Landmass brushes cannot execute at runtime for dynamic road carving, procedural island generation, headless server collision grid generation, or deterministic world-seed verification.
- **Foreplay Clean-Room Upgrade (`LandmassSplineBrush`, `LandmassHeightfieldCompositor`):**
  - Pure CPU, zero-GPU-render-target deterministic evaluation over a 2D heightfield (`base_heights` preserved immutably so toggling, reordering, or modifying any spline brush recomposes cleanly from base terrain).
  - Supports open/closed 3D polylines (`[x, elevation, z]` in Y-up space), flat top core (`half_width`), smooth falloff skirts (`Cosine`, `SmoothStep`, `Linear` over `falloff_width`), stepped terracing (`LandmassTerraceSettings` with smoothstep riser transitions), deterministic multi-octave curl edge perturbation (`LandmassCurlSettings`), and AABB-culled compositing across `AlphaLerp`, `MaxRaise`, `MinCarveRoad`, and `Additive` blend modes.

---

## 3. Stage A Audit — Pillar 2: UE 5.9 `DaySequence` Priority-Layered Time-of-Day & Local Volumes

### 3.1 Audited Upstream C++ Classes & Pipeline
1. **Cyclic Time-of-Day Sequencing (`DaySequence/Public/`):**
   - `UDaySequence` (`DaySequence.h:18-131`) wraps a `UMovieScene` sequence normalized over `[0, 1]` and mapped to `ADaySequenceActor::DayLength` (hours, via `FDaySequenceTime` in `DaySequenceTime.h:9-50`).
   - `UDaySequenceCollectionAsset` (`DaySequenceCollectionAsset.h:47-64`) mixes keyframed `FDaySequenceCollectionEntry` assets (with `BiasOffset` and `FDaySequenceConditionSet`) and procedural `FProceduralDaySequence` generators (`FSunAngleSequence`, `FSunPositionSequence` in `SunPositionSequence.cpp:36-210` computing Julian day solar declination, atmospheric refraction, elevation, and azimuth).
   - `UDaySequenceDirector` (`DaySequenceDirector.h:20-103`) binds sequence evaluation contexts to world objects, and `UDaySequenceCameraModifier` (`DaySequenceCameraModifier.h:54-78`) routes sequence-driven post-process exposure/fog/grading parameters into the camera pipeline.
2. **Local Volume Overrides & Static Time Blending (`DaySequenceModifierComponent.{h,cpp}`, `DaySequenceStaticTime.{h,cpp}`):**
   - `ADaySequenceModifierVolume` (`DaySequenceModifierVolume.h:21-91`) attaches a `UDaySequenceModifierComponent` (`Mode = Global | Volume | Time`, `Bias`, `BlendAmount`, `BlendTime`, `BlendPolicy = Ignored | Minimum | Maximum | Override`, and `EDayNightCycleMode`).
   - `DaySequenceModifierComponent.cpp:39-95` computes exact 3D Euclidean signed distances (`ComputeBoxSignedDistance`, `ComputeSphereSignedDistance`, `ComputeCapsuleSignedDistance`) and computes `InternalBlendWeight = Clamp(-Distance / BlendAmount, 0.f, 1.f)` (`lines 1244-1254`).
   - `UE::DaySequence::FStaticTimeManager` (`DaySequenceStaticTime.cpp:78-250`) sorts active contributors by descending `Priority`, averages same-priority groups, accumulates hierarchical weights `EffectiveGroupWeight = (1.f - AccumulatedWeight) * GroupInfo.BlendWeight`, and solves circular `[-0.5D, +0.5D]` shortest-arc wraparound lerps across midnight.

### 3.2 Observed UE 5.9 Gaps & Foreplay Upgrades
- **Expensive Root Sequence Re-Evaluation:** `DaySequenceModifierComponent.h:373-379` documents that smooth volume blending (`bSmoothBlending` / `bForceSmoothBlending`) forces full Sequencer evaluation every frame (`"Note: Can be very expensive."`), while `UDaySequenceCollectionAsset` (`DaySequenceCollectionAsset.h:59-63`) carries a `TODO` for baking sequences into a unified runtime evaluator.
- **Linear-Only Volume Boundary Falloff:** `DaySequenceModifierComponent.cpp:1247` uses a linear ramp `Clamp(-Distance / BlendAmount, 0, 1)`, causing derivative kinks (`C0` slope discontinuity) as the camera crosses volume walls.
- **Foreplay Clean-Room Upgrade (`DaySequenceCurveTrack`, `DaySequenceModifierVolume`, `DaySequenceDirector`):**
  - Lock-free periodic 24-hour keyframe tracks (`Linear` or `CubicSmooth`) guaranteeing exact `eval(0.0) == eval(24.0)` wraparound continuity across midnight.
  - Exact Box/Sphere SDF modifier volumes with C1-continuous `smoothstep` boundary blending over `blend_distance`, sorted deterministically by `priority` (plus `user_weight` and optional `time_override_hours` for fixed midnight/eclipse pockets), automatically restoring outdoor time-of-day curves upon exit.

---

## 4. Stage A Audit — Pillar 3: UE 5.9 `GameplayCameras` Composable Blend-Stack

### 4.1 Audited Upstream C++ Classes & Pipeline
1. **Evaluation Context, Pose & Blend Stack (`GameplayCameras/Public/Core/`):**
   - `FCameraPose` (`CameraPose.h:103-386`) stores camera transform (`Location`, `Rotation`), `TargetDistance`, `FieldOfView`, `FocalLength`, sensor/lens metadata, and `FCameraPoseFlags` per-field dirty tracking, with `LerpAll` / `LerpChanged`.
   - `UCameraRigAsset` (`CameraRigAsset.h:58-204`) owns a root `UCameraNode` graph plus `EnterTransitions` / `ExitTransitions`.
   - `FCameraEvaluationContext` (`CameraEvaluationContext.h:68-242`) provides runtime context (`InitialResult`, `DirectorEvaluator`, child contexts), while `UPriorityQueueCameraDirector` (`PriorityQueueCameraDirector.h:16-92`) selects active contexts by priority.
   - `UBlendStackCameraNode` (`BlendStackCameraNode.h:47-85`) supports `IsolatedTransient` (evaluate rigs independently, blend, and pop completely covered lower entries) and `AdditivePersistent` stacks.
   - `USmoothBlendCameraNode` (`SmoothBlendCameraNode.h:14-41`, `.cpp:23-41`) implements `SmoothStep` and `SmootherStep` blend curves; `UCriticalDamperValueInterpolator` + `FCriticalDamper` (`CriticalDamper.cpp:216-249`) implement exact closed-form critically damped spring-mass tracking (`x'' + 2*w0*x' + w0^2*x = -w0^2*Dv*t`) with `1e-5` stabilization clamping.
2. **Framing Deadzones, Perlin Shake & Collision Push (`Nodes/Framing/`, `Nodes/Shakes/`, `Nodes/Collision/`):**
   - `UBaseFramingCameraNode` / `FBaseFramingCameraNodeEvaluator` (`BaseFramingCameraNode.h:25-361`, `.cpp:180-361`) divides normalized `[0, 1]` screen space into `DeadZone` (free roaming, zero reframe), `SoftZone` (`FCriticalDamper` reframing with `ReengageTime` / `DisengageTime` hysteresis), and `HardZone` (immediate clamp to `SoftZone` boundary), specialized by `UDollyFramingCameraNode` and `UPanningFramingCameraNode`.
   - `FPerlinNoise` (`PerlinNoise.h:43-105`, `.cpp:47-180`) evaluates up to `MAX_OCTAVES = 4` cubic Hermite 1D Perlin splines (`Lacunarity = 2.0`, `OctaveGain = 0.5`) driving `UPerlinNoiseLocationShakeCameraNode` and `UPerlinNoiseRotationShakeCameraNode`.
   - `UCollisionPushCameraNode` / `FCollisionPushCameraNodeEvaluator` (`CollisionPushCameraNode.h:70-227`, `.cpp:376-435`) traces a sphere from `SafePosition` (`Pivot` / `Pawn`) to the camera pose and pulls inward using separate `PushInterpolator` (fast-in) and `PullInterpolator` (slow-out).

### 4.2 Observed UE 5.9 Bugs/Gaps & Foreplay Upgrades
1. **Non-Deterministic Perlin Shake & `DeltaTime` Interval Skipping:** `FPerlinNoise::Initialize` and `GenerateValue` (`PerlinNoise.cpp:55-58, 153`) draw from global `FMath::FRandRange(-1.f, 1.f)` and only advance a single interval per call (`lines 146-148`), breaking replay/rollback determinism and distorting shake spectra on frame-time spikes.
2. **Per-Tick Collision Interpolator Reset:** `FCollisionPushCameraNodeEvaluator::UpdatePushFactor` (`CollisionPushCameraNode.cpp:415, 419`) calls `Reset(LastDampedPushFactor, CurrentPushFactor)` on every tick, discarding spring velocity across consecutive frames.
3. **Foreplay Clean-Room Upgrade (`GameplayCameraPose`, `CameraBlendMode`, `CameraDeadzoneFramer`, `TraumaPerlinShake`, `GameplayCameraStack`):**
   - Weighted transition blend stack supporting `SmoothStep`, `CubicInOut`, and `SpringDamped` (critically damped analytical approach), pruning superseded lower rigs once top weight reaches `1.0`.
   - Screen-space `CameraDeadzoneFramer` yielding exact `Vec2::ZERO` correction inside the deadzone box (zero micro-jitter), critically damped reframing inside the soft zone, and immediate clamping beyond the soft zone.
   - Stateless SplitMix64-seeded multi-octave 1D cubic Hermite `TraumaPerlinShake` (`trauma^2` scaling + linear decay, arbitrary `dt` invariant).
   - FOV-preserving sphere-cast occlusion pull-in with asymmetric fast-in / slow-out recovery (`push_rate` vs `pull_rate`) that keeps `fov_deg` invariant during wall pull-in.

---

## 5. Stage A Audit — Pillar 4: UE 5.9 `MassEntity` SoA Chunks & `SignificanceManager` Budgeted Scheduler

### 5.1 Audited Upstream C++ Classes & Pipeline
1. **`MassEntity` Cache-Aligned Archetype Chunks (`Source/Runtime/MassEntity/`):**
   - `FMassArchetypeChunk` (`MassArchetypeData.h:169-418`) packs an `EntityList` (`FMassEntityHandle*`) and typed SoA fragment arrays inside a contiguous `RawMemory` block (`ChunkMemorySize` clamped `[1 KiB, 512 KiB]` in `MassArchetypeData.cpp:21-32`, configured in `UMassEntitySettings` `MassEntitySettings.h:93`), with `SerialModificationNumber` tracking and lock-free `ActiveContentionMask` CAS bitmasks (`TryAcquireContention`, `ReleaseContention`).
   - `FMassArchetypeData::ConfigureFragments` (`MassArchetypeData.cpp:324-360`) lays out sorted fragment types into contiguous SoA slices per chunk; `FConcurrentEntityStorage` (`MassEntityManagerStorage.h:206-285`) allocates paged `65536`-entity handles with 30-bit generation IDs; `FMassEntityQuery` (`MassEntityQuery.h:51-127`) iterates chunks via `ForEachEntityChunk` / `ParallelForEachEntityChunk`.
2. **`MassLOD` & `SignificanceManager` (`Plugins/Runtime/MassGameplay/Source/MassLOD/`, `Plugins/Runtime/SignificanceManager/`):**
   - `EMassLOD::{High, Medium, Low, Off}` (`MassLODTypes.h:39-49`) and `TMassLODCalculator` (`MassLODCalculator.h:17-102`) bin agents across distance/frustum histograms (`MaxBucketsPerLOD = 250`) and run `AdjustDistancesFromCount()` to approximate per-LOD caps.
   - `TMassLODTickRateController` (`MassLODTickRateController.h:17-175`) tracks `TickRates[EMassLOD::Max]` per chunk via `FMassVariableTickChunkFragment`.
   - `USignificanceManager` (`SignificanceManager.h:31-211`, `.cpp:203-524`) evaluates `SignificanceFunction` across viewpoints via `ParallelFor` and sorts `TArray<FManagedObjectInfo*>` by tag; `FOrderedBudget` (`OrderedBudget.h:9-90`) parses budget specifications (e.g. `"0,2,3,5"`) into index-to-LOD lookup tables.

### 5.2 Observed UE 5.9 Gaps & Foreplay Upgrades
1. **Heap-Per-Actor Overhead & Decoupled Tick Caps:** `USignificanceManager::RegisterObject` (`SignificanceManager.cpp:205`) performs `new FManagedObjectInfo` per managed object, relies on polymorphic `TFunction` virtual/indirect dispatch, and omits built-in frame-budgeted tick-rate assignment (`FOrderedBudget` is a disconnected string parser).
2. **Coarse Histogram Caps vs. Unified Weighted Priority:** `TMassLODCalculator::AdjustDistancesFromCount` cannot directly rank mixed-importance entities (e.g., an elite boss at 60 m vs. 500 ambient civilians at 15 m) under strict per-bucket CPU slot ceilings, and `TMassLODTickRateController` (`MassLODTickRateController.h:138-145`) carries an open `@todo` for deterministic tick spreading.
3. **Foreplay Clean-Room Upgrade (`MassSoaChunk`, `MassChunkArchetype`, `SignificanceEntry`, `SignificanceBudgetScheduler`):**
   - Cache-aligned fixed-capacity SoA chunks (`positions: Vec<[f32; 3]>`, `velocities: Vec<[f32; 3]>`, `lods: Vec<u8>`, `entity_ids: Vec<u64>`) sized within `< 64 KiB` L1/L2 cache lines (`MASS_CHUNK_DEFAULT_CAPACITY = 1024`, ~33 KiB/chunk), supporting `O(1)` swap-remove and contiguous SIMD-friendly slice batch integration.
   - Unified `SignificanceBudgetScheduler` scoring every entity deterministically via `weight / (1.0 + dist_sq) * frustum_boost`, sorting `(score desc, entity_id asc)`, and enforcing **strict hard per-bucket slot caps** (`Bucket0_120Hz = 16`, `Bucket1_30Hz = 64`, `Bucket2_10Hz = 256`, remainder `Bucket3_Frozen`) that sync straight back into `MassSoaChunk::lods` so frame CPU time remains strictly bounded even when 10,000+ NPCs rush the camera.

---

## 6. Clean-Room Implementation Verification Targets

All Stage C types reside in [ue59_world_cameras_mass.rs](file:///Users/xmacbookm5/Projects/sexlife/Foreplay/crates/foreplay-core/src/ue59_world_cameras_mass.rs) (`MPL-2.0`, zero `unsafe`, zero `todo!()`) with >= 14 unit tests covering:
1. `LandmassSplineBrush` `MinCarveRoad` / `MaxRaise` / `AlphaLerp` / `Additive` non-destructive layer ordering, closed plateau terracing, and curl noise edge perturbation.
2. `DaySequenceDirector` exact 24-hour cyclic wrap continuity (`eval(0.0) == eval(24.0)`), smoothstep `DaySequenceModifierVolume` cave/storm override fading, priority ordering, and outdoor restoration upon exit.
3. `GameplayCameraStack` weighted transitions (`SmoothStep`, `CubicInOut`, `SpringDamped`), zero-jitter screen-space `CameraDeadzoneFramer`, deterministic multi-octave `TraumaPerlinShake`, and FOV-preserving fast-in / slow-out sphere-cast occlusion pull-in.
4. `MassSoaChunk` cache-friendly chunking (< 64 KiB) + `SignificanceBudgetScheduler` strict hard bucket caps (`16 / 64 / 256 / remainder`) under 1,000+ entity overload, frustum priority boosts, and chunk LOD synchronization.
