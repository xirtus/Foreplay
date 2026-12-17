# Domain 1 — Locomotion, Traversal, First-Person & Physics

**Status:** research only (2026-12-15). Hyper is a design specification and data-schema source (AGENTS.md §4); this report changes no code, source assets or the port archive. `parity.json` totals: 93 rows `partial`, 0 `equivalent`. `HYPER_SPEC.md` is empty, there is no `foreplay-sim` crate, and `oracle-evidence.md` records no Windows run; the plan in `schema-first-porting.md` is ahead of implementation.

## 1. Scope and evidence

Rows (`docs/ports/hyper-gamedev-suite/parity.json`, `domain == 1`):

| Row | Name | Demonstrated | Remaining (verbatim) |
| :--- | :--- | :--- | :--- |
| 1 | Locomotion | Capsule walk, climb, vault, mantle, cable; walk `training` | Transition and collision comparison on every obstacle |
| 2 | FirstPerson | Switch perspective/shoulders at station; walk `perspective` | Compare authored camera effects and transition timing |
| 3 | HyperFPS | Local first-person body and shared shadow (`body_view::mounted_body_view_both_profiles`) | Weapon-specific rig behaviors and authored camera shake |
| 4 | SwimmingSystem | Pool entry, dive, oxygen, sprint-swim, ramp exit (`mounted_pool_crossing_and_exposure`) | Swimming pose, buoyancy and fluid reference traces |
| 5 | Ragdoll | Toggle and persisted state on mounted animal (`social::mounted_ragdoll_toggle_and_save`) | Constraint comparison and other characters |
| 6 | MountSystem | Wayfarer mount/ride/dismount using mounted animal rig; walk `trail` | Supplied Core callbacks are abstract; no concrete rideable actor recovered |
| 7 | Teleport | Map destinations bind numbered starts without moving anchors (`travel::fast_travel_resolves...`) | Other teleport modes, followers and asynchronous transitions |

Sources consulted: read-only project at `.../FabLibrary/Hyper GameDev Suite - Core (GDS-C) V5-6c97ce58` (`Content/Hyper/{Locomotion,FirstPerson,SwimmingSystem,Ragdoll,Teleport}`, `Content/Hyper/Core/{Locomotion,FirstPerson,SwimmingSystem,Ragdoll,MountSystem}`, `Plugins/HyperFPS`); archive `port_mounts/port-archives/hyper-gamedev-suite` (`reference/index.sqlite`, `motion/*.json`, `.fpclip`). Archive file counts (match audit): Locomotion 22 core + 3,500 feature; FirstPerson 7 + 31; Swimming 1 + 9; Ragdoll 3 + 21; MountSystem 3; Teleport 3; HyperFPS 152 files incl. 90 code rows (991,895 bytes in index; 1.2 GB PDB tree per `01_feature_audit.md` §2). Receipts/docs: `locomotion.md`, `swimming.md`, `scope.md`, `sliding.json`, `catch.json`, `roll.json`, `motion-mount.md`, `checkpoints.md`, `01_feature_audit.md` §4/§6/§7. Scripts: `ue_hyper_{slide,catch,roll,swimming}.py`, `ue_cook_motion.py`, `ue_motion_mount.py`, `ue_actor_mount.py`. HyperFPS evidence: `HyperFPSComponent.h`, `HyperFPSTypes.h`, `HyperFPSMotionSettings.h`, `HyperFPSProfiles.h`, `HyperFPSMotionResponse.h`, `Private/Animation/HyperFPSArmSolver.h`, `Docs/{Integration,Motion,ValidationReport}.md`.

Evidence limits (from the receipts): the UE reader uses verified private properties, pin links, class defaults and source animation indices; it does not recover Blueprint node bodies or use a vendor executable. Names below come from archive export tables, not full graph decompilation.

## 2. How the Hyper systems work

### 2.1 Locomotion (row 1)

Class chain: `AC_CH_Extended_Movement_Abstract` (interface) → `AC_CH_Extended_Movement_Shared` (camera, sprint stamina, FP/TP switch) → `AC_CH_Extended_Mover` (GASP/Mover 2.0). Abstract exports include `Try Dodge`, `Is Dodge Enabled`, `On Movement Mode Changed`, `Jump Start/Stop`, `Set Movement Blocker`, `Montage Finished/Interrupted`, `On Landed`, `TraversalStarted` and `OnRep_*` callbacks; Shared adds `Handle Sprint Stamina`, `Switch To First Person Camera Mode`, `Camera Fade`, `Set Active Movement Mode`; the mover adds `ProduceInput`, `OnPreSimulateTick`, `Update FloorValues`, `Calculate Dodge Direction`, `Initialize Dodge`, `GetTraversalCheckInputs`, `Update Sprint From Forward Input`, `Get_MovementDirectionFromThresholds`. Datamodel enums/structs: `E_Gait`, `E_Camera_Mode`, `E_Character_Orientation`, `E_Grounded_MovementModes`, `S_OrientationIntentOverride`. Audit lists walk/jog/sprint/crouch/dodge/jump/traverse/mantle/jetpack/strafe/twin-stick. Only slide, catch and roll have concrete receipts:

* **Slide** (`sliding.json`): `accel[2]`, `angle[2]`, `boost`, `brake[2]`, enter/loop/exit/`crouch` clips (8 clips, 2 transition graphs, 63 links, 5 packages). Entry = crouch tag + planar speed strictly above threshold + stamina admission; exit on release or at/below lower threshold; one-time stamina debit in `OnMovementModeChanged`. Rust reuses the vault retargeter (wider pelvis allowance); host owns root displacement. Directional floor sample, steering interpolation and capsule integration are approximations; it "does not implement the entire motion-matching database."
* **Catch** (`catch.json`): `{version, half 0.86, lift 0.5, radius 0.3, reach 0.75}`. `AC_CH_Extended_Mover.Jump/Traverse` route into traversal; `GetTraversalCheckInputs` chooses the in-air branch via `E_MovementMode`; `AC_TraversalLogic.TryTraversalAction` passes a capsule hit to the ledge tracer, then verifies width, depth, direction, floor and clearance. Only the descending arc is implemented; no montage chooser, no hanging from moving objects.
* **Roll** (`roll.json`): `A_Mover_DodgeRoll` (id 4015, 0.8667 s, 88 joints), `delay 0.1`, `threshold 0.1`. Direction = camera-relative input above 0.1, else actor forward; locked for 0.1 s; 120 Hz root-motion steps through collision; root-locked pose. First person rejects dodge. Shared-key precedence is Foreplay's.

Replay state: slide phase/progress, roll `{ticks, yaw}` + profile signature, vault/mantle; checkpoints restore and reject stale signatures (`locomotion.md`, `checkpoints.md`). **Conflict:** `expedition.rs::HZ = 120` and 120 Hz tapes vs the 60 Hz controller/3,600-tick gate in `01_feature_audit.md` §6/§7 B3.

### 2.2 FirstPerson (row 2)

`AC_CH_FirstPersonCamera` exports `ReceiveTick`, `Camera Rotation Tick`, `Perform Visiblity Updates`, `On Visual Override Updated`, `Camera Mode Changed`. `AC_CH_FirstPerson_EquipmentHandler_Abstract` is an empty interface in this snapshot. `AC_CH_Extended_Movement_Shared` owns the switch timeline (`Zoom In/Out`, `Rear Camera`, `Switch To First Person Camera Mode`, `Camera Movement Sway`, FOV init) and `Set Orientation And Camera Mode`. First person is therefore camera/presentation state reading the same movement state, not a parallel mover; body/equipment visibility changes with mode. Rust currently verifies the placed `BP_Example_CameraMode` switch (package 1683/export 32, `CameraMode = E_Camera_Mode::NewEnumerator4`) and a perspective tour (`hyper_play/navigation/perspective.rs`). Authored camera effects, shoulder timing, fade duration and sway curves are unspecified/uncompared.

### 2.3 HyperFPS (row 3)

C++ plugin (59 cpp files; 90 code rows). Its docs state inventory, ammo, damage, firing, equipment, locomotion and camera stay with the host; HyperFPS owns FP pose, IK and motion. Component API: `GetFPSEquipment`, `GetFPSInput`, `RefreshEquipment`, `ApplyEquipmentData`, `SetInput`, `NotifyShot`, `NotifyLanding`, `PlayAction`/`StopAction`, `Simulate(DeltaTime)`, `GetAimAmount`, `GetCameraOffset`, `SetFirstPersonPresentationEnabled`; events `ActionStarted/Ended/Event`.
* Input schema `FHyperFPSInputState`: `Velocity`, `bGrounded`, `bAiming`, `bSprinting`, `bCrouching`, `Lean`, `bUseViewOverride`+`ViewWorld`, `PresentationWeight`, `ExternalPoseWeight`, `PrimaryHandWeight`, `SupportHandWeight` — presentation inputs, not movement truth.
* Motion schema (`FHyperFPSMotionSettings`/`FHyperFPSMotionProfile`): field-level controls for look/movement sway, aimed sway scale, shot strength/recovery, native layer coefficients (frequency, damping, target response, amplitude, max offset, aimed scale), reference speeds 450/650 cm/s, stride 360/440, blend times 0.15/0.2, cycle clips, cycle strength/ADS scale, additive bob, breathing, ADS in/out 0.25 s, eye distances 12/30, max translation/rotation 30/60; item profiles add grips, sight anchor, action keys/markers/priority, recoil pattern and camera scales; rig profiles add arm bone names, elbow directions, hand corrections and poses.
* `FHyperFPSMotionResponse` is a spring/damper; `HyperFPSArmSolver::SolveArm` is two-bone. Its validation report documents a 131-test run plus targeted suites (30/60/120/144 Hz frame partition, spring convergence, sight alignment, arm reach/stretch, montage lifecycle). No typed Rust schema or GDS-C profile export exists.

### 2.4 SwimmingSystem (row 4)

`AC_CH_Swimming_Abstract` (`Is In Water`/`Is Underwater` events, animation driver vars) → `AC_CH_Swimming` (overlap checks, enter/exit, vertical move, dive, sprint-swim, underwater timer, rotation, particles/sound, die-in-water) → `AC_CH_Swimming_Mover` (`AddMovementModeFromClass` modes) and `AC_CH_Swimming_CMC`. Transitions `BP_MovementTransition_ToSwimming/FromSwimming` (`Evaluate`).
* Inputs `IA_Dive`, `IA_SwimVerticalUp/Down`, `IA_Sprint`, `IA_MoveForward`.
* Water is a `PhysicsVolume` tagged `Water` matched to a mesh-less `BP_HyperWater_C` actor; all four top corners must agree within 0.01 m or the pool is rejected, and ambiguous/non-upright volumes error. Only upright paired box volumes are supported (mounted footprint 11 × 12.5 m, 5 m deep); outside it the coastal waterline applies.
* Oxygen 100 start, drain 4/s underwater, regen 30/s in air; Energy affected at low oxygen (10); empty oxygen pulses 4 health/s until recovery (≈3.8 health/s at starting regen). `swimming.rs` runs a 1,676-tick entry/dive/resurface/sprint/ramp tape plus underwater save/restore and depletion/recovery checks. Open: swim pose, buoyancy/fluid traces, camera/particles/AI/network, and CMC-vs-Mover differences.

### 2.5 Ragdoll (row 5)

Abstract `AC_CH_Ragdoll_Abstract`: `Server To Ragdoll`, `Server_Try Stand Up From Ragdoll`, `To Animation`, `Ragdoll Started`, `Ragdoll Freezed`, `Snapshot Saved`, `To Animation Final`, `OnRep_Is Ragdolling`, `OnRep_Use Ragdoll Snapshot`. Concrete `AC_CH_Ragdoll`: `Initialize Physics Setup`, `Initialize Ragdoll Settings`, `To Ragdoll`, `Freeze Ragdoll`, `Reset Physics`, `Save Pose Snapshot Ragdoll`, `Update Capsule Location When Ragdolling`, `Set Getup Capsule Orientation`, `Calculate Rotation`, `Set Is Character Laying On Back`, `Should Component Be Saved`, getup indicator, `Save/Load`, `IA_GetupFromRagdoll`. `AC_CH_Ragdoll_Mover` only disables movement. Verified mounted behavior is narrow: toggle plus persisted journal `ragdoll_age` 0–360 with save rules. Constraint comparison, get-up blending, capsule tracking, other characters and physical configuration are not recovered.

### 2.6 MountSystem (row 6)

Supplied Core is an abstract interface only: `AC_PC_Mounting_Abstract` (`Server_Try Mount/Dismount`, `Can Pawn Be Mounted`, `Mounting/Dismounting Finished`), `AC_PS_Mounting_Listener_Abstract` (`Is Mounted`), `BML_MountSystem` lookup macros. `scope.md` verified both predicates have an unconnected `false` return; no mount input action, no matching table, and among 10,445 actors/71 maps only a static horse statue. No concrete rideable actor exists in the supplied showcase. The working `--wayfarer` steed is original Foreplay work (dry-ground/overhead/turn checks, 48-tick transfers, local state, exhibit mesh/skeleton, procedural tack and hoof/rider IK); it is not Hyper parity.

### 2.7 Teleport (row 7)

`AC_PC_Teleport` derives from `AC_PC_Teleport_Abstract`; exports `Listen To Travel`, `On Event`, `Wait For Valid Ground`, `Can Location Be Teleported On`. Destination actors: `BP_Teleport_Location`, `BP_TeleportToActor_Base`; map destinations bind numbered actor imports without moving start anchors. Rust: `hyper/travel.rs` resolves `BP_Teleport_Location_C` by map id and rejects changed GUIDs; `expedition::teleport` snaps to dry ground, rejects occupied capsules, sharp ledges, active vaults and repeats within 1 s, leaving unlock/map permission to the caller. Targeted/follower/async modes and fades are untested/unspecified.

## 3. Current Foreplay coverage and what is genuinely left

| Area | Reuse (existing) | Genuine gaps |
| :--- | :--- | :--- |
| Solver | `foreplay-physics::{expedition (1,458 lines, 120 Hz, MovementTuning{3.8,6.4,30}), mover2 (3,120), traversal (500), character_controller (1,126), parkour_climb (1,799; SwimController, ClimbState, WallProbeResult), euphoria_ragdoll (1,078)}` | Not ECS-native; callback closures; no full obstacle transition/collision matrix; mode definitions split across `expedition::Mode`, `ClimbState`, `foreplay-fps::LocomotionMode` |
| Hyper campaign | `foreplay-player/src/hyper/session/{swimming,sliding,roll,catch,steed,training}.rs`; `hyper_play/{perspective,water,survival}.rs`; `hyper/{travel,social}.rs`; `hyper_actor` body view/gaits/layers/actions | Lives in `foreplay-player`, not headless; `foreplay-sim` absent; migration must not create a third live path |
| First person | `hyper_body_view.rs` mirrors `UHyperFPSComponent::UpdateFirstPersonRendering`/`RestoreFirstPersonRendering`; `foreplay-fps::first_person_scene`; `foreplay-fps::{ProceduralWeaponRig, arena_kinetic::DualRecoilRig}` | No HyperFPS schema/rig port; weapon rigs are Voyager/CoD-inspired, not Hyper parity; camera effects/timing unverified |
| Swimming | `swimming.rs` pool binding + oxygen tour; `expedition` swim hook; `SwimController` | Pose/buoyancy/fluid traces; box-only water; `foreplay-render::water` not wired to Hyper semantics |
| Ragdoll | `foreplay-physics::euphoria_ragdoll`, social toggle/save | No Hyper constraints/get-up state machine; no Rapier-body integration; not character data |
| Mount | Abstract only; Wayfarer extension | No concrete source behavior to port; cannot close row 6 on supplied data |
| Teleport | `travel.rs`, `expedition::teleport` | Targeted/async/follower modes, fades, longer cooldowns, permission policy |
| Schemas/ECS | `foreplay-ir`; `foreplay-core::{ik_motion, anim_tree, mounted_motion, locomotion_crafter}`; `foreplay-abilities::AttributeSet`; `foreplay-fps` uses `bevy_ecs` | No `HYPER_SPEC` sheets or typed locomotion/FPS schemas; no fixed-tick ECS schedule, typed events or interned action ids |

Discrepancies found: (1) audit B3 says 60 Hz/3,600 ticks = 60 s, code says 120 Hz; (2) audit claims a clean-room `HyperFPS` port in `foreplay-core::ik_motion` — only IK primitives exist, no FPS rig schema; (3) the source-backed port is in `foreplay-player/src/hyper*` while a separate movement stack lives in `foreplay-physics`, so two live sources already exist; (4) `locomotion.md`/`motion-mount.md` document host-rule approximations, not full GASP (motion corpus loaded 1,913 sequences; player uses 3 base + 28 optional clips); (5) no oracle packs.

## 4. Better ways in Rust (schema-first)

**Typed schemas → immutable handles.** Add `foreplay-ir::locomotion` and `foreplay-ir::first_person` plus text files in `templates/hyper-schema/`:

* `MovementProfile`, `SlideProfile` (`accel[2]`, `angle[2]`, `boost`, `brake[2]`, clip refs), `CatchProfile` (`half`, `lift`, `radius`, `reach`), `RollProfile`, `SwimProfile` (oxygen drain/regen, low/zero-oxygen effects, buoyancy, dive speeds, volume preconditions), `FpsMotionProfile` (1:1 fields from `FHyperFPSMotionSettings`/`FHyperFPSMotionProfile`, native layer coefficients included), `FpsRigProfile`, `FpsItemProfile`, `TeleportAnchor` (map id, actor index, GUID, arrival), `MountPoint`.
Intern IDs (`MotionProfileId(u32)`, `FpsRigId(u32)`, `TeleportAnchorId(u32)`) resolved once at load to handles; no per-tick string lookup. Include asset signatures in checkpoint identity (the roll/slide signature pattern already exists). Keep values/units explicit (cm in C++ vs m in Rust) and convert at load.

**Fine-grained ECS components, typed events.**

Components: `Capsule`, `MoveIntent`, `MoveMode`, `GroundContact`, `WaterVolume`/`SubmergedHead`, `SwimState`, `Oxygen` (or shared `AttributeSet`), `SlideState`, `RollState`, `RagdollState`, `MountedSeat`, `TeleportRequest`, `CameraMode`/`Perspective`, `MovementFlags` bitflags, `Velocity`, `StaminaBudget`.
Fixed-tick order: decode deterministic input commands → admit/transition → pure solver (`foreplay-physics`, Rapier queries) → emit typed once-per-tick events (`MoveModeChanged`, `Landed`, `WaterEntered`, `UnderwaterChanged`, `ShotFired`, `TeleportCommitted`, `RagdollStarted`, `RagdollGetupBegan`) → presentation extraction. Use interned `ActionId` instead of string tags; use `Changed<T>`/dirty flags instead of `Camera Rotation Tick`/`OnPreSimulateTick`/capsule-tick polling. No Blueprint delegate or `OnRep` mirroring.

**Composition over inheritance.**

Do not recreate `Abstract → Shared → Mover` or `Ragdoll_Abstract → Ragdoll → Ragdoll_Mover`. Compose capabilities on one character: `GroundLocomotion` + optional `Slide`, `Dodge/Roll`, `Traverse`, `Swim`, `Jetpack`, `Ragdoll`, `MountedBy`; transitions are explicit rules. First person is `FirstPersonView`/`ViewModelRig`/`Perspective` reading the same movement state. Mounting is `MountPoint`/`MountedSeat` data plus requests; the Core callbacks cannot be recovered, so record the gap rather than inventing parity.

**Concrete boundaries (reuse first).**

* `foreplay-ir`: schemas/handles/action ids (MPL-2.0).
* `foreplay-physics`: keep pure solvers/Rapier queries with `step(intent, state, tuning) -> (state, events)` APIs, no renderer/player deps; merge/demote `foreplay-fps::TacticalLocomotion` rather than adding a second solver.
* `foreplay-sim` (new, MPL-2.0, `bevy_ecs` 0.20.1 only): headless ECS components/systems/events in `movement`, `swimming`, `ragdoll`, `teleport`, `first_person_state`; reuse `foreplay-abilities::AttributeSet`, `foreplay-core` IK/motion primitives, `foreplay-physics` queries.
* `foreplay-fps`: clean-room `first_person_rig` from HyperFPS schemas, reusing spring concepts and `foreplay-core::ik_motion` two-bone solver; tests at 30/60/120/144 Hz, fixed-step integration.
* `foreplay-player`: Hyper asset/mount binding, renderer, audio, input only; migrate `hyper/session` behind spec/tests and delete the old path area by area.
* `foreplay-verifier`: replay/rollback invariants.

## 5. Moonshots and wild bets (speculative — none achieved)

1. **Learned motion operator replacing the 4.7 GB pose-search DB.** Map `(velocity, gait, terrain, history) → pose + root motion` with a distilled compact operator or manifold; train offline from licensed clips, run in Rust/WGPU, cache at tick rate.
   Measure content bytes, pose-query latency, RAM, joint-trajectory error and SSIM/FLIP vs reference clips. Risks: training-data licensing, transition quality, GPU determinism, exact-behavior parity; needs a fallback clip path.
2. **GPU-resident crowd locomotion (100–1000× throughput).** Batch capsule movement, floor sweeps and state machines in compute; CPU keeps player/save/control-plane, GPU returns reduced state with bounded readback.
   Measure characters/ms, frame time at 1k/10k/100k agents, VRAM and bitwise CPU-vs-GPU subset. Risks: cross-vendor determinism, readback latency, rollback/save design, BVH/data layout.
3. **Procedural traversal + IK with almost no animation assets.** Generalize the verified slide/roll host rules and ledge/traversal probes into parameterized vault/mantle/climb/get-up synthesis.
   Measure bytes per action, authoring hours, IK success on gap/parkour corpus, hand/foot contact error and visual review. Risks: uncanny poses, parity of authored transitions, edge cases; Track H needs oracle-approved divergence or authored clips.
4. **10–100× smaller motion data via sparse quantized deltas + streaming LODs.** Store sparse joint deltas on a shared skeleton basis (the `.fpclip`/sparse-curve direction), stream only active regions/clips, synthesize layers with procedural rigs.
   Measure bytes per character-second, peak RAM, first-frame/stream latency on low-tier hardware. Risks: decompression cost, visual popping, streaming-boundary determinism, save compatibility.
5. **Deterministic solver with GPU-accelerated queries and rollback-first snapshots.** Pure fixed-tick transitions/input commands plus asynchronously scheduled broadphase/raycast kernels.
   Measure ticks/s (10k/s target; 60/120 Hz game budget with hundreds of characters), rollback cost/frame, cross-platform replay divergence, memory/actor. Risks: float reproducibility, Rapier ordering, CPU/GPU split complexity; settle the tick rate first.
6. **Analytic swept-capsule/affordance field instead of per-actor query sets.** Per-cell height/ledge/water/cover fields sampled by movement and animation; bake offline, stream cells, derive traversal affordances from the field.
   Measure per-move query cost, memory per km², obstacle-corpus traversal success/misses, streaming latency. Risks: bake/authoring cost, moving geometry, thin-geometry edge cases (the current callback path already notes thin-detail limits).

## 6. Recommended next steps

1. **Specify before coding.** Add the seven `HYPER_SPEC` sheets: inputs/action ids, events, state/transitions, edge cases, data schemas, provenance and tick rate. Record MountSystem as "no concrete supplied behavior" (Wayfarer stays a labelled Track F/X addition), the 60 vs 120 Hz conflict, and the `.uasset`-only limits.
2. **Extract typed data, not code.** Create `templates/hyper-schema/` files for the movement/slide/catch/roll/swim/FPS/teleport schemas; source values from `Content/Hyper/Core/Locomotion/Datamodel`, receipt JSON and HyperFPS headers. Leave unknown fields absent with a reason; no invented defaults.
3. **Build the headless movement core.** Start with the best-evidenced transitions (slide/dodge/roll/catch, pool/oxygen/exit, teleport anchors, FP switch), moved from `foreplay-player/src/hyper/session/*` and backed by `foreplay-physics` solvers and typed profiles into `foreplay-sim` (or a bounded `hyper::sim`). No second live source. Add deterministic input-tape tests.
4. **Build the FP rig from the HyperFPS schema.** `foreplay-fps::first_person_rig` driven by profiles and sim movement, reusing `ik_motion`; gate on spring convergence, frame partition, shot/ADS, bone-length-preserving arm reach and rendered body checks. Weapon-specific assets remain a separate data task.
5. **Verification gates.** Headless: 3,600-tick deterministic tape at the chosen tick, bit-exact transform/velocity/mode, checkpoint/restore and stale-profile rejection, `foreplay-verifier` invariants. Source-backed: existing mounted tests/receipts stay green. Windows oracle when available (none yet): run per `oracle-runbook.md` for Locomotion (obstacle transition/collision matrix), FirstPerson (camera effects/timing), Swimming (oxygen/pose/buoyancy traces), Ragdoll (constraints/get-up), Teleport (targeted/follower/async); index in `oracle-evidence.md`. Mount is abstract-only and cannot be a gate. Record content bytes and any Track X replacement against visual/behavior checks; never call Convergence parity.
6. **Open questions.** 60 or 120 Hz for Track H? How much GASP motion matching is required for observable parity (receipts document host-rule approximations)? Which HyperFPS weapon rigs/profiles are in scope, and can their data be exported? Paired-box Hyper water (parity) or `foreplay-render::water` (Track X/F)? Which ragdoll constraints are recoverable? Is there any concrete mount source beyond the abstract Core files?
