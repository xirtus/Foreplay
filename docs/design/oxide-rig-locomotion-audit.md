# Foreplay engine-wide character rig and locomotion audit

Date: 2026-12-21. Scope: read-only source/asset audit, five parallel agents. No code or assets were changed by the audit.

## Decision summary

There is no single reusable "Oxide animation runtime" to drop into other games yet. The useful animation kernel exists, but most of it is private to the `foreplay-player` binary, and Oxide itself currently runs several different rig paths.

The most important routing correction is:

- **Do not route Andreas through the FPA `ClipBlend` / `evaluate_clip_palette` path.** On this checkout Oxide mounts the 24-joint Mixamo Andreas GLB through `oxide_mst_view/character.rs` and animates it with the rotation-retarget sampler in `oxide_mst_view/hyper_motion.rs`. The FPA `ClipBlend`, inertializer and terrain foot-IK path serves the FPA creature bodies. Its palette upload treats `SkinnedAssetKey::Andreas` as unreachable.
- **Extract that `character.rs` + `hyper_motion.rs` 24-joint path as the first library seam.** Do not copy it into Rainline and do not reuse the fixed 25-slot `OxideAnimClip` enum as the engine API.
- **Rainline is the strongest visible pilot, but not the only target.** The highest engine-wide leverage after the seam is the hydrated standard-mannequin / Locomotion Studio path, which currently synthesizes every clip procedurally for five skeleton dialects.
- **Andreas/K10 clearance is not cleanly proven.** The existing test checks a point against a hand-written rectangle, not the rendered body against the rendered truck. My pose probe found vertices inside the guard; two targeted real-mesh queries returned zero vertices within 1 cm, so the guard cannot be called a collision proof either way. Treat this as a gate to build, not a closed issue.

## Available Oxide data and runtime

`port_mounts/port-archives/hyper-mst/motion/` is git-ignored and contains:

| Data | Count | Notes |
| --- | ---: | --- |
| `.fpa` skeletal meshes | 57 | 53 FPSKIN01 (8 influences), 4 FPSKIN02 (12); 15 meshes exceed the 45k-triangle load budget and are decimated on load |
| `.fpclip` / `.fpclip.fp` clips | 1,554 | 9 referenced skeletons; paired cooked packets present |
| `.fpcurves` / `.fpcurves.fp` | 1,180 | loadable via `MountedCurves`; not used by the Oxide runtime |

`manifest.json` records 1,187 clips flagged `root_motion` and 1,180 with curves. The current Oxide runtime loads only 25 hard-coded clip slots, strips root translation from every sample, and uses authored host motion for dodge/melee instead. Clip curves, additive flags and most root-motion metadata are not consumed.

The canonical clip decoder is `foreplay_core::mounted_motion::MountedMotion` (`crates/foreplay-core/src/mounted_motion.rs`). It samples local FK poses and is explicitly not a retargeter, additive evaluator or control rig. The higher-level runtime is split:

- FPA body path: `evaluate_clip_palette`, `ClipBlend`, `BonePoseInertializer`, `apply_terrain_foot_ik` in `crates/foreplay-player/src/oxide_mst_view.rs`. Private to the main player binary.
- Island/Andreas path: `crates/foreplay-player/src/oxide_mst_view/character.rs` plus `hyper_motion.rs`. Decodes the Mixamo GLB to a 24-joint rig, retargets `M_Relaxed_*` idle/walk/run/sprint clips, advances phase from speed / stride distance, and applies a rotation palette. Also private to the main binary.

Other existing limitations found in the Oxide source:

- Several clip skeletons do not match their target rigs: only 80/134 Echo bones and 87/200 Echo-hair bones matched the 250-joint clips in the source audit; several aim/dodge clips use an 88-joint mannequin skeleton.
- The chosen `MM_Shotgun_Fire` clip is marked additive in the manifest but is played standalone.
- FPA meshes have no authored material join in the upload path (`material: None`, fallback material).
- `OxideCollisionWorld::camera_clip_dist` samples only the heightfield, not the triangle world. It can pass through rock, trunks and structures.
- `apply_terrain_foot_ik` discards the returned `clamped_reach` flag and conforms every grounded foot every frame; it is not a persistent contact latch and cannot replace Rainline's measured snow-contact authority.

## Consumers in scope

Source-classified; "live" means wired into a primary binary, not runtime-tested by this audit.

| Consumer | Current backend | Audit recommendation |
| --- | --- | --- |
| Oxide main hero/creatures | FPA path + `evaluate_clip_palette`; some GLB hero paths | Reference implementation; extract, then collapse duplication |
| Oxide island humans, incl. Andreas | GLB decode + `HyperMotion` rotation retarget + procedural fallback | First extraction seam for the 24-joint Andreas path |
| Rainline DeepPlay player | `BootRig`/`SnowPose` -> hand-written `Andreas::palette`; zero clips | Visible pilot; keep snow contact authority |
| Hydrated standard-mannequin stage / Locomotion Studio | `LocomotionClipCrafter::synthesize_clip`, retarget/warpers, five rig dialects | Highest engine-wide leverage after extraction; preserve studio controls |
| Voyager FPS character bank | Own skeleton + `VoyagerMotionBank`, 15 slots, additive montages | Best later validation of a generic evaluator |
| HyperActor (Track H, Fernbank) | Full `MountedMotion` clip/layer stack and root-motion state machine | Share primitives; **do not replace clips or parity state** |
| Fernbank humanoid/wolf enemies | HyperActor for humanoids; procedural box/wolf fallback | Medium-priority migration after seam |
| Showcase actors | GLB rotation clips + procedural stride/guard fallback | Low-risk GLB-to-shared adapter test |
| Portable Persona full body | `PoseClip` GLB sampler, own clock/blend | Migrate only base skeleton sampler; keep face, morphs, garment, tissue |
| Fantasia traveler, Cliff Courier, FluidFlux, Athenaion | Local GLB/procedural rigs | Later portability/low-priority unless a specific game needs it |
| Persona facial RigLogic, cloth, ragdolls, vehicle/camera/weapon rigs | Specialist solvers | **Do not migrate** to character clip clips; share palette/sockets only |

Inventory details live in the audit stream for this task; the key paths are `oxide_mst_view/character.rs`, `oxide_mst_view/hyper_motion.rs`, `oxide_mst_view.rs`, `hydration/locomotion.rs`, `hyper_actor.rs`, `voyager_motion.rs`, `portable_persona/animation.rs`, and Rainline's `deep_snow/`.

## Rainline: what is actually being driven

The current third-person player is genuinely skinned but has no authored animation:

1. `Walking::shared_snow_tick` in `walk.rs` is the movement and snow-contact authority. It emits a `SnowPlant` and calls `Field::pack_boot` at measured positions.
2. `BootRig` in `deep_snow/boot_rig.rs` turns those plants into two synthetic feet, a pelvis and swing arcs. `character_pose()` returns a `SnowPose` with ankle targets and foot axes.
3. `Andreas::palette` in `deep_snow/oxide_player.rs` hand-solves legs and arms from that `SnowPose`. Head, neck, spine1/2 and shoulders inherit; there is no clip time, blend or animation state.
4. `DeepPlay::project` CPU-skins 48,906 vertices and uploads 3.52 MB of vertices each frame.

Consequences and concrete defects:

- **Hands remain in T-pose orientation.** The arm `solve` passes the body rotation as `end_rotation`, so fingertip vertices stick out ~0.20 m sideways. The measured standing lateral bound is about 0.529 m on that side.
- **Arm swing is ipsilateral.** The stride sign and arm sign make the same-side arm move forward with the same-side foot.
- **Two different leg dimensions.** `BootRig` assumes a 0.95 m leg (0.932 m reach); the real Andreas leg is about 0.734 m. `Andreas::palette` silently re-centres the pelvis four times, hiding the disagreement. The first-person sleeve uses yet another thigh/shin split.
- **No surface-normal foot contact.** `BootRig`'s ground closures return only `(bed, snow)`; slope roll is not present. Toe pitch is only from landing/swing.
- **Eye and pelvis are one number.** Eye is support height + 1.68 m; pelvis is eye − 0.70 m. There is no gait bob or separate solved pelvis, and the camera is not attached to a head.
- **Stale grounding after snow edits.** `Walking::step` early-returns when idle; `DeepPlay` never calls `settle_after_weather_change`. Dig/pack/wall actions under a standing player can leave eye/soles at old support heights.

## Andreas versus the K10: what is proven

`ParkedTruck::contains` is a yaw-frame 2D rectangle over the truck CG: along `[-3.02, 2.24] m`, lateral `|x| < 1.26 m`, no vertical term and no pitch/roll. `walk_input` checks one point 28 cm ahead and rewrites the input direction; it does not sweep the step actually travelled. `Walking::step` integrates before checking only snow-height/wall blockers.

The static asset bounds (K10 in its loaded CG-relative frame) are about +1.995 m front, −2.930 m rear, lateral |x| ≤ 1.153 m, with mirrors at the higher band. The rectangle has only ~0.09–0.10 m spare. The absolute lateral of K10 geometry plus the measured Andreas hand envelope is about 1.68 m from the centreline. A legal centre at 1.54 m (the guard stops 28 cm before 1.26 m) can already overlap. Deceleration after the guard zeroes input adds travel: walking roughly 0.15 m, sprinting roughly 0.56 m in shallow snow. The dismount point is a fixed `(0.10, 1.58)` with no clearance query.

My targeted probe results:

- Posed Andreas vertices entered the guard in 702 samples; aggregate inside-vertex count 314,114 and deepest penetration into the guard 0.238 m. This is a statement about the guard, not the truck mesh.
- Two positions (parked rear and behind the truck) were also tested against actual transformed K10 triangles: 0 Andreas vertices within 1 cm. The broader tape was not completed, so actual triangle intersection remains unproven.

### Required gate

For every 120 Hz tick of a scripted tape, use the exact skinned body and actual posed K10 triangles:

1. AABB broad phase, then triangle–triangle intersection on the skinned Andreas mesh and K10 solid (plus glass if it blocks).
2. Minimum surface clearance and its tick/pose. A 2 cm clearance is the minimum gate candidate; 5 cm is the comfort gate.
3. A swept capsule from the posed body for the full `from -> to` step, to catch tunnelling and deceleration overshoot.
4. Camera line-of-sight tests for the normal chase camera and its truck fallback.
5. Scenarios: existing shared review, dismount from every heading, walking and sprinting toward all four sides and corners in shallow and deep snow, stop/start and turn-about near the guard, 1–2° truck pitch/roll/yaw, and deliberate negative controls (teleport inside, 1 cm approach) that must fail.

The navigation fix should sweep the actual moved segment, stop velocity on contact, derive the footprint from the posed K10 rather than only the hand rectangle, and add a body capsule. Fixing the T-pose hands and arm sign will also contract the character envelope.

## Top realism gains and their gates

| Rank | Gain | First measurable gate |
| ---: | --- | --- |
| 1 | **Freeze a depth-stratified per-tick gait/contact receipt** (depth, speed, clip/phase, both ankle xyz, skinned sole y, support, stamp, load) | JSONL + digest on 0.10 m, 0.45 m and 0.95–1.05 m stations; 60/120/240 Hz convergence |
| 2 | **Depth-coupled wading law** instead of the flat 40% floor at ≥0.231 m penetration | At 1 m depth: proposed ≤0.95 m/s walk, no sprint/slide above 0.5 m depth; monotone stride/speed, no boundary pop |
| 3 | **Authored idle/walk/run/sprint clips + stride-distance phase** (reuse `HyperMotion` initially) | Clip coverage >0 (idle/walk first); plant-vs-contact phase ≤1 tick; no root drift |
| 4 | **Fix hand/wrist and arm swing; render a real authored spine/arm pose** | Hand joint aligned with forearm; left foot forward ⇒ right hand forward; standing lateral bound drops from ~0.53 m |
| 5 | **Rendered-sole foot IK and slope/pelvis solution** | Stance skinned sole vs snow support p95 ≤5 mm; no toe penetration; slope roll; solved pelvis independent of camera eye |
| 6 | **Swept real collider + camera line-of-sight** | Zero triangle intersections and ≥2 cm clearance over the full tape; negative controls fail |
| 7 | **One rig solve and GPU palette skinning** | BootRig and rendered foot bone agree ≤2 mm; 3.52 MB/frame upload removed; pose-identical image |
| 8 | **Authored tool/action clips, then snow-footprint/load coupling** | Verb coverage for dig/pack/throw/wall/snowman; footprint IoU vs rendered sole ≥0.8; same mass residual and road gates |

## Recommended execution order

1. **P0 — Freeze baseline and add evidence.** Record current numbers and per-tick contact evidence before changing the pose. Add the real triangle/capsule clearance gate with failing negative controls. Do not rely on the `/tmp` gallery verifier; it is not a repository gate.
2. **P1 — Extract one library animation seam.** Lift the non-rendering 24-joint `character.rs`/`hyper_motion.rs` decode, retarget, phase and palette pieces (not the 25-slot enum, not `SkinnedAssetKey`) into a library module. Keep `evaluate_clip_palette`/FPA IK separate until the seam is stable.
3. **P2 — Rainline third-person idle/walk pilot.** Drive `Andreas` spine/arms from the shared clip sampler under the existing `SnowPose` leg constraints. Keep `Walking`/`BootRig`/snow mass as authority; animation is presentation and never moves stomp centers. Existing save bytes stay unchanged; animation phase resets on restore like `Walking` already does.
4. **P3 — Fix the body.** Correct hands/arm swing, reconcile leg dimensions, add toe/slope awareness, add swept collider and camera clearance. Gate each on the existing shared snow proof: 20 snow tests, `--verify-shared-snow` receipt, `--capture-shared-snow`, mass residual, road stations, wall blocking, snowman feed.
5. **P4 — Engine-wide adoption.** After Rainline proves the seam, move the hydrated mannequin/Locomotion Studio path and the Oxide island path, then Voyager and Fernbank enemies. Do not replace HyperActor's clip catalogue or parity state machine.

## Baseline commands that must stay green

```sh
cargo test --offline --locked -p foreplay-player --bin rainline snow -- --test-threads=2
cargo test --offline --locked -p foreplay-player --bin rainline shared_snow_journal_reopens_the_exact_field_and_midair_snowball -- --nocapture
cargo build --offline --locked -p foreplay-player --bin rainline
target/debug/rainline --verify-shared-snow <fresh-dir>
target/debug/rainline --capture-shared-snow <fresh-dir>
cargo test --offline --locked -p foreplay-player --bin rainline oxide_player::tests::mounted_andreas_keeps_pose_ankles_and_source_geometry -- --ignored --nocapture
```

The last test needs the mounted Andreas GLB. The gallery verifier used for the last shared-snow pass lives only in `/tmp` and is not a durable repository gate.

## Open decisions

- Should `HyperMotion`'s 24-joint clip path be the first extracted API, or should the FPA `ClipBlend` kernel be generalized first? The audit recommends the 24-joint Andreas path because it is the closest reusable route for the visible player and avoids porting unrelated FPA clip slots.
- Should P2 keep the clip's leg solve locked to `SnowPose` for the first slice (recommended) or attempt full clip legs plus foot IK immediately? The latter is more visible but risks changing boot stamp timing and the verified mass receipt.
- Do we accept a browser-visible stop after P2/P3 for review, or proceed directly through P4 in the same branch?

## First slice landed (2026-12-21)

- Added `foreplay_player::character_motion::CharacterHyperMotion`, the shared idle/walk half of the existing Oxide 24-joint rotation retarget path. It loads the cooked `M_Relaxed_Stand_Idle_Loop` and `M_Relaxed_Walk_Loop_F` clips from the mounted Hyper archive.
- Rainline `Andreas::mesh` now takes the sampled world rotation palette. Its spine, head and arms use authored Oxide motion instead of the hand-authored lean/arm formula; the legs remain solved to the measured `SnowPose` ankles. The animated pelvis rotation was deliberately not applied because it moved the leg roots enough to break the 2 mm ankle contract (measured 2.73 mm before that correction).
- `DeepPlay` advances a speed-driven locomotion phase from `WalkEvents.speed_mps` and resets it on save restore. Snow movement, tool mass and save payload remain unchanged.
- The deep-snow walk capture now renders Andreas for overview/profile frames rather than `BootRig::mesh()` / `profile_mesh()`. The overview uses a third-person follow camera so the body is visible. The old profile NPC mesh is no longer drawn by the capture.
- The existing ignored mount test now also loads the Oxide walk clip, verifies non-identity joint rotations, and checks animated ankle drift remains under 2 mm (reported 0.00 mm).
- Native recaptures after the change: `--capture-shared-snow` receipt is byte-identical to the previous shared proof; `--verify-shared-snow` receipt is also identical. Snow tests: 20 passed, 1 ignored. The refreshed shared-snow movie/stills were published to the review evidence.
