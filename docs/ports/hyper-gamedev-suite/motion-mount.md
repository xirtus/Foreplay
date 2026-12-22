# Editor animation mount

Use the assembled, locally licensed project matching the metadata and property indexes. Set `UE_ROOT` to its project directory. This path is read-only. Run from the Foreplay workspace.

```sh
python3 -B scripts/ue_motion_mount.py --key hyper-gamedev-suite "$UE_ROOT"
python3 -B scripts/test_ue_motion_mount.py
cargo test --release --offline --locked -p foreplay-core --lib mounted_motion
```

The tool checks source package SHA-256 against the local archive, follows the animation data model to its MovieScene rig section and resolves the referenced skeleton. It reads raw reference bone names, ordered parent indices and local bind transforms from the skeleton's native export. Generated files remain under ignored `port_mounts/port-archives/hyper-gamedev-suite/motion/`. They are private project data. Keep the originals available. The index contains offsets into the original package and does not store animation key buffers, meshes or Blueprint code. The separate character tool below builds private geometry caches.

## Playback

Use `catalog.json` to resolve a `file_id` to an `index` relative to the motion directory and a `path` relative to the project. Read these two files as bytes, then call `foreplay_core::mounted_motion::MountedMotion::load(index, source, looping)`. The runtime checks source length and CRC32 for an accidental mismatch, compiles the source curves once into `SparseClip`, and reuses a local pose. Resolve and validate paths at the mount boundary. Only trust indexes generated locally against the verified source project.

- `sample_local(seconds, lock_root)` returns a borrowed local pose. `sample_world(seconds, lock_root, output)` writes component-space transforms into a preallocated matrix slice in skeleton order. Apply inverse bind matrices and the actor transform separately. Locking the root restores its reference TRS.
- Coordinates in meters are UE (Y, Z, −X) divided by 100. Axial rotations account for the reflection. Rotation keys use UE roll, pitch and yaw convention followed by quaternion shortest-arc playback. Intermediate frames can differ from direct Euler curve evaluation.
- Choose `additive == "AAT_None"` for standalone clips. Additive layers require a host reference pose and blend. No virtual bone constraint solve, rig VM, compressed cooked streams, skin weight decoding, notify playback or automatic root-motion integration is included in this module.
- The transform reader accepts linear, unweighted editor float channels with aligned per-triplet time grids, or constant axes. Omitted joints retain the skeleton bind pose. The UE5.0 raw track adapter also handles uniform position, quaternion and scale arrays in the older AnimDataModel export. It validates array element type and dimensions, then stores offsets into the original package. Other native formats remain unsupported.
- Deserialize `transitions.json` as `Vec<MountedTransition>`. Use the file and machine identifiers to scope state node IDs. `evaluate` reads typed inputs from a closure. Bind `$elapsed` to the current state's seconds. Bind `$player.<id>.seconds_left` and `$player.<id>.fraction_left` to the referenced asset player. Bind `$property.<path>` from the host state explicitly. Only `Some(true)` admits a transition. Missing inputs, invalid types, unsupported operators, nonlocal calls and unconnected endpoints cannot authorize one. Automatic rules need relevant player time remaining and blend duration. Other trees may require named curves, arrays, blend-stack state or host properties. The host routes aliases, orders candidates by priority and provides the state clock.

## Local corpus check

With the environment variable exported, run the following after building the index. This test accepts explicit tab-separated paths on standard input.

```sh
python3 -B - <<'PY' | cargo test --release --offline --locked -p foreplay-core --lib mounted_editor_corpus -- --ignored --nocapture
import json, os
from pathlib import Path
root = Path(os.environ['UE_ROOT']).resolve()
mount = Path('port_mounts/port-archives/hyper-gamedev-suite/motion').resolve()
catalog = json.loads((mount / 'catalog.json').read_bytes())
assert not catalog['errors']
for row in catalog['clips']:
    index, asset = (mount / row['index']).resolve(), (root / row['path']).resolve()
    assert index.is_relative_to(mount) and asset.is_relative_to(root)
    print(index, asset, sep='\t')
PY
```

The release-library test on this Hyper mount loaded all 1,913 sequences from nine reference skeletons. It sampled start, 49% and end with and without root locking, checked finite matrices, and verified that locked roots match the bind transform. Comparing 49% against the first frame gave 1,786 distinct poses and 1,415 changed roots by exact matrix inequality. These counts include tiny floating-point differences. They do not measure meaningful travel or visual agreement with an Unreal playback capture.

For the parallel scalar control check, substitute `mounted_scalar_corpus` and iterate over `catalog['curves']`. This loads every bank and checks a finite value at 0.42 seconds for each named control. A separate synthetic test checks tangent units, stepped segments and duplicate times. The runtime supports linear, stepped and unweighted cubic sampling.

## Local character

Once scene materials and the project's surface codec are available, set `CODEC` to the executable path. The numeric IDs below belong to the specific Hyper metadata index used for this run. Select equivalent IDs from the new index after changing projects.

```sh
python3 -B scripts/ue_actor_mount.py --key hyper-gamedev-suite "$UE_ROOT" \
  --codec "$CODEC" --mesh 2855 --idle 2113 --walk 2117 --run 2116 \
  --pose jump 2114 --pose fall 2112 --pose land 2739 --pose crouch 2700 --pose crawl 2707 \
  --pose tread 2557 --pose swim 2556 --pose fast_swim 2558 \
  --pose hover 2283 --pose fly 2281 --pose fast_fly 2282 --pose interact 1990 --pose dodge 1984 \
  --accessory-context AC_Jetpack \
  --pose walk_left 2754 --pose walk_right 2758 --pose walk_back 2746 \
  --pose jog_left 2730 --pose jog_right 2735 --pose jog_back 2722 \
  --pose crawl_left 2711 --pose crawl_right 2715 --pose crawl_back 2703 \
  --pose swim_left 2559 --pose swim_right 2560 --pose swim_back 2555 \
  --pose fly_left 2284 --pose fly_right 2285 --pose fly_back 2280
python3 -B scripts/ue_residents.py --key hyper-gamedev-suite "$UE_ROOT" \
  --codec "$CODEC" --body 2855 2855 2113 --body 2856 2856 2113 --body 2857 2857 2120 --body 2858 2858 2120 \
  --stride 2113 2117 2116 --stride 2120 2122 2121 --montage 1017 \
  --idle-break 2113 2719 --idle-break 2113 2720 --idle-break 2120 2664
FOREPLAY_HYPER_ROOT="$UE_ROOT" cargo test --release --offline --locked -p foreplay-player --bin foreplay-player mounted_directional_and_airborne_sequence -- --ignored
```

The local actor mount verifies the package and LOD0 bulk identity, reads skin weights, materials, bind transforms and triangle attributes, and requires the clips to share a skeleton. The full player body has 161 mesh joints, 48,705 distinct skinned vertices and 92,178 triangles in two material groups. The renderer accepts eight or twelve packed 16-bit bone index and weight pairs per vertex and supports 256 palette matrices. The jetpack adds 9,211 vertices and 11,413 triangles. Its socket and local offset come from the mounted component graph. The accessory follows the spine rigidly. Attachment effects and a complete wardrobe system remain outside this check.

The player uses three base clips and 28 optional clips, including directional walk, jog, crouch, swim and flight. It evaluates reciprocal movement rules and a subset of the source airborne and landing rules using motion, vertical velocity in cm/s, time remaining, priority and blend duration. Local poses blend before forward kinematics and inverse bind multiplication. A normalized phase clock uses the measured root travel rates of the mounted locomotion pair. The host chooses role bindings, directional sectors and fallback blend times. This does not run a complete Animation Blueprint or play its event graph.

The resident index mapped 117 of 118 instance records to four supported bodies. It accounts for 79 characters with a host-driven nearby turn and 38 display placements. These counts span the index. A live map instantiates only matching records using the scene's owner transform and mesh offsets. Residents share body resources and have separate frustum, distance and shadow culling. Generic idles are phase-shifted independently. Explicit playback assignments use the scene clock. The Apple M5 offscreen check rendered depth and color for 16 base player states at 384 × 512 with the pack equipped. All had nonempty color readbacks. The check covers rendering and pose changes, without benchmarking performance or proving visual equivalence.

## Wearable leader-pose equipment

After creating the actor, project items and materials, generate both body profiles from the locally licensed project. The cooker joins the equipment table to the existing inventory key and checks the accepted body profile. It follows the table's skeletal mesh reference through the same restricted surface bundle used for the character. All 30 matched rows request leader-pose skinning and explicitly disable the animation for equipping and removing them. No other equipment type is inferred from its name.

```sh
python3 -B scripts/ue_hyper_wardrobe.py "$UE_ROOT" --codec "$CODEC"
FOREPLAY_HYPER_ROOT="$UE_ROOT" cargo test --release --offline --locked -p foreplay-player --bin foreplay-player mounted_equipment_and_hotbar -- --ignored --nocapture
```

The cooker checks that each finish has identical geometry, weights and ordered section boundaries. Each cache stores five geometric regions once with three material choices per section. Each profile uses a common 161-bone bind palette. Parent indices and names must agree exactly. The local transform tolerances are 0.00005 cm in translation and 0.000002 for rotation and scale components to accommodate the supplied second profile's lower-body import precision. The profile-specific walk, run and idle share the original socket accessory and other supported player motions. These private caches total 11,507,060 bytes. The second profile loads on first selection. A subsequent change reuses its GPU resources. Incompatible pieces retain the neutral section until their matching profile is selected. The original monolithic body remains available on installations without the wardrobe index.

For the mounted GPU check, the fixture enters a safe position beside a real clothing pad, then uses normal interaction, bag, pin and hotbar commands. Across the six uniform styles each 384 × 512 render had at least 15,000 nonblack pixels and unique color data. On Apple M5 the torso change affected 13,255 pixels. Restoring the slot reproduced the initial frame exactly at the same animation time. This checks the isolated character rather than the entire scene.

## Player actions and traversal

Re-run the wardrobe cooker above to add the action references to both private body profiles. Hold **T** while standing on land. Use the pointer, WASD, arrows or digits 1–4 to choose a gesture and release T to play. Escape or returning the pointer to the centre cancels. The selector reserves movement while the world keeps updating. Moving interrupts the cosmetic pose. The gesture clips are local file IDs 2238, 2237, 2720 and 2664. The four-way layout and role selection are Foreplay decisions.

Each profile adds 12 same-rig actions and one cross-rig vault to its 31 base references. The renderer reads actual 90° turn root rotations from 2744/2745 or 2682/2683, and 2701/2702 when crouched. The host initiates a turn when camera error exceeds 1.18 radians. Entry and exit use 2698/2699. After 13 idle seconds 2719 provides a short idle variation. Treading water with less than five seconds of oxygen selects 2564. These poses leave collision, player direction and oxygen simulation unchanged.

For the 72-tick vault the controller supplies normalized progress. Source sequence 4912 on skeleton 5245 includes the one-metre traversal and then a long fall. Sample the 0.21–0.90 s region onto skeleton 2859 by case-insensitive joint match, component-space rest rotation correction and relative pelvis displacement capped at 45 cm. Preserve the receiving bind lengths, unmatched helper transforms and controller root. This is bounded retargeting without obstacle-specific hand IK. A legacy body cache without the new clip retains its former fallback.

The mounted equipment test additionally checks interruptibility, standing turn direction, kneel/rise, low oxygen and bounded vault output on both bodies. On Apple M5, gesture frames at the same time as their idle controls changed 25,381–35,751 pixels each. This is a check for distinct rendered output. It does not establish exact choreography or parity with a full source state machine.

### Surface pose and direct light

The surface controller places the nominal capsule feet 1.35 m below water. In the mounted forward and sprint strokes the head joint instead sits about 0.90–0.95 m above those feet. At load time the renderer samples head height at 16 points per stroke. Its vertical pose correction follows water depth up to the controller trim depth, retaining authored bob, blending on stroke changes and preserving submersion below that depth. It leaves pressure, collision and oxygen integration untouched. On a 121-sample sprint check the mounted head stayed 6.4–11.7 cm above the nominal surface on both profiles and went underwater when given a deeper dive.

The hero, crowd and peer use the same 96-byte camera uniform and direct-light direction. The mounted player test compares two light directions on the same body and animation frame, then checks exact pixel restoration for the zero-direction fallback.

### Action layers

Run `python3 -B scripts/ue_hyper_action_layers.py` after the motion catalog and item tables, before the native motion cook. The private `motion/action-layers.json` resolves montage import indices through their full package paths. This matters because two clips with the same leaf name belong to different packages. The importer checks the property stream, the item table checksum, each segment's duration, blend shape, skeleton and the actual `F_State_Effects.PlayAnimaton` references. The renderer reads the selected source or native bank through the same loader as locomotion. Run `python3 -B scripts/ue_hyper_action_layers.py --verify` to recheck the actor references, left and right pickup properties, state table and current binding file without writes.

| Local project binding | Use in the player |
| --- | --- |
| BP_Pickup_Base assigns 1988 to right and 1989 to left. Button, chain, switch and valve interaction classes also import both. | Successful pickup or control use selects a hand by the target's side and holds that choice across the reach. The mounted rate is 2×. |
| BP_Door_Interactable references 2016, slot UpperBody. | A door triggers the same 2× hand motion. The player also uses it for opening a chest, reaching a bench or using a well. |
| F_State_Effects rows Hungry, Drunk, OnFire, Sick and Poisoned reference 2018, 2014, 2013 and 2017. | Sickness and poisoning share 2017. Each motion plays once at the age of the effect. The newest currently playable effect wins. |
| Medieval lock data 1931 and 1932 reference the looping DefaultSlot montage 2015. | Foreplay reuses this one-second hand motion for a timed work order. This is an adaptation. No dedicated workshop, gardening or fishing animation was established. |

The campaign tracks a successful reach for 60 simulation ticks so rendering can skip frames. A failed action leaves this clock untouched. A load or arrival clears the temporary reach. Work orders and status effects use their existing 120 Hz save clocks. Reaches take priority over work, which takes priority over status motions. The upper-body layer blends down the spine branch and compensates pelvis orientation. A stationary standing worker uses the full slot, while moving or crouching leaves the lower body on the gait sampler. These local blends use 65 ms entry and 105 ms exit because only the linear curve type was serialized. Motion affects the visible hero, attached equipment and shadows. It does not replicate extra room events, change rewards or locks, or run animation notify callbacks. Without this optional binding file, the previous generic interaction pose remains available.

### Moving off and braking

The action-layer cook also resolves 38 distinct unarmed locomotion sequences on skeleton 2859. Each profile selects 24 clips covering forward, backward, left and right onset and braking for walking, jogging and crouch walking. The second profile shares the first profile’s crouch set and forward walk because it has no matching start/stop pairs of its own for those cases. The cook requires standalone sequences with authored root motion. A missing optional gait section keeps the original loops. Rebuild the native index with `python3 -B scripts/ue_cook_motion.py --activate` after updating the bindings when the full library is already available.

At load, the renderer samples 32 intervals of root travel projected onto the requested direction. It locates the first 8% to 80% of peak speed for starts and the last 80% to 8% for stops, with brief margins for anticipation and recovery. This skips steady strides and held frames. Foreplay chooses the timing windows and crossfades using actual movement, including the change from walk to jog while accelerating. The controller retains position and collision authority. The pose runs before upper-body gestures, foot support and skinning. Snaps, airborne traversal and stance changes discard stale steps. This is a presentation layer. Replaying with different render intervals can alter the exact blend phase.

The source project’s separate GASP sandbox game mode (3309) references a visual override (3320) with independent body and hair components (3377 and 3378). They use another rig and a retarget component tag. The regular showcase mannequins have no matching assignment, so this override remains outside the character selection.

## Locomotion yard and cable

After the input and motion cooks, run `python3 -B scripts/ue_hyper_traversal.py` before preparing offline poses. The private `motion/traversal.json` binds the two stand-to-ledge sequences and mounted controller settings. An older archive without this file retains its original vault and swim settings. Rooms include the movement extension in their compatibility fingerprint.

Start the showcase at station `5434` (LI_Locomotion) or choose `--training` for the guided course. Default mounted keyboard mappings follow IM_Movement, IM_Swimming and IM_Interaction.

| Action | Input | Effect |
| --- | --- | --- |
| Move | WASD | Jog, or toggle Caps Lock to walk. Hold Left Shift to sprint. |
| Crouch | Hold C | Use the 1.20 m clearance profile. Releasing under an obstruction delays standing until clear. |
| Cross a ledge | X toward an obstacle | A shallow rail selects the existing vault. A supported landing can select a mantle or high climb. |
| Swim | Direction keys and Left Shift | Surface speeds converge to 3 and 4.5 m/s. Space or X dives, Z ascends. |
| Ride | F near either end | Board the two-way local cable when the approach is clear. |

**Movement.** The SandboxCharacter_CMC defaults supply forward, lateral and backward walk speeds of 2, 1.8 and 1.5 m/s and crouched speeds of 2.25, 2 and 1.8 m/s. The camera lowers on crouch. Facing follows the camera for slow strafing and swimming, enabling the mounted directional animations. BP_MM_HyperSwimming provides the two swim speeds. Foreplay calculates steady-state thrust under its existing discrete linear and quadratic drag. Buoyancy, oxygen and edge transitions use the native swim controller.

**Ledge tests.** AC_TraversalTracer (5295) supplies 70 cm minimum width, 37.52 cm minimum front depth and 70 cm maximum lateral depth. Foreplay checks the landing footprint and the swept capsule before accepting, then rechecks each step. A moving obstruction can interrupt travel. The local solver uses a 1.45 m split between a 144-tick mantle and 240-tick climb, with a maximum 2.55 m rise. Sequence 4899 rises 1 m and sequence 4835 rises 2.5 m in the source root tracks. Retargeting uses their active intervals on rig 5245, with translation owned by the checked controller. This fit does not pin fingers to arbitrary ledges.

**Cable scope.** The placed BP_Zipline_C actor 5434/94 references the two pole components, overlap boxes and cable attachments. The class package and pole meshes are unresolved in this installation. The importer checks the stored attachment references and uses the two pole transforms. Foreplay supplies the geometry, boarding conditions, 270-tick easing, obstruction checks and dismount onto supported floor. A reach taken from sequence 4835 holds the bar. No original zipline animation was available. Remote players see position and movement updates without the local grip correction. The mount-system component references are abstract. No rideable animal or vehicle assignment was found.

The course starts at the named arrival, crosses blocks 245, 237 and 217, then boards the cable and lands on the upper platform. Its planner issues ordinary campaign commands. It does not insert arrival switches or write player coordinates.

**Foot and hand contact.** The active player's grounded pose uses heel and forefoot probes from the mounted bind pose. A bounded two-bone correction and foot tilt follow supporting terrain before the GPU palette upload. A sample farther than 23.5 cm from the character's floor is ignored to avoid snapping onto ledges. Mounted tests check support on flat, +20% and −25% grades with a 1.5 cm nearest-contact tolerance. This adjusts posture at the current frame and does not enforce a no-slip constraint across strides. Cable passengers close their fingers around the local trolley bar after fitting the wrists. These are renderer adjustments to the mounted motion and leave collision and checkpoint state unchanged.

## Resident movement and dialogue

The 117 human placements resolve to 56 full Manny, 34 simplified Manny, 25 full Quinn and two simplified Quinn meshes. The remaining skeletal entry belongs to a nonhuman ragdoll example. In this source sample the 35 placed visual-override component references contain no alternate facial or hair selection. The default roster uses the actual mannequin bodies. Additional faces or hair would need a separate art choice.

The resident cooker reads SingleNode component AnimationData and resolves 27 explicit AnimToPlay references. Fifteen use the body default, eleven select swimming demonstrations and one simplified Quinn display explicitly uses sequence 2113. All 27 follow the scene clock. The mounted test checks all twelve overrides against direct source FK after applying the instance transform. Character dialogue and navigation still run separately from these displays.


Six practice displays in level 1921, exports 43–48, inherit mesh 2855 from the generated skeletal component in Blueprint 1912. The resident renderer checks completion by IR node each frame, including when a peer grant arrives between ticks. The mounted resident test starts with all six present and applies a separate campaign grant per node. Each selected actor leaves both the colour and shadow pass immediately. This verifies the draw gates, while the separate gameplay tests cover the proximity interaction and reward.

The local resident compiler applies class defaults, movement component values, controller sense settings and per-instance overrides. Of 29 placements deriving from the light AI base, five explicitly disable automatic possession. Twelve eligible actors use a 1.2 m roam radius, nine hold their post between contacts and three inherit 10 m. The perception controller exposes 17.5 m sight with a 70° peripheral half-angle and 20 m hearing. One enabled placement has neither stimulus. The indexed placements span maps. The mounted showcase instantiated 116 residents, including all 24 enabled agents.

The local compiler reads the unconnected acceptance-radius pins on `CH_AI_Light_Base` (92) and validates both the stimulus gates on `CH_AI_Flee` (96) and the signed destination offset. The mounted sample has three response policies.

* The twelve `LI_MapAndTravel` base leaders roam within the authored 1.2 m radius. Map annotations are independent of their movement.
* Ten placements retain the host's constrained approach, hold and return behavior. Return accepts a 0.25 m radius. The nine stationary placements among them skip free roaming.
* Two `LI_BasicAI` residents inherit retreat. Actor 82 can respond to sight or sound. Actor 83 explicitly disables both. A new detection samples positions within 10 m of a point 20 m away from the stimulus. Arrival within 0.50 m starts a one-second pause facing the most recent stimulus. Roaming resumes toward a fresh destination around the spawn. Roam acceptance is also 0.50 m.

Foreplay checks bounded candidate positions, then takes collision-tested steps on the local floor, using the authored 0.42 m agent radius, speeds, waits and 20 m/s² braking. Nearby residents participate in local separation. Sight uses sampled obstruction tests. Fast footsteps and jetpack travel supply approximate noise events. Perception samples at 8 Hz and loses attention on proximity suspension. A failed retreat times out. This implementation uses deterministic local steering without a UE navigation mesh, general Blueprint interpreter, damage simulation, authored daily schedule or companion assignments.

Campaign steps drive this state at 120 Hz, including headless input replays. Rendering reads the latest position, heading, speed and cumulative travel. V3 checkpoints include resident state covered by the existing checksum. Restoring binds it to ordered IR nodes with validated limits and current local policies. Older checkpoints without this field restart residents at their anchors. Cosmetic movement does not alter quest, inventory, room authority, or the compatibility digest. Room peers each simulate bystanders locally.

For a preexisting mounted cache, repeat the resident compile above with `--policy-only` to refresh only `motion/residents.json`. This checks earlier actor and policy fields before writing. Old caches retain the previous generic follow policy until refreshed. No clip bank rebuild is needed.

The active conversation actor is selected by its IR node. Montage 1017 has a single looping section referencing source sequence 2114. Unscripted conversations preserve the mounted idle with a turn toward the speaker and other stationary residents occasionally play character-specific idle variations. These presentation choices are independent of quest rewards. The mount index contains only references to the animation sources.

With the optional actor cache above, run the mounted check using the following command.

```sh
FOREPLAY_HYPER_ARCHIVE="$PWD/port_mounts/port-archives/hyper-gamedev-suite" cargo test --release --offline --locked -p foreplay-player --lib hyper::session::roam:: -- --include-ignored --nocapture
FOREPLAY_HYPER_ROOT="$UE_ROOT" cargo test --release --offline --locked -p foreplay-player --bin foreplay-player mounted_roam_and_rewind -- --ignored --nocapture
```

The mounted CPU check observed 13.671 m of aggregate movement in 420 ticks. It compared all 24 serialized states with independent command replay and checkpoint recovery, then checked another 540 ticks against uninterrupted motion. The sparse draw check samples the campaign every 30 ticks across 480 steps and checks every original anchor after reopening. A separate deterministic 3,600-tick test exercises a blocked sightline, hearing, movement constraints and reset. A local GPU readback also checked idle, conversational facing and the scripted loop on the dialogue map.

## Memory, affiliation and the ragdoll exhibit

Run these after the property, fixture, surface and resident cooks. Only the local project and its ignored archive are used.

```sh
python3 -B scripts/ue_hyper_social.py
python3 -B scripts/ue_hyper_deer.py "$UE_ROOT" --codec "$CODEC"
```

The first script checks the property stream against both receipts and follows the authored overlap branches into private `social.json`. LI_Memory (5549, exports 38–41) sets, clears and tests the player-seen memory. Entering the action checker with that memory adds the mounted 10 m/s vertical launch once per entry. LI_TeamAffiliation (8931, exports 53–58) adds, removes and queries two independent team tags. Exports 44–46 display affiliation on Use, including the unaligned case. The controller checks the actual scaled 100 cm sphere against the player capsule. Shared-tag residents turn to acknowledge the player over a wider arc, a Foreplay presentation choice. Membership and memory are private to each campaign.

The inspected companion and routine tables (292 and 5554) supplied no rows. The mounted scene had no companion, routine or Smart Object actor placements, and the package index contained no Behavior Tree, State Tree or Blackboard assets. No companion recruitment, invented schedules or autonomous group behavior are inferred from the presence of a component class. The observed behaviors cover only parts of the AI and social feature group.

LI_Ragdoll (5722/28) resolves the example character component through class 5706 to mesh 6058, skeleton 6068 and physics asset 6070. Its two unnamed editor sections are mapped by source material order after validating the exact pair. The optional `motion/doe.json` and `motion/doe.fpa` bind 45 joints, 17,364 triangles and both mounted materials. The deer is separate from the human roster. Use within 3 m to toggle the fall, then Use to stand. No source clip targets this skeleton.

The importer verifies all 40 constraint anchors against the parent-relative bind translations within 0.01 cm. Foreplay solves a reduced lateral fall for this flat exhibit. It uses the 41 linked sphere offsets and radii for inertia, gravity, contact and a common floor support. The separate root capsule stays outside that tree. Each child swings about its bind anchor under a damped torque bounded by the smallest authored swing/twist limit. The initial 1.65 rad/s roll, damping and hard floor are local choices. The solve runs once at mount, caching 361 palettes (about 1 MiB) for direct tick indexing and deterministic restore. Stand restores bind immediately. This models neither full Chaos dynamics nor arbitrary terrain, self-collision or networked ragdolls.

For validation set `FOREPLAY_HYPER_ARCHIVE` to the absolute archive directory, and `FOREPLAY_HYPER_ROOT` to the source directory.

```sh
cargo test --release --offline --locked -p foreplay-player --lib -- hyper_play::social:: hyper::session:: --include-ignored
cargo test --release --offline --locked -p foreplay-player --bin foreplay-player -- constrained_fall mounted_doe mounted_roam --include-ignored --nocapture
```

The solver test compares independent runs, checks each linked sphere against the floor through all 360 simulated ticks, and verifies joint anchors and angular bounds. At rest the body pivot is 0.349 m above the local floor and 1.435 m laterally from the original center. The mounted GPU test joins the campaign near that IR actor, triggers Use, submits both depth and color passes, compares the standing and fallen images, then requires a byte-identical standing image on reactivation. The journal test also restores at tick 60 and rejects an out-of-range tick.

## Guide chest and independent art preview

Run `python3 -B scripts/ue_hyper_treasure.py "$UE_ROOT" --codec "$CODEC"` before activating the native bank. The same command with `--verify` rereads the private inputs and compares all five generated files without writing. This binds LI_Guide 1708/91 through its 423 → 562 → 409 → 411 attachment chain. The skeletal template on 1789/158 supplies a scale of 1.25. The opening sequence is resolved from the nonlooping PlayAnimation call’s NewAnimToPlay pin at 1789/46.

The source mesh 7767 retains per-vertex weights but omits the MeshDescription bone attributes. Its native FReferenceSkeleton has nine joints. The animation rig has sixteen, with six extra end joints and a latch marker. The renderer checks joint names and parent links before forming world pose × inverse mesh bind in the original mesh order. Color and shadow passes use the same palette and IR transform. A 54 m camera cutoff limits work for the 103,330 triangles. Material 7766 has privately mounted 512-square base-color and normal maps. Metallic and roughness use whole-map means from the two linear half-float sources because the shared shader accepts one value per section.

A missing optional mount leaves older installations usable. Outside the preview the animation samples its closed first frame. Preview time is clamped to the 4.542 s sequence. Scrubbing and rewinding have no inventory or lock effects.

## Additional motion catalogs

The table counts world samples checked with and without root locking. Changed counts use exact matrix inequality at the start and 49% of duration. Predicate counts measure typed trees, including rules that need host context. The three unresolved Hyper rules have incomplete endpoints.

| Project | Poses / candidate sequences | Changed pose | Changed root | Predicate trees / transitions | Scalar banks | Controls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hyper | 1,913 / 1,913 | 1,786 | 1,415 | 197 / 200 | 1,530 | 6,211 |
| Voyager | 1,456 / 1,457 | 1,352 | 826 | 157 / 158 | 789 | 5,124 |
| Lyra | 582 / 582 | 490 | 305 | 45 / 45 | 155 | 187 |
| City Sample | 229 / 235 | 196 | 74 | 36 / 36 | 83 | 769 |
| Moore’s RPG | 1,207 / 1,236 | 1,118 | 325 | 665 / 665 | 31 | 1,839 |

The remaining 36 sequences have scalar data without usable joint animation. Hyper has 1,791 standalone and 122 additive clips. Seven virtual controls outside the raw hierarchy were omitted and flagged. Only Hyper received a character mesh cache.

For other projects adjust the key and mount path above, including the `city-sample-5.9` vault for `--key city-sample`. Inspect the catalog's error rows before adjusting the Hyper-specific zero-errors assertion. For 43 Moore references to an absent plugin skeleton, this run used `--skeleton-alias /MetaHumanCharacter/Female/Medium/NormalWeight/Body/metahuman_base_skel /Game/MRPGT/Animation/Skeletons/metahuman_base_skel`. The available local skeleton resolves the named tracks. A matching bind pose against the absent plugin remains unverified.
