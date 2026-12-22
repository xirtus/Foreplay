# REA study card: Biped Retarget + Full Body IK (register T16)

**Reference (public manuals, read 2026-12-22):**
<https://www.sidefx.com/docs/houdini/nodes/sop/kinefx--biped_retarget.html>,
<https://www.sidefx.com/docs/houdini/nodes/sop/kinefx--fullbodyik.html>,
<https://www.sidefx.com/docs/houdini/character/kinefx/overview.html>
**Implementation:** `crates/foreplay-polyamour/src/kinefx_retarget.rs` (`retarget_clip`, `RetargetSpec`)
**Provenance:** clean-room. Only the public manual pages were read and are summarised below in our own words. No SideFX text, code, scenes or Apprentice output, and no third-party motion clips (no Mixamo or similar). The tests build their own skeletons and a walk cycle in code.

## What the Houdini tool does (our summary)

The node takes a target skeleton and an animated source skeleton. Each one is tagged first with biped groups and a T-pose, which tell the node which joints correspond. The two are aligned through their T-poses. Body-part scaling (neck, spine, arms, legs) blends between keeping the source sizes and matching the target. Per-part full-body IK prepares the pose, then a final full-body solve runs on the whole target. Weights set which parts win. The root's height and rotation have their own blend, with options to keep it on or above the floor. Each foot has reach and weight settings, and a stride blend sets how closely step length follows the source. The full-body IK node maps target joints to driver transforms. It also offers iterations, damping, a pinned root and per-joint limits.

## What Polymour does differently (real-time angle)

- **No setup pass.** Roles are inferred from joint names: Left/L_/_l side markers, and part words such as thigh, upleg, femur, calf, knee, leg and lowerarm. Manual pairs override the inferred roles. There is no tagging node to keep in sync.
- **Explicit failure.** A missing required role fails with `IncompleteMapping`, which names every broken group and says which skeleton lacks which role. An example is `left_leg (target lacks left_shin)`. With `allow_partial`, broken groups are left at rest and listed in the report.
- **Closed-form, deterministic solve.** Rest matching is one alignment rotation per bone, so a T-pose source can drive an A-pose target. Rotations map through root-relative world deltas. Hips motion is scaled by the leg-length ratio (stride scaling). Feet are locked over source-detected contact intervals, with eased blend windows outside the interval. The hips drop only as far as each locked foot needs to stay reachable. Analytic two-bone IK then places the feet, and each foot keeps its retargeted world orientation. Arms can use the same IK with reach scaling. There are no iterations, so cost is fixed per frame and the result is bit-reproducible.
- **Bake with stable ids.** The output `RtClip` is keyed by FNV ids of the joint names. A content digest covers ids, fps and every value. The report holds contact intervals, slip p95 before and after locking, hips drop, knee range and knee-limit violations, so a game build can gate on these numbers.
- **Adapters, no lock-in.** `RtSkeleton::from_geo` / `from_kine_joints` read KineFX rig-as-geometry directly.

## Acceptance tests (`kinefx_retarget::tests`)

| Gate | Test | Result |
|---|---|---|
| Synthetic walk (planted source) → longer-legged, A-pose, snake_case target; foot slip p95 < 2 cm on ground-truth stance frames | `retarget_walk_between_different_bipeds_locks_feet` | 0.28 mm (naive rotation copy: 15 mm) |
| Knees never bend backwards; no hyperextension | same | 0 violations, 100–154° |
| Deterministic; bake → JSON → reopen keeps the digest; stable joint ids | same | pass |
| Rest matching: A-pose upper arm follows the T-pose source direction | same | dot > 0.999 |
| Missing joint names the group; a manual pair repairs it | `incomplete_map_names_broken_group_and_manual_pair_fixes_it` | pass |
| Name-pattern coverage | `role_inference_covers_common_conventions` | pass |

## Not yet done

- No SOP node yet. Retarget is a library call on clips (a clip-in-geometry SOP is still to come).
- No center-of-mass or balance term. Spine and neck are rotation copies with no per-part scaling blend.
- Joint limits are only checked for knees. There are no generic per-joint limit cones.
- No adapters yet for Genny (`foreplay-anatomy`) or Persona skeletons. Both crates belong to other threads.
