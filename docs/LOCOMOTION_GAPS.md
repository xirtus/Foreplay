# Locomotion gap table (plugin `avatar-locomotion`)

Where every on-foot move of the shared hero rig (`crates/foreplay-gameplay/src/avatar/`) comes from, checked in source order: **Hyper first**, then **Voyager** (`crates/foreplay-fps`), then **Skate v2**, then **Fernbank 2.0**, then the **Jem/Tekkaman three.js game** for anything none of them had. Every game made with `fpkit new` gets all of it.

Status: **has** = was already in the rig, **added 12-18** = added in PR #5, **open** = still missing.

| Move | Source (numbers) | Shared avatar |
|---|---|---|
| Walk / jog / sprint | Hyper gaits 2.0 / 5.0 / 7.0 m/s, accel 15 | has (4.2 / 7.4, analog stick walks); `AvatarTuning::hyper()` = Hyper numbers, added 12-18 |
| Jump, variable height, coyote, buffer | Hyper JumpZ 7.0 m/s, GravityScale 1.75; Expedition 6.35 m/s @ 19 m/s² | has; Hyper preset apex 1.43 m (test) |
| Jump stamina cost | Hyper JumpStaminaCosts 10 / 100 | added 12-18 |
| Air control | Hyper AirControl 0.35 | has (7 m/s²; preset 0.35 × 15) |
| Double jump, double-tap wingsuit | Fernbank `try_double_jump` | has |
| Crouch | Hyper crouch speeds 2.25 / 2.0 / 1.8, capsule 1.2 m | has; **headroom** (stays down under a low ceiling, crawl spaces through `WorldQuery::blocked_span`) added 12-18 |
| Slide | Hyper sliding.json: gate 3.8 m/s, 0.2 s boost, exit 2.0, cost 5, release only with headroom | had a 3.5 m/s instant burst; now Hyper gate, timed boost, stamina cost, headroom exit, added 12-18. Hyper's per-grade speed/brake curves: open (our slope gravity + friction stands in) |
| Dodge roll | Hyper roll.json + `A_Mover_DodgeRoll`: 3.17 m in 0.8667 s, input > 0.1 else facing, steer 0.1 s, stops on obstruction, vault has priority | added 12-18 (X key, 3.17 m ± 0.25 test, stops at walls, vaults low ledges) |
| Falling ledge catch | Hyper catch.json: reach 0.75, lift 0.5, half 0.86, hold jump while descending | added 12-18 |
| Ledge hang + shimmy + pull-up / leap off / drop | island thread `ground.rs::begin_hang` / `step_hang` (+ `Avatar::traversal()` for hand IK); same move as Jem/Tekkaman `abilities/ledge.js` | has (one copy; the Hyper catch hands edges > 1.45 m above the feet to it) |
| Vault / auto-vault | Hyper traversal, Expedition | has |
| Wall climb, wall boost, ledge mantle | Fernbank `try_wall_climb_step`, `try_ledge_boost` | has |
| Wall run + wall kick | Voyager `fp_parkour` (5.2 m/s, 1.45 s, gravity 0.28, kick 6.5 out / 7.2 up, 0.35 s same-wall cooldown) | added 12-18 |
| Landing roll | Voyager `resolve_landing` (≥ 8.5 m/s, crouch within 0.28 s, 0.48 s roll, no damage) | added 12-18 |
| Coil tuck | Voyager `CoilJump` (+0.35 m foot clearance) | added 12-18 |
| Hard landing / crash | Expedition, Voyager stun | has (13 / 22 m/s) |
| Swim, dive, breath, vertical up/down | Hyper swim 3.0 / 4.5 m/s, buoyancy 1.3 | has (jump up / crouch down) |
| Jetpack | Hyper AC_Jetpack: 2.0 m/s vertical, 15 s thruster | has (thrust + hover model, our divergence); tank now 15 s at full thrust |
| Ragdoll + get-up | Hyper ragdoll | showcase combat has physical hit reactions, ragdoll and get-up (island thread); the avatar's own fall Wipeout is still a tumble |
| Steed (horse) | Hyper | open |
| Distance matching, orientation warping | Hyper animation | open (showcase animator has phase sync + foot IK only) |
| Skate bail | Skate v2 | lives in the `skate` plugin; nothing extra needed on foot |
| Fernbank 2.0 on-foot | `bin/fernbank_island/gameplay.rs::step_on_foot` (walk/sprint/crouch/jump/swim, stamina from Oxide vitals) | nothing the rig lacks; Fernbank 2.0 should switch to `avatar-locomotion`. Its Oxide stamina meter is worth wiring into the rig |
| Hover (hold jump while falling) | Jem/Tekkaman `core.js` | open (the jetpack covers it) |
| Wire grind / zipline | Jem/Tekkaman `wire-grind.js` | open |
| Moving-platform carry | Jem/Tekkaman `core.js` | open |
| Squash & stretch, per-surface footsteps, landing dust | Jem/Tekkaman `feel.js` | open (audio plugin has no footsteps yet) |
| Lasso / grapple swing | Jem/Tekkaman `lasso.js` | open |

Tests: `cargo test -p foreplay-gameplay --lib avatar` (one test per added move). Captures: `crates/foreplay-showcase/play-scripts/moves.json`.
