# Player locomotion

The public, renderer-free contract is `Avatar` plus a `WorldQuery`. This is a
complete fixed-step loop; `TestWorld` is only a test helper — a game supplies
its own `WorldQuery`.

```rust
use bevy_math::{Vec2, Vec3};
use foreplay_gameplay::testworld::TestWorld;
use foreplay_gameplay::{Avatar, AvatarInput, SIM_DT, WorldQuery};

let world = TestWorld::flat();
let mut hero = Avatar::new(Vec3::new(0.0, 0.0, -2.0), 0.0);
let mut t = 0.0;
for _ in 0..240 {
    let input = AvatarInput { mv: Vec2::Y, sprint: true, ..Default::default() };
    hero.step_120hz(&input, &world, t);
    t += SIM_DT;
}
```

Code: [foreplay-gameplay::avatar](../../crates/foreplay-gameplay/src/avatar/mod.rs),
[the `WorldQuery` contract and modes](../../crates/foreplay-gameplay/src/lib.rs).

## Ownership

- `Avatar` advances walk, sprint, crouch/slide, jump, parkour, swimming/diving,
  wingsuit/parachute, surf, skate, jetpack and vehicle-mode handoff on a 120 Hz
  fixed step. `AvatarInput` is intent; `AvatarEvent` is feedback for sound,
  HUD, camera and VFX.
- `WorldQuery` is the one seam for ground, solids, decks, water, and surface
  response. Override `ground_below`, `water_at`, `causal_surface_response` and
  `cached_causal_cell` only when the world has those facts. Do not put a second
  collision or water lookup inside an avatar rewrite.
- `foreplay-fps` has perspective/tactical controllers and `foreplay-core` has
  `locomotion_crafter`, `motion_library`, `ik_motion` and `mounted_motion`.
  They are different layers, not interchangeable “player” modules. Pick the
  one already bound to the target game rather than stepping two controllers.
- Current player animation bindings are partly private and rig-specific. Read
  [the rig/locomotion audit](../design/oxide-rig-locomotion-audit.md) before
  promising a generic animation solution.

## Rules for changes

- Keep simulation at `SIM_DT = 1/120 s`; camera and rendering may read between
  ticks but must not step the avatar again.
- If a capability changes the character's physical state, it belongs in the
  `Avatar`/controller step or in a typed command into it. Do not mutate
  `hero.pos` from an animation or UI callback.
- Change a `WorldQuery` implementation to describe the world; change the
  avatar only when the same motion must work everywhere. Both cases require
  tests for a blocked path, a slope, water/submerged space and a deck if the
  world has them.
- Do not add an `AvatarMode` plus a parallel boolean state machine for the same
  transition. Extend the existing mode and event path.

Verify the rig example with:

```sh
cargo test --locked -p foreplay-gameplay --lib avatar
```

The checked headless starter at
[`agent_starter.rs`](../../crates/foreplay-physics/examples/agent_starter.rs)
also drives this contract through a `WorldQuery` backed by `WorldField`.

## Check learned pose advice

The showcase loads a local FPINST01 body network once from `FOREPLAY_INSTINCT`
or `assets-local/instinct.bin` at the repository root. Restart after replacing it.
Without weights, the procedural plan still runs. See [Rehearsal](../REHEARSAL.md)
for training and [the showcase loader](../../crates/foreplay-showcase/src/play/hero/learned.rs)
for runtime scope. The network completes a pose. The move planner owns timing,
root travel and foot plants.

Run `cargo run --locked -p foreplay-motion --release --example instinct_contacts -- assets-local/instinct.bin`
to compare planned and advised hands, feet and head at half influence on walk,
run, turn, lateral start/stop, backward travel and eleven swimming strokes.
The locomotion cases are probes, independent of which moves use advice in play.
Distances are millimetres from the original plan, so this cannot detect a slide
already present in the plan. Check planted world-space motion separately.

`Instinct::advise` settles the spine before the arms and retries a missed
target with less network influence. If three attempts miss by over 12 mm,
it restores the plan. The 12 mm budget applies to this advice pass only.

## Natural motion in snow

The snowball sequence is `Wader::step_working`, shape, balance, `Give`, then
hand contacts. Preserve that order. The walk supplies a moving gaze target.
A deliberate look or throw takes priority over anticipation. Body style
controls how far the hips rise and sway within the existing reach limits.
`Give` adds the inertial response after the underlying motion. Its degrees
of head motion are independent of the positional tolerance in pose advice.

The [walker](../../crates/foreplay-motion/src/wade.rs) derives exertion from
achieved speed, sink depth, body size, load and the action in progress.
Digging and throwing contribute even with both boots planted. This is animation tuning.
It has no effect on gameplay stamina. It advances one bounded breathing
phase, even while changing effort or stopping. The [snow cast](../../crates/foreplay-showcase/src/play/snow_cast.rs)
uses the same phase for the jaw and the same effort for the brow and eyelids.
Hair and clothes continue to follow the resulting skeleton.

Run `cargo test --locked --release -p foreplay-motion --lib powder_keeps -- --nocapture`
to compare eight seconds of walking with and without `Give` at 120 Hz.
The fixture checks for a nonzero head response and identical boot trajectories.
See also [contact timing](INSTINCT_GROUND.md), [braking and recovery](INSTINCT_TEMPORAL.md)
and [movement coverage](INSTINCT_COVERAGE.md).

## Compare the same snow walk across three styles

Run `cargo run --locked -p foreplay-motion --example snow_gait -- snow.html`
and open the file locally. All three walkers have the same height, seed, snow
and wishes. Switch styles while paused to compare poses. The graph shows the
head yaw and the remaining horizontal eye turn in the moving head frame.
The target enters at 3.5 seconds and is released at 5.5. Braking begins at 8.

The eyes take a faster path toward the target than the neck. The remaining
eye turn is computed after balance and inertial head motion. The resting face
takes over at idle. The face and still renderer share `snow_face`, which uses
Persona's eye ranges and links nostril flare and jaw opening to breathing.
The replay shows joint positions and requested turns. It does not measure
rendered pupil angles. Breathing cadence varies by seed without consuming
a step from the foot placement random generator.

At 9 seconds a snowball hits. At quarter speed, follow the mint blink trace
and the raised hands. The blink samples the existing guard clock, so a second
impact restarts the response and the eyes reopen as the guard relaxes.
An explicit facing direction also guides the head during backward travel
when there is no point to look at.

Sustained work above 45% changes the shoulder posture, elbow bend and arm
swing for the current pose. The underlying walking style stays intact.
The snow walker tests compare boot tracks under different upper-body loads
and preserve the natural head response in powder. The snow scene uses each
walker's boot dimensions for footprints and the width of displaced snow.
