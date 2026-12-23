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
