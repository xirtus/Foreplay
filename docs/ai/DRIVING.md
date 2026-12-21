# Driving and roads

The reusable vehicle authority lives in `foreplay-gameplay`, is renderer-free,
and advances on a 120 Hz fixed step. `TestWorld` below is a test helper; a
game supplies its own `WorldQuery`.

```rust
use bevy_math::Vec3;
use foreplay_gameplay::testworld::TestWorld;
use foreplay_gameplay::vehicle::{Vehicle, VehicleArchetype, VehicleInput};

let world = TestWorld::flat();
let mut car = Vehicle::new(VehicleArchetype::Outlander4x4, Vec3::ZERO, 0.0, &world);
car.occupied = true;
let input = VehicleInput { throttle: 1.0, ..Default::default() };
for _ in 0..240 {
    car.step_120hz(&input, &world);
}
```

See [the vehicle module](../../crates/foreplay-gameplay/src/vehicle/mod.rs).
Use `step_120hz_causal` instead of `step_120hz` when the world has an
authoritative `WorldField`; use its `CausalFootprintSampling` and feedback
instead of adding a second surface lookup.

## Ownership

- **Vehicle:** `foreplay-gameplay::vehicle` — four-wheel contact, suspension,
  drivetrain, steering, tyre slip, collisions and fixed-tick step. The
  `VehicleArchetype`s are `ApexGT`, `VanguardMuscle` and `Outlander4x4`; a new
  vehicle belongs in its spec/asset path, not as a hand-written clone.
- **Road/support:** Causeway (pinned to
  `c80c625058bd0dc9a9bfb993293d008b5255885e` in
  [foreplay-terrain](../../crates/foreplay-terrain/Cargo.toml)) owns authored
  grade, crossfall, support triangles, shoulders, drainage and runoff. Use its
  cooked support for rendering and wheel contact; do not cook a separate road
  mesh for the physics.
- **Surface state:** `WorldField` + `ResponsePalette` own wetness, snow,
  compaction, ruts and grip (`step_120hz_causal`). Do not scatter grip
  multipliers in the renderer.
- **Kotor Drive:** a separate transfer-case/replay contract and local checkout.
  It is **not a dependency in this checkout**. A K10/4H/4L adapter is an
  ENGINE R&D integration, not something to `use` from a GAME file today.
  Treat its `kotor-drive` crate as a boundary to preserve, not a new vehicle
  solver.
- **Rainline 601 / K10** [Rainline](../../crates/foreplay-player/src/bin/rainline/README.md)
  contains scene-specific driving and terrain experiments. Read them as a
  reference; do not copy their loops into another game.

## Rules

- One vehicle step per tick. Do not move the car with a kinematic transform in
  the render loop and also let the rig solve it.
- The same `WorldQuery` supplies ground, obstacles, water and surface response
  to both vehicle and avatar. A wet road shared by both must be the same query,
  not two cached booleans.
- When a Causeway road changes, recook support, runoff, vegetation clearance
  and the Collision/AI paths that read it. A visual-only edit is incomplete.
- Keep non-colour semantics (grip, load, compaction) in the state owner; the
  shader mirrors them for display only.

## Verify

```sh
cargo test --locked -p foreplay-gameplay --lib vehicle
cargo test --locked -p foreplay-gameplay --lib causal_split_grip_braking_mirrors_contact_and_yaw
```

For a new road/drive, add a fixed-input replay that checks wheel support and
slip, a dry/wet transition, and a save/reload or fresh-run digest where the
game persists trail state.
