# Ladder traversal and contact targets

The [movement study](traversal/README.md) addresses obstacle probes, clearance and crossing plans. This separate 60 Hz module handles a known upright ladder, top and bottom entry, stepping, rail contact, sliding and safe rejection by the host. Use `foreplay_core::ladder` with original dimensions and motion settings or the private [measured profile](ladder.json).

## Technical evidence

The property reader verifies the upstream archive hashes and reads six packages. `BP_Ladder` supplies rung spacing and standoff. The following functions and defaults belong to `BP_ActionLadderClimb`.

* `UpdateLadderIdle` references a 74.3 cm climb cycle, exactly two 37.15 cm rungs. The held-descent comparison uses ≥ 0.6 s. The minimum-height test is strictly greater than 1 m. `UpdateLadderSlide` reads 14 m/s² acceleration and a 4.2 m/s limit.
* Three animation links resolve to sequence lengths. The forward loop at 1.6× takes 66 ticks rounded to the nearest frame. Top entry uses its unscaled 188 ticks and the top exit at 1.2× takes 100 ticks. Only durations enter the numeric profile.
* `GetExitStartZ` subtracts a 1.08 m rise from the landing height. `ClampLadderCamera` supplies a ±75° yaw limit and pitch from −50° to 45°. `GetRailGrip` and `GetRailHandZ` relate grip points to rail half width and hand elevation.
* `IMC_Default` resolves E or the left gamepad face button for interaction. W and S provide opposite signed forward-axis values. The left gamepad Y axis is also available. The S polarity is checked via its negation modifier.

The profiles retain numeric dimensions, timings and control bindings only. The cubic paths, release-to-step rule, continuous grip target interpolation and host collision protocol are original. The motion is upright and assumes a stable ladder. There is no playback of proprietary animation, full-body IK guarantee or automatic moving-platform attachment.

## Host example

```rust
use bevy_math::Vec3;
use foreplay_core::ladder::{Climber, End, Ladder, Profile};

fn attach(data: &[u8]) -> Result<Climber, &'static str> {
    let profile = Profile::from_bytes(data)?;
    let rail = Ladder {
        id: 7, base: Vec3::ZERO, outward: Vec3::Z, height: 4.0,
    };
    Climber::new(profile, rail, End::Bottom, Vec3::Z * profile.standoff)
}
```

Call `climber.tick(current_ladder, axis, clear)` once per fixed tick with the synchronized scene surface and an axis in [−1, 1]. The callback `clear(from, to, landing)` must sweep the player capsule and confirm support on the indicated final landing. Returning false leaves the entire snapshot unchanged. `Stop::LostSurface` signals a missing, replaced or moved ladder. Restore a safe checkpoint or transfer to a falling controller. `Stop::Obstructed` permits a retry. Do not commit the proposed position independently of the returned pose.

Positions use metres, Y up. The base is the center of the bottom rung projected onto the approach floor. Outward points toward the climber. `Pose::hands` and `boots` store left then right targets for the existing `ik_motion::solve_two_bone_ik` or another rig solver. Use the grip weight for blending and the returned feet point as the character ground pivot. View limits are relative to ladder-facing orientation.

## Verification

```sh
python3 -B scripts/ue_voyager_ladder.py
python3 -B scripts/ue_voyager_ladder_tests.py
cargo test --offline --locked --release -j2 -p foreplay-core --lib ladder -- --include-ignored
```

Use `--write` with the first command for deliberate reconstruction from the archived properties. The two private files live under `port_mounts/port-archives/voyager-fps/gameplay/`. Source-free tests exercise four-metre ascent, top entry, controlled reverse stepping, held sliding, missing surfaces, rejected overhead and final support checks, replay equivalence, malformed data and signed input. The sweep tests use analytical host predicates. The separate [IR traversal test](../../../crates/foreplay-player/tests/voyager_traversal.rs) covers real Rapier obstacles.

[Cliff Courier](courier.md) integrates the controller with an IR course, a Rapier capsule, a directional gait adapter and a rendered climbing rig.
