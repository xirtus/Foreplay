# Instinct timing and recovery

[Matcher](../../crates/foreplay-motion/src/runtime.rs) owns motion matching.
`Matcher::follow` consumes an external ground position, yaw and velocity once
per database frame. A three-sample linear fit estimates deceleration after two
similar drops in ground speed (the smaller drop must be at least 75% of the larger). The search looks ahead with 80% of that deceleration
for up to the first trajectory key (one third of a second), then coasts. A
predicted stop cannot reverse the character. Turning sharply, accelerating,
teleporting or reaching rest clears the estimate. The supplied game position
and velocity remain authoritative. `Matcher::step` retains its wish-driven
spring prediction.

After a fall, `resume` seeds the simulation at the recovered ground point
and heading, with the supplied velocity. This prevents a stale simulation
position from pulling the body back toward the place where it fell.
The planted ankle still seeds the lock. Neither operation targets head pose
or damps the vertical bob that belongs to the clip.

## Check a change

Run `cargo test --locked --release -p foreplay-motion --lib temporal -- --nocapture`.
The external braking replay compares identical paths with and without history
at peak speeds of 1.45, 3.7 and 5.2 m/s. Each run uses 15 frames to brake.
The stop metric averages ground-point distance over 45 stationary frames
per stop. Other metrics span the whole 360-frame replay. The new
[angular acceleration measure](../../crates/foreplay-motion/src/metrics.rs)
uses world angular velocity vectors, so a reversal at constant speed is
visible. Keep takes separate across teleports or camera cuts.

[Foot locks](../../crates/foreplay-motion/src/ik.rs) let the ankle roll over
the heel and the ball of the foot. Eight of nine large ankle movements with
braking alone followed that target. One sprint transition extended the leg
beyond its reach. An initial all-speed correction changed the fall rate in
the walking curb test, where Reflex already places the body. Assistance
for straight travel therefore ramps in from the walk/run threshold of
1.95 m/s to 2.5 m/s. During external tracking, yaw rates up to 1.5 rad/s
progressively enable support at lower speeds. Sustained sideways or
backwards steps also enable it. Only a plant beyond reach can lower the body.
The matcher now lowers the pelvis by the missing height,
up to `max_support_drop` (default 5 cm), before solving the legs. Yield is
limited to 0.9 m/s and recovery to 0.35 m/s. The original vertical motion
continues underneath the adjustment. A value of zero disables this assistance.

| Replay metric | Constant forecast | Braking only | Braking and support |
| --- | ---: | ---: | ---: |
| Mean distance during stops, cm | 49.60 | 40.90 | 40.90 |
| Mean lag, cm | 38.20 | 34.18 | 34.18 |
| Horizontal ankle travel per planted second, cm | 3.20 | 1.72 | 1.53 |
| Planted frame pairs moving over 1 cm, % | 2.28 | 2.44 | 2.17 |
| Peak horizontal slip relative to rolled target, mm | 3.63 | 14.40 | 3.22 |
| Joint angular acceleration p99, degrees/s² | 11,999 | 11,263 | 11,263 |
| Clip transitions | 22 | 17 | 17 |

These are local measurements with the procedural default database. The 80%
factor was chosen on the first replay. Two additional straight braking
profiles use the same fit. Slip is the change in ankle position minus the
change in lock target while both frames are locked.

| Brake duration | Peak speeds, m/s | Constant forecast peak slip, mm | Braking and support peak slip, mm |
| --- | --- | ---: | ---: |
| 9 frames | 1.1, 2.9, 4.4 | 10.50 | 0.63 |
| 24 frames | 1.8, 3.2, 5.8 | 16.02 | 0.47 |

On the shortest brake, mean raw ankle travel increased from 3.61 to 3.63 cm/s.
Stationary ground-point lag remains substantial. This check does not assess
visual naturalness on slopes, or foot slip relative to a moving platform.

## Turning and variable-speed checks

Four additional 360-frame replays use nominal speeds of 1.5, 3.6 and
5.1 m/s. The constant forecast disables history and support. The earlier fit
required speed drops to agree within a factor of two and provided assistance
only at running speed. The revised fit requires closer agreement to avoid
mistaking a varying pace for a hard stop. These are development cases.

| Path | Peak slip, constant forecast (mm) | Earlier fit (mm) | Revised fit (mm) | Stop lag, constant → revised (cm) |
| --- | ---: | ---: | ---: | ---: |
| Arc, 1.4 rad/s | 12.99 | 12.99 | 8.57 | 31.70 → 31.01 |
| Sideways | 0.52 | 3.24 | 0.57 | 47.72 → 37.93 |
| Reverse without turning | 17.45 | 1.61 | 1.61 | 43.18 → 35.48 |
| Varying speed | 9.93 | 18.56 | 7.80 | 46.01 → 38.40 |

Relative to the earlier fit, variable-speed stop lag increased from
37.32 to 38.40 cm. During reversal the angular acceleration p99 rose
from 12,538 to 12,689 degrees/s². The three straight replay results held.
Slip measures the ankle relative to the rolled lock, so these numbers alone
cannot verify how a turn looks or whether the sole twists against the ground.

## Learning changes in pose

Rehearsal's folder and pack training paths pair adjacent sampled poses
within the same clip and mirror side, up to 100 ms apart. Each fourth
batch slot can contribute a second term, half the weighted squared error
of the change in joint axes. It targets the motion in the take, including
quick turns. The two frames receive opposite gradients for that term.
Unordered callers of `learn` keep their original single-pose loss.

Run `cargo test --locked -p foreplay-rehearsal --lib temporal -- --nocapture`.
The deterministic holdout trains two small networks with the same seed and
120 updates on a walk and runs at 2.8 and 4.5 m/s. On the unseen 3.6 m/s
run, pose MSE fell from 0.001451 to 0.001346 and successive change MSE
from 0.002478 to 0.002310. This comparison holds update count fixed.
Paired training does extra work per update. It does not change the
FPINST01 inference format or retrofit previously exported weights.
