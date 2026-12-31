# Body preparation in snow

`Wader` owns gait, planted boot targets and breath. Give it a preview of
the next foothold and obstacle from the game, before its existing step.
The prediction persists. Update it as the path changes, and send
`Approach::default()` after the obstacle. For a `Thrower` call this on
`thrower.legs`. Previewing about a quarter second ahead lets most of the
response arrive before contact.

```rust
use foreplay_motion::wade::Approach;
walker.anticipate(Approach {
    grip: 0.3,
    depth_m: 0.32,
    load_kg: [0.0, 9.0],
    duck: 1.0,
});
```

- Grip runs from ice (0) to sure footing (1). Depth is expected penetration
  in metres. The existing snow query still decides actual support.
- Kilograms in the two hands shift the pelvis in the opposite direction,
  bend the loaded elbow and close the fingers. Omit objects carried by
  `Thrower` itself. The action reports the weight of its two-handed snow load.
- Duck is a blend from upright (0) to low (1). The existing hips, leg reach,
  breath and head motion continue under this change. No new head lock.
- These responses and effort coefficients are animation tuning. They do
  not simulate the grip coefficient, stamina or an impact force.

`Wading::flex` carries left and right activation for 18 Genny muscle groups.
`snow_cast::snow_flesh` transfers the activation, hand mass and supporting
foot shares to the existing `GameFlesh` worker after posing and before
gloves and clothes. Use `GameFlesh::in_step` for synchronous offline work.
Genny computes muscle tension from the pose in addition to this voluntary
effort. `snow_face` uses the same brace and respiratory signals.

## Recovering a skid

After a step with `now.treads[k].lands`, call `walker.slip(k, excess_mps)`
once if the traction model leaves positive residual forward speed.
The function queues motion in the direction of current travel. A fixed
stance, airborne foot, existing skid or absent momentum returns false.
On each subsequent motion tick the boot brakes under filtered grip and
snow drag. The trunk follows a share set by stance load and carried mass.
The new footprint samples the same snow support as the original plant.
The usual lift releases the contact. Read `Wading::slip_mps[k]` for
remaining speed and `Tread::velocity` for actual movement this tick.
The cap allows up to 20 cm travel at normal scale on ice. This is an
upright recovery model for small skids. Falls require a separate response.

## Check

`cargo test --locked --release -p foreplay-motion --lib wade::workload -- --nocapture`
checks an asymmetric carry, ducking and recovery with matched walkers.
At 120 Hz on flat support with a 9 kg right-hand load, the combined preview
lowered the head by up to 38.4 cm while retaining a 4.1 cm range of motion.
The boot contact sequence matched the unmodified walk. This is a headless
joint test. It does not establish obstacle clearance for every body shape.

A second pair of walkers on a 5% uphill grade compares identical landings
with and without 0.65 m/s excess forward speed. With a 12 kg hand load,
the 120 Hz run added 15.04 cm of foot travel and 8.69 cm of pelvis travel
on ice. On firm ground the same input added 3.04 cm and 0.81 cm. Ice
with empty hands gave 7.82 cm of pelvis travel. Repeating the loaded ice
case at 60 Hz changed the skid distance by 0.25 mm. These are regression
measurements of the model, not human-subject data.

The snowfield test in `examples/winter/actors.rs` holds body pose, mass
and hand positions fixed and toggles voluntary activation for a 9 kg carry.
With the Genny actor Mateo the largest vertex displacement was 2.388 mm
on the native skin and 2.840 mm on the long-sleeved shirt after one cloth
step. The second test checks the neutral mesh indices of all face channels,
looks for welded lower legs and rejects cross-leg skin weights.

## Browser replay

`examples/winter/actors.rs` in the showcase bakes an existing Genny actor
and loose garments, gloves and shoes. The portable mesh has four fitted
influences per vertex on the 28-joint motion rig. An open stance during
mesh reduction keeps the two trouser cuffs separate. Its garment vertices
follow the rig in the browser. The native cloth and flesh solvers stay
in the engine.

Each facial channel in `morphs` is a flat list of seven-number records.
The first number is the vertex index. The next three are bind-space
offsets in metres, followed by three linear RGB offsets. Apply before
skinning, sum scaled changes from the neutral state, then clamp colour.
Look channels include eye colours because Persona shades the iris
according to gaze direction. These are sampled expression endpoints.
The native game continues to update its own resting expressions and blinks.
