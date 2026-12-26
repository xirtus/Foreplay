# Flesh: muscles and fat on a body that moves

`foreplay_people::Flesh` runs [`MuscleRig`](inner-body.md) and [`Jiggle`](jiggle.md) together for one person in a game.

```rust
let mut flesh = Flesh::new(&person)?;              // about 5 s: on another thread
// every frame:
let mats = person.bone_matrices(&pose)?;
let mut skin = person.skin(&mats);
let moved = flesh.step(&mats, &skin, &place, &FleshDrive::default(), dt).to_vec(); // `place`: the body in the world
for (p, d) in skin.iter_mut().zip(&moved) { *p = (Vec3::from(*p) + *d).to_array(); }
```

- **Muscles feel movement.** `MovingMuscles` follows 15 pieces of the body through the world and adds what it takes to
  speed them up and slow them down. In a fall nothing weighs anything; a landing loads the legs with several times the
  body's weight. Braking and starting move the push of the ground under the feet.
- **They take time.** A muscle switches on in about 15 ms and lets go in 50 ms (Thelen 2003,
  [doi](https://doi.org/10.1115/1.1531112)), sooner or later by how tense it is.
- **`FleshDrive`**: `load` is what the hands and feet carry (`None` when water, a seat or a wing carries the body),
  `flex` effort on purpose, `motion` the breath from `Vitals`.
- Hands, feet and the head do not move: hands hold things, feet stand, and cheeks are `Cheeks`'s.
- **Cost**: about 5 ms a frame for one person on one core (muscles 1.2, Jiggle 3.6).

A man of 78 kg with his knees bent 40 degrees, who falls 0.8 m and is caught in 0.12 s (`tests/flesh.rs`):

| Effort of the thigh's front | Standing | Falling | Landing |
| --- | --- | --- | --- |
| at 30, 60 and 120 frames a second | 27 % | under 1 % | 99 % |

## In the game
The player of the island has it (`foreplay-showcase/src/play/flesh.rs`, `GameFlesh`). It runs on a thread of its own, one
frame behind the pose, and joins some seconds after the player appears. `GameFlesh::amount` is the dial, 0 to turn it off.

`JiggleControls::even` spreads blows over a few hundredths of a second, because a game leaves the ground and stops at the
end of a fall from one frame to the next. The player uses 20 ms. In a steady run flesh then turns round by less than 5 mm
within a frame; at take-off, where the pose changes too, by about 12 mm once (`play/flesh/tests.rs`).

## Guesses
How long changes of speed are evened out (25 ms), the hardest landing (100 m/s²), the efforts of swimming and flying, how
tense legs are before they touch down, and 2.5 kg for whatever is in a hand. Each piece of the body counts as a point, so
the effort to spin a limb about its own middle is left out.

## Not yet
- Muscles only swell outward. They do not press on or slide past each other.
- Flesh does not press on flesh, chairs or the ground.
- Only the player has it, not the townspeople.
